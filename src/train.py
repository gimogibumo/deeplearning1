import argparse, re
from pathlib import Path
import numpy as np
from PIL import Image

from .no_dl_guard import main as guard
from .index_files import index_split, find_image_for_stem
from .parse_labels_aihub import load_aihub_bbox
from .preprocess import crop_polygon, to_gray_np, resize_h
from .segment import segment_chars
from .features import tiny_hog
from .model_np import SoftmaxClassifier
from .cnn_np import SimpleCNN, softmax_cross_entropy

# --- 한글 자모 ---
CHOSEONG = [ 'ᄀ','ᄁ','ᄂ','ᄃ','ᄄ','ᄅ','ᄆ','ᄇ','ᄈ','ᄉ','ᄊ','ᄋ','ᄌ','ᄍ','ᄎ','ᄏ','ᄐ','ᄑ','ᄒ' ]
JUNGSEONG = [ 'ᅡ','ᅢ','ᅣ','ᅤ','ᅥ','ᅦ','ᅧ','ᅨ','ᅩ','ᅪ','ᅫ','ᅬ','ᅭ','ᅮ','ᅯ','ᅰ','ᅱ','ᅲ','ᅳ','ᅴ','ᅵ' ]
JONGSEONG = [ '', 'ᆨ','ᆩ','ᆪ','ᆫ','ᆬ','ᆭ','ᆮ','ᆯ','ᆰ','ᆱ','ᆲ','ᆳ','ᆴ','ᆵ','ᆶ','ᆷ','ᆸ','ᆹ','ᆺ','ᆻ','ᆼ','ᆽ','ᆾ','ᆿ','ᇀ','ᇁ','ᇂ' ]

def decompose_korean_char(ch):
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        offset = code - 0xAC00
        c = offset // 588
        v = (offset % 588) // 28
        t = offset % 28
        return CHOSEONG[c], JUNGSEONG[v], JONGSEONG[t]
    return ch, '', ''

def text_to_jamo_triplets(text):
    seq = []
    for ch in text:
        c,v,t = decompose_korean_char(ch)
        if c in CHOSEONG: seq.append(('C', c))
        if v in JUNGSEONG: seq.append(('V', v))
        if t in JONGSEONG and t!='': seq.append(('T', t))
    return seq

def build_vocab():
    # 0-based 인덱스 보장
    c2i = {c: i for i, c in enumerate(CHOSEONG)}          # 0..18
    v2i = {v: i for i, v in enumerate(JUNGSEONG)}         # 0..20
    # 종성은 맨 앞의 빈값('')을 제외하고 0..26로 다시 매김
    t2i = {t: i for i, t in enumerate(JONGSEONG[1:])}     # 0..26  (skip empty)
    return c2i, v2i, t2i

HANGUL_SYLLABLE = re.compile(r'^[가-힣]+$')

def iter_samples(train_dir):
    imgs, labs = index_split(train_dir)
    label_db = load_aihub_bbox(labs)
    for stem, items in label_db.items():
        ip = find_image_for_stem(train_dir, stem)
        if not ip: 
            continue
        im = Image.open(ip).convert('RGB')
        for it in items:
            roi = crop_polygon(im, it['poly'], pad=2)
            gray = to_gray_np(roi)
            resized = resize_h(gray, out_h=32)
            chars = segment_chars(resized, min_w=4)
            yield chars, it['text']

def build_dataset(train_dir, max_samples=10000, use_only_hangul=True, as_images=False):
    X_c, y_c, X_v, y_v, X_t, y_t = [], [], [], [], [], []
    c2i, v2i, t2i = build_vocab()

    # 한글-only 라인만 쓸지 여부는 기존대로 유지
    import re
    ONLY_HANGUL = re.compile(r'^[가-힣]+$')

    n = 0
    for imgs, text in iter_samples(train_dir):
        if use_only_hangul and not ONLY_HANGUL.match(text):
            continue

        # ★ 음절 단위 자모 리스트
        sylls = text_to_syllable_jamo_list(text)
        if not imgs or not sylls:
            continue

        # ★ 문자 이미지 i ↔ 음절 i 를 1:1로 맞춤
        m = min(len(imgs), len(sylls))
        for i in range(m):
            sj = sylls[i]
            if sj is None:
                continue
            c_tok, v_tok, t_tok = sj

            feat = imgs[i] if as_images else tiny_hog(imgs[i])

            if c_tok in c2i:
                X_c.append(feat); y_c.append(c2i[c_tok])
            if v_tok in v2i:
                X_v.append(feat); y_v.append(v2i[v_tok])
            if (t_tok is not None) and (t_tok in t2i):
                X_t.append(feat); y_t.append(t2i[t_tok])

        n += 1
        if n >= max_samples:
            break

    def to_np_feats(X, y, D=128):
        if X: return np.stack(X,0).astype(np.float32), np.array(y, dtype=np.int64)
        return np.zeros((0,D), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    def to_np_imgs(X, y):
        if X:
            arr = np.stack(X,0).astype(np.float32)
            arr = arr[:, None, :, :]
            return arr, np.array(y, dtype=np.int64)
        return np.zeros((0,1,32,32), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    to_np = to_np_imgs if as_images else to_np_feats
    return (to_np(X_c,y_c), to_np(X_v,y_v), to_np(X_t,y_t))


def kfold_indices(n, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n); rng.shuffle(idx)
    folds = np.array_split(idx, k)
    return folds

def train_softmax_cv(X, y, n_classes, folds=5, lr=0.1, wd=1e-4, epochs=20, seed=42):
    folds_idx = kfold_indices(len(X), folds, seed=seed)
    accs = []
    for i in range(folds):
        valid = folds_idx[i]
        train = np.concatenate([folds_idx[j] for j in range(folds) if j!=i])
        clf = SoftmaxClassifier(X.shape[1], n_classes, lr=lr, wd=wd, seed=seed)
        for ep in range(epochs):
            clf.step(X[train], y[train])
        pred = clf.predict(X[valid])
        acc = (pred==y[valid]).mean() if len(valid)>0 else 0.0
        accs.append(acc)
    return float(np.mean(accs))

def fit_softmax(X, y, n_classes, lr=0.1, wd=1e-4, epochs=30, seed=42):
    clf = SoftmaxClassifier(X.shape[1], n_classes, lr=lr, wd=wd, seed=seed)
    for ep in range(epochs):
        clf.step(X, y)
    return clf

def train_cnn(X, y, num_classes, epochs=5, lr=1e-2, wd=1e-4, batch=64, seed=42):
    rng = np.random.default_rng(seed)
    model = SimpleCNN(1, num_classes, rng=rng)
    N = X.shape[0]
    for ep in range(epochs):
        idx = rng.permutation(N)
        Xs, ys = X[idx], y[idx]
        loss_ep = 0.0
        for s in range(0, N, batch):
            xb = Xs[s:s+batch]
            yb = ys[s:s+batch]
            if len(xb)==0: continue
            logits = model.forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            loss += 0.5*wd*(np.sum(model.c1.W**2)+np.sum(model.c2.W**2)+np.sum(model.fc.W**2))
            model.backward(dlogits)
            model.c1.step(lr, wd); model.c2.step(lr, wd); model.fc.step(lr, wd)
            loss_ep += loss*len(xb)
        print(f"[cnn] ep {ep+1}/{epochs} loss={loss_ep/max(1,N):.4f}")
    return model

def eval_cnn(model, X, y):
    logits = model.forward(X)
    pred = np.argmax(logits, axis=1)
    return float((pred==y).mean()) if len(y)>0 else 0.0

def text_to_syllable_jamo_list(text):
    """
    텍스트를 '음절 단위' 리스트로 변환.
    각 원소는 (초성, 중성, 종성 or None), 한글 아니면 None.
    예) '각가' -> [('ᄀ','ᅡ','ᆨ'), ('ᄀ','ᅡ',None)]
    """
    lst = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            c, v, t = decompose_korean_char(ch)
            t = t if t != '' else None
            lst.append((c, v, t))
        else:
            lst.append(None)
    return lst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=12)  # 에폭 수
    parser.add_argument('--lr', type=float, default=5e-3)  # 학습률
    parser.add_argument('--wd', type=float, default=5e-4)  # L2 weight decay
    parser.add_argument('--batch', type=int, default=256)  # 배치 크기
    parser.add_argument('--mode', choices=['inspect','cv','fit'], default='inspect')
    parser.add_argument('--train_dir', type=str, required=True)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--out', type=str, default='model_np.npz')
    parser.add_argument('--model', choices=['softmax','cnn'], default='cnn')
    args = parser.parse_args()

    guard()

    if args.mode == 'inspect':
        imgs, labs = index_split(args.train_dir)
        print(f"[inspect] images={len(imgs)}, labels={len(labs)} (only *_4PR_* indexed)")
        return

    use_imgs = (args.model=='cnn')
    (Xc,yc),(Xv,yv),(Xt,yt) = build_dataset(args.train_dir, max_samples=10000, use_only_hangul=True, as_images=use_imgs)
    print(f"[dataset] model={args.model} | C:{Xc.shape} V:{Xv.shape} T:{Xt.shape}")

    if args.mode == 'cv':
        if args.model=='softmax':
            if len(Xc): print(f"[CV C] acc={train_softmax_cv(Xc,yc,len(CHOSEONG),folds=args.folds):.3f}")
            if len(Xv): print(f"[CV V] acc={train_softmax_cv(Xv,yv,len(JUNGSEONG),folds=args.folds):.3f}")
            if len(Xt): print(f"[CV T] acc={train_softmax_cv(Xt,yt,len(JONGSEONG)-1,folds=args.folds):.3f}")
        else:
            # quick holdout (since K-fold with CNN is slow in NumPy)
            for name,(X,y,C) in {'C':(Xc,yc,len(CHOSEONG)), 'V':(Xv,yv,len(JUNGSEONG)), 'T':(Xt,yt,len(JONGSEONG)-1)}.items():
                if len(X)<10: 
                    continue
                n = len(X); split = int(n*0.8)
                Xtr, Ytr = X[:split], y[:split]
                Xva, Yva = X[split:], y[split:]
                m = train_cnn(Xtr, Ytr, C,
                              epochs=args.epochs, lr=args.lr, wd=args.wd, batch=args.batch)
                acc = eval_cnn(m, Xva, Yva)
                print(f"[CV {name}] holdout acc={acc:.3f}")
    elif args.mode == 'fit':
        out = args.out
        pack = {}
        if args.model=='softmax':
            if len(Xc): 
                m = fit_softmax(Xc,yc,len(CHOSEONG)); pack['W_C']=m.W; pack['b_C']=m.b
            if len(Xv): 
                m = fit_softmax(Xv,yv,len(JUNGSEONG)); pack['W_V']=m.W; pack['b_V']=m.b
            if len(Xt): 
                m = fit_softmax(Xt,yt,len(JONGSEONG)-1); pack['W_T']=m.W; pack['b_T']=m.b
        else:
            # Save CNN params as a dict of arrays
            if len(Xc):
                m = train_cnn(Xc,yc,len(CHOSEONG),epochs=args.epochs, lr=args.lr, wd=args.wd, batch=args.batch)
                pack['C_c1_W']=m.c1.W; pack['C_c1_b']=m.c1.b; pack['C_c2_W']=m.c2.W; pack['C_c2_b']=m.c2.b; pack['C_fc_W']=m.fc.W; pack['C_fc_b']=m.fc.b
            if len(Xv):
                m = train_cnn(Xv,yv,len(JUNGSEONG),epochs=args.epochs, lr=args.lr, wd=args.wd, batch=args.batch)
                pack['V_c1_W']=m.c1.W; pack['V_c1_b']=m.c1.b; pack['V_c2_W']=m.c2.W; pack['V_c2_b']=m.c2.b; pack['V_fc_W']=m.fc.W; pack['V_fc_b']=m.fc.b
            if len(Xt):
                m = train_cnn(Xt,yt,len(JONGSEONG)-1,epochs=args.epochs, lr=args.lr, wd=args.wd, batch=args.batch)
                pack['T_c1_W']=m.c1.W; pack['T_c1_b']=m.c1.b; pack['T_c2_W']=m.c2.W; pack['T_c2_b']=m.c2.b; pack['T_fc_W']=m.fc.W; pack['T_fc_b']=m.fc.b
        np.savez(out, **pack)
        print(f"[fit] saved -> {out}")

if __name__ == '__main__':
    main()
