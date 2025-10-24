import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image

from .no_dl_guard import main as guard
from .index_files import index_split
from .parse_labels import load_labels
from .preprocess import crop_polygon, to_gray_np, resize_h
from .segment import segment_chars
from .features import tiny_hog
from .model_np import SoftmaxClassifier

# --- 한글 자모 분해/조합 유틸 ---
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
        if c: seq.append(('C', c))
        if v: seq.append(('V', v))
        if t: seq.append(('T', t))
    return seq

def build_vocab():
    c2i = {c:i for i,c in enumerate(CHOSEONG)}
    v2i = {v:i for i,v in enumerate(JUNGSEONG)}
    t2i = {t:i for i,t in enumerate(JONGSEONG) if t}
    return c2i, v2i, t2i

def iter_samples(train_dir):
    imgs, labs = index_split(train_dir)
    label_db = load_labels(labs)
    # 라벨 키가 이미지 파일명(또는 유사키)라고 가정. 매칭은 느슨하게 stem 기준.
    map_img = {p.stem: p for p in imgs}
    for key, items in label_db.items():
        # key와 일치/부분일치 후보
        cand = map_img.get(Path(key).stem) or next((p for s,p in map_img.items() if s in key or key in s), None)
        if not cand or not items: 
            continue
        im = Image.open(cand).convert('RGB')
        for it in items:
            roi = crop_polygon(im, it['poly'], pad=2)
            gray = to_gray_np(roi)
            resized = resize_h(gray, out_h=32)
            chars = segment_chars(resized, min_w=4)
            yield chars, it['text']

def build_dataset(train_dir, max_samples=2000):
    X_c, y_c = [], []
    X_v, y_v = [], []
    X_t, y_t = [], []
    c2i, v2i, t2i = build_vocab()

    n = 0
    for imgs, text in iter_samples(train_dir):
        # 간단 매칭: 문자 수와 자모 토큰 수가 다르면 skip (현실에서는 정교한 align 필요)
        jamo = text_to_jamo_triplets(text)
        if not imgs or not jamo:
            continue
        m = min(len(imgs), len(jamo))
        for i in range(m):
            kind, token = jamo[i]
            feat = tiny_hog(imgs[i])  # (D,)
            if kind == 'C' and token in c2i:
                X_c.append(feat); y_c.append(c2i[token])
            elif kind == 'V' and token in v2i:
                X_v.append(feat); y_v.append(v2i[token])
            elif kind == 'T' and token in t2i:
                X_t.append(feat); y_t.append(t2i[token])
        n += 1
        if n >= max_samples:
            break
    def to_np(X, y):
        return np.stack(X,0) if X else np.zeros((0, len(X_c[0]) if X_c else 128)), np.array(y, dtype=np.int64)
    return to_np(X_c, y_c), to_np(X_v, y_v), to_np(X_t, y_t)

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
            # 미니배치 없이 단순 SGD (전체 배치)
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['inspect','cv','fit'], default='inspect')
    parser.add_argument('--train_dir', type=str, required=True)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--out', type=str, default='model_np.npz')
    args = parser.parse_args()

    guard()  # 딥러닝 금지 가드

    if args.mode == 'inspect':
        from .index_files import index_split
        imgs, labs = index_split(args.train_dir)
        print(f"[inspect] images={len(imgs)}, labels={len(labs)} (only *_4PR_* indexed)")
        return

    (Xc,yc),(Xv,yv),(Xt,yt) = build_dataset(args.train_dir, max_samples=5000)
    print(f"[dataset] C:{Xc.shape} V:{Xv.shape} T:{Xt.shape}")

    if args.mode == 'cv':
        if len(Xc): print(f"[CV C] acc={train_softmax_cv(Xc,yc,len(CHOSEONG),folds=args.folds):.3f}")
        if len(Xv): print(f"[CV V] acc={train_softmax_cv(Xv,yv,len(JUNGSEONG),folds=args.folds):.3f}")
        if len(Xt): print(f"[CV T] acc={train_softmax_cv(Xt,yt,len(JONGSEONG)-1,folds=args.folds):.3f}")
    elif args.mode == 'fit':
        out = args.out
        models = {}
        if len(Xc): models['C'] = fit_softmax(Xc,yc,len(CHOSEONG))
        if len(Xv): models['V'] = fit_softmax(Xv,yv,len(JUNGSEONG))
        if len(Xt): models['T'] = fit_softmax(Xt,yt,len(JONGSEONG)-1)
        # 저장
        pack = {}
        for k,m in models.items():
            pack[f"W_{k}"] = m.W; pack[f"b_{k}"] = m.b
        np.savez(out, **pack)
        print(f"[fit] saved -> {out}")

if __name__ == '__main__':
    main()
