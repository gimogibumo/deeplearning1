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
from .cnn_np import SimpleCNN

# --- Hangul jamo sets ---
CHOSEONG = [ 'ᄀ','ᄁ','ᄂ','ᄃ','ᄄ','ᄅ','ᄆ','ᄇ','ᄈ','ᄉ','ᄊ','ᄋ','ᄌ','ᄍ','ᄎ','ᄏ','ᄐ','ᄑ','ᄒ' ]
JUNGSEONG = [ 'ᅡ','ᅢ','ᅣ','ᅤ','ᅥ','ᅦ','ᅧ','ᅨ','ᅩ','ᅪ','ᅫ','ᅬ','ᅭ','ᅮ','ᅯ','ᅰ','ᅱ','ᅲ','ᅳ','ᅴ','ᅵ' ]
JONGSEONG = [ '', 'ᆨ','ᆩ','ᆪ','ᆫ','ᆬ','ᆭ','ᆮ','ᆯ','ᆰ','ᆱ','ᆲ','ᆳ','ᆴ','ᆵ','ᆶ','ᆷ','ᆸ','ᆹ','ᆺ','ᆻ','ᆼ','ᆽ','ᆾ','ᆿ','ᇀ','ᇁ','ᇂ' ]

def jamo_to_char(c_idx, v_idx, t_idx):
    if c_idx is None or v_idx is None:
        return '?'
    t = (t_idx+1) if (t_idx is not None) else 0
    code = 0xAC00 + (c_idx*21 + v_idx)*28 + t
    try:
        return chr(code)
    except ValueError:
        return '?'

def cer(pred, gt):
    dp = [[i+j if i*j==0 else 0 for j in range(len(gt)+1)] for i in range(len(pred)+1)]
    for i in range(1, len(pred)+1):
        for j in range(1, len(gt)+1):
            dp[i][j] = min(
                dp[i-1][j]+1, dp[i][j-1]+1,
                dp[i-1][j-1] + (pred[i-1]!=gt[j-1])
            )
    return dp[-1][-1] / max(1,len(gt))

def load_softmax(npz):
    out = {}
    Wc = npz.get('W_C'); bc = npz.get('b_C')
    Wv = npz.get('W_V'); bv = npz.get('b_V')
    Wt = npz.get('W_T'); bt = npz.get('b_T')
    if Wc is not None and bc is not None:
        out['C'] = (Wc, bc)
    if Wv is not None and bv is not None:
        out['V'] = (Wv, bv)
    if Wt is not None and bt is not None:
        out['T'] = (Wt, bt)
    return out

def load_cnn(npz, key_prefix, num_classes):
    needed = [f'{key_prefix}_c1_W', f'{key_prefix}_c1_b', f'{key_prefix}_c2_W', f'{key_prefix}_c2_b', f'{key_prefix}_fc_W', f'{key_prefix}_fc_b']
    if not all(k in npz for k in needed):
        return None
    m = SimpleCNN(1, num_classes)
    m.c1.W = npz[f'{key_prefix}_c1_W']; m.c1.b = npz[f'{key_prefix}_c1_b']
    m.c2.W = npz[f'{key_prefix}_c2_W']; m.c2.b = npz[f'{key_prefix}_c2_b']
    m.fc.W = npz[f'{key_prefix}_fc_W']; m.fc.b = npz[f'{key_prefix}_fc_b']
    return m

def softmax_predict(feat, W, b):
    z = feat @ W + b
    return int(np.argmax(z))

def cnn_predict(img32, model):
    x = img32.astype(np.float32)[None, None, :, :]  # (1,1,32,32)
    logits = model.forward(x)
    return int(np.argmax(logits, axis=1)[0])

def cnn_logits_batch(imgs32, model, batch=128):
    import numpy as np
    outs = []
    N = len(imgs32)
    for s in range(0, N, batch):
        chunk = np.stack(imgs32[s:s+batch]).astype(np.float32)[:, None, :, :]  # (B,1,32,32)
        outs.append(model.forward(chunk))  # (B,C)
    return np.concatenate(outs, axis=0) if outs else np.zeros((0,0), dtype=np.float32)

def softmax_logits_batch(feats, W, b, batch=1024):
    import numpy as np
    outs = []
    N = len(feats)
    for s in range(0, N, batch):
        X = np.stack(feats[s:s+batch]).astype(np.float32)  # (B,D)
        outs.append(X @ W + b)  # (B,C)
    return np.concatenate(outs, axis=0) if outs else np.zeros((0,0), dtype=np.float32)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', choices=['softmax','cnn'], default='cnn')
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--test_dir', type=str, required=True)
    parser.add_argument('--batch', type=int, default=128)          # ← 배치 크기
    parser.add_argument('--max_lines', type=int, default=0)        # ← 0이면 전체
    parser.add_argument('--print_every', type=int, default=100)    # ← 진행 로그
    args = parser.parse_args()

    guard()

    import numpy as np
    npz = np.load(args.model, allow_pickle=True)

    # 모델 로딩
    if args.arch == 'softmax':
        models = load_softmax(npz)
        Wc_bc = models.get('C'); Wv_bv = models.get('V'); Wt_bt = models.get('T')
    else:
        mC = load_cnn(npz, 'C', len(CHOSEONG))
        mV = load_cnn(npz, 'V', len(JUNGSEONG))
        mT = load_cnn(npz, 'T', len(JONGSEONG)-1)

    # 인덱싱/라벨
    imgs, labs = index_split(args.test_dir)
    ldb = load_aihub_bbox(labs)
    img_map = {p.stem: p for p in imgs}
    total_labels = sum(len(v) for v in ldb.values())

    # 1) 전 라인에서 문자 크롭을 모아서 한 번에 배치 추론
    all_char_imgs = []   # [(32,32), ...]
    all_char_feats = []  # [feat, ...] (softmax일 때)
    line_spans = []      # [(start_idx, end_idx, ref_text), ...]
    processed_lines = 0

    for stem, items in ldb.items():
        ip = img_map.get(Path(stem).stem) or next((p for s,p in img_map.items() if s in stem or stem in s), None)
        if not ip:
            continue
        im = Image.open(ip).convert('RGB')
        for it in items:
            roi = crop_polygon(im, it['poly'], pad=2)
            gray = to_gray_np(roi)
            resized = resize_h(gray, out_h=32)
            chars = segment_chars(resized, min_w=4)
            if not chars:
                continue
            a = len(all_char_imgs)
            if args.arch == 'softmax':
                from .features import tiny_hog
                feats = [tiny_hog(ch) for ch in chars]
                all_char_feats.extend(feats)
            else:
                all_char_imgs.extend(chars)
            b = (len(all_char_feats) if args.arch=='softmax' else len(all_char_imgs))
            line_spans.append((a, b, it['text']))
            processed_lines += 1

            if args.print_every and (processed_lines % args.print_every == 0):
                print(f"[eval] preproc lines={processed_lines}, chars={(b)}")

            if args.max_lines and processed_lines >= args.max_lines:
                break
        if args.max_lines and processed_lines >= args.max_lines:
            break

    if processed_lines == 0:
        print(f"[eval] No evaluable lines. (labels parsed: {total_labels}, images: {len(imgs)})")
        return

    # 2) 배치 추론
    if args.arch == 'softmax':
        preds_C = preds_V = preds_T = None
        if Wc_bc is not None:
            logits = softmax_logits_batch(all_char_feats, *Wc_bc, batch=max(512, args.batch*4))
            preds_C = np.argmax(logits, axis=1)
        if Wv_bv is not None:
            logits = softmax_logits_batch(all_char_feats, *Wv_bv, batch=max(512, args.batch*4))
            preds_V = np.argmax(logits, axis=1)
        if Wt_bt is not None:
            logits = softmax_logits_batch(all_char_feats, *Wt_bt, batch=max(512, args.batch*4))
            preds_T = np.argmax(logits, axis=1)
    else:
        preds_C = preds_V = preds_T = None
        if mC is not None:
            logits = cnn_logits_batch(all_char_imgs, mC, batch=args.batch)
            preds_C = np.argmax(logits, axis=1)
        if mV is not None:
            logits = cnn_logits_batch(all_char_imgs, mV, batch=args.batch)
            preds_V = np.argmax(logits, axis=1)
        if mT is not None:
            logits = cnn_logits_batch(all_char_imgs, mT, batch=args.batch)
            preds_T = np.argmax(logits, axis=1)

    # 3) 라인별로 조합 & CER
    total_cer = 0.0
    for li, (a, b, ref) in enumerate(line_spans, 1):
        chars = []
        for i in range(a, b):
            ci = preds_C[i] if preds_C is not None else None
            vi = preds_V[i] if preds_V is not None else None
            ti = preds_T[i] if preds_T is not None else None
            chars.append(jamo_to_char(ci, vi, ti))
        pred = ''.join(chars)
        total_cer += cer(pred, ref)
        if args.print_every and (li % args.print_every == 0):
            print(f"[eval] assembled lines={li}/{len(line_spans)}")

    print(f"[eval] lines={len(line_spans)} / labels={total_labels} | CER={total_cer/len(line_spans):.4f}")
if __name__ == '__main__':
    main()
