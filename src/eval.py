import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from .no_dl_guard import main as guard
from .index_files import index_split
from .parse_labels import load_labels
from .preprocess import crop_polygon, to_gray_np, resize_h
from .segment import segment_chars
from .features import tiny_hog
from .train import CHOSEONG, JUNGSEONG, JONGSEONG, decompose_korean_char

def cer(pred, gt):
    # 레벤슈타인
    dp = [[i+j if i*j==0 else 0 for j in range(len(gt)+1)] for i in range(len(pred)+1)]
    for i in range(1, len(pred)+1):
        for j in range(1, len(gt)+1):
            dp[i][j] = min(
                dp[i-1][j]+1, dp[i][j-1]+1,
                dp[i-1][j-1] + (pred[i-1]!=gt[j-1])
            )
    return dp[-1][-1] / max(1,len(gt))

def load_models(npz_path):
    d = np.load(npz_path)
    models = {}
    for key in ['C','V','T']:
        Wk = d.get(f"W_{key}", None)
        bk = d.get(f"b_{key}", None)
        if Wk is not None and bk is not None:
            models[key] = (Wk, bk)
    return models

def predict_char(feat, W, b):
    z = feat @ W + b
    i = int(np.argmax(z))
    return i

def jamo_to_char(c_idx, v_idx, t_idx):
    # 초/중/종 조합 → 현대 한글 음절
    if c_idx is None or v_idx is None:
        return '?'  # 불완전
    c = c_idx; v = v_idx; t = (t_idx+1) if (t_idx is not None) else 0
    code = 0xAC00 + (c*21 + v)*28 + t
    return chr(code)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--test_dir', type=str, required=True)
    args = parser.parse_args()

    guard()

    models = load_models(args.model)
    (Wc,bc) = models.get('C',(None,None))
    (Wv,bv) = models.get('V',(None,None))
    (Wt,bt) = models.get('T',(None,None))

    imgs, labs = index_split(args.test_dir)
    ldb = load_labels(labs)
    map_img = {p.stem: p for p in imgs}

    total_cer, nlines = 0.0, 0

    for key, items in ldb.items():
        cand = map_img.get(Path(key).stem) or next((p for s,p in map_img.items() if s in key or key in s), None)
        if not cand: 
            continue
        im = Image.open(cand).convert('RGB')
        for it in items:
            roi = crop_polygon(im, it['poly'], pad=2)
            gray = to_gray_np(roi)
            resized = resize_h(gray, out_h=32)
            chars = segment_chars(resized, min_w=4)
            preds = []
            for chimg in chars:
                f = tiny_hog(chimg)
                ci = vi = ti = None
                if Wc is not None: ci = predict_char(f, Wc, bc)
                if Wv is not None: vi = predict_char(f, Wv, bv)
                if Wt is not None: ti = predict_char(f, Wt, bt)
                preds.append(jamo_to_char(ci,vi,ti))
            pred_text = ''.join(preds)
            ref_text = it['text']
            total_cer += cer(pred_text, ref_text)
            nlines += 1

    if nlines>0:
        print(f"[eval] CER={total_cer/nlines:.4f} (n={nlines})")
    else:
        print("[eval] No evaluable lines.")

if __name__ == '__main__':
    main()
