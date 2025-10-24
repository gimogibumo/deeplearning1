# src/eval.py  (NumPy만 사용)
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import re
from .no_dl_guard import main as guard
from .index_files import index_split
from .parse_labels_aihub import load_aihub_bbox
from .preprocess import crop_polygon, to_gray_np, resize_h
from .segment import segment_chars
from .features import tiny_hog
from .cnn_np import SimpleCNN


# --- Hangul jamo sets ---
CHOSEONG = [ 'ᄀ','ᄁ','ᄂ','ᄃ','ᄄ','ᄅ','ᄆ','ᄇ','ᄈ','ᄉ','ᄊ','ᄋ','ᄌ','ᄍ','ᄎ','ᄏ','ᄐ','ᄑ','ᄒ' ]
JUNGSEONG = [ 'ᅡ','ᅢ','ᅣ','ᅤ','ᅥ','ᅦ','ᅧ','ᅨ','ᅩ','ᅪ','ᅫ','ᅬ','ᅭ','ᅮ','ᅯ','ᅰ','ᅱ','ᅲ','ᅳ','ᅴ','ᅵ' ]
JONGSEONG = [ '', 'ᆨ','ᆩ','ᆪ','ᆫ','ᆬ','ᆭ','ᆮ','ᆯ','ᆰ','ᆱ','ᆲ','ᆳ','ᆴ','ᆵ','ᆶ','ᆷ','ᆸ','ᆹ','ᆺ','ᆻ','ᆼ','ᆽ','ᆾ','ᆿ','ᇀ','ᇁ','ᇂ' ]
# 한글(가–힣)만 허용
ONLY_HANGUL = re.compile(r'^[가-힣]+$')
# 공백도 허용하려면 이걸 쓰게 옵션으로 전환
ONLY_HANGUL_SPACE = re.compile(r'^[가-힣\s]+$')
def jamo_to_char(c_idx, v_idx, t_idx):
    if c_idx is None or v_idx is None: return '?'
    t = (t_idx+1) if (t_idx is not None) else 0
    code = 0xAC00 + (c_idx*21 + v_idx)*28 + t
    try: return chr(code)
    except ValueError: return '?'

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
    if Wc is not None and bc is not None: out['C'] = (Wc, bc)
    if Wv is not None and bv is not None: out['V'] = (Wv, bv)
    if Wt is not None and bt is not None: out['T'] = (Wt, bt)
    return out

def load_cnn(npz, key_prefix, num_classes):
    needs = [f'{key_prefix}_c1_W', f'{key_prefix}_c1_b',
             f'{key_prefix}_c2_W', f'{key_prefix}_c2_b',
             f'{key_prefix}_fc_W', f'{key_prefix}_fc_b']
    if not all(k in npz for k in needs): return None
    m = SimpleCNN(1, num_classes)
    m.c1.W = npz[f'{key_prefix}_c1_W']; m.c1.b = npz[f'{key_prefix}_c1_b']
    m.c2.W = npz[f'{key_prefix}_c2_W']; m.c2.b = npz[f'{key_prefix}_c2_b']
    m.fc.W = npz[f'{key_prefix}_fc_W']; m.fc.b = npz[f'{key_prefix}_fc_b']
    return m

def cnn_logits_batch(imgs32, model, batch=128):
    outs = []
    N = len(imgs32)
    for s in range(0, N, batch):
        chunk = np.stack(imgs32[s:s+batch]).astype(np.float32)[:, None, :, :]  # (B,1,32,32)
        outs.append(model.forward(chunk))  # (B,C)
    return np.concatenate(outs, axis=0) if outs else np.zeros((0,0), dtype=np.float32)

def softmax_logits_batch(feats, W, b, batch=1024):
    outs = []
    N = len(feats)
    for s in range(0, N, batch):
        X = np.stack(feats[s:s+batch]).astype(np.float32)  # (B,D)
        outs.append(X @ W + b)  # (B,C)
    return np.concatenate(outs, axis=0) if outs else np.zeros((0,0), dtype=np.float32)

def run_chunk_cer(arch, models, mC, mV, mT, buf_imgs, buf_feats, spans, batch):
    # preds_*는 현재 청크 내 인덱스를 기준으로 한다
    if arch == 'softmax':
        preds_C = preds_V = preds_T = None
        if models[0] is not None:
            W,b = models[0]; logits = softmax_logits_batch(buf_feats, W, b, batch=max(512, batch*4)); preds_C = np.argmax(logits, axis=1)
        if models[1] is not None:
            W,b = models[1]; logits = softmax_logits_batch(buf_feats, W, b, batch=max(512, batch*4)); preds_V = np.argmax(logits, axis=1)
        if models[2] is not None:
            W,b = models[2]; logits = softmax_logits_batch(buf_feats, W, b, batch=max(512, batch*4)); preds_T = np.argmax(logits, axis=1)
    else:
        preds_C = preds_V = preds_T = None
        if mC is not None: preds_C = np.argmax(cnn_logits_batch(buf_imgs, mC, batch=batch), axis=1)
        if mV is not None: preds_V = np.argmax(cnn_logits_batch(buf_imgs, mV, batch=batch), axis=1)
        if mT is not None: preds_T = np.argmax(cnn_logits_batch(buf_imgs, mT, batch=batch), axis=1)

    tot, n = 0.0, 0
    for (a,b,ref) in spans:
        chars=[]
        for i in range(a,b):
            ci = preds_C[i] if preds_C is not None else None
            vi = preds_V[i] if preds_V is not None else None
            ti = preds_T[i] if preds_T is not None else None
            chars.append(jamo_to_char(ci,vi,ti))
        pred = ''.join(chars)
        tot += cer(pred, ref); n += 1
    return tot, n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', choices=['softmax','cnn'], default='cnn')
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--test_dir', type=str, required=True)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--max_lines', type=int, default=0)
    parser.add_argument('--print_every', type=int, default=200)
    parser.add_argument('--chunk_chars', type=int, default=100000)  # ← 추가
    parser.add_argument('--min_w', type=int, default=4)            # ← 추가
    parser.add_argument('--only_hangul', action='store_true',
                        help='라벨이 한글(가-힣)로만 된 라인만 평가')
    parser.add_argument('--allow_space', action='store_true',
                        help='한글+공백만 허용')
    args = parser.parse_args()

    guard()

    npz = np.load(args.model, allow_pickle=True)

    if args.arch == 'softmax':
        M = load_softmax(npz)
        models = [M.get('C'), M.get('V'), M.get('T')]
        mC=mV=mT=None
    else:
        models=[None,None,None]
        mC = load_cnn(npz,'C',len(CHOSEONG))
        mV = load_cnn(npz,'V',len(JUNGSEONG))
        mT = load_cnn(npz,'T',len(JONGSEONG)-1)

    imgs, labs = index_split(args.test_dir)
    ldb = load_aihub_bbox(labs)
    img_map = {p.stem: p for p in imgs}
    total_labels = sum(len(v) for v in ldb.values())

    total_cer = 0.0
    total_lines = 0
    processed_lines = 0

    buf_imgs = []   # (32,32) float
    buf_feats = []  # HOG feats
    spans = []      # (a,b,ref) indices within current buffer

    for stem, items in ldb.items():
        ip = img_map.get(Path(stem).stem) or next((p for s,p in img_map.items() if s in stem or stem in s), None)
        if not ip: continue
        im = Image.open(ip).convert('RGB')
        for it in items:
            ref_text = it['text']
            if args.only_hangul:
                rgx = ONLY_HANGUL_SPACE if args.allow_space else ONLY_HANGUL
                if not rgx.match(ref_text):
                    # 비한글 라인 스킵 (원하면 카운터도 올려서 나중에 출력)
                    # skipped_non_hangul += 1
                    continue
            roi = crop_polygon(im, it['poly'], pad=2)
            gray = to_gray_np(roi)
            resized = resize_h(gray, out_h=32)
            chars = segment_chars(resized, min_w=args.min_w)
            if not chars: continue

            a = len(buf_feats) if args.arch=='softmax' else len(buf_imgs)
            if args.arch=='softmax':
                feats = [tiny_hog(ch) for ch in chars]
                buf_feats.extend(feats)
                b = len(buf_feats)
                cur_chars = b
            else:
                buf_imgs.extend(chars)
                b = len(buf_imgs)
                cur_chars = b
            spans.append((a,b,ref_text))
            processed_lines += 1

            if args.print_every and (processed_lines % args.print_every == 0):
                print(f"[eval] preproc lines={processed_lines} (chunk chars={cur_chars})")

            if cur_chars >= args.chunk_chars:
                tot, n = run_chunk_cer(args.arch, models, mC, mV, mT, buf_imgs, buf_feats, spans, args.batch)
                total_cer += tot; total_lines += n
                buf_imgs.clear(); buf_feats.clear(); spans.clear()
                print(f"[eval] flushed chunk → cum lines={total_lines}, cum CER={total_cer/max(1,total_lines):.4f}")

            if args.max_lines and processed_lines >= args.max_lines:
                break
        if args.max_lines and processed_lines >= args.max_lines:
            break

    # flush remainder
    if spans:
        tot, n = run_chunk_cer(args.arch, models, mC, mV, mT, buf_imgs, buf_feats, spans, args.batch)
        total_cer += tot; total_lines += n

    if total_lines>0:
        print(f"[eval] DONE lines={total_lines} / labels={total_labels} | CER={total_cer/total_lines:.4f}")
    else:
        print(f"[eval] No evaluable lines. (labels parsed: {total_labels}, images: {len(imgs)})")

if __name__ == '__main__':
    main()
