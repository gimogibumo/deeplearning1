import numpy as np
from PIL import Image
from .preprocess import binarize
from numpy.lib.stride_tricks import sliding_window_view

def _h_smooth(x, k=7):
    if k <= 1: return x
    w = np.ones(k, dtype=np.float32)/k
    return np.convolve(x, w, mode='same')

def _h_closing(bw, k=3):
    """
    bw: 0/1 (1=bg). 수평(가로) 1×k closing = (dilation ∘ erosion).
    sliding_window_view를 axis=1(너비)으로만 사용하여 안전하게 구현.
    반환도 0/1 (1=bg)
    """
    pad = k // 2

    # 1) dilation (최대값 필터)
    ink = 1 - bw                                               # ink=1
    padded = np.pad(ink, ((0, 0), (pad, pad)), mode='constant')
    win = sliding_window_view(padded, window_shape=k, axis=1)  # (H, W, k)
    dil = win.max(axis=-1)                                     # (H, W)

    # 2) erosion (최소값 필터)
    padded2 = np.pad(dil, ((0, 0), (pad, pad)), mode='constant')
    win2 = sliding_window_view(padded2, window_shape=k, axis=1) # (H, W, k)
    er = win2.min(axis=-1)                                      # (H, W)

    return 1 - er                                              # back to 1=bg

def segment_chars(gray32xW: np.ndarray, min_w: int = 6, min_gap: int = 3,
                  smooth_k: int = 7, cut_pct: float = 55.0):
    # 1) 이진화 + 수평 클로징 → 끊김 완화
    bw = binarize(gray32xW)          # 1=bg, 0=ink
    # bw = _h_closing(bw, k=3)
    inv = 1 - bw                     # ink=1

    # 2) 세로 투영 + 스무딩
    proj = inv.sum(axis=0).astype(np.float32)
    proj = _h_smooth(proj, k=smooth_k)

    # 3) 낮은 잉크(여백) 컷 감지 + 짧은 컷 무시
    th = np.percentile(proj, cut_pct)
    is_cut = proj < th
    cut_runs, inside, st = [], False, 0
    for i, c in enumerate(is_cut):
        if c and not inside: inside, st = True, i
        if (not c) and inside:
            if i-st >= min_gap: cut_runs.append((st, i))
            inside = False
    if inside and len(is_cut)-st >= min_gap:
        cut_runs.append((st, len(is_cut)))

    # 4) 컷 보어 → 문자 후보, 좁은 것 합치기 / 넓은 것 분할
    W = len(is_cut)
    bounds, prev = [], 0
    for a,b in cut_runs:
        if a - prev >= min_w: bounds.append((prev, a))
        prev = b
    if W - prev >= min_w: bounds.append((prev, W))

    # 폭 통계로 후처리
    if bounds:
        widths = np.array([b-a for a,b in bounds], dtype=np.int32)
        med = int(np.median(widths))
        merged = []
        i = 0
        while i < len(bounds):
            a,b = bounds[i]
            w = b-a
            # 너무 좁으면 다음과 병합
            if w < max(6, med//2) and i+1 < len(bounds):
                nb = bounds[i+1][1]
                merged.append((a, nb))
                i += 2
                continue
            # 너무 넓으면 내부 최소지점으로 1회 분할
            if w > int(2.2*med):
                seg = proj[a:b]
                if len(seg) > 2*min_w:
                    # 내부 최소 위치로 분할
                    rel = np.argmin(seg[min_w:-min_w]) + min_w
                    merged.append((a, a+rel))
                    merged.append((a+rel, b))
                else:
                    merged.append((a,b))
            else:
                merged.append((a,b))
            i += 1
        bounds = merged

    # 5) 리사이즈/정규화
    chars = []
    for (a,b) in bounds:
        ch = gray32xW[:, a:b]
        arr = (ch - ch.min())/(ch.max()-ch.min()+1e-6)*255.0
        pil = Image.fromarray(arr.astype(np.uint8))
        pil = pil.resize((32,32), resample=Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32)
        arr = (arr - arr.mean())/(arr.std()+1e-6)
        chars.append(arr)
    return chars
