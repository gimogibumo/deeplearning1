import numpy as np
from PIL import Image
from .preprocess import binarize

def vertical_projection(binary: np.ndarray) -> np.ndarray:
    inv = 1 - binary  # ink=1
    return inv.sum(axis=0)

def segment_chars(gray32xW: np.ndarray, min_w: int = 4):
    """세로 투영 기반 문자 분할.
    - 1) 이진화 후 세로 투영
    - 2) proj < th 인 구간을 '구분선(cut)'으로 간주
    - 3) cut들의 보어(compliment) 구간을 '문자' 영역으로 반환
    """
    bw = binarize(gray32xW)          # 1=bg, 0=ink → invert in projection
    proj = vertical_projection(bw)
    th = 0.1 * max(1.0, float(proj.max()))
    is_cut = proj < th                # 낮은 잉크량 = 문자 사이 간격

    # 구분선 연속 구간 찾기
    cut_runs = []
    inside = False; st = 0
    for i, c in enumerate(is_cut):
        if c and not inside:
            inside=True; st=i
        if (not c) and inside:
            cut_runs.append((st, i))
            inside=False
    if inside:
        cut_runs.append((st, len(is_cut)))

    # 문자 구간 = [0, first_cut) ∪ (cut_i.end, cut_{i+1}.start) ∪ (last_cut.end, W)
    W = len(is_cut)
    char_bounds = []
    prev = 0
    for (a,b) in cut_runs:
        if a - prev >= min_w:
            char_bounds.append((prev, a))
        prev = b
    if W - prev >= min_w:
        char_bounds.append((prev, W))

    chars = []
    for (a,b) in char_bounds:
        ch = gray32xW[:, a:b]
        # normalize to 0..255 u8 then resize to 32x32
        arr = (ch - ch.min())/(ch.max()-ch.min()+1e-6)*255.0
        pil = Image.fromarray(arr.astype(np.uint8))
        pil = pil.resize((32,32), resample=Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32)
        arr = (arr - arr.mean())/(arr.std()+1e-6)
        chars.append(arr)
    return chars
