import numpy as np

def vertical_projection(binary: np.ndarray) -> np.ndarray:
    # binary: 0/1 with 1 as foreground? Our binarize returns 1 for bg, so invert.
    inv = 1 - binary  # ink=1
    return inv.sum(axis=0)

def segment_chars(gray32xW: np.ndarray, min_w: int = 4):
    # 입력은 정규화된 회색(32xW). 이진화는 외부에서.
    # 여기서는 간단히 평균 기반으로 cut: 투영 값이 낮은 지점들을 간격으로 가정
    from .preprocess import binarize
    bw = binarize(gray32xW)
    proj = vertical_projection(bw)
    th = 0.1 * proj.max()
    cuts = proj < th

    bounds = []
    inside = False; start = 0
    for i, c in enumerate(cuts):
        if c and not inside:
            inside = True; start = i
        if (not c) and inside:
            bounds.append((start, i))
            inside = False
    if inside:
        bounds.append((start, len(cuts)-1))

    chars = []
    for a,b in bounds:
        if b - a >= min_w:
            ch = gray32xW[:, a:b]
            # resize to 32x32 via numpy/Pillow
            from PIL import Image
            import numpy as np
            pil = Image.fromarray(((ch - ch.min())/(ch.max()-ch.min()+1e-6)*255.0).astype(np.uint8))
            pil = pil.resize((32,32), resample=Image.BILINEAR)
            arr = np.asarray(pil, dtype=np.float32)
            arr = (arr - arr.mean())/(arr.std()+1e-6)
            chars.append(arr)
    return chars
