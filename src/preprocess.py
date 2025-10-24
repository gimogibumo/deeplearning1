import numpy as np
from PIL import Image

def crop_polygon(img_pil: Image.Image, poly, pad: int = 2) -> Image.Image:
    """다각형의 bounding box만 잘라내는 단순 버전 (원근/회전 미보정)."""
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, y0 = int(max(0, min(xs)-pad)), int(max(0, min(ys)-pad))
    x1, y1 = int(min(img_pil.width, max(xs)+pad)), int(min(img_pil.height, max(ys)+pad))
    return img_pil.crop((x0, y0, x1, y1))

def to_gray_np(img_pil: Image.Image) -> np.ndarray:
    return np.asarray(img_pil.convert('L'), dtype=np.float32)

def resize_h(img_gray: np.ndarray, out_h: int = 32) -> np.ndarray:
    h, w = img_gray.shape
    new_w = max(8, int(w * out_h / max(1, h)))
    pil = Image.fromarray(img_gray.astype(np.uint8))
    pil = pil.resize((new_w, out_h), resample=Image.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32)
    # zero-mean, unit-std
    arr = (arr - arr.mean()) / (arr.std() + 1e-6)
    return arr

def otsu_threshold(gray_u8: np.ndarray) -> int:
    hist, _ = np.histogram(gray_u8, bins=256, range=(0,256))
    total = gray_u8.size
    sum_total = np.dot(np.arange(256), hist)
    sumB, wB, wF, varMax, threshold = 0.0, 0.0, 0.0, 0.0, 0
    for t in range(256):
        wB += hist[t]
        if wB == 0: 
            continue
        wF = total - wB
        if wF == 0: 
            break
        sumB += t * hist[t]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF
        varBetween = wB * wF * (mB - mF) ** 2
        if varBetween > varMax:
            varMax, threshold = varBetween, t
    return threshold

def binarize(gray_norm: np.ndarray) -> np.ndarray:
    # gray_norm is roughly standardized; rescale to [0,255] for Otsu
    g = gray_norm
    g = (g - g.min()) / (g.max() - g.min() + 1e-6) * 255.0
    g8 = g.astype(np.uint8)
    th = otsu_threshold(g8)
    return (g8 > th).astype(np.uint8)  # 1=bg, 0=ink 아님에 주의
