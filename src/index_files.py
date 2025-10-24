from pathlib import Path

IMG_EXTS = [".png", ".jpg", ".jpeg"]

def index_split(root):
    p = Path(root)
    imgs = sorted([x for ext in IMG_EXTS for x in p.glob(f"*_4PR_*{ext}")])
    labs = sorted([*p.glob("*_4PR_*.json")])
    return imgs, labs

def find_image_for_stem(dir_path, stem):
    p = Path(dir_path)
    for ext in IMG_EXTS:
        cand = p / f"{stem}{ext}"
        if cand.exists():
            return cand
    for ext in IMG_EXTS:
        got = list(p.glob(f"*{stem}*{ext}"))
        if got:
            return got[0]
    return None
