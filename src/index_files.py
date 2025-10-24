from pathlib import Path

def index_split(root):
    p = Path(root)
    imgs = sorted([*p.glob("*_4PR_*.jpg"), *p.glob("*_4PR_*.jpeg"), *p.glob("*_4PR_*.png")])
    labs = sorted([*p.glob("*_4PR_*.json"), *p.glob("*_4PR_*.txt"), *p.glob("*_4PR_*.tsv")])
    return imgs, labs
