# 런타임에서 금지 라이브러리 감지하여 에러 발생
BANNED = [
    "torch","tensorflow","keras","jax","flax","mxnet","paddle","mindspore",
    "oneflow","megengine","tinygrad","trax",
]

def main():
    import importlib
    bad = []
    for name in BANNED:
        try:
            importlib.import_module(name)
            bad.append(name)
        except Exception:
            pass
    if bad:
        raise SystemExit(f"[NO-DL-GUARD] 딥러닝 라이브러리 발견: {bad}. 사용 금지!")
    print("[NO-DL-GUARD] 통과: 딥러닝 라이브러리 미검출.")

if __name__ == "__main__":
    main()
