# mocr_np — Numpy/Pillow OCR Baseline (No DL libs)

**목표:** AI-Hub 손글씨 OCR 과제에서 `_4PR_`(수집매체: 종이, 내용: 자유필사) 샘플만 사용하여
딥러닝 라이브러리 없이(Numpy/Pillow만) 베이스라인을 구축합니다.

## 데이터 준비 (문제에서 지정한 방법 그대로)

```bash
# 레이블
unzip -j TL.zip "*_4PR_*" -d ./data/train
unzip -j VL.zip "*_4PR_*" -d ./data/test

# 이미지
unzip -j TS6.zip "*_4PR_*" -d ./data/train
unzip -j TS7.zip "*_4PR_*" -d ./data/train
unzip -j TS8.zip "*_4PR_*" -d ./data/train
unzip -j VS.zip  "*_4PR_*" -d ./data/test
```

> **규정:** 튜닝/교차검증은 반드시 `./data/train`(=1.Training)에서만.  
> `./data/test`(=2.Validation)는 오직 최종 성능 측정(CER/WER) 용도로 한 번만 사용.

## 설치

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```