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

## 빠른 실행

```bash
# DL 금지 가드 (금지 라이브러리 설치/임포트 시 즉시 중단)
python -m src.no_dl_guard

# 인덱싱/라벨 확인(샘플 통계 출력)
python -m src.train --mode inspect --train_dir ./data/train

# 교차검증(Training 내부에서만)
python -m src.train --mode cv --train_dir ./data/train --folds 5

# 최종 학습(Training 전체로) 후 모델 저장
python -m src.train --mode fit --train_dir ./data/train --out model_np.npz

# 최종 평가(Validation만)
python -m src.eval --model model_np.npz --test_dir ./data/test
```

## 구조

```
mocr_np/
  src/
    no_dl_guard.py
    index_files.py
    parse_labels.py
    preprocess.py
    segment.py
    features.py
    model_np.py
    train.py
    eval.py
```

## 주의
- Torch/TF/JAX/Keras 등 **딥러닝 라이브러리 사용 금지**.
- OpenCV 미사용(순수 Numpy/Pillow). 필요 시 직접 구현(Otsu, 투영, HOG 등).
- 예제 코드는 **구조 참고용**만. 실제 학습/추론 로직은 본 저장소 코드 사용.
