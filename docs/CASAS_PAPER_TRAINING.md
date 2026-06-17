# CASAS 논문 AttentionRNN 학습 재현

## 1. 목적

논문에서 공개한 모델 구조와 학습 파라미터를 실제 CASAS labeled data에 적용해
다음 날 ADL duration percentage 벡터를 예측합니다. 출력은 anomaly score를
계산하기 위한 next-day prediction이며 emergency risk score가 아닙니다.

## 2. 논문에서 확인한 조건

| 구분 | 값 |
|---|---:|
| window size | 15일 |
| 모델 입력 | 앞 14일 |
| 예측 target | 15번째 날 |
| LSTM layer | 2 |
| LSTM neuron | 61 |
| feed-forward layer | 3 |
| feed-forward neuron | 13 |
| dropout | 0.04 |
| optimizer | Adam |
| learning rate | 0.1 |
| beta1 / beta2 | 0.9 / 0.999 |
| loss | MSE |
| batch size | 128 |
| epoch | 80 |
| 평가 방식 | 학습 window 3-fold 교차검증 |
| 출력 activation | ReLU |

본문은 80 epochs를 명시합니다. 보충자료에는 early stopping 100과 150 epochs
관련 설명도 있어 서로 완전히 일치하지 않습니다. 이 구현은 본문의 고정
`80 epochs`를 우선합니다.

## 3. 구현

```text
[batch, 14, 41]
  -> Keras LSTM(61, return_sequences=True)
  -> Dropout(0.04)
  -> dot-product self-attention
  -> Keras LSTM(61)
  -> Dropout(0.04)
  -> Dense(13) + ReLU + Dropout(0.04), 2회
  -> Dense(41) + ReLU
```

학습은 논문에 명시된 Keras와 일반적인 TensorFlow backend를 사용합니다.

## 4. 재현 가정

원문만으로 확정할 수 없는 항목은 다음처럼 고정했습니다.

- 사용자별 chronological 70/30 split 후, 1,165개 학습 window에만
  `KFold(n_splits=3, shuffle=True, random_state=42)`를 적용합니다.
- 논문의 실제 fold index와 shuffle 규칙은 공개되지 않아 위 KFold 설정은 명시적인
  재현 가정입니다.
- 미래 30% test window는 fold 생성, 학습, validation, 모델 선택에서 제외합니다.
- Figure 5의 vector attention block과 Vaswani 인용을 근거로 Keras dot-product
  self-attention을 사용합니다.
- feed-forward 3층은 13-unit hidden layer 2개와 41-unit output layer로 구현합니다.
- dropout 0.04는 각 LSTM과 feed-forward hidden layer 뒤에 적용합니다.
- validation MSE가 가장 낮은 fold를 최종 artifact로 보존하며 test metric은
  모델 선택에 사용하지 않습니다.

## 5. 실행

```powershell
python scripts/00_prepare_casas_paper_data.py `
  --config configs/casas_paper_preprocessing.yaml

$env:KERAS_BACKEND="tensorflow"
python scripts/08_train_paper_attention_rnn.py `
  --config configs/casas_paper_preprocessing.yaml
```

출력은 `outputs/casas_paper_attention_rnn_tensorflow/`에 저장됩니다.

## 6. 실제 학습 결과

2026년 6월 12일, Keras 3.14.1, TensorFlow 2.21.0 CPU 환경에서 각 fold를
80 epochs 학습했습니다.

| fold | train/validation window | validation MSE | test MSE | test MAE |
|---:|---:|---:|---:|---:|
| 1 | 776/389 | 6.0991 | 7.0725 | 0.8782 |
| 2 | 777/388 | 11.6104 | 6.8301 | 0.7984 |
| 3 | 777/388 | 10.2478 | 7.5710 | 0.8989 |
| 평균 ± 표준편차 | - | 9.3191 ± 2.3439 | 7.1578 ± 0.3084 | 0.8585 ± 0.0433 |
| 논문 보고 | - | 공개되지 않음 | 4.38 ± 0.37 | 0.78 ± 0.04 |

현재 결과는 논문 보고값보다 MSE가 높습니다. 전처리 Table 3 공개값 12개는 모두
재현됐지만, 다운로드 snapshot은 2,276일로 논문의 2,245일과 다르고 train/test
window도 각각 1,165/344로 논문의 1,145/337과 다릅니다. 공개되지 않은 fold
index, shuffle 규칙, attention 세부 구현도 차이 원인이 될 수 있습니다.

추가 감사 결과 현재 데이터의 최근 14일 평균 baseline은 test MSE `4.60`으로
선택된 fold 모델보다 좋았습니다. 보충자료는 test 성능 기반 Optuna 최적화,
early stopping patience 100, 150 epochs 이후 loss를 설명하지만 본문은 80 epochs를
명시합니다. test를 validation으로 사용하고 learning rate를 `0.01`로 낮춘 진단
실험에서는 MSE `4.35`가 나왔으나 독립 평가가 아니므로 공식 결과로 채택하지
않습니다. 따라서 본 저장소의 strict reproduction은 논문 구조와 공개 파라미터
재현이며, 저자들의 Optuna 하이퍼파라미터 최적화 과정 전체를 재현한 것은
아닙니다.

표준 KFold는 겹치는 sliding window를 무작위 분할하므로 내부 train/validation
window가 일부 원본 날짜를 공유할 수 있습니다. 이는 논문 fold 구성이 비공개인
상태에서 선택한 재현 가정이며, 미래 30% test 구간은 완전히 분리되어 있습니다.
논문 수치에 맞추기 위한 임의 데이터 삭제나 test 기반 선택은 하지 않았습니다.

### Purged temporal 추가 평가

겹치는 sliding window의 날짜 공유와 validation 이후 정보 사용을 제거하기 위해
사용자별 expanding-window 3-fold를 추가했습니다. validation 직전 14개 window를
purge한 결과는 test MSE `10.0191 ± 1.7104`, test MAE
`0.9431 ± 0.0526`입니다. 이는 논문 fold 재현값이 아니라 더 보수적인 일반화
점검값입니다.

## 7. 최종 artifact

`artifacts/attention_rnn_casas_paper_keras/`에는 다음 파일이 있습니다.

- `model.keras`: validation MSE가 가장 낮은 fold 1 전체 모델
- `model.weights.h5`: fold 1 가중치
- `feature_order.json`: 고정 41차원 feature 순서
- `fold_metrics.csv`: fold별 validation/test 결과
- `metrics.json`: 구조, 파라미터, 결과, 재현 가정
- `model_manifest.json`: 입력 계약과 SHA-256 checksum

검증:

```powershell
python scripts/09_verify_paper_attention_rnn.py
```

## 8. 참고

- 논문 본문: <https://link.springer.com/article/10.1007/s11517-025-03308-y>
- Springer 보충자료:
  <https://static-content.springer.com/esm/art%3A10.1007%2Fs11517-025-03308-y/MediaObjects/11517_2025_3308_MOESM1_ESM.pdf>
