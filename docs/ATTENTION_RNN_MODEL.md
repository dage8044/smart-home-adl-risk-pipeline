# AttentionRNN 모델 설명서

## 1. 모델 목적

이 모델은 과거 일별 ADL 시계열을 입력받아 다음 날의 ADL duration percentage
벡터를 예측합니다. 실제값과 예측값의 차이는 anomaly score 계산에 사용합니다.

모델 자체는 응급사건을 직접 예측하지 않습니다. 응급사건 데이터가 준비된 경우에만
동일 encoder 위의 별도 `EmergencyRiskHead`를 학습해 emergency risk score를
산출합니다.

## 2. 입력 계약

| 항목 | 값 |
|---|---|
| 데이터 단위 | 사용자별 하루 |
| feature 단위 | activity별 duration percentage |
| 값 범위 | 0~100 |
| day boundary | 00:00:00~23:59:59 |
| window size | 15일 단위 window |
| encoder 입력 | 앞 14일 |
| 예측 target | 15번째 날 |
| 누락 activity | 0으로 채움 |
| feature 순서 | manifest에 고정 |

synthetic 검증 artifact의 feature 순서는 `Cook`, `Sleep`입니다. 다운로드한
CASAS 데이터로 논문 파라미터에 따라 학습한 41차원 feature order는
`artifacts/attention_rnn_casas_paper_keras/feature_order.json`에 고정되어 있습니다.

## 3. 구조

```text
X: [batch, 14, activity_dim]
  -> LSTM
  -> time-step attention
  -> context vector
  -> NextDayPredictionHead
  -> y_hat: [batch, activity_dim]
```

초기 baseline 설정:

| 항목 | 값 |
|---|---:|
| hidden dimension | 128 |
| LSTM layers | 1 |
| bidirectional | false |
| configured dropout | 0.2 |
| output activation | ReLU |

LSTM layer가 1개일 때 PyTorch의 recurrent dropout은 적용되지 않습니다.

논문 재현 모델은 별도 Keras 구현을 사용합니다.

```text
X: [batch, 14, 41]
  -> LSTM(61, return_sequences)
  -> Dropout(0.04)
  -> dot-product self-attention
  -> LSTM(61)
  -> Dropout(0.04)
  -> Dense(13) + ReLU + Dropout(0.04), 2회
  -> Dense(41) + ReLU
```

학습 조건과 결과는 `docs/CASAS_PAPER_TRAINING.md`를 참고합니다.

## 4. 모델 파일

| 파일 | 역할 |
|---|---|
| `encoder.pt` | LSTM과 attention encoder 가중치 |
| `prediction_head.pt` | 다음 날 ADL 예측 head 가중치 |
| `model_manifest.json` | 입력 계약, 구조, checksum, 사용 제한 |

두 가중치는 `state_dict` 형식입니다. 검증 명령:

```powershell
python scripts/07_verify_attention_rnn.py
```

이 명령은 SHA-256 checksum, state dict load, 출력 shape, attention 합을 확인합니다.

논문 재현 Keras artifact는 `model.keras`, `model.weights.h5` 형식이며 다음
명령으로 검증합니다.

```powershell
python scripts/09_verify_paper_attention_rnn.py
```

## 5. 학습

CASAS daily ADL을 사용자별 시간순으로 먼저 분리한 후 각 split 안에서 window를
생성합니다. 모델과 threshold에 필요한 통계값은 train set에서만 계산합니다.

```powershell
python scripts/01_build_casas_daily_adl.py --config configs/casas_base.yaml
python scripts/02_train_base_model.py --config configs/casas_base.yaml
```

loss는 MSE이며 출력 평가는 MSE와 MAE로 분리해 기록합니다.

## 6. 확장 head

- `NextDayPredictionHead`: 다음 날 ADL 예측 및 anomaly score의 기반
- `EmergencyRiskHead`: 응급사건 pre-event label 기반 risk score
- `PersonalizedPredictionHead`: encoder를 freeze한 사용자별 lightweight calibration

세 head의 출력은 의미가 다르므로 서로 같은 점수로 취급하지 않습니다.

## 7. 해석 제한

- attention score matrix는 query 날짜별로 과거 날짜를 참고한 상대적 가중치이며
  위험 원인이 아닙니다. 사용자 설명에는 날짜별 평균 등으로 집계해 사용합니다.
- anomaly score가 높아도 손님 방문이나 생활 일정 변화일 수 있습니다.
- emergency risk score는 위험 신호 보조값이며 의학적 진단이 아닙니다.
- `artifacts/attention_rnn/`은 synthetic fixture 검증용입니다.
- `artifacts/attention_rnn_casas_paper_keras/`은 실제 CASAS 다운로드본의 학습
  window에 3-fold 교차검증을 적용해 각 fold를 80 epochs 학습한 결과입니다.
- 논문의 정확한 fold index와 shuffle 규칙은 공개되지 않아 표준 shuffled KFold를
  재현 가정으로 사용했으며, 논문과 완전히 동일한 분할이라고 주장하지 않습니다.
