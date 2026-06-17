# 3단계 학습 구조와 Offline Alert Rule

## 1. 설계 관점

초기 목표는 CASAS 논문 구조를 그대로 "응급상황 예측 모델"로 부르는 것이 아니라,
ADL 기반 정상 패턴 학습을 출발점으로 삼아 Ribboncare 응급사건 데이터와 개인화
기준을 단계적으로 결합하는 것이었다.

따라서 전체 구조는 다음처럼 분리했다.

```text
Stage 1. 공통 ADL encoder
  CASAS/Ribboncare daily ADL sequence
  -> next-day ADL prediction
  -> anomaly score

Stage 2. Emergency risk head
  frozen encoder
  + emergency pre-event windows
  -> emergency risk score

Stage 3. Personalized head
  frozen encoder
  + recent user history
  -> personalized next-day prediction
  -> personalized anomaly score

Offline alert candidate
  anomaly score + emergency risk score
  -> review candidate CSV
```

핵심은 `anomaly score`와 `emergency risk score`를 섞지 않는 것이다. Anomaly는
"평소와 다르다"는 신호이고, emergency risk는 실제 응급사건 전 데이터와 연결된
별도 head의 출력이다.

## 2. Stage 1: 공통 ADL Encoder

### 생각한 이유

논문에서 직접 가져올 수 있는 것은 응급사건 예측 결론이 아니라, 다음 절차다.

1. 센서 event를 activity segment로 병합
2. 하루 단위 activity duration percentage vector 생성
3. 과거 14일 ADL sequence로 다음 날 ADL vector 예측
4. 예측 오차와 activity deviation으로 anomaly 탐지

이 구조는 응급 label 없이도 학습할 수 있으므로, Ribboncare 응급 데이터가 아직
완전히 준비되지 않은 상황에서 기반 모델로 쓰기 적합하다.

### 구현 방식

주요 구현:

- `src/data/daily_adl_builder.py`
- `src/data/window_dataset.py`
- `src/models/attention_rnn_encoder.py`
- `src/models/base_predictor.py`
- `src/anomaly/double_step_detector.py`
- `scripts/01_build_casas_daily_adl.py`
- `scripts/02_train_base_model.py`
- `scripts/03_detect_anomalies.py`

입력과 출력:

```text
입력: [user_id, date, activity percentage columns]
window: 과거 14일
target: 다음 날 1일
출력: next-day ADL prediction, prediction error, anomaly candidate
```

Anomaly rule은 train set에서 계산한 error 통계와 activity 분포를 기준으로 한다.
test set 값으로 threshold를 맞추지 않는다.

## 3. Stage 2: Ribboncare Adapter와 Emergency Risk Head

### 생각한 이유

Ribboncare 데이터가 CASAS와 의미론적으로 유사하고 activity label이 있다고
가정하면, 동일한 day-level duration percentage vector로 변환할 수 있다. 다만
encoder 재사용은 activity 의미, feature order, input dimension, day boundary,
unit/scale이 맞을 때만 허용해야 한다.

응급사건 데이터가 추가되면 학습 목표가 바뀐다.

```text
Stage 1 목표:
과거 ADL sequence -> 다음 날 ADL vector 예측

Stage 2 목표:
응급사건 전 ADL sequence -> emergency risk score
```

그래서 encoder 전체를 다시 흔들지 않고, 우선 frozen encoder 위에 binary risk
head를 붙이는 방식으로 구현했다.

### 구현 방식

Ribboncare adapter:

- `src/data/ribboncare_loader.py`
- `src/data/ribboncare_adapter.py`
- `scripts/04_build_ribboncare_daily_adl.py`
- `configs/ribboncare_adapter.yaml`

Emergency risk:

- `src/data/emergency_dataset.py`
- `src/models/emergency_model.py`
- `src/models/heads.py`
- `src/training/finetune_emergency.py`
- `scripts/05_finetune_emergency.py`
- `configs/emergency_finetune.yaml`

Emergency label baseline:

```text
label = 1:
  target_date가 emergency event의 pre-event window 안에 있고
  event_date 이전인 경우

label = 0:
  위 조건에 해당하지 않는 normal window

post-event:
  exclude_post_event=true이면 학습에서 제외
```

기록 metadata:

- `event_date`
- `event_type`
- `days_before_event`
- `window_start_date`
- `window_end_date`
- `sampling_source`
- `is_post_event_excluded`

출력:

```text
outputs/emergency/emergency_head.pt
outputs/emergency/risk_scores.csv
outputs/emergency/metrics.json
```

주의할 점은 1차 baseline의 binary label이 D-30과 D-1의 위험 차이를 충분히 표현하지
못한다는 것이다. 실제 연구 단계에서는 days-to-event 기반 label, event-level
recall, false alarm rate, AUPRC/AUROC가 필요하다.

## 4. Stage 3: Personalization

### 생각한 이유

독거노인 ADL은 개인별 생활 패턴 차이가 크다. 하지만 최근 30일 데이터와 window
size 15 조건에서는 생성 가능한 sample 수가 적다. 그래서 full model adaptation은
overfitting 위험이 크다고 보고, encoder는 freeze하고 personalized head만 학습하는
lightweight calibration으로 제한했다.

### 구현 방식

주요 구현:

- `src/models/personalized_model.py`
- `src/training/finetune_personal.py`
- `scripts/06_finetune_personal.py`
- `configs/personalization.yaml`

적용 gate:

```text
1. 최근 personalization_days만 선택
2. window 생성
3. 최소 train window와 validation window 수 확인
4. encoder freeze
5. personalized head만 학습
6. held-out future windows에서 base model과 personalized model 비교
7. personalized_mse < base_mse일 때만 personalization_applied=true
```

출력:

```text
outputs/personalization/{user_id}/personalized_head.pt
outputs/personalization/{user_id}/before_after_metrics.json
outputs/personalization/{user_id}/personalized_predictions.csv
```

개인화는 anomaly score의 prediction error 분포를 바꿀 수 있으므로, 실제 적용 시
false alarm rate와 event-level recall을 함께 봐야 한다.

## 5. Offline Alert Candidate Rule

### 생각한 이유

운영 알림 발송은 현재 범위에서 제외했다. 하지만 모델 값에 따라 관리자가 확인할
후보를 만들 수 있는 구조는 필요하다. 그래서 실제 전송 없이 CSV로만 남기는
`offline alert candidate`를 구현했다.

이 단계는 "알림 발송"이 아니라 "검토 후보 생성"이다.

### 구현 방식

주요 구현:

- `src/alert/offline_alert_candidates.py`
- `scripts/16_build_offline_alert_candidates.py`
- `configs/offline_alert_candidates.yaml`

입력:

```text
outputs/anomalies/anomalies.csv
outputs/emergency/risk_scores.csv
```

기본 threshold:

```yaml
emergency_risk_threshold: 0.7
high_emergency_risk_threshold: 0.85
combined_risk_threshold: 0.5
combined_zscore_threshold: 1.0
allow_anomaly_only: true
```

Alert candidate rule:

```text
risk_rule_triggered:
  risk_score >= emergency_risk_threshold

anomaly_rule_triggered:
  is_anomaly == true
  and allow_anomaly_only == true

combined_rule_triggered:
  risk_score >= combined_risk_threshold
  and z_score >= combined_zscore_threshold

alert_candidate:
  risk_rule_triggered
  or anomaly_rule_triggered
  or combined_rule_triggered
```

Severity rule:

```text
high:
  risk_score >= high_emergency_risk_threshold
  or risk_rule_triggered and anomaly_rule_triggered

medium:
  risk_rule_triggered
  or combined_rule_triggered

low:
  anomaly_rule_triggered only

none:
  alert_candidate == false
```

모든 출력 row에는 다음 상태가 붙는다.

```text
dispatch_status = not_dispatched_offline_review_only
```

출력:

```text
outputs/offline_alerts/offline_alert_scores.csv
outputs/offline_alerts/offline_alert_candidates.csv
outputs/offline_alerts/offline_alert_summary.json
```

샘플 fixture에서는 9개 row 중 5개가 candidate로 생성되었다. 이는 pipeline 동작
확인용 결과이며 실제 성능 지표가 아니다.

## 6. 운영 전 필요한 것

실제 서비스 알림으로 전환하려면 다음이 추가로 필요하다.

- 실제 Ribboncare schema와 ontology 검증
- 응급 event provenance 확인
- normal comparison period와 negative sample rule 확정
- threshold validation
- false alarm rate 측정
- event-level recall 측정
- 보호자/관리자 알림 승인 gate
- 개인정보, 보존 기간, 접근 권한, IRB/ethics 검토

현재 구현은 연구용 pipeline이며 의료 진단이나 자동 알림 서비스가 아니다.
