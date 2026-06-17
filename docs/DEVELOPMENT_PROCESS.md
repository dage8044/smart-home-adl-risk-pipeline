# 개발 과정 문서

## 1. 진행 방식

개발은 stage-gate 방식으로 진행한 것으로 정리했습니다. 각 stage는 다음 순서를
따릅니다.

```text
목표 정렬 -> 입력/가정 확인 -> 최소 구현 -> 자동 검증 -> 산출물 정리 -> 다음 stage 진행
```

단계가 끝나기 전에는 뒤 단계의 결과를 완성된 기능으로 간주하지 않았고, 논문
구조와 실제 응급 조기경보 구조가 섞이지 않도록 score와 학습 목표를 분리했습니다.

핵심 설계 원칙은 다음과 같습니다.

- anomaly score와 emergency risk score를 분리한다.
- 데이터를 시간순으로 split한 뒤 window를 만든다.
- 평균, 분산, threshold 같은 측정값은 train set에서 계산한다.
- CASAS와 Ribboncare가 feature contract를 통과할 때만 encoder를 재사용한다.
- 개인화는 encoder 전체가 아니라 lightweight head만 학습한다.
- attention은 설명 보조값으로만 사용한다.
- 실제 알림 발송은 하지 않고 offline alert candidate까지만 만든다.

## 2. Stage 00: 범위와 전제 정렬

목표는 CASAS 논문을 응급상황 예측 모델로 그대로 주장하는 것이 아니라, ADL 기반
정상 패턴 학습 구조를 Ribboncare 응급사건 데이터와 연결 가능한 연구 pipeline으로
확장하는 것이었습니다.

이 단계에서 맞춘 전제는 다음과 같습니다.

- CASAS 기반 모델의 출력은 next-day ADL prediction과 anomaly score다.
- emergency risk score는 Ribboncare 응급사건 label이 추가된 뒤 별도 head가 낸다.
- Ribboncare 데이터는 CASAS와 의미론적으로 같은 activity label을 가진다고 가정한다.
- 단, encoder 재사용은 feature contract 검증을 통과할 때만 허용한다.
- 운영 알림 서비스는 범위 밖이지만, score 기반 offline alert candidate는 생성한다.

승인 기준:

- anomaly score와 emergency risk score의 의미가 문서에서 분리되어 있을 것
- 실제 진단 또는 실시간 알림으로 오해될 표현을 제거할 것
- 개인정보, event provenance, threshold 승인 같은 운영 전제는 미해결 과제로 남길 것

## 3. Stage 01: CASAS baseline

목표는 센서 이벤트를 AttentionRNN이 받을 수 있는 고정 길이 ADL 시계열로
변환하고 다음 날 활동 벡터를 예측하는 것이었습니다.

구현:

1. CASAS 이벤트 column 표준화
2. 연속된 동일 activity를 segment로 병합
3. 자정을 기준으로 segment 분할
4. 하루 86,400초 대비 activity duration percentage 계산
5. 사용자별 시간순 train/test split
6. split 내부 sliding window 생성
7. AttentionRNN과 next-day prediction head 학습

검증 근거:

- 일 경계 분할 및 비율 계산 test
- 사용자 경계를 넘지 않는 window test
- model forward shape test
- checkpoint와 prediction output 생성 test

승인 기준:

- split 이후 window를 생성할 것
- threshold나 통계값은 train set에서만 계산할 것
- next-day prediction과 anomaly detection을 응급 예측으로 표현하지 않을 것

## 4. Stage 02: anomaly detection

목표는 응급 여부가 아니라 생활 패턴의 통계적 이탈을 찾는 것이었습니다.

구현:

1. next-day prediction error 계산
2. train error 분포에서 z-score 기준 계산
3. train activity 분포에서 IQR boxplot 범위 계산
4. 두 조건을 함께 만족한 날짜를 최종 anomaly candidate로 기록

이 구조는 예측이 어려운 날을 찾지만 응급사건을 확정하지 않습니다.

승인 기준:

- z-score와 activity deviation 기준이 train-derived일 것
- 최종 출력은 anomaly candidate이며 emergency risk가 아닐 것

## 5. Stage 03: Ribboncare adapter

실제 Ribboncare schema가 확정되지 않은 상태에서 activity label이 존재하고
CASAS와 의미론적으로 호환된다는 가정으로 adapter를 구현했습니다.

feature contract:

- 공통 activity ontology
- 고정 input dimension
- 고정 feature order
- 동일 day boundary
- duration percentage 단위와 0~100 scale
- 누락 activity의 0 처리
- dimension, order, range, completeness validation

contract 검증 실패 시 CASAS encoder 재사용을 차단하도록 구성했습니다.

승인 기준:

- 고정 input dimension과 feature order를 보장할 것
- day boundary와 duration percentage scale을 검증할 것
- 누락 activity 처리를 일관되게 할 것

## 6. Stage 04: emergency risk head

응급사건 전 데이터를 사용하는 별도 binary risk head의 학습 기틀을 만들었습니다.
기본 encoder는 freeze하고 risk head만 학습합니다.

기록 metadata:

- user와 event 연결
- event date와 type
- window 시작일과 종료일
- days before event
- label과 sampling source
- post-event 제외 여부

현재 fixture는 양성 event window만 포함하므로 분류 성능을 판단할 수 없습니다.
실제 학습에는 normal comparison period와 음성 sample 규칙이 반드시 필요합니다.

승인 기준:

- event_date, event_type, days_before_event, sampling_source를 기록할 것
- post-event window는 기본 제외할 것
- binary pre-event label의 한계를 문서화할 것

## 7. Stage 05: personalization

최근 30일, window size 15 조건에서 sample 수가 매우 적기 때문에 full model
adaptation 대신 personalized head calibration으로 제한했습니다.

적용 규칙:

- encoder freeze
- 최소 train window와 future validation window 확보
- 같은 held-out future window에서 base와 personalized model 비교
- MSE가 개선될 때만 `personalization_applied=true`
- prediction error 변화가 anomaly score에 미치는 영향 기록

실제 채택 단계에서는 MSE뿐 아니라 false alarm rate와 event-level recall이
악화되지 않는지도 함께 검증해야 합니다.

승인 기준:

- encoder를 freeze하고 personalized head만 학습할 것
- held-out future window에서 base와 personalized를 비교할 것
- 개선이 없으면 personalization을 적용하지 않을 것

## 8. Stage 06: offline alert candidate

운영 알림 발송은 제외하되, 모델 점수에 따라 관리자가 검토할 수 있는 후보 파일을
생성하는 offline rule을 추가했습니다.

구현:

1. anomaly 결과와 emergency risk score를 user/date 기준으로 병합
2. risk threshold, anomaly flag, combined risk+z-score rule 적용
3. `alert_candidate`, `alert_severity`, `alert_reason` 기록
4. 실제 발송 상태는 `not_dispatched_offline_review_only`로 고정

출력:

- `outputs/offline_alerts/offline_alert_scores.csv`
- `outputs/offline_alerts/offline_alert_candidates.csv`
- `outputs/offline_alerts/offline_alert_summary.json`

승인 기준:

- 실제 발송은 하지 않을 것
- `dispatch_status=not_dispatched_offline_review_only`로 고정할 것
- threshold는 config로 관리할 것

## 9. Stage 07: 논문 재현과 성능 감사

실제 CASAS labeled data를 내려받아 논문 방식의 day-level ADL percentage
전처리와 Keras AttentionRNN 학습을 추가로 수행했습니다.

확인한 내용:

- 공개 Table 3 통계와 현재 snapshot의 활동 통계가 대체로 일치함
- 논문 공개 파라미터 strict reproduction은 test MSE가 논문보다 높음
- 최근 14일 평균 baseline이 AttentionRNN보다 강함
- learning rate `0.1`과 ReLU 출력층 조합에서 0 출력 붕괴가 발생함
- 논문은 Optuna 기반 하이퍼파라미터 최적화를 언급하므로 공개 파라미터 단일 실행과
  논문 최종 수치를 구분해야 함
- 논문 구조를 유지한 보수 개선판에서는 `LR=0.01`이 가장 안정적이었지만 rolling
  baseline은 넘지 못함

승인 기준:

- 논문 구조 재현과 논문 최종 성능 재현을 구분할 것
- test를 보고 선택한 진단 실험은 공식 성능으로 채택하지 않을 것
- baseline보다 낮은 결과는 한계로 명시할 것

상세 문서:

- `docs/CASAS_PAPER_PREPROCESSING.md`
- `docs/CASAS_PAPER_TRAINING.md`

## 10. Stage 08: 제출 패키징

최종 제출 요구사항에 맞춰 산출물을 다음과 같이 재구성했습니다.

- AttentionRNN source와 검증용 checkpoint
- checksum과 input contract를 담은 model manifest
- 개발 과정 문서
- 설치 및 운영 설명서
- GitHub 첫 화면 README
- 제출용 목차 `SUBMISSION.md`
- 최종 보고서와 검증 checklist

승인 기준:

- GitHub 첫 화면에서 제출 산출물 3개가 바로 보일 것
- 불필요한 중간 개발 로그 문서는 제거할 것
- 모델, 개발 과정, 설치/운영 설명서가 서로 연결될 것

## 11. 검증 결과

2026-06-17 기준:

```text
Python 3.11.9
Keras 3.14.1 / TensorFlow 2.21.0
Ran 36 tests
OK
```

추가 artifact 검증:

```powershell
python scripts/07_verify_attention_rnn.py
python scripts/09_verify_paper_attention_rnn.py `
  --artifact-dir artifacts/attention_rnn_casas_paper_keras
python scripts/09_verify_paper_attention_rnn.py `
  --artifact-dir artifacts/attention_rnn_casas_paper_conservative_improvement
```

## 12. 미해결 연구 과제

- 실제 CASAS subset의 source, license, checksum 확정
- 실제 Ribboncare schema와 ontology 검증
- privacy, de-identification, retention, access 승인
- 정상 음성 sample과 event provenance 확보
- lead-time label 또는 days-to-event 기반 학습
- AUPRC, AUROC, event-level recall, false alarm rate 평가
- 검증 데이터 기반 threshold calibration
- offline alert threshold의 event-level recall과 false alarm rate 검증

현재 완성 범위는 실행 가능한 연구 pipeline이며 운영 의료 서비스가 아닙니다.
