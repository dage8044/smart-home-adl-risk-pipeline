# ADL 기반 응급상황 조기경보 연구 모델 최종 보고서

## 1. 제출 개요

본 프로젝트는 CASAS 형태의 ADL 센서 데이터를 이용해 정상 생활 패턴을 학습하고,
생활 변화 anomaly를 탐지한 뒤 응급사건 데이터 기반 risk head와 사용자별
personalized head로 확장할 수 있는 AttentionRNN 연구 pipeline입니다.

## 2. 제출물

| 요구 산출물 | 위치 | 상태 |
|---|---|---:|
| AttentionRNN 모델 | `src/training/train_paper_attention_rnn_keras.py`, `artifacts/attention_rnn_casas_paper_keras/`, `artifacts/attention_rnn_casas_paper_conservative_improvement/` | 완료 |
| 개발 과정 문서 | `docs/DEVELOPMENT_PROCESS.md` | 완료 |
| 3단계 학습 및 alert rule 설명 | `docs/THREE_STAGE_PIPELINE_AND_ALERT_RULES.md` | 완료 |
| 설치 및 운영 설명서 | `docs/INSTALLATION_AND_OPERATION.md` | 완료 |
| 모델 설명서 | `docs/ATTENTION_RNN_MODEL.md` | 완료 |
| 논문 학습 재현서 | `docs/CASAS_PAPER_TRAINING.md` | 완료 |
| 제출용 목차 | `SUBMISSION.md` | 완료 |

## 3. 구현 범위

1. CASAS sensor event를 daily ADL duration percentage로 변환
2. 사용자별 temporal split 후 sliding window 생성
3. AttentionRNN next-day prediction 학습
4. prediction error와 activity deviation을 이용한 double-step anomaly detection
5. Ribboncare activity ontology 및 feature contract adapter
6. frozen encoder 기반 emergency risk head
7. frozen encoder 기반 personalized prediction head
8. anomaly/risk score 기반 offline alert candidate 생성

## 4. 핵심 구분

anomaly score는 생활 패턴이 평소와 얼마나 다른지를 나타냅니다. emergency risk
score는 실제 응급사건 pre-event label로 별도 학습한 head의 출력입니다.
따라서 anomaly를 곧바로 응급상황으로 해석하지 않습니다.

## 5. 검증

모델 artifact에는 SHA-256 checksum과 input contract를 포함했습니다.
`python scripts/09_verify_paper_attention_rnn.py`로 checksum, model load,
41차원 forward shape와 ReLU output contract를 추가 검증할 수 있습니다.

## 6. 결과 해석

초기 synthetic fixture 결과:

- base train/test MSE와 MAE: 0.0
- emergency window: 5개
- emergency positive/negative: 5/0
- personalization evaluation window: 2개
- offline alert candidate: 5개

이 수치는 synthetic fixture의 실행 확인 결과입니다. 특히 emergency data에
negative sample이 없으므로 accuracy 1.0은 분류 성능 근거가 아닙니다.

추가로 다운로드한 CASAS `hh101~hh130` labeled data를 논문 방식으로 전처리하고
41차원 Keras AttentionRNN을 학습했습니다. 논문 조건인 Adam, learning rate 0.1,
batch size 128, 80 epochs를 적용하고 학습 window에 3-fold 교차검증을 수행했습니다.

| 항목 | 재현 결과 | 논문 보고 |
|---|---:|---:|
| validation MSE | 9.3191 ± 2.3439 | 공개되지 않음 |
| validation MAE | 0.9170 ± 0.0451 | 공개되지 않음 |
| test MSE | 7.1578 ± 0.3084 | 4.38 ± 0.37 |
| test MAE | 0.8585 ± 0.0433 | 0.78 ± 0.04 |

최종 model과 실행 metadata는
`artifacts/attention_rnn_casas_paper_keras/`에 보관합니다. 논문보다 높은 MSE는
다운로드 snapshot의 일수 차이, 공개되지 않은 fold index와 shuffle 규칙, attention
세부 구현 차이가 남아 있습니다. 최종 artifact는 미래 test 결과가 아니라 validation
MSE가 가장 낮은 fold 1을 선택했으며, 해당 test MSE/MAE는 7.0725/0.8782입니다.

추가로 validation 이후 window와 겹치는 직전 14개 window를 학습에서 제외하는
사용자별 purged temporal 3-fold를 적용했습니다. 이 보수적 평가의 test MSE는
`10.0191 ± 1.7104`, test MAE는 `0.9431 ± 0.0526`입니다. shuffled KFold보다
성능은 낮지만 시간 중복을 제거한 일반화 위험 점검값으로 함께 보존합니다.

MSE 차이 감사 결과, 현재 test의 최근 14일 평균 baseline은 MSE `4.6000`이며
저장 모델은 target보다 0 예측이 과도했습니다. 논문에 기술된 test-set Optuna 및
early stopping 조건을 진단용으로 적용하고 learning rate를 `0.01`로 낮추면
MSE `4.3545`가 나왔지만 독립 test 평가가 아니므로 공식 성능으로 채택하지
않았습니다. 자세한 근거는 `docs/CASAS_PAPER_TRAINING.md`에 통합했습니다.
즉 본 프로젝트의 strict reproduction은 논문 구조와 공개 파라미터 재현이며,
저자들의 Optuna 하이퍼파라미터 최적화 과정 전체를 재현한 것은 아닙니다.

이 원인 분석을 반영해 test를 후보 선택에 사용하지 않는 교정 학습 경로도
추가했습니다. 출력 bias를 fold train target 평균으로 초기화하고 learning rate
5개를 train 내부 3-fold에서 비교한 결과 `0.003`이 선택되었습니다. 전체 train
재학습 후 future test MSE/MAE는 `5.6760/0.6853`이었고, prediction zero rate는
기존 `83.1%`에서 `63.2%`로 감소했습니다. 출력 붕괴는 완화됐지만 MSE는
rolling mean baseline `4.6000`보다 높으므로 운영 또는 최종 성능 모델로
채택하지 않습니다. 모델과 근거 자료는
`artifacts/attention_rnn_casas_corrected_keras/`에 보관합니다.

논문 구조에서 크게 벗어나지 않는 추가 개선으로는 `출력 bias 초기화 +
train-only learning rate 선택 + purged temporal validation + early stopping`을
적용했습니다. 선택된 설정은 learning rate `0.01`, 최종 `26 epochs`였고,
future test MSE/MAE는 `5.4634/0.6612`입니다. 기존 교정판보다 좋아졌지만
rolling baseline은 여전히 이기지 못했습니다. 최종 artifact는
`artifacts/attention_rnn_casas_paper_conservative_improvement/`에 보관합니다.

## 7. 한계

- Ribboncare 단계는 synthetic fixture를 사용했습니다.
- CASAS 다운로드본은 논문 보고 수치와 전체 일수 및 window 수가 소폭 다릅니다.
- 논문의 실제 3-fold index와 정확한 Keras attention 구현은 공개되지 않았습니다.
- 본문 80 epochs와 보충자료의 early stopping/150 epochs 설명이 일치하지 않습니다.
- 실제 Ribboncare schema와 activity ontology는 검증되지 않았습니다.
- pre-event binary label은 D-30과 D-1의 차이를 충분히 표현하지 못합니다.
- AUPRC, AUROC, event-level recall, false alarm rate는 실제 양성/음성 데이터가
  확보된 뒤 평가해야 합니다.
- 운영 알림 발송과 의료 진단 기능은 범위에 포함되지 않습니다.
- offline alert candidate는 검토 후보 파일이며 실제 발송 기능이 아닙니다.

## 8. 결론

AttentionRNN 모델과 ADL 전처리, anomaly detection, emergency/personalization
확장 구조를 실행 가능한 연구 pipeline으로 구현했습니다. 모델 코드, 검증용
가중치, 개발 과정, 설치 및 운영 절차를 GitHub 제출 단위로 정리했습니다.

실제 연구 성능 평가는 데이터 권한과 윤리 승인, schema 검증, event provenance,
정상 비교군 확보 이후에 수행해야 합니다.
