# GitHub 제출 안내

본 저장소는 다음 세 가지 제출 산출물을 중심으로 구성되어 있습니다.

## 1. AttentionRNN 모델

모델 구현:

- `src/training/train_paper_attention_rnn_keras.py`
- `src/models/attention_rnn_encoder.py`
- `src/models/base_predictor.py`

주요 모델 artifact:

- `artifacts/attention_rnn_casas_paper_keras/`
- `artifacts/attention_rnn_casas_paper_conservative_improvement/`

모델 설명 문서:

- `docs/ATTENTION_RNN_MODEL.md`
- `docs/CASAS_PAPER_TRAINING.md`

핵심 설명:

CASAS ADL 데이터를 하루 단위 duration percentage vector로 변환하고, 과거 14일
시퀀스로 다음 날 41차원 activity vector를 예측하는 AttentionRNN 모델입니다.
이 출력은 emergency diagnosis가 아니라 next-day ADL prediction이며, 예측 오차를
기반으로 anomaly score를 계산합니다.

## 2. 개발 과정을 설명하는 문서

개발 과정 문서:

- `docs/DEVELOPMENT_PROCESS.md`
- `docs/THREE_STAGE_PIPELINE_AND_ALERT_RULES.md`

핵심 설명:

개발은 CASAS baseline, anomaly detection, Ribboncare adapter, emergency risk
head, personalization, offline alert candidate, 논문 재현 감사, 보수 개선 실험
순서로 진행했습니다. 세부 실행 로그는 남기지 않고, 최종 개발 과정과 판단 근거만
stage-gate 형식으로 `docs/DEVELOPMENT_PROCESS.md`에 요약했습니다.

## 3. 설치 및 운영 설명서

설치 및 운영 문서:

- `docs/INSTALLATION_AND_OPERATION.md`

핵심 설명:

Python 환경 구성, 데이터 배치, CASAS 전처리, AttentionRNN 학습, anomaly
detection, Ribboncare adapter, emergency risk head, personalization 실행 방법을
정리했습니다. 현재 시스템은 offline research tool이며 실제 알림 발송이나 의료
진단 기능은 포함하지 않습니다.

## 보조 제출 문서

최종 보고서:

- `FINAL_REPORT.md`

README:

- `README.md`

재현 한계와 alert rule은 `FINAL_REPORT.md`,
`docs/CASAS_PAPER_TRAINING.md`, `docs/THREE_STAGE_PIPELINE_AND_ALERT_RULES.md`에
통합했습니다.

## 검증 명령

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/09_verify_paper_attention_rnn.py `
  --artifact-dir artifacts/attention_rnn_casas_paper_keras
python scripts/09_verify_paper_attention_rnn.py `
  --artifact-dir artifacts/attention_rnn_casas_paper_conservative_improvement
```

최근 로컬 검증 결과:

```text
Ran 36 tests
OK
```

## 주의

- anomaly score는 응급상황 확정값이 아닙니다.
- emergency risk score는 실제 응급사건 label이 확보된 뒤 별도 학습해야 합니다.
- offline alert candidate는 검토 후보 파일이며 실제 알림 발송이 아닙니다.
- 논문 수치 재현에는 저자 코드, Optuna search space, 정확한 fold index, seed,
  checkpoint 선택 기준이 필요합니다.
- 현재 CASAS 결과는 공개 파라미터와 다운로드 snapshot 기반의 연구 재현 결과입니다.
