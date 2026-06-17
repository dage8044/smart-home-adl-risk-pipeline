# ADL 기반 응급상황 조기경보 연구 모델

CASAS 형태의 활동 센서 데이터를 일별 ADL 비율 벡터로 변환하고,
AttentionRNN으로 다음 날 생활 패턴을 예측하는 연구용 프로젝트입니다.
예측 오차 기반 anomaly score와 응급사건 데이터 기반 emergency risk score를
서로 다른 값으로 관리합니다.

이 저장소는 의료 진단 또는 실시간 경보 서비스가 아닙니다. 포함된 데이터와
결과는 파이프라인 검증용 synthetic fixture이며 실제 성능을 의미하지 않습니다.

## 제출 산출물

| 요구 산출물 | 위치 |
|---|---|
| AttentionRNN 모델 | `src/training/train_paper_attention_rnn_keras.py`, `artifacts/attention_rnn_casas_paper_keras/`, `artifacts/attention_rnn_casas_paper_conservative_improvement/` |
| 개발 과정을 설명하는 문서 | `docs/DEVELOPMENT_PROCESS.md`, `docs/THREE_STAGE_PIPELINE_AND_ALERT_RULES.md` |
| 설치 및 운영 설명서 | `docs/INSTALLATION_AND_OPERATION.md` |
| 최종 보고서 | `FINAL_REPORT.md` |

주요 결과를 빠르게 보려면 `SUBMISSION.md`와 `FINAL_REPORT.md`를 먼저 확인합니다.
개발 과정은 Stage 00부터 Stage 08까지의 gate 흐름으로
`docs/DEVELOPMENT_PROCESS.md`에 정리했습니다.

## 처리 구조

```text
센서 이벤트
  -> activity label 정렬
  -> 일별 duration percentage 벡터
  -> 사용자별 시계열 split
  -> sliding window
  -> AttentionRNN encoder
       |-> next-day prediction head -> anomaly score
       |-> emergency risk head      -> emergency risk score
       |-> personalized head        -> 개인화 prediction error
       `-> offline alert rule       -> review candidate CSV
```

Ribboncare encoder 재사용은 activity 의미, 단위, feature 순서, input dimension,
day boundary가 CASAS feature contract와 일치할 때만 허용합니다.

## 빠른 실행

Python 3.10 이상이 필요합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python scripts/01_build_casas_daily_adl.py --config configs/casas_base.yaml
python scripts/02_train_base_model.py --config configs/casas_base.yaml
python scripts/03_detect_anomalies.py --config configs/anomaly.yaml
python scripts/04_build_ribboncare_daily_adl.py --config configs/ribboncare_adapter.yaml
python scripts/05_finetune_emergency.py --config configs/emergency_finetune.yaml
python scripts/06_finetune_personal.py --config configs/personalization.yaml --user_id R001
python scripts/16_build_offline_alert_candidates.py --config configs/offline_alert_candidates.yaml
python scripts/07_verify_attention_rnn.py
```

다운로드한 실제 CASAS labeled data로 논문 전처리를 재현하려면:

```powershell
python scripts/00_prepare_casas_paper_data.py --config configs/casas_paper_preprocessing.yaml
$env:KERAS_BACKEND="tensorflow"
python scripts/08_train_paper_attention_rnn.py --config configs/casas_paper_preprocessing.yaml
python scripts/09_verify_paper_attention_rnn.py
```

데이터 구조와 논문 수치 대조 결과는
`docs/CASAS_PAPER_PREPROCESSING.md`에 기록되어 있습니다.

논문 구조를 유지한 보수 개선 모델을 검증하려면:

```powershell
python scripts/09_verify_paper_attention_rnn.py `
  --artifact-dir artifacts/attention_rnn_casas_paper_conservative_improvement
```

테스트:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

자세한 데이터 배치, 설정 변경, 출력 해석 및 장애 대응 방법은
`docs/INSTALLATION_AND_OPERATION.md`를 참고합니다.

## 핵심 해석 원칙

- anomaly score는 평소 생활 패턴과의 차이이며 응급상황 확정값이 아닙니다.
- emergency risk score는 응급사건 label을 사용한 별도 head의 출력입니다.
- attention weight는 참고한 time step을 보여줄 뿐 원인을 증명하지 않습니다.
- 보호자 설명은 실제 activity 변화, 예측 오차, activity deviation을 중심으로 합니다.
- offline alert candidate는 검토 후보 파일이며 실제 알림 발송이 아닙니다.
- 실제 데이터 처리 전 개인정보, 접근 권한, 보존 기간 및 연구윤리 승인이 필요합니다.
