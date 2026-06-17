# 설치 및 운영 설명서

## 1. 지원 환경

- OS: Windows 10/11 또는 Python을 실행할 수 있는 Linux/macOS
- Python: 3.10 이상
- 권장 메모리: 4 GB 이상
- GPU: 선택 사항, 현재 script는 CPU에서도 실행 가능

검증 환경은 Windows, Python 3.11.9, Keras 3.14.1,
TensorFlow 2.21.0입니다.

## 2. 설치

PowerShell:

```powershell
cd D:\path\to\adl-anomaly-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

설치 확인:

```powershell
python -c "import keras, torch, pandas, numpy, yaml; print(keras.__version__, torch.__version__)"
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/07_verify_attention_rnn.py
python scripts/09_verify_paper_attention_rnn.py
```

제출용 목차는 `SUBMISSION.md`에서 확인합니다.

## 3. 입력 데이터

### CASAS event

기본 sample column:

```text
timestamp,sensor_id,location,value,activity,user_id
```

`activity`와 `user_id`가 필요합니다. 실제 CASAS 데이터는 license 확인 후
`data/raw/casas/`에 배치합니다.

### Ribboncare event

activity label이 존재한다는 baseline 가정을 사용합니다. 원본 label과 공통
ontology의 대응은 `data/schemas/ribboncare_activity_mapping.yaml`에서 관리합니다.

실제 데이터 사용 전에 다음을 확인합니다.

- activity 의미가 mapping과 일치하는가
- timestamp timezone과 day boundary가 같은가
- duration percentage로 변환 가능한가
- 누락 및 중복 event 처리 규칙이 확정되었는가
- 개인정보 처리 승인이 완료되었는가

### Emergency event

필수 정보:

```text
user_id,event_date,event_type,data_start_date,data_end_date
```

실제 supervised 학습에는 event provenance와 normal comparison period도
확정되어야 합니다. 정의되지 않은 event는 학습 label로 사용하지 않습니다.

## 4. 전체 실행 순서

### 4.1 CASAS 전처리

```powershell
python scripts/01_build_casas_daily_adl.py --config configs/casas_base.yaml
```

출력:

- `data/processed/casas/daily_adl.csv`
- `data/processed/casas/train.csv`
- `data/processed/casas/test.csv`

### 4.2 AttentionRNN 학습

```powershell
python scripts/02_train_base_model.py --config configs/casas_base.yaml
```

출력:

- `outputs/base_model/encoder.pt`
- `outputs/base_model/prediction_head.pt`
- `outputs/base_model/metrics.json`
- prediction CSV

논문 공개 파라미터로 실제 CASAS labeled data를 학습할 때:

```powershell
python scripts/00_prepare_casas_paper_data.py `
  --config configs/casas_paper_preprocessing.yaml
$env:KERAS_BACKEND="tensorflow"
python scripts/08_train_paper_attention_rnn.py `
  --config configs/casas_paper_preprocessing.yaml
```

이 경로는 학습 window에 3-fold 교차검증을 적용하고 각 fold를 80 epochs씩 학습한 뒤
`outputs/casas_paper_attention_rnn_tensorflow/`에 저장합니다.

날짜 중복을 제거한 보수적인 purged temporal 평가:

```powershell
$env:KERAS_BACKEND="tensorflow"
python scripts/08_train_paper_attention_rnn.py `
  --config configs/casas_paper_preprocessing_purged_temporal.yaml
```

논문 구조를 유지한 보수 개선판 검증:

```powershell
$env:KERAS_BACKEND="tensorflow"
python scripts/09_verify_paper_attention_rnn.py `
  --artifact-dir artifacts/attention_rnn_casas_paper_conservative_improvement
```

Multi-seed learning rate sweep을 재실행하려면:

```powershell
$env:KERAS_BACKEND="tensorflow"
python scripts/15_sweep_attention_rnn_lr_multi_seed.py
```

### 4.3 anomaly detection

```powershell
python scripts/03_detect_anomalies.py --config configs/anomaly.yaml
```

출력의 anomaly는 생활 패턴 이탈 candidate이며 응급상황 판정이 아닙니다.

### 4.4 Ribboncare adapter

```powershell
python scripts/04_build_ribboncare_daily_adl.py --config configs/ribboncare_adapter.yaml
```

`adapter_validation.json`의 `feature_contract.is_valid`가 true인지 확인합니다.
false이면 encoder 재사용이나 이후 학습을 진행하지 않습니다.

### 4.5 emergency risk head

```powershell
python scripts/05_finetune_emergency.py --config configs/emergency_finetune.yaml
```

이 단계는 score를 파일로 생성할 뿐 실제 알림을 발송하지 않습니다. 실제 평가
전에는 positive와 negative sample을 모두 포함해야 합니다.

### 4.6 personalization

```powershell
python scripts/06_finetune_personal.py --config configs/personalization.yaml --user_id R001
```

`before_after_metrics.json`에서 window 수와 `personalization_applied`를 확인합니다.
실제 적용 gate에는 false alarm rate와 event-level recall도 추가해야 합니다.

### 4.7 offline alert candidate

```powershell
python scripts/16_build_offline_alert_candidates.py `
  --config configs/offline_alert_candidates.yaml
```

출력:

- `outputs/offline_alerts/offline_alert_scores.csv`
- `outputs/offline_alerts/offline_alert_candidates.csv`
- `outputs/offline_alerts/offline_alert_summary.json`

이 단계는 anomaly와 risk score를 threshold rule로 합쳐 검토 후보를 만드는
offline 기능입니다. 실제 알림 발송은 하지 않습니다.

## 5. 설정 변경

| 파일 | 주요 역할 |
|---|---|
| `configs/casas_base.yaml` | split, window, encoder, base training |
| `configs/casas_paper_preprocessing.yaml` | 논문 전처리 및 Keras 학습 |
| `configs/casas_paper_multi_seed_lr_sweep.yaml` | 논문 구조 유지 learning rate sweep |
| `configs/casas_paper_conservative_improvement.yaml` | 보수 개선 AttentionRNN 학습 |
| `configs/anomaly.yaml` | z-score와 IQR 기준 |
| `configs/ribboncare_adapter.yaml` | mapping 및 feature contract |
| `configs/emergency_finetune.yaml` | pre-event label과 risk head |
| `configs/personalization.yaml` | 최근 기간과 개인화 head |
| `configs/offline_alert_candidates.yaml` | offline alert candidate threshold |

config, random seed, code version, data checksum을 실험마다 함께 기록합니다.

## 6. 결과 해석

- `MSE/MAE`: 다음 날 ADL prediction error
- `anomaly score`: 평소 패턴과의 차이
- `risk score`: 응급사건 label과 연관된 binary head 출력
- `attention`: 참고한 time step의 상대 가중치
- `alert_candidate`: 관리자 검토용 offline 후보

점수만으로 진단하거나 자동 대응하지 않습니다. 설명에는 실제 activity 변화,
예측 오차, deviation을 함께 제시합니다.

## 7. 장애 대응

`Training dataset has no windows`:
데이터 일수가 window size보다 짧습니다. 데이터 기간 또는 window 설정을 확인합니다.

`feature contract` 오류:
activity mapping, column 순서, 값 범위, 누락 feature를 확인합니다.

checkpoint load 오류:
manifest의 input dimension과 현재 daily ADL feature 수가 같은지 확인합니다.

개인화 sample 부족:
최근 데이터가 최소 window 조건을 충족하지 못한 것이므로 개인화를 적용하지 않습니다.

## 8. 운영 경계

- 현재는 offline research tool입니다.
- 실제 알림 전송, 의료 진단, 자동 보호자 통지는 포함하지 않습니다.
- 실데이터는 승인된 저장소와 최소 권한 접근 원칙을 사용합니다.
- rare event와 small-cell 정보는 외부 공개 전에 재식별 위험을 검토합니다.
- label, threshold, 외부 export 변경은 승인권자 검토를 거칩니다.
