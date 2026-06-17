# CASAS 논문 전처리 재현

## 1. 사용 데이터

다운로드된 `labeled_data/labeled/hh101.csv`부터 `hh130.csv`까지 30개 파일을
사용합니다. 논문은 같은 사용자를 `csh101`부터 `csh130`으로 표기하므로 출력
사용자 ID도 이 형식으로 변환합니다.

원본 파일은 header가 없는 다음 구조입니다.

```text
date,time,sensor,value,optional_activity
```

activity 경계는 다음처럼 기록됩니다.

```text
2012-07-20,10:38:54.512364,OutsideDoor,ON,Step_Out="begin"
2012-07-20,10:50:54.933393,OutsideDoor,OFF,Step_Out="end"
```

경계 사이의 activity가 비어 있는 event에는 현재 활성 activity를 전파합니다.
경계 밖의 event는 `Other_Activity`로 처리합니다.

## 2. 논문 재현 순서

1. `hh101~hh130` 파일만 선택
2. `Activity="begin"/"end"` 경계 해석
3. activity가 없는 내부 event에 현재 label 전파
4. `r1.`, `r2.` resident prefix 제거
5. 연속된 동일 activity를 하나의 segment로 병합
6. 자정을 넘는 segment를 날짜 경계에서 분할
7. 같은 날짜의 동일 activity duration 합산
8. `duration_seconds / 86,400 * 100` 계산
9. `Other_Activity`, 논문 activity 표에 없는 `Housekeeping` 제외
10. 미등장 activity를 0으로 채우고 feature를 알파벳순으로 고정
11. 사용자별 첫 70% 날짜를 train, 나머지 30%를 test로 분리
12. 각 split 안에서 window size 15 적용

## 3. 실행

원본 데이터는 프로젝트와 같은 상위 폴더의 다음 위치에 둡니다.

```text
A/
|-- labeled_data/
|   `-- labeled/
|       |-- hh101.csv
|       `-- ... hh130.csv
`-- adl-anomaly-detection/
```

실행:

```powershell
python scripts/00_prepare_casas_paper_data.py `
  --config configs/casas_paper_preprocessing.yaml
```

출력:

- `data/processed/casas_paper/daily_adl.csv`
- `data/processed/casas_paper/train.csv`
- `data/processed/casas_paper/test.csv`
- `data/processed/casas_paper/activity_segments.csv`
- `data/processed/casas_paper/source_manifest.csv`
- `data/processed/casas_paper/preprocessing_report.json`

`source_manifest.csv`에는 각 입력 파일의 SHA-256 checksum을 기록합니다.

## 4. 논문 Table 3 검증

코드는 논문 Table 3에 공개된 `csh101`, `csh130`의 Bathe,
Bed_Toilet_Transition, Cook 값을 자동 비교합니다. 원본 microsecond 값과 논문의
제한된 표기 정밀도를 고려해 0.01 percentage point 이내인지 확인합니다.

현재 다운로드 데이터에서 12개 공개 예시가 모두 재현됩니다.

## 5. 데이터 버전 차이

현재 파일로 생성된 결과:

| 항목 | 현재 데이터 | 논문 보고 |
|---|---:|---:|
| 사용자 | 30 | 30 |
| 일별 row | 2,276 | 2,245 |
| activity feature | 41 | 41 |
| train window | 1,165 | 1,145 |
| test window | 344 | 337 |

Table 3의 duration 값이 재현되므로 변환 공식은 일치합니다. 전체 수의 차이는
다운로드 데이터 snapshot 또는 논문에서 공개하지 않은 추가 제외 규칙의 차이로
판단됩니다. 근거 없이 31일이나 activity 하나를 임의 삭제하지 않았습니다.

정확한 논문 실험 수가 필요한 경우 저자 코드, 사용 당시 checksum 또는 제외
activity 목록을 확보한 뒤 config에 반영해야 합니다.

## 6. 실제 모델 학습

전처리 완료 후 논문 파라미터용 Keras 학습 script에 같은 config를 전달합니다.

```powershell
python scripts/08_train_paper_attention_rnn.py `
  --config configs/casas_paper_preprocessing.yaml
```

학습 결과는 `outputs/casas_paper_attention_rnn_keras/`에 저장됩니다.

현재 다운로드본의 학습 window에 3-fold 교차검증을 적용하고 각 fold를
80 epochs 학습한 결과:

| metric | 값 |
|---|---:|
| validation MSE | 9.3191 ± 2.3439 |
| validation MAE | 0.9170 ± 0.0451 |
| test MSE | 7.1578 ± 0.3084 |
| test MAE | 0.8585 ± 0.0433 |

실제 데이터 model은 `artifacts/attention_rnn_casas_paper_keras/`에 별도로
패키징했습니다. 검증:

```powershell
python scripts/09_verify_paper_attention_rnn.py
```

세부 파라미터, run별 결과와 재현 가정은 `docs/CASAS_PAPER_TRAINING.md`에
기록했습니다.
