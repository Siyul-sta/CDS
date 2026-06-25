# High Risk Clinical Prediction Project

## 1. 프로젝트 개요

이 프로젝트는 `medical_train.csv`를 이용해 심혈관·대사성 고위험군(`high_risk`)을 예측하고, `medical_test.csv`에 대한 최종 제출 파일을 생성하는 머신러닝 분석 프로젝트입니다.

최종 실행 파일은 다음 위치에 둡니다.

```text
high_risk_project/src/high_risk_strict_fast.py
```

데이터 파일은 다음 위치에 둡니다.

```text
high_risk_project/data/
├─ medical_train.csv
├─ medical_test.csv
├─ sample_submission.csv
└─ data_dictionary.xlsx
```

---

## 2. 권장 폴더 구조

```text
high_risk_project/
│
├─ data/
│  ├─ medical_train.csv
│  ├─ medical_test.csv
│  ├─ sample_submission.csv
│  └─ data_dictionary.xlsx
│
├─ src/
│  └─ high_risk_strict_fast.py
│
├─ runs/
│
├─ latest_outputs/
│
└─ final_submission/
```

---

## 3. Python 버전

권장 Python 버전:

```text
Python 3.10 이상
```

현재 실행 환경에서는 Python 3.13에서도 정상 실행되었습니다.

---

## 4. 필수 라이브러리

아래 라이브러리는 코드 실행에 필요합니다.

```text
numpy
pandas
scikit-learn
matplotlib
seaborn
openpyxl
joblib
```

각 라이브러리의 용도는 다음과 같습니다.

| 라이브러리 | 용도 |
|---|---|
| numpy | 수치 계산 |
| pandas | CSV/Excel 데이터 처리 |
| scikit-learn | 전처리, 모델링, 평가 지표, calibration, permutation importance |
| matplotlib | 그래프 저장 |
| seaborn | heatmap, barplot 등 시각화 |
| openpyxl | `data_dictionary.xlsx` 읽기 |
| joblib | 최종 모델 `.joblib` 저장 |

---

## 5. 선택 라이브러리

아래 라이브러리는 설치되어 있으면 추가 실험이나 설명력 분석에 사용되고, 설치되어 있지 않아도 코드가 멈추지 않도록 skip 처리됩니다.

```text
xgboost
lightgbm
shap
```

| 라이브러리 | 용도 | 설치 필수 여부 |
|---|---|---|
| xgboost | XGBoost 모델 비교 | 선택 |
| lightgbm | LightGBM 모델 비교 | 선택 |
| shap | SHAP 기반 모델 설명력 분석 | 선택 |

선택 라이브러리가 설치되어 있지 않으면 다음과 같은 skip log가 저장될 수 있습니다.

```text
model_skip_log_{run_id}.txt
shap_skip_log_{run_id}.txt
```

---

## 6. 가상환경 생성 및 활성화

PowerShell에서 프로젝트 폴더로 이동합니다.

```powershell
cd C:\Users\LG\OneDrive\Desktop\high_risk_project
```

가상환경을 생성합니다.

```powershell
python -m venv .venv
```

가상환경을 활성화합니다.

```powershell
.\.venv\Scripts\activate
```

pip를 최신화합니다.

```powershell
python -m pip install --upgrade pip
```

---

## 7. 필수 라이브러리 설치 명령어

최소 실행에 필요한 라이브러리만 설치하려면 다음 명령어를 사용합니다.

```powershell
pip install numpy pandas scikit-learn matplotlib seaborn openpyxl joblib
```

---

## 8. 선택 라이브러리까지 포함한 설치 명령어

XGBoost, LightGBM, SHAP까지 모두 설치하려면 다음 명령어를 사용합니다.

```powershell
pip install numpy pandas scikit-learn matplotlib seaborn openpyxl joblib xgboost lightgbm shap
```

다만 `shap`은 환경에 따라 설치 시간이 오래 걸리거나 오류가 날 수 있습니다. SHAP이 설치되지 않아도 코드는 실행되며, SHAP 관련 결과만 skip됩니다.

---

## 9. requirements.txt 예시

`requirements.txt`를 직접 만들 경우 아래 내용을 사용하면 됩니다.

```text
numpy
pandas
scikit-learn
matplotlib
seaborn
openpyxl
joblib
xgboost
lightgbm
shap
```

SHAP 설치가 부담되면 아래처럼 선택 라이브러리를 제외한 최소 버전으로 사용할 수 있습니다.

```text
numpy
pandas
scikit-learn
matplotlib
seaborn
openpyxl
joblib
```

---

## 10. 코드 실행 방법

프로젝트 루트 폴더에서 다음 명령어를 실행합니다.

```powershell
python .\src\high_risk_strict_fast.py
```

가상환경을 사용하는 경우 전체 실행 순서는 다음과 같습니다.

```powershell
cd C:\Users\LG\OneDrive\Desktop\high_risk_project
.\.venv\Scripts\activate
python .\src\high_risk_strict_fast.py
```

---

## 11. 실행 후 생성되는 주요 폴더

실행할 때마다 현재 시간을 기반으로 고유한 `run_id`가 생성됩니다.

예시:

```text
20260625_061846
```

결과 파일은 다음 위치에 저장됩니다.

```text
runs/{run_id}/outputs/
```

최종 제출 파일은 다음 위치에 저장됩니다.

```text
final_submission/submission_strict_fast_{run_id}.csv
```

최신 결과 확인용 파일은 다음 위치에 저장됩니다.

```text
latest_outputs/
```

---

## 12. 주요 산출물

대표 산출물은 다음과 같습니다.

```text
runs/{run_id}/run_summary.txt
runs/{run_id}/metadata.json
runs/{run_id}/created_files.txt
runs/{run_id}/outputs/best_model_metrics_{run_id}.csv
runs/{run_id}/outputs/final_model_metrics_after_improvement_{run_id}.csv
runs/{run_id}/outputs/submission_validation_report_{run_id}.csv
runs/{run_id}/outputs/output_consistency_report_{run_id}.csv
final_submission/submission_strict_fast_{run_id}.csv
```

---

## 13. 정상 실행 확인 기준

실행 마지막에 다음 항목이 PASS인지 확인합니다.

```text
submission validation: PASS
output consistency check: PASS
```

최종 제출 파일은 아래 경로의 파일을 사용합니다.

```text
final_submission/submission_strict_fast_{run_id}.csv
```

---

## 14. 자주 발생하는 오류

### 14.1 파일 경로 오류

오류 예시:

```text
FileNotFoundError
```

해결 방법:

```text
medical_train.csv
medical_test.csv
sample_submission.csv
data_dictionary.xlsx
```

위 4개 파일이 반드시 `data/` 폴더 안에 있어야 합니다.

---

### 14.2 실행 파일 경로 오류

오류 예시:

```text
can't open file high_risk_strict_fast.py
```

해결 방법:

프로젝트 루트에서 아래 명령어로 실행해야 합니다.

```powershell
python .\src\high_risk_strict_fast.py
```

---

### 14.3 SHAP 설치 오류

SHAP 설치가 실패해도 전체 모델링은 가능합니다. SHAP 없이 실행하려면 필수 라이브러리만 설치해도 됩니다.

```powershell
pip install numpy pandas scikit-learn matplotlib seaborn openpyxl joblib
```

---

## 15. 최종 제출 시 확인할 파일

최종 제출에는 아래 파일을 사용합니다.

```text
final_submission/submission_strict_fast_{run_id}.csv
```

`latest_outputs/submission_strict_fast_latest.csv`도 최신 제출 파일이지만, 경진대회 제출용으로는 `final_submission/` 안의 run_id가 붙은 파일을 사용하는 것이 더 안전합니다.
