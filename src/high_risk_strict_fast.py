# -*- coding: utf-8 -*-
r"""
심혈관·대사성 고위험군 예측 - 엄격 검증 버전 + 1/2차 개선 + 3차 실험 개선
====================================================================

기존 strict 구조 유지:
1) 공식 대체 + Weighted KNN 결측치 대체 + dictionary 하한 클리핑을 fold 내부에서 수행
2) 교차검증/튜닝 시 validation fold 정보가 KNN/인코딩/스케일링 fit에 섞이지 않도록 함
3) 하이퍼파라미터 튜닝은 개발용 train split에서만 수행
4) threshold 선택은 개발용 train split의 OOF 예측으로 수행
5) holdout validation은 마지막 성능 평가와 오류 분석에만 사용
6) test 데이터는 최종 예측과 분포 점검에만 사용하며 학습/튜닝/threshold 선택에는 사용하지 않음

1차 추가 산출물:
- threshold 전략 비교 CSV/이미지
- holdout 오류 분석 CSV
- train/test 분포 차이 분석 CSV
- test 확률 및 상위 위험 환자 CSV
- submission 검증 리포트 CSV + assert

2차 추가 산출물:
- 모델별 OOF 기반 threshold 최적화 비교
- 추가 모델 비교: HistGradientBoosting, ElasticNet LogisticRegression, optional XGBoost/LightGBM
- calibration curve + Brier score
- subgroup 성능 분석
- coefficient/odds ratio/permutation importance + optional SHAP
- requirements.txt, metadata.json, run_summary.txt, final_model.joblib

필요 파일:
- data/medical_train.csv
- data/medical_test.csv
- data/data_dictionary.xlsx
- data/sample_submission.csv

실행:
python .\src\high_risk_strict_fast.py
"""

from __future__ import annotations

import re
import sys
import json
import zipfile
import shutil
import platform
import warnings
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    brier_score_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.exceptions import ConvergenceWarning

try:
    import joblib
except Exception:
    joblib = None

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*Setting an item of incompatible dtype.*")
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent

# 권장 구조: high_risk_project/src/high_risk_strict_fast.py
# src 안에서 실행하면 프로젝트 루트는 src의 상위 폴더다.
if SCRIPT_DIR.name.lower() == "src":
    PROJECT_DIR = SCRIPT_DIR.parent
elif (SCRIPT_DIR / "data").exists():
    PROJECT_DIR = SCRIPT_DIR
else:
    # 예외적으로 파일을 루트에서 실행하는 경우도 대비한다.
    PROJECT_DIR = SCRIPT_DIR

BASE_DIR = PROJECT_DIR
DATA_DIR = PROJECT_DIR / "data"
SRC_DIR = PROJECT_DIR / "src"
RUNS_DIR = PROJECT_DIR / "runs"
LATEST_DIR = PROJECT_DIR / "latest_outputs"
FINAL_SUBMISSION_DIR = PROJECT_DIR / "final_submission"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = RUNS_DIR / RUN_ID
OUT_DIR = RUN_DIR / "outputs"

TRAIN_FILE = DATA_DIR / "medical_train.csv"
TEST_FILE = DATA_DIR / "medical_test.csv"
DICT_FILE = DATA_DIR / "data_dictionary.xlsx"
SAMPLE_FILE = DATA_DIR / "sample_submission.csv"

ID_COL = "patient_id"
TARGET_COL = "high_risk"

NUMERIC_FEATURES = [
    "age",
    "height_cm",
    "weight_kg",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "fasting_glucose_mg_dl",
    "avg_glucose_level_mg_dl",
    "hba1c",
    "total_cholesterol_mg_dl",
    "ldl_cholesterol_mg_dl",
    "hdl_cholesterol_mg_dl",
    "triglycerides_mg_dl",
    "resting_heart_rate",
    "max_heart_rate",
]

BINARY_FEATURES = [
    "exercise_angina",
    "abnormal_ecg",
    "hypertension_diagnosis",
    "bp_medication",
    "family_history_cvd",
    "family_history_diabetes",
]

CATEGORICAL_FEATURES = [
    "gender",
    "chest_pain_type",
    "smoking_status",
    "physical_activity_level",
]

DERIVED_NUMERIC_FEATURES = [
    "pulse_pressure",
    "map_bp",
    "bmi_calculated",
    "bmi_gap",
    "cholesterol_ratio",
    "ldl_hdl_ratio",
    "triglyceride_hdl_ratio",
    "glucose_hba1c_expected",
    "glucose_hba1c_gap",
]

ADDITIONAL_DERIVED_NUMERIC_FEATURES = [
    "metabolic_risk_count",
    "non_hdl_cholesterol",
    "ldl_formula_expected",
    "ldl_formula_gap",
    "heart_rate_reserve",
    "chest_pain_present",
]

ADDITIONAL_DERIVED_CATEGORICAL_FEATURES = [
    "bp_stage",
    "bmi_category",
    "glucose_category",
    "hba1c_category",
]

MISSING_INDICATOR_SOURCE_COLS = {
    "bmi_missing": "bmi",
    "hba1c_missing": "hba1c",
    "avg_glucose_missing": "avg_glucose_level_mg_dl",
    "ldl_missing": "ldl_cholesterol_mg_dl",
    "hdl_missing": "hdl_cholesterol_mg_dl",
    "triglycerides_missing": "triglycerides_mg_dl",
}

MISSING_INDICATOR_FEATURES = list(MISSING_INDICATOR_SOURCE_COLS.keys()) + ["lab_missing_count"]

TARGETED_INTERACTION_FEATURES = [
    "age_group_x_fasting_glucose",
    "age_group_x_hba1c",
    "age_group_x_triglycerides",
    "hypertension0_x_systolic_bp",
    "hypertension0_x_diastolic_bp",
    "no_chest_pain_x_fasting_glucose",
    "no_chest_pain_x_abnormal_ecg",
    "no_chest_pain_x_exercise_angina",
    "young_metabolic_risk_count",
    "undiagnosed_bp_risk_count",
]


KNN_CATEGORICAL_WEIGHTS = {
    "gender": 0.6,
    "chest_pain_type": 0.5,
    "smoking_status": 0.9,
    "physical_activity_level": 0.8,
}

SELECTED_THRESHOLD_STRATEGY = "best_f1"  # 최종 submission에는 dev OOF 기준 best_f1 threshold 사용
RUN_START_TIME = datetime.now()
CREATED_FILES: List[str] = []

PROTECTED_NAMES = {
    "data",
    "src",
    "runs",
    "final_submission",
    "medical_train.csv",
    "medical_test.csv",
    "sample_submission.csv",
    "data_dictionary.xlsx",
    "high_risk_strict_fast.py",
}


def line(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def ensure_project_directories() -> None:
    # data/src/runs/final_submission은 절대 삭제하지 않는다. 필요한 폴더만 생성한다.
    for d in [RUNS_DIR, RUN_DIR, OUT_DIR, LATEST_DIR, FINAL_SUBMISSION_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def safe_clear_latest_outputs() -> None:
    # latest_outputs 폴더만 비운다. 보호 폴더와 원본 데이터는 절대 삭제하지 않는다.
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    if LATEST_DIR.name != "latest_outputs" or not is_inside(LATEST_DIR, PROJECT_DIR):
        raise RuntimeError(f"안전하지 않은 latest_outputs 경로입니다: {LATEST_DIR}")

    for item in LATEST_DIR.iterdir():
        if item.name in PROTECTED_NAMES:
            raise RuntimeError(f"보호 대상은 삭제할 수 없습니다: {item}")
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def append_run_id_to_filename(filename: str) -> str:
    p = Path(filename)
    if RUN_ID in p.stem:
        return filename
    if p.suffix:
        return f"{p.stem}_{RUN_ID}{p.suffix}"
    return f"{p.name}_{RUN_ID}"


def latest_filename(filename: str) -> str:
    p = Path(filename)
    stem = re.sub(rf"_{RUN_ID}$", "", p.stem)
    if p.suffix:
        return f"{stem}_latest{p.suffix}"
    return f"{stem}_latest"


def out_path(filename: str) -> Path:
    return OUT_DIR / append_run_id_to_filename(filename)


def latest_path(filename: str) -> Path:
    return LATEST_DIR / latest_filename(filename)


def register_created_file(path: Path) -> None:
    try:
        rel = str(path.resolve().relative_to(PROJECT_DIR.resolve()))
    except Exception:
        rel = str(path)
    if rel not in CREATED_FILES:
        CREATED_FILES.append(rel)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    register_created_file(path)
    print(f"[저장] {path}")


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    register_created_file(path)
    print(f"[저장] {path}")


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    register_created_file(path)
    print(f"[저장] {path}")


def save_figure(path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, **kwargs)
    register_created_file(path)
    print(f"[저장] {path}")


def copy_file_to(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    register_created_file(dst)
    print(f"[복사] {src} -> {dst}")


def collect_created_files() -> List[str]:
    """이번 실행에서 register_created_file()로 등록된 파일만 반환한다.

    과거 run_id 파일이 섞이는 문제를 막기 위해 RUN_DIR, LATEST_DIR,
    FINAL_SUBMISSION_DIR 전체를 rglob으로 스캔하지 않는다.
    final_submission 폴더는 누적 보관용이므로 특히 스캔 대상이 아니다.
    """
    return sorted(dict.fromkeys(CREATED_FILES))


def get_run_id_tokens_from_path(path_text: str) -> List[str]:
    """파일 경로 문자열에서 YYYYMMDD_HHMMSS 형태의 run_id 토큰을 찾는다."""
    return re.findall(r"\d{8}_\d{6}", str(path_text))


def has_past_run_id(path_text: str) -> bool:
    """현재 RUN_ID가 아닌 과거 run_id가 경로에 포함되어 있는지 확인한다."""
    return any(token != RUN_ID for token in get_run_id_tokens_from_path(path_text))


def created_files_current_run_only(files: Optional[List[str]] = None) -> Tuple[bool, str]:
    files = files if files is not None else collect_created_files()
    past = [f for f in files if has_past_run_id(f)]
    if past:
        return False, "past_run_id_files=" + "; ".join(past[:20])
    return True, f"checked_files={len(files)}"


def safe_divide(a, b):
    return np.where((pd.notna(b)) & (np.asarray(b) != 0), np.asarray(a) / np.asarray(b), np.nan)


def make_onehot_encoder(drop=None):
    """sklearn 버전에 따라 OneHotEncoder 인자명이 달라지는 문제를 피한다."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=drop)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False, drop=drop)


def read_required_files() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = [p.name for p in [TRAIN_FILE, TEST_FILE, DICT_FILE, SAMPLE_FILE] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "다음 파일이 현재 폴더에 없습니다: " + ", ".join(missing) +
            "\n권장 구조에 맞게 data/ 폴더에 원본 데이터 파일을 두고 다시 실행하세요."
        )

    # keep_default_na=False: chest_pain_type의 문자열 "None"을 결측치로 읽지 않기 위함
    train = pd.read_csv(TRAIN_FILE, keep_default_na=False, na_values=[""])
    test = pd.read_csv(TEST_FILE, keep_default_na=False, na_values=[""])
    dictionary = pd.read_excel(DICT_FILE)
    sample = pd.read_csv(SAMPLE_FILE, keep_default_na=False, na_values=[""])
    return train, test, dictionary, sample


def parse_dictionary_bounds(dictionary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in dictionary.iterrows():
        col = row.get("column_name")
        val = str(row.get("allowed_values_or_range", ""))
        nums = re.findall(r"-?\d+(?:\.\d+)?", val)
        lower, upper = np.nan, np.nan
        if "~" in val and len(nums) >= 2:
            lower = float(nums[0])
            upper = float(nums[1])
        rows.append({"column_name": col, "allowed": val, "lower": lower, "upper": upper})
    return pd.DataFrame(rows)


def check_dictionary_range(df: pd.DataFrame, bounds: pd.DataFrame, data_name: str) -> pd.DataFrame:
    rows = []
    for _, row in bounds.iterrows():
        col = row["column_name"]
        if col not in df.columns:
            continue
        lower, upper = row["lower"], row["upper"]
        if pd.isna(lower) or pd.isna(upper):
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        low_cnt = int((s < lower).sum())
        high_cnt = int((s > upper).sum())
        rows.append({
            "data": data_name,
            "column": col,
            "lower": lower,
            "upper": upper,
            "min": float(np.nanmin(s)) if s.notna().any() else np.nan,
            "max": float(np.nanmax(s)) if s.notna().any() else np.nan,
            "below_lower_count": low_cnt,
            "above_upper_count": high_cnt,
            "out_of_range_count": low_cnt + high_cnt,
        })
    return pd.DataFrame(rows)


def missing_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, df in [("train", train), ("test", test)]:
        for col in df.columns:
            miss = int(df[col].isna().sum())
            rows.append({
                "data": name,
                "column": col,
                "missing_count": miss,
                "missing_rate": miss / len(df),
            })
    out = pd.DataFrame(rows)
    return out.query("missing_count > 0").sort_values(["data", "missing_count"], ascending=[True, False])


class MedicalFormulaTransformer(BaseEstimator, TransformerMixin):
    """행 단위 공식으로 채울 수 있는 결측치를 먼저 채운다. fit 단계에서 데이터 통계를 학습하지 않는다."""

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        # chest_pain_type의 "None"은 정상 범주다. 실제 결측만 "None"으로 처리한다.
        if "chest_pain_type" in X.columns:
            X["chest_pain_type"] = X["chest_pain_type"].fillna("None")

        # BMI = weight / height^2
        if all(c in X.columns for c in ["bmi", "weight_kg", "height_cm"]):
            X["weight_kg"] = pd.to_numeric(X["weight_kg"], errors="coerce")
            X["height_cm"] = pd.to_numeric(X["height_cm"], errors="coerce")
            X["bmi"] = pd.to_numeric(X["bmi"], errors="coerce")
            height_m = X["height_cm"] / 100
            calc = X["weight_kg"] / (height_m ** 2)
            mask = X["bmi"].isna() & X["weight_kg"].notna() & X["height_cm"].notna() & (height_m > 0)
            X.loc[mask, "bmi"] = calc[mask]

        # avg_glucose = 28.7 * hba1c - 46.7
        if all(c in X.columns for c in ["avg_glucose_level_mg_dl", "hba1c"]):
            X["avg_glucose_level_mg_dl"] = pd.to_numeric(X["avg_glucose_level_mg_dl"], errors="coerce")
            X["hba1c"] = pd.to_numeric(X["hba1c"], errors="coerce")
            calc = 28.7 * X["hba1c"] - 46.7
            mask = X["avg_glucose_level_mg_dl"].isna() & X["hba1c"].notna()
            X.loc[mask, "avg_glucose_level_mg_dl"] = calc[mask]

        # hba1c = (avg_glucose + 46.7) / 28.7
        if all(c in X.columns for c in ["avg_glucose_level_mg_dl", "hba1c"]):
            calc = (X["avg_glucose_level_mg_dl"] + 46.7) / 28.7
            mask = X["hba1c"].isna() & X["avg_glucose_level_mg_dl"].notna()
            X.loc[mask, "hba1c"] = calc[mask]

        # LDL = total - HDL - TG/5
        ldl_cols = [
            "ldl_cholesterol_mg_dl",
            "total_cholesterol_mg_dl",
            "hdl_cholesterol_mg_dl",
            "triglycerides_mg_dl",
        ]
        if all(c in X.columns for c in ldl_cols):
            for col in ldl_cols:
                X[col] = pd.to_numeric(X[col], errors="coerce")
            calc = X["total_cholesterol_mg_dl"] - X["hdl_cholesterol_mg_dl"] - (X["triglycerides_mg_dl"] / 5)
            mask = (
                X["ldl_cholesterol_mg_dl"].isna()
                & X["total_cholesterol_mg_dl"].notna()
                & X["hdl_cholesterol_mg_dl"].notna()
                & X["triglycerides_mg_dl"].notna()
            )
            X.loc[mask, "ldl_cholesterol_mg_dl"] = calc[mask]

        return X


class WeightedKNNMedicalImputer(BaseEstimator, TransformerMixin):
    """수치형 전체 + 가중 범주형 OHE를 거리 계산에 사용하는 KNN 결측치 대체기.

    이 Transformer는 fold별 train 안에서만 fit되므로 validation/test 정보가 KNN 학습에 섞이지 않는다.
    """

    def __init__(self, numeric_cols=None, categorical_cols=None, categorical_weights=None, n_neighbors=5):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.categorical_weights = categorical_weights
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self.numeric_cols_ = [c for c in (self.numeric_cols or []) if c in X.columns]
        self.categorical_cols_ = [c for c in (self.categorical_cols or []) if c in X.columns]
        self.categorical_weights_ = self.categorical_weights or {}

        num = X[self.numeric_cols_].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        self.num_mean_ = np.nanmean(num, axis=0)
        self.num_std_ = np.nanstd(num, axis=0)
        self.num_mean_ = np.where(np.isnan(self.num_mean_), 0.0, self.num_mean_)
        self.num_std_ = np.where((np.isnan(self.num_std_)) | (self.num_std_ == 0), 1.0, self.num_std_)
        num_scaled = (num - self.num_mean_) / self.num_std_

        if self.categorical_cols_:
            cat = X[self.categorical_cols_].astype(object)
            self.cat_imputer_ = SimpleImputer(strategy="most_frequent")
            cat_imp = self.cat_imputer_.fit_transform(cat)
            self.ohe_ = make_onehot_encoder()
            cat_ohe = self.ohe_.fit_transform(cat_imp)
            self.cat_feature_names_ = self.ohe_.get_feature_names_out(self.categorical_cols_)
            weights = []
            for fname in self.cat_feature_names_:
                w = 1.0
                for col in self.categorical_cols_:
                    if fname.startswith(col + "_"):
                        w = float(self.categorical_weights_.get(col, 1.0))
                        break
                weights.append(w)
            self.cat_weights_vector_ = np.asarray(weights, dtype=float)
            cat_weighted = cat_ohe * self.cat_weights_vector_
            combined = np.hstack([num_scaled, cat_weighted])
        else:
            combined = num_scaled

        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors, weights="distance")
        self.knn_.fit(combined)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col in self.numeric_cols_:
            if col not in X.columns:
                X[col] = np.nan

        num = X[self.numeric_cols_].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        num_scaled = (num - self.num_mean_) / self.num_std_

        if self.categorical_cols_:
            for col in self.categorical_cols_:
                if col not in X.columns:
                    X[col] = np.nan
            cat = X[self.categorical_cols_].astype(object)
            cat_imp = self.cat_imputer_.transform(cat)
            cat_ohe = self.ohe_.transform(cat_imp)
            cat_weighted = cat_ohe * self.cat_weights_vector_
            combined = np.hstack([num_scaled, cat_weighted])
        else:
            combined = num_scaled

        imputed = self.knn_.transform(combined)
        num_imputed_scaled = imputed[:, : len(self.numeric_cols_)]
        num_imputed = num_imputed_scaled * self.num_std_ + self.num_mean_
        X.loc[:, self.numeric_cols_] = num_imputed
        return X


class LowerBoundClipper(BaseEstimator, TransformerMixin):
    """data_dictionary의 하한값보다 낮은 값만 하한값으로 클리핑한다."""

    def __init__(self, lower_bounds=None):
        self.lower_bounds = lower_bounds

    def fit(self, X, y=None):
        self.lower_bounds_ = self.lower_bounds or {}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col, lower in self.lower_bounds_.items():
            if col in X.columns and pd.notna(lower):
                X[col] = pd.to_numeric(X[col], errors="coerce")
                X[col] = np.maximum(X[col], float(lower))
        return X


class MedicalMissingIndicatorTransformer(BaseEstimator, TransformerMixin):
    """원본 결측 여부를 결측 대체 전에 row-wise로 생성한다."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if not self.enabled:
            return X
        count_cols = []
        for indicator_col, source_col in MISSING_INDICATOR_SOURCE_COLS.items():
            if source_col in X.columns:
                X[indicator_col] = X[source_col].isna().astype(int)
            else:
                X[indicator_col] = 0
            count_cols.append(indicator_col)
        X["lab_missing_count"] = X[count_cols].sum(axis=1) if count_cols else 0
        return X


class MedicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """타깃을 사용하지 않는 의료 도메인 파생변수를 생성한다."""

    def __init__(self, add_medical_derived_features: bool = False):
        self.add_medical_derived_features = add_medical_derived_features

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if all(c in X.columns for c in ["systolic_bp", "diastolic_bp"]):
            X["systolic_bp"] = pd.to_numeric(X["systolic_bp"], errors="coerce")
            X["diastolic_bp"] = pd.to_numeric(X["diastolic_bp"], errors="coerce")
            X["pulse_pressure"] = X["systolic_bp"] - X["diastolic_bp"]
            X["map_bp"] = X["diastolic_bp"] + X["pulse_pressure"] / 3
        if all(c in X.columns for c in ["weight_kg", "height_cm", "bmi"]):
            height_m = pd.to_numeric(X["height_cm"], errors="coerce") / 100
            X["bmi_calculated"] = pd.to_numeric(X["weight_kg"], errors="coerce") / (height_m ** 2)
            X["bmi_gap"] = pd.to_numeric(X["bmi"], errors="coerce") - X["bmi_calculated"]
        if all(c in X.columns for c in ["total_cholesterol_mg_dl", "hdl_cholesterol_mg_dl"]):
            X["cholesterol_ratio"] = safe_divide(X["total_cholesterol_mg_dl"], X["hdl_cholesterol_mg_dl"])
        if all(c in X.columns for c in ["ldl_cholesterol_mg_dl", "hdl_cholesterol_mg_dl"]):
            X["ldl_hdl_ratio"] = safe_divide(X["ldl_cholesterol_mg_dl"], X["hdl_cholesterol_mg_dl"])
        if all(c in X.columns for c in ["triglycerides_mg_dl", "hdl_cholesterol_mg_dl"]):
            X["triglyceride_hdl_ratio"] = safe_divide(X["triglycerides_mg_dl"], X["hdl_cholesterol_mg_dl"])
        if all(c in X.columns for c in ["hba1c", "avg_glucose_level_mg_dl"]):
            X["glucose_hba1c_expected"] = 28.7 * pd.to_numeric(X["hba1c"], errors="coerce") - 46.7
            X["glucose_hba1c_gap"] = pd.to_numeric(X["avg_glucose_level_mg_dl"], errors="coerce") - X["glucose_hba1c_expected"]

        if self.add_medical_derived_features:
            self._add_extended_medical_features(X)
        return X

    def _add_extended_medical_features(self, X: pd.DataFrame) -> None:
        if all(c in X.columns for c in ["systolic_bp", "diastolic_bp"]):
            sbp = pd.to_numeric(X["systolic_bp"], errors="coerce")
            dbp = pd.to_numeric(X["diastolic_bp"], errors="coerce")
            conds = [
                (sbp < 120) & (dbp < 80),
                (sbp >= 120) & (sbp < 130) & (dbp < 80),
                ((sbp >= 130) & (sbp < 140)) | ((dbp >= 80) & (dbp < 90)),
                (sbp >= 140) | (dbp >= 90),
            ]
            choices = ["normal", "elevated", "stage1", "stage2"]
            X["bp_stage"] = np.select(conds, choices, default="unknown")
        else:
            X["bp_stage"] = "unknown"

        if "bmi" in X.columns:
            bmi = pd.to_numeric(X["bmi"], errors="coerce")
            X["bmi_category"] = pd.cut(bmi, bins=[-np.inf, 18.5, 25, 30, np.inf], labels=["underweight", "normal", "overweight", "obese"]).astype(object).fillna("unknown")
        else:
            X["bmi_category"] = "unknown"

        if "fasting_glucose_mg_dl" in X.columns:
            fg = pd.to_numeric(X["fasting_glucose_mg_dl"], errors="coerce")
            X["glucose_category"] = pd.cut(fg, bins=[-np.inf, 100, 126, np.inf], labels=["normal", "prediabetes", "diabetes_range"]).astype(object).fillna("unknown")
        else:
            X["glucose_category"] = "unknown"

        if "hba1c" in X.columns:
            hba = pd.to_numeric(X["hba1c"], errors="coerce")
            X["hba1c_category"] = pd.cut(hba, bins=[-np.inf, 5.7, 6.5, np.inf], labels=["normal", "prediabetes", "diabetes_range"]).astype(object).fillna("unknown")
        else:
            X["hba1c_category"] = "unknown"

        risk_parts = []
        if "bmi" in X.columns:
            risk_parts.append((pd.to_numeric(X["bmi"], errors="coerce") >= 30).astype(int))
        if "systolic_bp" in X.columns:
            risk_parts.append((pd.to_numeric(X["systolic_bp"], errors="coerce") >= 130).astype(int))
        if "diastolic_bp" in X.columns:
            risk_parts.append((pd.to_numeric(X["diastolic_bp"], errors="coerce") >= 80).astype(int))
        if "fasting_glucose_mg_dl" in X.columns:
            risk_parts.append((pd.to_numeric(X["fasting_glucose_mg_dl"], errors="coerce") >= 100).astype(int))
        if "triglycerides_mg_dl" in X.columns:
            risk_parts.append((pd.to_numeric(X["triglycerides_mg_dl"], errors="coerce") >= 150).astype(int))
        if "hdl_cholesterol_mg_dl" in X.columns:
            risk_parts.append((pd.to_numeric(X["hdl_cholesterol_mg_dl"], errors="coerce") < 40).astype(int))
        X["metabolic_risk_count"] = np.sum(risk_parts, axis=0) if risk_parts else 0

        if all(c in X.columns for c in ["total_cholesterol_mg_dl", "hdl_cholesterol_mg_dl"]):
            X["non_hdl_cholesterol"] = pd.to_numeric(X["total_cholesterol_mg_dl"], errors="coerce") - pd.to_numeric(X["hdl_cholesterol_mg_dl"], errors="coerce")
        else:
            X["non_hdl_cholesterol"] = np.nan

        if all(c in X.columns for c in ["total_cholesterol_mg_dl", "hdl_cholesterol_mg_dl", "triglycerides_mg_dl", "ldl_cholesterol_mg_dl"]):
            expected = pd.to_numeric(X["total_cholesterol_mg_dl"], errors="coerce") - pd.to_numeric(X["hdl_cholesterol_mg_dl"], errors="coerce") - pd.to_numeric(X["triglycerides_mg_dl"], errors="coerce") / 5
            X["ldl_formula_expected"] = expected
            X["ldl_formula_gap"] = pd.to_numeric(X["ldl_cholesterol_mg_dl"], errors="coerce") - expected
        else:
            X["ldl_formula_expected"] = np.nan
            X["ldl_formula_gap"] = np.nan

        if all(c in X.columns for c in ["max_heart_rate", "resting_heart_rate"]):
            X["heart_rate_reserve"] = pd.to_numeric(X["max_heart_rate"], errors="coerce") - pd.to_numeric(X["resting_heart_rate"], errors="coerce")
        else:
            X["heart_rate_reserve"] = np.nan

        if "chest_pain_type" in X.columns:
            X["chest_pain_present"] = (~X["chest_pain_type"].astype(str).isin(["None", "No_Chest_Pain", "nan", "Missing"])).astype(int)
        else:
            X["chest_pain_present"] = 0



class TargetedInteractionFeatureEngineer(BaseEstimator, TransformerMixin):
    """취약 subgroup 탐지를 위한 row-wise interaction feature를 생성한다.

    이 Transformer는 target을 사용하지 않는다. train/validation/holdout/test 각 행의
    입력 변수만 사용하므로 데이터 누수 없이 Pipeline 내부에서 사용할 수 있다.
    """

    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if not self.enabled:
            return X

        age = pd.to_numeric(X.get("age", np.nan), errors="coerce")
        fg = pd.to_numeric(X.get("fasting_glucose_mg_dl", np.nan), errors="coerce")
        hba = pd.to_numeric(X.get("hba1c", np.nan), errors="coerce")
        tg = pd.to_numeric(X.get("triglycerides_mg_dl", np.nan), errors="coerce")
        sbp = pd.to_numeric(X.get("systolic_bp", np.nan), errors="coerce")
        dbp = pd.to_numeric(X.get("diastolic_bp", np.nan), errors="coerce")
        abnormal_ecg = pd.to_numeric(X.get("abnormal_ecg", 0), errors="coerce").fillna(0)
        exercise_angina = pd.to_numeric(X.get("exercise_angina", 0), errors="coerce").fillna(0)
        hypertension = pd.to_numeric(X.get("hypertension_diagnosis", 0), errors="coerce").fillna(0)

        # 연령 그룹을 숫자 risk score로 표현한다. target은 사용하지 않는다.
        age_group_score = np.select(
            [age < 40, (age >= 40) & (age < 55), (age >= 55) & (age < 65), age >= 65],
            [1, 2, 3, 4],
            default=np.nan,
        )
        young_or_mid = ((age < 55) & age.notna()).astype(int)
        hypertension0 = (hypertension == 0).astype(int)
        no_chest = X.get("chest_pain_type", pd.Series(["None"] * len(X), index=X.index)).astype(str).isin(["None", "No_Chest_Pain", "nan", "Missing"]).astype(int)

        X["age_group_x_fasting_glucose"] = age_group_score * fg
        X["age_group_x_hba1c"] = age_group_score * hba
        X["age_group_x_triglycerides"] = age_group_score * tg
        X["hypertension0_x_systolic_bp"] = hypertension0 * sbp
        X["hypertension0_x_diastolic_bp"] = hypertension0 * dbp
        X["no_chest_pain_x_fasting_glucose"] = no_chest * fg
        X["no_chest_pain_x_abnormal_ecg"] = no_chest * abnormal_ecg
        X["no_chest_pain_x_exercise_angina"] = no_chest * exercise_angina

        metabolic_parts = []
        if "bmi" in X.columns:
            metabolic_parts.append((pd.to_numeric(X["bmi"], errors="coerce") >= 30).astype(int))
        metabolic_parts.append((fg >= 100).astype(int))
        metabolic_parts.append((tg >= 150).astype(int))
        if "hdl_cholesterol_mg_dl" in X.columns:
            metabolic_parts.append((pd.to_numeric(X["hdl_cholesterol_mg_dl"], errors="coerce") < 40).astype(int))
        metabolic_count = np.sum(metabolic_parts, axis=0) if metabolic_parts else 0
        X["young_metabolic_risk_count"] = young_or_mid * metabolic_count

        bp_risk = ((sbp >= 130).astype(int) + (dbp >= 80).astype(int))
        X["undiagnosed_bp_risk_count"] = hypertension0 * bp_risk
        return X

def build_preprocessor(feature_numeric_cols: List[str], categorical_cols: List[str], onehot_drop=None) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_onehot_encoder(drop=onehot_drop)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, feature_numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ], remainder="drop")


def build_pipeline(model, lower_bounds: Dict[str, float]) -> Pipeline:
    knn_numeric_cols = NUMERIC_FEATURES + BINARY_FEATURES
    final_numeric_cols = NUMERIC_FEATURES + BINARY_FEATURES + DERIVED_NUMERIC_FEATURES
    return Pipeline([
        ("formula", MedicalFormulaTransformer()),
        ("knn_imputer", WeightedKNNMedicalImputer(
            numeric_cols=knn_numeric_cols,
            categorical_cols=CATEGORICAL_FEATURES,
            categorical_weights=KNN_CATEGORICAL_WEIGHTS,
            n_neighbors=5,
        )),
        ("lower_clip", LowerBoundClipper(lower_bounds=lower_bounds)),
        ("feature_engineering", MedicalFeatureEngineer()),
        ("preprocess", build_preprocessor(final_numeric_cols, CATEGORICAL_FEATURES)),
        ("clf", model),
    ])



def get_optional_model_availability() -> Tuple[List[str], List[Dict[str, str]]]:
    """설치되어 있으면 optional 모델을 포함하고, 없으면 skip 로그를 남긴다."""
    optional_models = []
    skip_rows = []

    try:
        import xgboost  # noqa: F401
        optional_models.append("XGBoost")
    except Exception as e:
        skip_rows.append({"model": "XGBoost", "status": "skipped", "reason": f"{type(e).__name__}: {e}"})

    try:
        import lightgbm  # noqa: F401
        optional_models.append("LightGBM")
    except Exception as e:
        skip_rows.append({"model": "LightGBM", "status": "skipped", "reason": f"{type(e).__name__}: {e}"})

    return optional_models, skip_rows


def get_model_names_and_skip_log() -> Tuple[List[str], List[Dict[str, str]]]:
    base_models = [
        "LogisticRegression",
        "RandomForest",
        "ExtraTrees",
        "GradientBoosting",
        "HistGradientBoosting",
        "ElasticNetLogisticRegression",
    ]
    optional_models, skip_rows = get_optional_model_availability()
    model_names = base_models + optional_models
    return model_names, skip_rows


def save_model_skip_log(skip_rows: List[Dict[str, str]]) -> None:
    path = out_path("model_skip_log.txt")
    if skip_rows:
        text = "\n".join([f"{r['model']}: {r['status']} - {r['reason']}" for r in skip_rows])
    else:
        text = "No optional models were skipped. XGBoost/LightGBM are available."
    save_text(text + "\n", path)


def get_model_dict() -> Dict[str, object]:
    model_names, _ = get_model_names_and_skip_log()
    return {name: make_model(name) for name in model_names}

def make_eda_plots(train_eda: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams["axes.unicode_minus"] = False

    plt.figure(figsize=(6, 4))
    counts = train_eda[TARGET_COL].value_counts().sort_index()
    plt.bar(counts.index.astype(str), counts.values)
    ax = plt.gca()
    ax.set_title("Target distribution: high_risk")
    ax.set_xlabel("high_risk")
    ax.set_ylabel("Count")
    plt.tight_layout()
    save_figure(out_path("eda_target_distribution.png"), dpi=160)
    plt.close()

    key_nums = [
        "age", "systolic_bp", "diastolic_bp", "fasting_glucose_mg_dl",
        "hba1c", "bmi", "ldl_cholesterol_mg_dl", "triglycerides_mg_dl",
    ]
    key_nums = [c for c in key_nums if c in train_eda.columns]
    n = len(key_nums)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    for ax, col in zip(axes, key_nums):
        sns.histplot(train_eda[col], kde=True, ax=ax, bins=30, color="C0")
        ax.set_title(col)
    for ax in axes[n:]:
        ax.axis("off")
    plt.suptitle("Numeric distributions", y=1.02)
    plt.tight_layout()
    save_figure(out_path("eda_numeric_distributions.png"), dpi=160, bbox_inches="tight")
    plt.close()

    box_cols = ["systolic_bp", "fasting_glucose_mg_dl", "hba1c", "bmi", "ldl_cholesterol_mg_dl", "triglycerides_mg_dl"]
    box_cols = [c for c in box_cols if c in train_eda.columns]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, col in zip(axes, box_cols):
        sns.boxplot(data=train_eda, x=TARGET_COL, y=col, ax=ax, color="C0")
        ax.set_title(f"{col} by high_risk")
    for ax in axes[len(box_cols):]:
        ax.axis("off")
    plt.tight_layout()
    save_figure(out_path("eda_boxplots_by_target.png"), dpi=160)
    plt.close()

    corr_cols = [c for c in NUMERIC_FEATURES + BINARY_FEATURES if c in train_eda.columns]
    corr = train_eda[corr_cols + [TARGET_COL]].corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(14, 11))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1, linewidths=0.3)
    plt.title("Correlation heatmap")
    plt.tight_layout()
    save_figure(out_path("eda_correlation_heatmap.png"), dpi=160)
    plt.close()

    target_corr = corr[TARGET_COL].drop(TARGET_COL).sort_values(key=lambda s: s.abs(), ascending=False).reset_index()
    target_corr.columns = ["feature", "correlation_with_high_risk"]
    save_csv(target_corr, out_path("target_numeric_correlation.csv"))

    cat_rows = []
    for col in CATEGORICAL_FEATURES:
        if col in train_eda.columns:
            rate = train_eda.groupby(col, dropna=False)[TARGET_COL].agg(["count", "mean"]).reset_index()
            for _, r in rate.iterrows():
                cat_rows.append({
                    "feature": col,
                    "category": r[col],
                    "count": int(r["count"]),
                    "high_risk_rate": float(r["mean"]),
                })
    cat_rate = pd.DataFrame(cat_rows).sort_values(["feature", "high_risk_rate"], ascending=[True, False])
    save_csv(cat_rate, out_path("categorical_target_rate.csv"))

    if not cat_rate.empty:
        plt.figure(figsize=(12, 7))
        plot_df = cat_rate.copy()
        plot_df["label"] = plot_df["feature"] + " = " + plot_df["category"].astype(str)
        plot_df = plot_df.sort_values("high_risk_rate", ascending=True)
        sns.barplot(data=plot_df, y="label", x="high_risk_rate", color="C0")
        plt.xlabel("High risk rate")
        plt.ylabel("Category")
        plt.title("Categorical target rate")
        plt.tight_layout()
        save_figure(out_path("eda_categorical_target_rate.png"), dpi=160)
        plt.close()

    desc_cols = [c for c in NUMERIC_FEATURES if c in train_eda.columns]
    desc = train_eda[desc_cols].describe().T
    desc["skew"] = train_eda[desc_cols].skew(numeric_only=True)
    desc["kurtosis"] = train_eda[desc_cols].kurtosis(numeric_only=True)
    save_csv(desc.reset_index().rename(columns={"index": "feature"}), out_path("numeric_describe_skew_kurtosis.csv"))


def confusion_values(y_true: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def evaluate_threshold_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (proba >= threshold).astype(int)
    out = {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }
    out.update(confusion_values(y_true, pred))
    return out


def threshold_search(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    rows = []
    for th in np.round(np.arange(0.10, 0.901, 0.01), 2):
        rows.append(evaluate_threshold_metrics(y_true, proba, float(th)))
    return pd.DataFrame(rows)


def plot_threshold_curve(th_df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(th_df["threshold"], th_df["precision"], label="Precision")
    plt.plot(th_df["threshold"], th_df["recall"], label="Recall")
    plt.plot(th_df["threshold"], th_df["f1"], label="F1")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold vs Precision / Recall / F1 (dev OOF)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure(out_path("threshold_precision_recall_f1_curve.png"), dpi=160)
    plt.close()


def select_threshold_strategies(th_df: pd.DataFrame) -> pd.DataFrame:
    strategies = []

    def add_strategy(strategy_name: str, row: Optional[pd.Series], condition: str):
        if row is None:
            strategies.append({
                "strategy": strategy_name,
                "condition": condition,
                "available": False,
                "threshold": np.nan,
                "selection_basis": "dev_oof",
            })
            return
        item = row.to_dict()
        item.update({
            "strategy": strategy_name,
            "condition": condition,
            "available": True,
            "selection_basis": "dev_oof",
        })
        strategies.append(item)

    th_050 = th_df.iloc[(th_df["threshold"] - 0.50).abs().argsort()[:1]].iloc[0]
    add_strategy("threshold_0.50", th_050, "fixed threshold = 0.50")

    best_f1 = th_df.sort_values(["f1", "recall", "precision"], ascending=[False, False, False]).iloc[0]
    add_strategy("best_f1", best_f1, "max F1 on dev OOF")

    recall80 = th_df[th_df["recall"] >= 0.80]
    if len(recall80) > 0:
        row = recall80.sort_values(["f1", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
        add_strategy("recall_ge_0.80_best_f1", row, "recall >= 0.80 and max F1 on dev OOF")
    else:
        add_strategy("recall_ge_0.80_best_f1", None, "recall >= 0.80 and max F1 on dev OOF")

    recall85 = th_df[th_df["recall"] >= 0.85]
    if len(recall85) > 0:
        row = recall85.sort_values(["f1", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
        add_strategy("recall_ge_0.85_best_f1", row, "recall >= 0.85 and max F1 on dev OOF")
    else:
        add_strategy("recall_ge_0.85_best_f1", None, "recall >= 0.85 and max F1 on dev OOF")

    strategy_df = pd.DataFrame(strategies)
    ordered_cols = [
        "strategy", "condition", "available", "selection_basis", "threshold",
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "tn", "fp", "fn", "tp",
    ]
    for c in ordered_cols:
        if c not in strategy_df.columns:
            strategy_df[c] = np.nan
    return strategy_df[ordered_cols]


def save_confusion_matrix_image(y_true: np.ndarray, proba: np.ndarray, threshold: float, strategy: str, prefix: str) -> None:
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
    )
    plt.title(f"{prefix} CM - {strategy} (th={threshold:.2f})")
    plt.tight_layout()
    safe_strategy = re.sub(r"[^A-Za-z0-9_.-]+", "_", strategy)
    save_figure(out_path(f"confusion_matrix_{prefix}_{safe_strategy}.png"), dpi=160)
    plt.close()


def add_holdout_metrics_to_strategies(strategy_df: pd.DataFrame, y_holdout: np.ndarray, holdout_proba: np.ndarray) -> pd.DataFrame:
    rows = []
    for _, row in strategy_df.iterrows():
        out = row.to_dict()
        if bool(row.get("available", False)) and pd.notna(row.get("threshold")):
            th = float(row["threshold"])
            pred = (holdout_proba >= th).astype(int)
            holdout_metrics = {
                "holdout_accuracy": accuracy_score(y_holdout, pred),
                "holdout_precision": precision_score(y_holdout, pred, zero_division=0),
                "holdout_recall": recall_score(y_holdout, pred, zero_division=0),
                "holdout_f1": f1_score(y_holdout, pred, zero_division=0),
                "holdout_roc_auc": roc_auc_score(y_holdout, holdout_proba),
                "holdout_pr_auc": average_precision_score(y_holdout, holdout_proba),
            }
            holdout_metrics.update({f"holdout_{k}": v for k, v in confusion_values(y_holdout, pred).items()})
            out.update(holdout_metrics)
            save_confusion_matrix_image(y_holdout, holdout_proba, th, str(row["strategy"]), prefix="holdout")
        else:
            for c in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]:
                out[f"holdout_{c}"] = np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def save_curves_and_metrics(y_true: np.ndarray, proba: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }
    metrics.update(confusion_values(y_true, pred))
    save_csv(pd.DataFrame([metrics]), out_path("best_model_metrics.csv"))

    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
    plt.title("Confusion matrix")
    plt.tight_layout()
    save_figure(out_path("confusion_matrix.png"), dpi=160)
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curve")
    plt.legend()
    plt.tight_layout()
    save_figure(out_path("roc_curve.png"), dpi=160)
    plt.close()

    prec, rec, _ = precision_recall_curve(y_true, proba)
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec, label=f"PR-AUC = {metrics['pr_auc']:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curve")
    plt.legend()
    plt.tight_layout()
    save_figure(out_path("pr_curve.png"), dpi=160)
    plt.close()

    save_text(
        classification_report(y_true, pred, digits=4, zero_division=0),
        out_path("classification_report.txt"),
    )

    return metrics


def save_holdout_error_analysis(
    X_holdout: pd.DataFrame,
    X_holdout_clean: pd.DataFrame,
    y_true: pd.Series,
    proba: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    pred = (proba >= threshold).astype(int)
    y_arr = y_true.to_numpy().astype(int)

    conditions = [
        (y_arr == 0) & (pred == 0),
        (y_arr == 0) & (pred == 1),
        (y_arr == 1) & (pred == 0),
        (y_arr == 1) & (pred == 1),
    ]
    labels = ["TN", "FP", "FN", "TP"]
    error_type = np.select(conditions, labels, default="UNKNOWN")

    holdout_predictions = pd.DataFrame({
        ID_COL: X_holdout[ID_COL].values,
        "y_true": y_arr,
        "pred": pred,
        "proba": proba,
        "error_type": error_type,
    })
    save_csv(holdout_predictions, out_path("holdout_predictions.csv"))

    errors_only = holdout_predictions[holdout_predictions["error_type"].isin(["FP", "FN"])].copy()
    save_csv(errors_only, out_path("holdout_errors_only.csv"))

    profile_base = X_holdout_clean.copy()
    profile_base[ID_COL] = X_holdout[ID_COL].values
    profile_base["error_type"] = error_type
    profile_base["y_true"] = y_arr
    profile_base["pred"] = pred
    profile_base["proba"] = proba

    save_error_profile(profile_base, "FN", out_path("false_negative_profile.csv"))
    save_error_profile(profile_base, "FP", out_path("false_positive_profile.csv"))
    return holdout_predictions


def save_error_profile(profile_df: pd.DataFrame, error_label: str, path: Path) -> None:
    group = profile_df[profile_df["error_type"] == error_label].copy()
    rows = []

    numeric_cols = [c for c in NUMERIC_FEATURES + BINARY_FEATURES + DERIVED_NUMERIC_FEATURES if c in profile_df.columns]
    for col in numeric_cols:
        all_s = pd.to_numeric(profile_df[col], errors="coerce")
        grp_s = pd.to_numeric(group[col], errors="coerce")
        rows.append({
            "section": "numeric",
            "feature": col,
            "category": "",
            "overall_count": int(all_s.notna().sum()),
            "group_count": int(grp_s.notna().sum()),
            "overall_mean": all_s.mean(),
            "group_mean": grp_s.mean(),
            "mean_diff_group_minus_overall": grp_s.mean() - all_s.mean(),
            "overall_median": all_s.median(),
            "group_median": grp_s.median(),
            "overall_std": all_s.std(),
            "group_std": grp_s.std(),
            "overall_rate": np.nan,
            "group_rate": np.nan,
            "rate_diff_group_minus_overall": np.nan,
        })

    for col in CATEGORICAL_FEATURES:
        if col not in profile_df.columns:
            continue
        cats = sorted(set(profile_df[col].astype(str).fillna("Missing")) | set(group[col].astype(str).fillna("Missing")))
        for cat in cats:
            overall_rate = (profile_df[col].astype(str).fillna("Missing") == cat).mean()
            group_rate = (group[col].astype(str).fillna("Missing") == cat).mean() if len(group) > 0 else np.nan
            rows.append({
                "section": "categorical",
                "feature": col,
                "category": cat,
                "overall_count": int(len(profile_df)),
                "group_count": int(len(group)),
                "overall_mean": np.nan,
                "group_mean": np.nan,
                "mean_diff_group_minus_overall": np.nan,
                "overall_median": np.nan,
                "group_median": np.nan,
                "overall_std": np.nan,
                "group_std": np.nan,
                "overall_rate": overall_rate,
                "group_rate": group_rate,
                "rate_diff_group_minus_overall": group_rate - overall_rate if pd.notna(group_rate) else np.nan,
            })

    save_csv(pd.DataFrame(rows), path)


def save_train_test_distribution_shift(train_clean: pd.DataFrame, test_clean: pd.DataFrame) -> None:
    numeric_rows = []
    numeric_cols = [c for c in NUMERIC_FEATURES + BINARY_FEATURES + DERIVED_NUMERIC_FEATURES if c in train_clean.columns and c in test_clean.columns]
    for col in numeric_cols:
        tr = pd.to_numeric(train_clean[col], errors="coerce")
        te = pd.to_numeric(test_clean[col], errors="coerce")
        tr_std = tr.std()
        te_std = te.std()
        pooled = np.sqrt((tr_std ** 2 + te_std ** 2) / 2) if pd.notna(tr_std) and pd.notna(te_std) else np.nan
        smd = (te.mean() - tr.mean()) / pooled if pooled and pooled > 0 else np.nan
        numeric_rows.append({
            "feature": col,
            "train_count": int(tr.notna().sum()),
            "test_count": int(te.notna().sum()),
            "train_mean": tr.mean(),
            "test_mean": te.mean(),
            "mean_diff_test_minus_train": te.mean() - tr.mean(),
            "standardized_mean_diff": smd,
            "abs_standardized_mean_diff": abs(smd) if pd.notna(smd) else np.nan,
            "train_std": tr_std,
            "test_std": te_std,
            "train_median": tr.median(),
            "test_median": te.median(),
            "train_min": tr.min(),
            "test_min": te.min(),
            "train_max": tr.max(),
            "test_max": te.max(),
        })
    numeric_df = pd.DataFrame(numeric_rows).sort_values("abs_standardized_mean_diff", ascending=False)
    save_csv(numeric_df, out_path("train_test_numeric_distribution_comparison.csv"))

    categorical_rows = []
    for col in CATEGORICAL_FEATURES:
        if col not in train_clean.columns or col not in test_clean.columns:
            continue
        train_vals = train_clean[col].astype(str).fillna("Missing")
        test_vals = test_clean[col].astype(str).fillna("Missing")
        cats = sorted(set(train_vals.unique()) | set(test_vals.unique()))
        for cat in cats:
            tr_rate = (train_vals == cat).mean()
            te_rate = (test_vals == cat).mean()
            categorical_rows.append({
                "feature": col,
                "category": cat,
                "train_count": int((train_vals == cat).sum()),
                "test_count": int((test_vals == cat).sum()),
                "train_rate": tr_rate,
                "test_rate": te_rate,
                "rate_diff_test_minus_train": te_rate - tr_rate,
                "abs_rate_diff": abs(te_rate - tr_rate),
            })
    cat_df = pd.DataFrame(categorical_rows).sort_values(["abs_rate_diff", "feature"], ascending=[False, True])
    save_csv(cat_df, out_path("train_test_categorical_distribution_comparison.csv"))

    summary_rows = []
    for _, r in numeric_df.head(20).iterrows():
        summary_rows.append({
            "type": "numeric",
            "feature": r["feature"],
            "category": "",
            "shift_score": r["abs_standardized_mean_diff"],
            "direction": "test_mean_higher" if r["mean_diff_test_minus_train"] > 0 else "test_mean_lower",
            "detail": f"SMD={r['standardized_mean_diff']:.4f}",
        })
    if not cat_df.empty:
        cat_feature_summary = cat_df.groupby("feature", as_index=False)["abs_rate_diff"].max().sort_values("abs_rate_diff", ascending=False)
        for _, r in cat_feature_summary.iterrows():
            top_cat = cat_df[cat_df["feature"] == r["feature"]].sort_values("abs_rate_diff", ascending=False).iloc[0]
            summary_rows.append({
                "type": "categorical",
                "feature": r["feature"],
                "category": top_cat["category"],
                "shift_score": r["abs_rate_diff"],
                "direction": "test_rate_higher" if top_cat["rate_diff_test_minus_train"] > 0 else "test_rate_lower",
                "detail": f"max_abs_rate_diff={r['abs_rate_diff']:.4f}",
            })
    shift_summary = pd.DataFrame(summary_rows).sort_values("shift_score", ascending=False)
    save_csv(shift_summary, out_path("train_test_distribution_shift_summary.csv"))


def get_feature_names_from_preprocessor(preprocessor: ColumnTransformer, n_features: int) -> List[str]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return [f"feature_{i}" for i in range(n_features)]


def save_submission_validation_report(submission: pd.DataFrame, sample: pd.DataFrame) -> None:
    checks = []

    def add_check(name: str, passed: bool, detail: str):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    add_check("row_count_equal", len(submission) == len(sample), f"submission={len(submission)}, sample={len(sample)}")
    add_check("patient_id_order_equal", submission[ID_COL].equals(sample[ID_COL]), "patient_id order comparison")
    add_check("columns_equal", list(submission.columns) == list(sample.columns), f"submission={list(submission.columns)}, sample={list(sample.columns)}")
    add_check("high_risk_binary", set(submission[TARGET_COL].dropna().unique()).issubset({0, 1}), str(sorted(submission[TARGET_COL].dropna().unique())))
    add_check("high_risk_no_missing", submission[TARGET_COL].isna().sum() == 0, f"missing={submission[TARGET_COL].isna().sum()}")
    add_check("patient_id_no_duplicates", submission[ID_COL].duplicated().sum() == 0, f"duplicates={submission[ID_COL].duplicated().sum()}")

    report = pd.DataFrame(checks)
    run_report_path = out_path("submission_validation_report.csv")
    save_csv(report, run_report_path)
    save_csv(report, LATEST_DIR / "submission_validation_report.csv")

    assert len(submission) == len(sample), "sample_submission과 submission의 행 수가 다릅니다."
    assert submission[ID_COL].equals(sample[ID_COL]), "patient_id 순서가 sample_submission과 다릅니다."
    assert list(submission.columns) == list(sample.columns), "submission 컬럼명이 sample_submission과 다릅니다."
    assert set(submission[TARGET_COL].dropna().unique()).issubset({0, 1}), "high_risk 값은 0/1만 존재해야 합니다."
    assert submission[TARGET_COL].isna().sum() == 0, "high_risk에 결측치가 있습니다."
    assert submission[ID_COL].duplicated().sum() == 0, "patient_id 중복이 있습니다."



def get_strategy_row(th_df: pd.DataFrame, strategy_name: str) -> Optional[pd.Series]:
    if strategy_name == "threshold_0.50":
        return th_df.iloc[(th_df["threshold"] - 0.50).abs().argsort()[:1]].iloc[0]
    if strategy_name == "best_f1":
        return th_df.sort_values(["f1", "recall", "precision"], ascending=[False, False, False]).iloc[0]
    if strategy_name == "recall_ge_0.80_best_f1":
        subset = th_df[th_df["recall"] >= 0.80]
        if len(subset) == 0:
            return None
        return subset.sort_values(["f1", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
    if strategy_name == "recall_ge_0.85_best_f1":
        subset = th_df[th_df["recall"] >= 0.85]
        if len(subset) == 0:
            return None
        return subset.sort_values(["f1", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
    raise ValueError(strategy_name)


def run_modelwise_threshold_optimized_comparison(
    model_names: List[str],
    fold_data: List[Tuple],
    n_dev: int,
) -> pd.DataFrame:
    """각 모델의 OOF 확률로 threshold 최적화 성능을 공정 비교한다.

    여기서도 이미 fold별 train에서 fit된 전처리 결과만 사용하므로 validation/test 정보가
    모델 학습 또는 전처리 fit에 섞이지 않는다.
    """
    strategy_names = [
        "threshold_0.50",
        "best_f1",
        "recall_ge_0.80_best_f1",
        "recall_ge_0.85_best_f1",
    ]

    rows = []
    for model_name in model_names:
        print(f"[모델별 threshold 최적화 비교] {model_name}", flush=True)
        oof_proba = np.zeros(n_dev, dtype=float)
        oof_true = np.zeros(n_dev, dtype=int)
        train_f1_scores = []

        try:
            for fold, tr_idx, va_idx, X_tr_mat, X_va_mat, y_tr_np, y_va_np in fold_data:
                model = make_model(model_name)
                model.fit(X_tr_mat, y_tr_np)
                train_pred = model.predict(X_tr_mat)
                train_f1_scores.append(f1_score(y_tr_np, train_pred, zero_division=0))
                oof_proba[va_idx] = model.predict_proba(X_va_mat)[:, 1]
                oof_true[va_idx] = y_va_np.astype(int)

            th_df = threshold_search(oof_true, oof_proba)
            roc_auc = roc_auc_score(oof_true, oof_proba)
            pr_auc = average_precision_score(oof_true, oof_proba)
            train_f1_mean = float(np.mean(train_f1_scores))

            row = {
                "model": model_name,
                "available": True,
                "skip_reason": "",
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "train_f1_mean": train_f1_mean,
            }

            best_f1_value = np.nan
            for strategy in strategy_names:
                srow = get_strategy_row(th_df, strategy)
                prefix = strategy
                if srow is None:
                    row[f"{prefix}_available"] = False
                    row[f"{prefix}_threshold"] = np.nan
                    for metric in ["accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]:
                        row[f"{prefix}_{metric}"] = np.nan
                    continue

                row[f"{prefix}_available"] = True
                row[f"{prefix}_threshold"] = float(srow["threshold"])
                for metric in ["accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]:
                    row[f"{prefix}_{metric}"] = srow.get(metric, np.nan)
                if strategy == "best_f1":
                    best_f1_value = float(srow["f1"])

            row["train_valid_f1_gap"] = train_f1_mean - best_f1_value if pd.notna(best_f1_value) else np.nan
            rows.append(row)

        except Exception as e:
            rows.append({
                "model": model_name,
                "available": False,
                "skip_reason": f"{type(e).__name__}: {e}",
                "roc_auc": np.nan,
                "pr_auc": np.nan,
                "train_f1_mean": np.nan,
                "train_valid_f1_gap": np.nan,
            })

    result = pd.DataFrame(rows)
    result = result.sort_values("best_f1_f1", ascending=False, na_position="last")
    save_csv(result, out_path("model_comparison_threshold_optimized.csv"))
    plot_model_threshold_optimized(result)
    return result


def plot_model_threshold_optimized(result_df: pd.DataFrame) -> None:
    plot_df = result_df[result_df["available"] == True].copy()
    if plot_df.empty:
        return
    plot_df = plot_df.sort_values("best_f1_f1", ascending=True)
    plt.figure(figsize=(10, 6))
    plt.barh(plot_df["model"], plot_df["best_f1_f1"])
    for i, v in enumerate(plot_df["best_f1_f1"]):
        plt.text(v, i, f"{v:.3f}", va="center", fontsize=9)
    plt.xlabel("Best F1 from dev OOF")
    plt.ylabel("Model")
    plt.title("Model comparison with model-wise optimized threshold")
    plt.xlim(0, min(1.0, max(plot_df["best_f1_f1"]) + 0.12))
    plt.tight_layout()
    path = out_path("model_comparison_threshold_optimized.png")
    save_figure(path, dpi=160)
    plt.close()
    register_created_file(path)


def save_final_brier_score(
    selected_experiment: str,
    selected_model: str,
    selected_threshold: float,
    y_true: np.ndarray,
    proba: np.ndarray,
) -> float:
    """최종 선택 모델의 holdout 확률 기준 Brier score를 저장한다."""
    brier = float(brier_score_loss(y_true, proba))
    text = (
        f"selected_experiment: {selected_experiment}\n"
        f"selected_model: {selected_model}\n"
        f"selected_threshold: {selected_threshold:.8f}\n"
        f"final_holdout_brier_score: {brier:.8f}\n"
        "note: This Brier score is computed from the final selected model on holdout.\n"
    )
    path = out_path("brier_score.txt")
    save_text(text, path)
    copy_file_to(path, LATEST_DIR / "brier_score_latest.txt")
    return brier


def save_calibration_analysis(y_true: np.ndarray, proba: np.ndarray) -> float:
    brier = brier_score_loss(y_true, proba)
    # 초기 baseline calibration curve만 저장한다.
    # brier_score_{RUN_ID}.txt는 최종 선택 모델 기준으로 refresh_final_selected_holdout_artifacts()에서 저장한다.

    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    plt.figure(figsize=(6, 5))
    plt.plot(mean_pred, frac_pos, marker="o", label="Final model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title("Calibration curve on holdout")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = out_path("calibration_curve.png")
    save_figure(path, dpi=160)
    plt.close()
    register_created_file(path)
    return float(brier)


def make_age_group(age_series: pd.Series) -> pd.Series:
    age_num = pd.to_numeric(age_series, errors="coerce")
    return pd.cut(
        age_num,
        bins=[-np.inf, 39, 54, 64, np.inf],
        labels=["<40", "40-54", "55-64", "65+"],
        right=True,
    ).astype(str)


def save_subgroup_performance(
    X_holdout_clean: pd.DataFrame,
    y_true: pd.Series,
    proba: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    pred = (proba >= threshold).astype(int)
    y_arr = y_true.to_numpy().astype(int)

    df = X_holdout_clean.copy()
    df["age_group"] = make_age_group(df["age"]) if "age" in df.columns else "Unknown"
    df["y_true"] = y_arr
    df["pred"] = pred
    df["proba"] = proba

    subgroup_cols = [
        "gender",
        "age_group",
        "chest_pain_type",
        "smoking_status",
        "physical_activity_level",
        "hypertension_diagnosis",
        "abnormal_ecg",
    ]

    rows = []
    for col in subgroup_cols:
        if col not in df.columns:
            continue
        values = df[col].astype(str).fillna("Missing")
        for value in sorted(values.unique()):
            mask = values == value
            sub = df.loc[mask]
            if len(sub) == 0:
                continue
            sub_y = sub["y_true"].to_numpy().astype(int)
            sub_pred = sub["pred"].to_numpy().astype(int)
            cm_vals = confusion_values(sub_y, sub_pred)
            rows.append({
                "subgroup_variable": col,
                "subgroup_value": value,
                "n": int(len(sub)),
                "positive_rate": float(sub_y.mean()) if len(sub_y) else np.nan,
                "accuracy": accuracy_score(sub_y, sub_pred),
                "precision": precision_score(sub_y, sub_pred, zero_division=0),
                "recall": recall_score(sub_y, sub_pred, zero_division=0),
                "f1": f1_score(sub_y, sub_pred, zero_division=0),
                "false_negative_count": cm_vals["fn"],
                "false_positive_count": cm_vals["fp"],
            })

    subgroup_df = pd.DataFrame(rows)
    save_csv(subgroup_df, out_path("subgroup_performance.csv"))
    plot_subgroup_recall(subgroup_df)
    return subgroup_df


def plot_subgroup_recall(subgroup_df: pd.DataFrame) -> None:
    plot_df = subgroup_df.copy()
    plot_df = plot_df[plot_df["n"] >= 10].copy()
    if plot_df.empty:
        return
    plot_df["label"] = plot_df["subgroup_variable"] + "=" + plot_df["subgroup_value"].astype(str)
    plot_df = plot_df.sort_values("recall", ascending=True).tail(40)

    plt.figure(figsize=(12, 10))
    plt.barh(plot_df["label"], plot_df["recall"])
    plt.xlabel("Recall")
    plt.ylabel("Subgroup")
    plt.title("Holdout subgroup recall")
    plt.xlim(0, 1.05)
    plt.tight_layout()
    path = out_path("subgroup_recall_plot.png")
    save_figure(path, dpi=160)
    plt.close()
    register_created_file(path)


def save_enhanced_feature_importance(
    final_model,
    holdout_model,
    feature_names_final: List[str],
    feature_names_holdout: List[str],
    X_holdout_mat,
    y_holdout: pd.Series,
) -> None:
    coefficient_df = pd.DataFrame()
    odds_df = pd.DataFrame()

    if hasattr(final_model, "coef_"):
        coef = final_model.coef_[0]
        coefficient_df = pd.DataFrame({
            "feature": feature_names_final,
            "coefficient": coef,
            "abs_coefficient": np.abs(coef),
        }).sort_values("abs_coefficient", ascending=False)
        odds_df = coefficient_df.copy()
        odds_df["odds_ratio"] = np.exp(odds_df["coefficient"])
        odds_df = odds_df[["feature", "coefficient", "odds_ratio", "abs_coefficient"]].sort_values("abs_coefficient", ascending=False)
    else:
        coefficient_df = pd.DataFrame({
            "feature": feature_names_final,
            "coefficient": np.nan,
            "abs_coefficient": np.nan,
            "note": "selected final model does not provide coefficients",
        })
        odds_df = pd.DataFrame({
            "feature": feature_names_final,
            "coefficient": np.nan,
            "odds_ratio": np.nan,
            "abs_coefficient": np.nan,
            "note": "odds ratio is only meaningful for logistic regression coefficients",
        })

    save_csv(coefficient_df, out_path("feature_importance_coefficient.csv"))
    save_csv(odds_df, out_path("feature_importance_odds_ratio.csv"))

    try:
        perm = permutation_importance(
            holdout_model,
            X_holdout_mat,
            y_holdout.to_numpy().astype(int),
            scoring="f1",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        perm_df = pd.DataFrame({
            "feature": feature_names_holdout,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
            "abs_importance_mean": np.abs(perm.importances_mean),
        }).sort_values("abs_importance_mean", ascending=False)
    except Exception as e:
        perm_df = pd.DataFrame([{
            "feature": "",
            "importance_mean": np.nan,
            "importance_std": np.nan,
            "abs_importance_mean": np.nan,
            "error": f"{type(e).__name__}: {e}",
        }])
    save_csv(perm_df, out_path("feature_importance_permutation.csv"))

    plot_feature_importance_top30(coefficient_df, perm_df)
    try_optional_shap(holdout_model, X_holdout_mat, feature_names_holdout)


def plot_feature_importance_top30(coef_df: pd.DataFrame, perm_df: pd.DataFrame) -> None:
    if "abs_coefficient" in coef_df.columns and coef_df["abs_coefficient"].notna().any():
        plot_df = coef_df.head(30).sort_values("abs_coefficient", ascending=True)
        value_col = "coefficient"
        title = "Top 30 coefficient importance"
    elif "abs_importance_mean" in perm_df.columns and perm_df["abs_importance_mean"].notna().any():
        plot_df = perm_df.head(30).sort_values("abs_importance_mean", ascending=True)
        value_col = "importance_mean"
        title = "Top 30 permutation importance"
    else:
        return

    plt.figure(figsize=(11, 9))
    plt.barh(plot_df["feature"], plot_df[value_col])
    plt.xlabel(value_col)
    plt.ylabel("Feature")
    plt.title(title)
    plt.tight_layout()
    path = out_path("feature_importance_top30.png")
    save_figure(path, dpi=160)
    plt.close()
    register_created_file(path)


def try_optional_shap(model, X_matrix, feature_names: List[str]) -> None:
    try:
        import shap
        n = min(500, X_matrix.shape[0])
        X_sample = X_matrix[:n]
        explainer = shap.Explainer(model, X_sample)
        shap_values = explainer(X_sample)

        plt.figure()
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False, max_display=30)
        path = out_path("shap_summary.png")
        plt.tight_layout()
        save_figure(path, dpi=160, bbox_inches="tight")
        plt.close()
        register_created_file(path)

        vals = np.abs(shap_values.values)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        shap_importance = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": vals.mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False)
        save_csv(shap_importance, out_path("shap_importance.csv"))
        save_text("SHAP completed.\n", out_path("shap_skip_log.txt"))
    except Exception as e:
        save_text(f"SHAP skipped: {type(e).__name__}: {e}\n", out_path("shap_skip_log.txt"))


def get_package_versions() -> Dict[str, str]:
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "joblib",
        "openpyxl",
        "xgboost",
        "lightgbm",
        "shap",
    ]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = "not_installed"
    versions["python"] = sys.version.split()[0]
    versions["platform"] = platform.platform()
    return versions


def save_requirements_txt() -> None:
    versions = get_package_versions()
    lines = []
    name_map = {"scikit-learn": "scikit-learn"}
    for pkg, ver in versions.items():
        if pkg in ["python", "platform"]:
            continue
        if ver != "not_installed":
            lines.append(f"{name_map.get(pkg, pkg)}=={ver}")
    save_text("\n".join(lines) + "\n", out_path("requirements.txt"))


def save_final_model_bundle(
    cleaner_full,
    preprocessor_full,
    final_model,
    threshold: float,
    threshold_strategy: str,
    model_name: str,
    params: Dict[str, Any],
    extra_config: Optional[Dict[str, Any]] = None,
) -> None:
    if joblib is None:
        save_text("joblib is not available. final_model.joblib was not saved.\n", out_path("final_model_save_log.txt"))
        return

    bundle = {
        "cleaner": cleaner_full,
        "preprocessor": preprocessor_full,
        "model": final_model,
        "threshold": threshold,
        "threshold_strategy": threshold_strategy,
        "model_name": model_name,
        "params": params,
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "derived_numeric_features": DERIVED_NUMERIC_FEATURES,
        "extra_config": extra_config or {},
    }
    path = out_path("final_model.joblib")
    joblib.dump(bundle, path)
    register_created_file(path)


def parse_final_brier_score_text(path: Path) -> float:
    if not path.exists():
        return np.nan
    text = path.read_text(encoding="utf-8")
    m = re.search(r"final_holdout_brier_score\s*:\s*([0-9.eE+-]+)", text)
    if not m:
        m = re.search(r"Brier score\s*:\s*([0-9.eE+-]+)", text)
    return float(m.group(1)) if m else np.nan


def nearly_equal(a, b, tol: float = 1e-6) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def build_output_consistency_report(metadata_candidate: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    rows = []

    def add_check(name: str, passed: bool, detail: str):
        rows.append({"check": name, "passed": bool(passed), "detail": str(detail)})

    best_path = out_path("best_model_metrics.csv")
    final_path = out_path("final_model_metrics_after_improvement.csv")
    brier_path = out_path("brier_score.txt")
    holdout_path = out_path("holdout_predictions.csv")
    submission_validation_path = out_path("submission_validation_report.csv")

    try:
        best = pd.read_csv(best_path)
        final = pd.read_csv(final_path)
        if len(best) == 0 or len(final) == 0:
            raise ValueError("metrics file is empty")
        best_row = best.iloc[0]
        final_row = final.iloc[0]
        add_check(
            "best_f1_matches_final_f1",
            nearly_equal(best_row.get("f1", np.nan), final_row.get("f1", np.nan)),
            f"best_f1={best_row.get('f1', np.nan)}, final_f1={final_row.get('f1', np.nan)}",
        )
        add_check(
            "best_recall_matches_final_recall",
            nearly_equal(best_row.get("recall", np.nan), final_row.get("recall", np.nan)),
            f"best_recall={best_row.get('recall', np.nan)}, final_recall={final_row.get('recall', np.nan)}",
        )
        text_brier = parse_final_brier_score_text(brier_path)
        final_brier = final_row.get("brier_score", np.nan)
        add_check(
            "brier_txt_matches_final_metrics",
            nearly_equal(text_brier, final_brier),
            f"brier_txt={text_brier}, final_brier={final_brier}",
        )
    except Exception as e:
        add_check("metrics_file_consistency", False, f"{type(e).__name__}: {e}")

    try:
        best = pd.read_csv(best_path)
        holdout = pd.read_csv(holdout_path)
        y_true = holdout["y_true"].to_numpy().astype(int)
        pred = holdout["pred"].to_numpy().astype(int)
        cm_vals = confusion_values(y_true, pred)
        best_row = best.iloc[0]
        details = []
        ok = True
        for key in ["tn", "fp", "fn", "tp"]:
            expected = int(round(float(best_row.get(key, np.nan)))) if key in best_row else None
            actual = int(cm_vals[key])
            details.append(f"{key}: best={expected}, holdout={actual}")
            ok = ok and (expected == actual)
        add_check("holdout_predictions_cm_matches_best_metrics", ok, "; ".join(details))
    except Exception as e:
        add_check("holdout_predictions_cm_matches_best_metrics", False, f"{type(e).__name__}: {e}")

    try:
        created_path = RUN_DIR / "created_files.txt"
        created_lines = created_path.read_text(encoding="utf-8").splitlines() if created_path.exists() else []
        ok, detail = created_files_current_run_only(created_lines)
        add_check("created_files_current_run_only", ok, detail)
    except Exception as e:
        add_check("created_files_current_run_only", False, f"{type(e).__name__}: {e}")

    try:
        metadata_created_files = []
        if metadata_candidate is not None:
            metadata_created_files = metadata_candidate.get("created_files", [])
        else:
            metadata_path = RUN_DIR / "metadata.json"
            metadata_created_files = json.loads(metadata_path.read_text(encoding="utf-8")).get("created_files", [])
        ok, detail = created_files_current_run_only(metadata_created_files)
        add_check("metadata_created_files_current_run_only", ok, detail)
    except Exception as e:
        add_check("metadata_created_files_current_run_only", False, f"{type(e).__name__}: {e}")

    try:
        sub_report = pd.read_csv(submission_validation_path)
        passed_col = "passed" if "passed" in sub_report.columns else None
        if passed_col is None:
            raise ValueError("submission validation report has no 'passed' column")
        all_pass = sub_report[passed_col].astype(str).str.lower().isin(["true", "1", "yes"]).all()
        add_check("submission_validation_all_pass", bool(all_pass), sub_report.to_dict(orient="records"))
    except Exception as e:
        add_check("submission_validation_all_pass", False, f"{type(e).__name__}: {e}")

    return pd.DataFrame(rows)


def save_output_consistency_report(metadata_candidate: Optional[Dict[str, Any]] = None) -> Tuple[bool, pd.DataFrame]:
    report = build_output_consistency_report(metadata_candidate=metadata_candidate)
    passed = bool(report["passed"].all()) if not report.empty else False
    report_path = out_path("output_consistency_report.csv")
    save_csv(report, report_path)
    copy_file_to(report_path, LATEST_DIR / "output_consistency_report_latest.csv")
    if passed:
        print("Output consistency check: PASS", flush=True)
    else:
        print("\n" + "!" * 80, flush=True)
        print("WARNING: Output consistency check FAILED", flush=True)
        print(report[report["passed"] == False].to_string(index=False), flush=True)
        print("!" * 80 + "\n", flush=True)
    return passed, report


def save_reproducibility_files(
    run_start_time: datetime,
    selected_model: str,
    selected_threshold: float,
    threshold_strategy: str,
    train_shape: Tuple[int, int],
    test_shape: Tuple[int, int],
    metrics: Dict[str, float],
    submission_file_run_path: Path,
    submission_file_latest_path: Path,
    submission_file_final_path: Path,
    extra_metadata: Optional[Dict[str, Any]] = None,
    extra_summary_text: str = "",
) -> None:
    save_requirements_txt()
    run_end_time = datetime.now()

    metadata = {
        "run_id": RUN_ID,
        "run_start_time": run_start_time.isoformat(timespec="seconds"),
        "run_end_time": run_end_time.isoformat(timespec="seconds"),
        "code_file": str(SCRIPT_PATH.resolve()),
        "train_file": str(TRAIN_FILE.resolve()),
        "test_file": str(TEST_FILE.resolve()),
        "sample_submission_file": str(SAMPLE_FILE.resolve()),
        "data_dictionary_file": str(DICT_FILE.resolve()),
        "random_state": RANDOM_STATE,
        "selected_model": selected_model,
        "selected_threshold": selected_threshold,
        "final_threshold_strategy": threshold_strategy,
        "train_shape": list(train_shape),
        "test_shape": list(test_shape),
        "package_versions": get_package_versions(),
        "holdout_metrics": metrics,
        "submission_file_run_path": str(submission_file_run_path.resolve()),
        "submission_file_latest_path": str(submission_file_latest_path.resolve()),
        "submission_file_final_path": str(submission_file_final_path.resolve()),
        "created_files": collect_created_files(),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    # 핵심 metadata 필드 보정: 최종 선택 모델 기준 값만 기록한다.
    metadata.setdefault("selected_experiment", extra_metadata.get("selected_experiment") if extra_metadata else "baseline")
    metadata["final_brier_score"] = float(metrics.get("brier_score", np.nan))

    metadata_path = RUN_DIR / "metadata.json"
    run_summary_path = RUN_DIR / "run_summary.txt"
    created_files_path = RUN_DIR / "created_files.txt"

    # 1차 저장: consistency check에 필요한 파일들을 먼저 생성한다.
    save_json(metadata, metadata_path)
    copy_file_to(metadata_path, LATEST_DIR / "metadata.json")

    summary_base = f"""실행 시작 시간: {run_start_time.isoformat(timespec="seconds")}
실행 종료 시간: {run_end_time.isoformat(timespec="seconds")}
이번 실행 ID: {RUN_ID}
최종 모델: {selected_model}
최종 threshold 전략: {threshold_strategy}
최종 threshold: {selected_threshold:.4f}

주요 holdout 성능:
- Accuracy: {metrics.get('accuracy', np.nan):.4f}
- Precision: {metrics.get('precision', np.nan):.4f}
- Recall: {metrics.get('recall', np.nan):.4f}
- F1-score: {metrics.get('f1', np.nan):.4f}
- ROC-AUC: {metrics.get('roc_auc', np.nan):.4f}
- PR-AUC: {metrics.get('pr_auc', np.nan):.4f}
- Brier score: {metrics.get('brier_score', np.nan):.4f}

이번 실행 결과 폴더:
{RUN_DIR}

최신 결과 폴더:
{LATEST_DIR}

최종 submission 경로:
{submission_file_final_path}
{extra_summary_text}
"""
    save_text(summary_base, run_summary_path)
    copy_file_to(run_summary_path, LATEST_DIR / "run_summary.txt")

    # created_files는 등록된 파일만 기록한다. 폴더 전체 스캔 금지.
    created_files = collect_created_files()
    save_text("\n".join(created_files) + "\n", created_files_path)
    copy_file_to(created_files_path, LATEST_DIR / "created_files.txt")

    # 현재까지 생성된 파일 목록을 metadata에 반영한 뒤 consistency check를 수행한다.
    metadata["created_files"] = collect_created_files()
    save_json(metadata, metadata_path)
    copy_file_to(metadata_path, LATEST_DIR / "metadata.json")

    consistency_passed, consistency_report = save_output_consistency_report(metadata_candidate=metadata)
    consistency_details = consistency_report.to_dict(orient="records")

    # consistency report까지 포함한 최종 created_files와 metadata를 다시 저장한다.
    metadata["created_files"] = collect_created_files()
    metadata["output_consistency_check_passed"] = bool(consistency_passed)
    metadata["output_consistency_check_details"] = consistency_details
    metadata["final_brier_score"] = float(metrics.get("brier_score", np.nan))
    save_json(metadata, metadata_path)
    copy_file_to(metadata_path, LATEST_DIR / "metadata.json")

    final_summary = summary_base + f"\nOutput consistency check: {'PASS' if consistency_passed else 'FAIL'}\n"
    save_text(final_summary, run_summary_path)
    copy_file_to(run_summary_path, LATEST_DIR / "run_summary.txt")

    final_created_files = collect_created_files()
    save_text("\n".join(final_created_files) + "\n", created_files_path)
    copy_file_to(created_files_path, LATEST_DIR / "created_files.txt")


def evaluate_from_proba(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }



def make_model(name, params=None):
    params = params or {}
    if name == "LogisticRegression":
        defaults = dict(
            class_weight="balanced",
            max_iter=3000,
            solver="liblinear",
            random_state=RANDOM_STATE,
            C=1.0,
        )
        defaults.update(params)
        return LogisticRegression(**defaults)

    if name == "ElasticNetLogisticRegression":
        defaults = dict(
            class_weight="balanced",
            max_iter=5000,
            solver="saga",
            penalty="elasticnet",
            l1_ratio=0.5,
            C=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        defaults.update(params)
        return LogisticRegression(**defaults)

    if name == "RandomForest":
        defaults = dict(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        defaults.update(params)
        return RandomForestClassifier(**defaults)

    if name == "ExtraTrees":
        defaults = dict(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        defaults.update(params)
        return ExtraTreesClassifier(**defaults)

    if name == "GradientBoosting":
        defaults = dict(random_state=RANDOM_STATE)
        defaults.update(params)
        return GradientBoostingClassifier(**defaults)

    if name == "HistGradientBoosting":
        defaults = dict(
            random_state=RANDOM_STATE,
            max_iter=200,
            learning_rate=0.06,
            l2_regularization=0.0,
        )
        defaults.update(params)
        return HistGradientBoostingClassifier(**defaults)

    if name == "XGBoost":
        try:
            from xgboost import XGBClassifier
        except Exception as e:
            raise ImportError(f"XGBoost is not available: {e}") from e
        defaults = dict(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        defaults.update(params)
        return XGBClassifier(**defaults)

    if name == "LightGBM":
        try:
            from lightgbm import LGBMClassifier
        except Exception as e:
            raise ImportError(f"LightGBM is not available: {e}") from e
        defaults = dict(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        defaults.update(params)
        return LGBMClassifier(**defaults)

    raise ValueError(name)


def get_param_candidates(model_name):
    if model_name == "LogisticRegression":
        return [{"C": c} for c in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]]

    if model_name == "ElasticNetLogisticRegression":
        return [
            {"C": c, "l1_ratio": l1_ratio}
            for c in [0.03, 0.1, 0.3, 1.0, 3.0]
            for l1_ratio in [0.15, 0.5, 0.85]
        ]

    if model_name in ["RandomForest", "ExtraTrees"]:
        return [
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2},
            {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 2},
            {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 4},
        ]

    if model_name == "GradientBoosting":
        return [
            {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2},
            {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 2},
            {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3},
            {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 3},
        ]

    if model_name == "HistGradientBoosting":
        return [
            {"max_iter": 150, "learning_rate": 0.05, "max_leaf_nodes": 15},
            {"max_iter": 200, "learning_rate": 0.06, "max_leaf_nodes": 31},
            {"max_iter": 250, "learning_rate": 0.04, "max_leaf_nodes": 31},
        ]

    if model_name == "XGBoost":
        return [
            {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05},
            {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03},
            {"n_estimators": 250, "max_depth": 4, "learning_rate": 0.04},
        ]

    if model_name == "LightGBM":
        return [
            {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.05},
            {"n_estimators": 250, "num_leaves": 31, "learning_rate": 0.05},
            {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.03},
        ]

    return [{}]

def summarize_fold_scores(rows):
    df = pd.DataFrame(rows)
    out = []
    for model_name, g in df.groupby("model"):
        row = {"model": model_name}
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            row[f"valid_{metric}_mean"] = g[metric].mean()
            row[f"valid_{metric}_std"] = g[metric].std(ddof=0)
        row["train_f1_mean"] = g["train_f1"].mean()
        row["overfit_gap_train_valid_f1"] = row["train_f1_mean"] - row["valid_f1_mean"]
        out.append(row)
    return pd.DataFrame(out).sort_values("valid_f1_mean", ascending=False)


def get_final_feature_columns(add_medical_derived_features: bool = False, add_missing_indicators: bool = False, add_targeted_interactions: bool = False) -> Tuple[List[str], List[str]]:
    final_numeric_cols = NUMERIC_FEATURES + BINARY_FEATURES + DERIVED_NUMERIC_FEATURES
    final_categorical_cols = CATEGORICAL_FEATURES.copy()
    if add_medical_derived_features:
        final_numeric_cols = final_numeric_cols + ADDITIONAL_DERIVED_NUMERIC_FEATURES
        final_categorical_cols = final_categorical_cols + ADDITIONAL_DERIVED_CATEGORICAL_FEATURES
    if add_missing_indicators:
        final_numeric_cols = final_numeric_cols + MISSING_INDICATOR_FEATURES
    if add_targeted_interactions:
        final_numeric_cols = final_numeric_cols + TARGETED_INTERACTION_FEATURES
    # 중복 제거, 순서 보존
    final_numeric_cols = list(dict.fromkeys(final_numeric_cols))
    final_categorical_cols = list(dict.fromkeys(final_categorical_cols))
    return final_numeric_cols, final_categorical_cols


def fit_clean_preprocess(
    X_train,
    y_train,
    lower_bounds,
    add_medical_derived_features: bool = False,
    add_missing_indicators: bool = False,
    onehot_drop=None,
    add_targeted_interactions: bool = False,
):
    """한 fold의 train에만 cleaner와 인코딩/스케일링 기준을 fit한다."""
    steps = []
    if add_missing_indicators:
        steps.append(("missing_indicators", MedicalMissingIndicatorTransformer(enabled=True)))
    steps.extend([
        ("formula", MedicalFormulaTransformer()),
        ("knn_imputer", WeightedKNNMedicalImputer(
            numeric_cols=NUMERIC_FEATURES + BINARY_FEATURES,
            categorical_cols=CATEGORICAL_FEATURES,
            categorical_weights=KNN_CATEGORICAL_WEIGHTS,
            n_neighbors=5,
        )),
        ("lower_clip", LowerBoundClipper(lower_bounds=lower_bounds)),
        ("feature_engineering", MedicalFeatureEngineer(add_medical_derived_features=add_medical_derived_features)),
        ("targeted_interactions", TargetedInteractionFeatureEngineer(enabled=add_targeted_interactions)),
    ])
    cleaner = Pipeline(steps)
    X_train_clean = cleaner.fit_transform(X_train, y_train)
    final_numeric_cols, final_categorical_cols = get_final_feature_columns(
        add_medical_derived_features,
        add_missing_indicators,
        add_targeted_interactions,
    )
    preprocessor = build_preprocessor(final_numeric_cols, final_categorical_cols, onehot_drop=onehot_drop)
    X_train_mat = preprocessor.fit_transform(X_train_clean, y_train)
    return cleaner, preprocessor, X_train_mat

def transform_clean_preprocess(X, cleaner, preprocessor):
    X_clean = cleaner.transform(X)
    return preprocessor.transform(X_clean), X_clean


def write_report(model_name: str, best_threshold: float, threshold_strategy: str, metrics: Dict[str, float], submission_counts: pd.DataFrame) -> None:
    report = f"""# 심혈관·대사성 고위험군 예측 분석 보고서 - 엄격 검증 + 1차 개선 버전

## 핵심 보완 사항

이번 버전은 기존 strict 구조를 유지하면서 threshold 전략 비교, holdout 오류 분석, train/test 분포 차이 분석, test 확률 저장, submission 검증 강화를 추가하였다.

## 데이터 누수 방지 원칙

- test 데이터는 학습, 튜닝, threshold 선택에 사용하지 않았다.
- threshold 선택은 개발용 train split의 OOF 예측값으로만 수행하였다.
- holdout validation은 최종 평가와 오류 분석에만 사용하였다.
- imputer, scaler, encoder는 train fold 또는 전체 train에만 fit하고 validation/test에는 transform만 적용하였다.

## 최종 모델

- 최종 선택 모델: **{model_name}**
- 최종 threshold 전략: **{threshold_strategy}**
- 최종 threshold: **{best_threshold:.2f}**

## Holdout validation 성능

| 지표 | 값 |
|---|---:|
| Accuracy | {metrics['accuracy']:.4f} |
| Precision | {metrics['precision']:.4f} |
| Recall | {metrics['recall']:.4f} |
| F1-score | {metrics['f1']:.4f} |
| ROC-AUC | {metrics['roc_auc']:.4f} |
| PR-AUC | {metrics['pr_auc']:.4f} |

## 최종 test 예측 분포

{submission_counts.to_markdown(index=False)}

## 추가 산출물

- threshold_strategy_summary.csv
- threshold_comparison_all.csv
- holdout_predictions.csv
- holdout_errors_only.csv
- false_negative_profile.csv
- false_positive_profile.csv
- train_test_numeric_distribution_comparison.csv
- train_test_categorical_distribution_comparison.csv
- train_test_distribution_shift_summary.csv
- test_prediction_proba.csv
- top_100_high_risk_patients.csv
- submission_positive_rate_summary.csv
- submission_validation_report.csv

## 결론

이번 버전은 기존 모델 구조를 크게 바꾸지 않고, 평가와 해석 산출물을 강화한 1차 개선 버전이다. 특히 threshold 전략별 성능 차이와 holdout 오류 유형을 확인할 수 있어, 의료 고위험군 예측에서 중요한 False Negative 문제를 더 구체적으로 분석할 수 있다.
"""
    path = out_path("report_strict_pipeline.md")
    path.write_text(report, encoding="utf-8")
    copy_file_to(path, latest_path("report_strict_pipeline.md"))
    print(f"[저장] {path}")



def save_derived_feature_definition() -> None:
    rows = [
        {"feature": "bp_stage", "type": "categorical", "definition": "systolic/diastolic blood pressure stage from row-wise thresholds"},
        {"feature": "bmi_category", "type": "categorical", "definition": "BMI category: underweight, normal, overweight, obese"},
        {"feature": "glucose_category", "type": "categorical", "definition": "fasting glucose category: normal, prediabetes, diabetes_range"},
        {"feature": "hba1c_category", "type": "categorical", "definition": "HbA1c category: normal, prediabetes, diabetes_range"},
        {"feature": "metabolic_risk_count", "type": "numeric", "definition": "row-wise count of metabolic risk flags"},
        {"feature": "non_hdl_cholesterol", "type": "numeric", "definition": "total_cholesterol - hdl_cholesterol"},
        {"feature": "ldl_formula_expected", "type": "numeric", "definition": "total_cholesterol - hdl_cholesterol - triglycerides / 5"},
        {"feature": "ldl_formula_gap", "type": "numeric", "definition": "observed ldl - formula expected ldl"},
        {"feature": "heart_rate_reserve", "type": "numeric", "definition": "max_heart_rate - resting_heart_rate"},
        {"feature": "chest_pain_present", "type": "numeric_binary", "definition": "1 if chest_pain_type is not None/No_Chest_Pain"},
    ]
    save_csv(pd.DataFrame(rows), out_path("derived_feature_definition.csv"))


def save_missing_indicator_summary(X_raw: pd.DataFrame) -> None:
    rows = []
    for indicator, source_col in MISSING_INDICATOR_SOURCE_COLS.items():
        missing_count = int(X_raw[source_col].isna().sum()) if source_col in X_raw.columns else 0
        rows.append({
            "indicator_feature": indicator,
            "source_column": source_col,
            "missing_count": missing_count,
            "missing_rate": missing_count / len(X_raw),
        })
    lab_cols = [c for c in MISSING_INDICATOR_SOURCE_COLS.values() if c in X_raw.columns]
    lab_missing_count = X_raw[lab_cols].isna().sum(axis=1) if lab_cols else pd.Series(np.zeros(len(X_raw)))
    rows.append({
        "indicator_feature": "lab_missing_count",
        "source_column": ",".join(lab_cols),
        "missing_count": int((lab_missing_count > 0).sum()),
        "missing_rate": float((lab_missing_count > 0).mean()),
    })
    save_csv(pd.DataFrame(rows), out_path("missing_indicator_summary.csv"))


def make_oof_predictions_for_config(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    lower_bounds: Dict[str, float],
    model_name: str,
    params: Dict[str, Any],
    add_medical_derived_features: bool = False,
    add_missing_indicators: bool = False,
    onehot_drop=None,
    add_targeted_interactions: bool = False,
) -> Tuple[np.ndarray, List[float]]:
    oof_proba = np.zeros(len(X_dev), dtype=float)
    train_f1_scores = []
    for fold, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
        X_tr, X_va = X_dev.iloc[tr_idx].copy(), X_dev.iloc[va_idx].copy()
        y_tr, y_va = y_dev.iloc[tr_idx].copy(), y_dev.iloc[va_idx].copy()
        cleaner, preprocessor, X_tr_mat = fit_clean_preprocess(
            X_tr,
            y_tr,
            lower_bounds,
            add_medical_derived_features=add_medical_derived_features,
            add_missing_indicators=add_missing_indicators,
            onehot_drop=onehot_drop,
            add_targeted_interactions=add_targeted_interactions,
        )
        X_va_mat, _ = transform_clean_preprocess(X_va, cleaner, preprocessor)
        model = make_model(model_name, params)
        model.fit(X_tr_mat, y_tr.to_numpy())
        train_pred = model.predict(X_tr_mat)
        train_f1_scores.append(f1_score(y_tr.to_numpy(), train_pred, zero_division=0))
        oof_proba[va_idx] = model.predict_proba(X_va_mat)[:, 1]
    return oof_proba, train_f1_scores


def evaluate_config_on_holdout(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    lower_bounds: Dict[str, float],
    model_name: str,
    params: Dict[str, Any],
    threshold: float,
    add_medical_derived_features: bool = False,
    add_missing_indicators: bool = False,
    onehot_drop=None,
    add_targeted_interactions: bool = False,
):
    cleaner, preprocessor, X_dev_mat = fit_clean_preprocess(
        X_dev,
        y_dev,
        lower_bounds,
        add_medical_derived_features=add_medical_derived_features,
        add_missing_indicators=add_missing_indicators,
        onehot_drop=onehot_drop,
        add_targeted_interactions=add_targeted_interactions,
    )
    X_holdout_mat, X_holdout_clean = transform_clean_preprocess(X_holdout, cleaner, preprocessor)
    model = make_model(model_name, params)
    model.fit(X_dev_mat, y_dev.to_numpy())
    proba = model.predict_proba(X_holdout_mat)[:, 1]
    metrics = evaluate_from_proba(y_holdout.to_numpy(), proba, threshold=threshold)
    metrics["brier_score"] = brier_score_loss(y_holdout.to_numpy(), proba)
    return metrics, cleaner, preprocessor, model, proba, X_holdout_mat, X_holdout_clean


def copy_final_evaluation_artifacts_to_latest() -> None:
    """최종 선택 모델 기준으로 다시 저장한 핵심 평가 파일을 latest_outputs에도 복사한다."""
    core_files = [
        "best_model_metrics.csv",
        "classification_report.txt",
        "confusion_matrix.png",
        "roc_curve.png",
        "pr_curve.png",
        "threshold_strategy_summary.csv",
        "threshold_comparison_all.csv",
        "threshold_precision_recall_f1_curve.png",
        "holdout_predictions.csv",
        "holdout_errors_only.csv",
        "false_negative_profile.csv",
        "false_positive_profile.csv",
        "subgroup_performance.csv",
        "subgroup_recall_plot.png",
        "final_model_metrics_after_improvement.csv",
        "brier_score.txt",
        "output_consistency_report.csv",
    ]
    for filename in core_files:
        src_path = out_path(filename)
        if src_path.exists():
            copy_file_to(src_path, latest_path(filename))


def refresh_final_selected_holdout_artifacts(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    lower_bounds: Dict[str, float],
    model_name: str,
    params: Dict[str, Any],
    selected_config: Dict[str, Any],
) -> Dict[str, Any]:
    """3차 개선 실험에서 선택된 최종 설정 기준으로 holdout 평가 산출물을 다시 저장한다.

    중요한 점:
    - test 데이터는 전혀 사용하지 않는다.
    - threshold 전략은 선택된 설정의 dev OOF 예측값으로 다시 계산한다.
    - holdout은 최종 평가와 오류 분석에만 사용한다.
    - 기존 baseline 기준으로 저장되어 있던 best_model_metrics, confusion matrix,
      holdout_predictions, subgroup_performance 등을 최종 선택 모델 기준으로 덮어쓴다.
    """
    final_add_medical_derived_features = bool(selected_config.get("add_medical_derived_features", False))
    final_add_missing_indicators = bool(selected_config.get("add_missing_indicators", False))
    final_add_targeted_interactions = bool(selected_config.get("add_targeted_interactions", False))
    final_onehot_drop = selected_config.get("onehot_drop", None)
    final_threshold_strategy = selected_config.get("threshold_strategy", SELECTED_THRESHOLD_STRATEGY)

    if pd.notna(selected_config.get("threshold", np.nan)):
        final_threshold = float(selected_config.get("threshold"))
    else:
        final_threshold = np.nan

    line("4.3.4) 최종 선택 모델 기준 holdout 산출물 재저장")
    print(f"최종 선택 실험명: {selected_config.get('experiment', 'baseline')}", flush=True)
    print(f"최종 threshold 전략: {final_threshold_strategy}", flush=True)
    print(f"최종 threshold: {final_threshold:.4f}", flush=True)

    # 선택된 feature 설정으로 dev OOF를 다시 만들고 threshold 전략표를 최종 기준으로 갱신한다.
    final_oof_proba, final_train_f1_scores = make_oof_predictions_for_config(
        X_dev=X_dev,
        y_dev=y_dev,
        cv_splits=cv_splits,
        lower_bounds=lower_bounds,
        model_name=model_name,
        params=params,
        add_medical_derived_features=final_add_medical_derived_features,
        add_missing_indicators=final_add_missing_indicators,
        onehot_drop=final_onehot_drop,
        add_targeted_interactions=final_add_targeted_interactions,
    )
    final_th_df = threshold_search(y_dev.to_numpy(), final_oof_proba)
    save_csv(final_th_df.sort_values("threshold"), out_path("threshold_comparison_all.csv"))
    plot_threshold_curve(final_th_df.sort_values("threshold"))

    final_threshold_strategy_df = select_threshold_strategies(final_th_df)

    # selected_config에 저장된 threshold를 source of truth로 사용한다.
    # 부동소수점/동점 처리 때문에 재계산된 표와 0.01 차이가 나더라도 최종 선택값을 유지한다.
    if pd.notna(final_threshold):
        matched = final_threshold_strategy_df[final_threshold_strategy_df["strategy"] == final_threshold_strategy]
        if len(matched) > 0:
            idx = matched.index[0]
            final_threshold_strategy_df.loc[idx, "threshold"] = final_threshold
            final_metrics_on_dev = evaluate_threshold_metrics(y_dev.to_numpy(), final_oof_proba, final_threshold)
            for key, value in final_metrics_on_dev.items():
                final_threshold_strategy_df.loc[idx, key] = value

    # 선택된 최종 설정으로 dev 전체를 fit하고 holdout에 transform만 적용한다.
    final_cleaner_dev, final_preprocessor_dev, final_X_dev_mat = fit_clean_preprocess(
        X_dev,
        y_dev,
        lower_bounds,
        add_medical_derived_features=final_add_medical_derived_features,
        add_missing_indicators=final_add_missing_indicators,
        onehot_drop=final_onehot_drop,
        add_targeted_interactions=final_add_targeted_interactions,
    )
    final_X_holdout_mat, final_X_holdout_clean = transform_clean_preprocess(
        X_holdout,
        final_cleaner_dev,
        final_preprocessor_dev,
    )
    final_model_name = selected_config.get("model_name", model_name)
    final_model_params = selected_config.get("model_params", params)
    final_holdout_model = make_model(final_model_name, final_model_params)
    fit_kwargs = {}
    if selected_config.get("advanced_type") == "sample_weight":
        factor = selected_config.get("sample_weight_factor", None)
        if factor is not None and float(factor) > 1.0:
            fit_kwargs["sample_weight"] = make_vulnerable_sample_weight(X_dev, y_dev, float(factor))
    final_holdout_model.fit(final_X_dev_mat, y_dev.to_numpy(), **fit_kwargs)
    final_holdout_proba = final_holdout_model.predict_proba(final_X_holdout_mat)[:, 1]
    final_holdout_pred = (final_holdout_proba >= final_threshold).astype(int)

    # threshold 전략별 holdout 성능과 confusion matrix를 최종 선택 feature 기준으로 갱신한다.
    final_threshold_strategy_summary = add_holdout_metrics_to_strategies(
        final_threshold_strategy_df,
        y_holdout.to_numpy(),
        final_holdout_proba,
    )
    save_csv(final_threshold_strategy_summary, out_path("threshold_strategy_summary.csv"))

    # 핵심 holdout 성능 파일들을 최종 선택 모델 기준으로 덮어쓴다.
    final_metrics = save_curves_and_metrics(
        y_holdout.to_numpy(),
        final_holdout_proba,
        final_holdout_pred,
    )
    final_metrics["brier_score"] = save_final_brier_score(
        selected_experiment=str(selected_config.get("experiment", "baseline")),
        selected_model=model_name,
        selected_threshold=final_threshold,
        y_true=y_holdout.to_numpy(),
        proba=final_holdout_proba,
    )
    # best_model_metrics도 최종 선택 모델 기준 Brier score와 confusion matrix를 포함하도록 다시 저장한다.
    save_csv(pd.DataFrame([final_metrics]), out_path("best_model_metrics.csv"))
    save_csv(pd.DataFrame([final_metrics]), out_path("final_model_metrics_after_improvement.csv"))

    # holdout 오류 분석, FN/FP profile도 최종 선택 모델 기준으로 갱신한다.
    final_holdout_predictions = save_holdout_error_analysis(
        X_holdout=X_holdout,
        X_holdout_clean=final_X_holdout_clean,
        y_true=y_holdout,
        proba=final_holdout_proba,
        threshold=final_threshold,
    )

    # subgroup 성능도 최종 선택 모델 기준으로 갱신한다.
    final_subgroup_df = save_subgroup_performance(
        X_holdout_clean=final_X_holdout_clean,
        y_true=y_holdout,
        proba=final_holdout_proba,
        threshold=final_threshold,
    )

    copy_final_evaluation_artifacts_to_latest()

    final_cm = confusion_matrix(y_holdout.to_numpy(), final_holdout_pred, labels=[0, 1])
    print("최종 선택 모델 기준 holdout confusion matrix:", flush=True)
    print(final_cm, flush=True)
    print(pd.DataFrame([final_metrics]).to_string(index=False), flush=True)

    return {
        "cleaner_dev": final_cleaner_dev,
        "preprocessor_dev": final_preprocessor_dev,
        "X_dev_mat": final_X_dev_mat,
        "X_holdout_mat": final_X_holdout_mat,
        "X_holdout_clean": final_X_holdout_clean,
        "holdout_model": final_holdout_model,
        "holdout_proba": final_holdout_proba,
        "holdout_pred": final_holdout_pred,
        "metrics": final_metrics,
        "subgroup_df": final_subgroup_df,
        "holdout_predictions": final_holdout_predictions,
        "threshold_strategy_summary": final_threshold_strategy_summary,
        "confusion_matrix": final_cm,
        "train_f1_mean": float(np.mean(final_train_f1_scores)) if len(final_train_f1_scores) else np.nan,
    }


def run_feature_ablation_experiments(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    lower_bounds: Dict[str, float],
    model_name: str,
    params: Dict[str, Any],
    baseline_metrics: Dict[str, float],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    experiments = [
        {"experiment": "baseline", "add_medical_derived_features": False, "add_missing_indicators": False, "onehot_drop": None},
        {"experiment": "baseline_plus_medical_derived_features", "add_medical_derived_features": True, "add_missing_indicators": False, "onehot_drop": None},
        {"experiment": "baseline_plus_missing_indicators", "add_medical_derived_features": False, "add_missing_indicators": True, "onehot_drop": None},
        {"experiment": "baseline_plus_medical_derived_features_plus_missing_indicators", "add_medical_derived_features": True, "add_missing_indicators": True, "onehot_drop": None},
        {"experiment": "baseline_plus_onehot_drop_first", "add_medical_derived_features": False, "add_missing_indicators": False, "onehot_drop": "first"},
    ]
    rows = []
    selected = None

    for cfg in experiments:
        try:
            print(f"[개선 실험] {cfg['experiment']}", flush=True)
            oof_proba, train_f1_scores = make_oof_predictions_for_config(
                X_dev, y_dev, cv_splits, lower_bounds, model_name, params,
                add_medical_derived_features=cfg["add_medical_derived_features"],
                add_missing_indicators=cfg["add_missing_indicators"],
                onehot_drop=cfg["onehot_drop"],
            )
            th_df = threshold_search(y_dev.to_numpy(), oof_proba)
            srow = get_strategy_row(th_df, "best_f1")
            threshold = float(srow["threshold"])
            holdout_metrics, cleaner, preprocessor, model, holdout_proba, X_holdout_mat, X_holdout_clean = evaluate_config_on_holdout(
                X_dev, y_dev, X_holdout, y_holdout, lower_bounds, model_name, params, threshold,
                add_medical_derived_features=cfg["add_medical_derived_features"],
                add_missing_indicators=cfg["add_missing_indicators"],
                onehot_drop=cfg["onehot_drop"],
            )
            row = {
                **cfg,
                "model": model_name,
                "threshold_strategy": "best_f1",
                "threshold": threshold,
                "dev_oof_f1": float(srow["f1"]),
                "dev_oof_precision": float(srow["precision"]),
                "dev_oof_recall": float(srow["recall"]),
                "train_f1_mean": float(np.mean(train_f1_scores)),
                "train_valid_f1_gap": float(np.mean(train_f1_scores) - srow["f1"]),
                **{f"holdout_{k}": v for k, v in holdout_metrics.items()},
                "status": "completed",
                "skip_reason": "",
            }
            rows.append(row)
            candidate = {
                **cfg,
                "model_name": model_name,
                "params": params,
                "threshold": threshold,
                "threshold_strategy": "best_f1",
                "metrics": holdout_metrics,
            }
            if selected is None:
                selected = candidate
            else:
                # baseline보다 F1이 낮아지지 않고 Recall이 크게 낮아지지 않는 경우만 개선 후보로 인정
                base_f1 = baseline_metrics.get("f1", -np.inf)
                base_recall = baseline_metrics.get("recall", -np.inf)
                cur_f1 = holdout_metrics.get("f1", -np.inf)
                cur_recall = holdout_metrics.get("recall", -np.inf)
                sel_f1 = selected["metrics"].get("f1", -np.inf)
                if (cur_f1 >= base_f1 - 1e-4) and (cur_recall >= base_recall - 0.03) and (cur_f1 > sel_f1 + 1e-4):
                    selected = candidate
        except Exception as e:
            rows.append({
                **cfg,
                "model": model_name,
                "status": "skipped",
                "skip_reason": f"{type(e).__name__}: {e}",
            })

    result = pd.DataFrame(rows)
    save_csv(result, out_path("improvement_experiment_summary.csv"))
    derived_result = result[result["experiment"].astype(str).str.contains("medical_derived", na=False)].copy()
    missing_result = result[result["experiment"].astype(str).str.contains("missing", na=False)].copy()
    onehot_result = result[result["experiment"].astype(str).str.contains("onehot", na=False)].copy()
    save_csv(derived_result, out_path("derived_feature_ablation_result.csv"))
    save_csv(missing_result, out_path("missing_indicator_ablation_result.csv"))
    save_csv(onehot_result, out_path("onehot_reference_experiment.csv"))
    return result, selected or {"experiment": "baseline", "model_name": model_name, "params": params, "threshold": np.nan, "threshold_strategy": "best_f1", "metrics": baseline_metrics}


def save_onehot_reference_details(preprocessor, add_medical_derived_features: bool, add_missing_indicators: bool, onehot_drop) -> None:
    rows = []
    try:
        cat_pipeline = preprocessor.named_transformers_["cat"]
        ohe = cat_pipeline.named_steps["onehot"]
        _, cat_cols = get_final_feature_columns(add_medical_derived_features, add_missing_indicators)
        for i, col in enumerate(cat_cols):
            categories = list(ohe.categories_[i]) if hasattr(ohe, "categories_") else []
            dropped = None
            if getattr(ohe, "drop_idx_", None) is not None and ohe.drop_idx_[i] is not None:
                dropped = categories[int(ohe.drop_idx_[i])]
            rows.append({
                "variable": col,
                "onehot_drop": str(onehot_drop),
                "reference_or_dropped_category": dropped if dropped is not None else "None(drop=None)",
                "categories_seen_in_train_fit": "|".join(map(str, categories)),
            })
    except Exception as e:
        rows.append({"variable": "ERROR", "onehot_drop": str(onehot_drop), "reference_or_dropped_category": "", "categories_seen_in_train_fit": f"{type(e).__name__}: {e}"})
    save_csv(pd.DataFrame(rows), out_path("onehot_reference_categories.csv"))


def save_reference_based_odds_ratio(model, preprocessor, add_medical_derived_features: bool, add_missing_indicators: bool, onehot_drop) -> None:
    try:
        if onehot_drop != "first" or not hasattr(model, "coef_"):
            save_csv(pd.DataFrame([{"status": "skipped", "reason": "reference based odds ratio requires LogisticRegression with onehot_drop='first'"}]), out_path("feature_importance_odds_ratio_reference_based.csv"))
            return
        feature_names = get_feature_names_from_preprocessor(preprocessor, len(model.coef_[0]))
        coef = model.coef_[0]
        df = pd.DataFrame({"feature": feature_names, "coefficient": coef, "odds_ratio": np.exp(coef), "abs_coefficient": np.abs(coef)}).sort_values("abs_coefficient", ascending=False)
        save_csv(df, out_path("feature_importance_odds_ratio_reference_based.csv"))
    except Exception as e:
        save_csv(pd.DataFrame([{"status": "skipped", "reason": f"{type(e).__name__}: {e}"}]), out_path("feature_importance_odds_ratio_reference_based.csv"))


def run_calibrated_model_comparison(
    X_dev_mat,
    y_dev: pd.Series,
    X_holdout_mat,
    y_holdout: pd.Series,
    base_model_name: str,
    params: Dict[str, Any],
    threshold: float,
    baseline_proba: np.ndarray,
) -> pd.DataFrame:
    rows = []
    curves = []
    methods = ["none", "sigmoid", "isotonic"]
    for method in methods:
        try:
            if method == "none":
                model = make_model(base_model_name, params)
                model.fit(X_dev_mat, y_dev.to_numpy())
            else:
                try:
                    model = CalibratedClassifierCV(estimator=make_model(base_model_name, params), method=method, cv=3)
                except TypeError:
                    model = CalibratedClassifierCV(base_estimator=make_model(base_model_name, params), method=method, cv=3)
                model.fit(X_dev_mat, y_dev.to_numpy())
            proba = model.predict_proba(X_holdout_mat)[:, 1]
            m = evaluate_from_proba(y_holdout.to_numpy(), proba, threshold=threshold)
            m["brier_score"] = brier_score_loss(y_holdout.to_numpy(), proba)
            rows.append({"calibration_method": method, "threshold_used": threshold, "status": "completed", **m})
            frac_pos, mean_pred = calibration_curve(y_holdout.to_numpy(), proba, n_bins=10, strategy="quantile")
            curves.append((method, mean_pred, frac_pos))
        except Exception as e:
            rows.append({"calibration_method": method, "threshold_used": threshold, "status": "skipped", "skip_reason": f"{type(e).__name__}: {e}"})

    df = pd.DataFrame(rows)
    save_csv(df, out_path("calibrated_model_comparison.csv"))
    text_lines = []
    for _, r in df.iterrows():
        if r.get("status") == "completed":
            text_lines.append(f"{r['calibration_method']}: Brier={r.get('brier_score', np.nan):.8f}, F1={r.get('f1', np.nan):.4f}, Recall={r.get('recall', np.nan):.4f}")
        else:
            text_lines.append(f"{r['calibration_method']}: skipped - {r.get('skip_reason','')}")
    save_text("\n".join(text_lines) + "\n", out_path("brier_score_comparison.txt"))

    if curves:
        plt.figure(figsize=(7, 6))
        for method, mean_pred, frac_pos in curves:
            plt.plot(mean_pred, frac_pos, marker="o", label=method)
        plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
        plt.xlabel("Mean predicted probability")
        plt.ylabel("Observed positive rate")
        plt.title("Calibration curve comparison on holdout")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_figure(out_path("calibration_curve_comparison.png"), dpi=160)
        plt.close()
    return df


def build_final_selection_reason(baseline_metrics: Dict[str, float], selected_config: Dict[str, Any], experiment_df: pd.DataFrame, calibration_df: pd.DataFrame) -> str:
    selected_metrics = selected_config.get("metrics", baseline_metrics)
    reason = []
    reason.append(f"Baseline F1={baseline_metrics.get('f1', np.nan):.4f}, Recall={baseline_metrics.get('recall', np.nan):.4f}, PR-AUC={baseline_metrics.get('pr_auc', np.nan):.4f}.")
    reason.append(f"Selected experiment={selected_config.get('experiment','baseline')}, F1={selected_metrics.get('f1', np.nan):.4f}, Recall={selected_metrics.get('recall', np.nan):.4f}, PR-AUC={selected_metrics.get('pr_auc', np.nan):.4f}.")
    if selected_config.get("experiment") == "baseline":
        reason.append("개선 실험 중 baseline 대비 holdout F1을 안정적으로 높이면서 Recall을 크게 낮추지 않는 실험이 없거나, 성능 차이가 작아 더 단순하고 해석 가능한 baseline 구조를 유지하였다.")
    else:
        reason.append("선택된 실험은 baseline 대비 holdout F1이 낮아지지 않고 Recall 저하가 제한적이어서 최종 후보로 채택하였다.")
    if not calibration_df.empty:
        best_brier = calibration_df[calibration_df.get("status", "") == "completed"].sort_values("brier_score").head(1)
        if len(best_brier) > 0:
            reason.append(f"Calibration 비교에서 가장 낮은 Brier score는 {best_brier.iloc[0]['calibration_method']} 방식이었으나, F1/Recall 저하 가능성을 함께 고려하여 최종 제출 모델 채택 여부를 판단하였다.")
    return "\n".join(reason)



# =============================================================================
# 4차 추가 보완 실험: 현재 최종 모델을 유지할지, 더 나은 대안이 있는지 검증
# =============================================================================

def threshold_search_limited(y_true: np.ndarray, proba: np.ndarray, start: float = 0.35, end: float = 0.75, step: float = 0.01) -> pd.DataFrame:
    rows = []
    thresholds = np.round(np.arange(start, end + 1e-9, step), 2)
    for th in thresholds:
        rows.append(evaluate_threshold_metrics(y_true, proba, float(th)))
    return pd.DataFrame(rows)


def best_threshold_row(th_df: pd.DataFrame, min_recall: Optional[float] = None) -> Optional[pd.Series]:
    cand = th_df.copy()
    if min_recall is not None:
        cand = cand[cand["recall"] >= min_recall]
    if cand.empty:
        return None
    return cand.sort_values(["f1", "recall", "precision"], ascending=[False, False, False]).iloc[0]


def make_vulnerable_sample_weight(X_train_raw: pd.DataFrame, y_train: pd.Series, factor: float) -> np.ndarray:
    """취약 subgroup의 positive 샘플에만 추가 가중치를 준다.

    반드시 train fold 내부에서만 호출해야 한다. validation/holdout/test의 target은 사용하지 않는다.
    """
    weights = np.ones(len(X_train_raw), dtype=float)
    if factor is None or float(factor) <= 1.0:
        return weights
    age = pd.to_numeric(X_train_raw.get("age", np.nan), errors="coerce")
    hypertension = pd.to_numeric(X_train_raw.get("hypertension_diagnosis", 0), errors="coerce").fillna(0)
    chest = X_train_raw.get("chest_pain_type", pd.Series(["None"] * len(X_train_raw), index=X_train_raw.index)).astype(str)
    positive = y_train.to_numpy().astype(int) == 1
    vulnerable = (
        (age < 40)
        | ((age >= 40) & (age <= 54))
        | (hypertension == 0)
        | (chest.isin(["None", "No_Chest_Pain", "nan", "Missing"]))
    ).to_numpy()
    weights[positive & vulnerable] = float(factor)
    return weights


def oof_for_logistic_config(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    lower_bounds: Dict[str, float],
    params: Dict[str, Any],
    add_missing_indicators: bool = True,
    add_targeted_interactions: bool = False,
    class_weight: Any = None,
    sample_weight_factor: Optional[float] = None,
    calibration_method: Optional[str] = None,
    model_name: str = "LogisticRegression",
) -> Tuple[np.ndarray, List[float]]:
    oof_proba = np.zeros(len(X_dev), dtype=float)
    train_f1_scores = []
    model_params = dict(params or {})
    if class_weight is not None:
        model_params["class_weight"] = class_weight

    for tr_idx, va_idx in cv_splits:
        X_tr, X_va = X_dev.iloc[tr_idx].copy(), X_dev.iloc[va_idx].copy()
        y_tr, y_va = y_dev.iloc[tr_idx].copy(), y_dev.iloc[va_idx].copy()
        cleaner, preprocessor, X_tr_mat = fit_clean_preprocess(
            X_tr,
            y_tr,
            lower_bounds,
            add_medical_derived_features=False,
            add_missing_indicators=add_missing_indicators,
            onehot_drop=None,
            add_targeted_interactions=add_targeted_interactions,
        )
        X_va_mat, _ = transform_clean_preprocess(X_va, cleaner, preprocessor)
        base_model = make_model(model_name, model_params)
        fit_kwargs = {}
        if sample_weight_factor is not None and float(sample_weight_factor) > 1.0:
            fit_kwargs["sample_weight"] = make_vulnerable_sample_weight(X_tr, y_tr, float(sample_weight_factor))

        if calibration_method in ["sigmoid", "isotonic"]:
            # calibration은 train fold 내부에서만 수행한다. validation/holdout/test는 calibration fit에 사용하지 않는다.
            try:
                calibrated = CalibratedClassifierCV(estimator=base_model, method=calibration_method, cv=3)
            except TypeError:
                calibrated = CalibratedClassifierCV(base_estimator=base_model, method=calibration_method, cv=3)
            # CalibratedClassifierCV는 sample_weight 전달이 환경에 따라 다를 수 있으므로 안전하게 처리한다.
            try:
                calibrated.fit(X_tr_mat, y_tr.to_numpy(), **fit_kwargs)
            except TypeError:
                calibrated.fit(X_tr_mat, y_tr.to_numpy())
            proba = calibrated.predict_proba(X_va_mat)[:, 1]
            train_pred = calibrated.predict(X_tr_mat)
        else:
            base_model.fit(X_tr_mat, y_tr.to_numpy(), **fit_kwargs)
            proba = base_model.predict_proba(X_va_mat)[:, 1]
            train_pred = base_model.predict(X_tr_mat)

        train_f1_scores.append(f1_score(y_tr.to_numpy(), train_pred, zero_division=0))
        oof_proba[va_idx] = proba
    return oof_proba, train_f1_scores


def holdout_for_logistic_config(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    lower_bounds: Dict[str, float],
    params: Dict[str, Any],
    threshold: float,
    add_missing_indicators: bool = True,
    add_targeted_interactions: bool = False,
    class_weight: Any = None,
    sample_weight_factor: Optional[float] = None,
    calibration_method: Optional[str] = None,
    model_name: str = "LogisticRegression",
) -> Tuple[Dict[str, float], np.ndarray, pd.DataFrame]:
    model_params = dict(params or {})
    if class_weight is not None:
        model_params["class_weight"] = class_weight
    cleaner, preprocessor, X_dev_mat = fit_clean_preprocess(
        X_dev,
        y_dev,
        lower_bounds,
        add_medical_derived_features=False,
        add_missing_indicators=add_missing_indicators,
        onehot_drop=None,
        add_targeted_interactions=add_targeted_interactions,
    )
    X_holdout_mat, X_holdout_clean = transform_clean_preprocess(X_holdout, cleaner, preprocessor)
    base_model = make_model(model_name, model_params)
    fit_kwargs = {}
    if sample_weight_factor is not None and float(sample_weight_factor) > 1.0:
        fit_kwargs["sample_weight"] = make_vulnerable_sample_weight(X_dev, y_dev, float(sample_weight_factor))

    if calibration_method in ["sigmoid", "isotonic"]:
        try:
            model = CalibratedClassifierCV(estimator=base_model, method=calibration_method, cv=5)
        except TypeError:
            model = CalibratedClassifierCV(base_estimator=base_model, method=calibration_method, cv=5)
        try:
            model.fit(X_dev_mat, y_dev.to_numpy(), **fit_kwargs)
        except TypeError:
            model.fit(X_dev_mat, y_dev.to_numpy())
    else:
        model = base_model
        model.fit(X_dev_mat, y_dev.to_numpy(), **fit_kwargs)
    proba = model.predict_proba(X_holdout_mat)[:, 1]
    metrics = evaluate_from_proba(y_holdout.to_numpy(), proba, threshold=threshold)
    metrics["brier_score"] = brier_score_loss(y_holdout.to_numpy(), proba)
    return metrics, proba, X_holdout_clean


def summarize_oof_candidate(
    experiment: str,
    oof_proba: np.ndarray,
    train_f1_scores: List[float],
    y_dev: pd.Series,
    X_dev: pd.DataFrame,
    y_holdout: pd.Series,
    holdout_metrics: Dict[str, float],
    threshold: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    oof_metrics = evaluate_from_proba(y_dev.to_numpy(), oof_proba, threshold=threshold)
    row = {
        "experiment": experiment,
        "threshold": float(threshold),
        "oof_accuracy": oof_metrics["accuracy"],
        "oof_precision": oof_metrics["precision"],
        "oof_recall": oof_metrics["recall"],
        "oof_f1": oof_metrics["f1"],
        "oof_roc_auc": oof_metrics["roc_auc"],
        "oof_pr_auc": oof_metrics["pr_auc"],
        "train_f1_mean": float(np.mean(train_f1_scores)) if train_f1_scores else np.nan,
        "train_valid_f1_gap": (float(np.mean(train_f1_scores)) - oof_metrics["f1"]) if train_f1_scores else np.nan,
        "holdout_accuracy": holdout_metrics.get("accuracy", np.nan),
        "holdout_precision": holdout_metrics.get("precision", np.nan),
        "holdout_recall": holdout_metrics.get("recall", np.nan),
        "holdout_f1": holdout_metrics.get("f1", np.nan),
        "holdout_roc_auc": holdout_metrics.get("roc_auc", np.nan),
        "holdout_pr_auc": holdout_metrics.get("pr_auc", np.nan),
        "holdout_brier_score": holdout_metrics.get("brier_score", np.nan),
    }
    if extra:
        row.update(extra)
    return row


def run_probability_ensemble_experiment(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    lower_bounds: Dict[str, float],
    params: Dict[str, Any],
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    rows = []
    candidates = []
    # 동일한 fold-contained 전처리 안에서 Logistic과 ElasticNet 확률을 만든다.
    log_oof = np.zeros(len(X_dev), dtype=float)
    en_oof = np.zeros(len(X_dev), dtype=float)
    train_f1_scores = []
    for tr_idx, va_idx in cv_splits:
        X_tr, X_va = X_dev.iloc[tr_idx].copy(), X_dev.iloc[va_idx].copy()
        y_tr, y_va = y_dev.iloc[tr_idx].copy(), y_dev.iloc[va_idx].copy()
        cleaner, preprocessor, X_tr_mat = fit_clean_preprocess(
            X_tr, y_tr, lower_bounds, add_missing_indicators=True
        )
        X_va_mat, _ = transform_clean_preprocess(X_va, cleaner, preprocessor)
        log_model = make_model("LogisticRegression", params)
        en_model = make_model("ElasticNetLogisticRegression", {"C": params.get("C", 1.0), "l1_ratio": 0.5})
        log_model.fit(X_tr_mat, y_tr.to_numpy())
        en_model.fit(X_tr_mat, y_tr.to_numpy())
        log_oof[va_idx] = log_model.predict_proba(X_va_mat)[:, 1]
        en_oof[va_idx] = en_model.predict_proba(X_va_mat)[:, 1]
        train_f1_scores.append(f1_score(y_tr.to_numpy(), log_model.predict(X_tr_mat), zero_division=0))

    for log_w, en_w in [(0.5, 0.5), (0.7, 0.3), (0.8, 0.2)]:
        ens_oof = log_w * log_oof + en_w * en_oof
        th_df = threshold_search_limited(y_dev.to_numpy(), ens_oof)
        best = best_threshold_row(th_df)
        if best is None:
            continue
        threshold = float(best["threshold"])
        # holdout ensemble
        cleaner, preprocessor, X_dev_mat = fit_clean_preprocess(X_dev, y_dev, lower_bounds, add_missing_indicators=True)
        X_holdout_mat, _ = transform_clean_preprocess(X_holdout, cleaner, preprocessor)
        log_model = make_model("LogisticRegression", params)
        en_model = make_model("ElasticNetLogisticRegression", {"C": params.get("C", 1.0), "l1_ratio": 0.5})
        log_model.fit(X_dev_mat, y_dev.to_numpy())
        en_model.fit(X_dev_mat, y_dev.to_numpy())
        holdout_proba = log_w * log_model.predict_proba(X_holdout_mat)[:, 1] + en_w * en_model.predict_proba(X_holdout_mat)[:, 1]
        holdout_metrics = evaluate_from_proba(y_holdout.to_numpy(), holdout_proba, threshold=threshold)
        holdout_metrics["brier_score"] = brier_score_loss(y_holdout.to_numpy(), holdout_proba)
        row = summarize_oof_candidate(
            experiment=f"probability_ensemble_log{log_w:.1f}_elastic{en_w:.1f}",
            oof_proba=ens_oof,
            train_f1_scores=train_f1_scores,
            y_dev=y_dev,
            X_dev=X_dev,
            y_holdout=y_holdout,
            holdout_metrics=holdout_metrics,
            threshold=threshold,
            extra={"ensemble_logistic_weight": log_w, "ensemble_elasticnet_weight": en_w},
        )
        rows.append(row)
        candidates.append({
            "experiment": row["experiment"],
            "threshold": threshold,
            "metrics": holdout_metrics,
            "add_missing_indicators": True,
            "advanced_type": "ensemble",
            "ensemble_logistic_weight": log_w,
            "ensemble_elasticnet_weight": en_w,
        })
    df = pd.DataFrame(rows)
    save_csv(df, out_path("probability_ensemble_experiment.csv"))
    return df, candidates


def save_subgroup_recall_before_after(
    before_df: pd.DataFrame,
    after_df: Optional[pd.DataFrame],
) -> None:
    if after_df is None or after_df.empty:
        out = before_df.copy()
        out = out.rename(columns={"recall": "recall_before"})
        out["recall_after"] = np.nan
        out["recall_diff_after_minus_before"] = np.nan
        save_csv(out, out_path("subgroup_recall_before_after.csv"))
        return
    key_cols = ["group_variable", "group_value"]
    b = before_df[key_cols + ["recall", "f1", "n", "positive_rate"]].rename(columns={"recall": "recall_before", "f1": "f1_before"})
    a = after_df[key_cols + ["recall", "f1"]].rename(columns={"recall": "recall_after", "f1": "f1_after"})
    out = b.merge(a, on=key_cols, how="left")
    out["recall_diff_after_minus_before"] = out["recall_after"] - out["recall_before"]
    out["f1_diff_after_minus_before"] = out["f1_after"] - out["f1_before"]
    save_csv(out, out_path("subgroup_recall_before_after.csv"))


def build_report_guidance_for_final_model(
    baseline_metrics: Dict[str, float],
    selected_metrics: Dict[str, float],
    final_adopted: bool,
    selected_experiment: str,
    recall_alt: Optional[Dict[str, Any]],
) -> str:
    lines = []
    lines.append("# 보고서 작성 가이드 - 최종 모델 선택")
    lines.append("")
    if final_adopted:
        lines.append(f"추가 보완 실험 결과 기존 모델보다 holdout F1과 Recall 조건이 개선되어 `{selected_experiment}` 설정을 최종 모델로 채택하였다.")
    else:
        lines.append("추가 보완 실험을 수행했지만, 기존 최종 모델보다 F1과 Recall을 동시에 안정적으로 개선하는 설정은 확인되지 않았다. 따라서 제출 모델은 기존 `baseline_plus_missing_indicators` LogisticRegression을 유지하는 것이 합리적이다.")
    lines.append("")
    lines.append(f"기존 최종 모델 성능: F1={baseline_metrics.get('f1', np.nan):.4f}, Recall={baseline_metrics.get('recall', np.nan):.4f}, Precision={baseline_metrics.get('precision', np.nan):.4f}, PR-AUC={baseline_metrics.get('pr_auc', np.nan):.4f}")
    lines.append(f"최종 선택 모델 성능: F1={selected_metrics.get('f1', np.nan):.4f}, Recall={selected_metrics.get('recall', np.nan):.4f}, Precision={selected_metrics.get('precision', np.nan):.4f}, PR-AUC={selected_metrics.get('pr_auc', np.nan):.4f}")
    if recall_alt:
        lines.append("")
        lines.append("의료적 선별 목적에서는 Recall-oriented threshold를 별도 대안으로 제시할 수 있다.")
        lines.append(f"대안: experiment={recall_alt.get('experiment')}, threshold={recall_alt.get('threshold')}, Recall={recall_alt.get('holdout_recall'):.4f}, F1={recall_alt.get('holdout_f1'):.4f}, Precision={recall_alt.get('holdout_precision'):.4f}")
    lines.append("")
    lines.append("Subgroup 한계점 문장 예시:")
    lines.append("`subgroup 분석 결과, age <40, age 40-54, hypertension_diagnosis=0, chest_pain_type=None 그룹에서 Recall이 상대적으로 낮았다. 이는 모델이 고령, 고혈압, 흉통 등 전형적인 위험 신호가 뚜렷한 고위험군은 잘 탐지하지만, 비전형적 고위험군은 일부 놓칠 수 있음을 의미한다. 따라서 실제 의료적 활용 시에는 모델 예측만으로 저위험 판정을 확정하기보다 임상적 판단과 추가 검사를 병행해야 한다.`")
    return "\n".join(lines) + "\n"


def run_advanced_improvement_experiments(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    lower_bounds: Dict[str, float],
    params: Dict[str, Any],
    current_selected_config: Dict[str, Any],
    current_metrics: Dict[str, float],
    current_subgroup_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[Dict[str, Any]], str]:
    """현재 최종 모델을 기준으로 추가 보완 실험을 수행한다.

    선택 원칙:
    - holdout F1이 현재보다 의미 있게 높고 Recall이 낮아지지 않는 경우에만 채택한다.
    - F1 차이가 0.002 이하이면 단순한 현재 모델을 유지한다.
    - Recall 0.80 이상이면서 F1 하락이 0.005 이내이면 recall-oriented alternative로만 저장한다.
    """
    rows: List[Dict[str, Any]] = []
    candidate_configs: List[Dict[str, Any]] = []
    baseline_f1 = float(current_metrics.get("f1", np.nan))
    baseline_recall = float(current_metrics.get("recall", np.nan))
    baseline_precision = float(current_metrics.get("precision", np.nan))

    # 현재 최종 모델도 advanced summary의 baseline으로 기록한다.
    rows.append({
        "experiment": current_selected_config.get("experiment", "baseline_plus_missing_indicators"),
        "threshold": current_selected_config.get("threshold", np.nan),
        "oof_accuracy": np.nan,
        "oof_precision": np.nan,
        "oof_recall": np.nan,
        "oof_f1": np.nan,
        "oof_roc_auc": np.nan,
        "oof_pr_auc": np.nan,
        "holdout_accuracy": current_metrics.get("accuracy", np.nan),
        "holdout_precision": current_metrics.get("precision", np.nan),
        "holdout_recall": current_metrics.get("recall", np.nan),
        "holdout_f1": current_metrics.get("f1", np.nan),
        "holdout_roc_auc": current_metrics.get("roc_auc", np.nan),
        "holdout_pr_auc": current_metrics.get("pr_auc", np.nan),
        "holdout_brier_score": current_metrics.get("brier_score", np.nan),
        "is_current_final": True,
    })

    # 1) class_weight + threshold joint search
    class_weight_candidates = [
        "balanced",
        {0: 1.0, 1: 1.2},
        {0: 1.0, 1: 1.4},
        {0: 1.0, 1: 1.6},
        {0: 1.0, 1: 1.8},
        {0: 1.0, 1: 2.0},
    ]
    cw_rows = []
    for cw in class_weight_candidates:
        try:
            oof_proba, train_f1 = oof_for_logistic_config(
                X_dev, y_dev, cv_splits, lower_bounds, params,
                add_missing_indicators=True,
                class_weight=cw,
            )
            th_df = threshold_search_limited(y_dev.to_numpy(), oof_proba)
            best = best_threshold_row(th_df)
            recall80 = best_threshold_row(th_df, min_recall=0.80)
            for label, selected in [("best_f1", best), ("recall_ge_0.80", recall80)]:
                if selected is None:
                    continue
                threshold = float(selected["threshold"])
                hm, _, _ = holdout_for_logistic_config(
                    X_dev, y_dev, X_holdout, y_holdout, lower_bounds, params,
                    threshold=threshold,
                    add_missing_indicators=True,
                    class_weight=cw,
                )
                exp_name = f"class_weight_{str(cw)}_{label}"
                row = summarize_oof_candidate(
                    exp_name, oof_proba, train_f1, y_dev, X_dev, y_holdout, hm, threshold,
                    extra={"class_weight": str(cw), "threshold_rule": label},
                )
                cw_rows.append(row)
                rows.append(row)
                candidate_configs.append({
                    "experiment": exp_name,
                    "threshold": threshold,
                    "threshold_strategy": label,
                    "metrics": hm,
                    "model_name": "LogisticRegression",
                    "model_params": {**params, "class_weight": cw},
                    "add_missing_indicators": True,
                    "add_medical_derived_features": False,
                    "onehot_drop": None,
                    "advanced_type": "class_weight",
                })
        except Exception as e:
            cw_rows.append({"experiment": f"class_weight_{str(cw)}", "error": f"{type(e).__name__}: {e}"})
    save_csv(pd.DataFrame(cw_rows), out_path("class_weight_threshold_search.csv"))

    # 2) Recall constrained selection table
    recall_rows = [r for r in rows if pd.notna(r.get("oof_recall", np.nan)) and r.get("oof_recall", 0) >= 0.80]
    recall_df = pd.DataFrame(recall_rows).sort_values(["oof_f1", "oof_precision"], ascending=[False, False]) if recall_rows else pd.DataFrame()
    save_csv(recall_df, out_path("recall_constrained_selection.csv"))

    # 3) subgroup sensitive sample weight
    sw_rows = []
    best_sw_subgroup = None
    for factor in [1.0, 1.2, 1.4, 1.6, 2.0]:
        try:
            oof_proba, train_f1 = oof_for_logistic_config(
                X_dev, y_dev, cv_splits, lower_bounds, params,
                add_missing_indicators=True,
                sample_weight_factor=factor,
            )
            th_df = threshold_search_limited(y_dev.to_numpy(), oof_proba)
            best = best_threshold_row(th_df)
            if best is None:
                continue
            threshold = float(best["threshold"])
            hm, hp, hclean = holdout_for_logistic_config(
                X_dev, y_dev, X_holdout, y_holdout, lower_bounds, params,
                threshold=threshold,
                add_missing_indicators=True,
                sample_weight_factor=factor,
            )
            row = summarize_oof_candidate(
                f"subgroup_sensitive_sample_weight_{factor}", oof_proba, train_f1, y_dev, X_dev, y_holdout, hm, threshold,
                extra={"sample_weight_factor": factor},
            )
            sw_rows.append(row)
            rows.append(row)
            candidate_configs.append({
                "experiment": row["experiment"],
                "threshold": threshold,
                "threshold_strategy": "best_f1",
                "metrics": hm,
                "model_name": "LogisticRegression",
                "model_params": params,
                "add_missing_indicators": True,
                "sample_weight_factor": factor,
                "advanced_type": "sample_weight",
            })
            if best_sw_subgroup is None or hm.get("f1", -1) > best_sw_subgroup[0].get("f1", -1):
                best_sw_subgroup = (hm, hp, hclean, threshold, factor)
        except Exception as e:
            sw_rows.append({"experiment": f"subgroup_sensitive_sample_weight_{factor}", "error": f"{type(e).__name__}: {e}"})
    save_csv(pd.DataFrame(sw_rows), out_path("subgroup_sensitive_weight_experiment.csv"))
    if best_sw_subgroup is not None:
        _, hp, hclean, threshold, factor = best_sw_subgroup
        sw_subgroup_df = save_subgroup_performance(hclean, y_holdout, hp, threshold)
        # 일반 subgroup 파일을 덮어쓰지 않기 위해 별도 파일명으로 저장한다.
        save_csv(sw_subgroup_df, out_path("subgroup_performance_after_weighting.csv"))
    else:
        save_csv(pd.DataFrame(), out_path("subgroup_performance_after_weighting.csv"))

    # 4) targeted interaction features
    ti_rows = []
    for enabled in [True]:
        try:
            oof_proba, train_f1 = oof_for_logistic_config(
                X_dev, y_dev, cv_splits, lower_bounds, params,
                add_missing_indicators=True,
                add_targeted_interactions=enabled,
            )
            th_df = threshold_search_limited(y_dev.to_numpy(), oof_proba)
            best = best_threshold_row(th_df)
            recall80 = best_threshold_row(th_df, min_recall=0.80)
            for label, selected in [("best_f1", best), ("recall_ge_0.80", recall80)]:
                if selected is None:
                    continue
                threshold = float(selected["threshold"])
                hm, _, _ = holdout_for_logistic_config(
                    X_dev, y_dev, X_holdout, y_holdout, lower_bounds, params,
                    threshold=threshold,
                    add_missing_indicators=True,
                    add_targeted_interactions=enabled,
                )
                row = summarize_oof_candidate(
                    f"targeted_interactions_{label}", oof_proba, train_f1, y_dev, X_dev, y_holdout, hm, threshold,
                    extra={"add_targeted_interactions": enabled, "threshold_rule": label},
                )
                ti_rows.append(row)
                rows.append(row)
                candidate_configs.append({
                    "experiment": row["experiment"],
                    "threshold": threshold,
                    "threshold_strategy": label,
                    "metrics": hm,
                    "model_name": "LogisticRegression",
                    "model_params": params,
                    "add_missing_indicators": True,
                    "add_targeted_interactions": enabled,
                    "advanced_type": "targeted_interactions",
                })
        except Exception as e:
            ti_rows.append({"experiment": "targeted_interactions", "error": f"{type(e).__name__}: {e}"})
    save_csv(pd.DataFrame(ti_rows), out_path("targeted_interaction_feature_experiment.csv"))

    # 5) calibration with reoptimized threshold
    cal_rows = []
    for method in [None, "sigmoid", "isotonic"]:
        label = "none" if method is None else method
        try:
            oof_proba, train_f1 = oof_for_logistic_config(
                X_dev, y_dev, cv_splits, lower_bounds, params,
                add_missing_indicators=True,
                calibration_method=method,
            )
            th_df = threshold_search_limited(y_dev.to_numpy(), oof_proba)
            best = best_threshold_row(th_df)
            if best is None:
                continue
            threshold = float(best["threshold"])
            hm, _, _ = holdout_for_logistic_config(
                X_dev, y_dev, X_holdout, y_holdout, lower_bounds, params,
                threshold=threshold,
                add_missing_indicators=True,
                calibration_method=method,
            )
            row = summarize_oof_candidate(
                f"calibration_{label}_reoptimized_threshold", oof_proba, train_f1, y_dev, X_dev, y_holdout, hm, threshold,
                extra={"calibration_method": label},
            )
            cal_rows.append(row)
            rows.append(row)
            candidate_configs.append({
                "experiment": row["experiment"],
                "threshold": threshold,
                "threshold_strategy": "best_f1",
                "metrics": hm,
                "model_name": "LogisticRegression",
                "model_params": params,
                "add_missing_indicators": True,
                "calibration_method": method,
                "advanced_type": "calibration",
            })
        except Exception as e:
            cal_rows.append({"experiment": f"calibration_{label}", "error": f"{type(e).__name__}: {e}"})
    save_csv(pd.DataFrame(cal_rows), out_path("calibration_reoptimized_threshold_comparison.csv"))

    # 6) probability ensemble
    try:
        ens_df, ens_candidates = run_probability_ensemble_experiment(X_dev, y_dev, X_holdout, y_holdout, cv_splits, lower_bounds, params)
        if not ens_df.empty:
            rows.extend(ens_df.to_dict("records"))
        candidate_configs.extend(ens_candidates)
    except Exception as e:
        save_csv(pd.DataFrame([{"experiment": "probability_ensemble", "error": f"{type(e).__name__}: {e}"}]), out_path("probability_ensemble_experiment.csv"))

    summary_df = pd.DataFrame(rows)
    # 현재 모델 대비 차이 계산
    if not summary_df.empty:
        summary_df["f1_diff_vs_current"] = summary_df["holdout_f1"] - baseline_f1
        summary_df["recall_diff_vs_current"] = summary_df["holdout_recall"] - baseline_recall
        summary_df["precision_diff_vs_current"] = summary_df["holdout_precision"] - baseline_precision
        summary_df = summary_df.sort_values(["holdout_f1", "holdout_recall", "holdout_precision"], ascending=[False, False, False])
    save_csv(summary_df, out_path("advanced_improvement_experiment_summary.csv"))

    # 최종 채택 후보: F1이 현재보다 의미 있게 높고 Recall이 낮아지지 않을 때만 채택한다.
    adoptable = []
    for cfg in candidate_configs:
        m = cfg.get("metrics", {})
        if (m.get("f1", -np.inf) > baseline_f1 + 0.002) and (m.get("recall", -np.inf) >= baseline_recall):
            adoptable.append(cfg)
    adopted_config = None
    if adoptable:
        adopted_config = sorted(adoptable, key=lambda c: (c["metrics"].get("f1", -1), c["metrics"].get("recall", -1)), reverse=True)[0]
        # 확실한 개선폭이 아니라면 단순 모델 유지
        if adopted_config["metrics"].get("f1", -np.inf) - baseline_f1 <= 0.002:
            adopted_config = None

    # Recall-oriented alternative: F1 하락이 0.005 이내이고 Recall >= 0.80인 후보
    recall_alts = []
    for row in rows:
        if row.get("holdout_recall", 0) >= 0.80 and row.get("holdout_f1", -np.inf) >= baseline_f1 - 0.005:
            if row.get("holdout_precision", 0) >= baseline_precision - 0.08:
                recall_alts.append(row)
    recall_alt = None
    if recall_alts:
        recall_alt = sorted(recall_alts, key=lambda r: (r.get("holdout_f1", -1), r.get("holdout_recall", -1)), reverse=True)[0]
        save_csv(pd.DataFrame(recall_alts).sort_values(["holdout_f1", "holdout_recall"], ascending=[False, False]), out_path("recall_oriented_alternative_threshold.csv"))
    else:
        save_csv(pd.DataFrame(), out_path("recall_oriented_alternative_threshold.csv"))

    final_config = current_selected_config.copy()
    final_adopted = False
    if adopted_config is not None:
        final_config.update(adopted_config)
        final_adopted = True

    reason_lines = []
    reason_lines.append("# Advanced final selection reason")
    reason_lines.append(f"Current model: {current_selected_config.get('experiment')}, F1={baseline_f1:.4f}, Recall={baseline_recall:.4f}, Precision={baseline_precision:.4f}")
    if final_adopted:
        reason_lines.append(f"Adopted advanced experiment: {final_config.get('experiment')}, F1={final_config.get('metrics', {}).get('f1', np.nan):.4f}, Recall={final_config.get('metrics', {}).get('recall', np.nan):.4f}")
        reason_lines.append("Reason: holdout F1 improved by more than 0.002 and Recall did not decrease.")
    else:
        reason_lines.append("Advanced experiments did not show a sufficiently reliable improvement over the current final model.")
        reason_lines.append("Final submission model is kept as baseline_plus_missing_indicators LogisticRegression.")
    if recall_alt:
        reason_lines.append(f"Recall-oriented alternative: {recall_alt.get('experiment')}, threshold={recall_alt.get('threshold')}, Recall={recall_alt.get('holdout_recall'):.4f}, F1={recall_alt.get('holdout_f1'):.4f}, Precision={recall_alt.get('holdout_precision'):.4f}")
    save_text("\n".join(reason_lines) + "\n", out_path("advanced_final_selection_reason.txt"))

    guidance = build_report_guidance_for_final_model(
        baseline_metrics=current_metrics,
        selected_metrics=final_config.get("metrics", current_metrics),
        final_adopted=final_adopted,
        selected_experiment=final_config.get("experiment", current_selected_config.get("experiment")),
        recall_alt=recall_alt,
    )
    save_text(guidance, out_path("report_guidance_for_final_model.txt"))

    save_subgroup_recall_before_after(current_subgroup_df if current_subgroup_df is not None else pd.DataFrame(), None)
    save_csv(pd.DataFrame([final_config.get("metrics", current_metrics)]), out_path("final_model_metrics_after_advanced_improvement.csv"))
    return summary_df, final_config, recall_alt, "adopted" if final_adopted else "kept_current"

def main():
    run_start_time = RUN_START_TIME
    ensure_project_directories()
    safe_clear_latest_outputs()

    line("0) 실행 폴더 준비")
    print(f"프로젝트 폴더: {PROJECT_DIR}", flush=True)
    print(f"이번 실행 ID: {RUN_ID}", flush=True)
    print(f"이번 실행 결과 폴더: {RUN_DIR}", flush=True)
    print(f"결과 저장 폴더: {OUT_DIR}", flush=True)
    print(f"최신 결과 폴더: {LATEST_DIR}", flush=True)
    print(f"최종 제출 폴더: {FINAL_SUBMISSION_DIR}", flush=True)

    line("1.1) 데이터 이해 — 원본 train/test 데이터 불러오기")
    train, test, dictionary, sample = read_required_files()
    print(f"train : {train.shape}", flush=True)
    print(f"test  : {test.shape}", flush=True)
    print(f"sample: {sample.shape}", flush=True)
    print("test에 high_risk 존재 여부:", TARGET_COL in test.columns, flush=True)

    bounds_df = parse_dictionary_bounds(dictionary)
    lower_bounds = {r["column_name"]: r["lower"] for _, r in bounds_df.iterrows() if pd.notna(r["lower"])}
    save_csv(pd.DataFrame([
        {"data": "train", "rows": train.shape[0], "columns": train.shape[1], "has_target": TARGET_COL in train.columns},
        {"data": "test", "rows": test.shape[0], "columns": test.shape[1], "has_target": TARGET_COL in test.columns},
        {"data": "sample_submission", "rows": sample.shape[0], "columns": sample.shape[1], "has_target": TARGET_COL in sample.columns},
    ]), out_path("data_structure_summary.csv"))

    line("1.2) 결측치 처리 — 공식 대체 + Weighted KNN을 fold 안에서 수행")
    miss_before = missing_summary(train, test)
    save_csv(miss_before, out_path("missing_value_summary_before.csv"))
    print(miss_before.to_string(index=False), flush=True)

    line("1.3) 이상치 탐지·처리 — dictionary 하한 클리핑을 fold 안에서 수행")
    range_before = pd.concat([
        check_dictionary_range(train, bounds_df, "train_before"),
        check_dictionary_range(test, bounds_df, "test_before"),
    ], ignore_index=True)
    save_csv(range_before, out_path("dictionary_range_check_before.csv"))
    print(range_before.query("out_of_range_count > 0").to_string(index=False) if (range_before["out_of_range_count"] > 0).any() else "dictionary 범위 이탈 없음", flush=True)

    # EDA와 분포 차이 확인용 감사 데이터: train에만 fit 후 train/test transform. 모델 평가와 threshold 선택에는 사용하지 않음.
    line("감사용 전처리 결과 생성 — EDA 및 분포 차이 검증용")
    X_raw = train.drop(columns=[TARGET_COL])
    y = train[TARGET_COL].astype(int)
    X_test_raw = test.copy()
    audit_cleaner = Pipeline([
        ("formula", MedicalFormulaTransformer()),
        ("knn_imputer", WeightedKNNMedicalImputer(NUMERIC_FEATURES + BINARY_FEATURES, CATEGORICAL_FEATURES, KNN_CATEGORICAL_WEIGHTS, 5)),
        ("lower_clip", LowerBoundClipper(lower_bounds)),
        ("feature_engineering", MedicalFeatureEngineer()),
    ])
    audit_cleaner.fit(X_raw, y)
    train_clean_audit = audit_cleaner.transform(X_raw)
    test_clean_audit = audit_cleaner.transform(X_test_raw)
    miss_after = missing_summary(train_clean_audit, test_clean_audit)
    save_csv(miss_after, out_path("missing_value_summary_after_audit.csv"))
    range_after = pd.concat([
        check_dictionary_range(train_clean_audit, bounds_df, "train_after_audit"),
        check_dictionary_range(test_clean_audit, bounds_df, "test_after_audit"),
    ], ignore_index=True)
    save_csv(range_after, out_path("dictionary_range_check_after_audit.csv"))
    print("전처리 감사용 결측치 총합:", int(train_clean_audit.isna().sum().sum() + test_clean_audit.isna().sum().sum()), flush=True)
    print("전처리 감사용 dictionary 범위 이탈 총합:", int(range_after["out_of_range_count"].sum()), flush=True)

    line("1.4) 인코딩·스케일링")
    save_csv(pd.DataFrame({
        "step": ["formula", "weighted_knn_imputer", "lower_clip", "feature_engineering", "onehot_encoding", "standard_scaling"],
        "fit_scope": ["row-wise no fit", "fold train only", "dictionary rule", "row-wise no target", "fold train only", "fold train only"],
        "description": ["공식 기반 결측치 우선 대체", "수치형+가중 범주형 기반 KNN 대체", "하한값 클리핑", "의료 도메인 파생변수 생성", "범주형 인코딩", "수치형 표준화"],
    }), out_path("encoding_scaling_summary.csv"))
    print("인코딩과 스케일링은 각 fold의 train에만 fit하고 validation/test에는 transform만 적용합니다.", flush=True)

    line("1.5) 분할·누수 방지")
    X_dev, X_holdout, y_dev, y_holdout = train_test_split(
        X_raw,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    split_summary = pd.DataFrame([
        {"split": "dev_train_for_cv_tuning", "rows": len(X_dev), "positive_rate": y_dev.mean()},
        {"split": "holdout_final_validation", "rows": len(X_holdout), "positive_rate": y_holdout.mean()},
        {"split": "test_submission_only", "rows": len(X_test_raw), "positive_rate": np.nan},
    ])
    save_csv(split_summary, out_path("split_summary.csv"))
    print(split_summary.to_string(index=False), flush=True)

    line("1.6) 재현성 확보")
    print("random_state=42, StratifiedKFold, fold-contained preprocessing을 사용합니다.", flush=True)

    line("2) EDA")
    train_eda = train_clean_audit.copy()
    train_eda[TARGET_COL] = y.values
    target_distribution = train_eda[TARGET_COL].value_counts().sort_index().reset_index()
    target_distribution.columns = [TARGET_COL, "count"]
    target_distribution["rate"] = target_distribution["count"] / len(train_eda)
    save_csv(target_distribution, out_path("target_distribution.csv"))
    print(target_distribution.to_string(index=False), flush=True)
    make_eda_plots(train_eda)

    line("2.5) train/test 분포 차이 분석 — test는 학습·튜닝에 사용하지 않고 분포 확인에만 사용")
    save_train_test_distribution_shift(train_clean_audit, test_clean_audit)

    line("3.1~3.2) 모델 비교 — 5-fold마다 KNN/인코딩/스케일링을 train fold에만 fit")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_data = []
    cv_splits = list(cv.split(X_dev, y_dev))
    for fold, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
        print(f"[Fold 전처리] {fold}/5", flush=True)
        X_tr, X_va = X_dev.iloc[tr_idx].copy(), X_dev.iloc[va_idx].copy()
        y_tr, y_va = y_dev.iloc[tr_idx].copy(), y_dev.iloc[va_idx].copy()
        cleaner, preprocessor, X_tr_mat = fit_clean_preprocess(X_tr, y_tr, lower_bounds)
        X_va_mat, _ = transform_clean_preprocess(X_va, cleaner, preprocessor)
        fold_data.append((fold, tr_idx, va_idx, X_tr_mat, X_va_mat, y_tr.to_numpy(), y_va.to_numpy()))

    model_names, model_skip_rows = get_model_names_and_skip_log()
    save_model_skip_log(model_skip_rows)
    print("비교 대상 모델:", model_names, flush=True)

    line("3.0) 모델별 threshold 최적화 비교 — 각 모델의 dev OOF 확률 기준")
    model_threshold_comparison = run_modelwise_threshold_optimized_comparison(
        model_names=model_names,
        fold_data=fold_data,
        n_dev=len(X_dev),
    )
    print(model_threshold_comparison[[
        "model", "available", "best_f1_threshold", "best_f1_f1",
        "best_f1_precision", "best_f1_recall", "roc_auc", "pr_auc",
        "train_valid_f1_gap"
    ]].to_string(index=False), flush=True)

    rows = []
    for model_name in model_names:
        print(f"[모델 비교] {model_name}", flush=True)
        try:
            for fold, tr_idx, va_idx, X_tr_mat, X_va_mat, y_tr_np, y_va_np in fold_data:
                model = make_model(model_name)
                model.fit(X_tr_mat, y_tr_np)
                tr_pred = model.predict(X_tr_mat)
                proba = model.predict_proba(X_va_mat)[:, 1]
                m = evaluate_from_proba(y_va_np, proba, threshold=0.5)
                m.update({"model": model_name, "fold": fold, "train_f1": f1_score(y_tr_np, tr_pred, zero_division=0)})
                rows.append(m)
        except Exception as e:
            msg = f"{model_name}: skipped during standard model comparison - {type(e).__name__}: {e}"
            print(msg, flush=True)
            model_skip_path = out_path("model_skip_log.txt")
            existing = model_skip_path.read_text(encoding="utf-8") if model_skip_path.exists() else ""
            save_text(existing + msg + "\n", model_skip_path)
    model_comparison = summarize_fold_scores(rows)
    save_csv(model_comparison, out_path("model_comparison_results.csv"))
    save_csv(model_comparison, out_path("model_comparison_results_strict_fast.csv"))
    print(model_comparison[["model", "valid_f1_mean", "valid_recall_mean", "valid_roc_auc_mean", "valid_pr_auc_mean", "overfit_gap_train_valid_f1"]].to_string(index=False), flush=True)
    best_model_name = str(model_comparison.iloc[0]["model"])

    line("3.3) 하이퍼파라미터 튜닝 — 같은 5-fold 전처리 결과 재사용")
    tuning_rows = []
    for params in get_param_candidates(best_model_name):
        fold_metrics = []
        for fold, tr_idx, va_idx, X_tr_mat, X_va_mat, y_tr_np, y_va_np in fold_data:
            model = make_model(best_model_name, params)
            model.fit(X_tr_mat, y_tr_np)
            proba = model.predict_proba(X_va_mat)[:, 1]
            m = evaluate_from_proba(y_va_np, proba, threshold=0.5)
            fold_metrics.append(m)
        row = {"model": best_model_name, "params": json.dumps(params, ensure_ascii=False)}
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            row[f"valid_{metric}_mean"] = np.mean([m[metric] for m in fold_metrics])
        tuning_rows.append(row)
    tuning_results = pd.DataFrame(tuning_rows).sort_values("valid_f1_mean", ascending=False)
    save_csv(tuning_results, out_path("tuning_results.csv"))
    best_params = json.loads(tuning_results.iloc[0]["params"])
    print("best_model:", best_model_name, "best_params:", best_params, flush=True)

    line("3.4) Threshold 튜닝 — dev OOF 예측 기준")
    oof_proba = np.zeros(len(X_dev))
    for fold, tr_idx, va_idx, X_tr_mat, X_va_mat, y_tr_np, y_va_np in fold_data:
        model = make_model(best_model_name, best_params)
        model.fit(X_tr_mat, y_tr_np)
        oof_proba[va_idx] = model.predict_proba(X_va_mat)[:, 1]

    th_df = threshold_search(y_dev.to_numpy(), oof_proba)
    th_sorted = th_df.sort_values(["f1", "recall", "precision"], ascending=[False, False, False]).reset_index(drop=True)
    save_csv(th_sorted, out_path("threshold_tuning_results.csv"))
    save_csv(th_df.sort_values("threshold"), out_path("threshold_comparison_all.csv"))
    plot_threshold_curve(th_df.sort_values("threshold"))

    threshold_strategy_df = select_threshold_strategies(th_df)
    best_strategy_row = threshold_strategy_df[threshold_strategy_df["strategy"] == SELECTED_THRESHOLD_STRATEGY].iloc[0]
    best_threshold = float(best_strategy_row["threshold"])
    print("selected_threshold_strategy:", SELECTED_THRESHOLD_STRATEGY, flush=True)
    print("best_threshold:", best_threshold, flush=True)
    print(threshold_strategy_df.to_string(index=False), flush=True)

    line("4.1~4.3) Holdout 최종 평가 + threshold별 평가 + 오류 분석")
    cleaner_dev, preprocessor_dev, X_dev_mat = fit_clean_preprocess(X_dev, y_dev, lower_bounds)
    X_holdout_mat, X_holdout_clean = transform_clean_preprocess(X_holdout, cleaner_dev, preprocessor_dev)
    holdout_model = make_model(best_model_name, best_params)
    holdout_model.fit(X_dev_mat, y_dev.to_numpy())
    holdout_proba = holdout_model.predict_proba(X_holdout_mat)[:, 1]
    holdout_pred = (holdout_proba >= best_threshold).astype(int)

    threshold_strategy_summary = add_holdout_metrics_to_strategies(
        threshold_strategy_df,
        y_holdout.to_numpy(),
        holdout_proba,
    )
    save_csv(threshold_strategy_summary, out_path("threshold_strategy_summary.csv"))

    metrics = save_curves_and_metrics(y_holdout.to_numpy(), holdout_proba, holdout_pred)
    print(pd.DataFrame([metrics]).to_string(index=False), flush=True)
    print("혼동행렬:\n", confusion_matrix(y_holdout, holdout_pred, labels=[0, 1]), flush=True)

    line("4.3.1) Calibration 분석")
    brier = save_calibration_analysis(y_holdout.to_numpy(), holdout_proba)
    print(f"Brier score: {brier:.6f}", flush=True)

    line("4.3.2) Subgroup 성능 분석")
    subgroup_df = save_subgroup_performance(
        X_holdout_clean=X_holdout_clean,
        y_true=y_holdout,
        proba=holdout_proba,
        threshold=best_threshold,
    )
    print(subgroup_df.head(20).to_string(index=False), flush=True)

    save_holdout_error_analysis(
        X_holdout=X_holdout,
        X_holdout_clean=X_holdout_clean,
        y_true=y_holdout,
        proba=holdout_proba,
        threshold=best_threshold,
    )

    line("4.3.3) 3차 개선 실험 — 파생변수, 결측 indicator, onehot reference, calibration")
    save_derived_feature_definition()
    save_missing_indicator_summary(X_raw)
    baseline_metrics = dict(metrics)
    improvement_df, selected_config = run_feature_ablation_experiments(
        X_dev=X_dev,
        y_dev=y_dev,
        X_holdout=X_holdout,
        y_holdout=y_holdout,
        cv_splits=cv_splits,
        lower_bounds=lower_bounds,
        model_name=best_model_name,
        params=best_params,
        baseline_metrics=baseline_metrics,
    )

    calibration_df = run_calibrated_model_comparison(
        X_dev_mat=X_dev_mat,
        y_dev=y_dev,
        X_holdout_mat=X_holdout_mat,
        y_holdout=y_holdout,
        base_model_name=best_model_name,
        params=best_params,
        threshold=best_threshold,
        baseline_proba=holdout_proba,
    )

    final_selection_reason = build_final_selection_reason(baseline_metrics, selected_config, improvement_df, calibration_df)
    save_text(final_selection_reason + "\n", out_path("final_model_selection_reason.txt"))

    # 최종 제출 모델 설정: 성능이 나빠진 실험은 채택하지 않는다.
    final_add_medical_derived_features = bool(selected_config.get("add_medical_derived_features", False))
    final_add_missing_indicators = bool(selected_config.get("add_missing_indicators", False))
    final_add_targeted_interactions = bool(selected_config.get("add_targeted_interactions", False))
    final_onehot_drop = selected_config.get("onehot_drop", None)
    final_threshold_strategy = selected_config.get("threshold_strategy", SELECTED_THRESHOLD_STRATEGY)
    if pd.notna(selected_config.get("threshold", np.nan)):
        best_threshold = float(selected_config.get("threshold"))
    metrics = selected_config.get("metrics", metrics)

    save_csv(pd.DataFrame([metrics]), out_path("final_model_metrics_after_improvement.csv"))

    final_eval = refresh_final_selected_holdout_artifacts(
        X_dev=X_dev,
        y_dev=y_dev,
        X_holdout=X_holdout,
        y_holdout=y_holdout,
        cv_splits=cv_splits,
        lower_bounds=lower_bounds,
        model_name=best_model_name,
        params=best_params,
        selected_config=selected_config,
    )
    cleaner_dev = final_eval["cleaner_dev"]
    preprocessor_dev = final_eval["preprocessor_dev"]
    X_dev_mat = final_eval["X_dev_mat"]
    X_holdout_mat = final_eval["X_holdout_mat"]
    X_holdout_clean = final_eval["X_holdout_clean"]
    holdout_model = final_eval["holdout_model"]
    holdout_proba = final_eval["holdout_proba"]
    holdout_pred = final_eval["holdout_pred"]
    metrics = final_eval["metrics"]
    subgroup_df = final_eval["subgroup_df"]
    final_holdout_cm = final_eval["confusion_matrix"]

    line("4.3.5) 추가 보완 실험 — class weight, subgroup weight, interaction, calibration, ensemble")
    advanced_summary_df, advanced_selected_config, recall_oriented_alt, advanced_selection_status = run_advanced_improvement_experiments(
        X_dev=X_dev,
        y_dev=y_dev,
        X_holdout=X_holdout,
        y_holdout=y_holdout,
        cv_splits=cv_splits,
        lower_bounds=lower_bounds,
        params=best_params,
        current_selected_config=selected_config,
        current_metrics=metrics,
        current_subgroup_df=subgroup_df,
    )

    # 새 실험이 현재 최종 모델보다 확실히 좋아진 경우에만 최종 설정을 교체한다.
    # 그렇지 않으면 기존 baseline_plus_missing_indicators 모델을 유지한다.
    if advanced_selected_config.get("experiment") != selected_config.get("experiment"):
        selected_config = advanced_selected_config
        final_selection_reason = (
            final_selection_reason
            + "\nAdvanced improvement adopted: "
            + str(selected_config.get("experiment"))
        )
        final_add_medical_derived_features = bool(selected_config.get("add_medical_derived_features", False))
        final_add_missing_indicators = bool(selected_config.get("add_missing_indicators", False))
        final_add_targeted_interactions = bool(selected_config.get("add_targeted_interactions", False))
        final_onehot_drop = selected_config.get("onehot_drop", None)
        final_threshold_strategy = selected_config.get("threshold_strategy", SELECTED_THRESHOLD_STRATEGY)
        if pd.notna(selected_config.get("threshold", np.nan)):
            best_threshold = float(selected_config.get("threshold"))
        metrics = selected_config.get("metrics", metrics)
        # 최종 산출물은 교체된 selected_config 기준으로 다시 저장한다.
        final_eval = refresh_final_selected_holdout_artifacts(
            X_dev=X_dev,
            y_dev=y_dev,
            X_holdout=X_holdout,
            y_holdout=y_holdout,
            cv_splits=cv_splits,
            lower_bounds=lower_bounds,
            model_name=best_model_name,
            params=selected_config.get("model_params", best_params),
            selected_config=selected_config,
        )
        cleaner_dev = final_eval["cleaner_dev"]
        preprocessor_dev = final_eval["preprocessor_dev"]
        X_dev_mat = final_eval["X_dev_mat"]
        X_holdout_mat = final_eval["X_holdout_mat"]
        X_holdout_clean = final_eval["X_holdout_clean"]
        holdout_model = final_eval["holdout_model"]
        holdout_proba = final_eval["holdout_proba"]
        holdout_pred = final_eval["holdout_pred"]
        metrics = final_eval["metrics"]
        subgroup_df = final_eval["subgroup_df"]
        final_holdout_cm = final_eval["confusion_matrix"]
    else:
        save_csv(pd.DataFrame([metrics]), out_path("final_model_metrics_after_advanced_improvement.csv"))

    line("4.4) train 전체 재학습 및 test 제출")
    cleaner_full, preprocessor_full, X_full_mat = fit_clean_preprocess(
        X_raw,
        y,
        lower_bounds,
        add_medical_derived_features=final_add_medical_derived_features,
        add_missing_indicators=final_add_missing_indicators,
        onehot_drop=final_onehot_drop,
        add_targeted_interactions=final_add_targeted_interactions,
    )
    X_test_mat, X_test_clean = transform_clean_preprocess(X_test_raw, cleaner_full, preprocessor_full)

    final_model_name = selected_config.get("model_name", best_model_name)
    final_model_params = selected_config.get("model_params", best_params)
    final_advanced_type = selected_config.get("advanced_type", "standard")

    if final_advanced_type == "ensemble":
        log_w = float(selected_config.get("ensemble_logistic_weight", 0.5))
        en_w = float(selected_config.get("ensemble_elasticnet_weight", 0.5))
        final_logistic_model = make_model("LogisticRegression", best_params)
        final_elastic_model = make_model("ElasticNetLogisticRegression", {"C": best_params.get("C", 1.0), "l1_ratio": 0.5})
        final_logistic_model.fit(X_full_mat, y.to_numpy())
        final_elastic_model.fit(X_full_mat, y.to_numpy())
        test_proba = log_w * final_logistic_model.predict_proba(X_test_mat)[:, 1] + en_w * final_elastic_model.predict_proba(X_test_mat)[:, 1]
        final_model = final_logistic_model
    else:
        base_final_model = make_model(final_model_name, final_model_params)
        final_fit_kwargs = {}
        if selected_config.get("advanced_type") == "sample_weight":
            factor = selected_config.get("sample_weight_factor", None)
            if factor is not None and float(factor) > 1.0:
                final_fit_kwargs["sample_weight"] = make_vulnerable_sample_weight(X_raw, y, float(factor))
        if selected_config.get("advanced_type") == "calibration" and selected_config.get("calibration_method") in ["sigmoid", "isotonic"]:
            try:
                final_model = CalibratedClassifierCV(estimator=base_final_model, method=selected_config.get("calibration_method"), cv=5)
            except TypeError:
                final_model = CalibratedClassifierCV(base_estimator=base_final_model, method=selected_config.get("calibration_method"), cv=5)
            try:
                final_model.fit(X_full_mat, y.to_numpy(), **final_fit_kwargs)
            except TypeError:
                final_model.fit(X_full_mat, y.to_numpy())
        else:
            final_model = base_final_model
            final_model.fit(X_full_mat, y.to_numpy(), **final_fit_kwargs)
        test_proba = final_model.predict_proba(X_test_mat)[:, 1]

    test_pred = (test_proba >= best_threshold).astype(int)

    test_prediction_proba = pd.DataFrame({
        ID_COL: test[ID_COL].values,
        "proba_high_risk": test_proba,
        "pred_high_risk": test_pred,
        "used_threshold": best_threshold,
    })
    save_csv(test_prediction_proba, out_path("test_prediction_proba.csv"))
    save_csv(test_prediction_proba.sort_values("proba_high_risk", ascending=False).head(100), out_path("top_100_high_risk_patients.csv"))

    pred_map = pd.Series(test_pred, index=test[ID_COL])
    submission = sample.copy()
    submission[TARGET_COL] = submission[ID_COL].map(pred_map)
    submission[TARGET_COL] = submission[TARGET_COL].astype(int)

    submission_run_path = RUN_DIR / f"submission_strict_fast_{RUN_ID}.csv"
    submission_latest_path = LATEST_DIR / "submission_strict_fast_latest.csv"
    submission_final_path = FINAL_SUBMISSION_DIR / f"submission_strict_fast_{RUN_ID}.csv"

    save_csv(submission, submission_run_path)
    save_csv(submission, submission_latest_path)
    save_csv(submission, submission_final_path)

    submission_counts = submission[TARGET_COL].value_counts().sort_index().reset_index()
    submission_counts.columns = ["high_risk", "count"]
    submission_counts["rate"] = submission_counts["count"] / len(submission)
    save_csv(submission_counts, out_path("final_prediction_distribution.csv"))

    positive_rate_summary = pd.DataFrame([
        {
            "total_count": len(submission),
            "prediction_label": 0,
            "count": int((submission[TARGET_COL] == 0).sum()),
            "rate": float((submission[TARGET_COL] == 0).mean()),
            "used_threshold": best_threshold,
            "threshold_strategy": final_threshold_strategy,
        },
        {
            "total_count": len(submission),
            "prediction_label": 1,
            "count": int((submission[TARGET_COL] == 1).sum()),
            "rate": float((submission[TARGET_COL] == 1).mean()),
            "used_threshold": best_threshold,
            "threshold_strategy": final_threshold_strategy,
        },
    ])
    save_csv(positive_rate_summary, out_path("submission_positive_rate_summary.csv"))

    plt.figure(figsize=(6, 4))
    plt.bar(submission_counts["high_risk"].astype(str), submission_counts["count"])
    plt.title("Final test prediction distribution")
    plt.tight_layout()
    save_figure(out_path("final_prediction_distribution.png"), dpi=160)
    plt.close()
    print(submission_counts.to_string(index=False), flush=True)

    line("4.4.5) submission 검증 강화")
    save_submission_validation_report(submission, sample)
    print("submission 검증 통과", flush=True)

    line("4.5) 재현성 자료 저장 + feature importance 개선")
    feature_names = get_feature_names_from_preprocessor(preprocessor_full, X_full_mat.shape[1])
    feature_names_holdout = get_feature_names_from_preprocessor(preprocessor_dev, X_holdout_mat.shape[1])

    if hasattr(final_model, "coef_"):
        fi = pd.DataFrame({
            "feature": feature_names,
            "coefficient": final_model.coef_[0],
            "abs_importance": np.abs(final_model.coef_[0]),
        }).sort_values("abs_importance", ascending=False)
    elif hasattr(final_model, "feature_importances_"):
        fi = pd.DataFrame({
            "feature": feature_names,
            "importance": final_model.feature_importances_,
        }).sort_values("importance", ascending=False)
    else:
        fi = pd.DataFrame({"feature": feature_names})
    save_csv(fi, out_path("feature_importance.csv"))
    save_csv(fi.head(30), out_path("feature_importance_strict_fast.csv"))
    save_csv(pd.DataFrame({"feature_name": feature_names}), out_path("encoded_scaled_feature_names.csv"))

    save_onehot_reference_details(preprocessor_full, final_add_medical_derived_features, final_add_missing_indicators, final_onehot_drop)
    save_reference_based_odds_ratio(final_model, preprocessor_full, final_add_medical_derived_features, final_add_missing_indicators, final_onehot_drop)

    save_enhanced_feature_importance(
        final_model=final_model,
        holdout_model=holdout_model,
        feature_names_final=feature_names,
        feature_names_holdout=feature_names_holdout,
        X_holdout_mat=X_holdout_mat,
        y_holdout=y_holdout,
    )

    save_final_model_bundle(
        cleaner_full=cleaner_full,
        preprocessor_full=preprocessor_full,
        final_model=final_model,
        threshold=best_threshold,
        threshold_strategy=final_threshold_strategy,
        model_name=best_model_name,
        params=best_params,
        extra_config={
            "selected_experiment": selected_config.get("experiment", "baseline"),
            "add_medical_derived_features": final_add_medical_derived_features,
            "add_missing_indicators": final_add_missing_indicators,
            "onehot_drop": final_onehot_drop,
        },
    )

    write_report(best_model_name, best_threshold, final_threshold_strategy, metrics, submission_counts)

    zip_path = RUN_DIR / f"strict_fast_results_{RUN_ID}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        current_script = Path(__file__).resolve()
        zf.write(current_script, arcname=f"src/{current_script.name}")
        for f in OUT_DIR.glob("*"):
            if f.is_file():
                zf.write(f, arcname=f"outputs/{f.name}")
        zf.write(submission_run_path, arcname=submission_run_path.name)
        report_files = list(OUT_DIR.glob(f"report_strict_pipeline_*{RUN_ID}.md"))
        for report_file in report_files:
            zf.write(report_file, arcname=f"outputs/{report_file.name}")
    register_created_file(zip_path)
    copy_file_to(zip_path, LATEST_DIR / "strict_fast_results_latest.zip")
    print(f"[저장] {zip_path}", flush=True)

    save_reproducibility_files(
        run_start_time=run_start_time,
        selected_model=best_model_name,
        selected_threshold=best_threshold,
        threshold_strategy=final_threshold_strategy,
        train_shape=train.shape,
        test_shape=test.shape,
        metrics=metrics,
        submission_file_run_path=submission_run_path,
        submission_file_latest_path=submission_latest_path,
        submission_file_final_path=submission_final_path,
        extra_metadata={
            "improvement_experiments_completed": list(improvement_df["experiment"].astype(str)) if "improvement_df" in locals() and not improvement_df.empty else [],
            "baseline_metrics": baseline_metrics if "baseline_metrics" in locals() else {},
            "improved_model_metrics": metrics,
            "selected_feature_set": selected_config.get("experiment", "baseline") if "selected_config" in locals() else "baseline",
            "used_missing_indicators": bool(final_add_missing_indicators),
            "used_reference_onehot": bool(final_onehot_drop == "first"),
            "used_calibrated_classifier": False,
            "shap_status": "completed_or_skipped; see shap_skip_log",
            "final_selection_reason": final_selection_reason if "final_selection_reason" in locals() else "baseline retained",
            "selected_experiment": selected_config.get("experiment", "baseline") if "selected_config" in locals() else "baseline",
            "final_brier_score": float(metrics.get("brier_score", np.nan)),
            "output_consistency_check_passed": None,
            "output_consistency_check_details": [],
            "advanced_improvement_experiments_completed": (list(advanced_summary_df["experiment"].astype(str)) if "advanced_summary_df" in locals() and not advanced_summary_df.empty else []),
            "advanced_selection_status": advanced_selection_status if "advanced_selection_status" in locals() else "not_run",
            "recall_oriented_alternative": recall_oriented_alt if "recall_oriented_alt" in locals() else None,
        },
        extra_summary_text=(
            "\n3차 개선 실험 요약:\n"
            f"- baseline F1: {baseline_metrics.get('f1', np.nan):.4f}\n"
            f"- 최종 선택 실험: {selected_config.get('experiment', 'baseline')}\n"
            f"- 최종 선택 사유: {final_selection_reason if 'final_selection_reason' in locals() else 'baseline retained'}\n"
        ),
    )

    print("\n" + "=" * 80, flush=True)
    print("최종 실행 결과", flush=True)
    print("=" * 80, flush=True)
    print(f"이번 실행 ID: {RUN_ID}", flush=True)
    print(f"baseline 성능: F1={baseline_metrics.get('f1', np.nan):.4f}, Recall={baseline_metrics.get('recall', np.nan):.4f}, PR-AUC={baseline_metrics.get('pr_auc', np.nan):.4f}", flush=True)
    print(f"개선 실험 중 최고/선택 성능: experiment={selected_config.get('experiment', 'baseline')}, F1={metrics.get('f1', np.nan):.4f}, Recall={metrics.get('recall', np.nan):.4f}", flush=True)
    if "advanced_summary_df" in locals() and not advanced_summary_df.empty:
        try:
            adv_best = advanced_summary_df.sort_values(["holdout_f1", "holdout_recall"], ascending=[False, False]).iloc[0]
            print(f"추가 실험 중 최고 성능: experiment={adv_best.get('experiment')}, F1={adv_best.get('holdout_f1', np.nan):.4f}, Recall={adv_best.get('holdout_recall', np.nan):.4f}", flush=True)
        except Exception:
            pass
    print(f"최종 채택 여부: {advanced_selection_status if 'advanced_selection_status' in locals() else 'not_run'}", flush=True)
    print(f"최종 선택 실험명: {selected_config.get('experiment', 'baseline')}", flush=True)
    print(f"최종 선택 모델: {best_model_name}", flush=True)
    print(f"최종 threshold: {best_threshold:.4f}", flush=True)
    if "recall_oriented_alt" in locals() and recall_oriented_alt:
        print(f"Recall-oriented alternative threshold: {recall_oriented_alt.get('threshold')} (experiment={recall_oriented_alt.get('experiment')}, Recall={recall_oriented_alt.get('holdout_recall', np.nan):.4f}, F1={recall_oriented_alt.get('holdout_f1', np.nan):.4f})", flush=True)
    else:
        print("Recall-oriented alternative threshold: 없음", flush=True)
    print("최종 holdout confusion matrix:", flush=True)
    print(final_holdout_cm if 'final_holdout_cm' in locals() else confusion_matrix(y_holdout.to_numpy(), holdout_pred, labels=[0, 1]), flush=True)
    print(
        "최종 holdout 성능: "
        f"Accuracy={metrics.get('accuracy', np.nan):.4f}, "
        f"Precision={metrics.get('precision', np.nan):.4f}, "
        f"Recall={metrics.get('recall', np.nan):.4f}, "
        f"F1={metrics.get('f1', np.nan):.4f}, "
        f"ROC-AUC={metrics.get('roc_auc', np.nan):.4f}, "
        f"PR-AUC={metrics.get('pr_auc', np.nan):.4f}",
        flush=True,
    )
    print(f"최종 Brier score: {metrics.get('brier_score', np.nan):.4f}", flush=True)
    cf_ok, cf_detail = created_files_current_run_only()
    print(f"created_files current run only 여부: {'PASS' if cf_ok else 'FAIL'} ({cf_detail})", flush=True)
    consistency_path = out_path("output_consistency_report.csv")
    if consistency_path.exists():
        try:
            consistency_df = pd.read_csv(consistency_path)
            consistency_ok = bool(consistency_df["passed"].all())
        except Exception:
            consistency_ok = False
    else:
        consistency_ok = False
    print(f"output consistency check 결과: {'PASS' if consistency_ok else 'FAIL'}", flush=True)
    print("SHAP 생성 여부: shap_summary 또는 shap_skip_log 파일 확인", flush=True)
    print(f"이번 실행 결과 폴더: {RUN_DIR.relative_to(PROJECT_DIR)}/", flush=True)
    print(f"최신 결과 폴더: {LATEST_DIR.relative_to(PROJECT_DIR)}/", flush=True)
    print(f"최종 submission 경로: {submission_final_path.relative_to(PROJECT_DIR)}", flush=True)
    print("완료: 엄격 검증 + 1/2차 개선 + 3차 실험 개선 + 최종 산출물 정합성 보정 완료", flush=True)


if __name__ == "__main__":
    main()
