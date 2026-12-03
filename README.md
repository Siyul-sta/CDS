# Cardiovascular & Metabolic Risk Prediction

**CDS Big Data Analytics Competition — Top Excellence Award (최우수상, team project)**

A supervised machine learning project for predicting cardiovascular and metabolic high-risk groups from structured clinical data. The emphasis is on statistical validation, interpretable classification, threshold selection and reproducible analysis rather than model complexity alone.

## Results

Reported internal holdout metrics from the repository's June 25, 2026 run (800 observations):

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.9208 |
| PR-AUC | 0.8532 |
| Accuracy | 0.8588 |
| Precision | 0.7383 |
| Recall | 0.8043 |
| F1-score | 0.7699 |
| Brier score | 0.1013 |

Final model: **logistic regression**, with a classification threshold of **0.46**.

![ROC curve](latest_outputs/roc_curve_latest.png)

These are internal development results, not an independent external evaluation or a clinical validation. The run summary also describes holdout-based candidate comparisons; the holdout must therefore not be treated as an untouched final test set.

## Research workflow

1. Prepare tabular features and handle missing values.
2. Compare classification models and fit preprocessing within training folds.
3. Analyze out-of-fold predictions, class weighting and decision thresholds.
4. Assess discrimination, calibration, error profiles and subgroup performance.
5. Generate and validate the competition submission.

## Repository guide

| Path | Purpose |
| --- | --- |
| [src/](src/) | Modeling pipeline |
| [Technical guide (Korean)](README_high_risk_project.md) | Setup and execution |
| [Analysis report](latest_outputs/report_strict_pipeline_latest.md) | Methodology and results |
| [Aggregate metrics](latest_outputs/final_model_metrics_after_improvement_latest.csv) | Reported holdout scores |
| [Run summary](latest_outputs/run_summary.txt) | Experiment selection and run record |

## Reproduce

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
# Activate the environment for your OS.
python -m pip install numpy pandas scikit-learn matplotlib seaborn openpyxl joblib
python src/high_risk_strict_fast.py
```

Optional model and explainability experiments use XGBoost, LightGBM and SHAP. See the technical guide for input file requirements. Use only data you are authorized to access and redistribute; the presence of files in a public repository does not establish permission.

**Scope:** Academic competition research, not a medical device or clinical decision system.

[GitHub portfolio](https://github.com/Siyul-sta)
