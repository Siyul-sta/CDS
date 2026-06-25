# 심혈관·대사성 고위험군 예측 분석 보고서 - 엄격 검증 + 1차 개선 버전

## 핵심 보완 사항

이번 버전은 기존 strict 구조를 유지하면서 threshold 전략 비교, holdout 오류 분석, train/test 분포 차이 분석, test 확률 저장, submission 검증 강화를 추가하였다.

## 데이터 누수 방지 원칙

- test 데이터는 학습, 튜닝, threshold 선택에 사용하지 않았다.
- threshold 선택은 개발용 train split의 OOF 예측값으로만 수행하였다.
- holdout validation은 최종 평가와 오류 분석에만 사용하였다.
- imputer, scaler, encoder는 train fold 또는 전체 train에만 fit하고 validation/test에는 transform만 적용하였다.

## 최종 모델

- 최종 선택 모델: **LogisticRegression**
- 최종 threshold 전략: **best_f1**
- 최종 threshold: **0.46**

## Holdout validation 성능

| 지표 | 값 |
|---|---:|
| Accuracy | 0.8588 |
| Precision | 0.7383 |
| Recall | 0.8043 |
| F1-score | 0.7699 |
| ROC-AUC | 0.9208 |
| PR-AUC | 0.8532 |

## 최종 test 예측 분포

|   high_risk |   count |   rate |
|------------:|--------:|-------:|
|           0 |     628 |  0.628 |
|           1 |     372 |  0.372 |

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
