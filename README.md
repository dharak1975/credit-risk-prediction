# Credit Risk / Loan Default Prediction

Predicts the probability that a borrower will default within 2 years, using the "Give Me Some Credit" dataset (~150,000 borrowers). Built as an end-to-end classification pipeline: EDA → cleaning & feature engineering → modeling → evaluation → SHAP explainability → risk-tier scoring.

## Dataset

Download `cs-training.csv` from Kaggle: [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)
Place it in the project root before running the notebook.

- 150,000 rows, 10 features
- Target: `SeriousDlqin2yrs` (1 = defaulted within 2 years) — highly imbalanced at ~6.7% positive class

## Approach

**EDA**
- Examined default rate against payment history, credit utilization, income, and age
- Correlation heatmap to spot relationships between financial features

**Data cleaning**
- `MonthlyIncome`: ~20% missing, imputed with median
- `NumberOfDependents`: ~2.6% missing, imputed with 0
- Capped extreme outliers in `RevolvingUtilizationOfUnsecuredLines` and `DebtRatio` at the 99th percentile

**Feature engineering**
- `TotalPastDue`: combined signal from three separate delinquency-count columns
- `IncomePerDependent`: income adjusted for number of dependents

**Modeling**
- Compared Logistic Regression, Random Forest, and XGBoost
- All models class-weighted (`class_weight="balanced"` / `scale_pos_weight`) to handle the ~93/7 class imbalance

**Best model: XGBoost**
| Metric | Score |
|---|---|
| ROC-AUC | 0.839 |
| Recall (defaulters) | 0.64 |
| Precision (defaulters) | 0.25 |
| Accuracy | 0.85 |

Recall was prioritized over precision by design — for a lender, missing an actual defaulter (false negative) is costlier than flagging a false positive for manual review.

**Explainability (SHAP)**
Top predictors of default, in order:
1. `TotalPastDue` — prior delinquency history is the strongest signal
2. `RevolvingUtilizationOfUnsecuredLines` — high credit utilization strongly increases risk
3. `age` — younger borrowers show higher predicted risk

These align with standard credit risk intuition, which supports the model's reliability beyond just the metrics.

**Risk-tier scoring**
Predicted probabilities bucketed into Low / Medium / High risk tiers for practical use:

| Tier | Predicted probability | Actual default rate |
|---|---|---|
| Low | < 0.10 | 1.1% |
| Medium | 0.10 – 0.30 | 3.8% |
| High | > 0.30 | 17.7% |

Default rate increases monotonically across tiers, confirming the model ranks risk correctly.

## Tools
Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, seaborn

## Notes / Limitations
- `class_weight="balanced"` shifts predicted probabilities upward to counter class imbalance — they should be read as a relative risk ranking, not calibrated true probabilities
- ~20% missing income data was imputed; a missingness flag could be added as a further refinement
