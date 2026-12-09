# Presentation Outline & Defense Q&A Guide

## 10-Slide Presentation Structure
1. **Title Slide:** Telecom Customer Churn Prediction & Explainability System (SHAP).
2. **Business Problem:** Retaining existing subscribers costs 5–7x less than acquiring new ones; dataset churn rate is **26.54%**.
3. **Dataset & Cleaning:** IBM Telco dataset (`7,043` rows, `21` columns); fixed `11` missing `TotalCharges` records (`tenure = 0`).
4. **EDA Insights (`assets/01` & `02`):** Month-to-month contracts churn at **42.7%** vs. **2.8%** for two-year contracts.
5. **Leakage-Safe Pipeline:** Stratified 80/20 split *before* `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
6. **Imbalance & Threshold Tuning:** `class_weight="balanced"` + 5-fold CV Precision-Recall tuning yielding optimal threshold **0.576**.
7. **Model Comparison (`assets/04`):** Tuned Balanced LR achieved best **F1-Score (`0.6187`)** and **Recall (`72.46%`)** with `0.8417` ROC-AUC.
8. **Error Analysis (`assets/05`):** Captured **271 / 374** churners, cutting missed churners (`FN`) by ~38% vs. baseline.
9. **SHAP Explainability (`assets/06`):** Local & global feature attributions turning risk scores into actionable retention offers.
10. **Live Demo & Future Work:** Walkthrough of the deployed Streamlit web app.

## Key Defense Q&A
* **Why Logistic Regression over Random Forest?** Negligible ROC-AUC gap (`0.8417` vs `0.8425`), significantly higher F1 (`0.6187` vs `0.5809`) and Recall (`72.46%` vs `51.34%`), calibrated probabilities, and exact fast SHAP attributions.
* **Why did Accuracy drop from 80.55% to 76.30%?** Accuracy is misleading on imbalanced data; optimizing threshold (`0.576`) traded minor False Positives for **+62 captured churners**, maximizing business retention value.
* **How was Data Leakage prevented?** Train/test split occurred first; all scalers/encoders were fit strictly inside training folds via `Pipeline`; threshold tuning used training-set 5-fold OOF probabilities only.
