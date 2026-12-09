# Technical Report: Telecom Customer Churn Prediction & Explainability System

## 1. Executive Summary
Customer churn—the rate at which subscribers discontinue their service—directly impacts recurring revenue in the telecommunications industry. Acquiring a new customer costs significantly more than retaining an existing one. This project presents an end-to-end, leakage-free Machine Learning pipeline and interactive decision-support web application built to predict customer churn risk and explain individual risk drivers using **SHAP (SHapley Additive exPlanations)**.

Using the IBM Telco Customer Churn dataset ($N = 7,043$), four classification architectures were evaluated. A **Tuned Class-Balanced Logistic Regression** model with an out-of-fold F1-optimized decision threshold ($\tau = 0.576$) achieved the highest minority-class performance on the unseen hold-out test set ($n = 1,409$), delivering **Recall = 72.46%**, **F1-Score = 0.6187**, and **ROC-AUC = 0.8417**.

---

## 2. Dataset & Exploratory Data Analysis (EDA)
* **Source:** IBM Sample Data Sets — Telco Customer Churn (`7,043` customer records, `21` raw attributes).
* **Target Variable (`Churn`):** Binary indicator showing moderate class imbalance: **73.46% Retained (`No`, 5,174)** vs. **26.54% Churned (`Yes`, 1,869)**.
* **Data Cleaning:**
  * Verified zero duplicate customer IDs.
  * Identified `11` blank string entries in `TotalCharges`, all corresponding to brand-new subscribers with `tenure = 0`. Converted `TotalCharges` to numeric and imputed those `11` records with `0.0`.
* **Key EDA Findings:**
  * **Contract Type:** Month-to-month subscribers exhibit a **42.7% churn rate**, compared to **11.3%** for one-year contracts and **2.8%** for two-year contracts.
  * **Tenure:** Churn is heavily concentrated in the first 12 months of subscription (median tenure of churned customers is `10 months` vs. `38 months` for retained customers).
  * **Internet Service & Billing:** Fiber optic subscribers and customers paying via electronic check show disproportionately higher attrition rates, particularly when paired with higher monthly charges.

---

## 3. Methodology & Leakage Prevention
1. **Stratified Train-Test Split:** Partitioned into **80% Training (`5,634` rows)** and **20% Hold-out Test (`1,409` rows)** using `stratify=y` (`random_state=42`) *before* fitting any transformers.
2. **Preprocessing Pipeline (`ColumnTransformer`):**
   * **Numerical Features (`tenure`, `MonthlyCharges`, `TotalCharges`):** Median imputation (`SimpleImputer`) followed by standardization (`StandardScaler`).
   * **Categorical Features (16 attributes):** Most-frequent imputation followed by `OneHotEncoder(handle_unknown="ignore")`.
3. **Imbalance Handling & Threshold Optimization:**
   * Applied `class_weight="balanced"` and swept thresholds across 5-fold out-of-fold Precision-Recall predictions on the training set to select $\tau = 0.576$, maximizing F1-Score without touching the test set.

---

## 4. Experimental Results & Error Analysis

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline Logistic Regression** | 0.500 | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8420 |
| **2. Decision Tree (`max_depth=6`)** | 0.500 | 0.7970 | 0.6630 | 0.4786 | 0.5559 | 0.8357 |
| **3. Random Forest (`n_estimators=200`)** | 0.500 | 0.8034 | 0.6690 | 0.5134 | 0.5809 | **0.8425** |
| **4. Tuned Balanced LR (Selected)** | **0.576** | 0.7630 | 0.5398 | **0.7246** | **0.6187** | 0.8417 |

* **Confusion Matrix (Test Set, $n=1,409$):** `TN = 804`, `FP = 231`, `FN = 103`, `TP = 271` (capturing **72.46%** of actual churners vs. **55.88%** in the baseline).

---

## 5. Explainability (SHAP) & Deployment
* **Global & Local SHAP:** Using `shap.LinearExplainer`, every individual risk score is decomposed into additive feature contributions (`tenure` and `Contract_Two year` reduce risk; `Contract_Month-to-month`, `InternetService_Fiber optic`, and `PaymentMethod_Electronic check` increase risk).
* **Live Web Application:** Deployed on Streamlit Community Cloud (`app.py`) supporting real-time single-customer simulation with local SHAP plots, batch CSV scoring, and visual diagnostics.
