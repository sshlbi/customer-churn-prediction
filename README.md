# Customer Churn Prediction & Explainability System

**Live Interactive Web App:** https://customer-churn-prediction-hfwf9zov7nq9krfujkzjl9.streamlit.app

An end-to-end Machine Learning solution designed to predict customer attrition in the telecommunications sector and explain individual risk drivers using **SHAP (SHapley Additive exPlanations)**. Built as an individual AI Engineering Graduation Project.

## 1. Problem Definition & Objectives
Acquiring a new telecommunications customer costs significantly more than retaining an existing one. The objective of this project is to proactively identify customers at high risk of discontinuing their service (Churn = Yes) so retention teams can intervene with targeted offers.

* **Target Users:** Telecom customer retention specialists, marketing analysts, and account managers.
* **Expected Output:** Calibrated churn probability score, binary risk classification based on an F1-optimized decision threshold, and local SHAP feature attributions explaining each prediction.
* **Success Criteria:** Maximize **Recall** and **F1-Score** on the minority churn class while maintaining strong **ROC-AUC (> 0.84)** without data leakage.

## 2. Dataset & Methodology
* **Dataset:** [IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customer records, 21 attributes covering demographics, subscribed services, contract terms, and billing metrics).
* **Usage Terms:** Publicly available educational/benchmark dataset provided by IBM Sample Data Sets.
* **Data Quality & Preprocessing:**
  * Checked for duplicates (0 found) and missing values (11 blank strings in TotalCharges corresponding to new customers with tenure = 0, imputed with 0.0).
  * Performed a **stratified 80/20 train-test split** (random_state=42) *prior* to fitting any transformers (SimpleImputer, StandardScaler, OneHotEncoder) inside a scikit-learn ColumnTransformer pipeline to strictly prevent data leakage.
  * Addressed class imbalance (73.46% Stay vs. 26.54% Churn) using class-weighted optimization and 5-fold out-of-fold Precision-Recall threshold tuning.

## 3. Model Comparison & Evaluation Results
Four experiments were evaluated on the hold-out test set (n = 1,409):

| Model | Decision Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (Logistic Regression)** | 0.500 | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8420 |
| **2. Decision Tree (max_depth=6)** | 0.500 | 0.7970 | 0.6630 | 0.4786 | 0.5559 | 0.8357 |
| **3. Random Forest (n_estimators=200)** | 0.500 | 0.8034 | 0.6690 | 0.5134 | 0.5809 | **0.8425** |
| **4. Tuned Balanced LR (Selected)** | **0.576** | 0.7630 | 0.5398 | **0.7246** | **0.6187** | 0.8417 |

### Error Analysis (Selected Model on Test Set)
* **True Negatives (TN):** 804 (Correctly identified retained customers)
* **True Positives (TP):** 271 (Correctly captured churning customers)
* **False Positives (FP):** 231 (False alarms—acceptable cost for proactive retention outreach)
* **False Negatives (FN):** 103 (Missed churners—reduced by ~38% compared to the default 0.50 threshold baseline)

## 4. Repository Structure

    customer-churn-prediction/
    ├── app.py                  # Interactive Streamlit application with SHAP explainability
    ├── requirements.txt        # Reproducible Python dependencies
    ├── README.md               # Project documentation
    ├── data/
    │   └── telco_churn.csv     # Raw Telco Customer Churn dataset
    ├── src/
    │   ├── eda.py              # Exploratory Data Analysis & visualization script
    │   └── train.py            # Leakage-safe preprocessing, training, evaluation & SHAP export
    ├── models/
    │   ├── churn_pipeline.joblib
    │   ├── shap_background.joblib
    │   └── model_metadata.json
    ├── reports/                # Technical report (5-10 pages) & presentation slides
    └── assets/                 # High-resolution EDA and model evaluation plots

## 5. Setup & Run Instructions

    git clone <your-github-repo-url>
    cd customer-churn-prediction
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python src/eda.py
    python src/train.py
    streamlit run app.py

## 6. Usage Examples
1. **Single Customer Prediction:** Navigate to the first tab, enter customer demographics, subscribed services, and billing details, and click **Predict Churn Risk & Explain** to view the probability score, retention recommendation, and top 8 SHAP feature drivers.
2. **Batch CSV Scoring:** Upload a multi-row CSV file in the second tab to score customers in bulk and download churn_predictions.csv.
3. **Model & EDA Insights:** Inspect ROC curves, confusion matrices, threshold trade-offs, and global SHAP feature importance in the third tab.

## 7. Limitations & Ethical Considerations
* **Dataset Scope:** The dataset reflects historical patterns from a single telecom provider and does not include external macroeconomic factors, competitor promotions, or call-center sentiment logs.
* **Linear Decision Boundary:** While Tuned Balanced Logistic Regression achieved the highest F1-Score and transparent linear SHAP attributions, complex non-linear feature interactions may require gradient-boosted ensembles with larger datasets.
* **Decision-Support Disclaimer:** Model predictions represent statistical risk estimates rather than deterministic customer intent and should be used responsibly to guide customer support rather than penalize users.
