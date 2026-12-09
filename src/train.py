import json
import joblib
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
)

# Set fixed random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 1. Load dataset and clean ID and target columns
df = pd.read_csv('data/telco_churn.csv')
df = df.drop(columns=['customerID'])
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

X = df.drop(columns=['Churn'])
y = df['Churn']

# 2. Leakage-safe stratified train/test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
cat_cols = [c for c in X.columns if c not in num_cols]

def build_preprocessor():
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    return ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

# 3. Define baseline and comparison experiments
experiments = {
    "1. Baseline (Logistic Regression)": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "2. Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE),
    "3. Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
    "4. Tuned Balanced LR (Proposed)": LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE)
}

results = []
pipelines = {}
roc_data = {}

print("=" * 80)
print("Running Model Development & Comparison Experiments...")
print("=" * 80)

for name, clf in experiments.items():
    pipe = Pipeline([
        ('preprocessor', build_preprocessor()),
        ('classifier', clf)
    ])
    pipe.fit(X_train, y_train)
    pipelines[name] = pipe

    y_prob = pipe.predict_proba(X_test)[:, 1]
    threshold = 0.50

    # Optimize decision threshold on training folds via 5-fold CV for the proposed model
    if "Proposed" in name:
        oof_probs = cross_val_predict(pipe, X_train, y_train, cv=5, method='predict_proba')[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
        f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
        best_idx = np.argmax(f1_scores)
        threshold = float(thresholds[best_idx])

    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Threshold": round(threshold, 3),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(auc, 4)
    })

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Select best model based on F1-Score
best_row = results_df.loc[results_df['F1-Score'].idxmax()]
best_model_name = best_row['Model']
best_threshold = float(best_row['Threshold'])
best_pipeline = pipelines[best_model_name]

print("\n" + "=" * 80)
print(f"Selected Best Model: {best_model_name} | Optimal Threshold = {best_threshold}")
print("=" * 80)

# 4. Error Analysis on Hold-Out Test Set
y_test_prob = best_pipeline.predict_proba(X_test)[:, 1]
y_test_pred = (y_test_prob >= best_threshold).astype(int)
cm = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm.ravel()

print("\n--- Error Analysis (Hold-Out Test Set: n = 1,409) ---")
print(f"True Negatives  (Correctly predicted Stay):  {tn}")
print(f"True Positives  (Correctly predicted Churn): {tp}")
print(f"False Positives (False Alarm - Stay predicted as Churn): {fp}")
print(f"False Negatives (Missed Churn - Churn predicted as Stay): {fn}")

# 5. Generate and Save Evaluation Figures
sns.set_theme(style="whitegrid")

# Figure 4: ROC Curve Comparison
plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Guess (AUC = 0.500)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curve Comparison Across Models', fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('assets/04_model_comparison_roc.png', dpi=300)
plt.close()

# Figure 5: Confusion Matrix & Threshold Trade-off
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Stay (0)', 'Churn (1)'],
            yticklabels=['Stay (0)', 'Churn (1)'], ax=axes[0])
axes[0].set_title(f'Confusion Matrix (Threshold = {best_threshold})', fontweight='bold')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('Actual Label')

precs, recs, thrs = precision_recall_curve(y_test, y_test_prob)
axes[1].plot(thrs, precs[:-1], label='Precision', lw=2, color='#2980b9')
axes[1].plot(thrs, recs[:-1], label='Recall', lw=2, color='#e74c3c')
axes[1].axvline(best_threshold, color='green', linestyle='--', label=f'Chosen Threshold ({best_threshold})')
axes[1].set_title('Precision-Recall Trade-off vs. Decision Threshold', fontweight='bold')
axes[1].set_xlabel('Decision Threshold')
axes[1].set_ylabel('Score')
axes[1].legend()

plt.tight_layout()
plt.savefig('assets/05_confusion_matrix_and_threshold.png', dpi=300)
plt.close()

# Figure 6: Global SHAP Feature Importance
preprocessor = best_pipeline.named_steps['preprocessor']
classifier = best_pipeline.named_steps['classifier']

X_train_trans = preprocessor.transform(X_train)
X_test_trans = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()
clean_feature_names = [f.replace('num__', '').replace('cat__', '') for f in feature_names]

if hasattr(classifier, 'coef_'):
    explainer = shap.LinearExplainer(classifier, X_train_trans)
    shap_values = explainer.shap_values(X_test_trans)
else:
    explainer = shap.TreeExplainer(classifier)
    sv = explainer.shap_values(X_test_trans[:200])
    shap_values = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)

plt.figure(figsize=(9, 6))
shap.summary_plot(shap_values, X_test_trans[:len(shap_values)],
                  feature_names=clean_feature_names, plot_type="bar", max_display=12, show=False)
plt.title('Top Factors Driving Customer Churn (SHAP Importance)', fontweight='bold')
plt.tight_layout()
plt.savefig('assets/06_feature_importance_shap.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Save model artifacts and metadata for Streamlit deployment
joblib.dump(best_pipeline, 'models/churn_pipeline.joblib')
joblib.dump(X_train_trans[:200], 'models/shap_background.joblib')

metadata = {
    "best_model_name": best_model_name,
    "optimal_threshold": best_threshold,
    "feature_names": clean_feature_names,
    "metrics": results_df.to_dict(orient='records')
}
with open('models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=4)

print("\nTraining complete. Model saved to models/churn_pipeline.joblib and 3 evaluation figures saved to assets/.")
