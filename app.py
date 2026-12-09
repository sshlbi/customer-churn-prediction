import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Telecom Customer Churn Prediction & SHAP",
    layout="wide",
)


def build_fallback_pipeline(data_path: str = "data/telco_churn.csv"):
    df = pd.read_csv(data_path)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn"])

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    shap_bg = X_train.sample(n=min(100, len(X_train)), random_state=42)
    return pipeline, shap_bg


@st.cache_resource
def load_artifacts():
    metadata = {}
    if os.path.exists("models/model_metadata.json"):
        with open("models/model_metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)

    try:
        pipeline = joblib.load("models/churn_pipeline.joblib")
        shap_bg = joblib.load("models/shap_background.joblib")
    except Exception:
        pipeline, shap_bg = build_fallback_pipeline("data/telco_churn.csv")

    return pipeline, shap_bg, metadata


pipeline, shap_bg, metadata = load_artifacts()
THRESHOLD = float(metadata.get("best_threshold", metadata.get("threshold", 0.576)))


def prepare_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    preprocessor = pipeline[:-1]
    if hasattr(preprocessor, "feature_names_in_"):
        expected_cols = list(preprocessor.feature_names_in_)
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[expected_cols]
    return df


def compute_shap_explanation(input_df: pd.DataFrame):
    preprocessor = pipeline[:-1]
    classifier = pipeline[-1]
    X_trans = preprocessor.transform(input_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    bg_trans = preprocessor.transform(shap_bg) if hasattr(shap_bg, "columns") else shap_bg
    if hasattr(bg_trans, "toarray"):
        bg_trans = bg_trans.toarray()

    try:
        raw_names = preprocessor.get_feature_names_out()
        feature_names = [name.split("__")[-1] for name in raw_names]
    except Exception:
        feature_names = [f"Feature {i}" for i in range(X_trans.shape[1])]

    try:
        explainer = shap.LinearExplainer(classifier, bg_trans)
        shap_values = explainer.shap_values(X_trans)
    except Exception:
        explainer = shap.Explainer(classifier, bg_trans)
        shap_values = explainer(X_trans).values

    if isinstance(shap_values, list):
        vals = np.array(shap_values[1])[0]
    elif shap_values.ndim == 3:
        vals = shap_values[0, :, 1]
    else:
        vals = shap_values[0]

    return pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": vals,
        "Abs SHAP": np.abs(vals),
    }).sort_values("Abs SHAP", ascending=False)


# Header
st.title("Telecom Customer Churn Prediction & Explainability (SHAP)")
st.markdown(
    f"**Selected Model:** `{metadata.get('selected_model', 'Tuned Balanced Logistic Regression')}` "
    f"| **Decision Threshold:** `{THRESHOLD:.3f}` "
    f"| **Test F1-Score:** `{metadata.get('f1_score', 0.6187):.4f}`"
)

tab1, tab2, tab3 = st.tabs([
    "Single Customer Prediction",
    "Batch CSV Scoring",
    "Model & EDA Insights",
])

#  TAB 1: SINGLE CUSTOMER 
with tab1:
    st.subheader("Enter Customer Profile & Subscription Details")
    with st.form("single_customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics**")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)

        with col2:
            st.markdown("**Subscribed Services**")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        with col3:
            st.markdown("**Contract & Billing**")
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=75.0, step=0.5)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=float(tenure * monthly_charges),
                step=10.0,
            )

        submitted = st.form_submit_button("Predict Churn Risk & Explain", use_container_width=True)

    if submitted:
        raw_input = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }])

        model_input = prepare_input(raw_input)
        prob = float(pipeline.predict_proba(model_input)[0, 1])
        is_churn = prob >= THRESHOLD

        st.divider()
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric("Churn Probability", f"{prob * 100:.1f}%", delta=f"Threshold: {THRESHOLD * 100:.1f}%")
            if is_churn:
                st.error("**High Churn Risk** — Recommend proactive retention offer (e.g., contract upgrade discount).")
            else:
                st.success("**Low Churn Risk** — Customer is likely to stay.")

        with res_col2:
            st.markdown("**Top 8 Local SHAP Feature Drivers**")
            shap_df = compute_shap_explanation(model_input).head(8).iloc[::-1]
            fig, ax = plt.subplots(figsize=(7, 3.8))
            colors = ["#d9534f" if val > 0 else "#2b7bba" for val in shap_df["SHAP Value"]]
            ax.barh(shap_df["Feature"], shap_df["SHAP Value"], color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP Impact (Red = Increases Churn Risk, Blue = Reduces Risk)")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

#  TAB 2: BATCH CSV SCORING 
with tab2:
    st.subheader("Batch Customer Churn Prediction")
    st.write("Upload a CSV file containing customer records (same schema as `telco_churn.csv`).")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(batch_df)}** customer records.")
        X_batch = prepare_input(batch_df)
        probs = pipeline.predict_proba(X_batch)[:, 1]
        preds = np.where(probs >= THRESHOLD, "Yes", "No")

        output_df = batch_df.copy()
        output_df["Churn_Probability"] = np.round(probs, 4)
        output_df["Predicted_Churn"] = preds

        high_risk_count = int((preds == "Yes").sum())
        st.info(f"Identified **{high_risk_count}** high-risk customers ({high_risk_count / len(batch_df) * 100:.1f}%).")
        st.dataframe(output_df.head(25), use_container_width=True)

        csv_bytes = output_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions (churn_predictions.csv)",
            data=csv_bytes,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )

# TAB 3: MODEL & EDA INSIGHTS 
with tab3:
    st.subheader("Exploratory Data Analysis & Model Evaluation")
    charts = [
        ("assets/01_churn_distribution.png", "1. Target Class Distribution"),
        ("assets/02_churn_by_contract_internet.png", "2. Churn Rate by Contract & Internet Service"),
        ("assets/03_numerical_distributions.png", "3. Numerical Distributions (Tenure & Monthly Charges)"),
        ("assets/04_model_comparison_roc.png", "4. ROC-AUC Model Comparison"),
        ("assets/05_confusion_matrix_and_threshold.png", "5. Confusion Matrix & Threshold Optimization"),
        ("assets/06_feature_importance_shap.png", "6. Global SHAP Feature Importance"),
    ]
    cols = st.columns(2)
    for idx, (img_path, caption) in enumerate(charts):
        if os.path.exists(img_path):
            with cols[idx % 2]:
                st.image(img_path, caption=caption, use_container_width=True)
