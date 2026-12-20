
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FraudGuard | Transaction Risk",
    page_icon="🛡️",
    layout="wide"
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_fraud_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
.main {
    background: #f5f7fb;
}

[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #e5eaf2;
}

.hero {
    padding: 24px;
    border-radius: 16px;
    color: white;
    background: linear-gradient(115deg, #101f3c, #1e4776);
    margin-bottom: 18px;
}

.small-note {
    color: #64748b;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🛡️ FraudGuard</h1>
    <p>
        Machine-learning demonstration for identifying potentially
        fraudulent credit-card transactions.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# LOAD TRAINED MODEL AND METADATA
# =========================================================

if not MODEL_PATH.is_file():
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.info("Check that best_fraud_model.joblib exists in the models folder.")
    st.stop()

if not METADATA_PATH.is_file():
    st.error(f"Model metadata not found: {METADATA_PATH}")
    st.info("Check that model_metadata.json exists in the models folder.")
    st.stop()


@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


@st.cache_data
def load_metadata(metadata_path):
    with open(metadata_path, encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model(str(MODEL_PATH))
    metadata = load_metadata(str(METADATA_PATH))
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# =========================================================
# READ METADATA USING THE ACTUAL TRAINING FORMAT
# =========================================================

feature_names = metadata["features"]
selected_model = metadata.get("selected_model", "Unknown")
threshold_default = float(metadata.get("threshold", 0.50))

test_metrics = metadata.get("test_metrics", {})

st.caption(
    f"Model: {selected_model} · "
    "Demonstration only — not a production banking decision system."
)


# =========================================================
# DASHBOARD TABS
# =========================================================

tab1, tab2, tab3 = st.tabs([
    "Transaction checker",
    "Model performance",
    "Batch analysis"
])


# =========================================================
# TAB 1: SINGLE TRANSACTION CHECKER
# =========================================================

with tab1:

    st.subheader("Check a transaction")

    st.write(
        "Enter the transaction feature values. The original Kaggle "
        "dataset uses anonymised PCA features V1–V28, plus Time and Amount."
    )

    values = {}

    cols = st.columns(3)

    for i, feature in enumerate(feature_names):

        default = 0.0

        if feature == "Amount":
            default = 100.0

        with cols[i % 3]:

            values[feature] = st.number_input(
                feature,
                value=float(default),
                format="%.6f",
                key=f"single_{feature}"
            )

    threshold = st.slider(
        "Fraud alert threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(np.clip(threshold_default, 0.05, 0.95)),
        step=0.01
    )

    if st.button("Analyse transaction", type="primary"):

        sample = pd.DataFrame(
            [values],
            columns=feature_names
        )

        try:

            probability = float(
                model.predict_proba(sample)[0, 1]
            )

            st.metric(
                "Estimated fraud probability",
                f"{probability:.2%}"
            )

            if probability >= threshold:

                st.error(
                    "High-risk alert: this transaction is flagged for review."
                )

            else:

                st.success(
                    "Below the selected alert threshold."
                )

            st.warning(
                "This is a model prediction, not proof of fraud. "
                "Human review is required."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =========================================================
# TAB 2: MODEL PERFORMANCE
# =========================================================

with tab2:

    st.subheader("Held-out test-set performance")

    if test_metrics:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{test_metrics.get('Accuracy', 0):.3f}"
        )

        c2.metric(
            "Precision",
            f"{test_metrics.get('Precision', 0):.3f}"
        )

        c3.metric(
            "Recall",
            f"{test_metrics.get('Recall', 0):.3f}"
        )

        c4.metric(
            "F1-score",
            f"{test_metrics.get('F1 Score', 0):.3f}"
        )

        c5, c6 = st.columns(2)

        c5.metric(
            "ROC-AUC",
            f"{test_metrics.get('ROC-AUC', 0):.3f}"
        )

        c6.metric(
            "Average Precision",
            f"{test_metrics.get('Average Precision', 0):.3f}"
        )

        st.caption(
            "Metrics were calculated on a stratified, held-out test set."
        )

        st.write("### Model evaluation details")

        st.json(test_metrics)

    else:

        st.info(
            "Test metrics are not available in model_metadata.json."
        )


# =========================================================
# TAB 3: BATCH TRANSACTION ANALYSIS
# =========================================================

with tab3:

    st.subheader("Upload transactions for batch scoring")

    uploaded = st.file_uploader(
        "Upload CSV with the same feature columns as training data",
        type=["csv"]
    )

    batch_threshold = st.slider(
        "Batch alert threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(np.clip(threshold_default, 0.05, 0.95)),
        step=0.01,
        key="batch_threshold"
    )

    if uploaded is not None:

        try:

            batch = pd.read_csv(uploaded)

            missing = [
                column for column in feature_names
                if column not in batch.columns
            ]

            if missing:

                st.error(
                    f"Missing required columns: {', '.join(missing)}"
                )

            elif batch.empty:

                st.warning("The uploaded CSV contains no transactions.")

            else:

                probabilities = model.predict_proba(
                    batch[feature_names]
                )[:, 1]

                output = batch.copy()

                output["fraud_probability"] = probabilities

                output["risk_flag"] = np.where(
                    probabilities >= batch_threshold,
                    "Review",
                    "Lower risk"
                )

                st.write("### Scored transactions")

                st.dataframe(
                    output.head(100),
                    use_container_width=True
                )

                flagged = int(
                    (probabilities >= batch_threshold).sum()
                )

                total = len(probabilities)

                c1, c2, c3 = st.columns(3)

                c1.metric("Total transactions", f"{total:,}")

                c2.metric("Flagged for review", f"{flagged:,}")

                c3.metric(
                    "Flagged percentage",
                    f"{(flagged / total) * 100:.2f}%"
                )

                st.download_button(
                    "Download scored transactions",
                    output.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_scored_transactions.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(f"Batch analysis failed: {error}")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    '<p class="small-note">Educational project. Do not use this '
    'application to approve, decline, freeze, or otherwise make '
    'consequential financial decisions.</p>',
    unsafe_allow_html=True
)
