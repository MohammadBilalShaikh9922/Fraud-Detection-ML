from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="FraudGuard | Transaction Risk",
    page_icon="🛡️",
    layout="wide"
)

MODEL_PATH = Path("models/best_fraud_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")

st.markdown("""
<style>
.main {background: #f5f7fb;}
[data-testid="stMetric"] {
    background: white; padding: 16px; border-radius: 12px;
    border: 1px solid #e5eaf2;
}
.hero {
    padding: 24px; border-radius: 16px; color: white;
    background: linear-gradient(115deg, #101f3c, #1e4776);
    margin-bottom: 18px;
}
.small-note {color: #64748b; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🛡️ FraudGuard</h1>
  <p>Machine-learning demonstration for identifying potentially fraudulent
  credit-card transactions.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Trained model files are missing. Run `python train.py` first.")
    st.code("python train.py")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(METADATA_PATH, encoding="utf-8") as f:
    metadata = json.load(f)

st.caption(
    f"Model: {metadata.get('best_model', 'Unknown')} · "
    "Demonstration only — not a production banking decision system."
)

tab1, tab2, tab3 = st.tabs(["Transaction checker", "Model performance", "Batch analysis"])

with tab1:
    st.subheader("Check a transaction")
    feature_names = metadata["feature_names"]
    st.write("Enter the transaction feature values. The original Kaggle dataset uses "
             "anonymised PCA features V1–V28, plus Time and Amount.")
    values = {}
    cols = st.columns(3)
    for i, feature in enumerate(feature_names):
        default = 0.0
        if feature == "Amount":
            default = 100.0
        with cols[i % 3]:
            values[feature] = st.number_input(
                feature, value=float(default), format="%.6f", key=f"single_{feature}"
            )

    threshold = st.slider("Fraud alert threshold", 0.05, 0.95, 0.50, 0.01)
    if st.button("Analyse transaction", type="primary"):
        sample = pd.DataFrame([values], columns=feature_names)
        probability = float(model.predict_proba(sample)[0, 1])
        st.metric("Estimated fraud probability", f"{probability:.2%}")
        if probability >= threshold:
            st.error("High-risk alert: this transaction is flagged for review.")
        else:
            st.success("Below the selected alert threshold.")
        st.warning("This is a model prediction, not proof of fraud. Human review is required.")

with tab2:
    st.subheader("Held-out test-set performance")
    metrics = metadata.get("metrics", {}).get(metadata.get("best_model", ""), {})
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{metrics.get('precision', 0):.3f}")
        c2.metric("Recall", f"{metrics.get('recall', 0):.3f}")
        c3.metric("F1-score", f"{metrics.get('f1', 0):.3f}")
        c4.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        st.caption("Metrics were calculated on a stratified, untouched test set.")
        st.json({
            "Average Precision": metrics.get("average_precision"),
            "Confusion Matrix [ [TN, FP], [FN, TP] ]": metrics.get("confusion_matrix")
        })
    else:
        st.info("Metrics are not available in model_metadata.json.")

with tab3:
    st.subheader("Upload transactions for batch scoring")
    uploaded = st.file_uploader("Upload CSV with the same feature columns as training data",
                                type=["csv"])
    batch_threshold = st.slider("Batch alert threshold", 0.05, 0.95, 0.50, 0.01,
                                key="batch_threshold")
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [c for c in feature_names if c not in batch.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            probabilities = model.predict_proba(batch[feature_names])[:, 1]
            output = batch.copy()
            output["fraud_probability"] = probabilities
            output["risk_flag"] = np.where(probabilities >= batch_threshold, "Review", "Lower risk")
            st.dataframe(output.head(100), use_container_width=True)
            st.metric("Transactions flagged for review",
                      f"{(probabilities >= batch_threshold).sum():,}")
            st.download_button(
                "Download scored transactions",
                output.to_csv(index=False).encode("utf-8"),
                file_name="fraud_scored_transactions.csv",
                mime="text/csv"
            )

st.divider()
st.markdown(
    '<p class="small-note">Educational project. Do not use this application to '
    'approve, decline, freeze, or otherwise make consequential financial decisions.</p>',
    unsafe_allow_html=True
)
