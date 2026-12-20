
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FraudGuard | AI Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_fraud_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


# =========================================================
# PREMIUM DARK UI
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #080d18;
    --panel: #101a2b;
    --panel2: #142238;
    --green: #36e6a0;
    --cyan: #40c9ff;
    --text: #f0f5ff;
    --muted: #91a2bb;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #102c35 0%, transparent 35%),
        radial-gradient(ellipse at 95% 10%, #172447 0%, transparent 35%),
        var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0b1423;
    border-right: 1px solid #23344a;
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
}

p, label, span {
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 32px;
    border-radius: 22px;
    border: 1px solid #29465b;
    background: linear-gradient(120deg, #102b35, #12203a 60%, #17213b);
    margin-bottom: 25px;
    box-shadow: 0 15px 45px rgba(0,0,0,.24);
}

.hero:after {
    content: "";
    position: absolute;
    width: 240px;
    height: 240px;
    border-radius: 50%;
    background: rgba(54,230,160,.10);
    filter: blur(55px);
    right: 8%;
    top: -100px;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(30px, 4vw, 46px);
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 0;
    color: #ffffff;
}

.hero-subtitle {
    color: #a8bbcf;
    font-size: 15px;
    margin-top: 8px;
    max-width: 650px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 8px 13px;
    margin-top: 18px;
    background: rgba(54,230,160,.10);
    border: 1px solid rgba(54,230,160,.35);
    color: #65f5bb;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}

.status-dot {
    width: 8px;
    height: 8px;
    background: #36e6a0;
    border-radius: 50%;
    box-shadow: 0 0 12px #36e6a0;
    animation: pulse 1.8s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: .35; }
}

.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 22px;
    font-weight: 700;
    margin: 12px 0 5px 0;
    color: #f0f5ff;
}

.section-caption {
    color: #91a2bb;
    font-size: 13px;
    margin-bottom: 18px;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142238, #101a2b);
    border: 1px solid #263c54;
    padding: 19px 20px;
    border-radius: 16px;
    transition: all .25s ease;
    box-shadow: 0 7px 20px rgba(0,0,0,.12);
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #36e6a0;
    box-shadow: 0 10px 28px rgba(54,230,160,.10);
}

[data-testid="stMetricLabel"] {
    color: #9aacc4 !important;
    font-size: 13px !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: #0d1727;
    padding: 8px;
    border-radius: 14px;
    border: 1px solid #24364e;
}

.stTabs [data-baseweb="tab"] {
    height: 48px;
    padding: 0 20px;
    color: #9aacc4;
    border-radius: 10px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: #183d3b !important;
    color: #65f5bb !important;
}

.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(100deg, #1cbf88, #36e6a0);
    color: #06151a !important;
    font-weight: 800;
    border: none;
    border-radius: 11px;
    padding: 10px 22px;
    transition: all .25s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(54,230,160,.25);
}

.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {
    background: #111f32 !important;
    color: #f0f5ff !important;
    border-color: #2b405a !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploader"] {
    background: #111f32;
    border: 1px dashed #36b991;
    border-radius: 15px;
    padding: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263c54;
    border-radius: 12px;
}

hr {
    border-color: #263c54;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #75869e;
    font-size: 12px;
    padding: 22px 5px 5px;
    border-top: 1px solid #23344a;
    margin-top: 35px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================

if not MODEL_PATH.is_file():
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.stop()

if not METADATA_PATH.is_file():
    st.error(f"Model metadata not found: {METADATA_PATH}")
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


feature_names = metadata["features"]
selected_model = metadata.get("selected_model", "Unknown")
threshold_default = float(metadata.get("threshold", 0.50))
test_metrics = metadata.get("test_metrics", {})


# =========================================================
# HERO HEADER
# =========================================================

st.markdown("""
<div class="hero">

    <div class="hero-title">🛡️ FraudGuard</div>

    <div class="hero-subtitle">
        AI-powered financial transaction intelligence.
        Detect suspicious patterns, evaluate transaction risk,
        and explore machine-learning performance.
    </div>

    <div class="status-pill">
        <span class="status-dot"></span>
        MODEL ONLINE · RANDOM FOREST
    </div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🛡️ FraudGuard")

    st.caption("AI Risk Intelligence Platform")

    st.divider()

    st.markdown("### System status")

    st.success("Model loaded successfully")

    st.markdown(f"**Algorithm:** {selected_model}")

    st.markdown("**Features:** 30 transaction variables")

    st.markdown(f"**Default threshold:** {threshold_default:.2%}")

    st.divider()

    st.markdown("### About")

    st.caption(
        "Educational machine-learning prototype using "
        "the Kaggle Credit Card Fraud Detection dataset."
    )

    st.caption(
        "Predictions are experimental and require human review."
    )


# =========================================================
# MAIN NAVIGATION
# =========================================================

tab1, tab2, tab3 = st.tabs([
    "🔍 Transaction Analysis",
    "📊 Model Intelligence",
    "📁 Batch Risk Analysis"
])


# =========================================================
# TAB 1: TRANSACTION CHECKER
# =========================================================

with tab1:

    st.markdown(
        '<div class="section-heading">Transaction Risk Analyzer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">'
        'Enter transaction details to estimate its fraud probability.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "The original dataset uses anonymised PCA features V1–V28, "
        "along with transaction Time and Amount."
    )

    values = {}

    with st.form("transaction_form"):

        st.markdown("#### Transaction features")

        cols = st.columns(3)

        for i, feature in enumerate(feature_names):

            default = 100.0 if feature == "Amount" else 0.0

            with cols[i % 3]:

                values[feature] = st.number_input(
                    feature,
                    value=float(default),
                    format="%.6f",
                    key=f"single_{feature}"
                )

        st.divider()

        threshold = st.slider(
            "Fraud alert threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(np.clip(threshold_default, 0.05, 0.95)),
            step=0.01,
            help="Transactions at or above this probability are flagged for review."
        )

        submitted = st.form_submit_button(
            "⚡ Analyse Transaction",
            use_container_width=True
        )

    if submitted:

        sample = pd.DataFrame(
            [values],
            columns=feature_names
        )

        try:

            probability = float(model.predict_proba(sample)[0, 1])

            st.divider()

            st.markdown("### Analysis result")

            result_col1, result_col2 = st.columns([1, 1])

            with result_col1:

                st.metric(
                    "Estimated fraud probability",
                    f"{probability:.2%}"
                )

                if probability >= threshold:

                    st.error(
                        "⚠️ Elevated risk — flagged for human review."
                    )

                else:

                    st.success(
                        "✓ Below the selected alert threshold."
                    )

                st.caption(
                    f"Alert threshold: {threshold:.0%}"
                )

            with result_col2:

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%", "font": {"color": "#ffffff"}},
                        title={
                            "text": "Fraud probability",
                            "font": {"color": "#a8bbcf"}
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100],
                                "ticksuffix": "%",
                                "tickcolor": "#a8bbcf"
                            },
                            "bar": {"color": "#36e6a0"},
                            "bgcolor": "#142238",
                            "bordercolor": "#2b405a",
                            "steps": [
                                {"range": [0, threshold * 100],
                                 "color": "#173b39"},
                                {"range": [threshold * 100, 100],
                                 "color": "#462c36"}
                            ],
                            "threshold": {
                                "line": {"color": "#ff657a", "width": 4},
                                "thickness": 0.8,
                                "value": threshold * 100
                            }
                        }
                    )
                )

                gauge.update_layout(
                    height=250,
                    margin=dict(l=25, r=25, t=50, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#ffffff"}
                )

                st.plotly_chart(gauge, use_container_width=True)

            st.warning(
                "This is a model prediction, not proof of fraud. "
                "Human review is required before any decision."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =========================================================
# TAB 2: MODEL PERFORMANCE
# =========================================================

with tab2:

    st.markdown(
        '<div class="section-heading">Model Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">'
        'Performance evaluation using the stratified held-out test set.'
        '</div>',
        unsafe_allow_html=True
    )

    if test_metrics:

        metric_definitions = [
            ("Accuracy", "Accuracy", "Overall prediction correctness"),
            ("Precision", "Precision", "Correctness of fraud alerts"),
            ("Recall", "Recall", "Fraud cases successfully detected"),
            ("F1 Score", "F1 Score", "Balance of precision and recall"),
            ("ROC-AUC", "ROC-AUC", "Class separation capability"),
            ("Average Precision", "Average Precision", "Precision-recall performance")
        ]

        for row in range(2):

            cols = st.columns(3)

            for col_index in range(3):

                name, key, description = metric_definitions[
                    row * 3 + col_index
                ]

                value = float(test_metrics.get(key, 0))

                with cols[col_index]:

                    st.metric(
                        name,
                        f"{value:.3f}"
                    )

                    st.caption(description)

        st.divider()

        st.markdown("### Performance overview")

        chart_names = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "Average Precision"
        ]

        chart_values = [
            float(test_metrics.get(name, 0))
            for name in chart_names
        ]

        performance_fig = go.Figure()

        performance_fig.add_trace(
            go.Bar(
                x=chart_values,
                y=chart_names,
                orientation="h",
                marker=dict(
                    color=chart_values,
                    colorscale=[
                        [0, "#168f91"],
                        [1, "#36e6a0"]
                    ],
                    line=dict(width=0)
                ),
                text=[f"{v:.3f}" for v in chart_values],
                textposition="outside"
            )
        )

        performance_fig.update_layout(
            height=390,
            xaxis=dict(
                range=[0, 1.12],
                title="Score",
                gridcolor="#263c54"
            ),
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#dce8f7"),
            margin=dict(l=20, r=45, t=20, b=35)
        )

        st.plotly_chart(
            performance_fig,
            use_container_width=True
        )

        with st.expander("View exact evaluation metrics"):

            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Metric": key,
                            "Value": value
                        }
                        for key, value in test_metrics.items()
                    ]
                ),
                use_container_width=True,
                hide_index=True
            )

        st.info(
            "Recall of approximately 69.47% means the model detected "
            "about 69.47% of actual fraud cases at the selected "
            "classification threshold. These test results do not "
            "guarantee future performance."
        )

    else:

        st.info("Test metrics are not available in model_metadata.json.")


# =========================================================
# TAB 3: BATCH ANALYSIS
# =========================================================

with tab3:

    st.markdown(
        '<div class="section-heading">Batch Risk Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">'
        'Upload a transaction dataset to score multiple records together.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="CSV must contain Time, V1–V28, and Amount."
    )

    batch_threshold = st.slider(
        "Batch fraud alert threshold",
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

                batch_features = batch[feature_names].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                invalid_count = int(batch_features.isna().sum().sum())

                if invalid_count:

                    st.error(
                        f"The feature columns contain {invalid_count:,} "
                        "missing or non-numeric values. Please clean "
                        "the CSV and upload it again."
                    )

                else:

                    probabilities = model.predict_proba(
                        batch_features
                    )[:, 1]

                    output = batch.copy()

                    output["fraud_probability"] = probabilities

                    output["risk_flag"] = np.where(
                        probabilities >= batch_threshold,
                        "Review",
                        "Lower risk"
                    )

                    total = len(output)

                    flagged = int(
                        (probabilities >= batch_threshold).sum()
                    )

                    lower_risk = total - flagged

                    st.divider()

                    st.markdown("### Batch scoring results")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Total transactions",
                        f"{total:,}"
                    )

                    c2.metric(
                        "Flagged for review",
                        f"{flagged:,}",
                        delta=f"{flagged / total:.2%} of batch"
                    )

                    c3.metric(
                        "Below threshold",
                        f"{lower_risk:,}"
                    )

                    st.divider()

                    chart_col1, chart_col2 = st.columns(2)

                    with chart_col1:

                        st.markdown("#### Risk distribution")

                        risk_fig = go.Figure(
                            go.Pie(
                                labels=["Flagged for review", "Below threshold"],
                                values=[flagged, lower_risk],
                                hole=0.68,
                                marker=dict(
                                    colors=["#ff657a", "#36e6a0"],
                                    line=dict(color="#101a2b", width=3)
                                ),
                                textinfo="label+percent"
                            )
                        )

                        risk_fig.update_layout(
                            height=330,
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#dce8f7"),
                            showlegend=False,
                            margin=dict(l=10, r=10, t=20, b=20)
                        )

                        st.plotly_chart(
                            risk_fig,
                            use_container_width=True
                        )

                    with chart_col2:

                        st.markdown("#### Fraud probability distribution")

                        probability_fig = px.histogram(
                            x=probabilities,
                            nbins=30,
                            labels={
                                "x": "Fraud probability",
                                "count": "Transactions"
                            }
                        )

                        probability_fig.update_traces(
                            marker_color="#36e6a0",
                            marker_line_color="#102b35",
                            marker_line_width=1
                        )

                        probability_fig.add_vline(
                            x=batch_threshold,
                            line_dash="dash",
                            line_color="#ff657a",
                            annotation_text="Alert threshold",
                            annotation_position="top"
                        )

                        probability_fig.update_layout(
                            height=330,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#dce8f7"),
                            xaxis=dict(gridcolor="#263c54"),
                            yaxis=dict(gridcolor="#263c54"),
                            margin=dict(l=10, r=10, t=35, b=20)
                        )

                        st.plotly_chart(
                            probability_fig,
                            use_container_width=True
                        )

                    st.divider()

                    st.markdown("### Scored transaction records")

                    filter_option = st.selectbox(
                        "Filter transactions",
                        [
                            "All transactions",
                            "Flagged for review",
                            "Below threshold"
                        ]
                    )

                    if filter_option == "Flagged for review":

                        displayed = output[
                            output["risk_flag"] == "Review"
                        ]

                    elif filter_option == "Below threshold":

                        displayed = output[
                            output["risk_flag"] == "Lower risk"
                        ]

                    else:

                        displayed = output

                    st.caption(
                        f"Showing {min(len(displayed), 500):,} "
                        f"of {len(displayed):,} matching records."
                    )

                    st.dataframe(
                        displayed.head(500),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "⬇️ Download all scored transactions",
                        data=output.to_csv(index=False).encode("utf-8"),
                        file_name="fraud_scored_transactions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(f"Batch analysis failed: {error}")


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    🛡️ <b>FraudGuard</b> · AI Risk Intelligence<br><br>
    Educational machine-learning project.
    Not intended for real banking or emergency financial decisions.
    Human review is required.
</div>
""", unsafe_allow_html=True)
