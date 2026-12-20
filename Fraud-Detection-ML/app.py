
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
# FUTURISTIC DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #050a12;
    --panel: #0d1725;
    --panel2: #122238;
    --green: #36e6a0;
    --cyan: #40c9ff;
    --text: #f0f5ff;
    --muted: #91a2bb;
    --red: #ff657a;
}

.stApp {
    background:
        radial-gradient(ellipse at 5% 0%, rgba(15,75,70,.24), transparent 35%),
        radial-gradient(ellipse at 95% 5%, rgba(37,66,130,.22), transparent 35%),
        #050a12;
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0b1725,#07101c);
    border-right: 1px solid #20374b;
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

h1,h2,h3,h4 {
    font-family: 'Space Grotesk',sans-serif !important;
    color: var(--text) !important;
}

p,label {
    font-family: 'DM Sans',sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}


/* =====================================================
   FUTURISTIC DASHBOARD HEADER
===================================================== */

.hero {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    min-height: 360px;
    padding: 30px 38px 34px;
    border-radius: 22px;
    border: 1px solid rgba(64,201,255,.26);
    background: linear-gradient(125deg,#0b1a29 0%,#0b2532 52%,#101d38 100%);
    margin-bottom: 27px;
    box-shadow: 0 20px 60px rgba(0,0,0,.32),inset 0 1px 0 rgba(255,255,255,.06);
}

.hero:before {
    content:"";
    position:absolute;
    inset:0;
    z-index:-1;
    opacity:.22;
    background-image:
        linear-gradient(rgba(64,201,255,.18) 1px,transparent 1px),
        linear-gradient(90deg,rgba(64,201,255,.18) 1px,transparent 1px);
    background-size:34px 34px;
    mask-image:linear-gradient(90deg,black,transparent 90%);
}

.hero:after {
    content:"";
    position:absolute;
    z-index:-1;
    width:360px;
    height:360px;
    right:5%;
    top:-170px;
    border-radius:50%;
    background:radial-gradient(
        circle,
        rgba(54,230,160,.24),
        rgba(64,201,255,.10) 42%,
        transparent 70%
    );
    filter:blur(12px);
    animation:heroGlow 7s ease-in-out infinite alternate;
}

.hero-topbar {
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:16px;
    padding-bottom:20px;
    margin-bottom:28px;
    border-bottom:1px solid rgba(143,181,204,.18);
}

.hero-brand {
    display:flex;
    align-items:center;
    gap:11px;
    color:#f4f8ff;
    font:700 16px 'Space Grotesk',sans-serif;
    letter-spacing:.3px;
}

.hero-brand-mark {
    display:grid;
    place-items:center;
    width:37px;
    height:37px;
    border:1px solid rgba(54,230,160,.42);
    border-radius:11px;
    background:rgba(54,230,160,.10);
    font-size:19px;
    box-shadow:0 0 22px rgba(54,230,160,.10);
}

.hero-brand small {
    display:block;
    margin-top:2px;
    color:#8198b1;
    font:700 9px 'DM Sans',sans-serif;
    letter-spacing:1.7px;
}

.hero-system {
    display:inline-flex;
    align-items:center;
    gap:9px;
    padding:9px 13px;
    border:1px solid rgba(54,230,160,.30);
    border-radius:30px;
    color:#7af2c3;
    background:rgba(54,230,160,.07);
    font-size:9px;
    font-weight:800;
    letter-spacing:1.3px;
    white-space:nowrap;
}

.hero-content {
    position:relative;
    z-index:2;
    max-width:790px;
}

.hero-kicker {
    display:flex;
    align-items:center;
    gap:9px;
    color:#70eac0;
    font-size:10px;
    font-weight:800;
    letter-spacing:2.5px;
    text-transform:uppercase;
    margin-bottom:12px;
}

.hero-kicker:before {
    content:"";
    width:23px;
    height:1px;
    background:linear-gradient(90deg,#36e6a0,#40c9ff);
    box-shadow:0 0 10px rgba(54,230,160,.8);
}

.hero-title {
    font-family:'Space Grotesk',sans-serif;
    font-size:clamp(35px,4.4vw,54px);
    line-height:1.06;
    font-weight:800;
    letter-spacing:-2px;
    color:white;
    text-shadow:0 0 28px rgba(64,201,255,.18);
}

.hero-title span {
    color:#69edbd;
    text-shadow:0 0 22px rgba(54,230,160,.35);
}

.hero-subtitle {
    color:#a8bbcf;
    font-size:14px;
    line-height:1.8;
    margin-top:13px;
    max-width:650px;
}

.hero-stats {
    display:flex;
    flex-wrap:wrap;
    gap:10px;
    margin-top:25px;
}

.hero-stat {
    min-width:145px;
    padding:11px 15px;
    border:1px solid rgba(120,165,190,.20);
    border-radius:12px;
    background:rgba(4,14,25,.36);
}

.hero-stat strong {
    display:block;
    color:#e9f5ff;
    font:700 12px 'Space Grotesk',sans-serif;
    letter-spacing:.4px;
}

.hero-stat span {
    display:block;
    color:#8099b3;
    margin-top:4px;
    font-size:9px;
    font-weight:700;
    letter-spacing:1.1px;
    text-transform:uppercase;
}

.hero-bottom {
    display:flex;
    align-items:center;
    flex-wrap:wrap;
    gap:15px;
    margin-top:21px;
}

.status-pill {
    display:inline-flex;
    align-items:center;
    gap:9px;
    padding:8px 13px;
    background:rgba(54,230,160,.08);
    border:1px solid rgba(54,230,160,.30);
    color:#79f5c5;
    border-radius:30px;
    font-size:9px;
    font-weight:800;
    letter-spacing:1.1px;
}

.status-dot {
    width:7px;
    height:7px;
    flex:0 0 7px;
    background:var(--green);
    border-radius:50%;
    box-shadow:0 0 8px var(--green),0 0 17px rgba(54,230,160,.8);
    animation:pulse 1.8s infinite;
}

.hero-meta {
    color:#8299b2;
    font-size:9px;
    letter-spacing:1.1px;
    font-weight:700;
}

.hero-scanline {
    position:absolute;
    z-index:1;
    top:0;
    bottom:0;
    left:-35%;
    width:22%;
    pointer-events:none;
    background:linear-gradient(
        90deg,
        transparent,
        rgba(64,201,255,.08),
        transparent
    );
    transform:skewX(-18deg);
    animation:scan 8s ease-in-out infinite;
}


/* =====================================================
   ANIMATIONS
===================================================== */

@keyframes pulse {
    0%,100% {
        opacity:1;
        transform:scale(1);
    }
    50% {
        opacity:.4;
        transform:scale(.82);
    }
}

@keyframes heroGlow {
    from {
        transform:translate(-12px,0) scale(.92);
        opacity:.65;
    }
    to {
        transform:translate(12px,18px) scale(1.08);
        opacity:1;
    }
}

@keyframes scan {
    0%,35% {
        left:-35%;
        opacity:0;
    }
    48% {
        opacity:1;
    }
    72%,100% {
        left:120%;
        opacity:0;
    }
}


/* =====================================================
   SECTION HEADINGS
===================================================== */

.section-heading {
    font-family:'Space Grotesk',sans-serif;
    font-size:23px;
    font-weight:700;
    margin:12px 0 5px;
    color:#f0f5ff;
}

.section-caption {
    color:#91a2bb;
    font-size:13px;
    margin-bottom:19px;
}


/* =====================================================
   METRIC CARDS
===================================================== */

[data-testid="stMetric"] {
    background:linear-gradient(145deg,#14253a,#0d1725);
    border:1px solid #263f55;
    padding:19px 20px;
    border-radius:16px;
    transition:all .25s ease;
    box-shadow:0 7px 22px rgba(0,0,0,.16);
}

[data-testid="stMetric"]:hover {
    transform:translateY(-4px);
    border-color:var(--green);
    box-shadow:0 10px 30px rgba(54,230,160,.12);
}

[data-testid="stMetricLabel"] {
    color:#9aacc4 !important;
    font-size:13px !important;
}

[data-testid="stMetricValue"] {
    color:white !important;
    font-family:'Space Grotesk',sans-serif;
    font-weight:700;
}


/* =====================================================
   TABS
===================================================== */

.stTabs [data-baseweb="tab-list"] {
    gap:10px;
    background:#0b1625;
    padding:8px;
    border-radius:14px;
    border:1px solid #24384d;
}

.stTabs [data-baseweb="tab"] {
    height:48px;
    padding:0 20px;
    color:#9aacc4;
    border-radius:10px;
    font-weight:600;
}

.stTabs [aria-selected="true"] {
    background:#153d3b !important;
    color:#65f5bb !important;
}


/* =====================================================
   BUTTONS
===================================================== */

.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    background:linear-gradient(105deg,#1cbf88,#36e6a0);
    color:#06151a !important;
    font-weight:800;
    border:none;
    border-radius:11px;
    padding:10px 22px;
    transition:all .25s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform:translateY(-2px);
    box-shadow:0 8px 25px rgba(54,230,160,.28);
}


/* =====================================================
   INPUTS
===================================================== */

.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {
    background:#111f32 !important;
    color:#f0f5ff !important;
    border-color:#2b405a !important;
    border-radius:9px !important;
}

[data-testid="stFileUploader"] {
    background:#111f32;
    border:1px dashed #36b991;
    border-radius:15px;
    padding:12px;
}

[data-testid="stDataFrame"] {
    border:1px solid #263c54;
    border-radius:12px;
}

hr {
    border-color:#263c54;
}

div[data-testid="stAlert"] {
    border-radius:12px;
}


/* =====================================================
   PREMIUM FOOTER
===================================================== */

.footer {
    margin-top:42px;
    padding:25px 27px 20px;
    border:1px solid rgba(64,201,255,.18);
    border-radius:17px;
    background:linear-gradient(
        120deg,
        rgba(12,29,44,.94),
        rgba(10,22,38,.94)
    );
    color:#8298b0;
}

.footer-main {
    display:flex;
    align-items:center;
    justify-content:space-between;
    flex-wrap:wrap;
    gap:18px;
    padding-bottom:18px;
    border-bottom:1px solid rgba(143,181,204,.14);
}

.footer-brand {
    color:#eaf3ff;
    font:700 16px 'Space Grotesk',sans-serif;
}

.footer-brand span {
    color:#69edbd;
}

.footer-tagline {
    color:#8298b0;
    font-size:10px;
    margin-top:4px;
}

.footer-tech {
    color:#a5b8ca;
    font-size:10px;
    font-weight:700;
    letter-spacing:1px;
}

.footer-bottom {
    display:flex;
    align-items:center;
    justify-content:space-between;
    flex-wrap:wrap;
    gap:10px;
    padding-top:15px;
    font-size:10px;
    line-height:1.7;
}

.footer-disclaimer {
    color:#a2b1c3;
}

.footer-label {
    color:#68e8b8;
    font-size:9px;
    font-weight:800;
    letter-spacing:1.3px;
}


/* =====================================================
   MOBILE RESPONSIVENESS
===================================================== */

@media (max-width:640px) {

    .hero {
        padding:22px 19px 25px;
        min-height:0;
    }

    .hero-topbar {
        align-items:flex-start;
        margin-bottom:23px;
    }

    .hero-system {
        font-size:8px;
        padding:8px 10px;
    }

    .hero-title {
        letter-spacing:-1.4px;
    }

    .hero-subtitle {
        font-size:13px;
    }

    .hero-stats {
        gap:8px;
    }

    .hero-stat {
        flex:1 1 125px;
        min-width:0;
    }

    .hero-bottom {
        align-items:flex-start;
        flex-direction:column;
        gap:10px;
    }

    .footer {
        padding:20px 17px;
    }

    .footer-main,
    .footer-bottom {
        align-items:flex-start;
        flex-direction:column;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL AND METADATA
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

st.html(f"""
<div class="hero">
    <div class="hero-scanline"></div>

    <div class="hero-topbar">
        <div class="hero-brand">
            <div class="hero-brand-mark">🛡️</div>
            <div>
                FRAUDGUARD
                <small>AI RISK INTELLIGENCE</small>
            </div>
        </div>

        <div class="hero-system">
            <span class="status-dot"></span>
            SYSTEM ONLINE
        </div>
    </div>

    <div class="hero-content">

        <div class="hero-kicker">
            NEXT-GENERATION FINANCIAL SECURITY
        </div>

        <div class="hero-title">
            Intelligent Fraud <span>Detection</span>
        </div>

        <div class="hero-subtitle">
            AI-powered transaction intelligence to identify suspicious patterns,
            evaluate financial risk, and explore machine-learning performance
            through a data-driven security dashboard.
        </div>

        <div class="hero-stats">
            <div class="hero-stat">
                <strong>AI RISK ENGINE</strong>
                <span>Predictive analysis</span>
            </div>

            <div class="hero-stat">
                <strong>{len(feature_names)} FEATURES</strong>
                <span>Transaction signals</span>
            </div>

            <div class="hero-stat">
                <strong>{selected_model.upper()}</strong>
                <span>Selected ML model</span>
            </div>
        </div>

        <div class="hero-bottom">

            <div class="status-pill">
                <span class="status-dot"></span>
                MODEL READY · {selected_model.upper()}
            </div>

            <div class="hero-meta">
                SECURE ANALYTICS / HUMAN-REVIEW WORKFLOW
            </div>

        </div>

    </div>
</div>
""")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🛡️ FraudGuard")

    st.caption("AI Risk Intelligence Platform")

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("Model loaded successfully")

    st.markdown(f"**Algorithm:** {selected_model}")

    st.markdown(f"**Features:** {len(feature_names)} transaction variables")

    st.markdown(f"**Default threshold:** {threshold_default:.2%}")

    st.divider()

    st.markdown("### PLATFORM INFORMATION")

    st.caption(
        "Educational machine-learning prototype using "
        "the Kaggle Credit Card Fraud Detection dataset."
    )

    st.caption(
        "Predictions are experimental and require human review."
    )

# =========================================================
# QUICK START GUIDE
# =========================================================

with st.expander("🚀 QUICK START — HOW TO USE FRAUDGUARD", expanded=True):

    st.markdown("### Welcome to FraudGuard!")

    st.caption(
        "Follow these three simple steps to explore the fraud detection system."
    )

    guide1, guide2, guide3 = st.columns(3)

    with guide1:
        st.markdown("#### 🔍 1. Transaction Analysis")
        st.write(
            "Enter transaction features and run the AI model "
            "to estimate fraud probability."
        )

    with guide2:
        st.markdown("#### 📊 2. Model Intelligence")
        st.write(
            "Explore model accuracy, precision, recall, F1 score, "
            "and other performance metrics."
        )

    with guide3:
        st.markdown("#### 📁 3. Batch Risk Analysis")
        st.write(
            "Upload a CSV file to analyse multiple transactions "
            "and download the scored results."
        )

    st.info(
        "💡 Important: V1–V28 are anonymised dataset features. "
        "This is an educational prototype, not a real banking fraud prevention system."
    )

# =========================================================
# NAVIGATION
# =========================================================

tab1, tab2, tab3 = st.tabs([
    "🔍 Transaction Analysis",
    "📊 Model Intelligence",
    "📁 Batch Risk Analysis"
])


# =========================================================
# TAB 1 — TRANSACTION ANALYSIS
# =========================================================

with tab1:

    st.markdown(
        '<div class="section-heading">Transaction Risk Analyzer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">'
        'Analyze an individual financial transaction using the trained AI model.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "The original dataset uses anonymised PCA features V1–V28, "
        "along with transaction Time and Amount."
    )

   
    # =====================================================
    # QUICK DEMO + FULL TRANSACTION INPUT
    # =====================================================

    values = {}

    # Synthetic example values for demonstration only
    demo_values = {
        feature: 0.0 for feature in feature_names
    }

    if "Time" in demo_values:
        demo_values["Time"] = 406.0

    if "Amount" in demo_values:
        demo_values["Amount"] = 149.62

    # Initialise input values
    for feature in feature_names:
        key = f"single_{feature}"

        if key not in st.session_state:
            st.session_state[key] = (
                100.0 if feature == "Amount" else 0.0
            )

    st.markdown("### Choose your input method")

    st.caption(
        "Load a synthetic example automatically or enter "
        "your own complete dataset record below."
    )

    if st.button(
        "🧪 LOAD SAMPLE TRANSACTION",
        use_container_width=True
    ):
        for feature in feature_names:
            st.session_state[f"single_{feature}"] = float(
                demo_values[feature]
            )

        st.success(
            "Sample transaction loaded! You can now analyse it."
        )

    st.info(
        "Demo values are synthetic and are not taken from a real "
        "bank transaction."
    )

    with st.form("transaction_form"):

        st.markdown("#### FULL TRANSACTION INPUT PARAMETERS")

        cols = st.columns(3)

        for i, feature in enumerate(feature_names):

            with cols[i % 3]:

                if feature == "Time":
                    friendly_label = "Transaction Time (seconds)"
                    help_text = (
                        "Number of seconds elapsed between this transaction "
                        "and the first transaction in the dataset."
                    )

                elif feature == "Amount":
                    friendly_label = "Transaction Amount"
                    help_text = (
                        "The transaction amount in the dataset's original currency."
                    )

                else:
                    friendly_label = f"{feature} — Anonymised Signal"
                    help_text = (
                        f"{feature} is a transformed numerical feature from "
                        "the original dataset. Its underlying meaning is not disclosed."
                    )

                values[feature] = st.number_input(
                    friendly_label,
                    format="%.6f",
                    key=f"single_{feature}",
                    help=help_text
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
            "⚡ ANALYSE TRANSACTION",
            use_container_width=True
        )


    if submitted:

        sample = pd.DataFrame(
            [values],
            columns=feature_names
        )

        try:

            probability = float(
                model.predict_proba(sample)[0, 1]
            )

            st.divider()

            st.markdown("### AI ANALYSIS RESULT")

            result_col1, result_col2 = st.columns([1, 1])

            with result_col1:

                st.metric(
                    "Estimated fraud probability",
                    f"{probability:.2%}"
                )

                if probability >= threshold:

                    st.error(
                        "⚠️ ELEVATED RISK — FLAGGED FOR HUMAN REVIEW"
                    )

                else:

                    st.success(
                        "✓ BELOW THE SELECTED ALERT THRESHOLD"
                    )

                st.caption(
                    f"Alert threshold: {threshold:.0%}"
                )

            with result_col2:

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={
                            "suffix": "%",
                            "font": {"color": "#ffffff"}
                        },
                        title={
                            "text": "FRAUD PROBABILITY",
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
                                {
                                    "range": [0, threshold * 100],
                                    "color": "#173b39"
                                },
                                {
                                    "range": [threshold * 100, 100],
                                    "color": "#462c36"
                                }
                            ],
                            "threshold": {
                                "line": {
                                    "color": "#ff657a",
                                    "width": 4
                                },
                                "thickness": 0.8,
                                "value": threshold * 100
                            }
                        }
                    )
                )

                gauge.update_layout(
                    height=260,
                    margin=dict(l=25, r=25, t=50, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#ffffff"}
                )

                st.plotly_chart(
                    gauge,
                    use_container_width=True
                )

            st.warning(
                "This is a model prediction, not proof of fraud. "
                "Human review is required before any decision."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =========================================================
# TAB 2 — MODEL INTELLIGENCE
# =========================================================

with tab2:

    st.markdown(
        '<div class="section-heading">Model Intelligence Center</div>',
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
            ("Recall", "Recall", "Actual fraud cases detected"),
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

        st.markdown("### MODEL PERFORMANCE OVERVIEW")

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
                text=[
                    f"{value:.3f}"
                    for value in chart_values
                ],
                textposition="outside"
            )
        )

        performance_fig.update_layout(
            height=390,
            xaxis=dict(
                range=[0, 1.12],
                title="Performance score",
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

        with st.expander("VIEW EXACT EVALUATION METRICS"):

            st.dataframe(
                pd.DataFrame([
                    {
                        "Metric": key,
                        "Value": value
                    }
                    for key, value in test_metrics.items()
                ]),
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

        st.info(
            "Test metrics are not available in model_metadata.json."
        )


# =========================================================
# TAB 3 — BATCH RISK ANALYSIS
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


    # =====================================================
    # DOWNLOAD SAMPLE CSV TEMPLATE
    # =====================================================

    st.markdown("### 📥 SAMPLE TRANSACTION TEMPLATE")

    st.caption(
        "Download a sample CSV with all required model features. "
        "Replace the example values with your own dataset values."
    )

    sample_row = {
        feature: 0.0 for feature in feature_names
    }

    if "Time" in sample_row:
        sample_row["Time"] = 406.0

    if "Amount" in sample_row:
        sample_row["Amount"] = 149.62

    sample_template = pd.DataFrame(
        [sample_row],
        columns=feature_names
    )

    st.download_button(
        "⬇️ DOWNLOAD SAMPLE CSV TEMPLATE",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="fraudguard_sample_template.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.info(
        "This template contains synthetic example values. "
        "It includes the 30 required input features; the Class column "
        "is not required for prediction."
    )

    
    uploaded = st.file_uploader(
        "UPLOAD TRANSACTION CSV",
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
                column
                for column in feature_names
                if column not in batch.columns
            ]

            if missing:

                st.error(
                    f"Missing required columns: {', '.join(missing)}"
                )

            elif batch.empty:

                st.warning(
                    "The uploaded CSV contains no transactions."
                )

            else:

                batch_features = batch[feature_names].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                invalid_count = int(
                    batch_features.isna().sum().sum()
                )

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

                    st.markdown("### BATCH SCORING RESULTS")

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

                        st.markdown("#### RISK DISTRIBUTION")

                        risk_fig = go.Figure(
                            go.Pie(
                                labels=[
                                    "Flagged for review",
                                    "Below threshold"
                                ],
                                values=[
                                    flagged,
                                    lower_risk
                                ],
                                hole=0.68,
                                marker=dict(
                                    colors=[
                                        "#ff657a",
                                        "#36e6a0"
                                    ],
                                    line=dict(
                                        color="#101a2b",
                                        width=3
                                    )
                                ),
                                textinfo="label+percent"
                            )
                        )

                        risk_fig.update_layout(
                            height=330,
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#dce8f7"),
                            showlegend=False,
                            margin=dict(
                                l=10,
                                r=10,
                                t=20,
                                b=20
                            )
                        )

                        st.plotly_chart(
                            risk_fig,
                            use_container_width=True
                        )

                    with chart_col2:

                        st.markdown(
                            "#### FRAUD PROBABILITY DISTRIBUTION"
                        )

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
                            margin=dict(
                                l=10,
                                r=10,
                                t=35,
                                b=20
                            )
                        )

                        st.plotly_chart(
                            probability_fig,
                            use_container_width=True
                        )

                    st.divider()

                    st.markdown(
                        "### SCORED TRANSACTION RECORDS"
                    )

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
                        "⬇️ DOWNLOAD ALL SCORED TRANSACTIONS",
                        data=output.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="fraud_scored_transactions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(
                f"Batch analysis failed: {error}"
            )


# =========================================================
# FOOTER
# =========================================================

st.html("""
<div class="footer">

    <div class="footer-main">

        <div>
            <div class="footer-brand">
                🛡️ Fraud<span>Guard</span>
            </div>

            <div class="footer-tagline">
                AI Risk Intelligence · Financial Security Analytics
            </div>
        </div>

        <div class="footer-tech">
            POWERED BY PYTHON · STREAMLIT · SCIKIT-LEARN
        </div>

    </div>

    <div class="footer-bottom">

        <div>
            <span class="footer-label">EDUCATIONAL ML PROJECT</span>
            <br>
            Built for learning, experimentation, and model evaluation.
        </div>

        <div class="footer-disclaimer">
            Not intended for real banking or financial decisions.
            <br>
            All alerts require human review.
        </div>

    </div>

</div>
""")
