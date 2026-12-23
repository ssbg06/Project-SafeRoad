
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SafeRoad AI | Accident Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "severity_model.joblib"

# =========================================================
# LOAD TRAINED MODEL AND METADATA
# =========================================================

@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    saved_data = joblib.load(MODEL_PATH)

    if not isinstance(saved_data, dict) or "model" not in saved_data:
        raise ValueError("The saved file does not contain the expected model dictionary.")

    model = saved_data["model"]

    if not hasattr(model, "named_steps"):
        raise TypeError("The saved model is not a Scikit-learn Pipeline.")

    return saved_data


try:
    saved_data = load_model_bundle()
    model = saved_data["model"]

    FEATURES = saved_data["features"]
    CATEGORICAL = saved_data["categorical_features"]
    NUMERICAL = saved_data["numeric_features"]
    LABELS = saved_data["labels"]
    TEST_METRICS = saved_data["test_metrics"]

    # Extract categories from the ACTUAL fitted encoder
    preprocessor = model.named_steps["preprocessor"]
    categorical_pipeline = preprocessor.named_transformers_["categorical"]
    encoder = categorical_pipeline.named_steps["encoder"]

    if len(encoder.categories_) != len(CATEGORICAL):
        raise ValueError("Encoder categories do not match categorical features.")

    category_options = {
        feature: [str(value) for value in categories]
        for feature, categories in zip(CATEGORICAL, encoder.categories_)
    }

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0b1220;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #111c2e;
    border-right: 1px solid #26354b;
}

.hero {
    padding: 32px;
    border-radius: 20px;
    background: linear-gradient(120deg, #132b3c, #123b43, #174c48);
    border: 1px solid #285b5b;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #b9d7d4;
    font-size: 15px;
}

.section-title {
    color: #f8fafc;
    font-size: 22px;
    font-weight: 700;
    margin-top: 18px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 20px;
}

.result-card {
    padding: 28px;
    border-radius: 18px;
    background: #142437;
    border: 1px solid #31516a;
    text-align: center;
    margin: 15px 0;
}

.result-label {
    color: #a8c1d3;
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.result-value {
    font-size: 38px;
    font-weight: 800;
    margin: 10px 0;
}

div.stButton > button {
    background: linear-gradient(90deg, #0d9488, #14b8a6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 13px 25px;
    font-weight: 700;
    font-size: 16px;
    width: 100%;
}

div.stButton > button:hover {
    background: #0f766e;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #142437;
    padding: 16px;
    border-radius: 13px;
    border: 1px solid #263f55;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 25px;
    font-size: 12px;
}

hr {
    border-color: #26354b;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🚦 SafeRoad AI")
    st.caption("Road Accident Intelligence Platform")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠 **Severity Prediction**")
    st.markdown("📊 Model Insights")
    st.markdown("ℹ️ About the Project")

    st.divider()

    st.markdown("### Model Information")
    st.markdown("**Algorithm:** Random Forest")
    st.markdown("**Task:** Multi-class classification")
    st.markdown("**Dataset:** UK Road Accidents – 2016")

    st.divider()

    st.markdown("### Test Performance")

    accuracy = TEST_METRICS.get("accuracy", 0.589516)
    macro_f1 = TEST_METRICS.get("macro_f1", 0.362356)

    st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
    st.metric("Test Macro F1", f"{macro_f1:.4f}")


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🚦 SafeRoad AI</h1>
    <p>Accident Severity Intelligence & Road Safety Analytics</p>
    <p>
    Analyse accident conditions and estimate the severity category
    using a machine learning model trained on historical UK road accident data.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# INPUT FORM
# =========================================================

st.markdown(
    '<div class="section-title">🛣️ Accident Information</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">Enter the accident conditions to estimate its severity category.</div>',
    unsafe_allow_html=True
)

with st.form("severity_prediction_form"):

    st.markdown("### 🌦️ Environmental Conditions")

    col1, col2 = st.columns(2)

    with col1:
        road_type = st.selectbox(
            "Road Type",
            category_options["Road_Type"]
        )

        weather = st.selectbox(
            "Weather Conditions",
            category_options["Weather_Conditions"]
        )

        road_surface = st.selectbox(
            "Road Surface Conditions",
            category_options["Road_Surface_Conditions"]
        )

        light = st.selectbox(
            "Light Conditions",
            category_options["Light_Conditions"]
        )

    with col2:
        junction = st.selectbox(
            "Junction Detail",
            category_options["Junction_Detail"]
        )

        area = st.selectbox(
            "Urban or Rural Area",
            category_options["Urban_or_Rural_Area"]
        )

        day = st.selectbox(
            "Day of Week",
            category_options["Day_of_Week"]
        )

    st.divider()

    st.markdown("### 🚗 Accident Characteristics")

    col3, col4, col5 = st.columns(3)

    with col3:
        vehicles = st.number_input(
            "Number of Vehicles",
            min_value=1,
            max_value=50,
            value=2,
            step=1
        )

    with col4:
        speed_limit = st.number_input(
            "Speed Limit (mph)",
            min_value=10,
            max_value=100,
            value=30,
            step=10
        )

    with col5:
        hour = st.slider(
            "Hour of Accident",
            min_value=0,
            max_value=23,
            value=12,
            help="0 = midnight, 12 = noon, 23 = 11 PM."
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Analyse Accident Severity",
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

if submitted:

    input_values = {
        "Road_Type": road_type,
        "Weather_Conditions": weather,
        "Road_Surface_Conditions": road_surface,
        "Light_Conditions": light,
        "Junction_Detail": junction,
        "Urban_or_Rural_Area": area,
        "Day_of_Week": day,
        "Number_of_Vehicles": vehicles,
        "Speed_limit": speed_limit,
        "Hour": hour
    }

    input_data = pd.DataFrame(
        [[input_values[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    try:
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        classes = [str(label) for label in model.classes_]
        predicted_class = str(prediction)

        probability_data = pd.DataFrame({
            "Severity": classes,
            "Probability": probabilities,
            "Percentage": probabilities * 100
        })

        # Severity appearance
        severity = predicted_class.lower()

        if severity == "fatal":
            result_color = "#ef4444"
            result_icon = "🔴"
            result_message = "Fatal severity category"

        elif severity == "serious":
            result_color = "#f59e0b"
            result_icon = "🟠"
            result_message = "Serious severity category"

        else:
            result_color = "#22c55e"
            result_icon = "🟢"
            result_message = "Slight severity category"

        confidence = float(max(probabilities)) * 100

        st.divider()

        st.markdown(
            '<div class="section-title">📋 Prediction Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated Severity Category</div>
            <div class="result-value" style="color:{result_color}">
                {result_icon} {predicted_class}
            </div>
            <div style="color:#cbd5e1">{result_message}</div>
        </div>
        """, unsafe_allow_html=True)

        col_a, col_b = st.columns(2)

        with col_a:
            st.metric(
                "Highest Class Probability",
                f"{confidence:.2f}%"
            )

        with col_b:
            st.metric(
                "Predicted Category",
                predicted_class
            )

        st.markdown("### 📊 Class Probability Breakdown")

        fig = px.bar(
            probability_data,
            x="Severity",
            y="Percentage",
            color="Severity",
            text="Percentage",
            color_discrete_map={
                "Fatal": "#ef4444",
                "Serious": "#f59e0b",
                "Slight": "#22c55e"
            },
            title="Probability assigned to each severity class"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig.update_layout(
            paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220",
            font_color="#e2e8f0",
            yaxis_title="Probability (%)",
            xaxis_title="Severity Category",
            showlegend=False,
            yaxis_range=[0, 110]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 🔎 Input Summary")

        st.dataframe(
            input_data.T.rename(columns={0: "Selected Value"}),
            use_container_width=True
        )

        st.caption(
            "Probabilities represent model-estimated class scores, "
            "not guaranteed real-world outcomes."
        )

        st.warning(
            "Research prototype only. This result must not be used for "
            "emergency response, legal decisions or real-world safety decisions."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# =========================================================
# MODEL INSIGHTS
# =========================================================

st.divider()

with st.expander("📊 About the Model and its Performance"):

    st.markdown("### Model Evaluation")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    metric_col2.metric(
        "Macro Precision",
        f"{TEST_METRICS.get('macro_precision', 0.378456):.4f}"
    )
    metric_col3.metric(
        "Macro Recall",
        f"{TEST_METRICS.get('macro_recall', 0.473756):.4f}"
    )

    st.markdown("""
    **Classification performance on the held-out test data:**

    | Severity | Precision | Recall | F1-score |
    |---|---:|---:|---:|
    | Fatal | 0.04 | 0.41 | 0.08 |
    | Serious | 0.22 | 0.37 | 0.28 |
    | Slight | 0.87 | 0.63 | 0.73 |

    The dataset contains substantially more slight accidents than fatal
    accidents. Therefore, overall accuracy alone does not describe
    performance across all severity categories.
    """)

    st.info(
        "The model classifies the severity of an accident using its recorded "
        "conditions. It does not predict whether an accident will occur."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <hr>
    <b>PROJECT SAFEROAD</b><br>
    AI-powered Road Accident Severity Classification<br>
    Academic Research Prototype | 2016 UK Road Accident Dataset
</div>
""", unsafe_allow_html=True)
