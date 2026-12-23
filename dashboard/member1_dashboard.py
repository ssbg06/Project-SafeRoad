
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

# =====================================================
# 1. PAGE SETTINGS
# =====================================================

st.set_page_config(
    page_title="Project SafeRoad",
    page_icon="🚦",
    layout="wide"
)

BASE = Path(__file__).resolve().parent.parent

DATA = BASE / "data" / "dftRoadSafety_Accidents_2016.csv"

PRED_MODEL = BASE / "models" / "best_accident_prediction_model_v2.pkl"

SEVERITY_MODEL = (
    BASE / "member2_classification" /
    "models" / "severity_model.joblib"
)

SEVERITY_INFO = (
    BASE / "member2_classification" /
    "models" / "model_information.json"
)

KMEANS_RESULTS = (
    BASE / "member3_clustering" /
    "outputs" / "kmeans_cluster_assignments.csv"
)

DBSCAN_RESULTS = (
    BASE / "member3_clustering" /
    "outputs" / "dbscan_geographical_results.csv"
)

M1_RESULTS = (
    BASE / "member1_prediction" /
    "results" / "model_comparison_v2.csv"
)

# =====================================================
# 2. SIMPLE DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #f5f8fc;
    color: #172b4d;
}
.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}
h1, h2, h3 {
    color: #17365d;
}
[data-testid="stSidebar"] {
    background-color: #eaf1fa;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #dce5f0;
}
div.stButton > button {
    background-color: #2463a6;
    color: white;
    border-radius: 8px;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. LOAD DATA AND MODELS
# =====================================================

@st.cache_data
def load_data():
    if not DATA.exists():
        return None

    df = pd.read_csv(DATA, low_memory=False)

    df["Date"] = pd.to_datetime(
        df["Date"], dayfirst=True, errors="coerce"
    )

    for col in ["Latitude", "Longitude", "Accident_Severity"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


@st.cache_resource
def load_prediction_model():
    if PRED_MODEL.exists():
        return joblib.load(PRED_MODEL)
    return None


@st.cache_resource
def load_severity_bundle():
    if SEVERITY_MODEL.exists():
        return joblib.load(SEVERITY_MODEL)
    return None


@st.cache_data
def load_severity_info():
    if SEVERITY_INFO.exists():
        with open(SEVERITY_INFO, "r") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_csv(path):
    if path.exists():
        return pd.read_csv(path)
    return None


df = load_data()
prediction_model = load_prediction_model()
severity_bundle = load_severity_bundle()
severity_info = load_severity_info()

if df is None:
    st.error(
        "Dataset not found. Check data/"
        "dftRoadSafety_Accidents_2016.csv"
    )
    st.stop()

# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🚦 SafeRoad")
st.sidebar.caption("Road Accident Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Member 1 - Prediction",
        "Member 2 - Severity",
        "Member 3 - Clustering"
    ]
)

st.sidebar.divider()
st.sidebar.caption("UK Road Safety Dataset | 2016")

# =====================================================
# 5. OVERVIEW
# =====================================================

if page == "Overview":

    st.title("Project SafeRoad")
    st.write(
        "Understanding road accidents through "
        "Machine Learning and Data Analysis."
    )

    total = len(df)

    severity_counts = (
        df["Accident_Severity"]
        .map({1: "Fatal", 2: "Serious", 3: "Slight"})
        .value_counts()
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Accidents", f"{total:,}")
    c2.metric("Fatal Accidents", f"{severity_counts.get('Fatal', 0):,}")
    c3.metric("Recorded Locations", f"{df[['Latitude', 'Longitude']].dropna().shape[0]:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Accidents by Severity")

        severity_chart = severity_counts.rename_axis(
            "Severity"
        ).reset_index(name="Accidents")

        st.bar_chart(
            severity_chart,
            x="Severity",
            y="Accidents"
        )

    with right:
        st.subheader("Monthly Accident Trends")

        monthly = (
            df.dropna(subset=["Date"])
            .groupby(df["Date"].dt.month)
            .size()
            .reset_index(name="Accidents")
        )

        monthly.columns = ["Month", "Accidents"]

        st.line_chart(
            monthly,
            x="Month",
            y="Accidents"
        )

    st.divider()

    st.subheader("UK Accident Locations")

    map_data = df[
        ["Latitude", "Longitude"]
    ].dropna()

    # Keep the map responsive
    if len(map_data) > 10000:
        map_data = map_data.sample(
            10000, random_state=42
        )

    st.map(
        map_data.rename(
            columns={
                "Latitude": "latitude",
                "Longitude": "longitude"
            }
        ),
        zoom=5
    )

    st.caption(
        "Map displays recorded accident coordinates. "
        "Points are sampled for display."
    )

# =====================================================
# 6. MEMBER 1 - ACCIDENT PREDICTION
# =====================================================

elif page == "Member 1 - Prediction":

    st.title("Member 1 – Accident Trend Prediction")

    st.write(
        "Predict the daily number of accidents using "
        "historical accident information."
    )

    if prediction_model is None:
        st.error("Version 2 prediction model not found.")
        st.stop()

    st.subheader("Enter Prediction Information")

    col1, col2 = st.columns(2)

    with col1:
        day = st.selectbox(
            "Day of Week",
            list(range(7)),
            format_func=lambda x: [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ][x]
        )

        month = st.selectbox(
            "Month",
            list(range(1, 13))
        )

        day_of_year = st.number_input(
            "Day of Year",
            min_value=1,
            max_value=366,
            value=180
        )

        weekend = 1 if day >= 5 else 0

    with col2:
        lag1 = st.number_input(
            "Accidents on Previous Day",
            min_value=0,
            value=180
        )

        lag7 = st.number_input(
            "Accidents Seven Days Earlier",
            min_value=0,
            value=175
        )

        rolling7 = st.number_input(
            "Previous 7-Day Average",
            min_value=0.0,
            value=170.0
        )

        rolling30 = st.number_input(
            "Previous 30-Day Average",
            min_value=0.0,
            value=165.0
        )

    if st.button("Predict Daily Accidents"):

        input_data = pd.DataFrame({
            "DayOfWeek": [day],
            "Month": [month],
            "DayOfYear": [day_of_year],
            "IsWeekend": [weekend],
            "Lag_1": [lag1],
            "Lag_7": [lag7],
            "Rolling_7": [rolling7],
            "Rolling_30": [rolling30]
        })

        try:
            result = prediction_model.predict(input_data)[0]

            st.success(
                f"Predicted Daily Accidents: {max(0, round(result))}"
            )

            st.caption(
                "This is a model estimate based on the "
                "input values, not a verified future count."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    st.divider()

    st.subheader("Version 2 Model Comparison")

    results = load_csv(M1_RESULTS)

    if results is not None:
        st.dataframe(results, use_container_width=True)

        st.bar_chart(
            results,
            x="Model",
            y="RMSE"
        )
    else:
        st.info("Model comparison results are unavailable.")

# =====================================================
# 7. MEMBER 2 - SEVERITY CLASSIFICATION
# =====================================================

elif page == "Member 2 - Severity":

    st.title("Member 2 – Accident Severity Classification")

    st.write(
        "Estimate the recorded accident severity category "
        "from the accident conditions entered below."
    )

    if severity_bundle is None:
        st.error("Severity classification model not found.")
        st.stop()

    model = severity_bundle["model"]
    features = severity_bundle["features"]
    categorical = severity_bundle["categorical_features"]

    preprocessor = model.named_steps["preprocessor"]

    encoder = (
        preprocessor.named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    options = {
        feature: [str(v) for v in values]
        for feature, values in zip(
            categorical, encoder.categories_
        )
    }

    with st.form("severity_form"):

        st.subheader("Road and Weather Conditions")

        a, b = st.columns(2)

        with a:
            road = st.selectbox(
                "Road Type", options["Road_Type"]
            )

            weather = st.selectbox(
                "Weather Conditions",
                options["Weather_Conditions"]
            )

            surface = st.selectbox(
                "Road Surface",
                options["Road_Surface_Conditions"]
            )

            light = st.selectbox(
                "Light Conditions",
                options["Light_Conditions"]
            )

            junction = st.selectbox(
                "Junction Detail",
                options["Junction_Detail"]
            )

        with b:
            area = st.selectbox(
                "Urban or Rural Area",
                options["Urban_or_Rural_Area"]
            )

            day = st.selectbox(
                "Day of Week",
                options["Day_of_Week"]
            )

            vehicles = st.number_input(
                "Number of Vehicles",
                min_value=1,
                max_value=50,
                value=2
            )

            speed = st.number_input(
                "Speed Limit (mph)",
                min_value=10,
                max_value=100,
                value=30
            )

            hour = st.slider(
                "Accident Hour",
                min_value=0,
                max_value=23,
                value=12
            )

        submitted = st.form_submit_button(
            "Classify Accident Severity"
        )

    if submitted:

        values = {
            "Road_Type": road,
            "Weather_Conditions": weather,
            "Road_Surface_Conditions": surface,
            "Light_Conditions": light,
            "Junction_Detail": junction,
            "Urban_or_Rural_Area": area,
            "Day_of_Week": day,
            "Number_of_Vehicles": vehicles,
            "Speed_limit": speed,
            "Hour": hour
        }

        input_df = pd.DataFrame(
            [[values[f] for f in features]],
            columns=features
        )

        try:
            result = model.predict(input_df)[0]

            st.success(
                f"Estimated Severity Category: {result}"
            )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]

                probability_df = pd.DataFrame({
                    "Severity": model.classes_,
                    "Probability (%)": probabilities * 100
                })

                st.subheader("Class Probabilities")

                st.bar_chart(
                    probability_df,
                    x="Severity",
                    y="Probability (%)"
                )

            st.warning(
                "Research prototype only. This classification "
                "is not a real-world safety or emergency decision."
            )

        except Exception as e:
            st.error(f"Classification error: {e}")

    st.divider()

    st.subheader("Classification Model Performance")

    metrics = severity_info.get("test_metrics", {})

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Accuracy",
        f"{metrics.get('accuracy', 0) * 100:.2f}%"
    )

    m2.metric(
        "Macro Precision",
        f"{metrics.get('macro_precision', 0):.3f}"
    )

    m3.metric(
        "Macro F1",
        f"{metrics.get('macro_f1', 0):.3f}"
    )

    st.caption(
        "These are the saved model's held-out test metrics."
    )

# =====================================================
# 8. MEMBER 3 - ACCIDENT CLUSTERING
# =====================================================

elif page == "Member 3 - Clustering":

    st.title("Member 3 – Accident Pattern Clustering")

    st.write(
        "Explore accident groups and geographical clusters "
        "identified using clustering algorithms."
    )

    st.subheader("K-Means Clustering")

    kmeans = load_csv(KMEANS_RESULTS)

    if kmeans is not None and "Cluster" in kmeans.columns:

        cluster_counts = (
            kmeans["Cluster"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Accidents")
        )

        st.bar_chart(
            cluster_counts,
            x="Cluster",
            y="Accidents"
        )

        st.write("Cluster summary")
        st.dataframe(
            cluster_counts,
            use_container_width=True
        )

    else:
        st.info("K-Means cluster results are unavailable.")

    st.divider()

    st.subheader("Geographical DBSCAN Clusters")

    dbscan = load_csv(DBSCAN_RESULTS)

    if dbscan is not None:

        dbscan = dbscan.dropna(
            subset=["Latitude", "Longitude"]
        )

        cluster_options = sorted(
            dbscan["DBSCAN_Cluster"].unique()
        )

        selected_cluster = st.selectbox(
            "Select geographical cluster",
            ["All"] + [str(x) for x in cluster_options]
        )

        if selected_cluster != "All":
            dbscan = dbscan[
                dbscan["DBSCAN_Cluster"].astype(str)
                == selected_cluster
            ]

        st.metric(
            "Locations displayed",
            f"{len(dbscan):,}"
        )

        map_data = dbscan[
            ["Latitude", "Longitude"]
        ].copy()

        if len(map_data) > 10000:
            map_data = map_data.sample(
                10000, random_state=42
            )

        st.map(
            map_data.rename(
                columns={
                    "Latitude": "latitude",
                    "Longitude": "longitude"
                }
            ),
            zoom=8
        )

        st.caption(
            "DBSCAN groups nearby recorded coordinates. "
            "Cluster -1 represents noise points."
        )

    else:
        st.info("Geographical DBSCAN results are unavailable.")

    st.divider()

    st.info(
        "K-Means groups accidents based on road and environmental "
        "features. DBSCAN identifies geographical groups using "
        "nearby accident coordinates. Clusters show patterns, "
        "not necessarily accident risk rates."
    )

# =====================================================
# 9. FOOTER
# =====================================================

st.divider()

st.caption(
    "PROJECT SAFEROAD | UK ROAD SAFETY DATA 2016 | "
    "Machine Learning Research Project"
)
