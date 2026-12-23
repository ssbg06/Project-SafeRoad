
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# ==========================================
# PROJECT SAFEROAD - INTEGRATED DASHBOARD
# ==========================================

st.set_page_config(
    page_title="SafeRoad Dashboard",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "dftRoadSafety_Accidents_2016.csv"

M1_V1 = ROOT / "member1_prediction" / "results" / "model_comparison.csv"
M1_V2 = ROOT / "member1_prediction" / "results" / "model_comparison_v2.csv"
M1_MODEL = ROOT / "models" / "best_accident_prediction_model_v2.pkl"

M2_MODEL = ROOT / "member2_classification" / "models" / "severity_model.joblib"
M2_METRICS = ROOT / "member2_classification" / "outputs" / "final_model_metrics.csv"

M3_KMEANS = ROOT / "member3_clustering" / "outputs" / "kmeans_cluster_assignments.csv"
M3_PROFILES = ROOT / "member3_clustering" / "outputs" / "cluster_profiles.csv"
M3_DBSCAN = ROOT / "member3_clustering" / "outputs" / "dbscan_geographical_results.csv"


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #07111f;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #101d30;
}

.block-container {
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(120deg, #123b50, #14243e);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #28516b;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #43e6c4;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: #14243e;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #28516b;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

@st.cache_data
def load_csv(path):
    return pd.read_csv(path, low_memory=False)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def check_file(path):
    if not path.exists():
        st.error(f"File not found: {path}")
        st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛡️ SAFEROAD")
st.sidebar.caption("AI ROAD SAFETY ANALYTICS")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Member 1 - Prediction",
        "Member 2 - Classification",
        "Member 3 - Clustering",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.info("UK Road Safety Accident Dataset - 2016")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🛡️ Project SafeRoad</h1>
    <p>AI-Powered Road Safety Intelligence Dashboard</p>
    <p>Predicting accidents | Classifying severity | Discovering patterns</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title("Project Overview")

    st.write(
        "Project SafeRoad uses Machine Learning techniques "
        "to analyse historical road accident data."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", "136,621")
    c2.metric("ML Modules", "3")
    c3.metric("Severity Accuracy", "58.95%")
    c4.metric("DBSCAN Clusters", "1,274")

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📈 Member 1")
        st.write("Accident Trend Prediction")
        st.write("Predicts daily accident counts using regression models.")

    with col2:
        st.subheader("🚦 Member 2")
        st.write("Accident Severity Classification")
        st.write("Classifies accidents as Fatal, Serious or Slight.")

    with col3:
        st.subheader("🗺️ Member 3")
        st.write("Accident Pattern Clustering")
        st.write("Finds similar accident conditions and geographical clusters.")

    st.divider()

    st.subheader("Project Workflow")

    st.write("""
    1. Accident dataset collection
    2. Data preprocessing
    3. Feature engineering
    4. Machine Learning model development
    5. Model evaluation
    6. Integrated dashboard visualization
    """)

    st.warning(
        "The project uses historical UK accident data from 2016. "
        "Model predictions are estimates, and clusters do not prove causation."
    )


# ==========================================
# MEMBER 1 - ACCIDENT PREDICTION
# ==========================================

elif page == "Member 1 - Prediction":

    st.title("📈 Accident Trend Prediction")

    check_file(M1_V1)
    check_file(M1_V2)

    v1 = load_csv(M1_V1)
    v2 = load_csv(M1_V2)

    tab1, tab2, tab3 = st.tabs([
        "Model Comparison",
        "Version Comparison",
        "Prediction"
    ])

    with tab1:

        version = st.selectbox(
            "Select Version",
            ["Version 1", "Version 2"]
        )

        data = v1 if version == "Version 1" else v2

        metric = st.selectbox(
            "Select Evaluation Metric",
            ["RMSE", "MAE", "R2 Score"]
        )

        fig = px.bar(
            data,
            x="Model",
            y=metric,
            color="Model",
            title=f"{metric} Comparison",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Model Performance")
        st.dataframe(data, use_container_width=True)

    with tab2:

        st.subheader("Version 1 vs Version 2")

        best1 = v1.loc[v1["RMSE"].idxmin()]
        best2 = v2.loc[v2["RMSE"].idxmin()]

        c1, c2, c3 = st.columns(3)

        c1.metric("Version 1 RMSE", round(best1["RMSE"], 2))
        c2.metric("Version 2 RMSE", round(best2["RMSE"], 2))

        improvement = (
            (best1["RMSE"] - best2["RMSE"])
            / best1["RMSE"]
        ) * 100

        c3.metric("RMSE Reduction", f"{improvement:.2f}%")

        combined = pd.concat([
            v1.assign(Version="Version 1"),
            v2.assign(Version="Version 2")
        ])

        fig = px.bar(
            combined,
            x="Model",
            y="RMSE",
            color="Version",
            barmode="group",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab3:

        st.subheader("Next-Day Accident Estimate")

        st.info(
            "The prediction model uses historical accident counts. "
            "The saved model and its original feature pipeline must match."
        )

        if st.button("Generate Prediction"):

            check_file(DATA_PATH)
            check_file(M1_MODEL)

            try:
                df = load_csv(DATA_PATH)

                df["Date"] = pd.to_datetime(
                    df["Date"],
                    dayfirst=True,
                    errors="coerce"
                )

                df = df.dropna(subset=["Date"])

                daily = df.groupby("Date").size()

                dates = pd.date_range(
                    daily.index.min(),
                    daily.index.max(),
                    freq="D"
                )

                daily = daily.reindex(dates, fill_value=0)

                next_date = daily.index[-1] + pd.Timedelta(days=1)

                features = pd.DataFrame([{
                    "DayOfWeek": next_date.dayofweek,
                    "Month": next_date.month,
                    "DayOfYear": next_date.dayofyear,
                    "IsWeekend": int(next_date.dayofweek >= 5),
                    "Lag_1": daily.iloc[-1],
                    "Lag_7": daily.iloc[-7],
                    "Rolling_7": daily.iloc[-7:].mean(),
                    "Rolling_30": daily.iloc[-30:].mean()
                }])

                model = load_model(M1_MODEL)

                prediction = model.predict(features)[0]

                st.success(
                    f"Estimated accidents for {next_date.date()}: "
                    f"{max(0, prediction):.0f}"
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ==========================================
# MEMBER 2 - SEVERITY CLASSIFICATION
# ==========================================

elif page == "Member 2 - Classification":

    st.title("🚦 Accident Severity Classification")

    check_file(M2_MODEL)

    bundle = load_model(M2_MODEL)

    model = bundle["model"]
    features = bundle["features"]
    categorical = bundle["categorical_features"]
    metrics = bundle.get("test_metrics", {})

    encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    options = {
        feature: [str(x) for x in categories]
        for feature, categories in zip(
            categorical,
            encoder.categories_
        )
    }

    if metrics:
        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Accuracy",
            f'{metrics.get("accuracy", 0):.2%}'
        )

        c2.metric(
            "Macro F1",
            f'{metrics.get("macro_f1", 0):.4f}'
        )

        c3.metric(
            "Macro Recall",
            f'{metrics.get("macro_recall", 0):.4f}'
        )

    st.subheader("Enter Accident Details")

    with st.form("severity_form"):

        col1, col2 = st.columns(2)

        with col1:

            road = st.selectbox(
                "Road Type",
                options["Road_Type"]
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

        with col2:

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
                "Speed Limit",
                min_value=10,
                max_value=100,
                value=30,
                step=10
            )

            hour = st.slider(
                "Accident Hour",
                0,
                23,
                12
            )

        submitted = st.form_submit_button(
            "Predict Severity",
            type="primary"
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

            prediction = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]

            st.success(
                f"Predicted Severity: {prediction}"
            )

            prob_df = pd.DataFrame({
                "Severity": model.classes_,
                "Probability": probabilities
            })

            fig = px.bar(
                prob_df,
                x="Severity",
                y="Probability",
                color="Severity",
                title="Severity Probability",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    if M2_METRICS.exists():

        st.subheader("Model Evaluation")

        metrics_df = load_csv(M2_METRICS)

        st.dataframe(
            metrics_df,
            use_container_width=True
        )


# ==========================================
# MEMBER 3 - ACCIDENT CLUSTERING
# ==========================================

elif page == "Member 3 - Clustering":

    st.title("🗺️ Accident Pattern Clustering")

    tab1, tab2 = st.tabs([
        "K-Means Clustering",
        "Geographical DBSCAN"
    ])

    with tab1:

        check_file(M3_KMEANS)
        check_file(M3_PROFILES)

        assignments = load_csv(M3_KMEANS)
        profiles = load_csv(M3_PROFILES)

        st.subheader("K-Means Cluster Analysis")

        sizes = (
            assignments["Cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        sizes.columns = ["Cluster", "Accidents"]

        c1, c2 = st.columns(2)

        c1.metric(
            "Number of Clusters",
            assignments["Cluster"].nunique()
        )

        c2.metric(
            "Total Records",
            f"{len(assignments):,}"
        )

        fig = px.bar(
            sizes,
            x="Cluster",
            y="Accidents",
            color="Cluster",
            title="Cluster Sizes",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Cluster Profiles")

        st.dataframe(
            profiles,
            use_container_width=True
        )

        st.caption(
            "Categorical values are encoded category codes. "
            "Use the original dataset mapping before interpreting them."
        )

    with tab2:

        check_file(M3_DBSCAN)

        geo = load_csv(M3_DBSCAN)

        clustered = geo[
            geo["DBSCAN_Cluster"] != -1
        ]

        noise = geo[
            geo["DBSCAN_Cluster"] == -1
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Geographical Clusters",
            clustered["DBSCAN_Cluster"].nunique()
        )

        c2.metric(
            "Noise Points",
            f"{len(noise):,}"
        )

        c3.metric(
            "Clustered Points",
            f"{len(clustered):,}"
        )

        sample_size = min(12000, len(geo))

        plot_data = geo.sample(
            n=sample_size,
            random_state=42
        ) if len(geo) > sample_size else geo

        plot_data = plot_data.copy()

        plot_data["Point Type"] = np.where(
            plot_data["DBSCAN_Cluster"] == -1,
            "Noise",
            "Clustered"
        )

        fig = px.scatter(
            plot_data,
            x="Longitude",
            y="Latitude",
            color="Point Type",
            hover_data=["DBSCAN_Cluster"],
            color_discrete_map={
                "Noise": "#9ca3af",
                "Clustered": "#43e6c4"
            },
            title="Geographical Accident Clusters",
            template="plotly_dark"
        )

        fig.update_traces(marker={"size": 4})

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "DBSCAN reveals geographic density patterns, "
            "not proof of accident causation."
        )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About Project SafeRoad")

    st.write("""
    Project SafeRoad is a machine-learning-based road accident
    analysis project using the UK Road Safety Accident Dataset 2016.
    """)

    st.subheader("Member 1 - Prediction")
    st.write("""
    Uses Linear Regression, Decision Tree Regression and Random Forest
    to estimate daily accident counts.
    """)

    st.subheader("Member 2 - Classification")
    st.write("""
    Uses machine-learning classification to estimate accident severity
    as Fatal, Serious or Slight.
    """)

    st.subheader("Member 3 - Clustering")
    st.write("""
    Uses K-Means for condition-based clustering and DBSCAN
    for geographical clustering.
    """)

    st.warning(
        "Historical UK data is not automatically representative of "
        "other countries or current conditions. Model estimates are "
        "not guarantees, and clusters do not prove causation."
    )

    st.success(
        "PROJECT SAFEROAD — Three Perspectives, One Shared Objective."
    )
