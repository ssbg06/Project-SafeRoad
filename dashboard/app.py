
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# ============================================================
# PROJECT SAFEROAD - PROFESSIONAL INTEGRATED DASHBOARD
# ============================================================

st.set_page_config(
    page_title="SafeRoad | Road Safety Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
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


# ============================================================
# PROFESSIONAL WHITE THEME
# ============================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F8FAFC;
    color: #1E293B;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

section[data-testid="stSidebar"] h1 {
    color: #1E3A8A !important;
    font-weight: 800;
}

section[data-testid="stSidebar"] p {
    color: #64748B;
}

/* Headings */
h1, h2, h3 {
    color: #172554 !important;
    font-weight: 700 !important;
}

/* Text */
p, label, li {
    color: #334155;
}

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #EFF6FF, #DBEAFE);
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 28px;
    border: 1px solid #BFDBFE;
}

.hero h1 {
    color: #1E3A8A !important;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #475569;
    font-size: 16px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}

div[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

div[data-testid="stMetricValue"] {
    color: #1D4ED8 !important;
    font-weight: 750;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #1D4ED8;
    color: white;
    border: none;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF;
    border-radius: 8px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid #E2E8F0;
}

.stTabs [data-baseweb="tab"] {
    color: #475569;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #2563EB !important;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

/* Captions */
.stCaption {
    color: #64748B;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data
def load_csv(path_string):
    return pd.read_csv(path_string, low_memory=False)


@st.cache_resource
def load_model(path_string):
    return joblib.load(path_string)


def check_file(path):
    if not path.exists():
        st.error(f"Required file not found: {path}")
        st.info("Please check the Project-SafeRoad folder structure.")
        st.stop()


def load_page_csv(path):
    check_file(path)
    return load_csv(str(path))


def chart_style(fig, height=400):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            color="#334155",
            size=13
        ),
        title_font=dict(
            size=19,
            color="#172554"
        ),
        margin=dict(l=25, r=25, t=65, b=35),
        legend_title_text=""
    )
    return fig


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("""
<div style="padding:10px 0 20px 0;">
    <h1 style="font-size:27px; color:#1E3A8A;">
        🛡️ SafeRoad
    </h1>
    <p style="font-size:12px; letter-spacing:1px;">
        ROAD SAFETY INTELLIGENCE
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Overview",
        "Member 1 - Prediction",
        "Member 2 - Classification",
        "Member 3 - Clustering",
        "About Project"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### Dataset Information")
st.sidebar.info(
    "🇬🇧 UK Road Safety Accident Dataset\n\n"
    "**Year:** 2016\n\n"
    "**Records:** 136,621"
)

st.sidebar.divider()

st.sidebar.caption(
    "Project SafeRoad\n"
    "AI-Powered Road Safety Analytics"
)


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <h1>🛡️ Project SafeRoad</h1>
    <p><b>AI-Powered Road Safety Intelligence Dashboard</b></p>
    <p>
        Predicting accident trends |
        Classifying severity |
        Discovering accident patterns
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.title("Dashboard Overview")

    st.markdown(
        "Welcome to **Project SafeRoad**. Explore historical road "
        "accidents through machine learning, predictive analytics "
        "and geographical pattern discovery."
    )

    st.divider()

    # Main metrics
    st.subheader("Key Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Records",
        "136,621",
        help="Total accident records in the 2016 dataset."
    )

    c2.metric(
        "ML Modules",
        "03",
        help="Prediction, classification and clustering."
    )

    c3.metric(
        "Severity Accuracy",
        "58.95%",
        help="Member 2 test accuracy."
    )

    c4.metric(
        "DBSCAN Clusters",
        "1,274",
        help="Geographical clusters identified."
    )

    st.divider()

    st.subheader("Explore Machine Learning Modules")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📈")
        st.markdown("#### Accident Prediction")
        st.write(
            "Analyses historical accident trends and estimates "
            "future daily accident counts using regression models."
        )
        st.info("Member 1 | Regression")

    with col2:
        st.markdown("### 🚦")
        st.markdown("#### Severity Classification")
        st.write(
            "Predicts accident severity and classifies incidents "
            "into Fatal, Serious and Slight categories."
        )
        st.info("Member 2 | Classification")

    with col3:
        st.markdown("### 🗺️")
        st.markdown("#### Accident Clustering")
        st.write(
            "Identifies similar accident conditions and discovers "
            "geographical accident patterns."
        )
        st.info("Member 3 | Clustering")

    st.divider()

    st.subheader("Project Workflow")

    workflow = [
        "Accident Dataset Collection",
        "Data Preprocessing",
        "Feature Engineering",
        "Machine Learning Model Development",
        "Model Evaluation",
        "Dashboard Visualization"
    ]

    cols = st.columns(3)

    for i, item in enumerate(workflow):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div style="
                    background:#FFFFFF;
                    border:1px solid #DBEAFE;
                    border-radius:12px;
                    padding:18px;
                    margin-bottom:12px;
                    min-height:90px;">
                    <h3 style="color:#2563EB;">0{i+1}</h3>
                    <p style="font-weight:600;color:#334155;">
                        {item}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.subheader("About the Dataset")

    st.write(
        "This project uses the UK Road Safety Accident Dataset "
        "for the year 2016. The dataset supports the study of "
        "accident trends, severity and geographical patterns."
    )

    st.warning(
        "Historical accident data and model predictions are "
        "analytical estimates. They do not establish causation "
        "or guarantee future accident outcomes."
    )


# ============================================================
# MEMBER 1 - ACCIDENT PREDICTION
# ============================================================

elif page == "Member 1 - Prediction":

    st.title("📈 Accident Trend Prediction")

    st.write(
        "Explore regression model performance, compare model "
        "versions and generate a next-day accident estimate."
    )

    tab1, tab2, tab3 = st.tabs([
        "📊 Model Comparison",
        "🔍 Version Comparison",
        "🔮 Prediction"
    ])

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    with tab1:

        st.subheader("Regression Model Performance")

        v1 = load_page_csv(M1_V1)
        v2 = load_page_csv(M1_V2)

        version = st.selectbox(
            "Select Model Version",
            ["Version 1", "Version 2"],
            key="m1_comparison_version"
        )

        data = v1 if version == "Version 1" else v2

        required = {"Model", "RMSE", "MAE", "R2 Score"}
        missing = required.difference(data.columns)

        if missing:

            st.error(
                "Missing columns in comparison CSV: "
                + ", ".join(sorted(missing))
            )

        else:

            metric = st.selectbox(
                "Choose Evaluation Metric",
                ["RMSE", "MAE", "R2 Score"],
                key="m1_metric"
            )

            fig = px.bar(
                data,
                x="Model",
                y=metric,
                color="Model",
                title=f"{metric} Comparison",
                color_discrete_sequence=px.colors.qualitative.Set2,
                text_auto=".3f"
            )

            fig = chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Detailed Model Performance")

            st.dataframe(
                data,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "RMSE and MAE measure prediction error. "
                "R² measures the proportion of variance explained."
            )

    # --------------------------------------------------------
    # VERSION COMPARISON
    # --------------------------------------------------------

    with tab2:

        st.subheader("Version 1 vs Version 2")

        v1 = load_page_csv(M1_V1)
        v2 = load_page_csv(M1_V2)

        if "RMSE" not in v1.columns or "RMSE" not in v2.columns:

            st.error(
                "Both comparison files must contain an RMSE column."
            )

        elif v1.empty or v2.empty:

            st.warning("One of the comparison files is empty.")

        else:

            best1 = v1.loc[v1["RMSE"].idxmin()]
            best2 = v2.loc[v2["RMSE"].idxmin()]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Version 1 Best RMSE",
                f'{float(best1["RMSE"]):.3f}'
            )

            c2.metric(
                "Version 2 Best RMSE",
                f'{float(best2["RMSE"]):.3f}'
            )

            if float(best1["RMSE"]) != 0:

                improvement = (
                    (
                        float(best1["RMSE"])
                        - float(best2["RMSE"])
                    )
                    / float(best1["RMSE"])
                ) * 100

                c3.metric(
                    "RMSE Reduction",
                    f"{improvement:.2f}%"
                )

            else:

                c3.metric(
                    "RMSE Reduction",
                    "Not available"
                )

            combined = pd.concat([
                v1.assign(Version="Version 1"),
                v2.assign(Version="Version 2")
            ], ignore_index=True)

            fig = px.bar(
                combined,
                x="Model",
                y="RMSE",
                color="Version",
                barmode="group",
                title="RMSE Comparison Across Versions",
                color_discrete_sequence=["#2563EB", "#F59E0B"],
                text_auto=".3f"
            )

            fig = chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Comparison Details")

            st.dataframe(
                combined,
                use_container_width=True,
                hide_index=True
            )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    with tab3:

        st.subheader("Next-Day Accident Estimate")

        st.markdown("""
        Enter the prediction section to estimate the daily
        accident count for the day following the historical dataset.
        """)

        st.info(
            "The saved model must match the original training "
            "features and preprocessing."
        )

        if st.button(
            "Generate Prediction",
            type="primary",
            use_container_width=True
        ):

            check_file(DATA_PATH)
            check_file(M1_MODEL)

            try:

                df = load_csv(str(DATA_PATH))

                if "Date" not in df.columns:

                    st.error(
                        "The dataset does not contain a Date column."
                    )
                    st.stop()

                df["Date"] = pd.to_datetime(
                    df["Date"],
                    dayfirst=True,
                    errors="coerce"
                )

                df = df.dropna(subset=["Date"])

                if df.empty:

                    st.error("No valid dates were found.")
                    st.stop()

                daily = df.groupby("Date").size()

                dates = pd.date_range(
                    daily.index.min(),
                    daily.index.max(),
                    freq="D"
                )

                daily = daily.reindex(
                    dates,
                    fill_value=0
                )

                if len(daily) < 30:

                    st.error(
                        "At least 30 days of accident history are required."
                    )
                    st.stop()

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

                model = load_model(str(M1_MODEL))

                prediction = float(
                    model.predict(features)[0]
                )

                st.success("Prediction generated successfully!")

                p1, p2 = st.columns(2)

                p1.metric(
                    "Estimated Accident Count",
                    f"{max(0, prediction):.0f}"
                )

                p2.metric(
                    "Prediction Date",
                    str(next_date.date())
                )

                st.dataframe(
                    features,
                    use_container_width=True,
                    hide_index=True
                )

            except Exception as error:

                st.error(f"Prediction error: {error}")


# ============================================================
# MEMBER 2 - SEVERITY CLASSIFICATION
# ============================================================

elif page == "Member 2 - Classification":

    st.title("🚦 Accident Severity Classification")

    st.write(
        "Predict the severity of a road accident using "
        "the trained machine learning classification model."
    )

    check_file(M2_MODEL)

    try:

        bundle = load_model(str(M2_MODEL))

        if not isinstance(bundle, dict):

            st.error(
                "The saved severity model is not in the expected "
                "bundle format. Run the Member 2 training script again."
            )
            st.stop()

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
            feature: [str(value) for value in categories]
            for feature, categories in zip(
                categorical,
                encoder.categories_
            )
        }

    except Exception as error:

        st.error(
            f"Unable to load the severity model: {error}"
        )

        st.info(
            "If this is a scikit-learn or NumPy compatibility error, "
            "retrain the model using the same Python environment "
            "that runs Streamlit."
        )

        st.stop()

    # Model performance
    st.subheader("Model Performance")

    if metrics:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Accuracy",
            f'{metrics.get("accuracy", 0):.2%}'
        )

        c2.metric(
            "Macro F1 Score",
            f'{metrics.get("macro_f1", 0):.4f}'
        )

        c3.metric(
            "Macro Recall",
            f'{metrics.get("macro_recall", 0):.4f}'
        )

    st.divider()

    st.subheader("Accident Details")

    st.write(
        "Provide the following accident conditions "
        "to estimate the severity category."
    )

    categorical_fields = [
        "Road_Type",
        "Weather_Conditions",
        "Road_Surface_Conditions",
        "Light_Conditions",
        "Junction_Detail",
        "Urban_or_Rural_Area",
        "Day_of_Week"
    ]

    missing_options = [
        name for name in categorical_fields
        if name not in options
    ]

    if missing_options:

        st.error(
            "The model encoder does not contain expected input fields: "
            + ", ".join(missing_options)
        )
        st.stop()

    with st.form("severity_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Road and Environment")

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

            st.markdown("#### Accident Information")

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
            "Predict Accident Severity",
            type="primary",
            use_container_width=True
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

        missing_features = [
            feature for feature in features
            if feature not in values
        ]

        if missing_features:

            st.error(
                "The model expects additional or differently named "
                "features: " + ", ".join(missing_features)
            )

        else:

            input_df = pd.DataFrame(
                [[values[feature] for feature in features]],
                columns=features
            )

            try:

                prediction = model.predict(input_df)[0]
                probabilities = model.predict_proba(input_df)[0]

                st.divider()

                st.subheader("Prediction Result")

                st.success(
                    f"Predicted Accident Severity: {prediction}"
                )

                prob_df = pd.DataFrame({
                    "Severity": model.classes_,
                    "Probability": probabilities
                })

                prob_df["Probability (%)"] = (
                    prob_df["Probability"] * 100
                )

                fig = px.bar(
                    prob_df,
                    x="Severity",
                    y="Probability (%)",
                    color="Severity",
                    title="Severity Prediction Probability",
                    text_auto=".2f",
                    color_discrete_sequence=[
                        "#DC2626",
                        "#F59E0B",
                        "#16A34A"
                    ]
                )

                fig = chart_style(fig)
                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.dataframe(
                    prob_df[["Severity", "Probability (%)"]],
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Probabilities represent the model's estimated "
                    "confidence for each severity class."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    # Evaluation metrics
    if M2_METRICS.exists():

        st.divider()

        st.subheader("Detailed Model Evaluation")

        try:

            metrics_df = load_csv(str(M2_METRICS))

            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True
            )

        except Exception as error:

            st.warning(
                f"Could not read the model evaluation file: {error}"
            )


# ============================================================
# MEMBER 3 - ACCIDENT CLUSTERING
# ============================================================

elif page == "Member 3 - Clustering":

    st.title("🗺️ Accident Pattern Clustering")

    st.write(
        "Explore accident patterns using K-Means clustering "
        "and geographical DBSCAN analysis."
    )

    tab1, tab2 = st.tabs([
        "📊 K-Means Clustering",
        "🌍 Geographical DBSCAN"
    ])

    # --------------------------------------------------------
    # K-MEANS
    # --------------------------------------------------------

    with tab1:

        assignments = load_page_csv(M3_KMEANS)
        profiles = load_page_csv(M3_PROFILES)

        if "Cluster" not in assignments.columns:

            st.error(
                "The K-Means assignments file must contain "
                "a Cluster column."
            )
            st.stop()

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
            "Total Accident Records",
            f"{len(assignments):,}"
        )

        st.divider()

        st.subheader("Cluster Distribution")

        fig = px.bar(
            sizes,
            x="Cluster",
            y="Accidents",
            color="Cluster",
            title="Number of Accidents in Each Cluster",
            text_auto=True,
            color_discrete_sequence=px.colors.qualitative.Set2
        )

        fig = chart_style(fig)
        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Cluster Profiles")

        st.dataframe(
            profiles,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Categorical values are encoded category codes. "
            "Use the original dataset mapping before interpreting them."
        )

    # --------------------------------------------------------
    # DBSCAN
    # --------------------------------------------------------

    with tab2:

        geo = load_page_csv(M3_DBSCAN)

        required = {
            "Longitude",
            "Latitude",
            "DBSCAN_Cluster"
        }

        missing = required.difference(geo.columns)

        if missing:

            st.error(
                "The DBSCAN file is missing these columns: "
                + ", ".join(sorted(missing))
            )
            st.stop()

        geo = geo.dropna(
            subset=[
                "Longitude",
                "Latitude",
                "DBSCAN_Cluster"
            ]
        )

        clustered = geo[
            geo["DBSCAN_Cluster"] != -1
        ]

        noise = geo[
            geo["DBSCAN_Cluster"] == -1
        ]

        st.subheader("Geographical Cluster Overview")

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

        st.divider()

        st.subheader("Geographical Accident Distribution")

        st.write(
            "The following visualization displays sampled accident "
            "locations grouped into clustered and noise points."
        )

        sample_size = min(12000, len(geo))

        if sample_size == 0:

            st.warning(
                "There are no valid geographical records to display."
            )

        else:

            plot_data = (
                geo.sample(
                    n=sample_size,
                    random_state=42
                )
                if len(geo) > sample_size
                else geo.copy()
            )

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
                    "Noise": "#94A3B8",
                    "Clustered": "#2563EB"
                },
                title="DBSCAN Geographical Accident Clusters"
            )

            fig.update_traces(
                marker={
                    "size": 5,
                    "opacity": 0.65
                }
            )

            fig.update_layout(
                xaxis_title="Longitude",
                yaxis_title="Latitude"
            )

            fig = chart_style(fig, height=550)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.info(
            "DBSCAN identifies geographical density patterns. "
            "Noise points are locations not assigned to a cluster. "
            "These patterns do not prove accident causation."
        )


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title("About Project SafeRoad")

    st.markdown("""
    Project SafeRoad is an integrated machine-learning-based
    road accident analysis project developed using the
    **UK Road Safety Accident Dataset 2016**.

    The project applies three machine learning approaches
    to understand historical accident data.
    """)

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyse historical road accident trends.
    - Estimate daily accident counts using regression.
    - Classify accidents according to severity.
    - Discover accident patterns using clustering.
    - Present insights through an integrated dashboard.
    """)

    st.divider()

    st.subheader("Machine Learning Modules")

    with st.expander("📈 Member 1 - Accident Trend Prediction"):

        st.write(
            "Uses regression algorithms such as Linear Regression, "
            "Decision Tree Regression and Random Forest to estimate "
            "daily accident counts."
        )

    with st.expander("🚦 Member 2 - Accident Severity Classification"):

        st.write(
            "Uses machine learning classification to estimate "
            "accident severity as Fatal, Serious or Slight."
        )

    with st.expander("🗺️ Member 3 - Accident Pattern Clustering"):

        st.write(
            "Uses K-Means to identify groups of similar accident "
            "conditions and DBSCAN to discover geographical "
            "density-based patterns."
        )

    st.divider()

    st.subheader("Technology Stack")

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Streamlit",
        "Plotly",
        "Joblib"
    ]

    cols = st.columns(4)

    for i, tech in enumerate(technologies):

        with cols[i % 4]:

            st.markdown(
                f"""
                <div style="
                    background:#FFFFFF;
                    border:1px solid #DBEAFE;
                    border-radius:10px;
                    padding:14px;
                    text-align:center;
                    margin-bottom:10px;
                    font-weight:600;
                    color:#1E3A8A;">
                    {tech}
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.warning(
        "The dataset represents historical UK road accidents "
        "from 2016. Results should not automatically be generalized "
        "to other countries or current road conditions. "
        "Predictions are estimates, not guarantees."
    )

    st.success(
        "PROJECT SAFEROAD — Three Perspectives, One Shared Objective."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:15px;
    color:#64748B;
    font-size:13px;">
    <b style="color:#1E3A8A;">PROJECT SAFEROAD</b>
    <br>
    AI-Powered Road Safety Intelligence Dashboard
    <br>
    <span>Predict • Classify • Discover</span>
</div>
""", unsafe_allow_html=True)
