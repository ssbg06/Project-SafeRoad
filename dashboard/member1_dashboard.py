
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SafeRoad | Intelligence Center",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

V1_PATH = ROOT / "member1_prediction/results/model_comparison.csv"
V2_PATH = ROOT / "member1_prediction/results/model_comparison_v2.csv"

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #07111f, #101d30);
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

section[data-testid="stSidebar"] {
    background: #0b1728;
}

.hero {
    padding: 30px;
    border-radius: 20px;
    background: linear-gradient(110deg, #123b50, #14243e, #20264a);
    border: 1px solid #28516b;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 5px;
}

.hero p {
    color: #b8d0df;
    font-size: 16px;
}

.eyebrow {
    color: #43e6c4;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: 800;
}

.metric-card {
    background: linear-gradient(145deg, #172b42, #102033);
    border: 1px solid #29445e;
    border-radius: 16px;
    padding: 20px;
    min-height: 120px;
}

.metric-label {
    color: #9db2c8;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #43e6c4;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #9db2c8;
    font-size: 12px;
    margin-top: 4px;
}

.section-heading {
    color: #ffffff;
    font-size: 23px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 12px;
}

.insight {
    background: #142a3d;
    border-left: 4px solid #43e6c4;
    padding: 18px;
    border-radius: 10px;
    color: #dbeafe;
}

.footer {
    text-align: center;
    color: #8297ac;
    border-top: 1px solid #26384b;
    padding-top: 20px;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD RESULTS ----------------

@st.cache_data
def load_results(path):
    return pd.read_csv(path)


if not V1_PATH.exists() or not V2_PATH.exists():
    st.error("Model comparison files were not found.")
    st.write("Please run both accident prediction programs first.")
    st.stop()

v1 = load_results(V1_PATH)
v2 = load_results(V2_PATH)

for df in (v1, v2):
    df["Model"] = df["Model"].astype(str)

# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">🛡️ PROJECT SAFEROAD · AI ANALYTICS</div>
    <h1>Road Safety Intelligence</h1>
    <p>Predicting accident trends. Understanding patterns.
    Building safer roads through data.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.markdown("## 🛡️ SAFEROAD")
st.sidebar.caption("INTELLIGENCE PLATFORM")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Model Arena",
        "Version Comparison",
        "Prediction Insights"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### Dataset")
st.sidebar.write("UK Road Safety — 2016")
st.sidebar.write("Task: Daily accident trend prediction")
st.sidebar.write("Models: 3 regression algorithms")

# ---------------- BEST MODEL ----------------

best_v1 = v1.loc[v1["RMSE"].idxmin()]
best_v2 = v2.loc[v2["RMSE"].idxmin()]

improvement = (
    (best_v1["RMSE"] - best_v2["RMSE"])
    / best_v1["RMSE"]
) * 100

# ---------------- METRIC CARD FUNCTION ----------------

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.markdown(
        '<div class="section-heading">⚡ Performance at a Glance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("BEST MODEL", best_v2["Model"], "Version 2")

    with c2:
        metric_card("R² SCORE", f'{best_v2["R2 Score"] * 100:.2f}%',
                    "Variance explained")

    with c3:
        metric_card("RMSE", f'{best_v2["RMSE"]:.2f}',
                    "Lower is better")

    with c4:
        metric_card("RMSE IMPROVEMENT", f'{improvement:.1f}%',
                    "Compared with Version 1")

    st.markdown(
        '<div class="section-heading">📊 Model Performance Overview</div>',
        unsafe_allow_html=True
    )

    metric = st.selectbox(
        "Choose performance metric",
        ["RMSE", "MAE", "R2 Score"]
    )

    comparison = pd.concat([
        v1.assign(Version="Version 1"),
        v2.assign(Version="Version 2")
    ])

    fig, ax = plt.subplots(figsize=(11, 4))
    fig.patch.set_facecolor("#14243a")
    ax.set_facecolor("#14243a")

    for version, color in [
        ("Version 1", "#45a6e8"),
        ("Version 2", "#43e6c4")
    ]:
        subset = comparison[comparison["Version"] == version]
        ax.plot(
            subset["Model"],
            subset[metric],
            marker="o",
            linewidth=3,
            markersize=9,
            label=version,
            color=color
        )

    ax.set_title(
        f"{metric} — Model Comparison",
        color="white",
        fontsize=15,
        pad=15
    )
    ax.tick_params(colors="#d5e1ef")
    ax.set_ylabel(metric, color="white")
    ax.grid(alpha=0.15)
    ax.legend(facecolor="#20344b", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_color("#40536b")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        '<div class="insight">💡 <b>Key discovery:</b> '
        'Version 2 uses historical accident information such as '
        'previous-day counts and rolling averages. Its best model '
        'achieved a lower RMSE than Version 1.</div>',
        unsafe_allow_html=True
    )


# ---------------- MODEL ARENA ----------------

elif page == "Model Arena":

    st.markdown(
        '<div class="section-heading">🏆 The Model Arena</div>',
        unsafe_allow_html=True
    )

    st.write("Compare the three regression algorithms.")

    version = st.radio(
        "Select experiment",
        ["Version 1", "Version 2"],
        horizontal=True
    )

    data = v1 if version == "Version 1" else v2

    st.dataframe(
        data.sort_values("RMSE").reset_index(drop=True),
        use_container_width=True,
        hide_index=True
    )

    metric = st.selectbox("Compare by", ["MAE", "RMSE", "R2 Score"])

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#14243a")
    ax.set_facecolor("#14243a")

    bars = ax.bar(
        data["Model"],
        data[metric],
        color=["#43e6c4", "#45a6e8", "#a78bfa"]
    )

    ax.set_title(f"{metric} by Model", color="white", fontsize=15)
    ax.tick_params(colors="#d5e1ef")
    ax.grid(axis="y", alpha=0.15)

    for spine in ax.spines.values():
        spine.set_color("#40536b")

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            color="white"
        )

    st.pyplot(fig)
    plt.close(fig)

    winner = data.loc[data["RMSE"].idxmin()]

    st.success(
        f"Best performer in {version}: {winner['Model']} "
        f"(RMSE: {winner['RMSE']:.2f})"
    )


# ---------------- VERSION COMPARISON ----------------

elif page == "Version Comparison":

    st.markdown(
        '<div class="section-heading">🚀 Evolution of the Prediction Model</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Version 1 uses calendar features. Version 2 adds "
        "historical accident features."
    )

    left, right = st.columns(2)

    with left:
        st.markdown("### Version 1")
        st.dataframe(v1, use_container_width=True, hide_index=True)

    with right:
        st.markdown("### Version 2")
        st.dataframe(v2, use_container_width=True, hide_index=True)

    metrics = ["MAE", "RMSE", "R2 Score"]

    comparison_rows = []

    for metric in metrics:
        old = best_v1[metric]
        new = best_v2[metric]

        if metric == "R2 Score":
            change = (new - old) * 100
            description = f"{change:+.2f} percentage points"
        else:
            change = ((old - new) / old) * 100
            description = f"{change:.2f}% reduction"

        comparison_rows.append({
            "Metric": metric,
            "Version 1": round(old, 3),
            "Version 2": round(new, 3),
            "Change": description
        })

    st.markdown("### Performance improvement")
    st.dataframe(
        pd.DataFrame(comparison_rows),
        use_container_width=True,
        hide_index=True
    )

    st.metric(
        "RMSE Reduction",
        f"{improvement:.2f}%",
        delta=f"{best_v1['RMSE'] - best_v2['RMSE']:.2f} fewer RMSE points"
    )


# ---------------- PREDICTION INSIGHTS ----------------

elif page == "Prediction Insights":

    st.markdown(
        '<div class="section-heading">💡 What Did the Models Discover?</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="insight">
        <h3>1. Historical data matters</h3>
        Version 2 introduces lag and rolling-average features,
        allowing the model to use previous accident counts.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight">
        <h3>2. Linear Regression leads</h3>
        Linear Regression achieved the lowest RMSE in both
        experiments on their respective test sets.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight">
        <h3>3. Better predictions, not perfect predictions</h3>
        Version 2 achieved an R² score of about 57.21%.
        There is still unexplained variation in daily accident counts.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight">
        <h3>4. Important limitation</h3>
        This experiment uses UK 2016 accident data.
        It should not be treated as a validated prediction system
        for other countries or current road conditions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Final model results")
    st.write(f"**Best model:** {best_v2['Model']}")
    st.write(f"**MAE:** {best_v2['MAE']:.2f}")
    st.write(f"**RMSE:** {best_v2['RMSE']:.2f}")
    st.write(f"**R²:** {best_v2['R2 Score']:.4f}")


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    🛡️ PROJECT SAFEROAD · AI-POWERED ROAD SAFETY ANALYTICS
    <br><br>
    Built with Python · Pandas · Scikit-learn · Streamlit
    <br>
    Hackathon Project | Member 1 — Accident Trend Prediction
</div>
""", unsafe_allow_html=True)
