from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px


def render(ROOT):

    st.title("🗺️ Member 3 - Accident Pattern Clustering")
    st.caption("K-Means Clustering and DBSCAN Geographical Analysis")

    OUTPUT_DIR = (
        ROOT / "member3_clustering" / "outputs"
    )

    KMEANS_PATH = (
        OUTPUT_DIR / "kmeans_cluster_assignments.csv"
    )

    PROFILE_PATH = (
        OUTPUT_DIR / "cluster_profiles.csv"
    )

    DBSCAN_PATH = (
        OUTPUT_DIR / "dbscan_geographical_results.csv"
    )

    @st.cache_data
    def load_csv(path):
        return pd.read_csv(path, low_memory=False)

    missing = [
        path for path in [
            KMEANS_PATH,
            PROFILE_PATH,
            DBSCAN_PATH
        ]
        if not path.exists()
    ]

    if missing:

        st.error("Member 3 output files are missing.")

        for path in missing:
            st.code(str(path))

        st.info(
            "Run your Member 3 clustering scripts first "
            "to generate the required output files."
        )

        return

    try:

        kmeans = load_csv(str(KMEANS_PATH))
        profiles = load_csv(str(PROFILE_PATH))
        dbscan = load_csv(str(DBSCAN_PATH))

    except Exception as error:

        st.error(f"Unable to load clustering results: {error}")
        return

    if "Cluster" not in kmeans.columns:

        st.error(
            "K-Means file must contain a 'Cluster' column."
        )
        return

    if not {
        "Longitude",
        "Latitude",
        "DBSCAN_Cluster"
    }.issubset(dbscan.columns):

        st.error(
            "DBSCAN file must contain Longitude, Latitude "
            "and DBSCAN_Cluster columns."
        )
        return

    cluster_count = kmeans["Cluster"].nunique()

    dbscan_count = dbscan.loc[
        dbscan["DBSCAN_Cluster"] != -1,
        "DBSCAN_Cluster"
    ].nunique()

    noise_count = (
        dbscan["DBSCAN_Cluster"] == -1
    ).sum()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Overview",
        "K-Means Analysis",
        "Cluster Profiles",
        "Geographical DBSCAN"
    ])

    # OVERVIEW

    with tab1:

        st.subheader("Clustering Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "K-Means Clusters",
            cluster_count
        )

        c2.metric(
            "K-Means Records",
            f"{len(kmeans):,}"
        )

        c3.metric(
            "DBSCAN Clusters",
            dbscan_count
        )

        c4.metric(
            "DBSCAN Noise Points",
            f"{noise_count:,}"
        )

        st.divider()

        st.subheader("Clustering Methods")

        left, right = st.columns(2)

        with left:

            st.markdown("### K-Means")

            st.write("""
            K-Means groups accidents according to similarities
            in selected road and environmental conditions.
            """)

            st.markdown("""
            - Road Type
            - Weather Conditions
            - Light Conditions
            - Speed Limit
            - Road Surface Conditions
            - Urban or Rural Area
            """)

        with right:

            st.markdown("### DBSCAN")

            st.write("""
            DBSCAN identifies geographically dense groups
            of accident locations and marks isolated points
            as noise.
            """)

            st.markdown("""
            - Latitude
            - Longitude
            - Density-based grouping
            - Noise identification
            """)

        st.warning(
            "Cluster IDs are group labels, not severity levels "
            "or accident-risk rankings. Clustering does not "
            "establish causation."
        )

    # K-MEANS ANALYSIS

    with tab2:

        st.subheader("K-Means Cluster Distribution")

        cluster_sizes = (
            kmeans["Cluster"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Accident Count")
        )

        fig = px.bar(
            cluster_sizes,
            x="Cluster",
            y="Accident Count",
            color="Cluster",
            text="Accident Count",
            title="Accident Distribution Across K-Means Clusters"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#081321",
            plot_bgcolor="#081321",
            font_color="#eaf2fa",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Cluster Selection")

        selected_cluster = st.selectbox(
            "Select Cluster",
            sorted(kmeans["Cluster"].dropna().unique())
        )

        filtered = kmeans[
            kmeans["Cluster"] == selected_cluster
        ]

        st.metric(
            "Accidents in Selected Cluster",
            f"{len(filtered):,}"
        )

        st.dataframe(
            filtered.head(500),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Showing a maximum of 500 records for browser responsiveness."
        )

    # CLUSTER PROFILES

    with tab3:

        st.subheader("Cluster Profiles")

        st.write("""
        Cluster profiles summarize the recorded characteristics
        of accidents assigned to each K-Means cluster.
        """)

        st.dataframe(
            profiles,
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "Categorical profile values may be encoded numeric "
            "categories. Do not interpret these codes as category "
            "names unless the corresponding encoding map is available."
        )

        if "Speed_limit" in profiles.columns:

            fig = px.bar(
                profiles,
                x="Cluster",
                y="Speed_limit",
                color="Cluster",
                title="Speed Limit Across Clusters"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081321",
                plot_bgcolor="#081321",
                font_color="#eaf2fa",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # DBSCAN GEOGRAPHICAL ANALYSIS

    with tab4:

        st.subheader("DBSCAN Geographical Analysis")

        st.write("""
        Explore the geographical distribution of accident
        clusters using latitude and longitude.
        """)

        plot_data = dbscan.dropna(
            subset=["Longitude", "Latitude"]
        ).copy()

        plot_data = plot_data[
            plot_data["Longitude"].between(-180, 180)
            & plot_data["Latitude"].between(-90, 90)
        ]

        max_points = st.slider(
            "Maximum points to display",
            min_value=1000,
            max_value=30000,
            value=12000,
            step=1000
        )

        if len(plot_data) > max_points:

            plot_data = plot_data.sample(
                max_points,
                random_state=42
            )

        plot_data["Group"] = plot_data[
            "DBSCAN_Cluster"
        ].apply(
            lambda value:
                "Noise"
                if value == -1
                else f"Cluster {int(value)}"
        )

        fig = px.scatter_mapbox(
            plot_data,
            lat="Latitude",
            lon="Longitude",
            color="Group",
            hover_data=["DBSCAN_Cluster"],
            zoom=4,
            height=600,
            mapbox_style="carto-positron",
            title="Geographical Distribution of Accident Clusters"
        )

        fig.update_layout(
            paper_bgcolor="#081321",
            plot_bgcolor="#081321",
            font_color="#eaf2fa",
            mapbox=dict(
                center={
                    "lat": 54.5,
                    "lon": -2.5
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "The map uses a sample of records when the dataset "
            "exceeds the selected display limit. Noise points "
            "are not assigned to a dense DBSCAN cluster."
        )