
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from matplotlib.lines import Line2D

print("Loading UK Road Safety Dataset...")

# Load dataset
df = pd.read_csv(
    "data/dftRoadSafety_Accidents_2016.csv",
    low_memory=False
)

print("Dataset loaded successfully!")

# Select geographical coordinates
geo_data = df[["Longitude", "Latitude"]].copy()

# Convert coordinates to numeric values
geo_data["Longitude"] = pd.to_numeric(
    geo_data["Longitude"], errors="coerce"
)

geo_data["Latitude"] = pd.to_numeric(
    geo_data["Latitude"], errors="coerce"
)

# Remove missing coordinates
geo_data = geo_data.dropna().copy()

print("\nRecords available for geographical clustering:")
print(len(geo_data))

# Convert coordinates into radians
coordinates = np.radians(
    geo_data[["Latitude", "Longitude"]].values
)

# DBSCAN parameters
earth_radius_km = 6371.0
eps_km = 0.5
eps_radians = eps_km / earth_radius_km
min_samples = 10

print("\nStarting DBSCAN Clustering...")
print("Distance:", eps_km, "km")
print("Minimum Samples:", min_samples)

# Apply DBSCAN using Haversine distance
dbscan = DBSCAN(
    eps=eps_radians,
    min_samples=min_samples,
    metric="haversine",
    algorithm="ball_tree",
    n_jobs=-1
)

geo_labels = dbscan.fit_predict(coordinates)

# Add cluster labels
geo_data["DBSCAN_Cluster"] = geo_labels

print("\nDBSCAN Clustering Completed!")

# Calculate cluster statistics
number_of_clusters = len(set(geo_labels)) - (
    1 if -1 in geo_labels else 0
)

number_of_noise = np.sum(geo_labels == -1)

print("\nNumber of Geographical Clusters:",
      number_of_clusters)

print("Number of Noise Points:",
      number_of_noise)

print("\nCluster Sizes:")
print(
    geo_data["DBSCAN_Cluster"]
    .value_counts()
    .sort_index()
)

# Save DBSCAN results
geo_data.to_csv(
    "member3_clustering/outputs/dbscan_geographical_results.csv",
    index=False
)

print("\nDBSCAN results saved successfully!")

# --------------------------------
# IMPROVED DBSCAN VISUALIZATION
# --------------------------------

print("\nCreating Improved DBSCAN Visualization...")

plt.figure(figsize=(12, 8))

# Separate noise and clustered points
noise = geo_data[
    geo_data["DBSCAN_Cluster"] == -1
]

clusters = geo_data[
    geo_data["DBSCAN_Cluster"] != -1
]

# Plot noise points in grey
plt.scatter(
    noise["Longitude"],
    noise["Latitude"],
    c="lightgrey",
    s=2,
    alpha=0.4,
    label="Noise Points"
)

# Plot geographical clusters
scatter = plt.scatter(
    clusters["Longitude"],
    clusters["Latitude"],
    c=clusters["DBSCAN_Cluster"],
    cmap="turbo",
    s=3,
    alpha=0.7,
    label="Geographical Clusters"
)

# Axis labels and title
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "Geographical Accident Clusters - DBSCAN",
    fontsize=14
)

# Add colour bar
plt.colorbar(
    scatter,
    label="DBSCAN Cluster ID"
)

# Custom legend
legend_items = [
    Line2D(
        [0], [0],
        marker="o",
        color="w",
        label="Noise Points",
        markerfacecolor="lightgrey",
        markersize=7
    ),
    Line2D(
        [0], [0],
        marker="o",
        color="w",
        label="Geographical Clusters",
        markerfacecolor="blue",
        markersize=7
    )
]

plt.legend(handles=legend_items)

plt.tight_layout()

# Save improved graph
plt.savefig(
    "member3_clustering/outputs/dbscan_geographical_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nImproved DBSCAN plot saved successfully!")
print("\nGeographical DBSCAN Analysis Completed!")
