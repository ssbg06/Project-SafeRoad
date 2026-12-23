import pandas as pd

print("Loading K-Means Cluster Assignments...")

df = pd.read_csv(
    "member3_clustering/outputs/kmeans_cluster_assignments.csv"
)

categorical_features = [
    "Road_Type",
    "Weather_Conditions",
    "Light_Conditions",
    "Road_Surface_Conditions",
    "Urban_or_Rural_Area"
]

# Find the most common category in each cluster
def get_mode(series):
    modes = series.mode()
    return modes.iloc[0] if not modes.empty else None

aggregation = {
    feature: get_mode
    for feature in categorical_features
}

aggregation["Speed_limit"] = "mean"

cluster_profiles = df.groupby("Cluster").agg(aggregation)

print("\nK-Means Cluster Profiles:")
print(cluster_profiles)

# Save cluster profiles
cluster_profiles.to_csv(
    "member3_clustering/outputs/cluster_profiles.csv"
)

print("\nCluster profiles saved successfully!")