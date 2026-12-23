
# ==========================================
# PROJECT SAFEROAD
# MEMBER 3 - ACCIDENT PATTERN CLUSTERING
# ==========================================

# 1. Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import TruncatedSVD

import joblib
from pathlib import Path

# 2. Load dataset

print("Loading UK Road Safety Dataset...")

df = pd.read_csv(
    "data/dftRoadSafety_Accidents_2016.csv",
    low_memory=False
)

print("Dataset loaded successfully!")

# 3. Display dataset information

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# STEP 10 - DATA PREPROCESSING
# ==========================================

print("\nStarting Data Preprocessing...")

# Select categorical features
categorical_features = [
    "Road_Type",
    "Weather_Conditions",
    "Light_Conditions",
    "Road_Surface_Conditions",
    "Urban_or_Rural_Area"
]

# Select numerical features
numerical_features = [
    "Speed_limit"
]

# Select required columns
features = categorical_features + numerical_features

cluster_data = df[features].copy()

# Convert speed limit into numerical format
cluster_data["Speed_limit"] = pd.to_numeric(
    cluster_data["Speed_limit"],
    errors="coerce"
)

# Remove rows with missing speed limits
cluster_data = cluster_data.dropna(
    subset=["Speed_limit"]
)

# Handle missing categorical values
for col in categorical_features:
    cluster_data[col] = (
        cluster_data[col]
        .fillna("Unknown")
        .astype(str)
    )

print("Selected Features:")
print(features)

print("\nData after preprocessing:")
print(cluster_data.head())

print("\nPreprocessed Dataset Shape:")
print(cluster_data.shape)


# ==========================================
# STEP 11 - ENCODING AND SCALING
# ==========================================

print("\nApplying One-Hot Encoding and Scaling...")

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

X = preprocessor.fit_transform(cluster_data)

print("Encoding and Scaling Completed!")
print("Final Feature Matrix Shape:", X.shape)

# ==========================================
# STEP 11 - K-MEANS CLUSTERING
# ==========================================

print("\nStarting K-Means Clustering...")

inertias = []
silhouette_scores = []

k_values = range(2, 9)

for k in k_values:

    print(f"\nTesting K = {k}")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    inertias.append(kmeans.inertia_)

    score = silhouette_score(
        X,
        labels,
        sample_size=min(5000, X.shape[0]),
        random_state=42
    )

    silhouette_scores.append(score)

    print("Silhouette Score:", round(score, 4))


# ==========================================
# STEP 12 - ELBOW METHOD GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertias,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Method")

plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(
    "member3_clustering/outputs/elbow_method.png"
)

plt.show()


# ==========================================
# STEP 13 - SILHOUETTE SCORE GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_scores,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("K-Means Silhouette Scores")

plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(
    "member3_clustering/outputs/silhouette_scores.png"
)

plt.show()


# ==========================================
# STEP 14 - SELECT BEST K
# ==========================================

best_k = list(k_values)[
    np.argmax(silhouette_scores)
]

print("\nBest K based on tested Silhouette Scores:", best_k)
print("\nTraining Final K-Means Model...")

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

cluster_labels = final_kmeans.fit_predict(X)

# Add cluster labels to the dataset
clustered_data = cluster_data.copy()
clustered_data["Cluster"] = cluster_labels

print("Final K-Means Model Trained Successfully!")

# Display cluster sizes
print("\nCluster Sizes:")
print(clustered_data["Cluster"].value_counts().sort_index())

# Save cluster assignments
clustered_data.to_csv(
    "member3_clustering/outputs/kmeans_cluster_assignments.csv",
    index=False
)

# Plot cluster sizes
plt.figure(figsize=(8, 5))
sns.countplot(
    data=clustered_data,
    x="Cluster"
)
plt.title("K-Means Cluster Sizes")
plt.xlabel("Cluster")
plt.ylabel("Number of Accidents")
plt.savefig(
    "member3_clustering/outputs/cluster_sizes.png"
)
plt.show()

# Save the trained model and preprocessor
joblib.dump(
    {
        "model": final_kmeans,
        "preprocessor": preprocessor,
        "features": features
    },
    "member3_clustering/models/kmeans_model.pkl"
)

print("\nCluster assignments saved successfully!")
print("Cluster size graph saved successfully!")
print("K-Means model saved successfully!")