
"""
PROJECT SAFEROAD
Member 2: Road Accident Severity Classification

Target:
1 = Fatal
2 = Serious
3 = Slight

Models:
1. Logistic Regression
2. Decision Tree
3. Random Forest with hyperparameter tuning

Evaluation:
Accuracy, Macro Precision, Macro Recall, Macro F1,
Confusion Matrix and Permutation Feature Importance.

Important:
Chronological train/validation/test split.
The test set is reserved for final evaluation.
"""

from pathlib import Path
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT.parent / "data" / "dftRoadSafety_Accidents_2016.csv"

MODELS = ROOT / "models"
OUT = ROOT / "outputs"

MODELS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42

LABELS = ["Fatal", "Serious", "Slight"]

CATEGORICAL = [
    "Road_Type",
    "Weather_Conditions",
    "Road_Surface_Conditions",
    "Light_Conditions",
    "Junction_Detail",
    "Urban_or_Rural_Area",
    "Day_of_Week"
]

NUMERIC = [
    "Number_of_Vehicles",
    "Speed_limit",
    "Hour"
]

FEATURES = CATEGORICAL + NUMERIC

print("=" * 65)
print("PROJECT SAFEROAD - ACCIDENT SEVERITY CLASSIFICATION")
print("=" * 65)

# ============================================================
# 2. LOAD AND UNDERSTAND DATA
# ============================================================

if not DATA.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA}\n"
        "Check the CSV filename inside the data folder."
    )

df = pd.read_csv(DATA, low_memory=False)

print("\nOriginal dataset shape:", df.shape)

required = [
    "Accident_Index",
    "Accident_Severity",
    "Date",
    "Time"
] + CATEGORICAL + [
    "Number_of_Vehicles",
    "Speed_limit"
]

missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise ValueError(
        f"Required columns missing from dataset: {missing_columns}"
    )

# Convert date and time
df["Date"] = pd.to_datetime(
    df["Date"],
    format="%d/%m/%Y",
    errors="coerce"
)

df["Hour"] = pd.to_datetime(
    df["Time"],
    format="%H:%M",
    errors="coerce"
).dt.hour

# Convert target labels
df["Severity"] = pd.to_numeric(
    df["Accident_Severity"],
    errors="coerce"
).map({
    1: "Fatal",
    2: "Serious",
    3: "Slight"
})

# Remove invalid target/date records and duplicate accidents
df = df.dropna(
    subset=["Severity", "Date"]
).drop_duplicates(
    subset="Accident_Index"
)

# Convert numerical columns safely
for col in NUMERIC:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Keep categorical variables as categories
for col in CATEGORICAL:
    df[col] = df[col].apply(
        lambda x: str(x) if pd.notna(x) else np.nan
    )

df = df.sort_values("Date").reset_index(drop=True)

print("\nCleaned dataset shape:", df.shape)

print("\nAccident severity distribution:")
print(df["Severity"].value_counts())

print("\nSeverity percentages:")
print(
    (df["Severity"].value_counts(normalize=True) * 100)
    .round(2)
)

# Save dataset summary
summary = pd.DataFrame({
    "Count": df["Severity"].value_counts(),
    "Percentage": (
        df["Severity"].value_counts(normalize=True) * 100
    ).round(2)
})

summary.to_csv(OUT / "severity_distribution.csv")

# ============================================================
# 3. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

a, b = df["Date"].quantile([0.60, 0.75])

train = df[df["Date"] < a].copy()

valid = df[
    (df["Date"] >= a) &
    (df["Date"] < b)
].copy()

test = df[df["Date"] >= b].copy()

if min(len(train), len(valid), len(test)) == 0:
    raise ValueError(
        "A chronological data split is empty. "
        "Check the date column."
    )

X_train = train[FEATURES]
y_train = train["Severity"]

X_valid = valid[FEATURES]
y_valid = valid["Severity"]

X_test = test[FEATURES]
y_test = test["Severity"]

print("\nChronological data split:")
print("Training records:", len(train))
print("Validation records:", len(valid))
print("Testing records:", len(test))

print("\nTraining period:")
print(train["Date"].min(), "to", train["Date"].max())

print("\nValidation period:")
print(valid["Date"].min(), "to", valid["Date"].max())

print("\nTesting period:")
print(test["Date"].min(), "to", test["Date"].max())

# ============================================================
# 4. PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor():

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="constant", fill_value="Unknown")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    return ColumnTransformer([
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL
        ),
        (
            "numerical",
            numerical_pipeline,
            NUMERIC
        )
    ])


def create_pipeline(classifier):

    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])


# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

def calculate_scores(actual, predicted):

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }


# ============================================================
# 6. TRAIN BASE CLASSIFICATION MODELS
# ============================================================

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1500,
        C=1.0,
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=8,
        min_samples_leaf=50,
        random_state=RANDOM_STATE
    )
}

validation_results = []
trained_models = {}

print("\n" + "=" * 65)
print("TRAINING CLASSIFICATION MODELS")
print("=" * 65)

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    model = create_pipeline(classifier)

    model.fit(X_train, y_train)

    predictions = model.predict(X_valid)

    result = calculate_scores(y_valid, predictions)

    validation_results.append({
        "Model": name,
        **result
    })

    trained_models[name] = model

    print("Validation results:", result)


# ============================================================
# 7. RANDOM FOREST HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 65)
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 65)

parameter_combinations = [
    {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 20},
    {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 20},
    {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 10},
    {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 20},
    {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 10},
    {"n_estimators": 250, "max_depth": 12, "min_samples_leaf": 10}
]

tuning_results = []
best_rf = None
best_rf_score = -1

for index, params in enumerate(parameter_combinations, start=1):

    print(
        f"\nTesting configuration {index}/"
        f"{len(parameter_combinations)}: {params}"
    )

    rf = RandomForestClassifier(
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        **params
    )

    model = create_pipeline(rf)

    model.fit(X_train, y_train)

    predictions = model.predict(X_valid)

    result = calculate_scores(y_valid, predictions)

    tuning_results.append({
        **params,
        **result
    })

    print("Validation macro F1:", round(result["macro_f1"], 4))

    if result["macro_f1"] > best_rf_score:

        best_rf_score = result["macro_f1"]
        best_rf = model

# Save tuning results
tuning_df = pd.DataFrame(tuning_results)

tuning_df = tuning_df.sort_values(
    "macro_f1",
    ascending=False
)

tuning_df.to_csv(
    OUT / "hyperparameter_tuning.csv",
    index=False
)

trained_models["Tuned Random Forest"] = best_rf

validation_results.append({
    "Model": "Tuned Random Forest",
    **calculate_scores(
        y_valid,
        best_rf.predict(X_valid)
    )
})

print("\nBest Random Forest configuration:")
print(tuning_df.iloc[0])


# ============================================================
# 8. SELECT MODEL USING VALIDATION MACRO F1
# ============================================================

validation_table = pd.DataFrame(
    validation_results
).sort_values(
    "macro_f1",
    ascending=False
)

validation_table.to_csv(
    OUT / "validation_model_comparison.csv",
    index=False
)

best_name = validation_table.iloc[0]["Model"]

best_model = trained_models[best_name]

print("\n" + "=" * 65)
print("SELECTED MODEL")
print("=" * 65)

print("Selected model:", best_name)
print("Validation macro F1:",
      round(validation_table.iloc[0]["macro_f1"], 4))


# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("FINAL TEST EVALUATION")
print("=" * 65)

test_predictions = best_model.predict(X_test)

test_scores = calculate_scores(
    y_test,
    test_predictions
)

print("\nFinal test scores:")

for metric, value in test_scores.items():
    print(f"{metric}: {value:.4f}")

report = classification_report(
    y_test,
    test_predictions,
    labels=LABELS,
    zero_division=0
)

print("\nDetailed classification report:")
print(report)

# Save classification report
(OUT / "classification_report_final.txt").write_text(
    report,
    encoding="utf-8"
)

# Save final metrics
pd.DataFrame([{
    "Selected Model": best_name,
    **test_scores
}]).to_csv(
    OUT / "final_model_metrics.csv",
    index=False
)

# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

fig, ax = plt.subplots(figsize=(8, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    test_predictions,
    labels=LABELS,
    display_labels=LABELS,
    cmap="Blues",
    values_format="d",
    ax=ax
)

ax.set_title(
    f"SafeRoad - {best_name} Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    OUT / "final_confusion_matrix.png",
    dpi=200
)

plt.close()

# ============================================================
# 11. BASELINE COMPARISON
# ============================================================

baseline_predictions = ["Slight"] * len(y_test)

baseline_scores = calculate_scores(
    y_test,
    baseline_predictions
)

comparison = pd.DataFrame([
    {
        "Model": "Always Predict Slight",
        **baseline_scores
    },
    {
        "Model": best_name,
        **test_scores
    }
])

comparison.to_csv(
    OUT / "baseline_comparison.csv",
    index=False
)

print("\nBaseline comparison:")
print(comparison.to_string(index=False))


# ============================================================
# 12. PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 65)
print("PERMUTATION FEATURE IMPORTANCE")
print("=" * 65)

# Use a sample of validation records for efficient computation.
importance_sample = X_valid.sample(
    n=min(5000, len(X_valid)),
    random_state=RANDOM_STATE
)

importance_labels = y_valid.loc[importance_sample.index]

importance_result = permutation_importance(
    best_model,
    importance_sample,
    importance_labels,
    scoring="f1_macro",
    n_repeats=3,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": importance_result.importances_mean,
    "Standard Deviation": importance_result.importances_std
}).sort_values(
    "Importance",
    ascending=False
)

print("\nFeature importance:")
print(importance_df.to_string(index=False))

importance_df.to_csv(
    OUT / "feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plot_data = importance_df.sort_values(
    "Importance",
    ascending=True
)

plt.barh(
    plot_data["Feature"],
    plot_data["Importance"],
    xerr=plot_data["Standard Deviation"]
)

plt.title("SafeRoad - Permutation Feature Importance")
plt.xlabel("Decrease in Validation Macro F1")
plt.ylabel("Input Feature")

plt.tight_layout()

plt.savefig(
    OUT / "feature_importance.png",
    dpi=200
)

plt.close()


# ============================================================
# 13. SAVE FINAL MODEL
# ============================================================

artifact = {
    "model": best_model,
    "name": best_name,
    "features": FEATURES,
    "categorical_features": CATEGORICAL,
    "numeric_features": NUMERIC,
    "labels": LABELS,
    "test_metrics": test_scores
}

joblib.dump(
    artifact,
    MODELS / "severity_model.joblib"
)

with open(
    MODELS / "model_information.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "project": "Project SafeRoad",
            "task": "Accident Severity Classification",
            "selected_model": best_name,
            "features": FEATURES,
            "labels": LABELS,
            "test_metrics": test_scores
        },
        file,
        indent=4
    )


# ============================================================
# 14. COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PROJECT SAFEROAD - CLASSIFICATION COMPLETED")
print("=" * 65)

print("Selected model:", best_name)
print("Test macro F1:", round(test_scores["macro_f1"], 4))
print("Test accuracy:", round(test_scores["accuracy"], 4))

print("\nSaved files:")
print("1. severity_model.joblib")
print("2. model_information.json")
print("3. final_model_metrics.csv")
print("4. final_confusion_matrix.png")
print("5. classification_report_final.txt")
print("6. feature_importance.csv")
print("7. feature_importance.png")
print("8. hyperparameter_tuning.csv")
print("9. validation_model_comparison.csv")
print("10. baseline_comparison.csv")

print("\nAll classification stages completed!")
