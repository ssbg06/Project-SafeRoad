
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("data/dftRoadSafety_Accidents_2016.csv")

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

# 2. Data preprocessing
df["Date"] = pd.to_datetime(
    df["Date"], dayfirst=True, errors="coerce"
)

df = df.dropna(subset=["Date"])

# 3. Aggregate accidents by date
daily = df.groupby("Date").size().reset_index(name="Accident_Count")

# Include dates with zero accidents
all_dates = pd.date_range(
    start=daily["Date"].min(),
    end=daily["Date"].max(),
    freq="D"
)

daily = (
    daily.set_index("Date")
    .reindex(all_dates, fill_value=0)
    .rename_axis("Date")
    .reset_index()
)

print("\nDaily accident data:")
print(daily.head())
print("Daily records:", len(daily))

# 4. Feature engineering
daily["Year"] = daily["Date"].dt.year
daily["Month"] = daily["Date"].dt.month
daily["Day"] = daily["Date"].dt.day
daily["DayOfWeek"] = daily["Date"].dt.dayofweek
daily["DayOfYear"] = daily["Date"].dt.dayofyear
daily["IsWeekend"] = (daily["DayOfWeek"] >= 5).astype(int)

features = [
    "Year", "Month", "Day",
    "DayOfWeek", "DayOfYear", "IsWeekend"
]

X = daily[features]
y = daily["Accident_Count"]

# 5. Chronological train-test split
split_index = int(len(daily) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Create regression models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=5,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42
    )
}

# 7. Train and evaluate models
results = []
predictions = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("\n", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# 8. Compare model performance
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select model with lowest RMSE
best_model_name = results_df.loc[
    results_df["RMSE"].idxmin(), "Model"
]

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# 9. Create results folder
os.makedirs("member1_prediction/results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save comparison results
results_df.to_csv(
    "member1_prediction/results/model_comparison.csv",
    index=False
)

# Save best model
joblib.dump(
    best_model,
    "models/best_accident_prediction_model.pkl"
)

# 10. Actual vs predicted graph
plt.figure(figsize=(12, 5))

plt.plot(
    daily["Date"].iloc[split_index:],
    y_test,
    label="Actual Accidents"
)

plt.plot(
    daily["Date"].iloc[split_index:],
    predictions[best_model_name],
    label="Predicted Accidents"
)

plt.title("Actual vs Predicted Daily Road Accidents")
plt.xlabel("Date")
plt.ylabel("Number of Accidents")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "member1_prediction/results/actual_vs_predicted.png"
)
plt.show()

# 11. Model comparison graph
plt.figure(figsize=(9, 5))

plt.bar(results_df["Model"], results_df["RMSE"])
plt.title("Regression Model Comparison")
plt.xlabel("Regression Models")
plt.ylabel("RMSE (Lower is Better)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "member1_prediction/results/model_comparison.png"
)
plt.show()

print("\nProject completed successfully!")
print("Best model saved in models folder.")
print("Graphs and results saved in member1_prediction/results.")
