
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

# 2. Convert date
df["Date"] = pd.to_datetime(
    df["Date"], dayfirst=True, errors="coerce"
)
df = df.dropna(subset=["Date"])

# 3. Calculate daily accidents
daily = df.groupby("Date").size().rename("Accident_Count")

all_dates = pd.date_range(
    daily.index.min(), daily.index.max(), freq="D"
)

daily = daily.reindex(all_dates, fill_value=0)
daily.index.name = "Date"
daily = daily.reset_index()

# 4. Feature engineering
daily["DayOfWeek"] = daily["Date"].dt.dayofweek
daily["Month"] = daily["Date"].dt.month
daily["DayOfYear"] = daily["Date"].dt.dayofyear
daily["IsWeekend"] = (daily["DayOfWeek"] >= 5).astype(int)

# Historical accident features
daily["Lag_1"] = daily["Accident_Count"].shift(1)
daily["Lag_7"] = daily["Accident_Count"].shift(7)

daily["Rolling_7"] = (
    daily["Accident_Count"].shift(1).rolling(7).mean()
)

daily["Rolling_30"] = (
    daily["Accident_Count"].shift(1).rolling(30).mean()
)

# Remove rows without historical features
daily = daily.dropna().reset_index(drop=True)

# 5. Select features and target
features = [
    "DayOfWeek", "Month", "DayOfYear", "IsWeekend",
    "Lag_1", "Lag_7", "Rolling_7", "Rolling_30"
]

X = daily[features]
y = daily["Accident_Count"]

# 6. Chronological train-test split
split_index = int(len(daily) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 7. Define models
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

# 8. Train and evaluate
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

# 9. Compare models
results_df = pd.DataFrame(results)

print("\nVERSION 2 MODEL COMPARISON")
print(results_df.to_string(index=False))

best_model_name = results_df.loc[
    results_df["RMSE"].idxmin(), "Model"
]

best_model = models[best_model_name]

print("\nBest Version 2 Model:", best_model_name)

# 10. Save results
os.makedirs("member1_prediction/results", exist_ok=True)
os.makedirs("models", exist_ok=True)

results_df.to_csv(
    "member1_prediction/results/model_comparison_v2.csv",
    index=False
)

joblib.dump(
    best_model,
    "models/best_accident_prediction_model_v2.pkl"
)

# 11. Actual vs predicted graph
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

plt.title("Version 2: Actual vs Predicted Accidents")
plt.xlabel("Date")
plt.ylabel("Daily Accident Count")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "member1_prediction/results/actual_vs_predicted_v2.png"
)
plt.show()

# 12. Model comparison graph
plt.figure(figsize=(9, 5))

plt.bar(results_df["Model"], results_df["RMSE"])
plt.title("Version 2 Regression Model Comparison")
plt.ylabel("RMSE (Lower is Better)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "member1_prediction/results/model_comparison_v2.png"
)
plt.show()

print("\nVersion 2 completed successfully!")
