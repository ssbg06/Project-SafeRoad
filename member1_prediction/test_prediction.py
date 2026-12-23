
import pandas as pd
import joblib

# Load the trained Version 2 model
model = joblib.load("models/best_accident_prediction_model_v2.pkl")

# Input data with the exact training features
data = pd.DataFrame({
    "DayOfWeek": [6],
    "Month": [1],
    "DayOfYear": [1],
    "IsWeekend": [1],
    "Lag_1": [180],
    "Lag_7": [175],
    "Rolling_7": [170],
    "Rolling_30": [165]
})

# Predict accident count
prediction = model.predict(data)

print("\nPROJECT SAFEROAD")
print("------------------------------")
print("Predicted number of accidents:", round(prediction[0]))
print("------------------------------")
