
# PROJECT SAFEROAD
## Member 1 – Accident Trend Prediction

---

## 1. Introduction

Project SafeRoad is a road accident analysis project developed using Python and Machine Learning.

The main objective of Member 1 is to analyse historical road accident data and predict the daily number of road accidents.

The project uses the UK Road Safety Dataset for the year 2016.

## 2. Objectives

- Analyse daily road accident trends.
- Identify patterns in accident occurrences.
- Develop machine learning models to predict daily accident counts.
- Compare different regression algorithms.
- Identify the best-performing prediction model.

## 3. Dataset Description

The project uses the UK Road Safety Dataset for 2016.

Main dataset file:
`dftRoadSafety_Accidents_2016.csv`

The dataset contains 136,621 accident records and includes information such as:

- Accident date and time
- Accident severity
- Number of vehicles
- Number of casualties
- Road type
- Speed limit
- Weather conditions
- Light conditions
- Road surface conditions
- Location coordinates

## 4. Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the dataset using Pandas.
2. Converted the Date column into datetime format.
3. Grouped accident records by date.
4. Calculated the total number of accidents for each day.
5. Created a continuous daily date range.
6. Filled missing daily accident counts with zero.
7. Prepared input features for machine learning.

## 5. Feature Engineering

### Version 1 Features

The following calendar-based features were used:

- Year
- Month
- Day
- DayOfWeek
- DayOfYear
- IsWeekend

### Version 2 Features

Version 2 included calendar features and historical accident information.

- DayOfWeek
- Month
- DayOfYear
- IsWeekend
- Lag_1 – Accident count from the previous day.
- Lag_7 – Accident count from seven days earlier.
- Rolling_7 – Average accident count over the previous seven days.
- Rolling_30 – Average accident count over the previous thirty days.

Historical features were shifted to use previous days' information rather than the current day's accident count.

## 6. Machine Learning Algorithms

Three regression algorithms were implemented.

### 6.1 Linear Regression

Linear Regression is a supervised machine learning algorithm that predicts numerical values by learning the relationship between input features and the target variable.

### 6.2 Decision Tree Regression

Decision Tree Regression predicts numerical values by dividing data into smaller groups using decision rules.

### 6.3 Random Forest Regression

Random Forest Regression combines multiple decision trees and uses their predictions to produce the final result.

## 7. Model Training

The dataset was divided chronologically:

- 80% – Training data
- 20% – Testing data

A chronological split was used to maintain the time order of accident records.

All three regression algorithms were trained and tested.

## 8. Model Evaluation Metrics

The models were evaluated using three performance metrics.

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted values. Lower values indicate better performance.

### Root Mean Squared Error (RMSE)

Measures prediction error while giving greater importance to larger errors. Lower values indicate better performance.

### R² Score

Measures how much variation in the target variable is explained by the model. Higher values generally indicate better performance.

## 9. Version 1 Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 55.34 | 72.17 | 0.3477 |
| Decision Tree | 59.55 | 74.38 | 0.3070 |
| Random Forest | 56.99 | 73.34 | 0.3264 |

Linear Regression performed best in Version 1.

## 10. Version 2 Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 46.97 | 59.71 | 0.5721 |
| Decision Tree | 52.91 | 66.79 | 0.4645 |
| Random Forest | 55.31 | 68.89 | 0.4303 |

Linear Regression performed best in Version 2 as well.

## 11. Comparison Between Version 1 and Version 2

| Metric | Version 1 | Version 2 |
|---|---:|---:|
| MAE | 55.34 | 46.97 |
| RMSE | 72.17 | 59.71 |
| R² | 0.3477 | 0.5721 |

Version 2 performed better because it included historical accident information through lag and rolling features.

The MAE and RMSE decreased, while the R² score increased.

The test periods differ slightly because Version 2 requires previous accident records to calculate historical features.

## 12. Best Model Selection

Linear Regression was selected as the best-performing model because it achieved:

- Lowest MAE: 46.97
- Lowest RMSE: 59.71
- Highest R² Score: 0.5721

The trained Version 2 model was saved for future prediction.

Model file:
`best_accident_prediction_model_v2.pkl`

## 13. Prediction Testing

A separate Python program named `test_prediction.py` was created to test the saved model.

The program:

1. Loads the saved Version 2 model.
2. Accepts sample input features.
3. Generates a daily accident-count prediction.
4. Displays the predicted result.

A sample test produced the prediction:

**Predicted number of accidents: 216**

This is a demonstration using sample inputs, not a verified future accident count.

## 14. Project Files

Important files developed by Member 1:

- `accident_prediction.py`
- `accident_prediction_v2.py`
- `test_prediction.py`
- `model_comparison.csv`
- `model_comparison_v2.csv`
- `actual_vs_predicted_v2.png`
- `model_comparison_v2.png`
- `best_accident_prediction_model.pkl`
- `best_accident_prediction_model_v2.pkl`

## 15. Tools and Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- VS Code
- Streamlit

## 16. Conclusion

The Accident Trend Prediction module analyses historical UK road accident records and predicts daily accident counts using machine learning.

Three regression algorithms were implemented and compared.

Version 2 improved prediction performance by incorporating historical accident information.

Linear Regression achieved the best results among the three models, with an MAE of 46.97, RMSE of 59.71 and R² score of 0.5721.

The project demonstrates how historical accident data and machine learning can be used to study road accident trends and support road safety analysis.

The model is based on UK 2016 data and requires further validation before being applied to other locations or periods.
