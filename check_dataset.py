import pandas as pd

df = pd.read_csv("data/dftRoadSafety_Accidents_2016.csv")

print("Dataset loaded successfully!")
print("\nDataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())