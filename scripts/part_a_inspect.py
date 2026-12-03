
import pandas as pd

# Load raw orders dataset
df = pd.read_csv("data/orders.csv")

print("DATASET SHAPE:")
print(df.shape)

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nCOLUMN INFORMATION:")
print(df.info())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nNUMERIC SUMMARY:")
print(df.describe())
