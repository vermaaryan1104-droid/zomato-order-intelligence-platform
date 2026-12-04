
import pandas as pd

# Load cleaned data
df = pd.read_csv("data/orders_cleaned.csv")

print("STATISTICAL ANALYSIS")
print("====================")

# 1. Dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Information:")
print(df.info())

# 2. Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all").T)

# 3. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Numerical column analysis
numeric_columns = df.select_dtypes(include="number").columns

print("\nNumerical Column Averages:")
print(df[numeric_columns].mean())

# 5. Save statistical report
df.describe(include="all").T.to_csv(
    "reports/statistical_summary.csv"
)

df.isnull().sum().to_csv(
    "reports/missing_values.csv"
)

print("\nStatistical reports saved successfully!")
# 6. Stratified Train-Test Split
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["cancelled"]
)

print("\nSTRATIFIED TRAIN-TEST SPLIT")
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))

# 7. Outlier Detection using Training Data
Q1 = train_df["order_value_inr"].quantile(0.25)
Q3 = train_df["order_value_inr"].quantile(0.75)
IQR = Q3 - Q1

lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR

train_df["is_value_outlier"] = (
    (train_df["order_value_inr"] < lower_fence) |
    (train_df["order_value_inr"] > upper_fence)
)

test_df["is_value_outlier"] = (
    (test_df["order_value_inr"] < lower_fence) |
    (test_df["order_value_inr"] > upper_fence)
)

# Save datasets with missing values
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

# 8. Imputation using training data only
train_imputed = train_df.copy()
test_imputed = test_df.copy()

numeric_cols = train_df.select_dtypes(include="number").columns
categorical_cols = train_df.select_dtypes(
    include=["object", "string"]
).columns

for col in numeric_cols:
    median_value = train_df[col].median()
    train_imputed[col] = train_imputed[col].fillna(median_value)
    test_imputed[col] = test_imputed[col].fillna(median_value)

for col in categorical_cols:
    mode_value = train_df[col].mode(dropna=True).iloc[0]
    train_imputed[col] = train_imputed[col].fillna(mode_value)
    test_imputed[col] = test_imputed[col].fillna(mode_value)

# Save imputed datasets
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("\nTASK 4 COMPLETED")
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("Training outliers:", train_df["is_value_outlier"].sum())
print("Testing outliers:", test_df["is_value_outlier"].sum())
print("Missing values after imputation:")
print(train_imputed.isna().sum().sum())
print(test_imputed.isna().sum().sum())