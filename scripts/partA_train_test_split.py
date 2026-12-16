
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Project folders
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Load cleaned data
df = pd.read_csv(DATA_DIR / "orders_cleaned.csv")

# 1. Split data: 80% train, 20% test
train, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["cancelled"]
)

train = train.copy()
test = test.copy()

# 2. Calculate IQR limits from training data only
q1 = train["order_value_inr"].quantile(0.25)
q3 = train["order_value_inr"].quantile(0.75)
iqr = q3 - q1

lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

# Apply the same training limits to both datasets
train["is_value_outlier"] = (
    (train["order_value_inr"] < lower_fence) |
    (train["order_value_inr"] > upper_fence)
)

test["is_value_outlier"] = (
    (test["order_value_inr"] < lower_fence) |
    (test["order_value_inr"] > upper_fence)
)

# 3. Save original splits before imputation
train.to_csv(DATA_DIR / "train_verified.csv", index=False)
test.to_csv(DATA_DIR / "test_verified.csv", index=False)

# 4. Calculate numeric medians using training data only
numeric_cols = [
    "distance_km",
    "prep_time_min",
    "rider_load"
]

numeric_medians = train[numeric_cols].median()

# 5. Calculate weather mode using training data only
weather_mode = train["weather"].mode().iloc[0]

# 6. Impute both datasets using training values
train_imputed = train.copy()
test_imputed = test.copy()

for col in numeric_cols:
    train_imputed[col] = train_imputed[col].fillna(numeric_medians[col])
    test_imputed[col] = test_imputed[col].fillna(numeric_medians[col])

train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)

# 7. Assertions
assert len(train) == 9568
assert len(test) == 2392

assert train.is_value_outlier.notna().all()
assert test.is_value_outlier.notna().all()

assert train_imputed.isna().sum().sum() == 0
assert test_imputed.isna().sum().sum() == 0

# 8. Save imputed verification files
train_imputed.to_csv(DATA_DIR / "train_imputed_verified.csv", index=False)
test_imputed.to_csv(DATA_DIR / "test_imputed_verified.csv", index=False)

# 9. Print results
print("PART A TASK 4 COMPLETED")
print("----------------------")
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("IQR lower fence:", lower_fence)
print("IQR upper fence:", upper_fence)
print("Training outliers:", train["is_value_outlier"].sum())
print("Testing outliers:", test["is_value_outlier"].sum())
print("Numeric medians:")
print(numeric_medians)
print("Weather mode:", weather_mode)
print("Missing values in imputed train:", train_imputed.isna().sum().sum())
print("Missing values in imputed test:", test_imputed.isna().sum().sum())
print("Verification files saved successfully.")
