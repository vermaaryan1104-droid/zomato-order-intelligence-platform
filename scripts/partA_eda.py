
import pandas as pd
import numpy as np

# 1. Load training data and original raw data
train = pd.read_csv("data/train.csv")
raw = pd.read_csv("data/orders.csv")

print("TASK 7: EXPLORATORY DATA ANALYSIS")

# 2. Skewness before and after log transformation
print("\nSKEWNESS ANALYSIS")

for col in ["delivery_time_min", "order_value_inr"]:
    values = train[col].dropna()

    before = values.skew()
    after = np.log1p(values).skew()

    print(f"\n{col}")
    print("Before log:", before)
    print("After log:", after)

# 3. Three features most correlated with delivery time
print("\nTOP 3 CORRELATED FEATURES")

numeric = train.select_dtypes(include="number")

correlations = (
    numeric.corr()["delivery_time_min"]
    .drop("delivery_time_min")
    .dropna()
)

top_three = correlations.abs().nlargest(3).index
top_correlations = correlations.loc[top_three]

print(top_correlations)

# 4. Data quality checks

# Accuracy
accuracy_items = int((raw["items"] <= 0).sum())
accuracy_distance = int((raw["distance_km"] < 0).sum())

# Completeness
missing_cells = int(raw.isna().sum().sum())
text_na = int(
    raw.select_dtypes(include="object")
    .apply(lambda col: col.astype(str).str.strip().str.upper().eq("NA").sum())
    .sum()
)

# Consistency
date_text = raw["order_ts"].astype(str)
mixed_date_formats = int(
    date_text.str.contains("/", na=False).sum()
)

city_values = raw["city"].dropna().astype(str)
city_inconsistencies = int(
    (city_values != city_values.str.strip().str.title()).sum()
)

order_values_text = int(
    pd.to_numeric(
        raw["order_value_inr"].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("INR", "", regex=False)
        .str.strip(),
        errors="coerce"
    ).isna().sum()
)

# Timeliness
date_text = raw["order_ts"].astype(str)

dates_iso = pd.to_datetime(
    date_text,
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

dates_dmy = pd.to_datetime(
    date_text,
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

dates = dates_iso.fillna(dates_dmy)

outside_window = int(
    (
        (dates < pd.Timestamp("2026-01-01")) |
        (dates > pd.Timestamp("2026-04-30 23:59:59")) |
        dates.isna()
    ).sum()
)

# 5. Create Markdown report
report = f"""# Task 7 - Exploratory Data Analysis

## 1. Skewness Analysis

| Feature | Before Log | After Log |
|---|---:|---:|
| delivery_time_min | {train['delivery_time_min'].skew():.6f} | {np.log1p(train['delivery_time_min']).skew():.6f} |
| order_value_inr | {train['order_value_inr'].skew():.6f} | {np.log1p(train['order_value_inr']).skew():.6f} |

## 2. Three Features Most Correlated with Delivery Time

| Feature | Correlation Coefficient |
|---|---:|
"""

for feature, coefficient in top_correlations.items():
    report += f"| {feature} | {coefficient:.6f} |\n"

report += f"""
## 3. Data Quality Table

| Dimension | Check | Finding |
|---|---|---|
| Accuracy | Items equal to zero or negative | {accuracy_items} rows |
| Accuracy | Negative distances | {accuracy_distance} rows |
| Completeness | Missing cells in raw dataset (including duplicates) | {missing_cells} |
| Completeness | Text NA values | {text_na} |
| Consistency | Dates in DD/MM/YYYY format | {mixed_date_formats} rows |
| Consistency | City spelling/case differences | {city_inconsistencies} rows |
| Consistency | Order values not convertible to numbers | {order_values_text} rows |
| Timeliness | Dates outside expected window or invalid | {outside_window} rows |
"""

report += """
## 4. Data Cleaning Actions and Their Impact

| Data Quality Issue | Cleaning Action |
|---|---|
| Duplicate orders | Removed duplicate records |
| Missing values | Used training medians and modes for imputation |
| Inconsistent text | Standardised text values |
| Mixed date formats | Converted dates using explicit formats |
| Invalid distances | Removed negative distances |
| Invalid item counts | Removed zero or negative items |
| Invalid order values | Converted values into numeric format |
"""
with open("reports/partA_eda_report.md", "w", encoding="utf-8") as file:
    file.write(report)

print("\nEDA report saved: reports/partA_eda_report.md")
print("\nTASK 7 ANALYSIS COMPLETED!")
