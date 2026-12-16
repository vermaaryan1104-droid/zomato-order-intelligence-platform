
import pandas as pd
from src.cleaning import clean_orders

# Load raw dataset
df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
print("Negative distances:", (df["distance_km"] < 0).sum())
print("Zero distances:", (df["distance_km"] == 0).sum())
print("Missing distances:", df["distance_km"].isna().sum())
print("Zero items:", (df["items"] == 0).sum())
print("Negative items:", (df["items"] < 0).sum())
print("Missing items:", df["items"].isna().sum())
print("RAW DATA ROWS:", len(df))

# Clean dataset
cleaned_df, audit = clean_orders(df)
# TASK 3: ASSERTION CHECKS

assert len(cleaned_df) == 11960, "Incorrect row count"

assert not cleaned_df.duplicated().any(), "Duplicate rows found"

assert set(cleaned_df["city"].dropna().unique()) == {
    "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
}, "City names are incorrect"

assert cleaned_df["items"].ge(1).all(), "Invalid items found"
assert pd.api.types.is_numeric_dtype(cleaned_df["order_value_inr"]), \
    "Order value is not numeric"

assert cleaned_df["distance_km"].dropna().gt(0).all(), "Invalid distance found"

assert cleaned_df["order_ts"].notna().all(), "Invalid dates found"

# CHECK DATE RANGE
dates = pd.to_datetime(
    cleaned_df["order_ts"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

print("\nDATE CHECK")
print("Minimum date:", dates.min())
print("Maximum date:", dates.max())

invalid_dates = cleaned_df[
    (dates < "2026-01-01") |
    (dates > "2026-04-30 23:59:59") |
    (dates.isna())
]

print("\nDates outside expected range:")
print(invalid_dates[["order_id", "order_ts"]].head(20))
print("Number of invalid dates:", len(invalid_dates))
assert dates.min() >= pd.Timestamp("2026-01-01")
assert dates.max() <= pd.Timestamp("2026-04-30 23:59:59")
assert dates.notna().all()

print("DATE RANGE ASSERTIONS PASSED!")

print("TASK 3: ALL ASSERTION CHECKS PASSED!")

# Display cleaning report
print("\nCLEANING AUDIT REPORT")

for step in audit:
    print("\nStep:", step["step"])
    print("Rows:", step["rows"])
    print("Missing cells:", step["missing_cells"])

# Save cleaned data
cleaned_df.to_csv("data/orders_cleaned.csv", index=False)

print("\nFINAL CLEANED ROWS:", len(cleaned_df))
print("Cleaning completed successfully!")
pd.DataFrame(audit).to_csv("reports/cleaning_audit.csv", index=False)
print("Audit report saved successfully!")
# Create required Markdown audit report
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("# Part A Data Cleaning Audit\n\n")
    f.write("| Stage | Rows | Missing Cells |\n")
    f.write("|---|---:|---:|\n")
    raw_missing_cells = int(
    df[["distance_km", "prep_time_min", "rider_load", "weather"]]
    .isna()
    .sum()
    .sum()
    )
    f.write(f"| Raw data | {len(df)} | {raw_missing_cells} |\n")
    for step in audit:
        f.write(
            f"| {step['step']} | {step['rows']} "
            f"| {step['missing_cells']} |\n"
        )

    f.write("\n## Final validation\n")
    f.write("- Final cleaned rows: 11960\n")
    f.write("- Task 3 assertions: PASSED\n")
    f.write("- Date range assertions: PASSED\n")

print("Markdown audit report saved!")