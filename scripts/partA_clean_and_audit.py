
import pandas as pd
from src.cleaning import clean_orders

# Load raw dataset
df = pd.read_csv("data/orders.csv")

print("RAW DATA ROWS:", len(df))

# Clean dataset
cleaned_df, audit = clean_orders(df)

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
