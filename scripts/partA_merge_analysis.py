
import pandas as pd

# 1. Load the three datasets
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

print("Original training rows:", len(train))

# 2. Merge restaurants using restaurant_id
merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)

# 3. Remove duplicate city column from customers
customers = customers.drop(columns=["city"])

# 4. Merge customers using customer_id
merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)

# 5. Check merge results
print("\nRESTAURANT MERGE:")
print(merged["_merge_restaurant"].value_counts())

print("\nCUSTOMER MERGE:")
print(merged["_merge_customer"].value_counts())
print(
    "Unmatched restaurants:",
    (merged["_merge_restaurant"] != "both").sum()
)

print(
    "Unmatched customers:",
    (merged["_merge_customer"] != "both").sum()
)

assert (merged["_merge_restaurant"] == "both").all()
assert (merged["_merge_customer"] == "both").all()
assert len(merged) == len(train)

print("\nBoth merges passed!")

# 6. Table A: City and weather summary
table_a = merged.groupby(
    ["city", "weather"]
).agg(
    mean_delivery_time_min=("delivery_time_min", "mean"),
    order_count=("order_id", "count"),
    cancellation_rate=("cancelled", "mean")
).reset_index()

# 7. Table B: Percentage of orders above 60 minutes
table_b = merged.groupby("city").agg(
    percentage_above_60=(
        "delivery_time_min",
        lambda x: (x > 60).mean() * 100
    )
).reset_index()

# 8. Save results
table_a.to_csv("reports/city_weather_summary.csv", index=False)
table_b.to_csv("reports/city_late_delivery_percentage.csv", index=False)

print("\nTABLE A: CITY AND WEATHER SUMMARY")
print(table_a)

print("\nTABLE B: CITY LATE DELIVERY PERCENTAGE")
print(table_b)

print("\nTASK 5 COMPLETED!")
