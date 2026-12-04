
import pandas as pd
import numpy as np

# 1. Load the same imputed training data used in Task 5
df = pd.read_csv("data/train_imputed.csv")

# 2. Convert columns into NumPy arrays
delivery = df["delivery_time_min"].to_numpy(dtype=float)
cities = df["city"].to_numpy()
weather = df["weather"].to_numpy()

city_names = np.array(sorted(df["city"].unique()))
weather_names = np.array(sorted(df["weather"].unique()))

# 3. NumPy calculation: percentage above 60 by city
numpy_percentages = np.array([
    np.mean((cities == city) & (delivery > 60)) /
    np.mean(cities == city) * 100
    for city in city_names
])

# 4. NumPy calculation: 5 x 3 mean delivery time matrix
numpy_matrix = np.array([
    [
        delivery[(cities == city) & (weather == condition)].mean()
        for condition in weather_names
    ]
    for city in city_names
])

# 5. Load Pandas results from Task 5
pandas_percentage = pd.read_csv(
    "reports/city_late_delivery_percentage.csv"
)

pandas_summary = pd.read_csv(
    "reports/city_weather_summary.csv"
)

# 6. Match Pandas percentage results to NumPy city order
pandas_percentages = (
    pandas_percentage.set_index("city")
    .loc[city_names, "percentage_above_60"]
    .to_numpy()
)

# 7. Match Pandas matrix to NumPy city/weather order
pandas_matrix = (
    pandas_summary.pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time_min"
    )
    .reindex(index=city_names, columns=weather_names)
    .to_numpy()
)

# 8. Assert both calculations agree within 1e-6
percentage_difference = np.max(
    np.abs(numpy_percentages - pandas_percentages)
)

matrix_difference = np.max(
    np.abs(numpy_matrix - pandas_matrix)
)

assert percentage_difference < 1e-6
assert matrix_difference < 1e-6

# 9. Display results
print("CITY ORDER:", city_names)
print("WEATHER ORDER:", weather_names)

print("\nNUMPY PERCENTAGE ABOVE 60 BY CITY:")
print(numpy_percentages)

print("\nNUMPY 5 x 3 MEAN DELIVERY TIME MATRIX:")
print(numpy_matrix)

print("\nMaximum percentage difference:", percentage_difference)
print("Maximum matrix difference:", matrix_difference)

print("\nTASK 6 COMPLETED SUCCESSFULLY!")
