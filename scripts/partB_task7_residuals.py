
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from src.features import build_features

# Load data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

X_test = test.drop(columns=["delivery_time_min"])
y_test = test["delivery_time_min"]

# Training-only frequency counts
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Feature columns
numeric_features = [
    "items", "order_value_inr", "distance_km", "rating",
    "avg_prep_min", "price_tier", "hour", "peak_hour",
    "hour_sin", "hour_cos", "restaurant_order_frequency",
    "distance_rain_interaction"
]

categorical_features = [
    "city", "weather", "payment_mode", "cuisine", "distance_band"
]

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Final Random Forest using Task 6 best parameters
model = Pipeline([
    ("features", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessing", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ))
])

# Fit only on training data
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Calculate residuals
residuals = y_test.to_numpy() - predictions

overall_rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("TASK 7: RESIDUAL ANALYSIS")
print("=========================")
print("Test RMSE:", round(overall_rmse, 3))
print("Mean residual:", round(np.mean(residuals), 3))
print("Residual standard deviation:", round(np.std(residuals), 3))

# Save residual data
residual_df = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": predictions,
    "residual": residuals
})

residual_df.to_csv(
    "reports/partB_task7_residuals.csv",
    index=False
)

# RMSE BY CITY
city_df = pd.DataFrame({
    "city": X_test["city"].reset_index(drop=True),
    "actual": y_test.reset_index(drop=True),
    "predicted": predictions
})

city_results = []

for city, group in city_df.groupby("city"):
    rmse = np.sqrt(
        mean_squared_error(group["actual"], group["predicted"])
    )

    city_results.append({
        "City": city,
        "Orders": len(group),
        "RMSE": round(rmse, 3)
    })

city_results_df = pd.DataFrame(city_results)

print("\nCITY-LEVEL RMSE")
print(city_results_df.to_string(index=False))

city_results_df.to_csv(
    "reports/partB_task7_city_rmse.csv",
    index=False
)

# Segment-level RMSE by delivery distance
distance = X_test["distance_km"].reset_index(drop=True)

segment_df = pd.DataFrame({
    "distance_km": distance,
    "actual": y_test.reset_index(drop=True),
    "predicted": predictions
})

segment_df["distance_segment"] = pd.cut(
    segment_df["distance_km"],
    bins=[-np.inf, 3, 7, np.inf],
    labels=["Short (<=3 km)", "Medium (3-7 km)", "Long (>7 km)"]
)

segment_results = []

for segment, group in segment_df.groupby(
    "distance_segment", observed=True
):
    rmse = np.sqrt(
        mean_squared_error(group["actual"], group["predicted"])
    )

    segment_results.append({
        "Distance Segment": segment,
        "Orders": len(group),
        "RMSE": round(rmse, 3)
    })

segment_results_df = pd.DataFrame(segment_results)

print("\nSEGMENT-LEVEL RMSE")
print(segment_results_df.to_string(index=False))

segment_results_df.to_csv(
    "reports/partB_task7_segment_rmse.csv",
    index=False
)

# MISSING DISTANCE ANALYSIS
missing_distance = segment_df["distance_km"].isna()

missing_group = segment_df[missing_distance]

if len(missing_group) > 0:
    missing_rmse = np.sqrt(
        mean_squared_error(
            missing_group["actual"],
            missing_group["predicted"]
        )
    )

    missing_residual_std = np.std(
        missing_group["actual"] - missing_group["predicted"]
    )

    print("\nMISSING DISTANCE ANALYSIS")
    print("Orders:", len(missing_group))
    print("RMSE:", round(missing_rmse, 3))
    print("Residual standard deviation:", round(missing_residual_std, 3))

    pd.DataFrame([{
        "Orders": len(missing_group),
        "RMSE": round(missing_rmse, 3),
        "Residual_Std": round(missing_residual_std, 3)
    }]).to_csv(
        "reports/partB_task7_missing_distance.csv",
        index=False
    )
else:
    print("\nNo missing distance values in test data.")

print("\nResidual report saved.")
print("Segment RMSE report saved.")
print("TASK 7 COMPLETED")
