
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from src.features import build_features

print("TASK 8: SAVE AND VERIFY ETA PIPELINE")
print("====================================")

# Load data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

X_test = test.drop(columns=["delivery_time_min"])
y_test = test["delivery_time_min"]

# Training-only restaurant frequency counts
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

# Final ETA pipeline using Task 6 best parameters
eta_pipeline = Pipeline([
    ("build_features", FunctionTransformer(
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

# Train the pipeline
print("\nTraining final ETA pipeline...")
eta_pipeline.fit(X_train, y_train)

# Evaluate on test data
predictions = eta_pipeline.predict(X_test)
test_rmse = mean_squared_error(
    y_test, predictions
) ** 0.5

print("Test RMSE:", round(test_rmse, 3), "minutes")

# Save pipeline
Path("models").mkdir(exist_ok=True)

artifact_path = "models/eta_pipeline.joblib"
joblib.dump(eta_pipeline, artifact_path)

print("\nPipeline saved:", artifact_path)

# Load saved pipeline again
loaded_pipeline = joblib.load(artifact_path)

# Verify prediction after loading
sample_predictions = loaded_pipeline.predict(X_test.head(5))

print("\nVerification successful!")
print("Predictions for 5 test orders:")
print(sample_predictions)

print("\nTASK 8 COMPLETED")
