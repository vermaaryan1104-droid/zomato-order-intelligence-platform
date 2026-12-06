
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor

from src.features import build_features

# Load training data
train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

# Build restaurant frequency counts using training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Features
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

# Complete pipeline
pipeline = Pipeline([
    ("features", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessing", preprocessor),
    ("model", RandomForestRegressor(random_state=42, n_jobs=-1))
])

# Hyperparameter search
parameters = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [10, 20, None],
    "model__min_samples_split": [2, 5]
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

search = GridSearchCV(
    pipeline,
    parameters,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=1
)

print("TASK 6: RANDOM FOREST HYPERPARAMETER TUNING")
print("===========================================")

search.fit(X_train, y_train)

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation RMSE:")
print(round(-search.best_score_, 3))

# Save experiment log
experiment = pd.DataFrame([{
    "Model": "Random Forest",
    "Best Parameters": str(search.best_params_),
    "Best CV RMSE": round(-search.best_score_, 3),
    "CV Folds": 5
}])

experiment.to_csv(
    "reports/partB_task6_experiment_log.csv",
    index=False
)

print("\nExperiment log saved.")
print("TASK 6 TUNING COMPLETED")
