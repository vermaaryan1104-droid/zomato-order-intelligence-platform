
import json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

from src.features import build_features
from xgboost import XGBRegressor

# Load data
train = pd.read_csv("data/train.csv")

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

# Shared ETA validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

freq_counts = X_train["restaurant_id"].value_counts().to_dict()

numeric_features = [
    "items", "order_value_inr", "distance_km", "rating",
    "avg_prep_min", "price_tier", "hour", "peak_hour",
    "hour_sin", "hour_cos", "restaurant_order_frequency",
    "rain_indicator", "distance_rain_interaction"
]

categorical_features = [
    "city", "weather", "payment_mode", "cuisine", "distance_band"
]

def create_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

def create_model(model):
    return Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessing", create_preprocessor()),
        ("model", model)
    ])

print("TASK 5: TREE-BASED MODELS")
print("=========================")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))

# -------------------------------------------------
# 1. Random Forest with OOB score
# -------------------------------------------------

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

rf_pipeline = create_model(rf)
rf_pipeline.fit(X_train, y_train)

rf_val_pred = rf_pipeline.predict(X_val)
rf_val_rmse = np.sqrt(mean_squared_error(y_val, rf_val_pred))
rf_val_r2 = r2_score(y_val, rf_val_pred)

# OOB R2 from the fitted forest
rf_oob_r2 = rf_pipeline.named_steps["model"].oob_score_

print("\nRANDOM FOREST")
print("Validation RMSE:", round(rf_val_rmse, 4))
print("Validation R2:", round(rf_val_r2, 4))
print("OOB R2:", round(rf_oob_r2, 4))

pd.DataFrame([{
    "oob_r2": rf_oob_r2,
    "validation_r2": rf_val_r2,
    "validation_rmse": rf_val_rmse
}]).to_csv("reports/partB_oob_vs_validation.csv", index=False)

# -------------------------------------------------
# 2. Random Forest impurity importance
# -------------------------------------------------

feature_names = rf_pipeline.named_steps[
    "preprocessing"
].get_feature_names_out()

impurity_values = rf_pipeline.named_steps[
    "model"
].feature_importances_

impurity_df = pd.DataFrame({
    "feature": feature_names,
    "impurity_importance": impurity_values
}).sort_values("impurity_importance", ascending=False)

impurity_df.to_csv(
    "reports/partB_random_forest_importance.csv",
    index=False
)

print("\nTOP 5 IMPURITY IMPORTANCE")
print(impurity_df.head(5).to_string(index=False))

# -------------------------------------------------
# 3. Random Forest permutation importance
# -------------------------------------------------

permutation = permutation_importance(
    rf_pipeline,
    X_val,
    y_val,
    n_repeats=5,
    random_state=42,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "feature": X.columns,
    "permutation_importance": permutation.importances_mean
}).sort_values("permutation_importance", ascending=False)

permutation_df.to_csv(
    "reports/partB_random_forest_permutation_importance.csv",
    index=False
)

print("\nTOP 5 PERMUTATION IMPORTANCE")
print(permutation_df.head(5).to_string(index=False))

# -------------------------------------------------
# 4. XGBoost with early stopping
# -------------------------------------------------

# Fit preprocessing only on training data
feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

X_train_features = feature_transformer.transform(X_train)
X_val_features = feature_transformer.transform(X_val)

preprocessor = create_preprocessor()

X_train_processed = preprocessor.fit_transform(X_train_features)
X_val_processed = preprocessor.transform(X_val_features)

xgb = XGBRegressor(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1
)

xgb.fit(
    X_train_processed,
    y_train,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_val_pred = xgb.predict(
    X_val_processed,
    iteration_range=(0, xgb.best_iteration + 1)
)

xgb_val_rmse = np.sqrt(mean_squared_error(y_val, xgb_val_pred))
xgb_val_r2 = r2_score(y_val, xgb_val_pred)

print("\nXGBOOST")
print("Best iteration:", xgb.best_iteration)
print("Validation RMSE:", round(xgb_val_rmse, 4))
print("Validation R2:", round(xgb_val_r2, 4))

# Save XGBoost feature importance
xgb_importance_df = pd.DataFrame({
    "feature": preprocessor.get_feature_names_out(),
    "importance": xgb.feature_importances_
}).sort_values("importance", ascending=False)

xgb_importance_df.to_csv(
    "reports/partB_xgboost_importance.csv",
    index=False
)

# -------------------------------------------------
# 5. Five-fold CV comparison
# No early stopping inside cross-validation
# -------------------------------------------------

cv = KFold(n_splits=5, shuffle=True, random_state=42)

cv_models = {
    "Random Forest": create_model(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        )
    ),
    "XGBoost": create_model(
        XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    )
}

cv_results = []

for name, model in cv_models.items():
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    rmse_scores = -scores

    cv_results.append({
        "model": name,
        "mean_rmse": rmse_scores.mean(),
        "std_rmse": rmse_scores.std()
    })

    print(f"\n{name} CV fold RMSE:", rmse_scores.round(3))
    print("Mean CV RMSE:", round(rmse_scores.mean(), 4))
    print("CV standard deviation:", round(rmse_scores.std(), 4))

pd.DataFrame(cv_results).to_csv(
    "reports/partB_task5_tree_results.csv",
    index=False
)

print("\nTask 5 results saved successfully.")
print("TASK 5 COMPLETED")
