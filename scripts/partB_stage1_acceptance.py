
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder, FunctionTransformer
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, KFold, cross_val_score
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

from src.features import build_features

Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

print("STAGE 1 ACCEPTANCE EVIDENCE")
print("==========================")

# --------------------------------------------------
# 1. LOAD DATA AND CREATE COMMON VALIDATION SPLIT
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

target = "delivery_time_min"

X = train.drop(columns=[target])
y = train[target]

X_test = test.drop(columns=[target])
y_test = test[target]

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

data_hash = hashlib.sha256(
    Path("data/train.csv").read_bytes()
).hexdigest()

print("\nTraining rows:", len(X_fit))
print("Validation rows:", len(X_val))
print("Training data SHA-256:", data_hash)

freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

# --------------------------------------------------
# 2. FEATURES AND PREPROCESSING
# --------------------------------------------------

numeric_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_frequency",
    "distance_rain_interaction"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]

def make_preprocessor(drop_first=False):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first" if drop_first else None,
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("categorical", categorical, categorical_features)
    ])

def make_pipeline(model, linear=False):
    return Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessing", make_preprocessor(linear)),
        ("model", model)
    ])

# --------------------------------------------------
# 3. EXPERIMENT LOG: COMMON VALIDATION SPLIT
# --------------------------------------------------

experiments = []


def run_experiment(name, model, parameters):
    pipeline = make_pipeline(model)

    # 5-fold cross-validation on training data only
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = -cross_val_score(
        pipeline,
        X_fit,
        y_fit,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    # Fit and evaluate on the same validation split
    pipeline.fit(X_fit, y_fit)
    predictions = pipeline.predict(X_val)

    score = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    experiments.append({
        "run_id": len(experiments) + 1,
        "notes": "Validation experiment",
        "model": name,
        "parameters": json.dumps(parameters, default=str),
        "cv_rmse_mean": round(float(cv_scores.mean()), 5),
        "cv_rmse_std": round(float(cv_scores.std()), 5),
        "val_rmse": round(score, 5),
        "test_rmse": np.nan,
        "data_version": data_hash
    })

    print(
        name,
        "CV RMSE:", round(cv_scores.mean(), 4),
        "Validation RMSE:", round(score, 4)
    )

    return pipeline, score

print("\nRUNNING MODEL EXPERIMENTS")

run_experiment(
    "Linear Regression",
    LinearRegression(),
    {"model": "LinearRegression"}
)

run_experiment(
    "KNN 5",
    KNeighborsRegressor(n_neighbors=5),
    {"n_neighbors": 5}
)

for alpha in [0.01, 0.1, 1, 10, 100]:
    run_experiment(
        "Ridge",
        Ridge(alpha=alpha),
        {"alpha": alpha}
    )

for alpha in [0.001, 0.01, 0.1]:
    run_experiment(
        "Lasso",
        Lasso(alpha=alpha, max_iter=20000),
        {"alpha": alpha}
    )

for alpha in [0.001, 0.01, 0.1]:
    run_experiment(
        "ElasticNet",
        ElasticNet(
            alpha=alpha,
            l1_ratio=0.5,
            max_iter=20000
        ),
        {"alpha": alpha, "l1_ratio": 0.5}
    )

rf_parameters = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_split": 5
}

rf_pipeline, rf_val_rmse = run_experiment(
    "Random Forest tuned",
    RandomForestRegressor(
        **rf_parameters,
        random_state=42,
        n_jobs=-1
    ),
    rf_parameters
)

# --------------------------------------------------
# 4. XGBOOST VALIDATION AND EARLY STOPPING
# --------------------------------------------------

xgb_pipeline = None
xgb_val_rmse = None
xgb_cv_mean = np.nan
xgb_cv_std = np.nan

try:
    from xgboost import XGBRegressor

    # Fit feature processing on training split only.
    feature_processor = Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessing", make_preprocessor(False))
    ])

    X_fit_processed = feature_processor.fit_transform(X_fit, y_fit)
    X_val_processed = feature_processor.transform(X_val)

    xgb_model = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=20
    )

    xgb_model.fit(
        X_fit_processed,
        y_fit,
        eval_set=[(X_val_processed, y_val)],
        verbose=False
    )
    xgb_cv_model = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    xgb_cv_scores = -cross_val_score(
        xgb_cv_model,
        X_fit_processed,
        y_fit,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    xgb_cv_mean = float(xgb_cv_scores.mean())
    xgb_cv_std = float(xgb_cv_scores.std())
    xgb_predictions = xgb_model.predict(X_val_processed)

    xgb_val_rmse = np.sqrt(
        mean_squared_error(y_val, xgb_predictions)
    )

    xgb_pipeline = Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessing", make_preprocessor(False)),
        ("model", xgb_model)
    ])

    experiments.append({
        "run_id": len(experiments) + 1,
        "model": "XGBoost early stopping",
        "data_version": data_hash,
        "params_json": json.dumps({
            "max_depth": 6,
            "learning_rate": 0.05,
            "early_stopping_rounds": 20
        }),
        "cv_rmse_mean": round(xgb_cv_mean, 5),
        "cv_rmse_std": round(xgb_cv_std, 5),
        "val_rmse": round(xgb_val_rmse, 5),
        "test_rmse": np.nan,
        "test_mae": np.nan,
        "test_r2": np.nan,
        "notes": "Validation experiment"
    })

    print(
        "XGBoost early stopping Validation RMSE:",
        round(xgb_val_rmse, 4)
    )

except ImportError:
    print("XGBoost not installed; XGBoost experiment skipped.")
# --------------------------------------------------
# 4A. EXHAUSTIVE GRID SEARCH
# --------------------------------------------------

print("\nEXHAUSTIVE GRID SEARCH")

grid_pipeline = make_pipeline(
    RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    )
)

grid_parameters = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [8, 10, 12],
    "model__min_samples_split": [2, 5]
}
grid_search = GridSearchCV(
    grid_pipeline,
    param_grid=grid_parameters,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring="neg_root_mean_squared_error",
    n_jobs=1,
    verbose=1
)

grid_search.fit(X_fit, y_fit)
grid_val_predictions = grid_search.best_estimator_.predict(X_val)

grid_val_rmse = np.sqrt(
    mean_squared_error(y_val, grid_val_predictions)
)

grid_cv_mean = -grid_search.best_score_
grid_cv_std = grid_search.cv_results_["std_test_score"][
    grid_search.best_index_
]

print("Grid validation RMSE:", round(grid_val_rmse, 5))
print("Grid best parameters:", grid_search.best_params_)
print("Grid best CV RMSE:", round(-grid_search.best_score_, 5))

experiments.append({
    "run_id": len(experiments) + 1,
    "model": "Random Forest Grid Search",
    "data_version": data_hash,
    "params_json": json.dumps(grid_search.best_params_),
    "cv_rmse_mean": round(grid_cv_mean, 5),
    "cv_rmse_std": round(grid_cv_std, 5),
    "val_rmse": round(grid_val_rmse, 5),
    "test_rmse": np.nan,
    "test_mae": np.nan,
    "test_r2": np.nan,
    "notes": "12 candidates; 5-fold exhaustive GridSearchCV"
})

pd.DataFrame(grid_search.cv_results_).to_csv(
    "reports/partB_grid_search_results.csv",
    index=False
)

# --------------------------------------------------
# 4B. RANDOMIZED SEARCH
# --------------------------------------------------

print("\nRANDOMIZED SEARCH")

random_pipeline = make_pipeline(
    RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    )
)

random_parameters = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__max_depth": [6, 8, 10, 12, 14, None],
    "model__min_samples_split": [2, 3, 5, 8],
    "model__min_samples_leaf": [1, 2, 3, 4],
    "model__max_features": ["sqrt", 0.7, 1.0]
}

random_search = RandomizedSearchCV(
    random_pipeline,
    param_distributions=random_parameters,
    n_iter=20,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=1,
    verbose=1
)

random_search.fit(X_fit, y_fit)
random_val_predictions = random_search.best_estimator_.predict(X_val)

random_val_rmse = np.sqrt(
    mean_squared_error(y_val, random_val_predictions)
)

random_cv_mean = -random_search.best_score_
random_cv_std = random_search.cv_results_["std_test_score"][
    random_search.best_index_
]

print("Random validation RMSE:", round(random_val_rmse, 5))
print("Random best parameters:", random_search.best_params_)
print("Random best CV RMSE:", round(-random_search.best_score_, 5))

pd.DataFrame(random_search.cv_results_).to_csv(
    "reports/partB_random_search_results.csv",
    index=False
)
experiments.append({
    "run_id": len(experiments) + 1,
    "model": "Random Forest Randomized Search",
    "data_version": data_hash,
    "params_json": json.dumps(random_search.best_params_),
    "cv_rmse_mean": round(random_cv_mean, 5),
    "cv_rmse_std": round(random_cv_std, 5),
    "val_rmse": round(random_val_rmse, 5),
    "test_rmse": np.nan,
    "test_mae": np.nan,
    "test_r2": np.nan,
    "notes": "20 configurations; 5-fold RandomizedSearchCV"
})
# --------------------------------------------------
# 5. CROSS-VALIDATION TABLE FOR DIFFERENT K VALUES
# --------------------------------------------------

print("\nCROSS-VALIDATION FOR DIFFERENT K VALUES")

cv_results = []

linear_pipeline = make_pipeline(LinearRegression(), linear=True)

for k in [3, 5, 10]:
    cv = KFold(
        n_splits=k,
        shuffle=True,
        random_state=42
    )

    scores = -cross_val_score(
        linear_pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    cv_results.append({
        "k": k,
        "mean_rmse": round(scores.mean(), 5),
        "std_rmse": round(scores.std(), 5)
    })

pd.DataFrame(cv_results).to_csv(
    "reports/partB_cv_k_comparison.csv",
    index=False
)

# --------------------------------------------------
# 6. REGULARISATION GRID RESULTS
# --------------------------------------------------

regularization_results = []

for model_name, model_class, alphas in [
    ("Ridge", Ridge, [0.01, 0.1, 1, 10, 100]),
    ("Lasso", Lasso, [0.001, 0.01, 0.1]),
    ("ElasticNet", ElasticNet, [0.001, 0.01, 0.1])
]:
    for alpha in alphas:
        if model_name == "ElasticNet":
            model = model_class(
                alpha=alpha,
                l1_ratio=0.5,
                max_iter=20000
            )
        else:
            model = model_class(
                alpha=alpha,
                max_iter=20000
            ) if model_name == "Lasso" else model_class(alpha=alpha)

        pipeline = make_pipeline(model, linear=True)
        pipeline.fit(X_fit, y_fit)

        score = np.sqrt(
            mean_squared_error(
                y_val,
                pipeline.predict(X_val)
            )
        )

        regularization_results.append({
            "model": model_name,
            "alpha": alpha,
            "validation_rmse": round(score, 5)
        })

pd.DataFrame(regularization_results).to_csv(
    "reports/partB_regularization_grid.csv",
    index=False
)

# --------------------------------------------------
# 7. RANDOM FOREST OOB VS VALIDATION
# --------------------------------------------------

oob_model = make_pipeline(
    RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
)

oob_model.fit(X_fit, y_fit)

oob_rf = oob_model.named_steps["model"]

oob_rmse = np.sqrt(
    np.mean((y_fit - oob_rf.oob_prediction_) ** 2)
)

oob_comparison = pd.DataFrame([{
    "OOB_RMSE": round(oob_rmse, 5),
    "Validation_RMSE": round(
        np.sqrt(mean_squared_error(
            y_val, oob_model.predict(X_val)
        )), 5
    )
}])

oob_comparison.to_csv(
    "reports/partB_oob_vs_validation.csv",
    index=False
)

# --------------------------------------------------
# 8. FEATURE IMPORTANCE RANKINGS
# --------------------------------------------------
def save_importance(
    pipeline,
    filename,
    model_name,
    fitted_preprocessor=None
):
    if fitted_preprocessor is None:
        fitted_preprocessor = pipeline.named_steps["preprocessing"]

    if hasattr(fitted_preprocessor, "named_steps"):
        fitted_preprocessor = fitted_preprocessor.named_steps["preprocessing"]

    fitted_model = pipeline.named_steps["model"]

    names = fitted_preprocessor.get_feature_names_out()
    importances = fitted_model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    importance_df.to_csv(filename, index=False)
    print(f"{model_name} feature importance saved.")

    importance = pd.DataFrame({
        "feature": names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    importance.to_csv(filename, index=False)

save_importance(
    oob_model,
    "reports/partB_random_forest_importance.csv",
    "Random Forest"
)

if xgb_pipeline is not None:
    save_importance(
    xgb_pipeline,
    "reports/partB_xgboost_importance.csv",
    "XGBoost",
    fitted_preprocessor=feature_processor
)

# --------------------------------------------------
# 9. SEGMENT-LEVEL VALIDATION RMSE TABLES
# --------------------------------------------------

val_predictions = oob_model.predict(X_val)

segment_data = X_val.reset_index(drop=True).copy()
segment_data["actual"] = y_val.reset_index(drop=True)
segment_data["predicted"] = val_predictions
segment_data["residual_squared"] = (
    segment_data["actual"] - segment_data["predicted"]
) ** 2

# City RMSE
city_results = segment_data.groupby("city").agg(
    orders=("actual", "size"),
    rmse=("residual_squared", lambda x: np.sqrt(x.mean()))
).reset_index()

city_results.to_csv(
    "reports/partB_validation_rmse_by_city.csv",
    index=False
)

# Distance bands
segment_data["distance_band"] = pd.cut(
    segment_data["distance_km"],
    bins=[-np.inf, 3, 7, np.inf],
    labels=["Short (<=3 km)", "Medium (3-7 km)", "Long (>7 km)"]
)

distance_results = segment_data.groupby(
    "distance_band",
    observed=True
).agg(
    orders=("actual", "size"),
    rmse=("residual_squared", lambda x: np.sqrt(x.mean()))
).reset_index()

distance_results.to_csv(
    "reports/partB_validation_rmse_by_distance_band.csv",
    index=False
)

# Missing distance rows
segment_data["distance_missing"] = (
    X_val["distance_km"].reset_index(drop=True).isna()
)

missing_results = segment_data.groupby(
    "distance_missing"
).agg(
    orders=("actual", "size"),
    rmse=("residual_squared", lambda x: np.sqrt(x.mean()))
).reset_index()

missing_results.to_csv(
    "reports/partB_validation_rmse_distance_missing.csv",
    index=False
)

# --------------------------------------------------
# 10. FINAL PIPELINE AND TEST METRICS
# --------------------------------------------------

# Refit final model on the complete training data.
final_pipeline = make_pipeline(
    RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
)

final_pipeline.fit(X, y)

test_predictions = final_pipeline.predict(X_test)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)
test_r2 = r2_score(y_test, test_predictions)
test_mae = mean_absolute_error(y_test, test_predictions)
print("Final test R²:", round(test_r2, 5))

baseline = np.sqrt(
    mean_squared_error(
        y_test,
        np.full(len(y_test), y.mean())
    )
)

target_rmse = baseline * 0.70
rf_cv_pipeline = make_pipeline(
    RandomForestRegressor(**rf_parameters)
)

rf_cv_scores = -cross_val_score(
    rf_cv_pipeline,
    X_fit,
    y_fit,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring="neg_root_mean_squared_error",
    n_jobs=1
)

rf_cv_mean = float(rf_cv_scores.mean())
rf_cv_std = float(rf_cv_scores.std())

# Exactly one FINAL row contains test metrics.
experiments.append({
    "run_id": "FINAL",
    "model": "Random Forest final",
    "data_version": data_hash,
    "params_json": json.dumps(rf_parameters),
    "cv_rmse_mean": round(rf_cv_mean, 5),
    "cv_rmse_std": round(rf_cv_std, 5),
    "val_rmse": round(rf_val_rmse, 5),
    "test_rmse": round(test_rmse, 5),
    "test_mae": round(test_mae, 5),
    "test_r2": round(test_r2, 5),
    "notes": "Final model evaluated once on test set"
})

experiment_columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]


# Convert all experiment parameter fields to one consistent name
for experiment in experiments:
    if "parameters" in experiment and "params_json" not in experiment:
        experiment["params_json"] = experiment.pop("parameters")
    elif "parameters" in experiment and "params_json" in experiment:
        experiment.pop("parameters")

experiment_df = pd.DataFrame(experiments)

# Keep exactly one set of required columns
for column in experiment_columns:
    if column not in experiment_df.columns:
        experiment_df[column] = np.nan

experiment_df = experiment_df[experiment_columns]

# Save experiment log
experiment_df.to_csv(
    "experiments/experiment_log.csv",
    index=False
)

# --------------------------------------------------
# 11. SAVE AND VERIFY FINAL PIPELINE
# --------------------------------------------------

artifact_path = "models/eta_pipeline.joblib"

joblib.dump(final_pipeline, artifact_path)

loaded_pipeline = joblib.load(artifact_path)

five_predictions = loaded_pipeline.predict(X_test.head(5))

artifact_size_mb = Path(artifact_path).stat().st_size / (1024 ** 2)

pipeline_hash = hashlib.sha256(
    Path(artifact_path).read_bytes()
).hexdigest()

# --------------------------------------------------
# 12. UPDATE REPORT
# --------------------------------------------------

report_text = f"""

## Stage 1 Acceptance Evidence

### Baseline and Final Model

- Baseline test RMSE: {baseline:.5f}
- Required 30% target RMSE: {target_rmse:.5f}
- Final test RMSE: {test_rmse:.5f}
- Final test R²: {test_r2:.5f}
- Improvement over baseline: {(1 - test_rmse / baseline) * 100:.2f}%
- Meets 30% improvement target: {"YES" if test_rmse <= target_rmse else "NO"}

### Validation Protocol

A single 80/20 training-validation split was used with random_state=42.
Validation experiments used the same split.
The final test metrics appear only in the FINAL experiment-log row.

### Data Version

Training CSV SHA-256:

{data_hash}

### Saved ETA Pipeline

- File: models/eta_pipeline.joblib
- Size: {artifact_size_mb:.2f} MB
- Under 25 MB: {"YES" if artifact_size_mb < 25 else "NO"}
- Five-row prediction after loading: SUCCESS

Pipeline SHA-256:

{pipeline_hash}

### Generated Evidence Files

- partB_experiment_log.csv
- partB_cv_k_comparison.csv
- partB_regularization_grid.csv
- partB_oob_vs_validation.csv
- partB_random_forest_importance.csv
- partB_xgboost_importance.csv
- partB_validation_rmse_by_city.csv
- partB_validation_rmse_by_distance_band.csv
- partB_validation_rmse_distance_missing.csv

"""

report_path = Path("reports/partB_eta_model.md")

with report_path.open("a", encoding="utf-8") as file:
    file.write(report_text)

print("\nFINAL RESULTS")
print("=============")
print("Baseline RMSE:", round(baseline, 5))
print("30% target RMSE:", round(target_rmse, 5))
print("Final test RMSE:", round(test_rmse, 5))
print("Meets target:", test_rmse <= target_rmse)
print("Experiment rows:", len(experiment_df))
print("FINAL rows:", (experiment_df["model"] == "Random Forest final").sum())
print("Pipeline size MB:", round(artifact_size_mb, 2))
print("Pipeline SHA-256:", pipeline_hash)
print("Five predictions:", five_predictions)

print("\nSTAGE 1 ACCEPTANCE SCRIPT COMPLETED")
