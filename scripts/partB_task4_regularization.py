
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.linear_model import Ridge, Lasso, ElasticNet

from src.features import build_features


# 1. Load training data
train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

# 2. Training-only restaurant frequency counts
freq_counts = train["restaurant_id"].value_counts().to_dict()


# 3. Define features
numeric_features = [
    "items", "order_value_inr", "distance_km", "rating",
    "avg_prep_min", "price_tier", "hour", "peak_hour",
    "hour_sin", "hour_cos", "restaurant_order_frequency",
    "distance_rain_interaction"
]

categorical_features = [
    "city", "weather", "payment_mode", "cuisine", "distance_band"
]


# 4. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# 5. Complete pipeline
def create_model(model):
    return Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessing", preprocessor),
        ("model", model)
    ])


# 6. Cross-validation and alpha grid
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

alpha_grid = np.logspace(-4, 2, 10)

print("TASK 4: REGULARISATION GRID SEARCH")
print("=================================")

print("\nAlpha values tested:")
print(alpha_grid)


# 7. Define models
models = {
    "Ridge": (
        create_model(Ridge()),
        {"model__alpha": alpha_grid}
    ),
    "Lasso": (
        create_model(Lasso(max_iter=100000)),
        {"model__alpha": alpha_grid}
    ),
    "ElasticNet": (
        create_model(ElasticNet(
            l1_ratio=0.5,
            max_iter=100000
        )),
        {"model__alpha": alpha_grid}
    )
}


# 8. Run GridSearchCV
results = []
best_estimators = {}

for name, (pipeline, parameters) in models.items():

    print(f"\nRunning {name} grid search...")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        return_train_score=False
    )

    search.fit(X_train, y_train)

    best_estimators[name] = search.best_estimator_

    best_index = search.best_index_

    mean_rmse = -search.best_score_
    std_rmse = search.cv_results_["std_test_score"][best_index]

    results.append({
        "Model": name,
        "Best Alpha": search.best_params_["model__alpha"],
        "Mean RMSE": mean_rmse,
        "Standard Deviation": std_rmse
    })

    print("Best alpha:", search.best_params_["model__alpha"])
    print("Best mean RMSE:", round(mean_rmse, 4))
    print("Standard deviation:", round(std_rmse, 4))


# 9. Save regularisation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/partB_task4_regularization_results.csv",
    index=False
)

print("\nREGULARISATION RESULTS")
print(results_df.to_string(index=False))


# 10. Save the complete alpha grid results
grid_rows = []

for name, (pipeline, parameters) in models.items():

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    for i, alpha in enumerate(alpha_grid):
        grid_rows.append({
            "Model": name,
            "Alpha": alpha,
            "Mean RMSE": -search.cv_results_["mean_test_score"][i],
            "Standard Deviation": search.cv_results_["std_test_score"][i]
        })

grid_df = pd.DataFrame(grid_rows)

grid_df.to_csv(
    "reports/partB_regularization_grid.csv",
    index=False
)


# 11. Inspect Lasso zero coefficients
best_lasso = best_estimators["Lasso"]

fitted_preprocessor = best_lasso.named_steps["preprocessing"]
fitted_lasso = best_lasso.named_steps["model"]

feature_names = fitted_preprocessor.get_feature_names_out()
coefficients = fitted_lasso.coef_

lasso_coefficients = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

zero_coefficients = lasso_coefficients[
    lasso_coefficients["Coefficient"] == 0
]

print("\nLASSO COEFFICIENT ANALYSIS")
print("==========================")

print("Total coefficients:", len(coefficients))
print("Number of zero coefficients:", len(zero_coefficients))

print("\nFeatures with zero coefficients:")
if len(zero_coefficients) > 0:
    print(zero_coefficients.to_string(index=False))
else:
    print("No coefficients were exactly zero.")


# 12. Save Lasso coefficient details
lasso_coefficients.to_csv(
    "reports/partB_lasso_coefficients.csv",
    index=False
)

zero_coefficients.to_csv(
    "reports/partB_lasso_zero_features.csv",
    index=False
)


print("\nWHY LASSO AND RIDGE DIFFER")
print("Lasso can set coefficients exactly to zero.")
print("Ridge usually shrinks coefficients towards zero but")
print("does not normally make them exactly zero.")

print("\nFiles saved:")
print("reports/partB_task4_regularization_results.csv")
print("reports/partB_regularization_grid.csv")
print("reports/partB_lasso_coefficients.csv")
print("reports/partB_lasso_zero_features.csv")

print("\nTASK 4 COMPLETED")
