
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from src.features import build_features


# 1. Load training data
train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

# 2. Calculate restaurant frequency using training data only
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


# 5. Create complete pipeline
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


# 6. Five-fold cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("TASK 3: LINEAR REGRESSION AND KNN")
print("==================================")


# 7. Linear Regression
linear_pipeline = create_model(LinearRegression())

linear_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error"
)

linear_rmse = -linear_scores

print("\nLINEAR REGRESSION")
print("Fold RMSE:", linear_rmse.round(3))
print("Mean RMSE:", round(linear_rmse.mean(), 3))
print("Standard deviation:", round(linear_rmse.std(), 3))


# 8. Test odd K values from 3 to 31
k_results = []

print("\nKNN REGRESSION: TESTING ODD K VALUES")

for k in range(3, 32, 2):

    knn_pipeline = create_model(
        KNeighborsRegressor(n_neighbors=k)
    )

    scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    rmse_scores = -scores

    k_results.append({
        "k": k,
        "mean_rmse": rmse_scores.mean(),
        "std_rmse": rmse_scores.std()
    })

    print(
        f"k={k}: Mean RMSE={rmse_scores.mean():.3f}, "
        f"Std={rmse_scores.std():.3f}"
    )


# 9. Save KNN comparison table
k_results_df = pd.DataFrame(k_results)

k_results_df.to_csv(
    "reports/partB_task3_knn_k_comparison.csv",
    index=False
)

best_k_row = k_results_df.loc[
    k_results_df["mean_rmse"].idxmin()
]

best_k = int(best_k_row["k"])

print("\nBEST KNN RESULT")
print("Best k:", best_k)
print("Best mean RMSE:", round(best_k_row["mean_rmse"], 3))


# 10. Save overall Task 3 results
results_df = pd.DataFrame([
    {
        "Model": "Linear Regression",
        "Mean RMSE": linear_rmse.mean(),
        "Standard Deviation": linear_rmse.std()
    },
    {
        "Model": f"KNN Regression (k={best_k})",
        "Mean RMSE": best_k_row["mean_rmse"],
        "Standard Deviation": best_k_row["std_rmse"]
    }
])

results_df.to_csv(
    "reports/partB_task3_cv_results.csv",
    index=False
)


# 11. Fit Linear Regression for coefficient interpretation
linear_pipeline.fit(X_train, y_train)

fitted_preprocessor = linear_pipeline.named_steps["preprocessing"]
fitted_model = linear_pipeline.named_steps["model"]

feature_names = fitted_preprocessor.get_feature_names_out()
coefficients = fitted_model.coef_

coefficient_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coefficient_df["absolute_coefficient"] = (
    coefficient_df["coefficient"].abs()
)

top_three = coefficient_df.nlargest(
    3,
    "absolute_coefficient"
)

print("\nTOP THREE LINEAR REGRESSION COEFFICIENTS")
print(top_three[["feature", "coefficient"]].to_string(index=False))

print("\nINTERPRETATION:")
print("Numeric feature coefficients represent the change in predicted")
print("delivery time in minutes for a one-standard-deviation increase.")
print("One-hot dummy coefficients represent differences from the")
print("baseline category of that categorical feature.")

# Print baseline categories for categorical features
encoder = (
    fitted_preprocessor
    .named_transformers_["categorical"]
    .named_steps["encoder"]
)

print("\nBASELINE CATEGORIES:")
for feature, categories in zip(categorical_features, encoder.categories_):
    print(f"{feature}: {categories[0]}")


print("\nFiles saved:")
print("reports/partB_task3_cv_results.csv")
print("reports/partB_task3_knn_k_comparison.csv")

print("\nTASK 3 COMPLETED")
