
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
from sklearn.linear_model import LinearRegression

from src.features import build_features, create_leakage_register


# 1. Load training data
train = pd.read_csv("data/train.csv")

y_train = train["delivery_time_min"]

# 2. Calculate restaurant frequency ONCE from training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

print("Training restaurant counts calculated:", len(freq_counts))


# 3. Define feature columns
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


# 4. Numeric preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 5. Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

# 6. Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 7. Put feature engineering FIRST in the saved pipeline
eta_pipeline = Pipeline([
    ("features", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessing", preprocessor),
    ("model", LinearRegression())
])

# 8. Fit using training data only
eta_pipeline.fit(train, y_train)

# 9. Transform training data to check matrix rank
X = eta_pipeline.named_steps["preprocessing"].transform(
    eta_pipeline.named_steps["features"].transform(train)
)

if hasattr(X, "toarray"):
    X = X.toarray()

design_matrix = np.column_stack([
    np.ones(len(X)),
    X
])

actual_rank = np.linalg.matrix_rank(design_matrix)
expected_rank = X.shape[1] + 1

print("\nLINEAR DESIGN MATRIX RANK CHECK")
print("Feature matrix shape:", X.shape)
print("Actual rank:", actual_rank)
print("Expected full rank:", expected_rank)
print("Full column rank:", actual_rank == expected_rank)

# 10. Save leakage register
leakage_register = create_leakage_register()
leakage_register.to_csv(
    "reports/partB_leakage_register.csv",
    index=False
)

print("\nLeakage register saved.")

# 11. Save Task 2 report
with open("reports/partB_eta_model.md", "a") as file:
    file.write("\n\n## Task 2: Feature Engineering and Leakage Audit\n")
    file.write("\n- Restaurant frequency counts calculated once from training data.")
    file.write("\n- Counts use no target, so whole-training-set counts are acceptable.")
    file.write("\n- Feature engineering is the first step of the saved pipeline.")
    file.write("\n- Numeric features: median imputation and standard scaling.")
    file.write("\n- Categorical features: most-frequent imputation and one-hot encoding.")
    file.write("\n- Linear-family encoding: drop='first', handle_unknown='ignore'.")
    file.write("\n- Preprocessing fitted on training data only.")
    file.write(f"\n- Feature matrix shape: {X.shape}")
    file.write(f"\n- Augmented design matrix shape: {design_matrix.shape}")
    file.write(f"\n- Actual matrix rank: {actual_rank}")
    file.write(f"\n- Expected full rank: {expected_rank}")
    file.write(f"\n- Full column rank achieved: {actual_rank == expected_rank}")

print("\nTask 2 preprocessing check completed.")
