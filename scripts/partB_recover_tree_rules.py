import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features import build_features

# Use the exact original training data
train = pd.read_csv("data/train.csv")
X_train = train.drop(columns=["cancelled"])
y_train = train["cancelled"]

freq_counts = train["restaurant_id"].value_counts().to_dict()

numeric_features = [
    "items", "order_value_inr", "distance_km", "rating",
    "avg_prep_min", "price_tier", "hour", "peak_hour",
    "hour_sin", "hour_cos", "restaurant_order_frequency",
    "rain_indicator", "distance_rain_interaction"
]

categorical_features = [
    "city", "weather", "payment_mode", "cuisine", "distance_band"
]

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

tree_pipeline = Pipeline([
    ("feature_builder", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessing", preprocessor),
    ("model", DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_leaf=20,
        random_state=42
    ))
])

tree_pipeline.fit(X_train, y_train)

feature_names = tree_pipeline.named_steps[
    "preprocessing"
].get_feature_names_out()

tree_rules = export_text(
    tree_pipeline.named_steps["model"],
    feature_names=list(feature_names),
    max_depth=4
)

print("\nPRUNED DECISION TREE RULES")
print("==========================")
print(tree_rules)
