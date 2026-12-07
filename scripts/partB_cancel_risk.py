from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    make_scorer,
    average_precision_score,
    roc_auc_score
)
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Load training and test data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Target: 1 = Cancelled, 0 = Not cancelled
y_train = train["cancelled"]
y_test = test["cancelled"]

print("Training shape:", train.shape)
print("Test shape:", test.shape)
print("Training cancellation rate:", round(y_train.mean(), 4))
print("Test cancellation rate:", round(y_test.mean(), 4))

# TASK 10: Leakage demonstration

numeric_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "refund_issued",
    "delivery_time_min"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode"
]

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ]), categorical_features)
])

leakage_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

leakage_model.fit(train, y_train)

leakage_probabilities = leakage_model.predict_proba(test)[:, 1]

leakage_auc = roc_auc_score(y_test, leakage_probabilities)

print("\nTASK 10: LEAKAGE DEMONSTRATION")
print("Test ROC-AUC with leakage columns:", round(leakage_auc, 4))


# TASK 11: Default Logistic Regression

# Prepare Stage 1 feature engineering

from sklearn.preprocessing import FunctionTransformer
from src.features import build_features

# Calculate restaurant frequency using training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Use raw data as input; build_features removes leakage columns
X_train = train.copy()
X_test = test.copy()

# Columns created by Stage 1 feature engineering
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

def make_preprocessor(drop_first=True):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            drop="first" if drop_first else None
        ))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

feature_builder = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

# Logistic regression uses drop-first encoding
preprocessor = make_preprocessor(drop_first=True)

# Default logistic regression
default_model = Pipeline([
    ("feature_builder", feature_builder),
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

default_model.fit(X_train, y_train)

# Predict classes and probabilities
default_predictions = default_model.predict(X_test)
default_probabilities = default_model.predict_proba(X_test)[:, 1]

# Calculate metrics
cm = confusion_matrix(y_test, default_predictions)

print("\nTASK 11: DEFAULT LOGISTIC REGRESSION")
print("Confusion Matrix:")
print(cm)

print("Accuracy:", round(accuracy_score(y_test, default_predictions), 4))
print("Precision:", round(precision_score(y_test, default_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, default_predictions, zero_division=0), 4))
print("F1-score:", round(f1_score(y_test, default_predictions, zero_division=0), 4))

# TASK 11: Class-weighted Logistic Regression

balanced_model = Pipeline([
    ("feature_builder", feature_builder),
    ("preprocessing", make_preprocessor(drop_first=True)),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

balanced_model.fit(X_train, y_train)

balanced_predictions = balanced_model.predict(X_test)

balanced_cm = confusion_matrix(y_test, balanced_predictions)

print("\nTASK 11: BALANCED LOGISTIC REGRESSION")
print("Confusion Matrix:")
print(balanced_cm)

print("Accuracy:", round(
    accuracy_score(y_test, balanced_predictions), 4
))

print("Precision:", round(
    precision_score(y_test, balanced_predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, balanced_predictions, zero_division=0), 4
))

print("F1-score:", round(
    f1_score(y_test, balanced_predictions, zero_division=0), 4
))
# TASK 11: Manual metric verification

def verify_metrics(cm, predictions, actual, model_name):
    tn, fp, fn, tp = cm.ravel()

    # Calculate metrics manually
    manual_accuracy = (tp + tn) / (tp + tn + fp + fn)
    manual_precision = tp / (tp + fp) if (tp + fp) else 0
    manual_recall = tp / (tp + fn) if (tp + fn) else 0

    manual_f1 = (
        2 * manual_precision * manual_recall /
        (manual_precision + manual_recall)
        if (manual_precision + manual_recall) else 0
    )

    # Compare manual calculations with sklearn
    assert np.isclose(
        manual_accuracy, accuracy_score(actual, predictions)
    )
    assert np.isclose(
        manual_precision,
        precision_score(actual, predictions, zero_division=0)
    )
    assert np.isclose(
        manual_recall,
        recall_score(actual, predictions, zero_division=0)
    )
    assert np.isclose(
        manual_f1,
        f1_score(actual, predictions, zero_division=0)
    )

    print(f"\n{model_name}: Manual metric checks PASSED")
    print("Manual accuracy:", round(manual_accuracy, 4))
    print("Manual precision:", round(manual_precision, 4))
    print("Manual recall:", round(manual_recall, 4))
    print("Manual F1:", round(manual_f1, 4))


verify_metrics(cm, default_predictions, y_test, "Default model")
verify_metrics(
    balanced_cm,
    balanced_predictions,
    y_test,
    "Balanced model"
)

# Show predictions and probabilities for five test orders
sample_predictions = pd.DataFrame({
    "order_id": test["order_id"].head(5),
    "actual_cancelled": y_test.head(5).values,
    "predicted_cancelled": default_predictions[:5],
    "cancellation_probability": np.round(
        default_probabilities[:5], 4
    )
})

print("\nFIVE SAMPLE TEST ORDER PREDICTIONS")
print(sample_predictions.to_string(index=False))


# TASK 12: Five-model comparison using 5-fold cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Calculate class imbalance ratio
class_ratio = (y_train == 0).sum() / (y_train == 1).sum()

# Five models with Stage 1 feature engineering
models = {
    "Logistic Default": Pipeline([
        ("feature_builder", feature_builder),
        ("preprocessing", make_preprocessor(drop_first=True)),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Logistic Balanced": Pipeline([
        ("feature_builder", feature_builder),
        ("preprocessing", make_preprocessor(drop_first=True)),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Logistic SMOTE": ImbPipeline([
        ("feature_builder", feature_builder),
        ("preprocessing", make_preprocessor(drop_first=True)),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Random Forest": Pipeline([
        ("feature_builder", feature_builder),
        ("preprocessing", make_preprocessor(drop_first=False)),
        ("model", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("feature_builder", feature_builder),
        ("preprocessing", make_preprocessor(drop_first=False)),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=class_ratio,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

# Evaluation metrics
scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}

results = []

print("\nTASK 12: FIVE-FOLD CROSS-VALIDATION")

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    results.append({
        "Model": name,
        "Mean Precision": scores["test_precision"].mean(),
        "Mean Recall": scores["test_recall"].mean(),
        "Mean F1": scores["test_f1"].mean(),
        "Mean PR-AUC": scores["test_pr_auc"].mean(),
        "Mean ROC-AUC": scores["test_roc_auc"].mean(),
        "PR-AUC Std": scores["test_pr_auc"].std()
    })

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# Select best model using mean PR-AUC
best_row = results_df.loc[results_df["Mean PR-AUC"].idxmax()]

print("\nBEST MODEL:", best_row["Model"])
print("Best Mean PR-AUC:", round(best_row["Mean PR-AUC"], 4))
print("Best Model PR-AUC Std:", round(best_row["PR-AUC Std"], 4))

# Check whether top two models are within one fold standard deviation
sorted_results = results_df.sort_values(
    "Mean PR-AUC",
    ascending=False
).reset_index(drop=True)

if len(sorted_results) >= 2:
    difference = (
        sorted_results.loc[0, "Mean PR-AUC"]
        - sorted_results.loc[1, "Mean PR-AUC"]
    )

    best_std = sorted_results.loc[0, "PR-AUC Std"]

    if difference < best_std:
        print("NOTE: Top two models are within one PR-AUC fold standard deviation.")
    else:
        print("Top model leads by more than one PR-AUC fold standard deviation.")

# TASK 13: Decision Tree - Gini and Pruning

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score

# 1. Unlimited-depth decision tree
unlimited_tree = Pipeline([
    ("feature_builder", feature_builder),
    ("preprocessing", make_preprocessor(drop_first=False)),
    ("model", DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ))
])

unlimited_tree.fit(X_train, y_train)

# Training and test probabilities
unlimited_train_prob = unlimited_tree.predict_proba(X_train)[:, 1]
unlimited_test_prob = unlimited_tree.predict_proba(X_test)[:, 1]

unlimited_train_pr = average_precision_score(
    y_train, unlimited_train_prob
)
unlimited_test_pr = average_precision_score(
    y_test, unlimited_test_prob
)

unlimited_gap = unlimited_train_pr - unlimited_test_pr

print("\nTASK 13: UNLIMITED DECISION TREE")
print("Training PR-AUC:", round(unlimited_train_pr, 4))
print("Test PR-AUC:", round(unlimited_test_pr, 4))
print("Train-Test Gap:", round(unlimited_gap, 4))


# 2. Manual root Gini calculation
class_counts = np.bincount(y_train.astype(int), minlength=2)
class_probabilities = class_counts / len(y_train)

manual_gini = 1 - np.sum(class_probabilities ** 2)

library_gini = unlimited_tree.named_steps["model"].tree_.impurity[0]

assert abs(manual_gini - library_gini) < 1e-9

print("\nROOT GINI VERIFICATION")
print("Manual Gini:", round(manual_gini, 10))
print("Library Gini:", round(library_gini, 10))
print("Gini assertion PASSED")


# 3. Pruned decision tree
pruned_tree = Pipeline([
    ("feature_builder", feature_builder),
    ("preprocessing", make_preprocessor(drop_first=False)),
    ("model", DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_leaf=20,
        random_state=42
    ))
])

pruned_tree.fit(X_train, y_train)

pruned_train_prob = pruned_tree.predict_proba(X_train)[:, 1]
pruned_test_prob = pruned_tree.predict_proba(X_test)[:, 1]

pruned_train_pr = average_precision_score(
    y_train, pruned_train_prob
)
pruned_test_pr = average_precision_score(
    y_test, pruned_test_prob
)

pruned_gap = pruned_train_pr - pruned_test_pr

print("\nTASK 13: PRUNED DECISION TREE")
print("Training PR-AUC:", round(pruned_train_pr, 4))
print("Test PR-AUC:", round(pruned_test_pr, 4))
print("Train-Test Gap:", round(pruned_gap, 4))

print("\nGAP CHANGE")
print("Unlimited tree gap:", round(unlimited_gap, 4))
print("Pruned tree gap:", round(pruned_gap, 4))
print("Gap reduction:", round(unlimited_gap - pruned_gap, 4))


# 4. Print pruned tree rules (maximum depth 4)
feature_names = (
    pruned_tree
    .named_steps["preprocessing"]
    .get_feature_names_out()
)

tree_rules = export_text(
    pruned_tree.named_steps["model"],
    feature_names=list(feature_names),
    max_depth=4
)

print("\nPRUNED TREE RULES (DEPTH 4)")
print(tree_rules)


# TASK 14: Threshold Optimization and Business Cost

import json
import os
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, precision_score, recall_score

# Business costs
FN_COST = 120
FP_COST = 15

# 1. Generate out-of-fold probabilities using training data only
oof_probabilities = cross_val_predict(
    default_model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

# 2. Calculate business cost for each threshold
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

threshold_results = []

for threshold in thresholds:
    predictions = (oof_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train, predictions, labels=[0, 1]
    ).ravel()

    total_cost = (FN_COST * fn) + (FP_COST * fp)
    cost_per_1000 = (total_cost / len(y_train)) * 1000

    threshold_results.append({
        "threshold": float(threshold),
        "cost_per_1000": float(cost_per_1000),
        "precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

# 3. Select threshold with minimum training OOF cost
best_row = threshold_df.loc[threshold_df["cost_per_1000"].idxmin()]
best_threshold = float(best_row["threshold"])

print("\nTASK 14: THRESHOLD OPTIMIZATION")
print("Best threshold:", best_threshold)
print("Training OOF cost per 1000 orders:",
      round(best_row["cost_per_1000"], 2))

# 4. Evaluate on the test set using the selected threshold
test_probabilities = default_model.predict_proba(X_test)[:, 1]

optimized_predictions = (
    test_probabilities >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, optimized_predictions, labels=[0, 1]
).ravel()

optimized_cost = ((FN_COST * fn) + (FP_COST * fp)) / len(y_test) * 1000

print("\nTEST RESULTS - OPTIMIZED THRESHOLD")
print("Confusion Matrix:")
print(np.array([[tn, fp], [fn, tp]]))
print("Precision:", round(precision_score(y_test, optimized_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, optimized_predictions, zero_division=0), 4))
print("Cost per 1000 orders:", round(optimized_cost, 2))

# 5. Compare with standard threshold 0.50
standard_predictions = (
    test_probabilities >= 0.50
).astype(int)

tn50, fp50, fn50, tp50 = confusion_matrix(
    y_test, standard_predictions, labels=[0, 1]
).ravel()

standard_cost = ((FN_COST * fn50) + (FP_COST * fp50)) / len(y_test) * 1000

print("\nTEST RESULTS - STANDARD THRESHOLD 0.50")
print("Confusion Matrix:")
print(np.array([[tn50, fp50], [fn50, tp50]]))
print("Precision:", round(precision_score(y_test, standard_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, standard_predictions, zero_division=0), 4))
print("Cost per 1000 orders:", round(standard_cost, 2))

# 6. Save selected threshold
os.makedirs("models", exist_ok=True)

with open("models/cancel_threshold.json", "w") as file:
    json.dump({
        "threshold": best_threshold,
        "training_oof_cost_per_1000": float(best_row["cost_per_1000"]),
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST
    }, file, indent=4)

print("\nThreshold saved to models/cancel_threshold.json")

# TASK 15: SHAP Explainability

import shap
from xgboost import XGBClassifier


# 1. Fit XGBoost on the complete training dataset
xgb_pipeline = models["XGBoost"]
xgb_pipeline.fit(X_train, y_train)

# 2. Transform test data using the fitted pipeline
X_test_features = (
    xgb_pipeline.named_steps["feature_builder"].transform(X_test)
)

X_test_transformed = (
    xgb_pipeline.named_steps["preprocessing"].transform(X_test_features)
)

# 3. Get the fitted XGBoost model
xgb_fitted_model = xgb_pipeline.named_steps["model"]

# 4. Create SHAP TreeExplainer
explainer = shap.TreeExplainer(xgb_fitted_model)

# 5. Calculate SHAP values
shap_explanation = explainer(X_test_transformed)

shap_values = shap_explanation.values
base_value = float(np.array(shap_explanation.base_values).reshape(-1)[0])

print("\nTASK 15: SHAP EXPLAINABILITY")
print("SHAP calculation completed.")
print("SHAP matrix shape:", shap_values.shape)
print("Base value:", round(base_value, 6))


# 6. Get feature names
feature_names = (
    xgb_pipeline
    .named_steps["preprocessing"]
    .get_feature_names_out()
)

# 7. Calculate global feature importance
mean_abs_shap = np.abs(shap_values).mean(axis=0)

shap_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": mean_abs_shap
})

shap_importance = shap_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

top_five_features = shap_importance.head(5)

print("\nTOP FIVE IMPORTANT FEATURES")
print(top_five_features.to_string(index=False))


# 8. Convert transformed test data to dense format if needed
if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

# Recalculate SHAP values using dense data
shap_explanation = explainer(X_test_transformed)

shap_values = np.asarray(shap_explanation.values)
base_values = np.asarray(shap_explanation.base_values).reshape(-1)

# 9. Predict cancellation probabilities
xgb_test_probabilities = xgb_fitted_model.predict_proba(
    X_test_transformed
)[:, 1]

# 10. Select highest, median and lowest risk orders
highest_idx = int(np.argmax(xgb_test_probabilities))
lowest_idx = int(np.argmin(xgb_test_probabilities))

median_risk = np.median(xgb_test_probabilities)
median_idx = int(
    np.argmin(np.abs(xgb_test_probabilities - median_risk))
)

selected_orders = [
    ("HIGHEST RISK", highest_idx),
    ("MEDIAN RISK", median_idx),
    ("LOWEST RISK", lowest_idx)
]

# 11. Verify SHAP additivity against raw model output
raw_outputs = xgb_fitted_model.predict(
    X_test_transformed,
    output_margin=True
)

for label, idx in selected_orders:
    shap_total = base_values[idx] + shap_values[idx].sum()

    assert abs(shap_total - raw_outputs[idx]) < 1e-4, (
        f"SHAP additivity failed for {label}"
    )

print("\nSHAP ADDITIVITY ASSERTIONS PASSED")

# 12. Explain the top three feature contributions for each order
top_three_names = top_five_features["Feature"].head(3).tolist()

for label, idx in selected_orders:

    print("\n", label)
    print("Order ID:", X_test.iloc[idx]["order_id"])
    print("Cancellation probability:",
          round(xgb_test_probabilities[idx], 4))
    print("Base value:", round(base_values[idx], 6))
    print("Raw model output:", round(raw_outputs[idx], 6))

    print("Top three feature contributions:")

    for feature in top_three_names:
        feature_idx = list(feature_names).index(feature)
        contribution = shap_values[idx, feature_idx]

        direction = (
            "increases cancellation risk"
            if contribution > 0
            else "decreases cancellation risk"
        )

        print(
            feature,
            "Contribution:", round(contribution, 6),
            "-", direction
        )

    print(
        "Operations interpretation: Review the order's strongest "
        "risk-increasing factors before deciding whether intervention is needed."
    )

# TASK 16: Save Final Cancellation Pipeline

import joblib
import os

# Create final pipeline using the selected Logistic Regression model
final_cancel_pipeline = Pipeline([
    ("feature_builder", feature_builder),
    ("preprocessing", make_preprocessor(drop_first=True)),
    ("model", LogisticRegression(max_iter=1000))
])

# Train on complete training data
final_cancel_pipeline.fit(X_train, y_train)

# Save final pipeline
os.makedirs("models", exist_ok=True)

pipeline_path = "models/cancel_pipeline.joblib"

joblib.dump(final_cancel_pipeline, pipeline_path)

# Check saved file size
file_size_mb = os.path.getsize(pipeline_path) / (1024 * 1024)

print("\nTASK 16: FINAL PIPELINE")
print("Pipeline saved:", pipeline_path)
print("File size:", round(file_size_mb, 2), "MB")

assert os.path.exists(pipeline_path)
assert file_size_mb < 25

print("Pipeline file verification PASSED")
