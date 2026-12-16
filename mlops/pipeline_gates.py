from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, average_precision_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

# Make project-root packages (such as src) available when loading saved models.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_FEATURES = {
    "eta_pipeline.joblib": 33,
    "cancel_pipeline.joblib": 28,
}

ETA_BASELINE_RMSE = 14.74962
MINORITY_CLASS_MINIMUM = 0.05


def report(name, passed, detail):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return bool(passed)


def dense_array(values):
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values)


def main():
    failures = 0
    simulate_constant = "--simulate-constant-feature" in sys.argv
    def check(name, passed, detail):
        nonlocal failures
        if not report(name, passed, detail):
            failures += 1

    print("=" * 65)
    print("ZOMATO PROJECT - MODEL RELEASE GATES")
    print("=" * 65)

    # 1. Load datasets and saved models
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    eta_pipeline = joblib.load(MODEL_DIR / "eta_pipeline.joblib")
    cancel_pipeline = joblib.load(MODEL_DIR / "cancel_pipeline.joblib")

    with open(MODEL_DIR / "cancel_threshold.json", encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["threshold"])

    print(f"\nTraining rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Cancellation threshold: {threshold}")

    # 2. Data quality gates
    check(
        "Cancellation target is binary",
        set(train["cancelled"].dropna().unique()).issubset({0, 1})
        and train["cancelled"].notna().all(),
        "Training target contains only 0 and 1."
    )

    class_share = train["cancelled"].value_counts(normalize=True)
    minority_share = float(class_share.min())

    check(
        "Minimum minority class share",
        minority_share >= MINORITY_CLASS_MINIMUM,
        f"Minority share = {minority_share:.4%}; minimum = "
        f"{MINORITY_CLASS_MINIMUM:.0%}."
    )

    # 3. Feature and preprocessing gates
    for filename, expected_count in EXPECTED_FEATURES.items():
        pipeline = joblib.load(MODEL_DIR / filename)
        transformed = dense_array(pipeline[:-1].transform(train))
        if simulate_constant and filename == "eta_pipeline.joblib":
            transformed = transformed.copy()
            transformed[:, 0] = 0
            print("[TEST MODE] Injected one constant ETA feature in memory.")
        actual_count = transformed.shape[1]
        finite = bool(np.isfinite(transformed).all())
        constant_count = int(
            np.sum(np.std(transformed, axis=0) == 0)
        )

        check(
            f"{filename} feature count",
            actual_count == expected_count,
            f"Expected {expected_count}; found {actual_count}."
        )

        check(
            f"{filename} imputation",
            finite,
            "Transformed training features contain no NaN or infinity."
        )

        check(
            f"{filename} constant features",
            constant_count == 0,
            f"Constant feature count = {constant_count}."
        )

    # 4. ETA model release gates
    eta_predictions = eta_pipeline.predict(test)
    eta_rmse = float(
        np.sqrt(
            mean_squared_error(
                test["delivery_time_min"],
                eta_predictions
            )
        )
    )

    eta_limit = ETA_BASELINE_RMSE * 0.70

    check(
        "ETA RMSE improvement",
        eta_rmse <= eta_limit,
        f"RMSE = {eta_rmse:.5f}; maximum allowed = {eta_limit:.5f}."
    )

    check(
        "ETA predictions are positive",
        bool(np.isfinite(eta_predictions).all())
        and bool((eta_predictions > 0).all()),
        "All ETA predictions are finite and greater than zero."
    )

    # 5. Cancellation model release gates
    cancel_probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    positive_rate = float(test["cancelled"].mean())
    required_pr_auc = 2 * positive_rate

    pr_auc = float(
        average_precision_score(
            test["cancelled"],
            cancel_probabilities
        )
    )

    check(
        "Cancellation probabilities are finite",
        bool(np.isfinite(cancel_probabilities).all()),
        "No NaN or infinite probabilities."
    )

    check(
        "Cancellation PR-AUC",
        pr_auc >= required_pr_auc,
        f"PR-AUC = {pr_auc:.5f}; minimum required = "
        f"{required_pr_auc:.5f}."
    )

    cancel_labels = (
        cancel_probabilities >= threshold
    ).astype(int)

    check(
        "Cancellation labels are binary",
        set(np.unique(cancel_labels)).issubset({0, 1}),
        f"Labels found: {np.unique(cancel_labels).tolist()}."
    )

    # 6. Final result
    print("\n" + "=" * 65)

    if failures:
        print(f"RELEASE GATES FAILED: {failures} check(s) failed.")
        return 1

    print("ALL RELEASE GATES PASSED.")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
