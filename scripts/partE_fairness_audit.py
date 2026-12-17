

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


print("PART E: CITY-WISE FAIRNESS AUDIT")
print("================================")

# 1. Load test data and saved model
test = pd.read_csv("data/test.csv")
model = joblib.load("models/cancel_pipeline.joblib")

# 2. Load selected classification threshold
with open("models/cancel_threshold.json", "r") as file:
    threshold = json.load(file)["threshold"]

# 3. Generate cancellation predictions
y_true = test["cancelled"].astype(int).to_numpy()
probabilities = model.predict_proba(test)[:, 1]
predicted = (probabilities >= threshold).astype(int)

# 4. Calculate metrics for each city
results = []

for city in sorted(test["city"].unique()):
    mask = test["city"].to_numpy() == city

    actual = y_true[mask]
    flags = predicted[mask]

    tp = int(((actual == 1) & (flags == 1)).sum())
    fp = int(((actual == 0) & (flags == 1)).sum())

    positives = int((actual == 1).sum())
    negatives = int((actual == 0).sum())
    selected = int(flags.sum())

    results.append({
        "city": city,
        "orders": int(mask.sum()),
        "cancellations": positives,
        "flagged": selected,
        "selection_rate": selected / len(actual),
        "TPR": tp / positives if positives else np.nan,
        "FPR": fp / negatives if negatives else np.nan,
        "precision": tp / selected if selected else np.nan
    })

df = pd.DataFrame(results)

# 5. Calculate overall fairness metrics
selection = df["selection_rate"]
tpr = df["TPR"]

demographic_parity_difference = selection.max() - selection.min()
equal_opportunity_difference = tpr.max() - tpr.min()
selection_ratio = selection.min() / selection.max()

# 6. Display results
print("\nThreshold:", threshold)
print("\nCITY-WISE FAIRNESS RESULTS")
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nOVERALL FAIRNESS METRICS")
print("Demographic parity difference:",
      round(demographic_parity_difference, 4))
print("Equal opportunity difference:",
      round(equal_opportunity_difference, 4))
print("Selection ratio:", round(selection_ratio, 4))
print("80% rule flagged:", selection_ratio < 0.8)

# 7. Save reproducibility reports
Path("reports").mkdir(exist_ok=True)

df.to_csv("reports/partE_city_fairness.csv", index=False)

summary = {
    "threshold": float(threshold),
    "demographic_parity_difference": float(
        demographic_parity_difference
    ),
    "equal_opportunity_difference": float(
        equal_opportunity_difference
    ),
    "selection_ratio": float(selection_ratio),
    "80_percent_rule_flagged": bool(selection_ratio < 0.8)
}

with open("reports/partE_fairness_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("\nReports saved successfully.")
print("PART E FAIRNESS AUDIT COMPLETED")
