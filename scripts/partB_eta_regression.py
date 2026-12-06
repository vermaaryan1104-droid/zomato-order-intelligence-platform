
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# Load Part A training and test data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Define target
target = "delivery_time_min"

# Check target column
if target not in train.columns or target not in test.columns:
    raise ValueError("delivery_time_min column is missing!")

# Training-set mean baseline
training_mean = train[target].mean()

# Predict the same training mean for every test order
baseline_predictions = np.full(len(test), training_mean)

# Calculate test RMSE
baseline_rmse = np.sqrt(
    mean_squared_error(test[target], baseline_predictions)
)

# Required 30% improvement
target_rmse = baseline_rmse * 0.70

print("TASK 1: ETA PROBLEM FRAMING")
print("===========================")
print("Problem type: Regression")
print("Target:", target)
print("Success metric: RMSE (minutes)")
print("Training mean:", round(training_mean, 4))
print("Baseline test RMSE:", round(baseline_rmse, 4))
print("Required final RMSE:", round(target_rmse, 4))

# Create report folder
import os
os.makedirs("reports", exist_ok=True)

# Save Task 1 report
with open("reports/partB_eta_model.md", "w") as file:
    file.write("# Part B - ETA Regression Model\n\n")
    file.write("## Task 1: Problem Framing\n\n")
    file.write("- Problem type: Regression\n")
    file.write("- Target: delivery_time_min\n")
    file.write("- Success metric: RMSE (minutes)\n")
    file.write("- Baseline: Training-set mean prediction\n\n")
    file.write(f"- Training mean: {training_mean:.4f}\n")
    file.write(f"- Baseline test RMSE: {baseline_rmse:.4f}\n")
    file.write(f"- Required final RMSE: {target_rmse:.4f}\n\n")
    file.write(
        "Success criterion: Final test RMSE must be at least "
        "30% lower than baseline test RMSE.\n"
    )

print("\nReport saved: reports/partB_eta_model.md")
print("TASK 1 COMPLETED!")
