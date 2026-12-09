
import os
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix

from src.features import build_features

# Set random seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Use CPU
device = torch.device("cpu")

# Load Stage 2 data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

y_train = train["cancelled"].astype(int)
y_test = test["cancelled"].astype(int)

print("Training data:", train.shape)
print("Test data:", test.shape)
print("PyTorch device:", device)
import joblib

# Load the fitted Stage 2 pipeline
cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")

# Get the fitted preprocessing steps
feature_builder = cancel_pipeline.named_steps["feature_builder"]
preprocessor = cancel_pipeline.named_steps["preprocessing"]

print("Stage 2 pipeline loaded successfully!")
print("Preprocessing loaded successfully!")
# Apply the same Stage 2 feature builder
X_train_features = feature_builder.transform(train)
X_test_features = feature_builder.transform(test)

# Apply the same fitted preprocessing
X_train_processed = preprocessor.transform(X_train_features)
X_test_processed = preprocessor.transform(X_test_features)

# Convert sparse matrices to dense arrays
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

# Convert to NumPy float32
X_train_processed = np.asarray(X_train_processed, dtype=np.float32)
X_test_processed = np.asarray(X_test_processed, dtype=np.float32)

print("Training features:", X_train_processed.shape)
print("Test features:", X_test_processed.shape)
# Split training data into training and validation sets
X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
    X_train_processed,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("Neural network training:", X_train_nn.shape)
print("Validation:", X_val_nn.shape)
print("Training labels:", y_train_nn.shape)
print("Validation labels:", y_val_nn.shape)
# Define Neural Network
class CancelMLP(nn.Module):

    def __init__(self, input_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        # He/Kaiming initialization
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)


# Create model
input_features = X_train_nn.shape[1]

model = CancelMLP(input_features).to(device)

print("Neural network created successfully!")
print("Input features:", input_features)
print(model)

# Calculate parameters manually
manual_parameters = (
    (28 * 64 + 64) +
    (64 * 32 + 32) +
    (32 * 1 + 1) +
    (2 * 64) +
    (2 * 32)
)

# Calculate parameters using PyTorch
actual_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Manual parameter count:", manual_parameters)
print("PyTorch parameter count:", actual_parameters)

# Verify both counts
assert manual_parameters == actual_parameters

print("Parameter count verified successfully!")

# Convert data into PyTorch tensors
X_train_tensor = torch.tensor(X_train_nn, dtype=torch.float32)
y_train_tensor = torch.tensor(
    y_train_nn.to_numpy(), dtype=torch.float32
).reshape(-1, 1)

X_val_tensor = torch.tensor(X_val_nn, dtype=torch.float32)
y_val_tensor = torch.tensor(
    y_val_nn.to_numpy(), dtype=torch.float32
).reshape(-1, 1)

# Create DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

# Calculate positive class weight
positive_count = int(y_train_tensor.sum().item())
negative_count = len(y_train_tensor) - positive_count

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=device
)

# Loss function and optimizer
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Training batches:", len(train_loader))
print("Positive samples:", positive_count)
print("Negative samples:", negative_count)
print("Positive class weight:", pos_weight.item())
print("Adam optimizer ready!")

# Validation function
def evaluate_model(model, X, y):
    model.eval()

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.sigmoid(logits)

        predictions = probabilities.cpu().numpy().ravel()
        actual = y.cpu().numpy().ravel()

    pr_auc = average_precision_score(actual, predictions)

    return pr_auc, predictions


# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

print("Validation function ready!")
print("Learning rate scheduler ready!")

# Training configuration
best_val_pr_auc = 0.0
best_epoch = 0
patience = 8
epochs_without_improvement = 0
max_epochs = 60

history = []

# Training loop
for epoch in range(max_epochs):

    model.train()
    total_loss = 0.0

    for batch_X, batch_y in train_loader:

        # 1. Zero gradients
        optimizer.zero_grad()

        # 2. Forward pass
        outputs = model(batch_X)

        # 3. Calculate loss
        loss = criterion(outputs, batch_y)

        # 4. Backpropagation
        loss.backward()

        # 5. Update model weights
        optimizer.step()

        total_loss += loss.item()

    # Calculate average training loss
    average_loss = total_loss / len(train_loader)

    # Evaluate validation data
    val_pr_auc, val_predictions = evaluate_model(
        model,
        X_val_tensor,
        y_val_tensor
    )

    # Update learning rate
    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "Epoch": epoch + 1,
        "Training Loss": average_loss,
        "Validation PR-AUC": val_pr_auc,
        "Learning Rate": current_lr
    })

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Loss: {average_loss:.4f} | "
        f"Validation PR-AUC: {val_pr_auc:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    # Save best model
    if val_pr_auc > best_val_pr_auc:
        best_val_pr_auc = val_pr_auc
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        os.makedirs("models", exist_ok=True)

        torch.save(
            model.state_dict(),
            "models/cancel_mlp.pt"
        )

    else:
        epochs_without_improvement += 1

    # Early stopping
    if epochs_without_improvement >= patience:
        print("Early stopping triggered!")
        break

print("Best epoch:", best_epoch)
print("Best validation PR-AUC:", best_val_pr_auc)

# Reload best model
best_model = CancelMLP(input_features).to(device)

best_model.load_state_dict(
    torch.load(
        "models/cancel_mlp.pt",
        map_location=device,
        weights_only=True
    )
)

best_model.eval()

# Save its validation logits
with torch.no_grad():
    saved_logits = best_model(X_val_tensor).clone()

# Reload into another fresh model
reloaded_model = CancelMLP(input_features).to(device)

reloaded_model.load_state_dict(
    torch.load(
        "models/cancel_mlp.pt",
        map_location=device,
        weights_only=True
    )
)

reloaded_model.eval()

with torch.no_grad():
    reloaded_logits = reloaded_model(X_val_tensor)

difference = torch.max(
    torch.abs(saved_logits - reloaded_logits)
).item()

print("Maximum logit difference:", difference)

assert torch.allclose(
    saved_logits,
    reloaded_logits,
    atol=1e-6,
    rtol=0
)

print("Checkpoint reload verification successful!")

import json

# Load Stage 2 threshold
with open("models/cancel_threshold.json", "r") as f:
    threshold_info = json.load(f)

print("Stage 2 threshold file:", threshold_info)

# Find best threshold using validation data
from sklearn.metrics import precision_recall_curve

val_pr_auc, val_predictions = evaluate_model(
    best_model,
    X_val_tensor,
    y_val_tensor
)

precision_values, recall_values, thresholds = precision_recall_curve(
    y_val_nn,
    val_predictions
)

# Calculate business cost for each threshold
costs = []

for threshold in thresholds:
    predictions = (val_predictions >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val_nn,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        fn * 120 + fp * 15
    ) / len(y_val_nn) * 1000

    costs.append(cost)

best_index = int(np.argmin(costs))
neural_threshold = float(thresholds[best_index])

print("Neural validation PR-AUC:", val_pr_auc)
print("Best neural threshold:", neural_threshold)
print("Validation cost per 1000:", costs[best_index])

# Prepare test labels
y_test_array = y_test.to_numpy()

# Stage 2 model predictions
stage2_probabilities = cancel_pipeline.predict_proba(test)[:, 1]

stage2_threshold = float(threshold_info["threshold"])

stage2_predictions = (
    stage2_probabilities >= stage2_threshold
).astype(int)

# Neural network test predictions
X_test_tensor = torch.tensor(
    X_test_processed,
    dtype=torch.float32
)

best_model.eval()

with torch.no_grad():
    neural_logits = best_model(X_test_tensor)
    neural_probabilities = torch.sigmoid(
        neural_logits
    ).cpu().numpy().ravel()

neural_predictions = (
    neural_probabilities >= neural_threshold
).astype(int)


# Function to calculate test metrics
def calculate_metrics(y_true, probabilities, predictions):

    pr_auc = average_precision_score(
        y_true, probabilities
    )

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        fn * 120 + fp * 15
    ) / len(y_true) * 1000

    return {
        "PR-AUC": pr_auc,
        "Precision": precision,
        "Recall": recall,
        "Cost INR per 1000": cost
    }


# Compare models
stage2_results = calculate_metrics(
    y_test_array,
    stage2_probabilities,
    stage2_predictions
)

neural_results = calculate_metrics(
    y_test_array,
    neural_probabilities,
    neural_predictions
)

comparison = pd.DataFrame(
    [stage2_results, neural_results],
    index=["Stage 2 Model", "Neural Network"]
)

print("\nFINAL TEST COMPARISON")
print(comparison.round(4))


# Create Stage 3 report
os.makedirs("reports", exist_ok=True)

history_df = pd.DataFrame(history)

history_df.to_csv(
    "reports/partB_neural_training_history.csv",
    index=False
)

# Create training history Markdown table
history_markdown = (
    "| Epoch | Training Loss | Validation PR-AUC | Learning Rate |\n"
    "|---:|---:|---:|---:|\n"
)

for _, row in history_df.iterrows():
    history_markdown += (
        f"| {int(row['Epoch'])} "
        f"| {row['Training Loss']:.4f} "
        f"| {row['Validation PR-AUC']:.4f} "
        f"| {row['Learning Rate']:.6f} |\n"
    )

# Create comparison Markdown table
comparison_markdown = (
    "| Model | PR-AUC | Precision | Recall | Cost INR per 1000 |\n"
    "|---|---:|---:|---:|---:|\n"
)

for model_name, row in comparison.iterrows():
    comparison_markdown += (
        f"| {model_name} "
        f"| {row['PR-AUC']:.4f} "
        f"| {row['Precision']:.4f} "
        f"| {row['Recall']:.4f} "
        f"| ₹{row['Cost INR per 1000']:.2f} |\n"
    )

report = f"""
# Stage 3 - Neural Network Challenger

## 1. Architecture

- Input features: 28
- Hidden layers: 64 and 32
- Output: 1
- Activation: ReLU
- Batch Normalization: Yes
- Initialization: Kaiming
- Total parameters: {actual_parameters}

## 2. Training Configuration

- Framework: PyTorch
- Optimizer: Adam
- Loss: BCEWithLogitsLoss
- Batch size: 256
- Maximum epochs: 60
- Early stopping patience: 8
- Best epoch: {best_epoch}
- Best validation PR-AUC: {best_val_pr_auc:.4f}
- Positive class weight: {pos_weight.item():.4f}

## 3. Training History

{history_markdown}

## 4. Checkpoint Verification

- Model: models/cancel_mlp.pt
- Maximum logit difference: {difference}
- Reload assertion: Passed

## 5. Thresholds

- Stage 2 threshold: {stage2_threshold}
- Neural network threshold: {neural_threshold:.6f}
- Neural validation cost per 1000: ₹{costs[best_index]:.2f}

## 6. Final Test Comparison

{comparison_markdown}

## 7. Recommendation

The Stage 2 model is recommended for deployment.
It achieved better PR-AUC, precision, recall and lower
operating cost than the neural network on the test set.

The neural network did not provide sufficient improvement
to justify replacing the simpler Stage 2 model.
"""

with open(
    "reports/partB_neural_challenger.md",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("Stage 3 report created successfully!")
print("reports/partB_neural_challenger.md")
