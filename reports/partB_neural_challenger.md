
# Stage 3 - Neural Network Challenger

## 1. Architecture

- Input features: 28
- Hidden layers: 64 and 32
- Output: 1
- Activation: ReLU
- Batch Normalization: Yes
- Initialization: Kaiming
- Total parameters: 4161

## 2. Training Configuration

- Framework: PyTorch
- Optimizer: Adam
- Loss: BCEWithLogitsLoss
- Batch size: 256
- Maximum epochs: 60
- Early stopping patience: 8
- Best epoch: 8
- Best validation PR-AUC: 0.2127
- Positive class weight: 14.2774

## 3. Training History

| Epoch | Training Loss | Validation PR-AUC | Learning Rate |
|---:|---:|---:|---:|
| 1 | 1.2849 | 0.1354 | 0.001000 |
| 2 | 1.1730 | 0.1668 | 0.001000 |
| 3 | 1.1340 | 0.1781 | 0.001000 |
| 4 | 1.1061 | 0.1899 | 0.001000 |
| 5 | 1.0808 | 0.1979 | 0.001000 |
| 6 | 1.0619 | 0.2061 | 0.001000 |
| 7 | 1.0505 | 0.2116 | 0.001000 |
| 8 | 1.0333 | 0.2127 | 0.001000 |
| 9 | 1.0238 | 0.2097 | 0.001000 |
| 10 | 1.0034 | 0.2095 | 0.001000 |
| 11 | 0.9950 | 0.2079 | 0.001000 |
| 12 | 0.9856 | 0.2094 | 0.000500 |
| 13 | 0.9674 | 0.2104 | 0.000500 |
| 14 | 0.9639 | 0.2064 | 0.000500 |
| 15 | 0.9535 | 0.2068 | 0.000500 |
| 16 | 0.9484 | 0.2074 | 0.000250 |


## 4. Checkpoint Verification

- Model: models/cancel_mlp.pt
- Maximum logit difference: 0.0
- Reload assertion: Passed

## 5. Thresholds

- Stage 2 threshold: 0.1
- Neural network threshold: 0.575596
- Neural validation cost per 1000: ₹6387.15

## 6. Final Test Comparison

| Model | PR-AUC | Precision | Recall | Cost INR per 1000 |
|---|---:|---:|---:|---:|
| Stage 2 Model | 0.2403 | 0.1824 | 0.5032 | ₹6132.94 |
| Neural Network | 0.1778 | 0.1559 | 0.4904 | ₹6628.34 |



## 7. Recommendation

The Stage 2 Logistic Regression model is recommended for deployment. It achieved better test PR-AUC (0.2403 vs 0.1778), precision (0.1824 vs 0.1559), and recall (0.5032 vs 0.4904). Its estimated operating cost was also lower at ₹6,132.94 per 1,000 orders, compared with ₹6,628.34 for the neural network. Logistic Regression is simpler to interpret through its feature coefficients, while the neural network is more complex and less transparent. Since the neural network did not improve predictive performance or operating cost, it does not justify replacing the Stage 2 model.
