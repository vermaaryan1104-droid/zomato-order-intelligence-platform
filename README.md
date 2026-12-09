# Zomato Order Intelligence Platform

Zomato Order Intelligence Platform – Machine Learning Capstone Project.

## Project Overview

This project analyzes Zomato order data through data cleaning, statistical analysis, exploratory data analysis, and machine learning.

The project includes delivery time prediction, cancellation risk classification, and data-driven insights to support food delivery operations.

## Data Dictionary – orders.csv

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Unique customer identifier |
| restaurant_id | Unique restaurant identifier |
| order_ts | Date and time when the order was placed |
| city | City where the order was placed |
| items | Number of items in the order |
| order_value_inr | Order value in Indian Rupees |
| distance_km | Delivery distance in kilometres |
| prep_time_min | Restaurant preparation time in minutes |
| rider_load | Rider workload |
| weather | Weather condition during delivery |
| payment_mode | Payment method used for the order |
| promo_used | Indicates whether a promotional offer was used |
| delivery_time_min | Delivery time in minutes |
| cancelled | Indicates whether the order was cancelled |
| refund_issued | Indicates whether a refund was issued |

## Other Project Files

- `data/generate_data.py` – Generates the project datasets.
- `data/customers.csv` – Customer information.
- `data/restaurants.csv` – Restaurant information.
- `data/orders.csv` – Raw order dataset.
- `data/anomaly_truth.csv` – Anomaly reference data.
- `data/interactions.csv` – User interaction data.
- `data/tickets.csv` – Customer support ticket data.
- `data/golden_set.json` – Golden evaluation dataset.
- `data/help_center.json` – Help centre information.
- `src/cleaning.py` – Data cleaning functions.
- `src/features.py` – Feature engineering functions.
- `scripts/` – Analysis and machine learning scripts.
- `reports/` – Generated project reports.
- `models/` – Saved machine learning models.
- `tests/` – Project tests.

## Part A Outputs – Data Analysis

- Cleaned order dataset
- Training and testing datasets
- Imputed datasets
- Data cleaning audit
- Statistical analysis
- Exploratory data analysis
- Hypothesis testing
- NumPy and Pandas comparison

## Stage 1 – ETA Regression

Developed a machine learning model to predict food delivery time.

**Results:**
- Baseline test RMSE: 14.74962
- Final test RMSE: 6.36798
- RMSE improvement: 56.83%

Saved model: `models/eta_pipeline.joblib`

## Stage 2 – Cancellation Risk Classifier

Developed a classification model to predict whether a food delivery order is likely to be cancelled.

### Dataset

- Training records: 9,568
- Testing records: 2,392
- Positive class: `cancelled = 1`
- Training cancellations: 626
- Test cancellations: 157

### Models Compared

Five approaches were evaluated using stratified 5-fold cross-validation:

1. Logistic Regression
2. Logistic Regression with class weights
3. Logistic Regression with SMOTE
4. Random Forest with class weights
5. XGBoost with class imbalance weighting

**Selected model:** Logistic Regression, based on the highest mean cross-validated PR-AUC of 0.1986.

### Business Cost Optimization

- False Negative cost: ₹120
- False Positive cost: ₹15
- Selected decision threshold: 0.10
- Threshold selected using training out-of-fold predictions.

**Test results at threshold 0.10:**
- Precision: 0.1824
- Recall: 0.5032
- Cost: ₹6,132.94 per 1,000 orders

### Model Explainability

SHAP TreeExplainer with XGBoost was used to understand feature contributions and explain predictions for high-, medium- and low-risk orders.

Top five global features:

1. Distance
2. Order value
3. Cash-on-delivery payment
4. Average preparation time
5. Heavy rain

### Stage 2 Deliverables

- `scripts/partB_cancel_risk.py`
- `reports/partB_cancel_risk.md`
- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`

## Technologies Used

Python, Pandas, NumPy, SciPy, Scikit-learn, Imbalanced-learn, XGBoost, SHAP, Matplotlib, Seaborn and Joblib.


## Stage 3 - PyTorch Neural Network Challenger

Built a neural network using PyTorch to predict order cancellation risk.

### Architecture
- Input features: 28
- Hidden layers: 64 and 32 neurons
- Batch Normalization and ReLU
- Output: 1 neuron
- Total trainable parameters: 4,161

### Training
- Optimizer: Adam
- Loss: BCEWithLogitsLoss
- Batch size: 256
- Early stopping with patience 8
- Best epoch: 8
- Best validation PR-AUC: 0.2127

### Test Results

| Model | PR-AUC | Precision | Recall | Cost per 1000 |
|---|---:|---:|---:|---:|
| Stage 2 | 0.2403 | 0.1824 | 0.5032 | ₹6,132.94 |
| Neural Network | 0.1778 | 0.1559 | 0.4904 | ₹6,628.34 |

### Conclusion
The Stage 2 model performed better than the neural network on all four test metrics. Therefore, Stage 2 remains the recommended model.

### Stage 3 Files
- `scripts/partB_neural_challenger.py`
- `models/cancel_mlp.pt`
- `reports/partB_neural_challenger.md`
- `reports/partB_neural_training_history.csv`
