# Part B – Cancellation Risk Classifier

## Task 9: Framing and Imbalance Diagnostics

### 1. Positive class

The positive class is `cancelled = 1`, representing a cancelled order.

### 2. Class distribution

| Dataset | Not Cancelled (0) | Cancelled (1) | Total |
|---|---:|---:|---:|
| Training | 8,942 | 626 | 9,568 |
| Test | 2,235 | 157 | 2,392 |

### 3. Baseline metrics

- Dummy classifier: `DummyClassifier(strategy="most_frequent")`
- Dummy test accuracy: **0.93436**
- No-skill PR-AUC: **0.06564**
- Predicted cancellations: **0**

### 4. Metric selection

Accuracy is misleading because the dataset is imbalanced: a classifier that predicts every order as not cancelled achieves 93.44% accuracy while missing every cancellation. ROC-AUC can also hide poor performance on the rare positive class, whereas PR-AUC focuses on precision and recall and is therefore more informative for cancellation detection.

## Task 10: Leakage Demonstration

- Positive class: `cancelled = 1`.
- Leakage demonstration model: Logistic Regression.
- Intentionally included leakage columns:
  - `refund_issued`
  - `delivery_time_min`
- Test ROC-AUC with leakage columns: **0.9978**.

### Explanation

The ROC-AUC is unusually high because the model uses information that becomes available only after the order outcome. `refund_issued` and `delivery_time_min` are not reliably available at order time, so both columns are excluded from all remaining cancellation-risk models.

### Leakage Register

| Column | Decision | Reason |
|---|---|---|
| refund_issued | Excluded | Future refund outcome; unavailable at order time. |
| delivery_time_min | Excluded | Post-order delivery outcome; unavailable at order time. |
| prep_time_min | Excluded | Assumed unavailable at initial order time. |
| rider_load | Excluded | Assumed unavailable at initial order time. |
| is_value_outlier | Excluded | Data-quality flag, not assumed available at serving time. |


## Task 11: Logistic Regression Models

### Default Logistic Regression

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 2232 | 3 |
| Actual 1 | 151 | 6 |

| Metric | Score |
|---|---:|
| Accuracy | 0.9356 |
| Precision | 0.6667 |
| Recall | 0.0382 |
| F1-score | 0.0723 |

### Class-weighted Logistic Regression

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 1588 | 647 |
| Actual 1 | 55 | 102 |

| Metric | Score |
|---|---:|
| Accuracy | 0.7065 |
| Precision | 0.1362 |
| Recall | 0.6497 |
| F1-score | 0.2252 |

### Manual verification

Manual accuracy, precision, recall and F1 calculations matched scikit-learn for both models. All assertions passed.

### Five sample test predictions

| Order ID | Actual | Predicted | Probability |
|---:|---:|---:|---:|
| 100376 | 0 | 0 | 0.0290 |
| 105045 | 0 | 0 | 0.0585 |
| 105272 | 0 | 0 | 0.0182 |
| 104708 | 0 | 0 | 0.0335 |
| 101619 | 1 | 0 | 0.1211 |

### Interpretation

Class weighting increased cancellation recall from 3.82% to 64.97%, while reducing accuracy and precision. It detects more cancelled orders but also generates more false positives.

## Task 12: Five-Model Cross-Validation Comparison

- Method: StratifiedKFold
- Number of folds: 5
- Shuffle: True
- Random state: 42
- Same folds used for all five models.
- SMOTE was applied inside the imbalanced-learn training pipeline.
- Logistic Regression used drop-first encoding; Random Forest and XGBoost used full one-hot encoding.
- All models used Stage 1 feature engineering.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC Std |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Default | 0.3924 | 0.0160 | 0.0306 | 0.1986 | 0.7325 | 0.0196 |
| Logistic Balanced | 0.1331 | 0.6438 | 0.2206 | 0.1915 | 0.7303 | 0.0191 |
| Logistic SMOTE | 0.1317 | 0.6326 | 0.2180 | 0.1935 | 0.7273 | 0.0165 |
| Random Forest | 0.2700 | 0.0575 | 0.0939 | 0.1737 | 0.7129 | 0.0103 |
| XGBoost | 0.1643 | 0.4840 | 0.2451 | 0.1865 | 0.7136 | 0.0218 |

### Model Selection

Logistic Default achieved the highest mean PR-AUC of 0.1986.

The difference between Logistic Default and Logistic SMOTE is 0.0051, which is smaller than the Logistic Default PR-AUC fold standard deviation of 0.0196.

Therefore, the top two models are considered a near tie rather than a clearly superior result.

## Task 13: Decision Tree, Gini and Pruning

### 1. Unlimited-depth Decision Tree

The decision tree was trained using the Gini criterion without a maximum depth restriction.

| Metric | Score |
|---|---:|
| Training PR-AUC | 1.0000 |
| Test PR-AUC | 0.0789 |
| Train-Test Gap | 0.9211 |

### 2. Manual Root Gini Calculation

| Calculation | Result |
|---|---:|
| Manual Root Gini | 0.1222916096 |
| Library Root Gini | 0.1222916096 |

The manual Gini calculation matched the scikit-learn root impurity within the required tolerance of 1e-9.

**Gini assertion: PASSED**

### 3. Pruned Decision Tree

Pruning settings:
- Criterion: Gini
- Maximum depth: 5
- Minimum samples per leaf: 20

| Metric | Score |
|---|---:|
| Training PR-AUC | 0.2226 |
| Test PR-AUC | 0.2003 |
| Train-Test Gap | 0.0223 |

### 4. Comparison and Interpretation

| Metric | Unlimited Tree | Pruned Tree |
|---|---:|---:|
| Training PR-AUC | 1.0000 | 0.2226 |
| Test PR-AUC | 0.0789 | 0.2003 |
| Train-Test Gap | 0.9211 | 0.0223 |

Pruning reduced the train-test gap by 0.8988 and improved test PR-AUC from 0.0789 to 0.2003. The unlimited tree overfits the training data, while the pruned tree generalizes better to unseen orders.

### 5. Pruned Decision Tree Rules

The following rules were printed from the pruned tree, limited to depth 4:

```text
PASTE THE PRUNED TREE RULES FROM YOUR TERMINAL OUTPUT HERE
```

The printed rules show how order distance, payment mode, order value, weather, restaurant frequency and other features contribute to cancellation predictions.

## Task 14: Threshold Optimization and Business Cost

### 1. Business Cost Assumptions

- False Negative (missed cancellation): ₹120
- False Positive (incorrect cancellation alert): ₹15

### 2. Threshold Selection

Out-of-fold probabilities were generated using five-fold stratified cross-validation on the training data. Thresholds from 0.05 to 0.95 were evaluated using the business cost formula.

**Selected threshold: 0.10**

Minimum training OOF cost: **₹6,256.79 per 1,000 orders**

The threshold was selected using training OOF predictions only, without using test labels.

### 3. Test Results at Optimized Threshold

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 1,881 | 354 |
| Actual 1 | 78 | 79 |

| Metric | Score |
|---|---:|
| Precision | 0.1824 |
| Recall | 0.5032 |
| Cost per 1,000 orders | ₹6,132.94 |

### 4. Comparison with Standard Threshold (0.50)

| Metric | Threshold 0.10 | Threshold 0.50 |
|---|---:|---:|
| Precision | 0.1824 | 0.6667 |
| Recall | 0.5032 | 0.0382 |
| False Negatives | 78 | 151 |
| False Positives | 354 | 3 |
| Cost per 1,000 orders | ₹6,132.94 | ₹7,594.06 |

### 5. Conclusion

The optimized threshold of 0.10 reduces the estimated test business cost by ₹1,461.12 per 1,000 orders compared with the standard threshold. It improves cancellation recall from 3.82% to 50.32%, although precision decreases because more completed orders are flagged.

The selected threshold is saved in `models/cancel_threshold.json`.

## Task 15: SHAP Explainability

### 1. Model Used

XGBoost was fitted on the complete training dataset for tree-based SHAP explanations because Logistic Regression was selected as the best model by mean PR-AUC.

SHAP calculation completed successfully.

- SHAP matrix shape: 2392 × 33
- Base value: 0.184371
- SHAP additivity assertions: PASSED

### 2. Top Five Important Features

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | Distance (km) | 0.514748 |
| 2 | Order value | 0.464086 |
| 3 | Payment mode (COD) | 0.399618 |
| 4 | Average preparation time | 0.174246 |
| 5 | Heavy rain | 0.143398 |

Distance, order value and payment mode have the highest global SHAP importance in this model.

### 3. Individual Order Explanations

#### A. Highest-risk order

- Order ID: 108498
- Cancellation probability: 93.34%
- Base value: 0.184371
- Raw model output: 2.639776

| Feature | SHAP Contribution | Effect |
|---|---:|---|
| Distance | +1.372264 | Increases risk |
| Order value | -0.169180 | Decreases risk |
| COD payment | +0.549215 | Increases risk |

**Operations interpretation:** This order has high predicted cancellation risk. The operations team should review the long delivery distance and COD payment before deciding on intervention.

#### B. Median-risk order

- Order ID: 106159
- Cancellation probability: 25.33%
- Base value: 0.184371
- Raw model output: -1.080979

| Feature | SHAP Contribution | Effect |
|---|---:|---|
| Distance | -0.365916 | Decreases risk |
| Order value | -0.533371 | Decreases risk |
| COD payment | -0.262020 | Decreases risk |

**Operations interpretation:** The three strongest feature contributions reduce predicted cancellation risk, so this order does not need the same level of attention as a high-risk order.

#### C. Lowest-risk order

- Order ID: 100533
- Cancellation probability: 0.31%
- Base value: 0.184371
- Raw model output: -5.781080

| Feature | SHAP Contribution | Effect |
|---|---:|---|
| Distance | -1.249999 | Decreases risk |
| Order value | -2.140090 | Decreases risk |
| COD payment | -0.333231 | Decreases risk |

**Operations interpretation:** The model predicts very low cancellation risk for this order, so normal order processing is appropriate.

### 4. SHAP Additivity Verification

For all three selected orders, the base value plus the sum of SHAP contributions matched the XGBoost raw model output within the required tolerance of 1e-4.

**All three SHAP additivity assertions PASSED.**

### 5. Conclusion

SHAP explanations show that distance, order value and payment mode are important contributors to cancellation predictions. These explanations can help operations teams understand individual risk predictions and prioritize orders for review.

## Task 16: Save Final Cancellation Pipeline

The final cancellation-risk pipeline was fitted using the training dataset and saved as:

`models/cancel_pipeline.joblib`

The pipeline includes:
- Feature engineering using `build_features` as the first step.
- Data preprocessing.
- Logistic Regression classifier selected based on the highest mean cross-validated PR-AUC.

**File verification:**

| Check | Result |
|---|---|
| Pipeline saved | Yes |
| File size | 0.01 MB |
| Maximum allowed size | 25 MB |
| File verification | Passed |

The final pipeline was successfully saved and verified.