# Cancellation Risk Model Card

## 1. Model Overview
- **Model name:** Cancellation Risk Pipeline
- **Model type:** Classification
- **Target:** `cancelled`
- **Saved model:** `models/cancel_pipeline.joblib`
- **Selected model:** Logistic Regression
- **Purpose:** Estimate the probability that an order will be cancelled.

## 2. Intended Use
The model can help operations teams identify orders that may need proactive support.

It must not be used by itself to automatically reject orders, penalize delivery partners, or deny customer services.

## 3. Training Data
- Training rows: 9,568
- Test rows: 2,392
- Data type: Synthetic Zomato-style order data.
- The saved pipeline performs feature engineering and preprocessing.

## 4. Model Performance

| Metric | Result |
|---|---:|
| Mean cross-validation PR-AUC | 0.1986 |
| Test PR-AUC | 0.2403 |
| Test precision | 0.1824 |
| Test recall | 0.5032 |
| Decision threshold | 0.10 |
| Cost per 1,000 test orders | ₹6,132.94 |

The threshold was selected using an asymmetric cost approach:
- False negative cost: ₹120
- False positive cost: ₹15
- Training out-of-fold cost per 1,000 orders: ₹6,256.79

## 5. Fairness Evaluation

The following results use the saved decision threshold of 0.10.

| City | Orders | Selection Rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 17.95% | 42.42% | 16.29% | 15.05% |
| Delhi | 450 | 15.11% | 56.00% | 12.71% | 20.59% |
| Hyderabad | 426 | 15.96% | 55.17% | 13.10% | 23.53% |
| Mumbai | 525 | 23.24% | 62.07% | 20.97% | 14.75% |
| Pune | 473 | 17.34% | 41.46% | 15.05% | 20.73% |

### Overall Fairness Indicators
- Demographic parity difference: 0.0813
- Equal opportunity difference: 0.2061
- Selection ratio: 0.6503
- 80% rule check: Not satisfied.

These results are screening signals, not proof of unlawful discrimination. Each city has a relatively small number of actual cancellations, so the metrics have uncertainty.

## 6. Limitations
- Precision is approximately 18%, meaning many flagged orders do not actually cancel.
- The dataset is synthetic and may not represent real-world behaviour.
- Cancellation rates and operational conditions may change.
- Performance differs across cities.
- Small numbers of cancellation cases per city make fairness comparisons uncertain.
- Probability calibration should also be assessed.

## 7. Ethical Considerations
- Predictions should support human review, not automatic penalties.
- Investigate data quality and operational differences between cities.
- Monitor fairness metrics regularly.
- Protect customer and delivery-partner information.
- Review model performance before changing the decision threshold.

## 8. Monitoring and Release
- Run release gates before deployment.
- Monitor prediction counts, errors, and latency.
- Monitor data drift using PSI and KS statistics.
- Investigate significant drift before retraining.
- Keep human oversight for important operational decisions.