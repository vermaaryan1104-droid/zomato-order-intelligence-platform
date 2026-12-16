# ETA Model Card

## 1. Model Overview
- **Model name:** ETA Regression Pipeline
- **Model type:** Regression
- **Target:** `delivery_time_min`
- **Saved model:** `models/eta_pipeline.joblib`
- **Purpose:** Predict estimated food delivery time in minutes.

## 2. Intended Use
This model estimates delivery time to support customer information and delivery operations.

The prediction is an estimate, not a guaranteed delivery time. It must not be used alone to penalize delivery partners.

## 3. Training Data
- Training rows: 9,568
- Test rows: 2,392
- Data type: Synthetic Zomato-style order data.
- Feature engineering is performed inside the saved pipeline.
- Customer and order identifiers are excluded from model features.
- `prep_time_min` and `rider_load` are excluded because they may not be available when the initial ETA is predicted.

## 4. Model Performance

| Metric | Result |
|---|---:|
| Baseline RMSE | 14.74962 minutes |
| Final RMSE | 6.36798 minutes |
| R² | 0.81359 |
| RMSE improvement | 56.83% |

### Performance by City

| City | Test Orders | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 6.1839 |
| Delhi | 450 | 6.1505 |
| Hyderabad | 426 | 6.2859 |
| Mumbai | 525 | 6.2620 |
| Pune | 473 | 6.9349 |

### Performance by Distance

| Distance Group | Test Orders | RMSE |
|---|---:|---:|
| Short (≤3 km) | 950 | 5.3393 |
| Medium (3–7 km) | 1,021 | 5.6772 |
| Long (>7 km) | 330 | 7.6048 |

## 5. Limitations
- The dataset is synthetic and may not represent real-world delivery conditions.
- Prediction errors are higher for long-distance orders.
- Performance differs across cities.
- Weather, traffic, restaurant delays, and operational conditions may change over time.
- Model performance should be monitored for data drift.

## 6. Ethical Considerations
- ETA predictions are estimates and should be communicated accordingly.
- Delivery partners should not be penalized automatically based on model predictions.
- Performance should be monitored across cities and distance groups.
- Prediction logs should not contain customer identifiers or raw request data.
- Significant drift should trigger investigation and human review.

## 7. Monitoring and Release
- Release gates must pass before deployment.
- Monitor prediction counts and latency.
- Monitor feature drift using PSI and KS statistics.
- Review significant drift before deciding on retraining.
- Keep human oversight for important operational decisions.