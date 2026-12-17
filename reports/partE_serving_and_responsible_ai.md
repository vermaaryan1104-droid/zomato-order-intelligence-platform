## 1. Privacy Audit

### 1.1 Classification of generated data fields

Classification categories:
- **Direct identifier:** Directly identifies an order, customer, user, restaurant or support record.
- **Quasi-identifier:** May contribute to identification when combined with other information.
- **Non-identifying:** Does not directly identify an individual or entity in this project context.

#### customers.csv

| Field | Classification | Reason |
|---|---|---|
| customer_id | Direct identifier | Identifies a customer |
| city | Quasi-identifier | Location information |
| monthly_orders | Non-identifying | Aggregated behaviour |
| avg_order_value_inr | Non-identifying | Spending summary |
| promo_share | Non-identifying | Aggregated promotion behaviour |
| late_night_share | Non-identifying | Aggregated ordering behaviour |

#### restaurants.csv

| Field | Classification | Reason |
|---|---|---|
| restaurant_id | Direct identifier | Identifies a restaurant |
| cuisine | Non-identifying | Restaurant category |
| rating | Non-identifying | Rating statistic |
| avg_prep_min | Non-identifying | Operational statistic |
| price_tier | Non-identifying | Price category |

#### orders.csv

| Field | Classification | Reason |
|---|---|---|
| order_id | Direct identifier | Identifies an order |
| customer_id | Direct identifier | Identifies a customer |
| restaurant_id | Direct identifier | Identifies a restaurant |
| order_ts | Quasi-identifier | Transaction timing |
| city | Quasi-identifier | Location information |
| items | Non-identifying | Order quantity |
| order_value_inr | Non-identifying | Transaction amount |
| distance_km | Non-identifying | Delivery distance |
| prep_time_min | Non-identifying | Preparation duration |
| rider_load | Non-identifying | Operational workload |
| weather | Non-identifying | Weather category |
| payment_mode | Quasi-identifier | May help link transactions |
| promo_used | Non-identifying | Promotion indicator |
| delivery_time_min | Non-identifying | Delivery duration |
| cancelled | Non-identifying | Order outcome |
| refund_issued | Non-identifying | Refund outcome |

#### anomaly_truth.csv

| Field | Classification | Reason |
|---|---|---|
| order_id | Direct identifier | Links to an order |

#### interactions.csv

| Field | Classification | Reason |
|---|---|---|
| user_id | Direct identifier | Identifies a user |
| restaurant_id | Direct identifier | Identifies a restaurant |
| rating | Non-identifying | Rating value |

#### tickets.csv

| Field | Classification | Reason |
|---|---|---|
| ticket_id | Direct identifier | Identifies a support ticket |
| text | Quasi-identifier | Free text may contain personal information |
| category | Non-identifying | Support category |

#### golden_set.json

| Key | Classification | Reason |
|---|---|---|
| question | Quasi-identifier | Text may contain identifying details |
| expected_doc_id | Non-identifying | Policy document reference |

#### help_center.json

| Key | Classification | Reason |
|---|---|---|
| doc_id | Non-identifying | Policy document reference |
| text | Non-identifying | General help-centre policy content |

### 1.2 Prediction logging decision

The project chooses to store **no identifiers** in prediction logs.

The prediction log contains only:
- Timestamp
- Model version
- Endpoint
- Prediction
- Confidence
- Latency in milliseconds

Customer IDs, order IDs, restaurant IDs, raw request bodies and support questions are excluded.

**Pseudonymisation:** Replaces identifying information with artificial identifiers while retaining a possible re-identification link.

**Anonymisation:** Removes identifying information so individuals cannot reasonably be re-identified.

**Reason for the decision:** The current monitoring system does not require identifiers to calculate prediction counts, cancellation-flag rates or latency percentiles. Therefore, storing identifiers, even pseudonymised ones, is unnecessary for this project.

### 1.3 Privacy limitations

Free-text support messages may contain personal information. They should be handled carefully and should not be copied into prediction logs. Field classifications are based on the intended meaning of the generated fields; combinations of otherwise non-identifying fields may still create privacy risks.

### 1.4 Extended data-file coverage

The privacy review was extended to include source datasets, derived datasets, analytical reports and prediction logs.

#### Additional source and derived data files

#### Complete source and derived data-file coverage

The following inventory was generated from the actual headers of every CSV and JSON file in the `data/` directory. Every field is classified individually.

Classification:
- **Direct identifier:** Identifies an order, customer, user, restaurant or record.
- **Quasi-identifier:** May contribute to identification when combined with other information.
- **Non-identifying:** Does not directly identify an individual or entity in this synthetic project context.

**1. `anomaly_truth.csv`**

| Field | Classification | Reason |
|---|---|---|
| order_id | Direct identifier | Links to an individual order |

**2. `customers.csv`**

| Field | Classification | Reason |
|---|---|---|
| customer_id | Direct identifier | Identifies a customer record |
| city | Quasi-identifier | Location information |
| monthly_orders | Non-identifying | Aggregated behaviour |
| avg_order_value_inr | Non-identifying | Spending summary |
| promo_share | Non-identifying | Aggregated promotion behaviour |
| late_night_share | Non-identifying | Aggregated ordering behaviour |

**3. `golden_set.json`**

| Field | Classification | Reason |
|---|---|---|
| question | Quasi-identifier | Free text may contain identifying details |
| expected_doc_id | Non-identifying | Policy document reference |

**4. `help_center.json`**

| Field | Classification | Reason |
|---|---|---|
| doc_id | Non-identifying | Synthetic policy reference |
| text | Non-identifying | Synthetic policy content; review any future user-provided text |

**5. `interactions.csv`**

| Field | Classification | Reason |
|---|---|---|
| user_id | Direct identifier | Identifies a user record |
| restaurant_id | Direct identifier | Identifies a restaurant record |
| rating | Non-identifying | Rating value |

**6. `oos_questions.json`**

| Field | Classification | Reason |
|---|---|---|
| question | Quasi-identifier | Free text may contain identifying details |

**7. `orders.csv`**

| Field | Classification | Reason |
|---|---|---|
| order_id | Direct identifier | Identifies an order |
| customer_id | Direct identifier | Identifies a customer |
| restaurant_id | Direct identifier | Identifies a restaurant |
| order_ts | Quasi-identifier | Transaction timing |
| city | Quasi-identifier | Location information |
| items | Non-identifying | Order quantity |
| order_value_inr | Non-identifying | Transaction amount |
| distance_km | Non-identifying | Delivery distance |
| prep_time_min | Non-identifying | Preparation duration |
| rider_load | Non-identifying | Operational workload |
| weather | Non-identifying | Weather category |
| payment_mode | Quasi-identifier | May contribute to transaction linkage |
| promo_used | Non-identifying | Promotion indicator |
| delivery_time_min | Non-identifying | Delivery duration |
| cancelled | Non-identifying | Order outcome |
| refund_issued | Non-identifying | Refund outcome |

**8. `orders_cleaned.csv`**

Contains the same 16 fields and classifications as `orders.csv`. Cleaning does not remove the order, customer or restaurant identifiers.

**9. `restaurants.csv`**

| Field | Classification | Reason |
|---|---|---|
| restaurant_id | Direct identifier | Identifies a restaurant |
| cuisine | Non-identifying | Restaurant category |
| rating | Non-identifying | Rating statistic |
| avg_prep_min | Non-identifying | Operational statistic |
| price_tier | Non-identifying | Price category |

**10. `test.csv` and `train.csv`**

Both files contain the following 17 fields:

| Field | Classification | Reason |
|---|---|---|
| order_id | Direct identifier | Identifies an order |
| customer_id | Direct identifier | Identifies a customer |
| restaurant_id | Direct identifier | Identifies a restaurant |
| order_ts | Quasi-identifier | Transaction timing |
| city | Quasi-identifier | Location information |
| items | Non-identifying | Order quantity |
| order_value_inr | Non-identifying | Transaction amount |
| distance_km | Non-identifying | Delivery distance |
| prep_time_min | Non-identifying | Preparation duration |
| rider_load | Non-identifying | Operational workload |
| weather | Non-identifying | Weather category |
| payment_mode | Quasi-identifier | May contribute to transaction linkage |
| promo_used | Non-identifying | Promotion indicator |
| delivery_time_min | Non-identifying | Delivery duration |
| cancelled | Non-identifying | Order outcome |
| refund_issued | Non-identifying | Refund outcome |
| is_value_outlier | Non-identifying | Derived outlier flag |

**11. `test_imputed.csv` and `train_imputed.csv`**

Both files contain the same 17 fields and classifications as `test.csv` and `train.csv`. Imputation does not remove identifiers or quasi-identifiers.

**12. `tickets.csv`**

| Field | Classification | Reason |
|---|---|---|
| ticket_id | Direct identifier | Identifies a support ticket |
| text | Quasi-identifier | Free text may contain personal information |
| category | Non-identifying | Support category |

### Coverage summary

| File group | Number of files | Coverage |
|---|---:|---|
| Source CSV and JSON files | 9 | Every listed field classified |
| Cleaned and split order datasets | 5 | Every listed field classified |
| **Total** | **14** | **Complete header inventory** |

This audit classifies field types based on their intended meaning. It does not establish that every record is free of personal information. Free-text fields, timestamps and combinations of fields require continued review.
#### Prediction log review

The inspected `logs/predictions.jsonl` records contain:

- `timestamp` — Quasi-identifier.
- `model_version` — Non-identifying.
- `endpoint` — Non-identifying.
- `prediction` — Non-identifying.
- `confidence` — Non-identifying.
- `latency_ms` — Non-identifying.

No direct customer, order or restaurant identifiers were present in the inspected log samples.

#### Inspection limitations

The review examined file headers, selected report records and sample JSON/JSONL records. It did not establish that every record in every file is free of personal information. Free-text fields and precise timestamps require continued review.

Derived datasets retain identifiers when those columns are carried forward from source datasets. Statistical summaries should not automatically be treated as anonymous.

Access to source and derived datasets should be restricted, and prediction logs should continue excluding direct identifiers and raw request bodies.

## Human Oversight Policy

The cancellation-risk model uses three operational risk bands based on
the cost-optimised threshold of 0.10 and the standard comparison
threshold of 0.50.

| Risk band | Probability | Expected orders per 1,000 | Action |
|---|---|---:|---|
| Low | Below 0.10 | 818.98 | No action |
| Medium | 0.10 to below 0.50 | 177.26 | Proactive confirmation message |
| High | 0.50 or above | 3.76 | Human support call |

### Test-set cost analysis

Evaluation was performed on 2,392 test orders.

| Risk band | Relevant errors | Estimated error cost |
|---|---:|---:|
| Low | 78 missed cancellations | ₹9,360 |
| Medium | 351 false alerts | ₹5,265 |
| High | 3 false alerts | ₹45 |
| **Total** | | **₹14,670** |

Total estimated model error cost per 1,000 orders: **₹6,132.94**.

Cost assumptions:
- Missed cancellation: ₹120.
- False alert: ₹15.
- Operational costs of confirmation messages and human support calls
  are not included.

High-risk cases should receive human review before significant
operational action. Model predictions support human decisions and do
not replace human oversight.

These are proposed operational bands anchored to the selected 0.10
threshold and the 0.50 comparison threshold.

## Drift Detection

Drift was evaluated using `data/train.csv` as the reference dataset and compared against:

1. The original `data/test.csv`.
2. A deliberately shifted test dataset where `distance_km` was increased by 4 and weather values were changed until `heavy_rain` represented exactly 25% of test rows.

PSI interpretation:
- No drift: PSI below 0.10.
- Monitor: PSI from 0.10 to 0.20.
- Significant drift: PSI above 0.20.
### Table 1 — Train vs test drift results

| Feature | PSI | KS statistic | KS p-value | Bins / categories | Drift status |
|---|---:|---:|---:|---:|---|
| items | 0.000744 | 0.008048 | 0.999620 | 6 | No drift |
| order_value_inr | 0.001676 | 0.013273 | 0.886114 | 10 | No drift |
| distance_km | 0.003085 | 0.014177 | 0.847073 | 10 | No drift |
| prep_time_min | 0.002971 | 0.014361 | 0.832381 | 10 | No drift |
| rider_load | 0.000899 | 0.004769 | 1.000000 | 5 | No drift |
| promo_used | 0.000000 | 0.008048 | 0.999620 | 1 | No drift |
| weather | 0.000682 | — | — | 4 categories | No drift |

### Table 2 — Train vs shifted test drift results

| Feature | PSI | KS statistic | KS p-value | Bins / categories | Drift status |
|---|---:|---:|---:|---:|---|
| items | 0.000744 | 0.008048 | 0.999620 | 6 | No drift |
| order_value_inr | 0.001676 | 0.013273 | 0.886114 | 10 | No drift |
| distance_km | 9.536578 | 0.617845 | 3.409053e-321 | 10 | Significant drift |
| prep_time_min | 0.002971 | 0.014361 | 0.832381 | 10 | No drift |
| rider_load | 0.000899 | 0.004769 | 1.000000 | 5 | No drift |
| promo_used | 0.000000 | 0.008048 | 0.999620 | 1 | No drift |
| weather | 0.232559 | — | — | 4 categories | Significant drift |
### Feature notes

- `prep_time_min` and `rider_load` are monitored as data inputs but are marked as **not model features** because they were excluded from the model through the leakage review.
- `promo_used` has one bin because its quantile edges collapse to a single distinct bin. Its PSI is zero by definition.
- Weather PSI uses four categories: `clear`, `rain`, `heavy_rain`, and `missing`. KS testing is not applicable to this categorical comparison.
- Duplicate quantile edges were removed when calculating numeric PSI, so the actual bin count is reported for each feature.

### Shifted dataset verification

The shifted dataset contained 2,392 rows. Exactly 598 weather values were changed to `heavy_rain`, representing 25% of the dataset. The distance shift and weather shift were both detected as significant drift.

### Retraining policy

The team will investigate any feature with PSI above 0.10 and consider retraining when significant drift above 0.20 persists and is supported by performance degradation or operational evidence. Retraining must pass the existing release gates and fairness checks before deployment.
## Fairness Analysis

The cancellation-risk model was evaluated across five cities using the saved decision threshold of 0.10.

### Per-city fairness metrics

| City | Orders | Actual cancellations | Flagged orders | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 93 | 17.95% | 42.42% | 16.29% | 15.05% |
| Delhi | 450 | 25 | 68 | 15.11% | 56.00% | 12.71% | 20.59% |
| Hyderabad | 426 | 29 | 68 | 15.96% | 55.17% | 13.10% | 23.53% |
| Mumbai | 525 | 29 | 122 | 23.24% | 62.07% | 20.97% | 14.75% |
| Pune | 473 | 41 | 82 | 17.34% | 41.46% | 15.05% | 20.73% |

### Overall fairness indicators

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.0813 |
| Equal opportunity difference | 0.2061 |
| Selection ratio | 0.6503 |
| 80% rule | Flagged |

The selection ratio is below 0.80, so it is flagged for further investigation.

### Interpretation

Mumbai has the highest selection rate (23.24%) and true-positive rate (62.07%). Delhi has the lowest selection rate (15.11%), while Pune has the lowest true-positive rate (41.46%).

The number of actual cancellations in each city is relatively small (25–41). Therefore, these differences should be interpreted cautiously and do not, by themselves, establish discrimination.

### Mitigation and trade-off

The team should investigate data quality and operational differences across cities, collect more representative observations, and monitor city-level metrics over time.

If recalibration or city-specific adjustments are considered, they must be tested before deployment. Such changes may improve fairness indicators but could reduce precision, increase false alerts and operating costs, or change the number of missed cancellations. The team should evaluate these trade-offs before making a decision.

## Supporting Documentation

The following documents provide additional details and evidence for this project:

1. **ETA Model Card:** `docs/model_card_eta.md` — documents the ETA model, performance metrics, intended use, limitations and evaluation.
2. **Cancellation Risk Model Card:** `docs/model_card_cancel_risk.md` — documents the cancellation-risk model, evaluation metrics, threshold and limitations.
3. **Project Decisions:** `docs/decisions.md` — records important technical decisions, risk management, deployment choices, and human oversight policies.

These documents should be reviewed alongside this Part E report.