# Project Decisions and Risk Register

## 1. Decision Log

### Decision 1: Cancellation Risk Threshold
- **Context:** Missing a real cancellation and incorrectly flagging an order have different business costs.
- **Decision:** Use a decision threshold of 0.10.
- **Reason:** The threshold was selected using an asymmetric cost approach.
- **Consequence:** More orders may be flagged for review. Human review is required before operational action.

### Decision 2: Prediction Log Privacy
- **Context:** Prediction logs are useful for monitoring but may expose personal information.
- **Decision:** Store only timestamp, model version, endpoint, prediction, confidence, and latency.
- **Consequence:** Logs support monitoring without storing customer IDs, restaurant IDs, or raw request data.

### Decision 3: API Deployment
- **Context:** The FastAPI application needs a reproducible deployment environment.
- **Decision:** Package the API in a Docker image using Docker Desktop and the Docker CLI. Generate the ChromaDB policy index and download the cross-encoder model during image build.
- **Verification:** The Docker image built successfully, the `zomato-api` container started on port 8000, and `/health`, `/info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask` returned successful responses. The three application routes were tested with representative requests on 17 December 2026.
- **Consequence:** The containerised API and its prediction and support routes have been manually verified locally. GitHub Actions separately runs the automated regression and monitoring checks.

### Decision 4: Human Oversight
- **Context:** Model predictions can be wrong and may differ across cities.
- **Decision:** Use predictions as decision support, not as automatic grounds for penalties or service denial.
- **Consequence:** Important operational decisions require human review.

## 2. Risk Register

| Risk | Impact | Mitigation | Monitoring |
|---|---|---|---|
| ETA prediction error | Customers receive inaccurate delivery estimates | Show estimates, not guarantees | Monitor RMSE and prediction latency |
| Cancellation false positives | Orders may receive unnecessary intervention | Require human review | Monitor precision and flagged-order share |
| Cancellation false negatives | At-risk orders may not receive support | Review recall and missed cancellations | Monitor recall and cancellation outcomes |
| City-level fairness differences | Unequal flagging or missed cancellations | Investigate city-level data and performance | Review selection rate, TPR, and FPR |
| Data drift | Model performance may deteriorate | Investigate drift and validate before retraining | Monitor PSI and KS statistics |
| Privacy exposure | Personal information may be disclosed | Minimise stored data and avoid raw request logging | Audit prediction logs |
| Deployment failure | API may not start or serve predictions correctly | Run API checks before release | Monitor health endpoint and API tests |

## 3. Human Oversight Principle

Model predictions are advisory signals. A trained human reviewer should assess relevant operational context before consequential action. No customer or delivery partner should be automatically penalised or denied service solely because of a model prediction.

## Human Oversight Policy

The cancellation-risk model uses three operational risk bands based on the
cost-optimised threshold of 0.10 and the standard comparison threshold of 0.50.

| Risk band | Probability | Orders per 1,000 | Action |
|---|---|---:|---|
| Low | Below 0.10 | 818.98 | No action |
| Medium | 0.10 to below 0.50 | 177.26 | Proactive confirmation message |
| High | 0.50 or above | 3.76 | Human support call |

### Test-set cost analysis

The policy was evaluated on 2,392 test orders.

| Risk band | Relevant errors | Estimated error cost |
|---|---:|---:|
| Low | 78 missed cancellations | ₹9,360 |
| Medium | 351 false alerts | ₹5,265 |
| High | 3 false alerts | ₹45 |
| **Total** | | **₹14,670** |

Total estimated error cost per 1,000 orders: **₹6,132.94**.

Cost assumptions:
- Missed cancellation: ₹120.
- False alert: ₹15.
- Operational costs of messages and human support calls are not included.

Human support staff should review high-risk cases before taking
significant customer or operational action. Model predictions must
support human decisions, not replace them.

These three operational bands are based on the selected 0.10 threshold
and the 0.50 comparison threshold. They are a proposed oversight policy.