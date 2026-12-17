
# Part E â€” Verification Log

## 1. API Verification

Command executed:

```powershell
python tests/api_checks.py
```

### Output

```text
Testing API endpoints...
PASS: GET /, /health and /info return 200.
Row 1: ETA difference=0.000000000000, Cancel difference=0.000000000000
Row 2: ETA difference=0.000000000000, Cancel difference=0.000000000000
Row 3: ETA difference=0.000000000000, Cancel difference=0.000000000000
Row 4: ETA difference=0.000000000000, Cancel difference=0.000000000000
Row 5: ETA difference=0.000000000000, Cancel difference=0.000000000000
PASS: API and offline predictions match within 1e-9.
PASS: Invalid items=0 returns HTTP 422.
PASS: Injection attempt is refused.

ALL API CHECKS PASSED.
```

### Verification Summary

- Welcome, health and info endpoints returned HTTP 200.
- Five ETA predictions matched offline predictions within 1e-9.
- Five cancellation probabilities matched offline predictions within 1e-9.
- Invalid items value returned HTTP 422.
- Prompt injection attempt was refused.
- Both saved pipelines loaded successfully during application startup.

## 2. Docker Verification

Docker Desktop and Docker CLI were installed and used successfully on Windows with the WSL 2 backend.

### Image build

Command:
`docker build -t zomato-order-intelligence:latest .`

Result: **PASS**
- Docker image build completed successfully.
- The ChromaDB policy index was generated inside the image using `scripts/partD_build_index.py`.
- The cross-encoder model was downloaded during image build.

### Container startup

Command:
`docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence:latest`

Result: **PASS**
- Container name: `zomato-api`.
- Container was shown as running by `docker ps`.
- Port mapping: host port 8000 to container port 8000.
- Uvicorn reported successful application startup.

### Container endpoint checks

Verified in the browser:
- `GET http://localhost:8000/health` returned `{"status":"ok"}`.
- `GET http://localhost:8000/info` returned the ETA and cancellation model versions and feature lists.

**Scope note:** Docker prediction endpoints (`/predict/eta`, `/predict/cancel-risk`) and the support endpoint (`/support/ask`) still require direct container-level request tests. The local TestClient API regression tests are recorded separately and do not by themselves prove those routes were tested through the running container.

### Useful Docker commands

```powershell
docker ps
docker logs zomato-api
docker stop zomato-api
docker rm zomato-api
```

The local ChromaDB folder is excluded from the Docker build context. The image creates its own persistent index from `data/help_center.json` during the build.

## 3. Model Release Gates

Command:
`python mlops/pipeline_gates.py`

Result: **PASS**

- Training rows: 9,568.
- Test rows: 2,392.
- Cancellation minority share: 6.5426% (minimum required: 5%).
- ETA pipeline: 33 features; no non-finite values; zero constant features.
- Cancellation pipeline: 28 features; no non-finite values; zero constant features.
- ETA test RMSE: 6.36798 (maximum allowed: 10.32473).
- Cancellation PR-AUC: 0.24034 (minimum required: 0.13127).
- ETA predictions are positive.
- Cancellation probabilities are finite.
- Cancellation labels are binary.
- Final result: ALL RELEASE GATES PASSED.

### Deliberate Failure Test

Command:
`python mlops/pipeline_gates.py --simulate-constant-feature`

Result: **EXPECTED FAILURE DETECTED**

- One ETA feature was deliberately changed to a constant value in memory.
- Constant feature check detected one constant feature.
- The release gate reported one failed check.
- Final result: RELEASE GATES FAILED.
- Original model files and CSV datasets were not modified by the simulation.

### Minority Class Threshold

The release gate uses a configurable 5% minimum minority-class share. This is a practical safeguard against extremely imbalanced training data, not a universal rule. It may be relaxed for naturally rare events when justified by the use case and an appropriate evaluation strategy.

## 4. Structured Logging and Monitoring

Test command:
`python tests/monitoring_checks.py`

Result: **PASS**

- Simulated prediction requests: 200 (100 ETA and 100 cancellation-risk).
- Total predictions recorded: 200.
- Prediction errors: 0.
- Cancellation observations: 100.
- Cancellation flagged share over the latest 100: 22%.
- P50 latency: 33.191 ms.
- P95 latency: 53.375 ms.
- P99 latency: 61.439 ms.
- All 200 prediction requests returned HTTP 200.
- Monitoring endpoint returned the expected metrics.

### Latency Interpretation

P99 latency is important because it measures the slower tail of request performance. An average can hide occasional slow requests that affect users, while P99 helps identify these delays.

These results are from a local TestClient simulation and are not a production load-test result.


### 20 Sanitized JSONL Log Samples

Only approved prediction metadata fields are included.

```json
{"timestamp": "2026-12-15T10:31:07.796608+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 50.14483591325261, "confidence": 1.0, "latency_ms": 157.049}
{"timestamp": "2026-12-15T10:32:30.465599+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.029023148794235665, "confidence": 0.9709768512057644, "latency_ms": 80.204}
{"timestamp": "2026-12-15T10:45:00.669494+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 50.14483591325261, "confidence": 1.0, "latency_ms": 57.592}
{"timestamp": "2026-12-15T10:45:00.688169+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.029023148794235665, "confidence": 0.9709768512057644, "latency_ms": 12.797}
{"timestamp": "2026-12-15T10:45:00.734408+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 51.78060730981587, "confidence": 1.0, "latency_ms": 42.452}
{"timestamp": "2026-12-15T10:45:00.752278+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.058528772099594895, "confidence": 0.9414712279004052, "latency_ms": 12.529}
{"timestamp": "2026-12-15T10:45:00.805928+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 60.37824659288022, "confidence": 1.0, "latency_ms": 47.526}
{"timestamp": "2026-12-15T10:45:00.822054+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.01823213697911812, "confidence": 0.9817678630208819, "latency_ms": 12.725}
{"timestamp": "2026-12-15T10:45:00.880401+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 42.78678808869335, "confidence": 1.0, "latency_ms": 53.195}
{"timestamp": "2026-12-15T10:45:00.897991+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.03351385633885496, "confidence": 0.966486143661145, "latency_ms": 14.073}
{"timestamp": "2026-12-15T10:45:00.958908+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 48.53845523201392, "confidence": 1.0, "latency_ms": 56.381}
{"timestamp": "2026-12-15T10:45:00.980406+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.12107293520869121, "confidence": 0.8789270647913088, "latency_ms": 16.37}
{"timestamp": "2026-12-15T11:12:06.003556+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 50.14483591325261, "confidence": 1.0, "latency_ms": 85.568}
{"timestamp": "2026-12-15T11:12:06.036307+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.029023148794235665, "confidence": 0.9709768512057644, "latency_ms": 23.424}
{"timestamp": "2026-12-15T11:12:06.125730+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 51.78060730981588, "confidence": 1.0, "latency_ms": 80.628}
{"timestamp": "2026-12-15T11:12:06.153025+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.058528772099594895, "confidence": 0.9414712279004052, "latency_ms": 21.503}
{"timestamp": "2026-12-15T11:12:06.240769+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 60.37824659288022, "confidence": 1.0, "latency_ms": 82.479}
{"timestamp": "2026-12-15T11:12:06.266930+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.01823213697911812, "confidence": 0.9817678630208819, "latency_ms": 20.529}
{"timestamp": "2026-12-15T11:12:06.330165+00:00", "model_version": "eta-v1", "endpoint": "predict/eta", "prediction": 42.78678808869335, "confidence": 1.0, "latency_ms": 56.317}
{"timestamp": "2026-12-15T11:12:06.346282+00:00", "model_version": "cancel-v1", "endpoint": "predict/cancel-risk", "prediction": 0.03351385633885496, "confidence": 0.966486143661145, "latency_ms": 12.455}
```
## 5. Data Drift Detection

Drift detection compares training data against the normal test data and an artificially shifted test dataset.

### Normal test comparison

No significant drift was detected between training and normal test data.

### Simulated drift comparison

| Feature | PSI | Drift |
|---|---:|---|
| Distance | 9.536578 | Detected |
| Weather | 0.232559 | Detected |
| Items | 0.000744 | Not detected |
| Order value | 0.001676 | Not detected |
| Prep time | 0.002971 | Not detected |
| Rider load | 0.000899 | Not detected |
| Promo used | 0.000000 | Not detected |

### Shift verification

- Total test rows: 2,392
- Weather values changed: 598
- Expected changes: 598
- Actual change percentage: 25%
- Missing weather values remaining: 33

### Retraining policy

Investigate data quality and operational changes whenever PSI reaches 0.20 or higher. Retraining should happen only after validating the drift, checking model performance on recent labelled data, and completing the release gates.
## 6. Fairness Evaluation by City

The cancellation-risk model was evaluated using the saved threshold of 0.10.

### Fairness metrics

| City | Orders | Actual cancellations | Flagged orders | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 93 | 17.95% | 42.42% | 16.29% | 15.05% |
| Delhi | 450 | 25 | 68 | 15.11% | 56.00% | 12.71% | 20.59% |
| Hyderabad | 426 | 29 | 68 | 15.96% | 55.17% | 13.10% | 23.53% |
| Mumbai | 525 | 29 | 122 | 23.24% | 62.07% | 20.97% | 14.75% |
| Pune | 473 | 41 | 82 | 17.34% | 41.46% | 15.05% | 20.73% |

### Overall fairness indicators

- Demographic parity difference: 0.0813
- Equal opportunity difference: 0.2061
- Selection ratio: 0.6503
- 80% rule: Not satisfied.

### Interpretation and mitigation

The selection-rate and true-positive-rate differences indicate that cancellation-risk flags vary across cities. The selection ratio below 0.80 is a warning signal requiring investigation, not conclusive proof of discrimination.

The number of actual cancellations per city is relatively small, which makes these estimates uncertain. Review data quality, investigate city-level operational differences, and monitor these metrics on larger samples. Consider recalibration or model improvements only after validation, while preserving the cost and performance trade-offs.

Human review should be required before taking consequential action based on a cancellation-risk prediction.
## 7. Privacy Audit

All six CSV files and two JSON files were inspected by examining their column names and record keys.

The privacy classification table is maintained in the Part E report.

### Logging decision

Prediction logs store no direct identifiers, quasi-identifiers, raw request bodies or personal data. Only timestamp, model version, endpoint, prediction, confidence and latency are recorded.

Pseudonymisation replaces identifying information with artificial identifiers while retaining a possible re-identification link.

Anonymisation removes identifying information so individuals cannot reasonably be re-identified.

### Privacy decision

The project uses no identifiers in prediction logs rather than pseudonymising them, because identifiers are not required for the monitoring metrics currently implemented.
### Monitoring re-test — 16 December 2026

- Simulated requests: 200
- Total predictions: 200
- Total errors: 0
- Cancellation observations: 100
- Cancellation flagged share: 0.22 (22%)
- P50 latency: 32.219 ms
- P95 latency: 58.671 ms
- P99 latency: 84.126 ms
- Result: PASS

All 200 simulated prediction requests completed successfully, so zero errors were expected. The support retrieval exception handler also calls `monitor.record_error()` when retrieval raises an exception.


### Deliberate Failure — Exit Status

- Test command: `python mlops/pipeline_gates.py --simulate-constant-feature`
- Injected issue: One constant ETA feature.
- Detected failures: 1.
- Final result: `RELEASE GATES FAILED`.
- Process exit code: 1 (non-zero, as expected).
- Original model files and datasets were not modified.

### Monitoring re-test — 17 December 2026

- Simulated requests: 200
- Total predictions: 200
- Total errors: 0
- Cancellation observations: 100
- Cancellation flagged share: 0.22 (22%)
- P50 latency: 30.364 ms
- P95 latency: 58.248 ms
- P99 latency: 80.281 ms
- Result: PASS

All 200 simulated prediction requests completed successfully.
No prediction errors were recorded. Latency percentiles were calculated
successfully by the monitoring endpoint.

## 8. Persistent Vector Database and RAG Verification

### Persistent database

- Database directory: `chroma_store`
- Client: `chromadb.PersistentClient`
- Collection: `zomato_help_center`
- Stored document count: 18
- Result: PASS

### Retrieval verification

- Relevant refund question retrieved document `ZPOL-RF-03`.
- Dense retrieval, BM25 retrieval, RRF fusion and cross-encoder reranking completed.
- Final answer returned the retrieved policy context.
- Result: PASS

### Refusal verification

- Unrelated question: `What is the capital of France?`
- Expected response: `I don't have information about that. Please contact support.`
- Actual response matched expected response.
- Result: PASS

### API regression test

Command: `python tests/api_checks.py`

- API endpoints returned HTTP 200.
- Five ETA and cancellation predictions matched offline predictions within 1e-9.
- Invalid input returned HTTP 422.
- Prompt injection attempt was refused.
- Final result: ALL API CHECKS PASSED.

## Docker API endpoint verification — 17 December 2026

The running container `zomato-api` was tested through the host-mapped API at `http://localhost:8000`.

- `POST /predict/eta`: PASS. Test order returned `eta_minutes=53.52743566158772`, model version `eta-v1`.
- `POST /predict/cancel-risk`: PASS. Test order returned `cancel_probability=0.03628040594031903`, `flag=false`, threshold `0.1`, model version `cancel-v1`.
- `POST /support/ask`: PASS. Refund-policy question retrieved `ZPOL-RF-03` and returned policy context stating a cancellation after preparation starts receives a refund of at most 50 percent.

All three tested Docker application endpoints returned successful responses. These manual checks are separate from the GitHub Actions CI workflow.
