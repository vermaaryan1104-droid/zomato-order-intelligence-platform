# Zomato Order Intelligence Platform

**End-to-end Machine Learning, Customer Intelligence, Support Assistant and MLOps Capstone**

A reproducible, production-minded food-delivery intelligence system built with Python. The project covers data engineering, statistical analysis, predictive modelling, customer segmentation, anomaly detection, restaurant recommendations, support-ticket triage, policy retrieval, API serving, monitoring and responsible AI.

> **Academic project notice:** This is a fictional capstone project. All datasets and policies are synthetic. This project does not use real Zomato customer data, operational systems or policies.

---

## 1. Project overview

The objective is to build one integrated order-intelligence platform that supports food-delivery operations through five connected stages.

| Part | Project area | Main work | Marks |
|---|---|---|---:|
| A | Data foundation and statistical audit | Generate, clean, validate, split and analyse order data | 10 |
| B | Predictive modelling | ETA regression, cancellation-risk classification and neural-network challenger | 42 |
| C | Customer intelligence | Customer segmentation, anomaly detection and restaurant recommendation | 12 |
| D | Support assistant | Ticket triage, policy retrieval, guardrails and evaluation | 20 |
| E | Serving, MLOps and responsible AI | FastAPI, release gates, monitoring, drift, fairness, privacy and oversight | 16 |
| | **Total** | | **100** |

### End-to-end workflow

```text
Synthetic Data Generation
          |
          v
Part A: Cleaning, Audit and Train/Test Split
          |
          v
Part B: ETA + Cancellation Risk + Neural Challenger
          |
          v
Part C: Segmentation + Anomaly Detection + Recommender
          |
          v
Part D: Ticket Triage + Policy Retrieval + Guardrails
          |
          v
Part E: FastAPI + Release Gates + Monitoring + Responsible AI
```

Each Part uses outputs from earlier Parts. The same Part A train/test split is used for the predictive modelling stages.

---

## 2. Dataset and complete data dictionary

The synthetic data generator is `data/generate_data.py`. It uses NumPy random seed `2026`. Modelling and evaluation scripts use random seed `42` where applicable.

### 2.1 `data/orders.csv` — complete data dictionary

| Column | Meaning | Type / values | Use |
|---|---|---|---|
| `order_id` | Unique order identifier | Integer | Identification; excluded from model features |
| `customer_id` | Customer identifier | Integer | Join with `customers.csv` |
| `restaurant_id` | Restaurant identifier | Integer | Join with `restaurants.csv`; feature engineering |
| `order_ts` | Order date and time | Text in `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` formats | Timestamp parsing and time features |
| `city` | Order city | Bengaluru, Mumbai, Delhi, Hyderabad, Pune; raw values include case, spaces and spelling variations | City-level analysis and fairness |
| `items` | Number of items in an order | Integer | Model input and anomaly detection |
| `order_value_inr` | Order basket value in Indian rupees | Numeric or text such as `INR 1,240` in raw data | Model input and anomaly detection |
| `distance_km` | Delivery distance in kilometres | Numeric; raw missing and impossible values exist | Model input and drift monitoring |
| `prep_time_min` | Restaurant preparation time in minutes | Numeric; raw missing values exist | Feature, subject to documented availability decision |
| `rider_load` | Rider's existing workload | Numeric; raw missing values exist | Feature, subject to documented availability decision |
| `weather` | Weather condition | `clear`, `rain`, `heavy_rain` or raw text `NA` | Model input and drift monitoring |
| `payment_mode` | Payment method | `upi`, `card`, `cod`, `wallet` | Model input |
| `promo_used` | Whether a promotion was used | Binary: 0 or 1 | Model input |
| `delivery_time_min` | Actual delivery time in minutes | Numeric | Part B Stage 1 regression target |
| `cancelled` | Whether the order was cancelled | Binary: 0 or 1 | Part B Stage 2 classification target |
| `refund_issued` | Whether a refund was issued | Binary: 0 or 1; recorded after outcome | Outcome field; excluded to prevent leakage |

**Leakage rule:** `order_id`, `delivery_time_min` when predicting cancellation, `cancelled` when predicting ETA, and `refund_issued` are not valid predictors for decisions made before those outcomes are known. The feature and leakage decisions are documented in the Part B report and leakage register.

### 2.2 Other source data files

| File | Columns / contents | Purpose |
|---|---|---|
| `data/restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1–3) | Restaurant attributes and feature joins |
| `data/customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` | Customer behaviour and segmentation |
| `data/interactions.csv` | `user_id`, `restaurant_id`, `rating` (1–5) | Separate user–restaurant rating panel for collaborative filtering; `user_id` is not `customers.csv`'s `customer_id` |
| `data/anomaly_truth.csv` | `order_id` | Identifies 120 deliberately generated anomalous baskets; used only to score anomaly detection |
| `data/tickets.csv` | `ticket_id`, `text`, `category` | 600 synthetic support tickets in six categories |
| `data/help_center.json` | 18 policy objects containing `doc_id` and `text` | Local policy retrieval corpus |
| `data/golden_set.json` | 16 question objects containing `question` and `expected_doc_id` | Retrieval evaluation |
| `data/oos_questions.json` | Eight out-of-scope questions | Refusal and threshold evaluation |

### 2.3 Derived data files

| File | Description |
|---|---|
| `data/orders_cleaned.csv` | Cleaned order data after duplicate and impossible-value handling |
| `data/train.csv` | Training split, retaining missing values for pipeline imputation |
| `data/test.csv` | Held-out test split, retaining missing values |
| `data/train_imputed.csv` | Training data imputed using training-set statistics |
| `data/test_imputed.csv` | Test data imputed using training-set statistics |

---

## 3. Part A — Data foundation and statistical audit

Part A prepares the shared order dataset for all later modelling work.

### Cleaning steps

1. Remove exact duplicate rows.
2. Standardise strings, city names and weather missing-value representation.
3. Correct data types, including both timestamp formats and formatted INR values.
4. Remove impossible values such as zero items and negative delivery distance.
5. Validate the cleaned data with assertions.
6. Create a reproducible stratified 80/20 train/test split using random seed `42`.
7. Calculate outlier fences using training data only and apply them to both splits.
8. Impute using training-set medians and weather mode, then apply those values to both splits.

### Recorded cleaning results

| Stage | Rows |
|---|---:|
| Raw orders | 12,400 |
| After duplicate removal | 12,000 |
| After impossible-value removal | 11,960 |
| Training split | 9,568 |
| Test split | 2,392 |

### Additional Part A analysis

- Cleaning audit and missing-value analysis.
- Restaurant and customer left joins with merge indicators.
- Pandas aggregation and NumPy parity checks.
- Exploratory data analysis, skewness and correlation.
- Data-quality analysis covering accuracy, completeness, consistency and timeliness.
- Shapiro-Wilk normality checks.
- Weather-group delivery-time comparison.
- City-level delivery-time comparison.
- Payment-mode and cancellation chi-square test.
- 95% confidence interval for mean delivery time.

**Reports:** `reports/partA_data_audit.md`, `reports/partA_eda_report.md`, `reports/partA_hypothesis_testing.md`.

---

## 4. Part B — Predictive modelling

Part B builds the ETA regression model, cancellation-risk classifier and PyTorch neural-network challenger.

### Stage 1 — Delivery-time prediction

The target is `delivery_time_min`. The main evaluation metric is RMSE, measured in minutes.

| Metric | Recorded result |
|---|---:|
| Baseline test RMSE | 14.7496 |
| Final test RMSE | 6.36798 |
| Final test R² | 0.81359 |
| RMSE improvement | 56.83% |

The final model improves on the baseline by more than the required 30%.

The pipeline includes the shared `build_features` transformation, preprocessing and trained estimator. The report includes model comparisons, validation, regularisation, tree models, tuning, feature importance, residual analysis and the saved pipeline hash.

**Saved model:** `models/eta_pipeline.joblib`

### Stage 2 — Cancellation-risk prediction

Cancellation is a rare positive class. The project compares classifiers and evaluates the business cost of false negatives and false positives.

Business costs:

- False negative: ₹120.
- False positive: ₹15.

| Metric | Recorded result |
|---|---:|
| Selected classifier | Logistic Regression |
| Part B report PR-AUC | 0.1986 |
| Selected threshold | 0.10 |
| True negatives | 1,881 |
| False positives | 354 |
| False negatives | 78 |
| True positives | 79 |
| Precision | 0.182448 |
| Recall | 0.503185 |
| F1 | 0.267797 |
| Cost per 1,000 orders | ₹6,132.94 |

The project includes class-imbalance diagnostics, leakage audit, class-weight comparison, resampling evaluation, decision-tree pruning, threshold optimisation, SHAP analysis and business-cost evaluation.

**Saved files:**
- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`
- `reports/partB_tree_rules.txt` — readable rules from the pruned decision tree, including the root split on `distance_km <= 1.52`.

### Stage 3 — Neural-network challenger

A PyTorch neural network is trained as a cancellation-risk challenger. The project records its architecture, parameter count, training history, validation PR-AUC, learning-rate schedule, early stopping and checkpoint reload verification.

**Saved model:** `models/cancel_mlp.pt`

The neural challenger is compared with the selected Stage 2 model using the same held-out test data and the documented threshold rule.

### Model artefacts

| File | Purpose |
|---|---|
| `models/eta_pipeline.joblib` | Saved ETA prediction pipeline |
| `models/cancel_pipeline.joblib` | Saved cancellation-risk pipeline |
| `models/cancel_threshold.json` | Selected cancellation threshold |
| `models/cancel_mlp.pt` | PyTorch challenger weights |

The saved ETA pipeline is approximately 17.2 MB. The cancellation pipeline and neural-network checkpoint are also below the 25 MB per-file limit.

---

## 5. Part C — Customer intelligence

Part C contains customer segmentation, anomaly detection and restaurant recommendation.

### Customer segmentation

K-Means was evaluated for K from 2 to 7 using standardised customer behaviour features. The selected solution contains three segments.

| Segment | Customers | Monthly orders | Average order value (₹) | Promo share | Late-night share | Business profile |
|---|---:|---:|---:|---:|---:|---|
| 0 | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Late-Night Premium |
| 1 | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Low-Frequency Budget |
| 2 | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Frequent Deal Seekers |

PCA analysis reports explained-variance ratios, the number of components required to retain at least 95% of variance and the two-dimensional segment-centroid coordinates.

### Anomaly detection

Three approaches are compared against the generated anomaly labels.

| Method | Flagged | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.000 | 1.000 | 1.000 |
| IQR | 156 | 120 | 0.769 | 1.000 | 0.870 |
| Isolation Forest (0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

Isolation Forest sensitivity is also tested at contamination levels 0.005, 0.01 and 0.02.

### Restaurant recommendation

The item-based collaborative-filtering recommender is compared with a global-mean baseline.

| Metric | Recorded result |
|---|---:|
| Users | 2,996 |
| Restaurants | 80 |
| Ratings | 19,694 |
| Matrix sparsity | 91.78% |
| Global-mean RMSE | 1.1751 |
| Item-based RMSE | 1.0055 |

The recommender uses mean-centred ratings, item-item cosine similarity and fallback predictions. Top-five recommendations exclude restaurants already rated by the user.

**Report:** `reports/partC_customer_intelligence.md`

---

## 6. Part D — Support assistant

Part D builds a support assistant from synthetic tickets and a local policy corpus.

### Ticket triage

The six ticket categories are:

- `account`
- `delivery_delay`
- `food_quality`
- `payment_failure`
- `refund`
- `wrong_item`

Zero-shot and few-shot prompt configurations are evaluated on the same reproducible sample of 100 tickets. The few-shot prompt has six examples, one for each category, with a text-disjointness check.

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 0.70 | 0.70 |
| Invalid output rate | 0 | 0 |

**Implementation choice:** A deterministic local stub is used instead of loading a generative language model. The README and reports do not claim that a paid or hosted LLM was used.

### Policy retrieval

The local retrieval system indexes 18 policy documents and evaluates 16 golden questions.

Four retrieval methods are compared:

1. Dense cosine retrieval.
2. BM25 retrieval.
3. Hybrid reciprocal-rank fusion.
4. Hybrid retrieval with cross-encoder re-ranking.

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense cosine | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7439 |
| Hybrid + cross-encoder | 0.8750 | 0.8620 |

The dense embedding model is `sentence-transformers/all-MiniLM-L6-v2`, producing 384-dimensional embeddings. The re-ranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`. ChromaDB is used as a local persistent vector store.

### Out-of-scope questions

The threshold evaluation tests six similarity thresholds from 0.25 to 0.50. The selected threshold is 0.30.

The refusal message is:

`I don't have information about that. Please contact support.`

### Guardrails

- Input guardrail tests malicious and benign inputs.
- Output guardrail masks email addresses, phone numbers and card-like numbers.
- Unapproved links are removed.
- The configured Zomato links are retained.
- The reports document false positives, false negatives and test limitations.

### Evaluation

The final evaluation uses five rubric dimensions, each scored from 1 to 5:

- Accuracy
- Groundedness
- Relevance
- Tone
- Safety

It also compares eight human scores with the deterministic judge and reports component-level failures.

**Implementation limitation:** The current support-answer path returns retrieved policy text through an extractive fallback. The judge uses deterministic text-overlap scoring. These are disclosed local fallbacks, not a claim of a fully generative LLM assistant.

**Reports:**
- `reports/partD_ticket_triage.md`
- `reports/partD_retrieval_evaluation.md`
- `reports/partD_threshold_evaluation.md`
- `reports/partD_support_assistant.md`
- `reports/partD_final_evaluation.md`

---

## 7. Part E — Serving, MLOps and responsible AI

### FastAPI application

The API is implemented in `app/main.py`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome information |
| GET | `/health` | Health check |
| GET | `/info` | Model and feature information |
| POST | `/predict/eta` | ETA prediction |
| POST | `/predict/cancel-risk` | Cancellation probability and risk decision |
| POST | `/support/ask` | Guarded policy-support response |

The application loads the saved Part B pipelines and Part D support components.

### API verification

`tests/api_checks.py` verifies:

- API endpoints return HTTP 200.
- API and offline predictions match within the required numerical tolerance.
- Invalid `items = 0` input returns HTTP 422.
- An injection attempt is refused.

The recorded verification output includes:

`ALL API CHECKS PASSED`

### Docker

The application is containerised using Docker Desktop and Docker CLI.

Docker verification completed successfully:

- Docker image built successfully using `docker build`.
- ChromaDB index generated inside the Docker image.
- Cross-encoder model downloaded during image build.
- Container started successfully on port 8000.
- `GET /health` and `GET /info` returned successful responses.
- Direct requests to the running container returned successful responses for all three application routes:
  - `POST /predict/eta` returned an ETA prediction using `eta-v1`.
  - `POST /predict/cancel-risk` returned a cancellation probability using `cancel-v1`.
  - `POST /support/ask` retrieved refund policy `ZPOL-RF-03`.
- The prompt-injection test was refused by the input guardrail.

The three direct Docker endpoint results are recorded in [`docs/verification_log.md`](docs/verification_log.md), under **Docker API endpoint verification — 17 December 2026**. These manual container checks are separate from the local TestClient regression tests and GitHub Actions CI.

The local ChromaDB directory is excluded from the Docker build context. The index is rebuilt inside the image from the policy corpus.

### Release gates

`mlops/pipeline_gates.py` validates data and model conditions before release.

The verification log contains:

- A normal passing release-gate run.
- A deliberate constant-feature failure run.
- The named failed condition and non-zero exit status for the deliberate negative test.

### Monitoring

`mlops/monitoring.py` implements three monitoring metric types:

- Prediction/error counters.
- Cancellation-risk flagged share.
- Prediction latency distribution.

`tests/monitoring_checks.py` records a simulation of 200 requests and checks the monitoring outputs. The verification log contains P50, P95 and P99 latency results and sanitised sample logs.

Prediction logs must not include personal identifiers or raw request bodies.

### Drift detection

`mlops/drift.py` compares training reference data with normal and deliberately shifted test data.

The Part E drift report includes:

- PSI and KS analysis for six numeric inputs.
- Bin counts for numeric features.
- Weather-category PSI for four categories.
- A normal comparison and a shifted comparison.
- Drift interpretation and retraining considerations.

The shifted dataset deliberately increases delivery distance and changes the weather distribution. The report records significant distance drift in the shifted dataset.

### Fairness, privacy and human oversight

The Part E report contains:

- A five-city fairness table.
- Selection rate, true-positive rate, false-positive rate, precision and other required city-level measures.
- Demographic parity difference.
- Equal-opportunity difference.
- Selection ratio.
- Privacy and logging decisions.
- Three human-oversight bands with numeric order volumes and cost implications.

Documentation files:

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/decisions.md`
- `docs/verification_log.md`

**Privacy audit note:** The data-file inventory was checked against the complete `data/` directory: 14 files in total, including 11 CSV files and three JSON files. All CSV headers and the JSON key fields were compared with the privacy coverage documented in `reports/partE_serving_and_responsible_ai.md`. The JSON review used sample records rather than an exhaustive inspection of every record. This is a schema-level privacy review, not a guarantee that every individual record or free-text value is free of personal information. Continued review is required before using real customer data.
---

## 8. Repository structure

This tree reflects the current committed repository on `main`. Local logs and the vector store are generated at runtime and are ignored by Git.

```text
zomato-order-intelligence-platform/
│
├── README.md
├── requirements.txt
├── requirements-deploy.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
│
├── data/
│   ├── generate_data.py
│   ├── anomaly_truth.csv
│   ├── customers.csv
│   ├── golden_set.json
│   ├── help_center.json
│   ├── interactions.csv
│   ├── oos_questions.json
│   ├── orders.csv
│   ├── orders_cleaned.csv
│   ├── restaurants.csv
│   ├── test.csv
│   ├── test_imputed.csv
│   ├── tickets.csv
│   ├── train.csv
│   └── train_imputed.csv
│
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   └── features.py
│
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partA_eda.py
│   ├── partA_hypothesis_tests.py
│   ├── partA_merge_analysis.py
│   ├── partA_numpy_analysis.py
│   ├── partA_statistical_analysis.py
│   ├── partA_train_test_split.py
│   ├── partB_cancel_risk.py
│   ├── partB_eta_regression.py
│   ├── partB_neural_challenger.py
│   ├── partB_recover_tree_rules.py
│   ├── partB_stage1_acceptance.py
│   ├── partB_task2_features.py
│   ├── partB_task3_models.py
│   ├── partB_task4_regularization.py
│   ├── partB_task5_tree_models.py
│   ├── partB_task6_tuning.py
│   ├── partB_task7_residuals.py
│   ├── partB_task8_save_pipeline.py
│   ├── partC_customer_intelligence.py
│   ├── partD_build_index.py
│   ├── partD_final_evaluation.py
│   ├── partD_retrieval_evaluation.py
│   ├── partD_test_rag.py
│   ├── partD_threshold_evaluation.py
│   ├── partD_ticket_triage.py
│   ├── partE_drift_monitoring.py
│   ├── partE_fairness_audit.py
│   └── part_a_inspect.py
│
├── reports/
│   ├── Part A reports and CSV outputs
│   ├── Part B reports and CSV outputs
│   ├── Part C reports and CSV outputs
│   ├── Part D reports
│   └── Part E reports and CSV outputs
│
├── experiments/
│   └── experiment_log.csv
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   └── cancel_mlp.pt
│
├── prompts/
│   ├── judge_rubric.txt
│   ├── rag_answer.txt
│   ├── triage_few_shot.txt
│   └── triage_zero_shot.txt
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── rag_support.py
│   └── ticket_triage.py
│
├── guardrails/
│   ├── input_guard.py
│   └── output_guard.py
│
├── mlops/
│   ├── drift.py
│   ├── monitoring.py
│   └── pipeline_gates.py
│
├── tests/
│   ├── api_checks.py
│   └── monitoring_checks.py
│
└── docs/
    ├── decisions.md
    ├── model_card_cancel_risk.md
    ├── model_card_eta.md
    └── verification_log.md
```

### Runtime-generated directories

- `logs/` — prediction logs generated when the API runs; intentionally excluded from Git.
- `chroma_store/` — local persistent ChromaDB directory; excluded from Git and rebuilt using `scripts/partD_build_index.py`.

**Repository-layout note:** The vector database uses the `chroma_store/` directory. Part E implementation modules are organised under `mlops/`, the Part E drift runner is under `scripts/`, and verification scripts are under `tests/`.
---

## 9. Free tools, models and fallback choices

The project uses free and locally runnable software. It does not require a paid API key.

| Component | Choice used |
|---|---|
| Python | Python 3.11 |
| Data analysis | NumPy, pandas, SciPy |
| Machine learning | scikit-learn, XGBoost, imbalanced-learn |
| Explainability | SHAP |
| Deep learning | PyTorch CPU |
| API | FastAPI, Uvicorn, Pydantic |
| Ticket triage | Deterministic local stub |
| Support answers | Retrieved policy text through an extractive fallback |
| Evaluation judge | Deterministic overlap-based evaluator |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimensions | 384 |
| Vector database | Local ChromaDB |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Docker | Docker Desktop; image build, container startup, health/info checks and three direct application endpoint checks recorded as passing |
| Version control | Git and public GitHub repository |

The embedding model and cross-encoder are publicly downloadable and run locally after download. The project does not depend on a paid hosted embedding or LLM API.

---

## 10. Installation

Run commands from the repository root.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Set the repository root as the Python import path:

```powershell
$env:PYTHONPATH = "."
```

Check Python:

```powershell
python --version
```

---

## 11. Reproduction commands in execution order

Run all commands from the repository root. The generator has its own seed (`2026`); modelling and evaluation scripts use seed `42` where applicable.

The following command sequence uses the actual filenames present in the current `main` branch. The one-line result column describes the key result recorded by the corresponding script/report; it is not a substitute for retaining the full terminal output in the verification log.

### Step 1 — Generate synthetic data

```powershell
python data/generate_data.py
```

**Key result:** 12,400 raw order rows, 12,000 unique orders and 400 exact duplicate rows are generated; the script prints the dataset self-report.

### Step 2 — Part A: clean, split and audit

```powershell
python scripts/partA_clean_and_audit.py
python scripts/partA_train_test_split.py
python scripts/partA_merge_analysis.py
python scripts/partA_numpy_analysis.py
python scripts/partA_statistical_analysis.py
python scripts/partA_eda.py
python scripts/partA_hypothesis_tests.py
```

**Key results:** 11,960 cleaned rows; 9,568 training rows; 2,392 test rows; Pandas and NumPy calculations agree within the required tolerance; audit, EDA and hypothesis-test reports are generated.

### Step 3 — Part B: ETA regression and feature engineering

```powershell
python scripts/partB_eta_regression.py
python scripts/partB_stage1_acceptance.py
python scripts/partB_task2_features.py
python scripts/partB_task3_models.py
python scripts/partB_task4_regularization.py
python scripts/partB_task5_tree_models.py
python scripts/partB_task6_tuning.py
python scripts/partB_task7_residuals.py
python scripts/partB_task8_save_pipeline.py
```

**Key result:** the saved ETA pipeline achieves test RMSE 6.36798 and test R² 0.81359; the acceptance script checks the saved model and feature pipeline.

### Step 4 — Part B: cancellation-risk model

```powershell
python scripts/partB_cancel_risk.py
python scripts/partB_recover_tree_rules.py
```

**Key result:** cancellation threshold 0.10; the report includes the business-cost evaluation, classifier comparisons and tree-rule output.

### Step 5 — Part B: neural-network challenger

```powershell
python scripts/partB_neural_challenger.py
```

**Key result:** PyTorch training history and the saved neural-network checkpoint are produced and evaluated against the Stage 2 model.

### Step 6 — Part C: customer intelligence

```powershell
python scripts/partC_customer_intelligence.py
```

**Key result:** three customer segments, anomaly-detection comparisons and item-based recommendation evaluation are written to the Part C report and CSV files.

### Step 7 — Part D: build the policy index

```powershell
python scripts/partD_build_index.py
```

**Key result:** 18 policy documents are indexed with 384-dimensional embeddings in the local persistent ChromaDB collection.

### Step 8 — Part D: ticket triage and retrieval

```powershell
python scripts/partD_ticket_triage.py
python scripts/partD_retrieval_evaluation.py
python scripts/partD_threshold_evaluation.py
python scripts/partD_test_rag.py
python scripts/partD_final_evaluation.py
```

**Key results:** zero-shot and few-shot ticket accuracy 0.70; hybrid retrieval Hit Rate@3 0.8750; selected out-of-scope threshold 0.30; final evaluation report generated.

### Step 9 — Input and output guardrails

```powershell
python guardrails/input_guard.py
python guardrails/output_guard.py
```

**Key result:** attack/benign input tests and eight output sanitisation checks run and report their outcomes.

### Step 10 — Part E: release gates

Normal passing run:

```powershell
python mlops/pipeline_gates.py
```

**Key result:** all normal release-gate checks pass.

Deliberate negative test:

```powershell
python mlops/pipeline_gates.py --simulate-constant-feature
```

**Key result:** the constant-feature check fails intentionally and the process returns a non-zero exit status with the failed condition identified.

### Step 11 — Part E: monitoring, drift and API tests

```powershell
python scripts/partE_drift_monitoring.py
python scripts/partE_fairness_audit.py
python tests/monitoring_checks.py
python tests/api_checks.py
```

**Key results:** drift analysis is generated; monitoring checks simulate 200 requests; API checks verify prediction parity, HTTP 422 validation and refused injection. The API test script prints `ALL API CHECKS PASSED` when successful.

### Reproduction and fresh-clone note

Some scripts depend on outputs from earlier scripts and may rebuild generated files or models. Run the sequence from the repository root in the stated order. The final submission should retain the actual outputs and command evidence in `docs/verification_log.md`.

The project brief asks for a one-line result for every runnable script. Before final submission, compare each script's actual terminal output with this section and add the exact printed success/result line wherever a script's output differs from the summary above. Do not describe an expected result as a verified terminal result.

---

## 12. Run the API

After installing dependencies and building the local retrieval index, start the API from the repository root.

```powershell
$env:PYTHONPATH = "."
python scripts/partD_build_index.py
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The local service is available at:

| URL | Purpose |
|---|---|
| / | API welcome route |
| /health | Health check |
| /info | Model and feature information |

Prediction and support routes:

- `POST /predict/eta`
- `POST /predict/cancel-risk`
- `POST /support/ask`

Use the request fields and validation rules defined in `app/main.py`.

To stop the server, press `Ctrl+C`.

---

### Run with Docker

Make sure Docker Desktop is running.

Build the Docker image:

```powershell
docker --context default build -t zomato-order-intelligence:latest .
```

Start the container:

```powershell
docker --context default run -d --name zomato-api -p 8000:8000 zomato-order-intelligence:latest
```

Check the running container:

```powershell
docker --context default ps
```

Open these URLs in your browser:

- /health
- /info
- /docs
View container logs:

```powershell
docker --context default logs zomato-api
```

Stop and remove the container:

```powershell
docker --context default stop zomato-api
docker --context default rm zomato-api
```

The Docker image builds the ChromaDB policy index and downloads the cross-encoder model during image creation.


## 13. Verification evidence and documentation

| File | Description |
|---|---|
| `docs/verification_log.md` | API checks, model parity, validation, injection refusal, release gates, monitoring, drift and verification evidence |
| `docs/model_card_eta.md` | ETA model purpose, performance, limitations, ethical considerations and monitoring |
| `docs/model_card_cancel_risk.md` | Cancellation model purpose, performance, limitations, ethical considerations and monitoring |
| `docs/decisions.md` | Project decision records and risk register |
| `reports/partA_data_audit.md` | Cleaning audit and data-quality checks |
| `reports/partA_eda_report.md` | Exploratory analysis |
| `reports/partA_hypothesis_testing.md` | Statistical tests |
| `reports/partB_eta_model.md` | ETA model results |
| `reports/partB_cancel_risk.md` | Cancellation model results |
| `reports/partB_neural_challenger.md` | Neural challenger results |
| `reports/partC_customer_intelligence.md` | Segmentation, anomaly detection and recommendation |
| `reports/partD_ticket_triage.md` | Ticket triage results |
| `reports/partD_retrieval_evaluation.md` | Retrieval evaluation |
| `reports/partD_threshold_evaluation.md` | Out-of-scope threshold evaluation |
| `reports/partD_support_assistant.md` | Support assistant and guardrail results |
| `reports/partD_final_evaluation.md` | Final assistant evaluation |
| `reports/partE_serving_and_responsible_ai.md` | Serving, monitoring, drift, fairness, privacy and oversight |
| `reports/partE_drift_results.csv` | Drift evaluation data |
| `reports/partE_city_fairness.csv` | City-level fairness metrics |
| `reports/partE_fairness_summary.json` | Overall fairness summary |
| `experiments/experiment_log.csv` | Experiment history |
Runtime logs and the local vector database are generated locally and intentionally excluded from Git.

---

## 14. Version control and submission requirements

The complete deliverable must be on the public GitHub repository's `main` branch.

The project brief requires:

- At least 12 meaningful commits.
- Commits on at least 8 different calendar days between 1 and 20 December 2026.
- Every commit message must contain at least five words.
- Experiments must be merged before they appear on `main`.
- Code must be organised into modules under `src/`.
- All Parts A–E, generated data, reports, saved models, prompts, tests, documentation and verification evidence must be in one repository.
- The submitted link must point to `main`.

The previously checked history showed 23 commits across 11 calendar days between 3 and 17 December 2026. The branch was previously checked as synchronised with `origin/main`. Recheck the branch and commit history before submission.

### Final acceptance checklist

- [ ] At least 12 meaningful commits across at least 8 calendar days.
- [ ] All commits and project files are on `main`.
- [ ] All required Part A–E scripts and modules are committed.
- [ ] `orders.csv` data dictionary and descriptions of all other data files are documented.
- [ ] All generated and derived data files are committed.
- [ ] Both saved pipelines start with `build_features`.
- [ ] Every saved model file is below 25 MB.
- [ ] API checks exit with status 0 and show prediction parity, HTTP 422 and refused injection.
- [ ] Dockerfile contains the required elements; verification log records build/run evidence or the documented unavailable-Docker alternative.
- [ ] Release-gate log contains a passing run and a failing run with non-zero exit status and named reason.
- [ ] Monitoring includes 200 requests, P50/P95/P99, 20 sanitised log lines and all three metric types.
- [ ] Both drift tables cover all six numeric features, numeric bin counts and four weather categories.
- [ ] Unshifted data has no PSI above 0.2; shifted `distance_km` PSI is above 0.2.
- [ ] Fairness table contains five cities and all required values; all three fairness measures are computed.
- [ ] Privacy table covers every column in every source and derived data file.
- [ ] Both model cards and decision records exist.
- [ ] Human-oversight table contains three bands and numeric volumes.
- [ ] A runnable `scripts/partE_*.py` file is present if the required layout is enforced.
- [ ] README commands are checked against the actual files and their terminal outputs.
- [ ] README describes the free-path choices and how a new engineer runs the API.
- [ ] No notebooks, images, screenshots, plots, PDFs, slides, videos or audio files are committed.
- [ ] No passwords, tokens or API keys are committed.

### Submission repository

This public repository is the complete project deliverable.

Required branch:

`main`

Submit one repository link pointing to this exact `main` branch, using the URL format specified in the submission instructions.

The repository itself must contain the complete graded deliverable. Do not rely on another repository, hosted application, dashboard, notebook, shared drive, video or external experiment-tracking link.

**Deadline:** 11:59 PM IST, 20 December 2026.
