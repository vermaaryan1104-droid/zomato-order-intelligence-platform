# Zomato Order Intelligence Platform

**End-to-End Data Analytics and Machine Learning Capstone Project**

A Python-based food delivery intelligence project focused on data cleaning, statistical analysis, delivery time prediction, cancellation risk classification, customer segmentation, anomaly detection, and restaurant recommendations.

---

## 1. Project Overview

The Zomato Order Intelligence Platform analyzes food delivery datasets to generate useful business insights and build machine learning solutions.

The project is divided into three major parts:

- **Part A:** Data Cleaning, Statistical Analysis and Exploratory Data Analysis.
- **Part B:** Delivery Time Prediction, Cancellation Risk Classification and Neural Network Challenger.
- **Part C:** Customer Segmentation, Anomaly Detection and Restaurant Recommendation System.

## 2. Project Objectives

- Clean and preprocess raw order data.
- Perform statistical analysis and exploratory data analysis.
- Predict food delivery time using machine learning.
- Predict the probability of order cancellation.
- Compare traditional machine learning and deep learning models.
- Segment customers based on purchasing behaviour.
- Detect unusual orders using anomaly detection techniques.
- Recommend restaurants using collaborative filtering.

---

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Scientific Computing | SciPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Model Explainability | SHAP |
| Data Visualization | Matplotlib, Seaborn |
| Model Saving | Joblib |
| Development Tools | VS Code, Git, GitHub |

---

# 4. Part A – Data Cleaning and Analysis

Part A focuses on cleaning, preparing and understanding the project datasets.

### Key Activities

- Duplicate removal.
- Missing-value analysis and treatment.
- Data standardization.
- Data cleaning audit.
- Statistical analysis.
- Exploratory data analysis.
- Hypothesis testing.
- NumPy and Pandas comparison.

### Part A Deliverables

- Cleaned order dataset.
- Training and testing datasets.
- Data cleaning audit report.
- Missing-value report.
- Statistical summary.
- Exploratory data analysis reports.

---

# 5. Part B – Machine Learning

## Stage 1 – ETA Regression

Developed a machine learning pipeline to predict food delivery time in minutes.

### Model Performance

| Metric | Result |
|---|---:|
| Baseline Test RMSE | 14.74962 |
| Final Test RMSE | 6.36798 |
| RMSE Improvement | 56.83% |

The final model reduced prediction error by 56.83% compared with the baseline.

**Saved Model:** `models/eta_pipeline.joblib`

## Stage 2 – Cancellation Risk Classification

Developed a classification model to predict whether a food delivery order is likely to be cancelled.

### Models Compared

1. Logistic Regression.
2. Logistic Regression with class weights.
3. Logistic Regression with SMOTE.
4. Random Forest with class weights.
5. XGBoost with class imbalance weighting.

**Selected Model:** Logistic Regression.

The model was selected based on the highest mean cross-validated PR-AUC of 0.1986.

### Business Cost Optimization

| Parameter | Value |
|---|---:|
| False Negative Cost | ₹120 |
| False Positive Cost | ₹15 |
| Selected Threshold | 0.10 |

The decision threshold was selected using training out-of-fold predictions.

### Test Performance

| Metric | Result |
|---|---:|
| PR-AUC | 0.2403 |
| Precision | 0.1824 |
| Recall | 0.5032 |
| Cost per 1,000 Orders | ₹6,132.94 |

### Model Explainability

SHAP TreeExplainer with XGBoost was used for exploratory feature explainability.

Top five global features:

1. Distance.
2. Order value.
3. Cash-on-delivery payment.
4. Average preparation time.
5. Heavy rain.

**Note:** Logistic Regression is the final cancellation classification model. XGBoost was used for exploratory explainability, not as the deployed classifier.

### Stage 2 Files

- `scripts/partB_cancel_risk.py` – Cancellation risk model training and evaluation.
- `reports/partB_cancel_risk.md` – Cancellation risk analysis report.
- `models/cancel_pipeline.joblib` – Saved cancellation classification pipeline.
- `models/cancel_threshold.json` – Selected decision threshold.

## Stage 3 – PyTorch Neural Network Challenger

Built a neural network using PyTorch to evaluate whether deep learning could improve cancellation prediction.

### Architecture

- Input features: 28.
- Hidden layers: 64 and 32 neurons.
- Batch Normalization and ReLU activation.
- Output layer: 1 neuron.
- Trainable parameters: 4,161.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | BCEWithLogitsLoss |
| Batch Size | 256 |
| Early Stopping Patience | 8 |
| Best Epoch | 8 |
| Best Validation PR-AUC | 0.2127 |

### Test Performance Comparison

| Model | PR-AUC | Precision | Recall | Cost per 1,000 Orders |
|---|---:|---:|---:|---:|
| Stage 2 Logistic Regression | 0.2403 | 0.1824 | 0.5032 | ₹6,132.94 |
| Neural Network | 0.1778 | 0.1559 | 0.4904 | ₹6,628.34 |

### Conclusion

The Stage 2 Logistic Regression model performed better than the neural network on all four test metrics.

Therefore, Logistic Regression remains the recommended cancellation prediction model.

### Stage 3 Files

- `scripts/partB_neural_challenger.py` – PyTorch neural network training script.
- `models/cancel_mlp.pt` – Saved neural network model.
- `reports/partB_neural_challenger.md` – Neural network evaluation report.
- `reports/partB_neural_training_history.csv` – Neural network training history.

---

# 6. Part C – Customer Intelligence

Part C focuses on customer segmentation, anomaly detection and restaurant recommendations.

## Task 1 – Customer Segmentation

Applied K-Means clustering using four customer behaviour features:

- Monthly orders.
- Average order value.
- Promotion usage share.
- Late-night order share.

K-Means was evaluated for K = 2 to 7 using WCSS and Dunn Index.

**Selected K = 3**

The selection was supported by the highest Dunn Index and a substantial WCSS reduction from K = 2 to K = 3.

### Customer Segment Profiles

| Segment | Customers | Business Name |
|---|---:|---|
| 0 | 338 | Late-Night Premium Customers |
| 1 | 842 | Low-Frequency Budget Customers |
| 2 | 620 | Frequent Deal Seekers |

### Business Recommendations

- **Late-Night Premium Customers:** Offer late-night restaurant bundles and premium delivery options.
- **Low-Frequency Budget Customers:** Offer affordable combos and targeted incentives.
- **Frequent Deal Seekers:** Provide personalised promotions and loyalty rewards.

## Task 2 – PCA Analysis

Principal Component Analysis was applied to the standardized customer features.

| Metric | Result |
|---|---:|
| Total Components | 4 |
| Components Required for 95% Variance | 3 |
| PC1 Explained Variance | 53.41% |
| PC2 Explained Variance | 40.46% |

The first two principal components explain approximately 93.87% of the total variance.

**PCA Limitation:** PCA is a linear dimensionality-reduction technique and may not capture nonlinear relationships. Its components combine original features, making them less directly interpretable.

## Task 3 – Anomaly Detection

Compared three anomaly detection methods:

1. Z-score.
2. Interquartile Range (IQR).
3. Isolation Forest.

Median imputation was applied before the Z-score and IQR calculations and before Isolation Forest model fitting.

### Anomaly Detection Results

| Method | Flagged Orders | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Z-score | 120 | 1.000 | 1.000 | 1.000 |
| IQR | 156 | 0.769 | 1.000 | 0.870 |
| Isolation Forest | 120 | 0.975 | 0.975 | 0.975 |

## Task 4 – Isolation Forest Sensitivity Analysis

Tested Isolation Forest with three contamination settings.

| Contamination | Flagged Orders | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| 0.005 | 60 | 1.000 | 0.500 | 0.667 |
| 0.010 | 120 | 0.975 | 0.975 | 0.975 |
| 0.020 | 240 | 0.500 | 1.000 | 0.667 |

### Deployment Recommendation

Z-score achieved perfect precision and recall on the labelled dataset. However, order-value skewness was high (10.4566), so Z-score performance should be revalidated on future data. Isolation Forest at 0.01 provides a useful multivariate alternative.

## Task 5 – Restaurant Recommendation System

Implemented item-based collaborative filtering using user-restaurant ratings.

### Dataset Information

| Metric | Result |
|---|---:|
| Users | 2,996 |
| Restaurants | 80 |
| Total Ratings | 19,694 |
| Matrix Sparsity | 91.78% |
| Training Split | 80% |
| Testing Split | 20% |

### Methodology

- Random train-test split using seed 42.
- User-based rating mean-centering.
- Item-item cosine similarity.
- Positive-similarity neighbours only.
- Top 10 similar restaurants considered.
- Similarity-weighted rating prediction.

### Recommendation Model Performance

| Model | Test RMSE |
|---|---:|
| Global Mean Baseline | 1.1751 |
| Item-Based Collaborative Filtering | 1.0055 |

The item-based recommendation model achieved lower RMSE than the global-mean baseline.

### Top 5 Restaurant Recommendations

| User ID | Recommended Restaurant IDs |
|---|---|
| 1 | 71, 58, 56, 46, 6 |
| 2 | 42, 68, 10, 8, 59 |
| 3 | 1, 11, 12, 13, 14 |

---

# 7. Data Dictionary – `data/orders.csv`

| Column | Description |
|---|---|
| `order_id` | Unique order identifier. |
| `customer_id` | Unique identifier of the customer. |
| `restaurant_id` | Unique identifier of the restaurant. |
| `order_ts` | Date and time when the order was placed. |
| `city` | City where the order was placed. |
| `items` | Number of items in the order. |
| `order_value_inr` | Total order value in Indian Rupees. |
| `distance_km` | Delivery distance in kilometres. |
| `prep_time_min` | Restaurant preparation time in minutes. |
| `rider_load` | Rider workload. |
| `weather` | Weather condition during delivery. |
| `payment_mode` | Payment method used by the customer. |
| `promo_used` | Indicates whether a promotional offer was used. |
| `delivery_time_min` | Delivery time in minutes. |
| `cancelled` | Indicates whether the order was cancelled. |
| `refund_issued` | Indicates whether a refund was issued. |

---

# 8. Other Project Files

The following files support data generation, preprocessing, analysis, modelling and reporting.

### Data Files – `data/`

- `generate_data.py` – Generates synthetic project datasets.
- `customers.csv` – Contains customer information and purchasing behaviour.
- `restaurants.csv` – Contains restaurant information.
- `orders.csv` – Contains raw order information.
- `anomaly_truth.csv` – Contains reference order IDs labelled as anomalies.
- `interactions.csv` – Contains user-restaurant rating interactions.
- `tickets.csv` – Contains customer support ticket information.
- `golden_set.json` – Contains the golden evaluation dataset.
- `help_center.json` – Contains help centre information.

### Source Files – `src/`

- `cleaning.py` – Contains data cleaning and preprocessing functions.
- `features.py` – Contains feature engineering functions.

### Scripts – `scripts/`

- `partA_clean_and_audit.py` – Performs data cleaning and generates audit reports.
- `partA_statistical_analysis.py` – Performs statistical analysis.
- `partB_cancel_risk.py` – Trains and evaluates cancellation classification models.
- `partB_neural_challenger.py` – Builds and evaluates the PyTorch neural network.
- `partC_customer_intelligence.py` – Performs customer segmentation, anomaly detection and restaurant recommendations.

### Model Files – `models/`

- `eta_pipeline.joblib` – Saved delivery time prediction pipeline.
- `cancel_pipeline.joblib` – Saved cancellation risk classification pipeline.
- `cancel_threshold.json` – Stores the selected cancellation decision threshold.
- `cancel_mlp.pt` – Saved PyTorch neural network model.

### Report Files – `reports/`

- `partB_cancel_risk.md` – Cancellation risk analysis report.
- `partB_neural_challenger.md` – Neural network evaluation report.
- `partB_neural_training_history.csv` – Neural network training history.
- `partC_customer_intelligence.md` – Customer intelligence analysis report.
- `partC_kmeans_results.csv` – K-Means WCSS and Dunn Index results.
- `partC_segment_profiles.csv` – Customer segment profiles.
- `partC_pca_variance.csv` – PCA explained variance results.
- `partC_pca_centroids.csv` – PCA segment centroids.
- `partC_anomaly_comparison.csv` – Anomaly detection comparison results.
- `partC_isolation_sensitivity.csv` – Isolation Forest sensitivity results.
- `partC_item_similarity.csv` – Item-item similarity results.

### Other Files

- `requirements.txt` – Lists Python dependencies required by the project.
- `tests/` – Contains project testing files.
- `README.md` – Main project documentation.

---

# 9. Project Structure

```text
zomato-order-intelligence-platform/
│
├── data/
│   ├── generate_data.py
│   ├── customers.csv
│   ├── restaurants.csv
│   ├── orders.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   └── ...
│
├── src/
│   ├── cleaning.py
│   └── features.py
│
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partA_statistical_analysis.py
│   ├── partB_cancel_risk.py
│   ├── partB_neural_challenger.py
│   └── partC_customer_intelligence.py
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   └── cancel_mlp.pt
│
├── reports/
│   ├── partB_cancel_risk.md
│   ├── partB_neural_challenger.md
│   ├── partC_customer_intelligence.md
│   └── ...
│
├── tests/
├── requirements.txt
└── README.md
```

---

# 10. How to Run the Project

### Step 1 – Clone the Repository

```bash
git clone https://github.com/vermaaryan1104-droid/zomato-order-intelligence-platform.git
```

### Step 2 – Open the Project Folder

```bash
cd zomato-order-intelligence-platform
```

### Step 3 – Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4 – Activate the Environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6 – Run Part C Analysis

```bash
python -m scripts.partC_customer_intelligence
```

Other scripts can be executed using their corresponding Python module names.

---

# 11. Key Learning Outcomes

Through this capstone project, I gained practical experience in:

- Python programming.
- Data cleaning and preprocessing.
- Exploratory data analysis.
- Statistical analysis and hypothesis testing.
- Regression and classification.
- Handling imbalanced datasets.
- Model evaluation and threshold optimization.
- Deep learning with PyTorch.
- Customer segmentation using K-Means.
- PCA and dimensionality reduction.
- Anomaly detection.
- Collaborative filtering and recommendation systems.
- Git and GitHub version control.

---

# 12. Project Information

| Detail | Information |
|---|---|
| Project Name | Zomato Order Intelligence Platform |
| Project Type | Machine Learning Capstone Project |
| Programming Language | Python |
| Main Tools | Pandas, NumPy, Scikit-learn, PyTorch |
| Repository | [GitHub Repository](https://github.com/vermaaryan1104-droid/zomato-order-intelligence-platform) |

**GitHub:** [Zomato Order Intelligence Platform](https://github.com/vermaaryan1104-droid/zomato-order-intelligence-platform)

---

*This project demonstrates practical application of data analytics, machine learning, deep learning and recommendation systems to food delivery operations.*

---

# 13. Part D – Customer Support Assistant

Part D builds a customer support assistant using ticket classification, document retrieval, policy-grounded answers and safety guardrails.

### Technologies Used

- Hugging Face Transformers and Sentence Transformers libraries.
- ChromaDB for local vector storage.
- BM25 for keyword retrieval.
- Cross-encoder for document reranking.
- Scikit-learn and Python for evaluation.

### Ticket Triage

- Zero-shot and few-shot prompt templates.
- Six ticket categories.
- Evaluation on the same 100 tickets using random state 42.
- Deterministic keyword-based fallback used because the laptop has limited available memory.
- Zero-shot accuracy: 70%.
- Few-shot accuracy: 70%.
- Invalid output rate: 0%.

**Limitation:** The local language model was not loaded. The deterministic fallback does not measure the actual effect of prompt engineering.

### Retrieval and RAG

- 18 help-centre policy documents indexed in ChromaDB.
- Dense retrieval, BM25, hybrid Reciprocal Rank Fusion and cross-encoder reranking.
- Similarity threshold evaluation for out-of-scope questions.
- Selected threshold: 0.30.
- Combined correct behaviour: 83.33%.

The answer fallback returns retrieved policy text rather than generating an answer with a language model.

### Guardrails

- Input prompt-injection detection.
- Harmful-content handling.
- Personal information masking.
- Unapproved link removal.

### Evaluation

- Deterministic overlap-based answer judge.
- Five evaluation dimensions: accuracy, groundedness, relevance, tone and safety.
- Human evaluation of eight answers.

### Part D Reports

- `reports/partD_support_assistant.md`
- `reports/partD_ticket_triage.md`
- `reports/partD_retrieval_evaluation.md`
- `reports/partD_threshold_evaluation.md`
- `reports/partD_final_evaluation.md`

### Important Limitation

The assistant uses deterministic fallback components instead of a loaded local language model because of hardware memory limitations. These fallbacks are permitted by the project resource requirements. No paid or account-gated model API is used.

# 14. Part E – Model Serving, Monitoring and Responsible AI

Part E prepares the machine learning models for local API serving and documents release validation, monitoring, drift detection, privacy, fairness and human oversight.

## API Serving

Implemented a FastAPI application with the following endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Application information |
| `/health` | GET | Health check |
| `/info` | GET | Model information |
| `/predict/eta` | POST | Predict delivery time |
| `/predict/cancel-risk` | POST | Predict cancellation risk |
| `/support/ask` | POST | Customer support assistant |
| `/monitoring` | GET | Monitoring metrics |

Interactive API documentation is available at `http://127.0.0.1:8000/docs` when the application is running locally.

## Release Validation

- ETA and cancellation model release gates.
- Feature and prediction validation.
- Non-finite and constant-feature checks.
- Deliberate failure simulation to verify release-gate behaviour.
- API response and offline/API prediction parity tests.

## Monitoring and Logging

- JSONL prediction logs.
- Prediction and error counters.
- Cancellation flag monitoring.
- P50, P95 and P99 latency measurements.
- Privacy-minimized logs without raw request data or identifiers.

## Data Drift Detection

Monitored six numeric inputs and the weather category.

Compared:
1. Training data against the original test data.
2. Training data against an intentionally shifted test dataset.

Used Population Stability Index (PSI) and Kolmogorov–Smirnov (KS) statistics for drift analysis.

## Responsible AI

- City-level fairness evaluation.
- Demographic parity difference.
- Equal opportunity difference.
- Selection ratio and 80% rule screening.
- Privacy and data minimization.
- ETA and cancellation model cards.
- Documented technical decisions and risk register.
- Human oversight and cancellation-risk review policy.

## Part E Documentation

- `reports/partE_serving_and_responsible_ai.md`
- `docs/verification_log.md`
- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/decisions.md`

## Deployment Limitation

Docker was unavailable in the development environment. Docker build and run verification were therefore not performed. The FastAPI application was tested locally using the available Python environment.

## 15. Part E – Reproduction Instructions

Run the following commands from the project root directory using an activated virtual environment.

### Step 1 – Set Python import path (Windows PowerShell)

```powershell
$env:PYTHONPATH="."
```

Expected result: No output; PYTHONPATH is set for the current PowerShell session.

### Step 2 – API checks

```powershell
python tests/api_checks.py
```

Expected result: `ALL API CHECKS PASSED.`

### Step 3 – Monitoring checks

```powershell
python tests/monitoring_checks.py
```

Expected result:
- `PASS: 200 prediction requests recorded.`
- `PASS: 100 cancellation flags recorded.`
- `PASS: No prediction errors.`
- `PASS: Latency percentiles calculated.`
### Step 4 – Normal release gates

```powershell
python mlops/pipeline_gates.py
```

Expected result: `ALL RELEASE GATES PASSED.`

### Step 5 – Deliberate release-gate failure test

```powershell
python mlops/pipeline_gates.py --simulate-constant-feature
```

Expected result: The injected constant feature is detected, and the command reports `RELEASE GATES FAILED: 1 check(s) failed.` with exit code `1`. This is an intentional negative test.

### Step 6 – Drift detection

```powershell
python mlops/drift.py
```

Expected result: Drift results are generated for the original and shifted test datasets and saved to `reports/partE_drift_results.csv`.

### Step 7 – Verify drift results file

```powershell
Test-Path reports\partE_drift_results.csv
```

Expected result: `True`.

### Running the FastAPI application

Start the local API using:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

`http://127.0.0.1:8000/docs`

Stop the server with `Ctrl+C`.

### Reproduction Notes

- Monitoring results are based on simulated requests, not production traffic.
- The deliberate release-gate failure is expected and demonstrates failure detection.
- Docker build and run verification were not performed because Docker was unavailable in the development environment.
- Hugging Face unauthenticated warnings may appear during model loading; they did not prevent the API tests from passing.

### Free-Path and Deployment Choices

| Component | Choice | Reason |
|---|---|---|
| Support language model | Deterministic fallback; no local generative LLM loaded | Limited laptop memory |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | Local sentence embeddings |
| Reranking model | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local document reranking |
| Vector database | Local ChromaDB | No paid hosted database |
| Keyword retrieval | BM25 | Local keyword-based retrieval |
| API deployment | Local FastAPI with Uvicorn | Docker was unavailable |
| Model inference | Saved local scikit-learn pipelines | No paid inference API |

### Updated Part E Project Structure

```text
app/
    main.py
    rag_support.py
    ticket_triage.py

docs/
    decisions.md
    model_card_eta.md
    model_card_cancel_risk.md
    verification_log.md

mlops/
    drift.py
    monitoring.py
    pipeline_gates.py

tests/
    api_checks.py
    monitoring_checks.py

reports/
    partE_serving_and_responsible_ai.md
    partE_drift_results.csv

```
