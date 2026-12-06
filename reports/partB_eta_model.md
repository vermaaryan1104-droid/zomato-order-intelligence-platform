# Part B - ETA Regression Model

## Task 1: Problem Framing

- Problem type: Regression
- Target: delivery_time_min
- Success metric: RMSE (minutes)
- Baseline: Training-set mean prediction

- Training mean: 53.9166
- Baseline test RMSE: 14.7496
- Required final RMSE: 10.3247

Success criterion: Final test RMSE must be at least 30% lower than baseline test RMSE.




## Task 2: Feature Engineering and Leakage Audit

- Restaurant frequency counts calculated once from training data.
- Counts use no target, so whole-training-set counts are acceptable.
- Feature engineering is the first step of the saved pipeline.
- Numeric features: median imputation and standard scaling.
- Categorical features: most-frequent imputation and one-hot encoding.
- Linear-family encoding: drop='first', handle_unknown='ignore'.
- Preprocessing fitted on training data only.
- Feature matrix shape: (9568, 28)
- Augmented design matrix shape: (9568, 29)
- Actual matrix rank: 29
- Expected full rank: 29
- Full column rank achieved: True
### Leakage Register

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier; not a predictive feature. |
| customer_id | Excluded | Customer identifier; excluded to avoid ID-based learning. |
| restaurant_id | Transformed | Replaced with training-set order frequency. |
| order_ts | Transformed | Used to extract hour, peak-hour and cyclical features. |
| prep_time_min | Excluded | Assumed unavailable when the customer first sees the ETA. |
| rider_load | Excluded | Assumed unavailable when the customer first sees the ETA. |
| delivery_time_min | Excluded | Target variable being predicted. |
| cancelled | Excluded | Future order outcome; would cause target leakage. |
| refund_issued | Excluded | Future refund outcome; would cause target leakage. |
| is_value_outlier | Excluded | Data-quality flag, not assumed available at serving time. |

**Serving-time decision:** `prep_time_min` and `rider_load` are excluded because they are assumed unavailable when the initial ETA is shown.

## Task 3: Linear Regression and KNN with Cross-Validation

- Cross-validation method: 5-Fold KFold
- Shuffle: True
- Random state: 42
- Evaluation metric: RMSE (minutes)

### Linear Regression and KNN results

| Model | Mean RMSE | Standard Deviation |
|---|---:|---:|
| Linear Regression | 5.998 | 0.156 |
| KNN Regression (k=13) | 7.554 | 0.207 |

### KNN comparison across odd k values

| k | Mean RMSE | Standard Deviation |
|---:|---:|---:|
| 3 | 8.292 | 0.170 |
| 5 | 7.838 | 0.184 |
| 7 | 7.683 | 0.193 |
| 9 | 7.591 | 0.189 |
| 11 | 7.559 | 0.195 |
| 13 | 7.554 | 0.207 |
| 15 | 7.559 | 0.214 |
| 17 | 7.562 | 0.205 |
| 19 | 7.564 | 0.221 |
| 21 | 7.568 | 0.220 |
| 23 | 7.569 | 0.221 |
| 25 | 7.570 | 0.227 |
| 27 | 7.590 | 0.228 |
| 29 | 7.606 | 0.232 |
| 31 | 7.619 | 0.231 |

Best KNN parameter: k=13.

Linear Regression performs better than KNN because it achieved the lower cross-validated RMSE.

### Three largest Linear Regression coefficients

| Feature | Coefficient | Interpretation |
|---|---:|---|
| Heavy rain | +14.007 | Approximately 14 minutes higher than clear weather |
| Distance | +11.097 | Approximately 11.10 minutes per one-standard-deviation increase |
| Rain | +5.907 | Approximately 5.91 minutes higher than clear weather |

Weather dummy coefficients are differences relative to the baseline category, clear weather. The numeric distance coefficient is based on the standardized distance feature.

Results saved in:
- `reports/partB_task3_cv_results.csv`
- `reports/partB_task3_knn_k_comparison.csv`

## Task 4: Regularisation Models

- Cross-validation: 5-Fold KFold
- Shuffle: True
- Random state: 42
- Alpha selection: GridSearchCV over 10 logarithmically spaced values from 0.0001 to 100.
- ElasticNet l1_ratio: 0.5

| Model | Best Alpha | Mean RMSE | Standard Deviation |
|---|---:|---:|---:|
| Ridge | 1.0 | 5.9978 | 0.1558 |
| Lasso | 0.01 | 5.9930 | 0.1543 |
| ElasticNet | 0.000464 | 5.9975 | 0.1558 |

**Best regularisation model:** Lasso

Lasso achieved the lowest mean cross-validated RMSE of 5.9930 minutes.

### Lasso coefficient analysis

Lasso set exactly 7 of 28 coefficients to zero:

| Feature | Coefficient |
|---|---:|
| numeric__hour_sin | 0 |
| numeric__hour_cos | 0 |
| categorical__city_Mumbai | 0 |
| categorical__city_Pune | 0 |
| categorical__payment_mode_cod | 0 |
| categorical__payment_mode_wallet | 0 |
| categorical__distance_band_medium | 0 |

A zeroed categorical dummy means that category has no fitted difference from its baseline category in this model.

Lasso uses L1 regularisation, which can set coefficients exactly to zero and perform feature selection. Ridge uses L2 regularisation and generally shrinks coefficients towards zero without setting them exactly to zero.

Results saved in:
- `reports/partB_task4_regularization_results.csv`
- `reports/partB_regularization_grid.csv`
- `reports/partB_lasso_coefficients.csv`
- `reports/partB_lasso_zero_features.csv`
## Task 5: Random Forest and XGBoost

Both models were evaluated using 5-fold cross-validation.

| Model | Mean RMSE | Standard Deviation |
|---|---:|---:|
| Random Forest | 6.379 | 0.154 |
| XGBoost | 6.186 | 0.112 |

**Best model:** XGBoost

XGBoost achieved a lower mean RMSE than Random Forest, so it performed better in this experiment.

### Random Forest OOB vs Validation

| Metric | Score |
|---|---:|
| Random Forest OOB R² | 0.8070 |
| Random Forest Validation R² | 0.8046 |
| Random Forest Validation RMSE | 6.3246 minutes |

The OOB and validation R² scores are very close, indicating consistent model performance. The validation RMSE of 6.3246 minutes represents the model's prediction error on the shared validation dataset.indicating consistent model performance.

### Random Forest Feature Importance

**Top 5 impurity-based features**

| Feature | Importance |
|---|---:|
| distance_km | 0.633450 |
| avg_prep_min | 0.129903 |
| distance_rain_interaction | 0.054872 |
| order_value_inr | 0.023449 |
| peak_hour | 0.023348 |

**Top 5 permutation importance features**

| Feature | Importance |
|---|---:|
| distance_km | 10.262890 |
| restaurant_id | 2.820338 |
| weather | 2.323585 |
| order_ts | 0.864293 |
| city | 0.026058 |

Distance is the most important feature in both methods. The rankings differ because impurity importance measures reductions in tree impurity, while permutation importance measures the effect of shuffling a feature on model performance.

### XGBoost Validation

- Best iteration: 103
- Validation RMSE: 6.13 minutes
- Validation R²: 0.8164

XGBoost achieved strong validation performance after early stopping.

## Task 6: Validation Protocol and Hyperparameter Tuning

A single 80/20 training-validation split was used with `random_state=42`.

- Training portion: 7,654 rows
- Validation portion: 1,914 rows
- The same validation split was used for model comparisons and hyperparameter tuning.
- Preprocessing and model fitting were performed inside the pipeline to avoid data leakage.

### Grid Search

GridSearchCV tested 12 Random Forest parameter combinations using 5-fold cross-validation, resulting in 60 model fits.

**Best parameters:**
- `n_estimators`: 200
- `max_depth`: 8
- `min_samples_split`: 5

- Best cross-validation RMSE: 6.31976 minutes
- Validation RMSE: 6.20898 minutes

### Randomized Search

RandomizedSearchCV tested 20 Random Forest parameter configurations using 5-fold cross-validation, resulting in 100 model fits.

**Best parameters:**
- `n_estimators`: 250
- `max_depth`: 10
- `min_samples_split`: 3
- `min_samples_leaf`: 4
- `max_features`: 0.7

- Best cross-validation RMSE: 6.27542 minutes
- Validation RMSE: 6.20132 minutes

Randomized Search achieved a slightly lower cross-validation and validation RMSE than Grid Search in these experiments.

### Experiment Log

The experiment log contains 17 model experiments and one final row with `run_id = FINAL`.

It includes:
- Model name and parameters
- Data version (SHA-256 hash)
- Cross-validation RMSE mean and standard deviation
- Validation RMSE
- Final test RMSE, MAE and R²

The training data SHA-256 hash is:

`36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef`

Test metrics are recorded only in the final `FINAL` row. The experiment log is saved as experiments/experiment_log.csv.

## Task 7: Residual Analysis and Segment-Level RMSE

The tuned Random Forest model was evaluated on the test dataset.

- Test RMSE: 6.36798 minutes
- Mean residual: 0.089 minutes
- Residual standard deviation: 6.364 minutes

### Segment-Level RMSE

| Distance Segment | Orders | RMSE |
|---|---:|---:|
| Short (<=3 km) | 950 | 5.337 |
| Medium (3-7 km) | 1021 | 5.694 |
| Long (>7 km) | 330 | 7.567 |

The model performs best for short-distance orders and has higher prediction error for long-distance orders.

Residuals saved to `reports/partB_task7_residuals.csv`.
Segment results saved to `reports/partB_task7_segment_rmse.csv`.

### City-wise Test Performance

| City | Test Orders | RMSE (minutes) |
|---|---:|---:|
| Bengaluru | 518 | 6.178 |
| Delhi | 450 | 6.147 |
| Hyderabad | 426 | 6.297 |
| Mumbai | 525 | 6.263 |
| Pune | 473 | 6.917 |

Pune has the highest RMSE among the five cities, while Delhi has the lowest.

### Missing-Distance Group Performance

| Group | Test Orders | RMSE (minutes) | Residual Std (minutes) |
|---|---:|---:|---:|
| Missing distance | 91 | 13.997 | 13.963 |

Orders with missing distance have substantially higher prediction error than the other distance groups. ETA predictions for these orders are therefore less reliable.

### Business Interpretation

- Prediction error increases as delivery distance increases.
- Short-distance orders have the lowest RMSE (5.337 minutes).
- Long-distance orders have the highest RMSE (7.567 minutes).
- Missing-distance orders have a much higher RMSE (13.997 minutes).
- The overall mean residual is 0.089 minutes, indicating very little average prediction bias.
- The overall residual standard deviation is 6.364 minutes.

### Model Limitations

1. **Missing distance data:** Orders without distance information have substantially higher prediction errors.
2. **Long-distance deliveries:** The model is less accurate for long-distance orders than for short-distance orders.
3. **Unavailable features:** Preparation time and rider load are excluded because they may not be available when the initial ETA is generated.

These limitations should be considered when using the model for real-world delivery-time predictions.

## Stage 1 Acceptance Evidence

### Final Model Performance

| Metric | Result |
|---|---:|
| Final Test RMSE | 6.36798 minutes|
| Final Test R² | 0.81359 |
| Required Maximum RMSE | 10.32474 minutes |
| Baseline Test RMSE | 14.74962 minutes |
| Improvement over Baseline | 56.83% |

The final model meets the required RMSE target.

### Saved Model

- Pipeline: `models/eta_pipeline.joblib`
- Pipeline SHA-256: `5511b97bc67819132c69f931cfdd3c9eb6d18c1a462a76a60534171d4628b3a9`
- Pipeline loading and prediction verification: successful

### Supporting Evidence Files

- experiments/experiment_log.csv
- `reports/partB_task7_residuals.csv`
- `reports/partB_task7_segment_rmse.csv`
- `reports/partB_task7_city_rmse.csv`
- `reports/partB_task7_missing_distance.csv`

### Final Status

Part B Stage 1 acceptance checks passed. The final pipeline was saved and successfully tested.

