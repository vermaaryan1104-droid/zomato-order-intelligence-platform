# Part C — Customer Intelligence and Recommendation System

## 1. Customer Segmentation

### Methodology
- Dataset: 1,800 customers.
- Selected four behavioural features:
  - Monthly orders
  - Average order value
  - Promotion usage share
  - Late-night order share
- StandardScaler was used to standardise the features.
- K-Means was evaluated for K = 2 to 7.
- Parameters: `n_init=10`, `random_state=42`.
- WCSS and Dunn Index were used to evaluate clustering.

### K-Means Results

| K | WCSS | Dunn Index |
|---|---:|---:|
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

### Selected K = 3

K=3 was selected because WCSS decreases substantially from K=2 to K=3, with smaller improvements afterward. K=3 also has the highest Dunn Index (0.3342), indicating better cluster separation among the tested values.

## 2. Segment Profiles and PCA

### Customer Segment Profiles

| Segment | Customers | Monthly Orders | Average Order Value (₹) | Promo Share | Late-Night Share | Business Name |
|---|---:|---:|---:|---:|---:|---|
| 0 | 338 | 5.08 | 647.27 | 0.1501 | 0.4016 | Late-Night Premium |
| 1 | 842 | 3.06 | 280.62 | 0.1008 | 0.0545 | Low-Frequency Budget |
| 2 | 620 | 9.01 | 421.31 | 0.4508 | 0.0974 | Frequent Deal Seekers |
### Recommended Business Actions

- **Segment 0:** Offer late-night restaurant bundles and premium delivery options.
- **Segment 1:** Offer affordable combos and targeted incentives to increase order frequency.
- **Segment 2:** Offer personalised promotions and loyalty rewards to encourage repeat orders.

### PCA Explained Variance

| Component | Explained Variance Ratio |
|---|---:|
| PC1 | 0.534105 |
| PC2 | 0.404573 |
| PC3 | 0.033699 |
| PC4 | 0.027622 |

Three principal components are required to explain at least 95% of the variance.

### PCA Cluster Centroids

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

### PCA Limitations

PCA is a linear technique and may not capture complex nonlinear relationships in customer behaviour. Principal components are combinations of original features, which can make them less directly interpretable.

## 3. Anomaly Detection

### Methodology

Anomaly detection was performed on the cleaned orders dataset containing 11,960 orders. The labelled anomaly file was used as the ground truth.

Three methods were evaluated:

1. Z-score: Flag observations where absolute Z-score is greater than 3.
2. IQR: Flag observations outside the 1.5 × IQR boundaries.
3. Isolation Forest: Contamination = 0.01, random state = 42.

Median imputation was applied to order_value_inr before the Z-score and IQR calculations. The five Isolation Forest input features were also median-imputed before model fitting.
### Anomaly Detection Results

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.000 | 1.000 | 1.000 |
| IQR | 156 | 120 | 0.769 | 1.000 | 0.870 |
| Isolation Forest (0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

Z-score achieved the highest precision, recall and F1-score on this labelled dataset.

## 4. Isolation Forest Sensitivity Analysis

Isolation Forest was evaluated at three contamination levels.

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.500 | 1.000 | 0.667 |

### Skewness Evidence

Order value skewness = **10.4566**, indicating a strongly right-skewed distribution.

### Deployment Recommendation

For this labelled dataset, Z-score is the preferred method because it achieved perfect precision and recall, with 120 flagged orders. However, order-value skewness is very high (10.4566), confirming strong right skew. Z-score can fail when many extreme values distort the mean and standard deviation, causing masking. Although skewness is present, the results show no observed masking failure against the available anomaly labels. Its performance should be revalidated on future data. Isolation Forest at 0.01 is a useful multivariate alternative, achieving 0.975 precision and recall.
## 5. Item-Based Collaborative Filtering

### Dataset and Matrix

- Total users: 2,996
- Total restaurants: 80
- Total ratings: 19,694
- Matrix sparsity: 91.78%

An 80/20 random train-test split was performed using `random_state=42`.

- Training ratings: 15,755
- Testing ratings: 3,939

### Recommendation Methodology

1. Constructed a user-restaurant rating matrix using training data.
2. Calculated each user's mean rating.
3. Mean-centred the training ratings.
4. Calculated item-item cosine similarity between restaurants.
5. Used only positive similarities.
6. Selected up to 10 most similar rated restaurants, breaking similarity ties by smaller restaurant ID.
7. Predicted ratings using the similarity-weighted deviation from the user's mean rating.
8. Used the user's mean rating when no positive neighbours were available.

The model was evaluated using test RMSE against a global-mean baseline.

For each prediction, only restaurants rated by the user in the training data with positive similarity were considered. The 10 neighbours with the highest similarity were selected, with ties broken by smaller restaurant ID. The prediction equals the user's mean rating plus the sum of similarity-weighted centred neighbour ratings divided by the sum of absolute neighbour similarities. If no positive-similarity neighbours exist, the user's mean is used; if the user has no training ratings, the global training mean is used.
### RMSE Comparison

| Model | RMSE |
|---|---:|
| Global Mean Baseline | 1.1751 |
| Item-Based Collaborative Filtering | 1.0055 |

The item-based model achieved lower RMSE (1.0055) than the global-mean baseline (1.1751). Since the rating matrix is 91.78% sparse, the global-mean model ignores individual restaurant preferences, while item-based filtering uses similarities between restaurants based on observed ratings. High sparsity can still limit the number of useful neighbours.
### Top 5 Restaurant Recommendations

The final recommendation model was refitted using all available interactions. Restaurants already rated by each user were excluded.

| User ID | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 1 | 58 | 2.343936 |
| 1 | 56 | 2.288605 |
| 1 | 46 | 2.282392 |
| 1 | 6 | 2.278685 |
| 2 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 2 | 10 | 4.698831 |
| 2 | 8 | 4.680101 |
| 2 | 59 | 4.644614 |
| 3 | 1 | 4.000000 |
| 3 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 3 | 13 | 4.000000 |
| 3 | 14 | 4.000000 |
For User 3, all five predicted ratings were 4.000000; ties were resolved using the smaller restaurant ID.

## 6. Conclusion

Part C implemented customer segmentation, PCA-based analysis, anomaly detection, Isolation Forest sensitivity analysis, and item-based collaborative filtering.

The analysis identified three meaningful customer segments and produced actionable marketing recommendations. Z-score achieved the strongest anomaly detection results on the labelled dataset, while Isolation Forest provided a multivariate alternative. Item-based collaborative filtering outperformed the global-mean baseline, reducing RMSE from 1.1751 to 1.0055.

The results demonstrate how customer analytics and recommendation systems can support better business decisions in a food delivery platform.