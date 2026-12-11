
import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
# Load customer data
customers = pd.read_csv("data/customers.csv")

print("CUSTOMER DATA")
print("Shape:", customers.shape)
print("\nColumns:")
print(customers.columns.tolist())

print("\nFirst 5 rows:")
print(customers.head())

print("\nMissing values:")
print(customers.isnull().sum())


# ==========================================
# TASK 1: CUSTOMER SEGMENTATION
# ==========================================

features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[features].copy()

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nStandardisation completed!")
print("Scaled data shape:", X_scaled.shape)


# Calculate Dunn Index
def calculate_dunn_index(data, labels):
    unique_clusters = np.unique(labels)

    # Maximum distance within any cluster
    max_intra_distance = 0

    for cluster in unique_clusters:
        cluster_points = data[labels == cluster]

        if len(cluster_points) > 1:
            distances = cdist(cluster_points, cluster_points)
            max_intra_distance = max(
                max_intra_distance,
                distances.max()
            )

    # Minimum distance between different clusters
    min_inter_distance = float("inf")

    for i in range(len(unique_clusters)):
        for j in range(i + 1, len(unique_clusters)):
            points_a = data[labels == unique_clusters[i]]
            points_b = data[labels == unique_clusters[j]]

            distances = cdist(points_a, points_b)

            min_inter_distance = min(
                min_inter_distance,
                distances.min()
            )

    if max_intra_distance == 0:
        return np.nan

    return min_inter_distance / max_intra_distance


# Run K-Means for K = 2 to 7
clustering_results = []
cluster_labels = {}

for k in range(2, 8):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    wcss = kmeans.inertia_
    dunn = calculate_dunn_index(X_scaled, labels)

    clustering_results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn Index": dunn
    })

    cluster_labels[k] = labels

    print(
        f"K={k} | WCSS={wcss:.2f} | Dunn Index={dunn:.4f}"
    )


# Save results
os.makedirs("reports", exist_ok=True)

k_results = pd.DataFrame(clustering_results)

k_results.to_csv(
    "reports/partC_kmeans_results.csv",
    index=False
)

print("\nK-MEANS RESULTS")
print(k_results.to_string(index=False))


# ==========================================
# TASK 2: SEGMENT PROFILES
# ==========================================

chosen_k = 3

final_kmeans = KMeans(
    n_clusters=chosen_k,
    n_init=10,
    random_state=42
)

customers["segment"] = final_kmeans.fit_predict(X_scaled)

# Calculate original, unscaled segment means
profile = customers.groupby("segment").agg(
    customer_count=("customer_id", "count"),
    monthly_orders=("monthly_orders", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    promo_share=("promo_share", "mean"),
    late_night_share=("late_night_share", "mean")
).reset_index()

# Assign business names and actions

segment_names = {
    0: "Late-Night Premium Customers",
    1: "Low-Frequency Budget Customers",
    2: "Frequent Deal Seekers"
}

segment_actions = {
    0: "Offer late-night restaurant bundles and premium delivery options.",
    1: "Offer affordable combos and targeted incentives to increase order frequency.",
    2: "Offer personalised promotions and loyalty rewards to encourage repeat orders."
}


profile["segment_name"] = profile["segment"].map(segment_names)
profile["recommended_action"] = profile["segment"].map(segment_actions)

print("\nCUSTOMER SEGMENT PROFILES")
print(profile.to_string(index=False))

profile.to_csv(
    "reports/partC_segment_profiles.csv",
    index=False
)


# ==========================================
# PCA ANALYSIS
# ==========================================

pca = PCA()
pca.fit(X_scaled)

explained_variance = pca.explained_variance_ratio_

pca_results = pd.DataFrame({
    "Component": [
        "PC1", "PC2", "PC3", "PC4"
    ],
    "Explained Variance Ratio": explained_variance
})

cumulative_variance = np.cumsum(explained_variance)

components_95 = np.argmax(
    cumulative_variance >= 0.95
) + 1

print("\nPCA EXPLAINED VARIANCE")
print(pca_results.to_string(index=False))

print("\nTotal explained variance:", explained_variance.sum())
print("Components needed for 95% variance:", components_95)


# PCA coordinates of cluster centroids
centroids_scaled = final_kmeans.cluster_centers_
centroids_pca = pca.transform(centroids_scaled)

centroid_table = pd.DataFrame({
    "Segment": range(chosen_k),
    "PC1": centroids_pca[:, 0],
    "PC2": centroids_pca[:, 1]
})

print("\nPCA CLUSTER CENTROIDS")
print(centroid_table.to_string(index=False))

pca_results.to_csv(
    "reports/partC_pca_variance.csv",
    index=False
)

centroid_table.to_csv(
    "reports/partC_pca_centroids.csv",
    index=False
)

# Check anomaly detection files

orders = pd.read_csv("data/orders_cleaned.csv")
truth = pd.read_csv("data/anomaly_truth.csv")

print("\nCLEANED ORDERS")
print("Shape:", orders.shape)
print("Columns:", orders.columns.tolist())
print(orders.head())

print("\nANOMALY TRUTH")
print("Shape:", truth.shape)
print("Columns:", truth.columns.tolist())
print(truth.head())


# ==========================================
# TASK 3: ANOMALY DETECTION
# ==========================================

orders = pd.read_csv("data/orders_cleaned.csv")
truth = pd.read_csv("data/anomaly_truth.csv")

# Actual anomaly labels based on order_id
orders["actual_anomaly"] = (
    orders["order_id"].isin(truth["order_id"])
).astype(int)

y_true = orders["actual_anomaly"]

# Median imputation for order value
order_value = orders["order_value_inr"].fillna(
    orders["order_value_inr"].median()
)

# Method A: Z-score
mean_value = order_value.mean()
std_value = order_value.std()

z_scores = (order_value - mean_value) / std_value

orders["zscore_flag"] = (
    z_scores.abs() > 3
).astype(int)


# Method B: IQR
q1 = order_value.quantile(0.25)
q3 = order_value.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

orders["iqr_flag"] = (
    (order_value < lower_bound) |
    (order_value > upper_bound)
).astype(int)
# Method C: Isolation Forest
anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

imputer = SimpleImputer(strategy="median")

X_anomaly = imputer.fit_transform(
    orders[anomaly_features]
)

isolation_forest = IsolationForest(
    contamination=0.01,
    random_state=42
)

isolation_predictions = isolation_forest.fit_predict(
    X_anomaly
)

orders["isolation_flag"] = (
    isolation_predictions == -1
).astype(int)


# Evaluation function
def evaluate_anomaly_method(name, predictions, actual):
    return {
        "Method": name,
        "Flagged Count": int(np.sum(predictions)),
        "True Positives": int(
            np.sum((predictions == 1) & (actual == 1))
        ),
        "Precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "Recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "F1": f1_score(
            actual, predictions, zero_division=0
        )
    }


# Compare three methods
anomaly_results = []

anomaly_results.append(
    evaluate_anomaly_method(
        "Z-score",
        orders["zscore_flag"].values,
        y_true.values
    )
)

anomaly_results.append(
    evaluate_anomaly_method(
        "IQR",
        orders["iqr_flag"].values,
        y_true.values
    )
)

anomaly_results.append(
    evaluate_anomaly_method(
        "Isolation Forest (0.01)",
        orders["isolation_flag"].values,
        y_true.values
    )
)

anomaly_table = pd.DataFrame(anomaly_results)

print("\nANOMALY DETECTION COMPARISON")
print(anomaly_table.to_string(index=False))

anomaly_table.to_csv(
    "reports/partC_anomaly_comparison.csv",
    index=False
)

print("\nAnomaly comparison saved successfully!")


# ==========================================
# TASK 4: ISOLATION FOREST SENSITIVITY
# ==========================================

contamination_results = []

for contamination in [0.005, 0.01, 0.02]:

    iso_model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = iso_model.fit_predict(X_anomaly)

    predicted_anomalies = (
        predictions == -1
    ).astype(int)

    result = evaluate_anomaly_method(
        f"Isolation Forest ({contamination})",
        predicted_anomalies,
        y_true.values
    )

    contamination_results.append(result)


contamination_table = pd.DataFrame(
    contamination_results
)

print("\nISOLATION FOREST SENSITIVITY RESULTS")
print(contamination_table.to_string(index=False))

contamination_table.to_csv(
    "reports/partC_isolation_sensitivity.csv",
    index=False
)


# Check order value skewness
order_value_skewness = orders["order_value_inr"].skew()

print("\nOrder value skewness:", order_value_skewness)
interactions = pd.read_csv("data/interactions.csv")

print("\nINTERACTIONS DATA")
print("Shape:", interactions.shape)
print("Columns:", interactions.columns.tolist())
print(interactions.head(10))


# ==========================================
# TASK 5: MATRIX SPARSITY
# ==========================================

interactions = pd.read_csv("data/interactions.csv")

total_users = interactions["user_id"].nunique()
total_restaurants = interactions["restaurant_id"].nunique()
total_ratings = len(interactions)

total_possible = total_users * total_restaurants

sparsity = 1 - (total_ratings / total_possible)

print("\nMATRIX SPARSITY")
print("Total users:", total_users)
print("Total restaurants:", total_restaurants)
print("Total ratings:", total_ratings)
print("Matrix sparsity:", round(sparsity * 100, 2), "%")


# ==========================================
# TASK 5: TRAIN-TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

interactions = pd.read_csv("data/interactions.csv")

train_ratings, test_ratings = train_test_split(
    interactions,
    test_size=0.20,
    random_state=42
)

print("\nRECOMMENDATION TRAIN-TEST SPLIT")
print("Total ratings:", len(interactions))
print("Training ratings:", len(train_ratings))
print("Testing ratings:", len(test_ratings))

print("\nTraining percentage:",
      round(len(train_ratings) / len(interactions) * 100, 2))

print("Testing percentage:",
      round(len(test_ratings) / len(interactions) * 100, 2))


# ==========================================
# TASK 5: USER-RESTAURANT MATRIX
# ==========================================

# Create training matrix
train_matrix = train_ratings.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating",
    aggfunc="mean"
)

# Calculate each user's average rating
user_means = train_matrix.mean(axis=1)

# Mean-centre ratings
centered_matrix = train_matrix.sub(
    user_means,
    axis=0
).fillna(0)

print("\nUSER-RESTAURANT MATRIX")
print("Matrix shape:", train_matrix.shape)
print("Mean-centred matrix shape:", centered_matrix.shape)

print("\nFirst 5 users:")
print(centered_matrix.head())


# ==========================================
# TASK 5: ITEM-ITEM COSINE SIMILARITY
# ==========================================

from sklearn.metrics.pairwise import cosine_similarity

# Calculate similarity between restaurants
item_similarity = cosine_similarity(
    centered_matrix.T
)

# Convert to DataFrame
similarity_df = pd.DataFrame(
    item_similarity,
    index=centered_matrix.columns,
    columns=centered_matrix.columns
)

print("\nITEM SIMILARITY MATRIX")
print("Shape:", similarity_df.shape)

print("\nFirst 5 restaurants:")
print(similarity_df.iloc[:5, :5])

# Save similarity matrix
similarity_df.to_csv(
    "reports/partC_item_similarity.csv"
)

print("\nRestaurant similarity calculated successfully!")

from sklearn.metrics import mean_squared_error

# Global average rating
global_mean = train_ratings["rating"].mean()


def predict_rating(user_id, restaurant_id):

    # If user has no training ratings
    if user_id not in train_matrix.index:
        return global_mean

    user_mean = user_means.loc[user_id]

    # Restaurants rated by this user in training data
    rated = train_matrix.loc[user_id].dropna()

    neighbours = []

    for neighbour_id, rating in rated.items():

        similarity = similarity_df.loc[restaurant_id, neighbour_id]

        if similarity > 0:
            neighbours.append(
                (neighbour_id, similarity, rating)
            )

    # Highest similarity first; smaller restaurant ID wins ties
    neighbours.sort(key=lambda x: (-x[1], x[0]))

    # Select top 10 neighbours
    neighbours = neighbours[:10]

    if len(neighbours) == 0:
        return user_mean

    numerator = sum(
        similarity * (rating - user_mean)
        for _, similarity, rating in neighbours
    )

    denominator = sum(
        abs(similarity)
        for _, similarity, _ in neighbours
    )

    return user_mean + numerator / denominator


# Baseline predictions
y_true = test_ratings["rating"].tolist()

baseline_predictions = [
    global_mean
    for _ in range(len(test_ratings))
]

# Item-based predictions
item_predictions = [
    predict_rating(row.user_id, row.restaurant_id)
    for row in test_ratings.itertuples()
]

baseline_rmse = mean_squared_error(
    y_true, baseline_predictions
) ** 0.5

item_rmse = mean_squared_error(
    y_true, item_predictions
) ** 0.5

print("\nRECOMMENDATION MODEL COMPARISON")
print("Global Mean RMSE:", round(baseline_rmse, 4))
print("Item-Based RMSE:", round(item_rmse, 4))

# ==========================================
# TOP 5 RESTAURANT RECOMMENDATIONS
# ==========================================

# Refit using ALL interactions
all_matrix = interactions.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

all_user_means = all_matrix.mean(axis=1)

all_centered = all_matrix.sub(
    all_user_means, axis=0
).fillna(0)

all_similarity_array = cosine_similarity(all_centered.T)

all_similarity_df = pd.DataFrame(
    all_similarity_array,
    index=all_centered.columns,
    columns=all_centered.columns
)

all_global_mean = interactions["rating"].mean()


def predict_full(user_id, restaurant_id):

    if user_id not in all_matrix.index:
        return all_global_mean

    user_mean = all_user_means.loc[user_id]
    rated = all_matrix.loc[user_id].dropna()

    neighbours = []

    for neighbour_id, rating in rated.items():

        similarity = all_similarity_df.loc[
            restaurant_id, neighbour_id
        ]

        if similarity > 0:
            neighbours.append(
                (neighbour_id, similarity, rating)
            )

    neighbours.sort(key=lambda x: (-x[1], x[0]))
    neighbours = neighbours[:10]

    if not neighbours:
        return user_mean

    numerator = sum(
        sim * (rating - user_mean)
        for _, sim, rating in neighbours
    )

    denominator = sum(
        abs(sim) for _, sim, _ in neighbours
    )

    return user_mean + numerator / denominator


# Generate recommendations
print("\nTOP 5 RESTAURANT RECOMMENDATIONS")

for user_id in [1, 2, 3]:

    already_rated = set(
        interactions.loc[
            interactions["user_id"] == user_id,
            "restaurant_id"
        ]
    )

    recommendations = []

    for restaurant_id in all_matrix.columns:

        if restaurant_id not in already_rated:

            predicted = predict_full(
                user_id, restaurant_id
            )

            recommendations.append(
                (restaurant_id, predicted)
            )

    recommendations.sort(
        key=lambda x: (-round(x[1], 6), x[0])
    )

    print(f"\nUser {user_id}:")

    for restaurant_id, predicted in recommendations[:5]:
        print(
            f"Restaurant {restaurant_id} "
            f"| Predicted rating: {predicted:.6f}"
        )
