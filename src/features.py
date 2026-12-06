
import numpy as np
import pandas as pd


def build_features(df, freq_counts):
    """
    Create ETA model features.

    freq_counts must be calculated once from the training data.
    """

    df = df.copy()

    # 1. Join restaurant information
    restaurants = pd.read_csv("data/restaurants.csv")

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # 2. Extract order hour
    df["order_ts"] = pd.to_datetime(
        df["order_ts"],
        errors="coerce"
    )

    df["hour"] = df["order_ts"].dt.hour

    # Peak hour: 19:00 to 21:00 inclusive
    df["peak_hour"] = df["hour"].between(19, 21).astype(int)

    # 3. Cyclical hour encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # 4. Restaurant frequency encoding
    df["restaurant_order_frequency"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )

    # 5. Interaction feature: distance × rain indicator
    weather_text = df["weather"].astype(str).str.lower().str.strip()

    df["rain_indicator"] = weather_text.isin(
        ["rain", "heavy_rain"]
    ).astype(int)

    df["distance_rain_interaction"] = (
        df["distance_km"] * df["rain_indicator"]
    )

    # 6. Binned distance feature
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"]
    )

    # Remove columns that must not be model features
    columns_to_drop = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "prep_time_min",
        "rider_load",
        "cancelled",
        "refund_issued",
        "delivery_time_min",
        "is_value_outlier"
    ]

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    return df


def create_leakage_register():
    """Document excluded and transformed columns."""

    leakage_data = [
        ["order_id", "Excluded", "Unique order identifier; not a predictive feature."],
        ["customer_id", "Excluded", "Customer identifier; excluded to avoid ID-based learning."],
        ["restaurant_id", "Transformed", "Replaced with training-set order frequency."],
        ["order_ts", "Transformed", "Used to extract hour, peak-hour and cyclical features."],
        ["prep_time_min", "Excluded", "Assumed unavailable when the customer first sees the ETA."],
        ["rider_load", "Excluded", "Assumed unavailable when the customer first sees the ETA."],
        ["delivery_time_min", "Excluded", "Target variable being predicted."],
        ["cancelled", "Excluded", "Future order outcome; would cause target leakage."],
        ["refund_issued", "Excluded", "Future refund outcome; would cause target leakage."],
        ["is_value_outlier", "Excluded", "Data-quality flag, not assumed available at serving time."]
    ]

    return pd.DataFrame(
        leakage_data,
        columns=["Column", "Decision", "Reason"]
    )
