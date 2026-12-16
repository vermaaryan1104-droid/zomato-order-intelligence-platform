from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing",
]

PSI_EPSILON = 1e-4
PSI_THRESHOLD = 0.20
KS_THRESHOLD = 0.05


def calculate_psi(reference, current, bins=10):
    reference = pd.Series(reference).dropna().astype(float)
    current = pd.Series(current).dropna().astype(float)

    if reference.empty or current.empty:
        return np.nan, 0

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0, 1

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts = np.histogram(reference, bins=edges)[0]
    current_counts = np.histogram(current, bins=edges)[0]

    reference_pct = (
        reference_counts + PSI_EPSILON
    ) / (len(reference) + PSI_EPSILON * len(reference_counts))

    current_pct = (
        current_counts + PSI_EPSILON
    ) / (len(current) + PSI_EPSILON * len(current_counts))

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi), len(edges) - 1


def calculate_categorical_psi(reference, current, categories):
    reference = reference.fillna("missing").astype(str)
    current = current.fillna("missing").astype(str)

    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()

    ref_pct = np.array(
        [ref_counts.get(category, 0) for category in categories],
        dtype=float
    )
    cur_pct = np.array(
        [cur_counts.get(category, 0) for category in categories],
        dtype=float
    )

    ref_pct = (
        ref_pct + PSI_EPSILON
    ) / (len(reference) + PSI_EPSILON * len(categories))

    cur_pct = (
        cur_pct + PSI_EPSILON
    ) / (len(current) + PSI_EPSILON * len(categories))

    psi = np.sum(
        (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    )

    return float(psi)


def analyze_drift(reference, current, dataset_name):
    results = []

    for feature in NUMERIC_FEATURES:
        ref = reference[feature].dropna()
        cur = current[feature].dropna()

        psi, actual_bins = calculate_psi(ref, cur)
        ks_stat, ks_pvalue = ks_2samp(ref, cur)

        results.append({
            "feature": feature,
            "type": "numeric",
            "psi": psi,
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
            "bins": actual_bins,
            "drift_flag": bool(psi > PSI_THRESHOLD),
        })

    weather_psi = calculate_categorical_psi(
        reference["weather"],
        current["weather"],
        WEATHER_CATEGORIES
    )

    results.append({
        "feature": "weather",
        "type": "categorical",
        "psi": weather_psi,
        "ks_statistic": np.nan,
        "ks_pvalue": np.nan,
        "bins": len(WEATHER_CATEGORIES),
        "drift_flag": bool(weather_psi > PSI_THRESHOLD),
    })

    result_df = pd.DataFrame(results)
    result_df.insert(0, "comparison", dataset_name)

    def get_drift_status(psi):
       if psi < 0.10:
          return "No drift"
       elif psi <= 0.20:
            return "Monitor"
       else:
          return "Significant drift"

    result_df["drift_status"] = result_df["psi"].apply(get_drift_status)

    return result_df



def create_shifted_test(test):
    shifted = test.copy()

    # Increase distance by 4 km.
    shifted["distance_km"] = shifted["distance_km"] + 4

    # Make heavy_rain exactly 25% of all rows.
    rng = np.random.default_rng(42)
    target_heavy_rain = round(0.25 * len(shifted))
    existing_heavy_rain = shifted["weather"].eq("heavy_rain").sum()
    number_to_relabel = target_heavy_rain - existing_heavy_rain

    # Include all non-heavy-rain rows, including missing weather.
    eligible = shifted.index[
        shifted["weather"].ne("heavy_rain")
        | shifted["weather"].isna()
    ]

    selected = rng.choice(
        eligible.to_numpy(),
        size=number_to_relabel,
        replace=False
    )

    shifted.loc[selected, "weather"] = "heavy_rain"

    return shifted



def main():
    reference = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    shifted_test = create_shifted_test(test)

    normal_results = analyze_drift(
        reference, test, "train_vs_test"
    )

    shifted_results = analyze_drift(
        reference, shifted_test, "train_vs_shifted_test"
    )

    results = pd.concat(
        [normal_results, shifted_results],
        ignore_index=True
    )

    output_path = ROOT / "reports" / "partE_drift_results.csv"
    results.to_csv(output_path, index=False)

    print("\nDRIFT DETECTION RESULTS")
    print(results.to_string(index=False))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
