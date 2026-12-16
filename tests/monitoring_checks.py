import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app
from mlops.monitoring import monitor


def make_json_safe(row):
    data = row.to_dict()

    for key, value in data.items():
        if pd.isna(value):
            continue
        if hasattr(value, "isoformat"):
            data[key] = value.isoformat()
        elif hasattr(value, "item"):
            data[key] = value.item()

    return data


def main():
    df = pd.read_csv(ROOT / "data/test.csv")

    # Use rows without missing request fields.
    valid_rows = df.dropna(
        subset=[
            "order_ts", "city", "items", "order_value_inr",
            "distance_km", "prep_time_min", "rider_load",
            "weather", "payment_mode", "promo_used"
        ]
    ).head(100).copy()

    assert len(valid_rows) == 100, "Need 100 valid test rows."

    print("Starting 200 simulated prediction requests...")

    with TestClient(app) as client:
        for _, row in valid_rows.iterrows():
            payload = make_json_safe(row)

            eta_response = client.post(
                "/predict/eta", json=payload
            )
            cancel_response = client.post(
                "/predict/cancel-risk", json=payload
            )

            assert eta_response.status_code == 200, eta_response.text
            assert cancel_response.status_code == 200, cancel_response.text

        response = client.get("/monitoring")
        assert response.status_code == 200

        metrics = response.json()

        print("\nMONITORING METRICS")
        print(metrics)

        assert metrics["total_predictions"] == 200
        assert metrics["total_errors"] == 0
        assert metrics["cancel_observations"] == 100
        assert metrics["latency_observations"] == 200

        print("\nPASS: 200 prediction requests recorded.")
        print("PASS: 100 cancellation flags recorded.")
        print("PASS: No prediction errors.")
        print("PASS: Latency percentiles calculated.")


if __name__ == "__main__":
    main()
