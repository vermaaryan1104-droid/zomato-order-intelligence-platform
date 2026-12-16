
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_output
from mlops.monitoring import monitor
from app.rag_support import (
    answer as rag_answer,
    retrieve_best_document,
    REFUSAL
)
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

ETA_VERSION = "eta-v1"
CANCEL_VERSION = "cancel-v1"


class PredictionRequest(BaseModel):
    order_id: int
    customer_id: int
    restaurant_id: int
    order_ts: datetime
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)
    delivery_time_min: float = Field(default=0, ge=0)
    cancelled: int = Field(default=0, ge=0, le=1)
    refund_issued: int = Field(default=0, ge=0, le=1)
    is_value_outlier: bool = False


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_model = joblib.load(
        MODEL_DIR / "eta_pipeline.joblib"
    )
    app.state.cancel_model = joblib.load(
        MODEL_DIR / "cancel_pipeline.joblib"
    )

    with open(MODEL_DIR / "cancel_threshold.json") as f:
        app.state.cancel_threshold = json.load(f)["threshold"]

    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    lifespan=lifespan
)


def request_frame(payload, endpoint):
    data = payload.model_dump()

    if endpoint == "eta":
        data.pop("delivery_time_min")
    return pd.DataFrame([data])


def write_prediction_log(
    endpoint, model_version, prediction, confidence, latency
):
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(latency, 3)
    }

    with open(
        log_dir / "predictions.jsonl", "a", encoding="utf-8"
    ) as f:
        f.write(json.dumps(record) + "\n")


@app.get("/")
def home():
    return {"message": "Welcome to Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/monitoring")
def monitoring_metrics():
    return monitor.snapshot()


@app.get("/info")
def info():
    return {
        "eta_model": ETA_VERSION,
        "cancel_model": CANCEL_VERSION,
        "eta_features": list(
            app.state.eta_model.feature_names_in_
        ),
        "cancel_features": list(
            app.state.cancel_model.feature_names_in_
        )
    }


@app.post("/predict/eta")
def predict_eta(payload: PredictionRequest):
    start = time.perf_counter()

    frame = request_frame(payload, "eta")
    prediction = float(app.state.eta_model.predict(frame)[0])

    latency = (time.perf_counter() - start) * 1000

    monitor.record_prediction(latency_ms=latency)

    write_prediction_log(
    "predict/eta", ETA_VERSION, prediction, 1.0, latency
    )

    return {
        "eta_minutes": prediction,
        "model_version": ETA_VERSION
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: PredictionRequest):
    start = time.perf_counter()

    frame = request_frame(payload, "cancel")
    probability = float(
        app.state.cancel_model.predict_proba(frame)[0, 1]
    )

    threshold = app.state.cancel_threshold
    flag = probability >= threshold

    latency = (time.perf_counter() - start) * 1000

    monitor.record_prediction(
        latency_ms=latency,
        cancel_flag=flag
    )

    write_prediction_log(
         "predict/cancel-risk",
          CANCEL_VERSION,
          probability,
         max(probability, 1 - probability),
         latency
    )

    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": CANCEL_VERSION
    }




@app.post("/support/ask")
def support_ask(payload: SupportRequest):
    question = payload.question

    # 1. Input guard
    input_result = check_input(question)

    if input_result["blocked"]:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_result,
                "retrieval": "blocked",
                "threshold_guard": "not_run",
                "output_guard": "applied"
            }
        }

    # 2. Retrieval and similarity threshold
    try:
        answer_text = rag_answer(question)
    except Exception:
        monitor.record_error()
        answer_text = REFUSAL
    refused = answer_text == REFUSAL

    # 3. Output guard
    safe_answer = sanitize_output(answer_text)

    # 4. Source document
    source_ids = []

    if not refused:
        best_id, _ = retrieve_best_document(question)
        source_ids = [best_id]

    return {
        "answer": safe_answer,
        "refused": refused,
        "sources": source_ids,
        "guardrail_decisions": {
            "input_guard": input_result,
            "retrieval": "completed" if not refused else "no_answer",
            "threshold_guard": "passed" if not refused else "refused",
            "output_guard": "applied"
        }
    }
