"""Prediction API for incident resolution time.

Run locally:  uvicorn src.api:app --port 8000      (interactive docs at /docs)
The model is the quality-gated champion in MODEL_DIR (default models/champion).
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.config import ROOT, load_config

MAX_BATCH = 1000
state: dict = {}


class Incident(BaseModel):
    """What is known when an incident is opened. Anything else is rejected, so
    leaking fields such as resolved_at can never reach the model."""
    # coerce_numbers_to_str: categories such as u_priority_confirmation arrive as 0/1,
    # but training treats every categorical value as text, so the API does the same.
    model_config = ConfigDict(extra="forbid", coerce_numbers_to_str=True, json_schema_extra={"examples": [{
        "category": "Category 55", "subcategory": "Subcategory 170", "u_symptom": "Symptom 72",
        "location": "Location 143", "impact": "2 - Medium", "urgency": "2 - Medium",
        "caller_id": "Caller 2403", "assignment_group": "Group 56", "assigned_to": None,
        "opened_by": "Opened by  8", "notify": "Do Not Notify", "u_priority_confirmation": "0",
        "opened_hour": 1, "opened_day_of_week": 0, "opened_weekend": 0}]})

    # Categorical: any value is allowed; missing or unseen values are handled by the model.
    category: str | None = None
    subcategory: str | None = None
    u_symptom: str | None = None
    location: str | None = None
    impact: str | None = None
    urgency: str | None = None
    caller_id: str | None = None
    assignment_group: str | None = None
    assigned_to: str | None = None
    opened_by: str | None = None
    notify: str | None = None
    u_priority_confirmation: str | None = None
    # Numeric: derived from the opening time.
    opened_hour: int = Field(ge=0, le=23)
    opened_day_of_week: int = Field(ge=0, le=6, description="0 = Monday")
    opened_weekend: int = Field(ge=0, le=1)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    incidents: list[Incident] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    predicted_hours: float
    slow: bool = Field(description="predicted to take longer than the slow threshold")


class PredictResponse(BaseModel):
    model_version: str
    slow_threshold_hours: float
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at start-up, not per request. A missing model stops
    the container from starting, so a broken image never receives traffic."""
    model_dir = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "champion"))
    state["pipe"] = joblib.load(model_dir / "model.joblib")
    state["meta"] = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    state["threshold"] = load_config()["data"]["slow_threshold_hours"]
    state["version"] = f"{state['meta']['model']} v{state['meta']['registered_version']}"
    yield
    state.clear()


app = FastAPI(title="Incident resolution-time API", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Used by Azure Container Apps to check the container is ready."""
    return {"status": "ok", "model_version": state["version"]}


@app.get("/model")
def model_info() -> dict:
    """Which model is serving, and how it scored on the held-out test set."""
    m = state["meta"]
    return {"model_version": state["version"], "mlflow_run_id": m["run_id"], "trained_at": m["trained_at"],
            "train_rows": m["train_rows"], "params": m["params"], "test_metrics": m["metrics"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Predict resolution hours for 1 to 1,000 newly opened incidents."""
    df = pd.DataFrame([i.model_dump() for i in req.incidents])
    hours = np.expm1(state["pipe"].predict(df)).clip(min=0)
    return PredictResponse(
        model_version=state["version"], slow_threshold_hours=state["threshold"],
        predictions=[Prediction(predicted_hours=round(float(h), 2), slow=bool(h > state["threshold"]))
                     for h in hours])
