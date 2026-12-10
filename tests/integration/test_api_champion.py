"""Integration test: the real champion model served through the API on real
test incidents. Skipped when the model or data is absent (e.g. in CI)."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import joblib
from src.api import app
from src.config import ROOT, load_config

CFG = load_config()
MODEL = ROOT / "models" / "champion" / "model.joblib"
TEST = ROOT / CFG["data"]["processed_dir"] / "test.csv"
pytestmark = pytest.mark.skipif(not (MODEL.exists() and TEST.exists()), reason="needs trained champion and data")
FEATURES = CFG["features"]["categorical"] + CFG["features"]["numeric"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def rows():
    df = pd.read_csv(TEST).head(500)
    return df


def payload(df):
    clean = df[FEATURES].astype(object).where(df[FEATURES].notna(), None)
    return {"incidents": clean.to_dict(orient="records")}


def test_api_matches_the_model_called_directly(client, rows):
    api = [p["predicted_hours"] for p in client.post("/predict", json=payload(rows)).json()["predictions"]]
    direct = np.expm1(joblib.load(MODEL).predict(rows)).clip(min=0)
    np.testing.assert_allclose(api, direct, atol=0.01)


def test_api_flags_slow_incidents_as_well_as_the_gate_measured(client, rows):
    preds = client.post("/predict", json=payload(rows)).json()["predictions"]
    actual_slow = rows[CFG["data"]["target"]] > CFG["data"]["slow_threshold_hours"]
    caught = sum(p["slow"] for p, s in zip(preds, actual_slow) if s) / actual_slow.sum()
    assert caught > 0.5                       # the gate's recall floor


def test_full_dataset_row_is_rejected_because_it_contains_leaking_fields(client, rows):
    row = rows.head(1).astype(object).where(rows.head(1).notna(), None).to_dict(orient="records")
    assert client.post("/predict", json={"incidents": row}).status_code == 422
