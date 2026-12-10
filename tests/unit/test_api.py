"""API tests with a small model trained inside the test, so they run in CI
without the dataset or the real champion model."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import joblib
from src.api import MAX_BATCH, Incident, app
from src.config import load_config
from src.train import fit

CFG = load_config()


def incident(**overrides) -> dict:
    base = {c: "x" for c in CFG["features"]["categorical"]}
    base.update(category="A", opened_hour=9, opened_day_of_week=1, opened_weekend=0)
    return {**base, **overrides}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A Ridge model where category A takes about 2 hours and B about 100."""
    rows = [incident(category="A" if i % 2 == 0 else "B") for i in range(60)]
    df = pd.DataFrame(rows)
    df["resolution_hours"] = np.where(df["category"] == "A", 2.0, 100.0)
    params = {**CFG["train"]["models"]["ridge"], "min_category_count": 1}
    joblib.dump(fit("ridge", params, CFG, df, df), tmp_path / "model.joblib")
    (tmp_path / "metrics.json").write_text(json.dumps({
        "model": "test-model", "registered_version": 7, "run_id": "abc", "trained_at": "now",
        "train_rows": 60, "params": params, "metrics": {"f1_slow": 1.0}}))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with TestClient(app) as c:          # "with" runs start-up, which loads the model
        yield c


def test_schema_matches_the_configured_features():
    """If params.yaml gains or loses a feature, the API must be updated too."""
    expected = set(CFG["features"]["categorical"]) | set(CFG["features"]["numeric"])
    assert set(Incident.model_fields) == expected


def test_health_reports_model_version(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "test-model v7"}


def test_model_info_shows_metrics(client):
    assert client.get("/model").json()["test_metrics"] == {"f1_slow": 1.0}


def test_predict_returns_hours_and_slow_flag_in_order(client):
    r = client.post("/predict", json={"incidents": [incident(category="A"), incident(category="B")]})
    assert r.status_code == 200
    fast, slow = r.json()["predictions"]
    assert fast["predicted_hours"] < 24 < slow["predicted_hours"]
    assert (fast["slow"], slow["slow"]) == (False, True)
    assert r.json()["model_version"] == "test-model v7"


def test_numeric_category_is_accepted_as_text(client):
    """Found by the integration test: u_priority_confirmation arrives as 0/1."""
    r = client.post("/predict", json={"incidents": [incident(u_priority_confirmation=0)]})
    assert r.status_code == 200


def test_missing_and_unseen_categories_still_predict(client):
    r = client.post("/predict", json={"incidents": [incident(assigned_to=None, location="never seen")]})
    assert r.status_code == 200 and r.json()["predictions"][0]["predicted_hours"] >= 0


@pytest.mark.parametrize("bad", [
    {"resolved_at": "2016-03-01 10:00"},     # leaking field
    {"resolution_hours": 5},                 # the answer itself
    {"opened_hour": 24},                     # out of range
    {"opened_weekend": 2},
])
def test_invalid_incident_is_rejected(client, bad):
    assert client.post("/predict", json={"incidents": [incident(**bad)]}).status_code == 422


def test_missing_required_field_is_rejected(client):
    row = incident()
    del row["opened_hour"]
    assert client.post("/predict", json={"incidents": [row]}).status_code == 422


@pytest.mark.parametrize("n", [0, MAX_BATCH + 1])
def test_batch_size_is_limited(client, n):
    assert client.post("/predict", json={"incidents": [incident()] * n}).status_code == 422
