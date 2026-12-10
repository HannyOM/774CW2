"""Load test: service-desk users submitting newly opened incidents.

Payloads are real incidents from data/processed/new_1.csv (after the training
period, so they look like production traffic).

Install:  pip install -r loadtest/requirements.txt
Run (headless, results saved as CSV):
  locust -f loadtest/locustfile.py --host <url> --headless -u 50 -r 10 -t 90s --csv loadtest/results/u50
"""
import random

import pandas as pd
from locust import HttpUser, between, task

from src.config import ROOT, load_config

CFG = load_config()
FEATURES = CFG["features"]["categorical"] + CFG["features"]["numeric"]
_rows = pd.read_csv(ROOT / CFG["data"]["processed_dir"] / "new_1.csv")[FEATURES]
INCIDENTS = _rows.astype(object).where(_rows.notna(), None).to_dict(orient="records")


class ServiceDeskUser(HttpUser):
    # Think time between actions, like a person triaging tickets.
    wait_time = between(0.5, 2)

    def _predict(self, n: int, name: str):
        body = {"incidents": random.sample(INCIDENTS, n)}
        with self.client.post("/predict", json=body, name=name, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
            elif len(r.json().get("predictions", [])) != n:
                r.failure("wrong number of predictions")

    @task(10)
    def predict_one(self):
        """Most traffic: one incident scored as it is opened."""
        self._predict(1, "/predict (1 incident)")

    @task(1)
    def predict_batch(self):
        """Occasional bulk re-scoring of a queue."""
        self._predict(50, "/predict (50 incidents)")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
