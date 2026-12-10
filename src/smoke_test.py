"""Smoke test a running API (local or on Azure). Exit code 0 = healthy.

Run:  python -m src.smoke_test https://<app>.azurecontainerapps.io
      python -m src.smoke_test http://127.0.0.1:8000
Uses only the standard library, so it runs anywhere (including CI after a deploy).
"""
import json
import sys
import time
import urllib.error
import urllib.request

EXAMPLE = {"category": "Category 55", "subcategory": "Subcategory 170", "u_symptom": "Symptom 72",
           "location": "Location 143", "impact": "2 - Medium", "urgency": "2 - Medium",
           "caller_id": "Caller 2403", "assignment_group": "Group 56", "assigned_to": None,
           "opened_by": "Opened by  8", "notify": "Do Not Notify", "u_priority_confirmation": "0",
           "opened_hour": 1, "opened_day_of_week": 0, "opened_weekend": 0}


def call(url: str, body: dict | None = None, timeout: float = 120) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}
    except (urllib.error.URLError, TimeoutError) as e:   # no answer yet, e.g. still starting from zero
        print(f"  no response from {url}: {e}")
        return 0, {}


def main(base: str) -> int:
    base = base.rstrip("/")
    failures = []

    # The app scales to zero, so the first call may wait for a container to start (cold start).
    start = time.perf_counter()
    for _ in range(5):
        status, health = call(f"{base}/health", timeout=60)
        if status == 200:
            break
    print(f"GET /health   {status}  {health}  ({time.perf_counter() - start:.1f}s)")
    if status != 200 or health.get("status") != "ok":
        failures.append("health")

    start = time.perf_counter()
    status, pred = call(f"{base}/predict", {"incidents": [EXAMPLE]})
    print(f"POST /predict {status}  {pred.get('predictions')}  {pred.get('model_version')}  "
          f"({(time.perf_counter() - start) * 1000:.0f} ms)")
    if status != 200 or not pred.get("predictions") or pred["predictions"][0]["predicted_hours"] < 0:
        failures.append("predict")

    status, _ = call(f"{base}/predict", {"incidents": [{**EXAMPLE, "resolved_at": "2016-03-01"}]})
    print(f"POST /predict with leaking field -> {status} (expect 422)")
    if status != 422:
        failures.append("leakage guard")

    print("SMOKE TEST PASSED" if not failures else f"SMOKE TEST FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
