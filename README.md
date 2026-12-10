# Incident resolution-time MLOps (COM774)

Predicts how long an IT incident will take to resolve, using only what is known when it is opened.

## Run it
Python 3.11 or later (CI uses 3.12).

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.split              # clean, split, write lineage manifest
python -m src.train --model catboost_tuned   # train, log to MLflow, quality gate
pytest -v                        # 39 tests
uvicorn src.api:app --port 8000  # API; docs at http://127.0.0.1:8000/docs
```

The dataset goes in `data/raw/prepared_dataset.csv`. `data/` is not committed to Git, so the 4 dataset tests are skipped in GitHub Actions until the pipeline can download the file from Azure Blob Storage (Step 4).
