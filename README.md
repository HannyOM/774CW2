# Incident resolution-time MLOps (COM774)

Predicts how long an IT incident will take to resolve, using only what is known when it is opened.
An end-to-end MLOps pipeline on Microsoft Azure: versioned data, training and experiment tracking
in Azure Machine Learning (MLflow), a multi-metric quality gate, and a tested, autoscaled API on
Azure Container Apps.

**Live API:** https://ca-incident-api.mangowave-5638650b.swedencentral.azurecontainerapps.io/docs
(scales to zero, so the first request may take a few seconds)

## How it works
```
Blob Storage (versioned) ─► Azure ML data asset ─► training job (cpu-cluster, 0–1 nodes)
   ─► MLflow tracking ─► quality gate (challenger vs champion) ─► model registry
   ─► Docker image in Azure Container Registry ─► Container Apps (canary → promote, 0–3 replicas)
GitHub Actions: 39 tests on every push, dataset downloaded from Blob and SHA-256 checked
```

| Folder | Contents |
|---|---|
| `src/` | `prepare`, `split` (time-ordered split and SHA-256 lineage), `features`, `train` (Ridge / CatBoost / tuned CatBoost, MLflow), `evaluate`, `gate`, `api` (FastAPI), `smoke_test` |
| `config/params.yaml` | All settings: features, leakage list, split, models, gate thresholds |
| `tests/` | Unit, API and integration tests, plus checks on the real dataset |
| `azureml/` | Azure ML datastore, data asset, compute, environment and training job definitions |
| `infra/` | `setup_azure.ps1`, `setup_azureml.ps1` (infrastructure) and `deploy.ps1` (canary, promote, rollback), `pipeline.ps1` (train, gate, register, release) |
| `loadtest/` | Locust load test and results (Azure vs local, 10/50/100 users) |
| `docs/data_card.md` | Dataset source, decisions, privacy and limits |

## Run locally
Python 3.12 or later.
```
python -m venv .venv
.venv\Scripts\activate                        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.split                           # needs data/raw/prepared_dataset.csv
python -m src.train --model catboost_tuned    # trains, logs to MLflow (mlflow.db), applies the gate
pytest -v                                     # 39 tests
uvicorn src.api:app --port 8000               # API docs at http://127.0.0.1:8000/docs
```
Exit code 2 from `src.train` means the quality gate blocked the model.

## Run on Azure
```
.\infra\setup_azure.ps1                       # storage, registry, Container Apps environment
.\infra\setup_azureml.ps1                     # Azure ML workspace, data asset, compute, environment
az ml job create -f azureml/train-job.yml --stream   # train in Azure ML
.\infra\deploy.ps1 -Version 3 -Stage canary   # then -Stage promote, or -Stage rollback
python -m src.smoke_test <api-url>
```
Or the whole loop in one command: train on Azure ML, stop if the gate blocks the model,
otherwise register it, release it as a canary (stop if the smoke test fails) and optionally promote:
```
.\infra\pipeline.ps1 -Version 4 -Promote     # -Model ridge shows the gate blocking a weaker model
```
Load test: `pip install -r loadtest/requirements.txt`, then `bash loadtest/run_azure.sh`.

## Results (held-out test set)
| Model | R² (log hours) | Recall (slow, >24 h) | F1 (slow) | Gate |
|---|---|---|---|---|
| Ridge | 0.139 | 0.759 | 0.637 | passed (first model) |
| CatBoost | 0.266 | 0.791 | 0.683 | passed |
| CatBoost, tuned (laptop and Azure ML, identical) | 0.290 | 0.799 | 0.693 | passed, in service |
| Naive retrain on recent labelled data | 0.326 | 0.538 | 0.595 | **blocked** |

Load test on Azure: 10,224 requests, 0 failures; 71.7 requests/s at 100 users (median 64 ms,
p95 150 ms); autoscaled from 1 to 3 replicas.

## Data
Cleaned output of Coursework 1 from the UCI *Incident management process enriched event log*
(Amaral, Fantinato and Peres, 2018). The dataset is not committed; it is stored in Azure Blob
Storage and registered as the Azure ML data asset `incident-dataset:1`. See `docs/data_card.md`.
