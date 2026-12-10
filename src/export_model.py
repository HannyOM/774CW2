"""Export a registered model version from MLflow into a folder the API can serve.

Run:  python -m src.export_model --version 2 --out models/v2
The folder gets model.joblib and metrics.json, the same layout as models/champion.
"""
import argparse
import json
from datetime import datetime, timezone

import joblib
import mlflow

from src.config import ROOT, load_config
from src.train import tracking_uri


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="registered model version, e.g. 2")
    ap.add_argument("--out", required=True, help="output folder, e.g. models/v2")
    args = ap.parse_args(argv)

    cfg = load_config()
    mlflow.set_tracking_uri(tracking_uri(cfg))
    name = cfg["mlflow"]["registered_model"]
    client = mlflow.MlflowClient()
    mv = client.get_model_version(name, args.version)
    run = client.get_run(mv.run_id)

    pipe = mlflow.sklearn.load_model(f"models:/{name}/{args.version}")   # trusted types were saved with it
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out / "model.joblib")
    metrics = {k[len("test_"):]: v for k, v in run.data.metrics.items() if k.startswith("test_")}
    params = {k[len("model."):]: v for k, v in run.data.params.items() if k.startswith("model.")}
    (out / "metrics.json").write_text(json.dumps({
        "model": run.info.run_name, "run_id": mv.run_id, "registered_version": int(args.version),
        "trained_at": datetime.fromtimestamp(run.info.start_time / 1000, timezone.utc).isoformat(timespec="seconds"),
"train_rows": int(run.data.params["train_rows"]),
        "params": params, "metrics": metrics}, indent=2), encoding="utf-8")
    print(f"Exported {name} v{args.version} ({run.info.run_name}) to {out}")


if __name__ == "__main__":
    main()
