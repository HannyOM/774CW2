"""Train one model, log it to MLflow, and promote it if it passes the quality gate.

Run (in this order, to tell the iteration story):
  python -m src.train --model ridge            # baseline
  python -m src.train --model catboost         # handles high-cardinality categories natively
  python -m src.train --model catboost_tuned   # small grid search on the validation set
  python -m src.train --model catboost --last-n 6000 --known-labels-only
      # naive retraining on recent, already-resolved incidents: the gate should block it

Exit code 0 means promoted, 2 means blocked by the gate (lets CI stop a bad model).
"""
import argparse
import itertools
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import ROOT, load_config
from src.evaluate import evaluate
from src.features import select_features
from src.gate import check_gate

CHAMPION_DIR = ROOT / "models" / "champion"


def build(kind: str, params: dict, cfg: dict) -> Pipeline:
    """A pipeline from raw incident records to a log1p(hours) prediction."""
    cat, num = cfg["features"]["categorical"], cfg["features"]["numeric"]
    select = FunctionTransformer(select_features, kw_args={"categorical": cat, "numeric": num})

    if kind == "ridge":
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=params["min_category_count"]), cat),
            ("num", StandardScaler(), num),
        ])
        return Pipeline([("select", select), ("prep", prep), ("model", Ridge(alpha=params["alpha"]))])

    if kind == "catboost":
        model = CatBoostRegressor(
            iterations=params["iterations"], learning_rate=params["learning_rate"],
            depth=params["depth"], l2_leaf_reg=params["l2_leaf_reg"], loss_function="RMSE",
            cat_features=cat, random_seed=cfg["train"]["seed"], verbose=0, allow_writing_files=False,
        )
        return Pipeline([("select", select), ("model", model)])

    raise ValueError(f"Unknown model kind: {kind}")


def fit(kind: str, params: dict, cfg: dict, train: pd.DataFrame, val: pd.DataFrame) -> Pipeline:
    target = cfg["data"]["target"]
    pipe = build(kind, params, cfg)
    y = np.log1p(train[target])
    if kind == "catboost":
        # Stop adding trees once validation error stops improving (guards against overfitting).
        f = cfg["features"]
        x_val = select_features(val, f["categorical"], f["numeric"])
        pipe.fit(train, y, model__eval_set=(x_val, np.log1p(val[target])),
                 model__early_stopping_rounds=params["early_stopping_rounds"])
    else:
        pipe.fit(train, y)
    return pipe


def train_model(name: str, cfg: dict, train: pd.DataFrame, val: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Train a named model from params.yaml. A model with a grid tries every
    combination and keeps the one with the lowest validation RMSE."""
    specs = cfg["train"]["models"]
    spec = specs[name]
    if "grid" not in spec:
        return fit(name, spec, cfg, train, val), spec

    kind, grid = spec["base"], spec["grid"]
    best = None
    for combo in itertools.product(*grid.values()):
        params = {**specs[kind], **dict(zip(grid, combo))}
        pipe = fit(kind, params, cfg, train, val)
        score = evaluate(val[cfg["data"]["target"]], pipe.predict(val), cfg["data"]["slow_threshold_hours"])
        trial = ",".join(f"{k}={v}" for k, v in zip(grid, combo))
        with mlflow.start_run(run_name=trial, nested=True):     # each trial visible in the MLflow UI
            mlflow.log_params(params)
            mlflow.log_metrics({f"val_{k}": v for k, v in score.items()})
        print(f"  {trial:22} val RMSE(log) {score['rmse_log']:.4f}")
        if best is None or score["rmse_log"] < best[0]:
            best = (score["rmse_log"], pipe, params)
    return best[1], best[2]


def tracking_uri(cfg: dict) -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    if uri.startswith("sqlite:///") and not os.path.isabs(uri[len("sqlite:///"):]):
        uri = "sqlite:///" + (ROOT / uri[len("sqlite:///"):]).as_posix()   # same DB whatever the cwd
    return uri


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["ridge", "catboost", "catboost_tuned"])
    ap.add_argument("--last-n", type=int, help="train on only the most recent N training rows")
    ap.add_argument("--known-labels-only", action="store_true",
                    help="simulate live retraining: drop incidents not yet resolved when the training window "
                         "ends, because their resolution time would not be known yet")
    ap.add_argument("--champion-metrics", default=str(CHAMPION_DIR / "metrics.json"),
                    help="metrics.json of the model in service (the gate compares against it)")
    ap.add_argument("--output-dir", default=str(CHAMPION_DIR),
                    help="where a promoted model is written (an Azure ML job output in the cloud)")
    args = ap.parse_args(argv)
    in_azureml = "AZUREML_RUN_ID" in os.environ    # Azure ML sets the experiment, run and tracking URI

    cfg = load_config()
    d = cfg["data"]
    processed = ROOT / d["processed_dir"]
    train, val, test = (pd.read_csv(processed / f"{s}.csv") for s in ("train", "val", "test"))
    if args.last_n:
        train = train.tail(args.last_n)
    if args.known_labels_only:
        cutoff = pd.to_datetime(train[d["time_col"]]).max()
        train = train[pd.to_datetime(train["resolved_at"]) <= cutoff]   # slow incidents are the ones dropped
    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))

    run_name = (args.model + (f"-last{args.last_n}" if args.last_n else "")
                + ("-knownlabels" if args.known_labels_only else ""))
    if not in_azureml:
        mlflow.set_tracking_uri(tracking_uri(cfg))
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        mlflow.set_experiment_tag("mlflow.experimentKind", "custom_model_development")  # UI opens on runs

    # In an Azure ML job this attaches to the job's own run (named in the job YAML).
    with mlflow.start_run(**({} if in_azureml else {"run_name": run_name})) as run:
        # Lineage: which exact data this model was trained on.
        mlflow.set_tags({
            "model_type": args.model,
            "data.source_sha256": manifest["source"]["sha256"],
            "data.train_sha256": manifest["outputs"]["train"]["sha256"],
        })
        mlflow.log_params({"train_rows": len(train), "train_from": train[d["time_col"]].min(),
                           "train_to": train[d["time_col"]].max(), "last_n": args.last_n or "all",
                           "known_labels_only": args.known_labels_only,
                           "train_slow_share": round(float((train[d["target"]] > d["slow_threshold_hours"]).mean()), 3)})

        start = time.perf_counter()
        pipe, params = train_model(args.model, cfg, train, val)
        mlflow.log_params({f"model.{k}": v for k, v in params.items()})
        mlflow.log_metric("train_seconds", time.perf_counter() - start)

        results = {}
        for split, df in (("val", val), ("test", test)):
            results[split] = evaluate(df[d["target"]], pipe.predict(df), d["slow_threshold_hours"])
            mlflow.log_metrics({f"{split}_{k}": v for k, v in results[split].items()})

        model = pipe.named_steps["model"]
        if isinstance(model, CatBoostRegressor):
            features = cfg["features"]["categorical"] + cfg["features"]["numeric"]
            importance = dict(zip(features, map(float, model.get_feature_importance())))
            mlflow.log_dict(dict(sorted(importance.items(), key=lambda kv: -kv[1])), "feature_importance.json")
            mlflow.log_metric("best_iteration", model.get_best_iteration())

        # MLflow saves with skops, which only loads code on an explicit allow-list (safer than pickle).
        trusted = ["src.features.select_features"]
        if isinstance(model, CatBoostRegressor):
            trusted.append("catboost.core.CatBoostRegressor")
        example = select_features(test.head(3), cfg["features"]["categorical"], cfg["features"]["numeric"])
        name = cfg["mlflow"]["registered_model"]
        if in_azureml:
            # Azure ML's MLflow server lacks MLflow 3's "logged models" API, so save the model
            # in MLflow format, upload it as a run artifact and register it from there.
            with tempfile.TemporaryDirectory() as tmp:
                mlflow.sklearn.save_model(pipe, f"{tmp}/model", input_example=example, skops_trusted_types=trusted)
                mlflow.log_artifacts(f"{tmp}/model", "model")
            try:
                version = mlflow.register_model(f"runs:/{run.info.run_id}/model", name).version
            except Exception as e:  # registered afterwards from the job output with `az ml model create`
                print(f"Model not registered from inside the job ({type(e).__name__}); artifact is at runs:/.../model")
                version = None
        else:
            version = mlflow.sklearn.log_model(pipe, name="model", registered_model_name=name, input_example=example,
                                               skops_trusted_types=trusted).registered_model_version

        # Quality gate: challenger (this run) against the current champion, on the test set.
        champion_in = Path(args.champion_metrics)
        champion = json.loads(champion_in.read_text(encoding="utf-8")) if champion_in.is_file() else None
        passed, reasons = check_gate(results["test"], champion and champion["metrics"], cfg["gate"])
        mlflow.set_tag("gate", "passed" if passed else "failed")
        mlflow.set_tag("gate.champion", champion["model"] + f" v{champion['registered_version']}" if champion else "none")
        mlflow.log_text("\n".join(reasons) or "passed", "gate.txt")

        if passed:
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, out / "model.joblib")
            (out / "metrics.json").write_text(json.dumps({
                "model": run_name, "run_id": run.info.run_id,
                "registered_version": version,
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "train_rows": len(train), "params": params, "metrics": results["test"],
            }, indent=2, default=str), encoding="utf-8")
            client = mlflow.MlflowClient()
            try:
                if version is None:
                    raise LookupError("not registered")
                client.set_registered_model_alias(name, "champion", version)
            except Exception:   # Azure ML's registry has no aliases: mark the version with a tag instead
                if version is not None:
                    client.set_model_version_tag(name, version, "champion", "true")

    print(f"\n{run_name}: trained on {len(train)} rows (registered version {version})")
    print(f"{'':6}{'R2 log':>8}{'R2 hrs':>8}{'MAE h':>8}{'recall':>8}{'prec':>8}{'F1':>8}")
    for split, m in results.items():
        print(f"{split:6}{m['r2_log']:8.3f}{m['r2_hours']:8.3f}{m['mae_hours']:8.1f}"
              f"{m['recall_slow']:8.3f}{m['precision_slow']:8.3f}{m['f1_slow']:8.3f}")
    if champion:
        print(f"Champion before this run: {champion['model']}")
    print("GATE PASSED: promoted to champion" if passed else "GATE FAILED, not promoted:\n  " + "\n  ".join(reasons))
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
