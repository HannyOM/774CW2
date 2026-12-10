"""Split incidents in time order and record lineage.

Run:  python -m src.split
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config
from src.prepare import clean


def time_split(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Oldest to newest: train, val, test, new_1..new_n. df must be time-ordered."""
    s = cfg["split"]
    dev_end = int(len(df) * (1 - s["new_data_frac"]))
    train_end = int(dev_end * (1 - s["test_frac"]))
    fit_end = int(train_end * (1 - s["val_frac"]))

    parts = {
        "train": df.iloc[:fit_end],
        "val": df.iloc[fit_end:train_end],
        "test": df.iloc[train_end:dev_end],
    }
    n_new, k = len(df) - dev_end, s["new_data_batches"]
    edges = [dev_end + n_new * i // k for i in range(k + 1)]
    for i in range(k):
        parts[f"new_{i + 1}"] = df.iloc[edges[i]:edges[i + 1]]
    return parts


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    cfg = load_config()
    d = cfg["data"]
    raw, out = ROOT / d["raw_path"], ROOT / d["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)

    parts = time_split(clean(pd.read_csv(raw), cfg), cfg)

    manifest = {"source": {"file": d["raw_path"], "sha256": sha256(raw)}, "split": cfg["split"], "outputs": {}}
    for name, part in parts.items():
        path = out / f"{name}.csv"
        part.to_csv(path, index=False, lineterminator="\n")
        manifest["outputs"][name] = {
            "rows": len(part),
            "from": str(part[d["time_col"]].min()),
            "to": str(part[d["time_col"]].max()),
            "median_hours": round(float(part[d["target"]].median()), 2),
            "slow_share": round(float((part[d["target"]] > d["slow_threshold_hours"]).mean()), 3),
            "sha256": sha256(path),
        }
        m = manifest["outputs"][name]
        print(f"{name:6} {m['rows']:6} rows  {m['from'][:10]} to {m['to'][:10]}  "
              f"median {m['median_hours']:6.1f}h  slow {m['slow_share']:.0%}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
