"""Load config/params.yaml and refuse any feature list that leaks the target."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def check_features(cfg: dict) -> None:
    f = cfg["features"]
    used = set(f["categorical"]) | set(f["numeric"])
    banned = set(f["leakage"]) | {cfg["data"]["id_col"], cfg["data"]["time_col"]}
    if used & banned:
        raise ValueError(f"Leaking or identifier columns used as features: {sorted(used & banned)}")


def load_config(path: Path = ROOT / "config" / "params.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    check_features(cfg)
    return cfg
