"""Fast tests on made-up rows. They need no dataset, so they run on every push."""
import copy

import pandas as pd
import pytest

from src.config import check_features, load_config
from src.prepare import clean
from src.split import time_split


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def raw(cfg):
    n = 200
    opened = pd.date_range("2016-03-01", periods=n, freq="h")
    df = pd.DataFrame({c: ["A"] * n for c in cfg["features"]["categorical"]})
    for c in cfg["features"]["numeric"]:
        df[c] = 1
    df["number"] = [f"INC{i:04}" for i in range(n)]
    df["opened_at"] = opened.astype(str)
    df["resolved_at"] = (opened + pd.Timedelta(hours=5)).astype(str)
    df["resolution_hours"] = 5.0
    return df


@pytest.mark.parametrize("col", ["resolved_at", "closed_at", "log_resolution_hours", "number"])
def test_leaking_feature_is_rejected(cfg, col):
    bad = copy.deepcopy(cfg)
    bad["features"]["numeric"].append(col)
    with pytest.raises(ValueError, match=col):
        check_features(bad)


def test_rows_without_usable_target_are_dropped(raw, cfg):
    raw.loc[0, "resolution_hours"] = None
    raw.loc[1, "resolution_hours"] = 0
    assert len(clean(raw, cfg)) == len(raw) - 2


def test_missing_markers_become_unknown(raw, cfg):
    raw.loc[0, "assigned_to"] = None
    raw.loc[1, "assigned_to"] = "?"
    assert clean(raw, cfg)["assigned_to"].tolist()[:3] == ["Unknown", "Unknown", "A"]


def test_duplicate_incident_is_rejected(raw, cfg):
    raw.loc[1, "number"] = raw.loc[0, "number"]
    with pytest.raises(ValueError, match="Duplicate"):
        clean(raw, cfg)


def test_missing_column_is_rejected(raw, cfg):
    with pytest.raises(ValueError, match="category"):
        clean(raw.drop(columns="category"), cfg)


def test_split_is_ordered_complete_and_disjoint(raw, cfg):
    shuffled = raw.sample(frac=1, random_state=0)
    parts = list(time_split(clean(shuffled, cfg), cfg).values())
    for earlier, later in zip(parts, parts[1:]):
        assert earlier["opened_at"].max() <= later["opened_at"].min()
    ids = pd.concat(parts)["number"]
    assert len(ids) == len(raw) and ids.is_unique
