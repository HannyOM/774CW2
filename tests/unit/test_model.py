"""Fast tests for metrics, the quality gate and the training pipeline. No dataset needed."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import evaluate
from src.features import select_features
from src.gate import check_gate
from src.train import build, fit

GATE = {"min": {"r2_log": 0.0, "recall_slow": 0.5, "f1_slow": 0.5},
        "max_drop": {"r2_log": 0.02, "recall_slow": 0.03, "f1_slow": 0.02}}
GOOD = {"r2_log": 0.30, "recall_slow": 0.80, "f1_slow": 0.70}


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def incidents(cfg):
    """Made-up incidents where category A takes 2 hours and category B takes 100."""
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({c: ["x"] * n for c in cfg["features"]["categorical"]})
    df["category"] = np.where(np.arange(n) % 2 == 0, "A", "B")
    for c in cfg["features"]["numeric"]:
        df[c] = rng.integers(0, 5, n)
    df["resolution_hours"] = np.where(df["category"] == "A", 2.0, 100.0) * rng.uniform(0.8, 1.2, n)
    df["resolved_at"] = "2016-03-01"            # a leaking column the model must ignore
    return df


# --- metrics ---------------------------------------------------------------

def test_perfect_predictions_score_perfectly():
    hours = np.array([1.0, 10.0, 30.0, 200.0])
    m = evaluate(hours, np.log1p(hours), slow_threshold_hours=24)
    assert m["r2_log"] == pytest.approx(1.0)
    assert m["mae_hours"] == pytest.approx(0.0)
    assert m["recall_slow"] == m["f1_slow"] == 1.0


def test_model_that_never_predicts_slow_has_zero_recall():
    hours = np.array([1.0, 10.0, 30.0, 200.0])
    m = evaluate(hours, np.log1p([5.0] * 4), slow_threshold_hours=24)
    assert m["recall_slow"] == 0.0 and m["f1_slow"] == 0.0


# --- quality gate ----------------------------------------------------------

def test_first_model_only_needs_the_floors():
    assert check_gate(GOOD, None, GATE) == (True, [])


def test_model_below_floor_is_blocked():
    passed, reasons = check_gate({**GOOD, "recall_slow": 0.01}, None, GATE)
    assert not passed and "recall_slow" in reasons[0]


def test_good_r2_does_not_hide_collapsed_recall():
    """The retraining trial: R² holds up but slow incidents are missed."""
    challenger = {"r2_log": 0.35, "recall_slow": 0.55, "f1_slow": 0.66}
    passed, reasons = check_gate(challenger, GOOD, GATE)
    assert not passed
    assert any("recall_slow" in r for r in reasons)


def test_small_drop_within_tolerance_passes():
    challenger = {"r2_log": 0.29, "recall_slow": 0.78, "f1_slow": 0.69}
    assert check_gate(challenger, GOOD, GATE)[0]


# --- features and training -------------------------------------------------

def test_features_ignore_extra_columns_and_fill_missing(incidents, cfg):
    incidents.loc[0, "assigned_to"] = None
    x = select_features(incidents, cfg["features"]["categorical"], cfg["features"]["numeric"])
    assert list(x.columns) == cfg["features"]["categorical"] + cfg["features"]["numeric"]
    assert "resolved_at" not in x.columns
    assert x.loc[0, "assigned_to"] == "Unknown"


@pytest.mark.parametrize("kind", ["ridge", "catboost"])
def test_pipeline_learns_a_simple_pattern(incidents, cfg, kind):
    params = {**cfg["train"]["models"][kind], "iterations": 50, "min_category_count": 1}
    pipe = fit(kind, params, cfg, incidents, incidents)
    pred_hours = np.expm1(pipe.predict(incidents.head(2)))     # rows are A then B
    assert pred_hours[0] < 24 < pred_hours[1]


def test_unknown_model_kind_is_rejected(cfg):
    with pytest.raises(ValueError, match="Unknown model kind"):
        build("xgboost", {}, cfg)
