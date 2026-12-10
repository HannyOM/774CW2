"""Metrics for the regression target and the derived "slow incident" flag."""
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             median_absolute_error, precision_score, r2_score, recall_score)


def evaluate(y_hours, pred_log, slow_threshold_hours: float) -> dict[str, float]:
    """Score log-scale predictions against true resolution hours.

    The model predicts log1p(hours) because the target is heavily skewed, so R² is
    reported on the log scale (what the model optimises) and in hours (what a
    service desk sees). Slow = over the threshold, giving recall/precision/F1.
    """
    y_hours = np.asarray(y_hours, dtype=float)
    pred_log = np.asarray(pred_log, dtype=float)
    y_log = np.log1p(y_hours)
    pred_hours = np.expm1(pred_log).clip(min=0)

    slow_true = y_hours > slow_threshold_hours
    slow_pred = pred_hours > slow_threshold_hours

    return {
        "r2_log": r2_score(y_log, pred_log),
        "rmse_log": float(np.sqrt(mean_squared_error(y_log, pred_log))),
        "r2_hours": r2_score(y_hours, pred_hours),
        "mae_hours": mean_absolute_error(y_hours, pred_hours),
        "median_ae_hours": median_absolute_error(y_hours, pred_hours),
        "recall_slow": recall_score(slow_true, slow_pred, zero_division=0),
        "precision_slow": precision_score(slow_true, slow_pred, zero_division=0),
        "f1_slow": f1_score(slow_true, slow_pred, zero_division=0),
        "accuracy_slow": accuracy_score(slow_true, slow_pred),
    }
