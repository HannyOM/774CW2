"""Turn incident records into model input. Kept separate from training so the
API can import it without pulling in MLflow or the training code."""
import pandas as pd

UNKNOWN = "Unknown"


def select_features(X: pd.DataFrame, categorical: list[str], numeric: list[str]) -> pd.DataFrame:
    """Keep only the model's features, in a fixed order.

    This is the first step of every saved pipeline, so the deployed model accepts
    a raw incident record: extra fields (including leaking ones) are ignored, and
    a missing category becomes "Unknown", the same as in training.
    """
    out = pd.DataFrame(index=X.index)
    for col in categorical:
        out[col] = X[col].where(X[col].notna(), UNKNOWN).astype(str).to_numpy(dtype=object)
    for col in numeric:
        out[col] = X[col].astype(float)
    return out
