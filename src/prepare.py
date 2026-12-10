"""Validate and clean the Coursework 1 dataset."""
import pandas as pd

UNKNOWN = "Unknown"


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a typed, time-ordered copy. Raises ValueError on bad data."""
    d, f = cfg["data"], cfg["features"]
    needed = {d["id_col"], d["time_col"], "resolved_at", d["target"], *f["categorical"], *f["numeric"]}
    if missing := needed - set(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[d["id_col"]].duplicated().any():
        raise ValueError("Duplicate incident IDs")

    df = df.copy()
    for col in (d["time_col"], "resolved_at"):
        df[col] = pd.to_datetime(df[col])

    # No usable label: cannot train on or score these rows.
    df = df[df[d["target"]] > 0]

    # A missing value carries meaning here (e.g. not yet assigned), so keep it
    # as its own category instead of guessing a replacement.
    for col in f["categorical"]:
        df[col] = df[col].astype("object").where(df[col].notna(), UNKNOWN).astype(str).replace("?", UNKNOWN)

    return df.sort_values([d["time_col"], d["id_col"]]).reset_index(drop=True)
