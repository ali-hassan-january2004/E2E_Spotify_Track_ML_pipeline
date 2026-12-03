"""Stage 3 - Data cleaning, target creation and train/validation/test split.

Run:  python -m src.preprocessing
Only DATA-LEVEL cleaning happens here. Anything that learns from the data
(scaling, clipping limits, encoders, TF-IDF) lives inside the saved pipeline
(src/pipeline.py) and is fitted on the training set only -> no leakage.
"""
import json

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from . import config as C


def load_raw(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or C.DATA_RAW)
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    return df.drop(columns=unnamed)          # saved row index


def clean_data(df: pd.DataFrame):
    """Return (clean_df, log). Every step is recorded in `log` for the report."""
    required = set(C.MODEL_INPUT_COLS + [C.ID_COL, C.TARGET_SOURCE])
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Raw dataset is missing required columns: {missing_columns}")

    log = {"rows_start": int(len(df))}
    df = df.copy()

    # 1. exact duplicate rows
    n = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_removed"] = int(n - len(df))
    log["duplicate_track_id_rows_preserved"] = int(df[C.ID_COL].duplicated().sum())

    # 2. missing values
    log["missing_before"] = {k: int(v) for k, v in df.isnull().sum().items() if v}
    for col in C.TEXT_COLS:
        df[col] = df[col].fillna("unknown").astype(str).str.strip()
    for col in C.RAW_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[C.TARGET_SOURCE] = pd.to_numeric(df[C.TARGET_SOURCE], errors="coerce")
    for col in C.RAW_CATEGORICAL:
        if col != "track_genre":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[C.ID_COL, C.TARGET_SOURCE, "track_genre"])

    # 3. inconsistent / impossible values
    n = len(df)
    df = df[(df["duration_ms"] > 0) & (df["tempo"] > 0)]
    log["invalid_rows_removed"] = int(n - len(df))

    # 4. data types
    df["track_genre"] = df["track_genre"].astype(str).str.strip().str.lower()

    # 5. track_id is retained for group-aware splitting, then excluded from model inputs.
    log["rows_end"] = int(len(df))
    return df.reset_index(drop=True), log


def make_target(df: pd.DataFrame, threshold=None) -> pd.DataFrame:
    df = df.copy()
    thr = C.HIT_THRESHOLD if threshold is None else threshold
    df[C.TARGET] = (df[C.TARGET_SOURCE] >= thr).astype(int)
    return df


def _grouped_holdout(df: pd.DataFrame, test_size: float, random_state: int):
    if not 0 < test_size < 1:
        raise ValueError(f"Invalid holdout fraction: {test_size}")
    n_groups = df[C.ID_COL].nunique()
    if n_groups < 2:
        raise ValueError(f"Need at least two track IDs to split; found {n_groups}")

    overall_hit_rate = float(df[C.TARGET].mean())
    splitter = GroupShuffleSplit(
        n_splits=20, test_size=test_size, random_state=random_state
    )
    best = None
    for train_idx, test_idx in splitter.split(
        df, df[C.TARGET], groups=df[C.ID_COL]
    ):
        row_fraction = len(test_idx) / len(df)
        hit_rate = float(df.iloc[test_idx][C.TARGET].mean())
        score = abs(row_fraction - test_size) + abs(hit_rate - overall_hit_rate)
        if best is None or score < best[0]:
            best = (score, train_idx, test_idx)

    if best is None:
        raise ValueError("Could not produce a group-aware data split")
    _, train_idx, test_idx = best
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )


def split_data(df: pd.DataFrame):
    """Approximate stratified 70/15/15 split with track IDs confined to one part."""
    if df[C.ID_COL].isna().any():
        raise ValueError(f"{C.ID_COL} must not contain missing values before splitting")

    train_val, test = _grouped_holdout(df, C.TEST_SIZE, C.RANDOM_STATE)
    val_share = C.VAL_SIZE / (1 - C.TEST_SIZE)
    train, val = _grouped_holdout(train_val, val_share, C.RANDOM_STATE + 1)
    return train, val, test


def run_preprocessing():
    C.ensure_dirs()
    raw = load_raw()
    clean, log = clean_data(raw)
    clean = make_target(clean)
    log["track_ids_with_conflicting_targets"] = int(
        clean.groupby(C.ID_COL)[C.TARGET].nunique().gt(1).sum()
    )
    train, val, test = split_data(clean)

    clean.to_csv(C.DATA_INTERIM / "clean.csv", index=False)
    train.to_csv(C.DATA_PROCESSED / "train.csv", index=False)
    val.to_csv(C.DATA_PROCESSED / "val.csv", index=False)
    test.to_csv(C.DATA_PROCESSED / "test.csv", index=False)

    log.update(
        hit_threshold=C.HIT_THRESHOLD,
        hit_rate=float(clean[C.TARGET].mean()),
        train_rows=len(train), val_rows=len(val), test_rows=len(test),
    )
    (C.REPORTS_DIR / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return train, val, test


def load_splits():
    """Load the saved splits (used by every later stage)."""
    return tuple(
        pd.read_csv(C.DATA_PROCESSED / f"{name}.csv") for name in ("train", "val", "test")
    )


def load_train_val():
    """Load development splits without reading the held-out test set."""
    return tuple(
        pd.read_csv(C.DATA_PROCESSED / f"{name}.csv") for name in ("train", "val")
    )


if __name__ == "__main__":
    run_preprocessing()
