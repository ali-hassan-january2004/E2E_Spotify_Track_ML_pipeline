"""Glue: apply extraction + engineering. Used inside the saved pipeline so
training and the deployed app compute features in exactly the same way."""
import pandas as pd

from . import config as C
from .feature_engineering import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, engineer_features
from .feature_extraction import EXTRACTED_NUMERIC, TEXT_FEATURE, extract_features


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(extract_features(df))


def numeric_feature_names(include_engineered=True):
    cols = C.RAW_NUMERIC + EXTRACTED_NUMERIC
    return cols + ENGINEERED_NUMERIC if include_engineered else cols


def categorical_feature_names(include_engineered=True):
    cols = ["key", "mode", "time_signature", "explicit", "track_genre"]
    return cols + ENGINEERED_CATEGORICAL if include_engineered else cols


__all__ = ["add_features", "numeric_feature_names", "categorical_feature_names", "TEXT_FEATURE"]
