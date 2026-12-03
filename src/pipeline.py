"""One sklearn Pipeline = feature creation + preprocessing + model.

Everything that learns from data (clipping limits, scaling, encoders, TF-IDF)
is fitted ONLY on the training set when pipeline.fit(train) is called.
The same object is saved with joblib, so training and the app can never drift.
"""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C
from .features import TEXT_FEATURE, add_features, categorical_feature_names, numeric_feature_names
from .transformers import QuantileClipper


def load_selected_numeric():
    p = C.MODELS_DIR / "selected_features.json"
    if p.exists():
        return json.loads(p.read_text())["numeric"]
    return numeric_feature_names()


def split_xy(df: pd.DataFrame):
    return df[C.MODEL_INPUT_COLS], df[C.TARGET]


def build_preprocessor(numeric_cols, categorical_cols, use_tfidf=True):
    parts = [
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clip", QuantileClipper()),
            ("scale", StandardScaler()),
        ]), numeric_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(
                handle_unknown="ignore", min_frequency=10, sparse_output=False
            )),
        ]), categorical_cols),
    ]
    if use_tfidf:
        parts.append(("txt", TfidfVectorizer(max_features=50, stop_words="english", min_df=10),
                      TEXT_FEATURE))
    return ColumnTransformer(parts, sparse_threshold=0)


def build_pipeline(model, numeric_cols=None, categorical_cols=None, use_tfidf=True):
    numeric_cols = numeric_cols or load_selected_numeric()
    categorical_cols = categorical_cols or categorical_feature_names()
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("prep", build_preprocessor(numeric_cols, categorical_cols, use_tfidf)),
        ("model", model),
    ])
