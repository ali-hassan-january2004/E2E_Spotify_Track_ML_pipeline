"""Stage 9 - baseline models + feature-stage comparison.

Run:  python -m src.train
"""
import time

import pandas as pd

from . import config as C
from .evaluate import evaluate_pipeline
from .feature_engineering import ENGINEERED_NUMERIC
from .feature_extraction import EXTRACTED_NUMERIC
from .features import categorical_feature_names
from .models import get_models
from .pipeline import build_pipeline, split_xy
from .preprocessing import load_train_val


def class_weight_ratio(y) -> float:
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def run_baselines(train_eval_sample=10000) -> pd.DataFrame:
    """Train every algorithm with (near) default settings and record metrics."""
    C.ensure_dirs()
    train, val = load_train_val()
    Xtr, ytr = split_xy(train)
    rows = []
    for name, model in get_models(class_weight_ratio(ytr)).items():
        print(f"Training baseline: {name} ...")
        pipe = build_pipeline(model)
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        fit_s = time.time() - t0
        tr_m, *_ = evaluate_pipeline(pipe, train, sample=train_eval_sample)
        va_m, *_ = evaluate_pipeline(pipe, val)
        rows.append({"model": name, **{f"train_{k}": v for k, v in tr_m.items()},
                     **{f"val_{k}": v for k, v in va_m.items()}, "fit_seconds": round(fit_s, 1)})
        print(f"   val F1={va_m['f1']:.3f}  ROC-AUC={va_m['roc_auc']:.3f}  ({fit_s:.0f}s)")
    res = pd.DataFrame(rows)
    res["f1_gap_train_minus_val"] = res["train_f1"] - res["val_f1"]     # overfitting check
    res.to_csv(C.REPORTS_DIR / "baseline_results.csv", index=False)
    return res


def compare_feature_stages() -> pd.DataFrame:
    """Performance before / after feature extraction and feature engineering
    (Gradient Boosting, validation set)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    train, val = load_train_val()
    base_cat = categorical_feature_names(include_engineered=False)
    stages = {
        "1) raw features": (C.RAW_NUMERIC, base_cat, False),
        "2) + extracted features": (C.RAW_NUMERIC + EXTRACTED_NUMERIC, base_cat, True),
        "3) + engineered features": (C.RAW_NUMERIC + EXTRACTED_NUMERIC + ENGINEERED_NUMERIC,
                                     categorical_feature_names(), True),
    }
    Xtr, ytr = split_xy(train)
    rows = []
    for label, (num, cat, tfidf) in stages.items():
        model = HistGradientBoostingClassifier(class_weight="balanced", random_state=C.RANDOM_STATE)
        pipe = build_pipeline(model, numeric_cols=num, categorical_cols=cat, use_tfidf=tfidf)
        pipe.fit(Xtr, ytr)
        m, *_ = evaluate_pipeline(pipe, val)
        rows.append({"feature_stage": label, "n_numeric": len(num), **m})
    res = pd.DataFrame(rows)
    res.to_csv(C.REPORTS_DIR / "feature_stage_comparison.csv", index=False)
    return res


if __name__ == "__main__":
    print(run_baselines().round(3).to_string())
