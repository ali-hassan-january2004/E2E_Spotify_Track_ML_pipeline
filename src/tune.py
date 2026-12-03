"""Stage 10 - hyperparameter tuning with RandomizedSearchCV + cross-validation.

Run:  python -m src.tune
The search runs on a stratified subsample of the training set (fast); each
best configuration is then re-fitted on the FULL training set.
Cross-validation results of every trial are saved in reports/tuning/ as evidence.
"""
import json
import time

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from . import config as C
from .evaluate import evaluate_pipeline
from .models import get_models, get_param_spaces
from .pipeline import build_pipeline, split_xy
from .preprocessing import load_train_val
from .train import class_weight_ratio


def _py(v):
    return v.item() if hasattr(v, "item") else v


def run_tuning(n_iter=12, cv=3, search_rows=30000, only=None) -> pd.DataFrame:
    C.ensure_dirs()
    train, val = load_train_val()
    Xtr, ytr = split_xy(train)
    baseline = pd.read_csv(C.REPORTS_DIR / "baseline_results.csv").set_index("model")
    spaces = get_param_spaces()
    sub = train.sample(min(search_rows, len(train)), random_state=C.RANDOM_STATE)
    Xs, ys = split_xy(sub)

    rows = []
    for name, model in get_models(class_weight_ratio(ytr)).items():
        if only and name not in only:
            continue
        print(f"\n=== Tuning {name} ===")
        t0 = time.time()
        search = RandomizedSearchCV(
            build_pipeline(model), spaces[name], n_iter=n_iter, scoring="f1",
            cv=StratifiedGroupKFold(cv, shuffle=True, random_state=C.RANDOM_STATE),
            random_state=C.RANDOM_STATE, refit=False, n_jobs=1, verbose=1,
            error_score="raise",
        )
        search.fit(Xs, ys, groups=sub[C.ID_COL])
        best = {k: _py(v) for k, v in search.best_params_.items()}
        pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
            C.TUNING_DIR / f"cv_results_{name.lower().replace(' ', '_')}.csv", index=False)

        tuned = build_pipeline(clone(model))
        tuned.set_params(**best).fit(Xtr, ytr)               # refit on the full training set
        va_m, *_ = evaluate_pipeline(tuned, val)
        tr_m, *_ = evaluate_pipeline(tuned, train, sample=10000)

        row = {"model": name,
               "baseline_f1": baseline.loc[name, "val_f1"],
               "baseline_roc_auc": baseline.loc[name, "val_roc_auc"],
               "tuned_f1": va_m["f1"], "tuned_roc_auc": va_m["roc_auc"],
               "cv_f1_mean": search.best_score_,
               "cv_f1_std": pd.DataFrame(search.cv_results_)
                              .sort_values("rank_test_score")["std_test_score"].iloc[0],
               "train_f1": tr_m["f1"], "best_params": json.dumps(best)}
        row.update({f"val_{k}": v for k, v in va_m.items()})
        rows.append(row)
        print(f"  best params: {best}")
        print(f"  baseline F1 {row['baseline_f1']:.3f} -> tuned F1 {row['tuned_f1']:.3f} "
              f"({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(C.REPORTS_DIR / "tuning_results.csv", index=False)
    return res


if __name__ == "__main__":
    print(run_tuning().round(3).to_string())
