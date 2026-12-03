"""Stage 12 - choose the final model (by VALIDATION score), evaluate once on the
TEST set, save the full pipeline and prove the saved file predicts identically.

Run:  python -m src.select_final
"""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config as C
from .evaluate import (error_analysis, evaluate_pipeline, plot_confusion_matrix, plot_metric_bars,
                       plot_roc_pr)
from .models import get_models
from .pipeline import build_pipeline, load_selected_numeric, split_xy
from .preprocessing import load_splits
from .train import class_weight_ratio


def run_final():
    C.ensure_dirs()
    train, _, test = load_splits()
    Xtr, ytr = split_xy(train)
    res = pd.read_csv(C.REPORTS_DIR / "tuning_results.csv")

    best = res.sort_values(f"val_{C.SELECTION_METRIC}", ascending=False).iloc[0]   # validation only
    name, params = best["model"], json.loads(best["best_params"])
    print(f"Selected model: {name}  (val {C.SELECTION_METRIC} = {best[f'val_{C.SELECTION_METRIC}']:.3f})")

    pipe = build_pipeline(get_models(class_weight_ratio(ytr))[name])
    pipe.set_params(**params).fit(Xtr, ytr)
    metrics, y, pred, proba = evaluate_pipeline(pipe, test)
    print("TEST metrics:", {k: round(v, 3) for k, v in metrics.items()})

    # --- figures -------------------------------------------------------------
    plot_confusion_matrix(y, pred, f"{name} - test set", "final_confusion_matrix")
    plot_roc_pr({name: (y, proba)}, name="final_roc_pr")
    plot_metric_bars(res, "f1", "baseline_vs_tuned_f1")

    # --- error analysis ----------------------------------------------------------
    summary, by_genre, worst = error_analysis(test, y, pred, proba)
    summary.to_csv(C.REPORTS_DIR / "error_summary.csv")
    by_genre.to_csv(C.REPORTS_DIR / "error_by_genre.csv")
    worst.to_csv(C.REPORTS_DIR / "worst_errors.csv", index=False)

    # --- comparison table required by the guide -----------------------------------
    table = res[["model", "baseline_f1", "tuned_f1", "best_params", "cv_f1_mean", "cv_f1_std"]].rename(columns={
        "model": "algorithm", "baseline_f1": "baseline_val_f1", "tuned_f1": "optimized_val_f1",
        "cv_f1_mean": "cv_f1"})
    table.to_csv(C.REPORTS_DIR / "final_comparison.csv", index=False)

    # --- save + independent reload test --------------------------------------------
    path = C.MODELS_DIR / "final_model.joblib"
    joblib.dump(pipe, path, compress=3)
    reloaded = joblib.load(path)
    Xte, _ = split_xy(test)
    same = np.allclose(reloaded.predict_proba(Xte)[:, 1], proba)
    print("Saved:", path, f"({path.stat().st_size / 1e6:.1f} MB)  | reload gives same predictions:", same)
    assert same, "Saved model does not reproduce predictions!"

    # --- metadata used by the Streamlit app -------------------------------------------
    hits = train[train[C.TARGET] == 1][C.AUDIO_FEATURES].mean()
    non = train[train[C.TARGET] == 0][C.AUDIO_FEATURES].mean()
    meta = {
        "model_name": name, "best_params": params, "hit_threshold": C.HIT_THRESHOLD,
        "test_metrics": metrics, "genres": sorted(train["track_genre"].unique().tolist()),
        "numeric_features_used": load_selected_numeric(),
        "hit_profile": hits.to_dict(), "non_hit_profile": non.to_dict(),
        "n_train_rows": int(len(train)), "sklearn_version": sklearn.__version__,
    }
    (C.MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    return pipe, metrics


if __name__ == "__main__":
    run_final()
