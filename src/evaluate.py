"""Stage 11 - metrics, plots and error analysis."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)

from . import config as C
from .pipeline import split_xy


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
    }


def evaluate_pipeline(pipe, df: pd.DataFrame, sample=None):
    """Return (metrics, y_true, y_pred, y_proba) for a fitted pipeline."""
    if sample and len(df) > sample:
        df = df.sample(sample, random_state=C.RANDOM_STATE)
    X, y = split_xy(df)
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return compute_metrics(y, pred, proba), y.values, pred, proba


def _save(fig, name, show):
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / f"{name}.png", dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, title, name, show=False):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Not hit", "Hit"], yticklabels=["Not hit", "Hit"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    _save(fig, name, show)


def plot_roc_pr(results: dict, name="roc_pr_curves", show=False):
    """results = {model_name: (y_true, y_proba)}"""
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for model, (y, p) in results.items():
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{model} (AUC={roc_auc_score(y, p):.3f})")
        ax[1].plot(rec, prec, label=f"{model} (AP={average_precision_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC curves")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].legend()
    ax[1].set_title("Precision-Recall curves")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend()
    _save(fig, name, show)


def plot_metric_bars(df: pd.DataFrame, metric="f1", name="model_comparison", show=False):
    """df must have columns: model, baseline_<metric>, tuned_<metric>."""
    d = df.melt(id_vars="model", value_vars=[f"baseline_{metric}", f"tuned_{metric}"],
                var_name="stage", value_name=metric)
    d["stage"] = d["stage"].str.replace(f"_{metric}", "", regex=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=d, x="model", y=metric, hue="stage", ax=ax)
    ax.set_title(f"Baseline vs tuned ({metric}, validation set)")
    plt.setp(ax.get_xticklabels(), rotation=20)
    _save(fig, name, show)


def error_analysis(df: pd.DataFrame, y_true, y_pred, y_proba, top=10):
    """Where does the model go wrong? Returns (summary, errors_by_genre, worst_errors)."""
    d = df.copy().reset_index(drop=True)
    d["y_true"], d["y_pred"], d["proba"] = y_true, y_pred, y_proba
    d["error_type"] = np.select(
        [(d.y_true == 0) & (d.y_pred == 1), (d.y_true == 1) & (d.y_pred == 0)],
        ["false positive", "false negative"], default="correct")
    summary = d["error_type"].value_counts()
    errs = d[d.error_type != "correct"]
    by_genre = (errs.groupby("track_genre").size() / d.groupby("track_genre").size()).dropna()
    by_genre = by_genre.sort_values(ascending=False).head(top).rename("error_rate")
    d["confidence_gap"] = (d["proba"] - d["y_true"]).abs()
    worst = d[d.error_type != "correct"].sort_values("confidence_gap", ascending=False).head(top)
    return summary, by_genre, worst[["track_name", "artists", "track_genre", "popularity",
                                     "y_true", "proba"]]
