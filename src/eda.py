"""Stage 4 - Exploratory Data Analysis helpers.

Each plot function saves a PNG to reports/figures and (optionally) shows it.
Write your interpretation of every figure in the notebook / report.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as C

sns.set_theme(style="whitegrid")


def _finish(fig, name, show):
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return path


def overview(df: pd.DataFrame) -> None:
    """Shape, dtypes, statistics, missing values and duplicates."""
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nStatistical summary:\n", df.describe().T)
    print("\nMissing values:\n", df.isnull().sum()[lambda s: s > 0])
    print("\nExact duplicate rows:", df.duplicated().sum())
    if C.ID_COL in df:
        print("Duplicate track_id:", df[C.ID_COL].duplicated().sum())


def plot_target(df, show=False):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.histplot(df[C.TARGET_SOURCE], bins=50, ax=ax[0])
    ax[0].axvline(C.HIT_THRESHOLD, color="red", ls="--", label=f"hit threshold = {C.HIT_THRESHOLD}")
    ax[0].set_title("Popularity distribution"); ax[0].legend()
    counts = df[C.TARGET].value_counts().sort_index()
    sns.barplot(x=["Not hit", "Hit"], y=counts.values, ax=ax[1])
    ax[1].set_title("Class counts (is_hit)")
    ax[2].pie(counts.values, labels=["Not hit", "Hit"], autopct="%1.1f%%", startangle=90)
    ax[2].set_title("Class balance")
    return _finish(fig, "01_target_distribution", show)


def plot_histograms(df, show=False):
    cols = C.RAW_NUMERIC
    fig, axes = plt.subplots(2, 5, figsize=(20, 7))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(df[col], bins=40, kde=True, ax=ax)
        ax.set_title(col)
    return _finish(fig, "02_feature_histograms", show)


def plot_boxplots(df, show=False):
    cols = C.RAW_NUMERIC
    fig, axes = plt.subplots(2, 5, figsize=(20, 7))
    for ax, col in zip(axes.ravel(), cols):
        sns.boxplot(y=df[col], ax=ax)
        ax.set_title(col)
    return _finish(fig, "03_boxplots_outliers", show)


def outlier_table(df) -> pd.DataFrame:
    """IQR rule outlier counts per numeric column."""
    rows = []
    for col in C.RAW_NUMERIC:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        rows.append({"feature": col, "outliers": n, "percent": round(100 * n / len(df), 2)})
    return pd.DataFrame(rows).sort_values("outliers", ascending=False)


def plot_correlation(df, show=False):
    cols = C.RAW_NUMERIC + ["explicit", "key", "mode", "time_signature", C.TARGET_SOURCE]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation heatmap")
    return _finish(fig, "04_correlation_heatmap", show)


def plot_features_by_class(df, show=False):
    """Feature distributions for hits vs non-hits (relationship with target)."""
    cols = C.AUDIO_FEATURES
    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, col in zip(axes.ravel(), cols):
        sns.kdeplot(data=df, x=col, hue=C.TARGET, common_norm=False, fill=True, ax=ax)
        ax.set_title(f"{col} by class")
    return _finish(fig, "05_features_by_class", show)


def plot_scatter(df, show=False, n=5000):
    s = df.sample(min(n, len(df)), random_state=C.RANDOM_STATE)
    pairs = [("danceability", "energy"), ("energy", "loudness"),
             ("acousticness", "energy"), ("valence", "danceability")]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, (x, y) in zip(axes, pairs):
        sns.scatterplot(data=s, x=x, y=y, hue=C.TARGET, alpha=0.4, s=12, ax=ax)
        ax.set_title(f"{x} vs {y}")
    return _finish(fig, "06_scatter_relationships", show)


def plot_genres(df, show=False, top=15):
    g = df.groupby("track_genre")[C.TARGET_SOURCE].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    sns.barplot(x=g.head(top).values, y=g.head(top).index, ax=ax[0])
    ax[0].set_title(f"Top {top} genres by mean popularity")
    sns.barplot(x=g.tail(top).values, y=g.tail(top).index, ax=ax[1])
    ax[1].set_title(f"Bottom {top} genres by mean popularity")
    return _finish(fig, "07_genre_popularity", show)


def plot_categorical(df, show=False):
    cols = ["explicit", "mode", "key", "time_signature"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, col in zip(axes, cols):
        rate = df.groupby(col)[C.TARGET].mean()
        sns.barplot(x=rate.index.astype(str), y=rate.values, ax=ax)
        ax.set_title(f"Hit rate by {col}"); ax.set_ylabel("hit rate")
    return _finish(fig, "08_categorical_hit_rate", show)


def run_eda(df, show=False):
    overview(df)
    print("\nOutliers (IQR rule):\n", outlier_table(df))
    paths = [plot_target(df, show), plot_histograms(df, show), plot_boxplots(df, show),
             plot_correlation(df, show), plot_features_by_class(df, show),
             plot_scatter(df, show), plot_genres(df, show), plot_categorical(df, show)]
    print("\nSaved:", *[p.name for p in paths], sep="\n  ")
    return paths
