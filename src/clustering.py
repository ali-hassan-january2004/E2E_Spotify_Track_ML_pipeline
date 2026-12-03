"""Extra analysis - unsupervised clustering of tracks by audio profile.

Algorithms: K-Means, Agglomerative (Ward) and DBSCAN.
Metrics: Silhouette, Davies-Bouldin, Calinski-Harabasz (+ PCA visualisation).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C


def _scores(X, labels):
    mask = labels != -1                       # ignore DBSCAN noise
    if len(set(labels[mask])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    silhouette_sample_size = min(2000, int(mask.sum()))
    return {"silhouette": silhouette_score(
                X[mask], labels[mask], sample_size=silhouette_sample_size,
                random_state=C.RANDOM_STATE,
            ),
            "davies_bouldin": davies_bouldin_score(X[mask], labels[mask]),
            "calinski_harabasz": calinski_harabasz_score(X[mask], labels[mask])}


def run_clustering(df: pd.DataFrame, sample=20000, k_range=range(2, 11), show=False):
    C.ensure_dirs()
    d = df.sample(min(sample, len(df)), random_state=C.RANDOM_STATE).reset_index(drop=True)
    audio = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(
        d[C.AUDIO_FEATURES]
    )
    X = StandardScaler().fit_transform(audio)

    # ---- K-Means: choose k -------------------------------------------------------
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, **_scores(X, km.labels_)})
    ktable = pd.DataFrame(rows)
    ktable.to_csv(C.REPORTS_DIR / "kmeans_k_selection.csv", index=False)
    best_k = int(ktable.loc[ktable["silhouette"].idxmax(), "k"])

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ktable.k, ktable.inertia, "o-"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(ktable.k, ktable.silhouette, "o-"); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "cluster_k_selection.png", dpi=130)
    plt.show() if show else plt.close(fig)

    km = KMeans(n_clusters=best_k, n_init=10, random_state=C.RANDOM_STATE).fit(X)
    d["cluster"] = km.labels_

    # ---- other algorithms (smaller sample: they are O(n^2)) ---------------------------
    small = np.random.RandomState(C.RANDOM_STATE).choice(len(X), min(4000, len(X)), replace=False)
    Xs = X[small]
    comparison = [{"algorithm": f"K-Means (k={best_k})", **_scores(X, km.labels_)}]
    agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit(Xs)
    comparison.append({"algorithm": f"Agglomerative (k={best_k})", **_scores(Xs, agg.labels_)})
    best_db = None
    for eps in (0.8, 1.0, 1.3, 1.6):
        lab = DBSCAN(eps=eps, min_samples=15).fit(Xs).labels_
        sc = _scores(Xs, lab)
        if not np.isnan(sc["silhouette"]) and (best_db is None or sc["silhouette"] > best_db[1]["silhouette"]):
            best_db = (eps, sc, int((lab == -1).sum()))
    if best_db:
        comparison.append({"algorithm": f"DBSCAN (eps={best_db[0]}, noise={best_db[2]})", **best_db[1]})
    comp = pd.DataFrame(comparison)
    comp.to_csv(C.REPORTS_DIR / "clustering_comparison.csv", index=False)

    # ---- visualisation + cluster profiles ---------------------------------------------------
    p = PCA(2, random_state=C.RANDOM_STATE).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(x=p[:, 0], y=p[:, 1], hue=d["cluster"], palette="tab10", s=8, alpha=0.6, ax=ax)
    ax.set_title(f"K-Means clusters (PCA view, k={best_k})")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "cluster_pca.png", dpi=130)
    plt.show() if show else plt.close(fig)

    profile = d.groupby("cluster")[C.AUDIO_FEATURES].mean()
    if C.TARGET in d:
        profile["hit_rate"] = d.groupby("cluster")[C.TARGET].mean()
    profile["size"] = d["cluster"].value_counts().sort_index()
    profile["top_genres"] = d.groupby("cluster")["track_genre"].agg(
        lambda s: ", ".join(s.value_counts().head(3).index))
    profile.to_csv(C.REPORTS_DIR / "cluster_profiles.csv")
    return ktable, comp, profile


if __name__ == "__main__":
    from .preprocessing import load_splits
    k, c, p = run_clustering(load_splits()[0])
    print(c.round(3), p.round(2), sep="\n\n")
