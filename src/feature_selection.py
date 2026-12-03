"""Stage 7 - Feature SELECTION: rank features with five techniques, compare them
and compare model performance on different feature subsets.

Techniques: (1) correlation with target, (2) mutual information,
(3) Random Forest importance, (4) SelectKBest (ANOVA F-test), (5) RFE.
Selection runs on the TRAINING data only.
"""
import json

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import add_features, numeric_feature_names


def numeric_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return add_features(df)[numeric_feature_names()].astype(float)


def rank_features(train_df: pd.DataFrame, sample=20000) -> pd.DataFrame:
    s = train_df.sample(min(sample, len(train_df)), random_state=C.RANDOM_STATE)
    X, y = numeric_matrix(s), s[C.TARGET]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    cols = list(X.columns)

    scores = pd.DataFrame(index=cols)
    scores["correlation"] = X.corrwith(y).abs()
    scores["mutual_info"] = mutual_info_classif(X, y, random_state=C.RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=150, max_depth=12, n_jobs=-1,
                                class_weight="balanced_subsample", random_state=C.RANDOM_STATE)
    scores["rf_importance"] = rf.fit(X, y).feature_importances_
    scores["f_test"] = SelectKBest(f_classif, k="all").fit(X, y).scores_

    ranks = scores.rank(ascending=False, method="min").astype(int)
    Xs = StandardScaler().fit_transform(X)
    rfe = RFE(LogisticRegression(max_iter=500, class_weight="balanced"),
              n_features_to_select=max(5, len(cols) // 3)).fit(Xs, y)
    ranks["rfe"] = rfe.ranking_
    ranks["avg_rank"] = ranks.mean(axis=1)
    out = scores.join(ranks, rsuffix="_rank").sort_values("avg_rank")
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.REPORTS_DIR / "feature_ranking.csv")
    return out


def compare_subsets(train_df, val_df, ranking: pd.DataFrame, ks=(6, 10, 14), sample=30000) -> pd.DataFrame:
    """Random Forest on different feature subsets -> validation F1 / ROC-AUC."""
    tr = train_df.sample(min(sample, len(train_df)), random_state=C.RANDOM_STATE)
    Xtr, ytr = numeric_matrix(tr), tr[C.TARGET]
    Xva, yva = numeric_matrix(val_df), val_df[C.TARGET]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    Xtr = pd.DataFrame(imputer.fit_transform(Xtr), columns=Xtr.columns, index=Xtr.index)
    Xva = pd.DataFrame(imputer.transform(Xva), columns=Xtr.columns, index=Xva.index)

    subsets = {"all features": list(Xtr.columns)}
    for k in ks:
        subsets[f"top {k} (average rank)"] = list(ranking.index[:k])
    for method in ["correlation", "mutual_info", "rf_importance", "f_test"]:
        subsets[f"top 10 ({method})"] = list(ranking[f"{method}_rank"].sort_values().index[:10])
    subsets["RFE selected"] = list(ranking.index[ranking["rfe"] == 1])

    rows = []
    for name, cols in subsets.items():
        rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1,
                                    class_weight="balanced_subsample", random_state=C.RANDOM_STATE)
        rf.fit(Xtr[cols], ytr)
        proba = rf.predict_proba(Xva[cols])[:, 1]
        rows.append({"subset": name, "n_features": len(cols),
                     "val_f1": f1_score(yva, proba >= 0.5),
                     "val_roc_auc": roc_auc_score(yva, proba)})
    res = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    res.to_csv(C.REPORTS_DIR / "feature_subset_comparison.csv", index=False)
    return res


def save_selected(ranking: pd.DataFrame, k: int):
    """Keep the k best numeric features (by average rank) for the final pipeline."""
    chosen = list(ranking.index[:k])
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (C.MODELS_DIR / "selected_features.json").write_text(json.dumps({"numeric": chosen}, indent=2))
    print(f"Saved {len(chosen)} selected numeric features:", chosen)
    return chosen
