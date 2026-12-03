"""Stage 9/10 - candidate algorithms and their hyperparameter search spaces.

Six suitable algorithms for a tabular binary-classification problem:
Logistic Regression, Decision Tree, Random Forest, KNN, Gradient Boosting
(scikit-learn HistGradientBoosting) and XGBoost.
SVM is deliberately not used: kernel SVM scales poorly (~O(n^2)) on ~90,000 rows.
"""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from . import config as C

try:
    from xgboost import XGBClassifier
except ImportError:                       # pip install xgboost
    XGBClassifier = None
    print("WARNING: xgboost is not installed - XGBoost will be skipped.")


def get_models(scale_pos_weight=1.0) -> dict:
    rs = C.RANDOM_STATE
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=rs),
        "KNN": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=rs),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(eval_metric="logloss", scale_pos_weight=scale_pos_weight,
                                          n_jobs=-1, random_state=rs)
    return models


def get_param_spaces() -> dict:
    """Search spaces (>= 3 meaningful hyperparameters each). Keys use the pipeline prefix."""
    spaces = {
        "Logistic Regression": [
            {"model__C": [0.01, 0.1, 1, 10], "model__penalty": ["l2"],
             "model__solver": ["lbfgs", "liblinear"]},
            {"model__C": [0.01, 0.1, 1, 10], "model__penalty": ["l1"],
             "model__solver": ["liblinear"]},
        ],
        "Decision Tree": {
            "model__max_depth": [3, 5, 8, 12, 20],
            "model__criterion": ["gini", "entropy"],
            "model__min_samples_split": [2, 20, 100],
            "model__min_samples_leaf": [1, 10, 50],
        },
        "Random Forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [8, 12, 20, None],
            "model__min_samples_split": [2, 10, 30],
            "model__max_features": ["sqrt", "log2"],
        },
        "KNN": {
            "model__n_neighbors": [5, 15, 31, 51],
            "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"],
        },
        "Gradient Boosting": {
            "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "model__max_iter": [100, 200, 300],
            "model__max_depth": [3, 6, 10, None],
            "model__l2_regularization": [0.0, 1.0, 10.0],
        },
    }
    if XGBClassifier is not None:
        spaces["XGBoost"] = {
            "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "model__max_depth": [3, 5, 7, 9],
            "model__n_estimators": [100, 200, 300],
            "model__subsample": [0.7, 0.85, 1.0],
        }
    return spaces
