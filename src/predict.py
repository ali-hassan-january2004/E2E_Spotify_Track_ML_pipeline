"""Load the saved pipeline and predict (used by the app and for independent testing)."""
import joblib
import pandas as pd

from . import config as C
from . import pipeline as _pipeline  # noqa: F401  (makes sure pickled functions can be found)


def load_model(path=None):
    return joblib.load(path or C.MODELS_DIR / "final_model.joblib")


def predict_df(df: pd.DataFrame, model=None):
    """df must contain the raw columns in config.MODEL_INPUT_COLS. Returns hit probabilities."""
    model = model or load_model()
    return model.predict_proba(df[C.MODEL_INPUT_COLS])[:, 1]


if __name__ == "__main__":
    test = pd.read_csv(C.DATA_PROCESSED / "test.csv").head(5)
    print(pd.DataFrame({"track": test["track_name"], "actual_hit": test[C.TARGET],
                        "hit_probability": predict_df(test).round(3)}))
