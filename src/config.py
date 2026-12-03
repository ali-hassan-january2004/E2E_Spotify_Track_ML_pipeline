"""Central settings for the Spotify Hit Prediction project.

Change values here (not inside other files) so every stage stays consistent.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- paths -----------------------------------------------------------------
DATA_RAW = ROOT / "data" / "raw" / "spotify_tracks.csv"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TUNING_DIR = REPORTS_DIR / "tuning"

# ---- experiment settings ---------------------------------------------------
RANDOM_STATE = 42
TARGET_SOURCE = "popularity"      # original 0-100 score
TARGET = "is_hit"                 # 1 = hit, 0 = not a hit
# Hit definition. CHECK df["popularity"].describe() in the EDA notebook and
# set this so that roughly 20-30 % of tracks are hits, then re-run everything.
HIT_THRESHOLD = 50

TEST_SIZE = 0.15
VAL_SIZE = 0.15                   # of the full data

# ---- columns of the raw dataset -------------------------------------------
ID_COL = "track_id"
TEXT_COLS = ["artists", "album_name", "track_name"]
RAW_NUMERIC = [
    "duration_ms", "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]
RAW_CATEGORICAL = ["key", "mode", "time_signature", "explicit", "track_genre"]
AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]
# Raw columns the saved pipeline expects as input (used by the app too)
MODEL_INPUT_COLS = TEXT_COLS + RAW_NUMERIC + RAW_CATEGORICAL

# Metric used to compare / select models
SELECTION_METRIC = "f1"


def ensure_dirs() -> None:
    for p in (DATA_INTERIM, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR, TUNING_DIR):
        p.mkdir(parents=True, exist_ok=True)
