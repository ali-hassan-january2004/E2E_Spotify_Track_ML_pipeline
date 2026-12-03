"""Stage 6 - Feature EXTRACTION: pull new information out of raw text columns.

(Feature engineering = domain ratios/interactions -> feature_engineering.py;
 feature selection = choosing the best subset -> feature_selection.py.)

TF-IDF on the track title is added inside the pipeline (src/pipeline.py)
using the 'title_text' column created here.
"""
import pandas as pd

EXTRACTED_NUMERIC = [
    "n_artists", "track_name_len", "album_name_len", "title_word_count",
    "has_feat", "is_remix_or_live",
]
TEXT_FEATURE = "title_text"


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    artists = df["artists"].fillna("").astype(str)
    track = df["track_name"].fillna("").astype(str)
    album = df["album_name"].fillna("").astype(str)

    df["n_artists"] = artists.str.count(";") + 1                   # collaborations
    df["track_name_len"] = track.str.len()
    df["album_name_len"] = album.str.len()
    df["title_word_count"] = track.str.split().str.len().fillna(0)
    df["has_feat"] = track.str.contains(r"\b(?:feat|ft|with)\b", case=False, regex=True).astype(int)
    df["is_remix_or_live"] = track.str.contains(
        r"\b(?:remix|live|version|edit|remaster)", case=False, regex=True
    ).astype(int)
    df[TEXT_FEATURE] = track.str.lower()                           # for TF-IDF
    return df
