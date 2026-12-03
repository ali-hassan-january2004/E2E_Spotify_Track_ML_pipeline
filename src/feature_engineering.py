"""Stage 8 - Feature ENGINEERING: new domain features from existing attributes.

Purpose of every feature is documented here so it can be copied into the report.
"""
import numpy as np
import pandas as pd

ENGINEERED_NUMERIC = [
    "duration_min", "energy_x_dance", "mood_score", "acoustic_energy_gap",
    "vocal_presence", "loudness_energy",
]
ENGINEERED_CATEGORICAL = ["tempo_group", "duration_group"]

DESCRIPTIONS = {
    "duration_min": "Track length in minutes (easier to interpret than milliseconds).",
    "energy_x_dance": "Interaction: tracks that are both energetic and danceable.",
    "mood_score": "valence x energy: happy + energetic songs score high.",
    "acoustic_energy_gap": "energy - acousticness: electronic/loud vs acoustic style.",
    "vocal_presence": "speechiness x (1 - instrumentalness): how vocal-heavy a track is.",
    "loudness_energy": "Scaled loudness x energy: overall 'intensity'.",
    "tempo_group": "Tempo bucket: slow / medium / fast / very_fast.",
    "duration_group": "Length bucket: short / normal / long.",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["duration_min"] = df["duration_ms"] / 60000.0
    df["energy_x_dance"] = df["energy"] * df["danceability"]
    df["mood_score"] = df["valence"] * df["energy"]
    df["acoustic_energy_gap"] = df["energy"] - df["acousticness"]
    df["vocal_presence"] = df["speechiness"] * (1 - df["instrumentalness"])
    df["loudness_energy"] = ((df["loudness"] + 60) / 60).clip(lower=0) * df["energy"]

    df["tempo_group"] = pd.cut(
        df["tempo"], bins=[-np.inf, 90, 120, 150, np.inf],
        labels=["slow", "medium", "fast", "very_fast"],
    ).astype(str)
    df["duration_group"] = pd.cut(
        df["duration_min"], bins=[-np.inf, 2.5, 4.5, np.inf],
        labels=["short", "normal", "long"],
    ).astype(str)
    return df
