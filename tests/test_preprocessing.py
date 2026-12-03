import unittest

import numpy as np
import pandas as pd

from src import config as C
from src.pipeline import build_preprocessor
from src.preprocessing import clean_data, make_target, split_data


def _track_row(track_id, genre, popularity):
    row = {
        C.ID_COL: track_id,
        C.TARGET_SOURCE: popularity,
        "track_genre": genre,
        "artists": "Artist",
        "album_name": "Album",
        "track_name": "Track",
        "duration_ms": 180000,
        "danceability": 0.5,
        "energy": 0.6,
        "loudness": -8.0,
        "speechiness": 0.05,
        "acousticness": 0.2,
        "instrumentalness": 0.0,
        "liveness": 0.1,
        "valence": 0.5,
        "tempo": 120.0,
        "key": 1,
        "mode": 1,
        "time_signature": 4,
        "explicit": 0,
    }
    return row


class PreprocessingTests(unittest.TestCase):
    def test_clean_data_preserves_genres_and_numeric_missing_values(self):
        first = _track_row("shared-track", "pop", 65)
        first["danceability"] = np.nan
        second = _track_row("shared-track", "rock", 65)

        clean, log = clean_data(pd.DataFrame([first, second]))

        self.assertEqual(len(clean), 2)
        self.assertEqual(set(clean["track_genre"]), {"pop", "rock"})
        self.assertEqual(log["duplicate_track_id_rows_preserved"], 1)
        self.assertTrue(clean["danceability"].isna().any())

    def test_split_keeps_track_ids_in_one_partition(self):
        rows = []
        for track_number in range(200):
            popularity = 65 if track_number % 4 == 0 else 20
            genres = ("pop", "rock") if track_number % 3 == 0 else ("pop",)
            rows.extend(
                _track_row(f"track-{track_number}", genre, popularity)
                for genre in genres
            )
        clean, _ = clean_data(pd.DataFrame(rows))
        clean = make_target(clean)

        train, val, test = split_data(clean)
        train_ids = set(train[C.ID_COL])
        val_ids = set(val[C.ID_COL])
        test_ids = set(test[C.ID_COL])

        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)
        for part, expected_size in (
            (train, 1 - C.TEST_SIZE - C.VAL_SIZE),
            (val, C.VAL_SIZE),
            (test, C.TEST_SIZE),
        ):
            self.assertAlmostEqual(len(part) / len(clean), expected_size, delta=0.03)
            self.assertAlmostEqual(
                part[C.TARGET].mean(), clean[C.TARGET].mean(), delta=0.03
            )

    def test_numeric_imputer_learns_from_training_rows(self):
        preprocessor = build_preprocessor(
            numeric_cols=["value"], categorical_cols=[], use_tfidf=False
        )
        preprocessor.fit(pd.DataFrame({"value": [0.0, np.nan, 1.0]}))

        numeric_pipeline = preprocessor.named_transformers_["num"]
        imputer = numeric_pipeline.named_steps["impute"]

        self.assertEqual(imputer.statistics_[0], 0.5)


if __name__ == "__main__":
    unittest.main()
