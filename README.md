# Spotify Hit Prediction

An end-to-end machine-learning project that predicts whether a Spotify track
meets a popularity-based hit threshold. It includes data preparation, EDA,
feature work, model comparison and tuning, evaluation, clustering, and a
Streamlit prediction app.

## Current project status

- **Task:** binary classification, with supplementary unsupervised clustering.
- **Target:** `is_hit = 1` when Spotify `popularity >= 50`; otherwise `0`.
- **Raw data:** 114,000 rows and 20 data columns after removing the saved row
  index. The local CSV's original uploader and source URL were not preserved.
  Confirm provenance and the dataset's redistribution terms before publishing
  or redistributing it.
- **Latest generated data:** 113,392 rows after cleaning; the overall hit rate
  is about 25.9%.
- **Final model:** XGBoost, selected using validation F1.
- **Test-set results:** F1 0.641, precision 0.538, recall 0.791,
  ROC-AUC 0.858, PR-AUC 0.685, and accuracy 0.771.
- **App deployment:** live on [Streamlit Community Cloud](https://spotifytrack.streamlit.app/).
- **Written report/manual:** the technical report and user manual are available
  as PDFs under `reports/technical_report/` and `reports/user_manual/`.

The test metrics above are from the currently generated
`models/metadata.json`. Re-run the full pipeline to refresh model and report
artifacts after changing data, features, or settings.

## Project layout

```text
.
├── app/
│   ├── app.py                 Streamlit prediction and results application
│   └── assets/                Optional app assets
├── data/
│   ├── raw/                   Source dataset (ignored by Git)
│   ├── interim/               Cleaned dataset
│   └── processed/             Group-aware train, validation, and test splits
├── models/
│   ├── final_model.joblib     Selected trained model
│   ├── metadata.json          Final model metrics and run metadata
│   └── selected_features.json Feature names used by the final model
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_feature_extraction.ipynb
│   ├── 05_feature_selection.ipynb
│   ├── 06_feature_engineering.ipynb
│   ├── 07_model_training.ipynb
│   ├── 08_hyperparameter_tuning.ipynb
│   ├── 09_evaluation.ipynb
│   └── 10_clustering.ipynb
├── reports/
│   ├── figures/               EDA, evaluation, and clustering plots
│   ├── tuning/                Per-model cross-validation results
│   ├── technical_report/      Technical report PDF
│   ├── user_manual/           User manual PDF
│   ├── cleaning_log.json      Preprocessing row-count and quality log
│   └── *.csv                  Training, tuning, feature, evaluation, and
│                               clustering result tables
├── src/
│   ├── config.py              Shared paths and pipeline settings
│   ├── preprocessing.py       Cleaning and train/val/test splitting
│   ├── eda.py                 Exploratory data analysis
│   ├── feature_*.py           Feature extraction, selection, and engineering
│   ├── models.py / train.py   Model definitions and baseline training
│   ├── tune.py / select_final.py
│   │                          Hyperparameter tuning and final selection
│   ├── evaluate.py / clustering.py
│   │                          Evaluation and unsupervised clustering
│   ├── transformers.py        Custom preprocessing and feature transformers
│   ├── predict.py             Saved-model inference helpers
│   └── pipeline.py            End-to-end pipeline orchestration
├── tests/
│   └── test_preprocessing.py  Focused preprocessing and pipeline checks
├── "Project Requirement Document/"
│   └── ML_Project.pdf         Original project requirement document
├── run_pipeline.py            End-to-end workflow entry point
├── requirements.txt           Pinned runtime and app dependencies
├── requirements-dev.txt       Runtime plus notebook dependencies
└── README.md                  Project documentation
```

## Environment setup

The pinned package versions were validated in the project's Python 3.15.2
virtual environment. Use the same package versions when loading the saved
scikit-learn/joblib model.

### Windows PowerShell

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### macOS/Linux

```bash
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

`requirements.txt` contains the pinned packages needed for training and the
Streamlit app. `requirements-dev.txt` also installs Jupyter, ipykernel, and
Plotly for notebook work.

## Dataset setup

Place the CSV at:

```text
data/raw/spotify_tracks.csv
```

The raw dataset is excluded from Git. Do not edit the source CSV; preprocessing
creates cleaned and split files under `data/interim/` and `data/processed/`.
The code expects the Spotify Tracks Dataset columns, including `track_id`,
`popularity`, `track_genre`, the audio features, and the track metadata. Rows
with missing text fields receive `"unknown"`; invalid duration/tempo rows and
exact duplicate rows are removed. Distinct rows for the same track—including
rows carrying different genres—are retained.

The current cleaning log is in `reports/cleaning_log.json`. It records the
current run's row counts and notes that 10 track IDs have records on both sides
of the hit threshold.

## Run the project

From the project root, with the virtual environment active:

```powershell
python run_pipeline.py
```

This runs preprocessing, feature ranking and comparisons, baseline training,
hyperparameter tuning, final model selection/evaluation, and clustering. It
can take a while because it trains and compares multiple models.

For a reduced tuning budget and clustering sample:

```powershell
python run_pipeline.py --fast
```

The fast option still runs baseline and feature-stage training on the full
training split. Its tuning results are exploratory; use the full run for final
results.

To run the stages separately, execute the notebooks in order:

1. `01_data_understanding.ipynb`
2. `02_eda.ipynb`
3. `03_preprocessing.ipynb`
4. `04_feature_extraction.ipynb`
5. `05_feature_selection.ipynb`
6. `06_feature_engineering.ipynb`
7. `07_model_training.ipynb`
8. `08_hyperparameter_tuning.ipynb`
9. `09_evaluation.ipynb`
10. `10_clustering.ipynb`

Run the focused automated checks with:

```powershell
python -m unittest discover -s tests -v
```

## Data splitting and evaluation

The current processed data has 79,465 training rows, 16,938 validation rows,
and 16,989 test rows. Splitting is group-aware: all rows with the same
`track_id` are assigned to one partition. The proportions and hit rates are
approximately 70/15/15 and 25.9% in each partition.

Numeric and categorical imputers, clipping, scaling, encoders, and text
vectorization are fitted inside the training pipeline. Hyperparameter tuning
uses grouped cross-validation, so a track does not occur on both sides of a
CV fold. Models are selected using validation F1; the held-out test set is
evaluated only for the selected final model.

## Generated outputs

- `data/interim/clean.csv`
- `data/processed/train.csv`, `val.csv`, and `test.csv`
- `reports/baseline_results.csv`, `tuning_results.csv`,
  `feature_ranking.csv`, and `final_comparison.csv`
- `reports/tuning/` per-model CV results
- `reports/figures/` EDA, evaluation, and clustering figures
- `models/selected_features.json`, `final_model.joblib`, and `metadata.json`
- `reports/technical_report/Spotify_Hit_Prediction_Technical_Report.pdf`
- `reports/user_manual/Track_Intelligence_User_Manual.pdf`
- `Project Requirement Document/ML_Project.pdf`

The current saved model is about 0.55 MB. The final model and report artifacts
are generated by the pipeline and should be refreshed together before
deployment.

## Run the Streamlit app

After the pipeline has generated the model and metadata:

```powershell
streamlit run app/app.py
```

The **Predict** page accepts track metadata, genre, and audio characteristics
and returns the model's estimated probability of meeting the popularity
threshold. The **Model Results** page reads the generated evaluation reports.

## Deployment

The app is deployed on [Streamlit Community Cloud](https://spotifytrack.streamlit.app/).
Its entry point is `app/app.py` on the `main` branch.

To update or recreate the deployment, push the app, pinned `requirements.txt`,
saved model, metadata, and required reports to the Git remote, then select
`app/app.py` as the entry point. Keep the Cloud Python runtime compatible with
the versions used to train the saved model.

## Limitations

- Popularity is influenced by promotion, artist reach, playlists, and timing;
  audio and metadata alone cannot account for these factors.
- The model predicts a label derived from a historical popularity snapshot;
  it does not establish that audio characteristics cause a track to become a
  hit.
- Ten track IDs in the current cleaned data have records whose popularity
  values fall on different sides of the hit threshold. Group-aware splitting
  keeps each such track in one partition, but the source-data inconsistency
  remains.
- The original dataset uploader and source URL were not preserved.
