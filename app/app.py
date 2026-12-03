"""Streamlit app - Spotify Hit Prediction.
Run locally:  streamlit run app/app.py   (from the project root)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C                      # noqa: E402
from src.predict import load_model               # noqa: E402

st.set_page_config(page_title="Spotify Hit Predictor", page_icon="🎵", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_meta():
    p = C.MODELS_DIR / "metadata.json"
    return json.loads(p.read_text()) if p.exists() else {}


def show_csv(name, caption=None):
    p = C.REPORTS_DIR / name
    if p.exists():
        if caption:
            st.caption(caption)
        st.dataframe(pd.read_csv(p))
    else:
        st.info(f"{name} not found - run the training pipeline first.")


def show_figure(name, caption=None):
    p = C.FIGURES_DIR / name
    if p.exists():
        st.image(str(p), caption=caption)


meta = get_meta()
page = st.sidebar.radio("Navigate", [
    "Home", "Problem & Solution", "Dataset", "Data Analysis",
    "Model Results", "Predict", "About & Limitations"])
st.sidebar.markdown("---")
st.sidebar.caption("Spotify Hit Prediction - ML internship project")

# ------------------------------------------------------------------ Home
if page == "Home":
    st.title("🎵 Spotify Hit Predictor")
    st.write("A machine-learning app that estimates whether a song is likely to become a "
             "**hit** on Spotify, using its audio characteristics and basic metadata.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Final model", meta.get("model_name", "-"))
    tm = meta.get("test_metrics", {})
    c2.metric("Test F1 (hit class)", f"{tm.get('f1', 0):.2f}" if tm else "-")
    c3.metric("Test ROC-AUC", f"{tm.get('roc_auc', 0):.2f}" if tm else "-")
    st.info("Use **Predict** in the sidebar to try your own track.")

# ------------------------------------------------------- Problem & Solution
elif page == "Problem & Solution":
    st.header("Problem statement")
    st.write("Thousands of songs are released every day and it is hard for artists, labels and "
             "playlist curators to know in advance which tracks will become popular.")
    st.header("Proposed solution")
    st.write(f"A classification model learns from past Spotify tracks. A track counts as a "
             f"**hit** when its Spotify popularity score is at least **{meta.get('hit_threshold', C.HIT_THRESHOLD)}** "
             "(scale 0-100). The app predicts the probability that a new track is a hit.")
    st.header("Target users")
    st.write("Independent artists, music labels and playlist curators.")
    st.header("Machine-learning type")
    st.write("Binary classification with class imbalance (supported by an unsupervised clustering analysis).")

# ------------------------------------------------------------------ Dataset
elif page == "Dataset":
    st.header("Dataset information")
    st.write("**Source:** Spotify Tracks Dataset (Kaggle). Each row is a track with audio features "
             "and metadata; popularity (0-100) is used to create the hit label.")
    log_p = C.REPORTS_DIR / "cleaning_log.json"
    if log_p.exists():
        log = json.loads(log_p.read_text())
        st.json(log)
    st.markdown("""
| Feature | Meaning |
|---|---|
| danceability | How suitable the track is for dancing (0-1) |
| energy | Intensity and activity (0-1) |
| loudness | Overall loudness in dB |
| speechiness | Presence of spoken words (0-1) |
| acousticness | Confidence the track is acoustic (0-1) |
| instrumentalness | Likelihood of no vocals (0-1) |
| liveness | Presence of a live audience (0-1) |
| valence | Musical positiveness / mood (0-1) |
| tempo | Beats per minute |
| key, mode, time_signature | Musical structure |
| explicit | Whether lyrics are explicit |
| track_genre | Genre label |
""")

# ------------------------------------------------------------ Data analysis
elif page == "Data Analysis":
    st.header("Exploratory data analysis")
    figs = [("01_target_distribution.png", "Popularity and class balance"),
            ("04_correlation_heatmap.png", "Correlation between features"),
            ("05_features_by_class.png", "Audio features: hits vs non-hits"),
            ("07_genre_popularity.png", "Genre popularity"),
            ("cluster_pca.png", "Track clusters (PCA view)")]
    for f, cap in figs:
        show_figure(f, cap)
    show_csv("feature_ranking.csv", "Feature ranking (five selection methods)")

# ------------------------------------------------------------ Model results
elif page == "Model Results":
    st.header("Model comparison and evaluation")
    show_csv("final_comparison.csv", "Baseline vs optimized results for every algorithm")
    show_figure("baseline_vs_tuned_f1.png")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("final_confusion_matrix.png")
    with c2:
        show_figure("final_roc_pr.png")
    if meta:
        st.subheader("Final model on the unseen test set")
        st.json(meta.get("test_metrics", {}))

# ------------------------------------------------------------------ Predict
elif page == "Predict":
    st.header("Predict a track's hit potential")
    try:
        model = get_model()
    except Exception as e:                       # model missing / version mismatch
        st.error(f"Model could not be loaded: {e}")
        st.stop()

    genres = meta.get("genres", ["pop"])
    c1, c2, c3 = st.columns(3)
    with c1:
        track_name = st.text_input("Track name", "My New Song")
        artists = st.text_input("Artist(s) (separate with ;)", "Artist A")
        album = st.text_input("Album name", "My Album")
        genre = st.selectbox("Genre", genres, index=genres.index("pop") if "pop" in genres else 0)
        explicit = st.checkbox("Explicit lyrics")
        duration = st.slider("Duration (minutes)", 0.5, 10.0, 3.5, 0.1)
    with c2:
        danceability = st.slider("Danceability", 0.0, 1.0, 0.65)
        energy = st.slider("Energy", 0.0, 1.0, 0.70)
        valence = st.slider("Valence (positivity)", 0.0, 1.0, 0.50)
        speechiness = st.slider("Speechiness", 0.0, 1.0, 0.06)
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.20)
    with c3:
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.00)
        liveness = st.slider("Liveness", 0.0, 1.0, 0.15)
        loudness = st.slider("Loudness (dB)", -40.0, 5.0, -6.0)
        tempo = st.slider("Tempo (BPM)", 40.0, 220.0, 120.0)
        key = st.selectbox("Key (0=C ... 11=B)", list(range(12)), index=0)
        mode = st.selectbox("Mode (1=major, 0=minor)", [1, 0])
        time_sig = st.selectbox("Time signature", [3, 4, 5, 6, 7], index=1)

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([{
            "artists": artists, "album_name": album, "track_name": track_name,
            "duration_ms": duration * 60000, "danceability": danceability, "energy": energy,
            "loudness": loudness, "speechiness": speechiness, "acousticness": acousticness,
            "instrumentalness": instrumentalness, "liveness": liveness, "valence": valence,
            "tempo": tempo, "key": key, "mode": mode, "time_signature": time_sig,
            "explicit": int(explicit), "track_genre": genre}])[C.MODEL_INPUT_COLS]
        prob = float(model.predict_proba(row)[0, 1])
        st.subheader(f"Hit probability: {prob:.1%}")
        st.progress(min(max(prob, 0.0), 1.0))
        if prob >= 0.5:
            st.success("Likely a HIT: the audio profile resembles tracks that became popular.")
        else:
            st.warning("Not likely a hit: the profile is closer to less popular tracks.")

        st.subheader("How does your track compare?")
        hit = meta.get("hit_profile", {})
        non = meta.get("non_hit_profile", {})
        names = ["danceability", "energy", "speechiness", "acousticness",
                 "instrumentalness", "liveness", "valence"]
        if hit and non:
            comp = pd.DataFrame({
                "Your track": [row.iloc[0][n] for n in names],
                "Average hit": [hit[n] for n in names],
                "Average non-hit": [non[n] for n in names]}, index=names)
            st.bar_chart(comp)
        st.caption("This is a statistical estimate, not a guarantee. See 'About & Limitations'.")

# ------------------------------------------------------------- About
else:
    st.header("About & limitations")
    st.markdown("""
- Popularity depends on marketing, artist fame, playlists and timing, which are **not** in the audio data,
  so predictions are only an estimate.
- The model was trained on a fixed historical snapshot of Spotify tracks and does not learn automatically.
- Genre labels are taken from the dataset and may overlap.
- Do not use this app for financial or business decisions without additional evidence.
""")
    if meta:
        st.write("Model:", meta.get("model_name"), "| Trained on rows:", meta.get("n_train_rows"))
