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

st.markdown("""
<style>
:root {
    --ink: #172033;
    --muted: #657187;
    --accent: #18a878;
    --accent-dark: #087c59;
    --line: #e6eaf0;
}

.stApp {
    background: #f5f7fa;
    color: var(--ink);
    font-family: 'Segoe UI', 'Inter', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppViewContainer"] > .main .block-container {
    max-width: 1280px;
    padding-top: 2.4rem;
    padding-bottom: 4rem;
}
h1, h2, h3 {
    color: var(--ink);
    font-family: 'Segoe UI', 'Inter', sans-serif;
    letter-spacing: -0.035em;
}
h1 { font-weight: 800; }
h2, h3 { font-weight: 700; }
p, li, label { color: #48566b; }
[data-testid="stCaptionContainer"] { color: var(--muted); }

section[data-testid="stSidebar"] {
    background: #111a2b;
    border-right: 1px solid #202b3e;
}
section[data-testid="stSidebar"] * { color: #e6edf7; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #9eacc1;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 9px;
    padding: 0.4rem 0.55rem;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1d2b40;
}

[data-testid="stMetric"] {
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 5px 18px rgba(23, 32, 51, 0.035);
}
[data-testid="stMetricLabel"] p {
    color: var(--muted);
    font-size: 0.82rem;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: var(--ink);
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-weight: 700;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff;
    border-color: var(--line) !important;
    border-radius: 14px;
    box-shadow: 0 5px 18px rgba(23, 32, 51, 0.035);
}
div.stButton > button {
    border-radius: 9px;
    font-weight: 700;
    min-height: 2.8rem;
}
div.stButton > button[kind="primary"] {
    background: var(--accent);
    border-color: var(--accent);
}
div.stButton > button[kind="primary"]:hover {
    background: var(--accent-dark);
    border-color: var(--accent-dark);
}

.home-hero {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2rem;
    overflow: hidden;
    padding: 2.8rem 3rem;
    margin-bottom: 1.6rem;
    border: 1px solid #26384b;
    border-radius: 22px;
    background: linear-gradient(118deg, #142238 0%, #183b43 58%, #12634e 100%);
    color: #fff;
    box-shadow: 0 18px 45px rgba(20, 42, 57, 0.16);
}
.home-hero:after {
    position: absolute;
    top: -145px;
    right: 90px;
    width: 390px;
    height: 390px;
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 50%;
    box-shadow: 0 0 0 38px rgba(255,255,255,.025), 0 0 0 78px rgba(255,255,255,.02);
    content: "";
}
.hero-copy { position: relative; z-index: 1; max-width: 720px; }
.hero-eyebrow {
    margin-bottom: .85rem;
    color: #75e0b5;
    font-size: .73rem;
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
}
.hero-title {
    margin: 0 0 .65rem;
    color: #fff;
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-size: clamp(2.2rem, 4vw, 3.4rem);
    font-weight: 800;
    letter-spacing: -.055em;
    line-height: 1.08;
}
.hero-description {
    max-width: 610px;
    margin: 0;
    color: #c4d2df;
    font-size: 1.04rem;
    line-height: 1.7;
}
.hero-note {
    position: relative;
    z-index: 1;
    flex: 0 0 185px;
    padding: 1.1rem 1.25rem;
    border: 1px solid rgba(255,255,255,.18);
    border-radius: 14px;
    background: rgba(255,255,255,.08);
    color: #d7e6e8;
    font-size: .82rem;
    line-height: 1.6;
}
.hero-note strong {
    display: block;
    margin-bottom: .35rem;
    color: #fff;
    font-size: .95rem;
}
.section-kicker {
    margin: .2rem 0 .75rem;
    color: var(--muted);
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
}
@media (max-width: 700px) {
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding: 1.4rem 1rem 3rem;
    }
    .home-hero { align-items: flex-start; padding: 2rem 1.5rem; }
    .hero-note { display: none; }
}
@media (max-width: 1100px) {
    .home-hero { padding: 2.4rem; }
    .hero-note { display: none; }
    [data-testid="stMetricLabel"] p {
        font-size: 0.74rem;
        white-space: normal;
    }
    [data-testid="stMetricValue"] { font-size: 1.2rem; }
}
</style>
""", unsafe_allow_html=True)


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
st.sidebar.markdown("### 🎵 Track Intelligence")
st.sidebar.caption("SPOTIFY HIT PREDICTION")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "Home", "Problem & Solution", "Dataset", "Data Analysis",
    "Model Results", "Predict", "About & Limitations"])
st.sidebar.markdown("---")
st.sidebar.caption("An end-to-end machine learning project")

# ------------------------------------------------------------------ Home
if page == "Home":
    st.markdown("""
    <section class="home-hero">
      <div class="hero-copy">
        <div class="hero-eyebrow">Spotify track intelligence</div>
        <div class="hero-title">A closer look at<br>what makes a hit.</div>
        <p class="hero-description">
          Explore the data, review model performance, and estimate a track's hit
          potential from its audio profile.
        </p>
      </div>
      <div class="hero-note">
        <strong>Built for exploration</strong>
        Evidence-led insights from audio features and historical track data.
      </div>
    </section>
    """, unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Model at a glance</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Final model", meta.get("model_name", "-"))
    tm = meta.get("test_metrics", {})
    c2.metric("Test F1 (hit class)", f"{tm.get('f1', 0):.2f}" if tm else "-")
    c3.metric("Test ROC-AUC", f"{tm.get('roc_auc', 0):.2f}" if tm else "-")
    st.write("")
    st.markdown(
        "Use **Predict** in the sidebar to explore a track, or visit **Model Results** "
        "to see how the classifier performs."
    )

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
    st.header("Explore a track")
    st.write("Enter the track details and audio characteristics to estimate its hit potential.")
    try:
        model = get_model()
    except Exception as e:                       # model missing / version mismatch
        st.error(f"Model could not be loaded: {e}")
        st.stop()

    genres = meta.get("genres", ["pop"])
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### Track details")
            track_name = st.text_input("Track name", "My New Song")
            artists = st.text_input("Artist(s) (separate with ;)", "Artist A")
            album = st.text_input("Album name", "My Album")
            genre = st.selectbox("Genre", genres, index=genres.index("pop") if "pop" in genres else 0)
            explicit = st.checkbox("Explicit lyrics")
            duration = st.slider("Duration (minutes)", 0.5, 10.0, 3.5, 0.1)
    with c2:
        with st.container(border=True):
            st.markdown("#### Sound profile")
            danceability = st.slider("Danceability", 0.0, 1.0, 0.65)
            energy = st.slider("Energy", 0.0, 1.0, 0.70)
            valence = st.slider("Valence (positivity)", 0.0, 1.0, 0.50)
            speechiness = st.slider("Speechiness", 0.0, 1.0, 0.06)
            acousticness = st.slider("Acousticness", 0.0, 1.0, 0.20)
    with c3:
        with st.container(border=True):
            st.markdown("#### Rhythm & structure")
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
        st.markdown("---")
        result, explanation = st.columns([1, 2])
        with result:
            st.metric("Estimated hit probability", f"{prob:.1%}")
            st.progress(min(max(prob, 0.0), 1.0))
        with explanation:
            if prob >= 0.5:
                st.success("Likely a hit - the audio profile resembles tracks that became popular.")
            else:
                st.warning("Less likely to be a hit - the profile is closer to less popular tracks.")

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
