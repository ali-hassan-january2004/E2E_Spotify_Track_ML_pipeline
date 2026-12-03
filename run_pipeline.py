"""Run the whole pipeline in order (after putting the CSV in data/raw/).

    python run_pipeline.py            # full run
    python run_pipeline.py --fast     # reduced tuning budget and clustering sample

Notebooks 01-10 walk through the same steps one by one with explanations.
"""
import argparse

from src.clustering import run_clustering
from src.feature_selection import compare_subsets, rank_features, save_selected
from src.preprocessing import load_train_val, run_preprocessing
from src.select_final import run_final
from src.train import compare_feature_stages, run_baselines
from src.tune import run_tuning

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fast", action="store_true",
        help="use a smaller tuning budget and clustering sample (not final results)",
    )
    ap.add_argument("--k", type=int, default=12, help="numeric features to keep after selection")
    args = ap.parse_args()

    run_preprocessing()
    train, val = load_train_val()
    ranking = rank_features(train)
    print(compare_subsets(train, val, ranking).round(3))
    save_selected(ranking, args.k)
    print(compare_feature_stages().round(3))
    print(run_baselines().round(3).to_string())
    if args.fast:
        run_tuning(n_iter=3, cv=2, search_rows=5000)
    else:
        run_tuning()
    run_final()
    run_clustering(train, sample=3000 if args.fast else 20000)
    print("\nDone. Start the app with:  streamlit run app/app.py")
