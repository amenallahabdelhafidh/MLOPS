"""
main.py
-------
Runs the functions of model_pipeline.py from the command line.

Examples:
    python main.py --step train
    python main.py --step evaluate
    python main.py --step all
"""

import argparse

from model_pipeline import (
    DEFAULT_K,
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Care profiles of hospitalized diabetic patients (KMeans)"
    )
    parser.add_argument(
        "--data", default="diabetic_data.csv", help="path to diabetic_data.csv"
    )
    parser.add_argument(
        "--model", default="model.joblib", help="where the model is saved / loaded"
    )
    parser.add_argument(
        "--k", type=int, default=DEFAULT_K, help="number of clusters (default: 3)"
    )
    parser.add_argument(
        "--step",
        default="all",
        choices=["train", "evaluate", "all"],
        help="step to run",
    )
    args = parser.parse_args()

    if args.step in ("train", "all"):
        print("Preparing data...")
        Xtr, _, _, _, scaler = prepare_data(args.data)
        print(f"Training KMeans with k={args.k} on {len(Xtr)} patients...")
        km = train_model(Xtr, args.k)
        save_model(km, scaler, args.model)
        print(f"Model saved to {args.model}")

    if args.step in ("evaluate", "all"):
        print("Loading model...")
        bundle = load_model(args.model)
        Xtr, Xte, _, _, _ = prepare_data(args.data, scaler=bundle["scaler"])
        evaluate_model(bundle["kmeans"], Xtr, Xte)


if __name__ == "__main__":
    main()
