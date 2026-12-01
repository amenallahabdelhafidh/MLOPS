"""
pipeline_prefect.py
-------------------
Prefect pipeline that automates the main steps of the project.

Flows:
    code      install dependencies, format, quality, security, unit tests
    train     prepare the data, train the model, save it
    evaluate  load the model and evaluate it
    predict   load the model and predict the cluster of the test patients
    all       code + prepare + train + save + evaluate
    api       start the FastAPI service (app.py)

Usage:
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
"""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

import numpy as np
from prefect import flow, task
from sklearn.preprocessing import StandardScaler

from model_pipeline import (
    DEFAULT_K,
    FEATURES,
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

HERE = Path(__file__).resolve().parent
# Only our own files are scanned (otherwise the venv would be scanned too)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(command):
    """Run a shell command in the project folder, print its output and
    return its exit code."""
    result = subprocess.run(  # nosec B603
        command, cwd=HERE, capture_output=True, text=True, check=False
    )
    print(result.stdout + result.stderr)
    return result.returncode


# --------------------------------------------------------------------------
# Tasks: code (install, format, quality, security, tests)
# --------------------------------------------------------------------------
@task(name="install-dependencies", log_prints=True)
def install_dependencies():
    """Install the packages listed in requirements.txt."""
    code = run_command(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )
    if code != 0:
        raise RuntimeError("pip install failed")


@task(name="format-code", log_prints=True)
def format_code():
    """Format our files with black."""
    code = run_command([sys.executable, "-m", "black", *CODE_FILES])
    if code != 0:
        raise RuntimeError("black failed")


@task(name="code-quality", log_prints=True)
def check_quality():
    """Check the code quality with flake8 (problems are reported, not fatal)."""
    code = run_command(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            "--extend-ignore=E203",
            *CODE_FILES,
        ]
    )
    print("flake8: no problem found" if code == 0 else "flake8: see problems above")


@task(name="code-security", log_prints=True)
def check_security():
    """Look for security issues with bandit (issues are reported, not fatal)."""
    code = run_command(
        [sys.executable, "-m", "bandit", "-q", "--skip", "B101", *CODE_FILES]
    )
    print("bandit: no issue found" if code == 0 else "bandit: see issues above")


@task(name="unit-tests", log_prints=True)
def run_tests():
    """Run the unit tests with pytest. The pipeline stops if a test fails."""
    code = run_command([sys.executable, "-m", "pytest", "-q", "pipeline_prefect.py"])
    if code != 0:
        raise RuntimeError("unit tests failed")


# --------------------------------------------------------------------------
# Example of unit tests (run by the "unit-tests" task with pytest)
# --------------------------------------------------------------------------
def make_blobs():
    """Three well-separated groups of random points with 20 features."""
    rng = np.random.RandomState(0)
    centers = rng.normal(0, 8, size=(3, len(FEATURES)))
    X = np.vstack([c + rng.normal(0, 1, size=(200, len(FEATURES))) for c in centers])
    rng.shuffle(X)
    return X[:480], X[480:]


def test_train_model():
    """train_model returns a fitted KMeans with 3 clusters."""
    Xtr, _ = make_blobs()
    km = train_model(Xtr, k=3)
    assert km.n_clusters == 3
    assert len(km.labels_) == len(Xtr)


def test_evaluate_model():
    """evaluate_model returns silhouette scores between -1 and 1."""
    Xtr, Xte = make_blobs()
    res = evaluate_model(train_model(Xtr, k=3), Xtr, Xte, verbose=False)
    assert -1 <= res["silhouette_train"] <= 1
    assert res["silhouette_train"] > 0.5


def test_save_and_load_model(tmp_path):
    """A saved model can be loaded and predicts the same clusters."""
    Xtr, Xte = make_blobs()
    km = train_model(Xtr, k=3)
    path = str(tmp_path / "model.joblib")
    save_model(km, StandardScaler().fit(Xtr), path)
    bundle = load_model(path)
    assert set(bundle) == {"kmeans", "scaler", "features"}
    assert (bundle["kmeans"].predict(Xte) == km.predict(Xte)).all()


# --------------------------------------------------------------------------
# Tasks: data and model (they call the functions of model_pipeline.py)
# --------------------------------------------------------------------------
@task(name="prepare-data", log_prints=True)
def prepare_data_task(data_path, scaler=None):
    """Load, clean, split and scale the data."""
    return prepare_data(data_path, scaler=scaler)


@task(name="train-model", log_prints=True)
def train_model_task(Xtr, k):
    """Train the KMeans model."""
    return train_model(Xtr, k)


@task(name="save-model", log_prints=True)
def save_model_task(km, scaler, model_path):
    """Save the model with joblib."""
    save_model(km, scaler, model_path)
    print(f"Model saved to {model_path}")


@task(name="load-model", log_prints=True)
def load_model_task(model_path):
    """Load a saved model."""
    return load_model(model_path)


@task(name="evaluate-model", log_prints=True)
def evaluate_model_task(km, Xtr, Xte):
    """Evaluate the model (silhouette score)."""
    return evaluate_model(km, Xtr, Xte)


@task(name="predict", log_prints=True)
def predict_task(km, Xte):
    """Predict the cluster of each test patient."""
    labels = km.predict(Xte)
    for cluster in sorted(set(labels)):
        print(f"Cluster {cluster}: {(labels == cluster).sum()} test patients")
    return labels


@task(name="start-api", log_prints=True)
def start_api_task(host="0.0.0.0", port=8000):  # nosec B104
    """Start the FastAPI service (app.py) with uvicorn. Stop it with Ctrl+C."""
    print(f"API running on http://{host}:{port}/docs (Ctrl+C to stop)")
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
        cwd=HERE,
        check=False,
    )


# --------------------------------------------------------------------------
# Flows
# --------------------------------------------------------------------------
@flow(name="code", log_prints=True)
def code_flow():
    """Dependencies, formatting, quality, security and unit tests."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def train_flow(data_path="diabetic_data.csv", model_path="model.joblib", k=DEFAULT_K):
    """Prepare the data, train the model and save it."""
    Xtr, _, _, _, scaler = prepare_data_task(data_path)
    km = train_model_task(Xtr, k)
    save_model_task(km, scaler, model_path)


@flow(name="evaluate", log_prints=True)
def evaluate_flow(data_path="diabetic_data.csv", model_path="model.joblib"):
    """Load the saved model and evaluate it."""
    bundle = load_model_task(model_path)
    Xtr, Xte, _, _, _ = prepare_data_task(data_path, scaler=bundle["scaler"])
    evaluate_model_task(bundle["kmeans"], Xtr, Xte)


@flow(name="predict", log_prints=True)
def predict_flow(data_path="diabetic_data.csv", model_path="model.joblib"):
    """Load the saved model and predict the cluster of the test patients."""
    bundle = load_model_task(model_path)
    _, Xte, _, _, _ = prepare_data_task(data_path, scaler=bundle["scaler"])
    predict_task(bundle["kmeans"], Xte)


@flow(name="all", log_prints=True)
def all_flow(data_path="diabetic_data.csv", model_path="model.joblib", k=DEFAULT_K):
    """Code checks, then prepare, train, save and evaluate."""
    code_flow()
    Xtr, Xte, _, _, scaler = prepare_data_task(data_path)
    km = train_model_task(Xtr, k)
    save_model_task(km, scaler, model_path)
    evaluate_model_task(km, Xtr, Xte)


@flow(name="api", log_prints=True)
def api_flow(host="0.0.0.0", port=8000):  # nosec B104
    """Start the FastAPI service that exposes /predict."""
    start_api_task(host, port)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main():
    """Read the command line and run the chosen flow."""
    parser = argparse.ArgumentParser(description="Prefect ML pipeline")
    parser.add_argument(
        "--flow",
        default="all",
        choices=["all", "train", "entrainement", "evaluate", "predict", "code", "api"],
        help="flow to run ('entrainement' is the same as 'train')",
    )
    parser.add_argument("--data", default="diabetic_data.csv")
    parser.add_argument("--model", default="model.joblib")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    args = parser.parse_args()

    if args.flow == "code":
        code_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow(args.data, args.model, args.k)
    elif args.flow == "evaluate":
        evaluate_flow(args.data, args.model)
    elif args.flow == "predict":
        predict_flow(args.data, args.model)
    elif args.flow == "api":
        api_flow()
    else:
        all_flow(args.data, args.model, args.k)


if __name__ == "__main__":
    main()
