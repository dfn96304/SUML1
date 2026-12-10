#!/usr/bin/env python
"""Train four Iris classifiers, track runs in MLflow, and register the winner."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent
APP_DIR = PROJECT_DIR / "app"
MODEL_OUTPUT_PATH = APP_DIR / "model.joblib"
META_OUTPUT_PATH = APP_DIR / "model_meta.json"

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"

RANDOM_STATE = 123
VALIDATION_SIZE = 0.20
EVAL_SPLIT_NAME = "validation_80_20_rs123"


def build_candidates() -> list[dict]:
    """Return the four candidate classifiers and their relevant logged parameters."""
    return [
        {
            "name": "Random Forest",
            "slug": "random_forest",
            "model": RandomForestClassifier(
                n_estimators=100,
                max_depth=4,
                random_state=RANDOM_STATE,
            ),
            "params": {
                "model_type": "RandomForestClassifier",
                "n_estimators": 100,
                "max_depth": 4,
                "random_state": RANDOM_STATE,
                "scaled": False,
                "eval_split": EVAL_SPLIT_NAME,
            },
            "skops_trusted_types": ["sklearn.tree._tree.Tree"],
        },
        {
            "name": "Logistic Regression",
            "slug": "logistic_regression",
            "model": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            C=1.0,
                            max_iter=200,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "params": {
                "model_type": "LogisticRegression",
                "C": 1.0,
                "max_iter": 200,
                "random_state": RANDOM_STATE,
                "scaled": True,
                "eval_split": EVAL_SPLIT_NAME,
            },
        },
        {
            "name": "SVM",
            "slug": "svm",
            "model": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(C=1.0, kernel="rbf")),
                ]
            ),
            "params": {
                "model_type": "SVC",
                "C": 1.0,
                "kernel": "rbf",
                "scaled": True,
                "eval_split": EVAL_SPLIT_NAME,
            },
        },
        {
            "name": "KNN",
            "slug": "knn",
            "model": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", KNeighborsClassifier(n_neighbors=5, weights="uniform")),
                ]
            ),
            "params": {
                "model_type": "KNeighborsClassifier",
                "n_neighbors": 5,
                "weights": "uniform",
                "scaled": True,
                "eval_split": EVAL_SPLIT_NAME,
            },
            "skops_trusted_types": [
                "sklearn.metrics._dist_metrics.EuclideanDistance64",
                "sklearn.neighbors._kd_tree.KDTree",
            ],
        },
    ]


def save_confusion_matrix_plot(
    y_true,
    y_pred,
    target_names,
    model_name: str,
    output_path: Path,
) -> None:
    """Create and save a confusion matrix PNG image."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = list(iris.target_names)

    # One reproducible 80/20 train/validation split shared by all four models
    # (preserves Delivery 1's test_size=0.20, random_state=123 split).
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results: list[dict] = []

    print(f"Tracking URI: {TRACKING_URI}")
    print(f"Experiment:   {EXPERIMENT_NAME}")
    print(f"Split:        {EVAL_SPLIT_NAME} (train={len(X_train)}, val={len(X_val)})\n")

    for candidate in build_candidates():
        name = candidate["name"]
        slug = candidate["slug"]
        model = candidate["model"]
        params = candidate["params"]

        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            metrics = {
                "accuracy": float(accuracy_score(y_val, y_pred)),
                "f1_macro": float(f1_score(y_val, y_pred, average="macro")),
                "precision_macro": float(precision_score(y_val, y_pred, average="macro")),
                "recall_macro": float(recall_score(y_val, y_pred, average="macro")),
            }

            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_val)
                metrics["roc_auc"] = float(
                    roc_auc_score(y_val, y_proba, multi_class="ovr", average="macro")
                )
                roc_auc_status = "calculated_ovr_macro"
            else:
                roc_auc_status = "not_calculated_no_predict_proba"

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    "version": PROJECT_VERSION,
                    "model_name": name,
                    "dataset": "iris",
                    "eval_split": EVAL_SPLIT_NAME,
                    "roc_auc_status": roc_auc_status,
                }
            )

            # Create per-run artifacts in an isolated temporary directory so runs
            # never overwrite each other's files before logging.
            with tempfile.TemporaryDirectory(prefix=f"iris_{slug}_") as tmp_dir:
                tmp_path = Path(tmp_dir)

                cm_path = tmp_path / f"{slug}_confusion_matrix.png"
                save_confusion_matrix_plot(y_val, y_pred, target_names, name, cm_path)
                mlflow.log_artifact(str(cm_path))

                report_path = tmp_path / f"{slug}_classification_report.txt"
                report_text = classification_report(
                    y_val, y_pred, target_names=target_names, digits=4
                )
                report_path.write_text(report_text, encoding="utf-8")
                mlflow.log_artifact(str(report_path))

                joblib_path = tmp_path / f"{slug}_model.joblib"
                joblib.dump(model, joblib_path)
                mlflow.log_artifact(str(joblib_path))

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=X_train[:2],
                skops_trusted_types=candidate.get("skops_trusted_types"),
            )

            run_id = run.info.run_id
            roc_display = (
                f"{metrics['roc_auc']:.4f}" if "roc_auc" in metrics else "N/A (no predict_proba)"
            )
            print(
                f"{name:20s} | acc={metrics['accuracy']:.4f} | "
                f"f1_macro={metrics['f1_macro']:.4f} | "
                f"roc_auc={roc_display} | run_id={run_id}"
            )

            results.append(
                {
                    "name": name,
                    "model": model,
                    "metrics": metrics,
                    "run_id": run_id,
                    "model_uri": model_info.model_uri,
                }
            )

    # Select the winning model automatically by highest validation F1-macro.
    winner = max(results, key=lambda item: item["metrics"]["f1_macro"])

    # Register ONLY the winning model in the MLflow Model Registry.
    registered_version = mlflow.register_model(
        model_uri=winner["model_uri"],
        name=REGISTERED_MODEL_NAME,
    )

    # Save the winning model and its metadata for Streamlit.
    APP_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner["model"], MODEL_OUTPUT_PATH)

    meta = {
        "best_model": winner["name"],
        "metrics": {k: round(v, 4) for k, v in winner["metrics"].items()},
        "mlflow_run_id": winner["run_id"],
        "mlflow_experiment": EXPERIMENT_NAME,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": str(registered_version.version),
        "eval_split": EVAL_SPLIT_NAME,
        "version": PROJECT_VERSION,
    }
    META_OUTPUT_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Verify the saved model loads and predicts cleanly before opening Streamlit.
    loaded_model = joblib.load(MODEL_OUTPUT_PATH)
    sample_pred = int(loaded_model.predict([[5.1, 3.5, 1.4, 0.2]])[0])

    print("\nSelected best model:")
    print(f"  Model:            {winner['name']}")
    print(f"  Validation F1:    {winner['metrics']['f1_macro']:.4f}")
    print(f"  Validation Acc:   {winner['metrics']['accuracy']:.4f}")
    print(f"  MLflow Run ID:    {winner['run_id']}")
    print(f"  Registry Model:   {REGISTERED_MODEL_NAME} (Version {registered_version.version})")
    print(f"  Saved model:      {MODEL_OUTPUT_PATH}")
    print(f"  Saved metadata:   {META_OUTPUT_PATH}")
    print(f"  Smoke test pred:  [5.1, 3.5, 1.4, 0.2] -> {target_names[sample_pred]}")


if __name__ == "__main__":
    main()
