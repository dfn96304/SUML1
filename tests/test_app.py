import json
import sys
from pathlib import Path

TASK2_DIR = Path(__file__).resolve().parent.parent / "Task2"
if str(TASK2_DIR) not in sys.path:
    sys.path.insert(0, str(TASK2_DIR))

from app.predict import predict

VALID_SPECIES = {"setosa", "versicolor", "virginica"}


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert isinstance(result, str)
    assert result in VALID_SPECIES


def test_model_metadata_has_required_fields():
    meta_path = TASK2_DIR / "app" / "model_meta.json"
    assert meta_path.exists(), "app/model_meta.json must exist"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["best_model"] in {"Random Forest", "Logistic Regression", "SVM", "KNN"}
    assert "accuracy" in meta["metrics"]
    assert "f1_macro" in meta["metrics"]
    assert isinstance(meta["mlflow_run_id"], str) and len(meta["mlflow_run_id"]) > 0
    assert isinstance(meta["version"], str) and len(meta["version"]) > 0
