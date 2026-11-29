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
