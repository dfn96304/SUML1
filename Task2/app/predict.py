from pathlib import Path

import joblib


MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
_model = joblib.load(MODEL_PATH)
_species = ("setosa", "versicolor", "virginica")


def predict(features):
    """Predict species from sepal length, sepal width, petal length, petal width."""
    prediction = _model.predict([features])[0]
    return _species[int(prediction)]
