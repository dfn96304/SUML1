import json
from pathlib import Path

import streamlit as st

from predict import predict

META_PATH = Path(__file__).resolve().parent / "model_meta.json"
MLFLOW_UI_URL = "http://localhost:5000"


def load_model_metadata() -> dict | None:
    if not META_PATH.exists():
        return None
    return json.loads(META_PATH.read_text(encoding="utf-8"))


st.title("Iris Species Predictor")
st.write("Enter the measurements of an iris flower in centimeters.")
st.write("Click Predict to see its predicted species.")

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, value=0.2, step=0.1)

if st.button("Predict", type="primary", width="stretch"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: {species.capitalize()}")

st.divider()
st.subheader("Model Metadata")

meta = load_model_metadata()
if meta is None:
    st.warning("Model metadata not found (`app/model_meta.json`). Run `python train_model.py` first.")
else:
    metrics = meta.get("metrics", {})
    accuracy = metrics.get("accuracy")
    f1_macro = metrics.get("f1_macro")
    registry_name = meta.get("registered_model_name", "IrisModel")
    registry_version = meta.get("registered_model_version")

    st.markdown(f"**Version:** `{meta.get('version', 'unknown')}`")
    st.markdown(f"**Best model:** `{meta.get('best_model', 'unknown')}`")
    st.markdown(f"**MLflow run:** `{meta.get('mlflow_run_id', 'unknown')}`")
    if registry_version is not None:
        st.markdown(f"**MLflow Registry:** `{registry_name}` (Version `{registry_version}`)")
    if accuracy is not None:
        st.markdown(f"**Accuracy:** `{accuracy:.4f}`")
    if f1_macro is not None:
        st.markdown(f"**F1-macro:** `{f1_macro:.4f}`")
    st.markdown(f"[Open MLflow UI]({MLFLOW_UI_URL})")
