from functools import lru_cache
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
import mlflow
import mlflow.pyfunc
import pandas as pd

app = FastAPI(
    title="MLOps Model API",
    description="API générique pour charger un modèle depuis MLflow Registry et faire des prédictions.",
    version="1.0.0"
)

MLFLOW_TRACKING_URI = "http://mlflow:5000"
MODEL_ALIAS = "production"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


@lru_cache(maxsize=32)
def load_model_by_name(model_name: str):
    model_uri = f"models:/{model_name}@{MODEL_ALIAS}"
    try:
        return mlflow.pyfunc.load_model(model_uri)
    except Exception as e:
        raise RuntimeError(
            f"Impossible de charger le modèle '{model_name}' avec l'alias '{MODEL_ALIAS}'. Détail: {str(e)}"
        )


@app.get("/")
def home():
    return {
        "message": "API démarrée avec succès",
        "tracking_uri": MLFLOW_TRACKING_URI,
        "model_alias_used": MODEL_ALIAS
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info/{model_name}")
def model_info(model_name: str):
    try:
        _ = load_model_by_name(model_name)
        return {
            "model_name": model_name,
            "alias": MODEL_ALIAS,
            "status": "loaded"
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/predict/{model_name}")
def predict(model_name: str, data: Dict[str, Any]):
    try:
        model = load_model_by_name(model_name)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    try:
        df = pd.DataFrame([data])
        prediction = model.predict(df)
        response = {
            "model_name": model_name,
            "model_alias": MODEL_ALIAS,
            "input": data,
            "prediction": prediction.tolist()
        }

        if model_name == "iris-logistic-regression-model":
            label_map = {0: "setosa", 1: "versicolor", 2: "virginica"}
            pred_class = int(prediction[0])
            response["prediction_class"] = pred_class
            response["prediction_label"] = label_map.get(pred_class, "unknown")

        if model_name == "breast-cancer-random-forest-model":
            label_map = {0: "malignant", 1: "benign"}
            pred_class = int(prediction[0])
            response["prediction_class"] = pred_class
            response["prediction_label"] = label_map.get(pred_class, "unknown")

        if model_name in {"random_forest-model", "gradient_boosting-model", "decision_tree-model"}:
            scaled_value = float(prediction[0])
            response["prediction_scaled"] = scaled_value
            response["prediction_dollars"] = scaled_value * 100000

        return response

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Erreur lors de la prédiction : {str(e)}"
        )