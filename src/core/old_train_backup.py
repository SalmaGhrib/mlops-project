import os
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split

from config import *
from data_loader import load_data
from model_factory import get_model
from preprocess import build_pipeline
from trainer import train_and_evaluate
from generate_dataset import main as generate_dataset


def dataset_missing_or_empty(path):
    if not os.path.exists(path):
        return True
    try:
        df = pd.read_csv(path)
        return df.empty
    except Exception:
        return True


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    if dataset_missing_or_empty(DATA_PATH):
        print(f"Dataset absent ou vide : {DATA_PATH}")
        print("Génération automatique du dataset...")
        generate_dataset()

    df = load_data(DATA_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"La colonne cible '{TARGET_COLUMN}' est introuvable dans le dataset.")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    model = get_model(MODEL_TYPE, MODEL_PARAMS)
    pipeline = build_pipeline(model)

    with mlflow.start_run(run_name=MODEL_TYPE):
        mlflow.log_param("model_type", MODEL_TYPE)
        mlflow.log_params(MODEL_PARAMS)

        trained_pipeline, rmse, r2 = train_and_evaluate(
            pipeline,
            X_train,
            X_test,
            y_train,
            y_test
        )

        mlflow.log_metric("rmse", rmse)

        if r2 is not None:
            mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(
            sk_model=trained_pipeline,
            name="model",
            registered_model_name=REGISTERED_MODEL_NAME
        )

        print("RMSE:", rmse)
        print("R2:", r2)

    from promote_model import main as promote_model
    print("\n--- Promotion automatique du meilleur modèle ---")
    promote_model()


if __name__ == "__main__":
    main()