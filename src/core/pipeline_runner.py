from src.core.config_loader import load_config
from src.data.data_manager import prepare_dataset
from src.data.splitter import split_data
from src.models.model_factory import build_model
from src.preprocessing.pipeline_builder import build_pipeline
from src.training.trainer import train_model
from src.training.evaluator import evaluate_model
from src.tracking.mlflow_manager import setup_mlflow, log_run
from src.tracking.promote_model import promote_best_model

def run_pipeline(config_path: str):
    config = load_config(config_path)

    print("Chargement de la configuration...")
    setup_mlflow(config)

    print("Préparation du dataset...")
    df = prepare_dataset(config)

    print("Split des données...")
    X_train, X_test, y_train, y_test = split_data(df, config)

    print("Construction du modèle...")
    model_info = build_model(config)

    model_name = model_info["name"]
    model_params = model_info["params"]
    model = model_info["instance"]

    print(f"\n--- Entraînement du modèle : {model_name} ---")
    print(f"Params : {model_params}")

    pipeline = build_pipeline(model, X_train)
    trained_pipeline = train_model(pipeline, X_train, y_train)
    metrics = evaluate_model(trained_pipeline, X_test, y_test, config)

    print(f"Métriques : {metrics}")

    run_info = log_run(
        config=config,
        model_name=model_name,
        model_params=model_params,
        metrics=metrics,
        trained_model=trained_pipeline
    )

    result = {
        "model_name": model_name,
        "params": model_params,
        "metrics": metrics,
        "run_info": run_info
    }

    print("\n=== Modèle entraîné avec succès ===")
    print(f"Nom : {result['model_name']}")
    print(f"Params : {result['params']}")
    print(f"Métriques : {result['metrics']}")

    promote_best_model(config, result)