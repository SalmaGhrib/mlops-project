import mlflow
import mlflow.sklearn

def setup_mlflow(config: dict):
    tracking_uri = config["tracking"]["uri"]
    experiment_name = config["tracking"]["experiment_name"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

def log_run(config: dict, model_name: str, model_params: dict, metrics: dict, trained_model):
    registry_model_name = config["registry"]["model_name"]
    framework = config["task"]["framework"]

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_params(model_params)

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        if framework == "sklearn":
            model_info = mlflow.sklearn.log_model(
                sk_model=trained_model,
                artifact_path="model",
                registered_model_name=registry_model_name
            )
        else:
            raise ValueError(f"Framework non supporté pour le logging : {framework}")

        return {
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri
        }