from src.training.metrics import (
    compute_regression_metrics,
    compute_classification_metrics
)

def evaluate_model(model, X_test, y_test, config):
    task_type = config["task"]["type"]

    y_pred = model.predict(X_test)

    if task_type == "regression":
        return compute_regression_metrics(y_test, y_pred)

    if task_type == "classification":
        return compute_classification_metrics(y_test, y_pred)

    raise ValueError(f"task_type non supporté : {task_type}")