from src.models.sklearn_factory import get_sklearn_model

def build_model(config: dict):
    framework = config["task"]["framework"]
    model_cfg = config["model"]

    model_name = model_cfg["name"]
    params = model_cfg.get("params", {})

    if framework == "sklearn":
        instance = get_sklearn_model(model_name, params)
    else:
        raise ValueError(f"Framework non supporté : {framework}")

    return {
        "name": model_name,
        "params": params,
        "instance": instance
    }