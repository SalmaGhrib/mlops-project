from mlflow import MlflowClient

def promote_best_model(config: dict, best_result: dict):
    client = MlflowClient(registry_uri=config["tracking"]["uri"])

    model_name = config["registry"]["model_name"]
    alias_name = config["registry"]["production_alias"]
    best_run_id = best_result["run_info"]["run_id"]

    versions = client.search_model_versions(f"name='{model_name}'")

    target_version = None
    for version in versions:
        if version.run_id == best_run_id:
            target_version = version.version
            break

    if target_version is None:
        raise ValueError("Impossible de retrouver la version du meilleur modèle dans le registry.")

    client.set_registered_model_alias(
        name=model_name,
        alias=alias_name,
        version=target_version
    )

    print(f"Alias '{alias_name}' pointé vers la version {target_version} du modèle '{model_name}'.")