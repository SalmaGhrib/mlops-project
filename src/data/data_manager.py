import os
from src.data.data_loader import load_csv_data
from src.generators.california_housing_generator import generate_california_housing
from src.generators.iris_generator import generate_iris_dataset
from src.generators.breast_cancer_generator import generate_breast_cancer_dataset

def prepare_dataset(config: dict):
    data_cfg = config["data"]
    source_type = data_cfg["source_type"]
    path = data_cfg["path"]

    if source_type == "csv":
        return load_csv_data(path)

    if source_type == "generated":
        if not os.path.exists(path):
            generator_name = data_cfg["generator_name"]

            if generator_name == "california_housing":
                generate_california_housing(path)
            elif generator_name == "iris":
                generate_iris_dataset(path)
            elif generator_name == "breast_cancer":
                 generate_breast_cancer_dataset(path)    
            else:
                raise ValueError(f"Générateur non supporté : {generator_name}")

        return load_csv_data(path)

    raise ValueError(f"source_type non supporté : {source_type}")