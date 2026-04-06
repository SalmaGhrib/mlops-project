import os
from sklearn.datasets import fetch_california_housing

def generate_california_housing(output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    data = fetch_california_housing(as_frame=True)
    df = data.frame.rename(columns={"MedHouseVal": "median_house_value"})
    df.to_csv(output_path, index=False)

    print(f"Dataset généré : {output_path}")
    print(f"Shape : {df.shape}")