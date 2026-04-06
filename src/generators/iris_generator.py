import os
from sklearn.datasets import load_iris

def generate_iris_dataset(output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    data = load_iris(as_frame=True)
    df = data.frame

    df.to_csv(output_path, index=False)

    print(f"Dataset Iris généré : {output_path}")
    print(f"Shape : {df.shape}")