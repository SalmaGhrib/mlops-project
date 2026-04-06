import os
from sklearn.datasets import load_breast_cancer

def generate_breast_cancer_dataset(output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    data = load_breast_cancer(as_frame=True)
    df = data.frame
    df.to_csv(output_path, index=False)

    print(f"Dataset Breast Cancer généré : {output_path}")
    print(f"Shape : {df.shape}")