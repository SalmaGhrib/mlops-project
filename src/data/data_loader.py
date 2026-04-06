import pandas as pd

def load_csv_data(path: str):
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Le dataset est vide : {path}")
    return df