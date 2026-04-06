from sklearn.model_selection import train_test_split

def split_data(df, config):
    target_column = config["data"]["target_column"]
    test_size = config["split"]["test_size"]
    random_state = config["split"]["random_state"]

    if target_column not in df.columns:
        raise ValueError(f"Colonne cible introuvable : {target_column}")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )