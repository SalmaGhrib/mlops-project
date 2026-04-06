from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def get_sklearn_model(model_name: str, params: dict):
    params = params or {}

    if model_name == "decision_tree":
        return DecisionTreeRegressor(**params)

    if model_name == "random_forest":
        return RandomForestRegressor(**params)

    if model_name == "linear_regression":
        return LinearRegression(**params)

    if model_name == "gradient_boosting":
        return GradientBoostingRegressor(**params)

    if model_name == "logistic_regression":
        return LogisticRegression(**params)
        
    if model_name == "random_forest_classifier":
        return RandomForestClassifier(**params)


    raise ValueError(f"Modèle sklearn non supporté : {model_name}")