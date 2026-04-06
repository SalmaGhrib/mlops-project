TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "house-price-training"
REGISTERED_MODEL_NAME = "house-price-decision-tree"

DATA_PATH = "data/housing.csv"
TARGET_COLUMN = "median_house_value"


MODEL_TYPE = "decision_tree"   # ou linear_regression, decision_tree, etc.

MODEL_PARAMS = {
    "random_state": 42,
    "max_depth": 5
}

TEST_SIZE = 0.4
RANDOM_STATE = 42


# Promotion automatique
PRIMARY_METRIC = "rmse"
PRIMARY_MODE = "min"      # min pour rmse, max pour accuracy/f1
SECONDARY_METRIC = "r2"
SECONDARY_MODE = "max"
PRODUCTION_ALIAS = "production"