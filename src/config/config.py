"""Central place for paths and column names. Change a path here, nowhere else."""

DATA_RAW_PATH = "data/raw/houses.csv"
DATA_CLEAN_PATH = "data/processed/clean_houses.csv"

MODEL_PATH = "models/random_forest.pkl"

INFERENCE_INPUT_PATH = "data/inference/new_houses.csv"
INFERENCE_OUTPUT_PATH = "outputs/predictions.csv"

TARGET_COL = "price_lkr_million"
NUMERIC_COLS = ["area_sqft", "bedrooms", "bathrooms", "age_years"]
CATEGORICAL_COLS = ["location"]
TEST_SIZE = 0.25
RANDOM_STATE = 42
