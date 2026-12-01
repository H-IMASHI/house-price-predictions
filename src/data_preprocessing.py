from src.config.config import DATA_RAW_PATH, DATA_CLEAN_PATH, NUMERIC_COLS, TARGET_COL
from src.utils.io_utils import read_csv, save_csv


def preprocess_run():
    df = read_csv(DATA_RAW_PATH)
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET_COL])
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())
    df["location"] = df["location"].fillna("suburb")
    save_csv(df, DATA_CLEAN_PATH)
    return df
