import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.config import (CATEGORICAL_COLS, NUMERIC_COLS, RANDOM_STATE,
                               TARGET_COL, TEST_SIZE)


def encode(df):
    """One-hot encode the category columns and keep the numeric ones."""
    return pd.get_dummies(df[NUMERIC_COLS + CATEGORICAL_COLS], columns=CATEGORICAL_COLS)


def prepare_features(df):
    X = encode(df)
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
