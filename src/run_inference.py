import joblib

from src.feature_engineering import encode
from src.utils.io_utils import read_csv, save_csv


def run_inference(model_path, input_path, output_path):
    saved = joblib.load(model_path)
    df = read_csv(input_path)
    X = encode(df).reindex(columns=saved["columns"], fill_value=0)
    df["predicted_price_lkr_million"] = saved["model"].predict(X).round(2)
    save_csv(df, output_path)
    return df
