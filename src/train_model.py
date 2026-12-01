import os
import joblib
from sklearn.ensemble import RandomForestRegressor

from src.config.config import RANDOM_STATE


def train_model(X_train, y_train, model_path):
    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"model": model, "columns": list(X_train.columns)}, model_path)
    return model
