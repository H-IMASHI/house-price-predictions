import numpy as np
from src.utils.logger import get_logger
from src.utils.metrics import regression_metrics

logger = get_logger("Evaluate")


def evaluate_model(model, X_test, y_test):
    scores = regression_metrics(y_test, model.predict(X_test))
    scores["mse"] = np.square(scores["rmse"])
    logger.info(f"MAE: {scores['mae']:.4f}")
    logger.info(f"MSE: {scores['mse']:.4f}")
    logger.info(f"RMSE: {scores['rmse']:.4f}")
    logger.info(f"R2: {scores['r2']:.4f}")
    
    return scores
