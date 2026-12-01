from src.data_preprocessing import preprocess_run
from src.feature_engineering import prepare_features
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.run_inference import run_inference
from src.config.config import MODEL_PATH, INFERENCE_INPUT_PATH, INFERENCE_OUTPUT_PATH
from src.utils.logger import get_logger

logger = get_logger("HousePricePipeline")


def main():
    logger.info("Starting House Price Regression Pipeline")

    df = preprocess_run()                                          # Step 1
    logger.info("Data preprocessing completed")

    X_train, X_test, y_train, y_test = prepare_features(df)        # Step 2
    logger.info("Features prepared and train/test split done")

    model = train_model(X_train, y_train, model_path=MODEL_PATH)   # Step 3
    logger.info(f"Model training and saving completed at {MODEL_PATH}")

    evaluate_model(model, X_test, y_test)                          # Step 4
    logger.info("Model evaluation completed")

    run_inference(MODEL_PATH, INFERENCE_INPUT_PATH, INFERENCE_OUTPUT_PATH)   # Step 5
    logger.info("Inference completed and predictions saved")
    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    main()
