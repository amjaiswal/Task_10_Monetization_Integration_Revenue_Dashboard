import joblib
import logging

from src.preprocess import preprocess_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def predict_sample():

    try:

        dataset = "data/breast_cancer.csv"

        X_train, X_test, y_train, y_test, scaler = preprocess_data(dataset)

        model = joblib.load("models/model.pkl")

        sample = X_test[0].reshape(1, -1)

        prediction = model.predict(sample)[0]

        probability = model.predict_proba(sample)[0]

        print("\n========== LIVE PREDICTION ==========\n")

        if prediction == 1:
            print("Prediction : Malignant")
        else:
            print("Prediction : Benign")

        print(f"Benign Probability    : {probability[0]:.4f}")
        print(f"Malignant Probability : {probability[1]:.4f}")

    except Exception as e:
        logging.error(e)


if __name__ == "__main__":
    predict_sample()