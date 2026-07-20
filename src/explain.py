import joblib
import logging
import pandas as pd

from src.preprocess import preprocess_data
from src.data_loader import load_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def explain_prediction():

    try:

        dataset = "data/breast_cancer.csv"

        df = load_data(dataset)

        df = df.drop(columns=["id"], errors="ignore")

        feature_names = df.drop("diagnosis", axis=1).columns

        X_train, X_test, y_train, y_test, scaler = preprocess_data(dataset)

        model = joblib.load("models/model.pkl")

        prediction = model.predict(X_test[0].reshape(1, -1))[0]

        probabilities = model.predict_proba(
            X_test[0].reshape(1, -1)
        )[0]

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        }).sort_values(
            by="Importance",
            ascending=False
        )

        print("\n========== EXPLAINABLE AI ==========\n")

        if prediction == 1:
            print("Prediction : Malignant")
        else:
            print("Prediction : Benign")

        print(f"\nConfidence : {max(probabilities)*100:.2f}%")

        print("\nTop 5 Important Features")

        print(importance.head(5).to_string(index=False))

        print("\nReason")

        if prediction == 1:
            print(
                "The model predicts Malignant because the sample "
                "contains feature patterns similar to malignant "
                "cases in the training data."
            )
        else:
            print(
                "The model predicts Benign because the sample "
                "contains feature patterns similar to benign "
                "cases in the training data."
            )

    except Exception as e:

        logging.error(e)


if __name__ == "__main__":

    explain_prediction()