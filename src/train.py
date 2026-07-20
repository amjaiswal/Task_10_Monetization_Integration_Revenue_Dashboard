import os
import joblib
import logging
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from src.preprocess import preprocess_data
from src.data_loader import load_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def train_model():

    try:

        dataset = "data/breast_cancer.csv"

        X_train, X_test, y_train, y_test, scaler = preprocess_data(dataset)

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        os.makedirs("models", exist_ok=True)

        joblib.dump(model, "models/model.pkl")
        joblib.dump(scaler, "models/scaler.pkl")

        logging.info("Model saved successfully.")
        logging.info("Scaler saved successfully.")

        # Feature Importance
        df = load_data(dataset)
        df = df.drop(columns=["id"], errors="ignore")

        feature_names = df.drop("diagnosis", axis=1).columns

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        os.makedirs("outputs", exist_ok=True)

        importance.to_csv(
            "outputs/feature_importance.csv",
            index=False
        )

        print("\nTop 10 Important Features\n")
        print(importance.head(10))

    except Exception as e:
        logging.error(e)


if __name__ == "__main__":

    train_model()