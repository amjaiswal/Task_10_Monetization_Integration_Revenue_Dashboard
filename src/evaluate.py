import os
import joblib
import logging
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay
)

from src.preprocess import preprocess_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def evaluate_model():

    try:

        dataset = "data/breast_cancer.csv"

        X_train, X_test, y_train, y_test, scaler = preprocess_data(dataset)

        model = joblib.load("models/model.pkl")

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        roc_auc = roc_auc_score(y_test, probabilities)

        cm = confusion_matrix(y_test, predictions)

        tn, fp, fn, tp = cm.ravel()

        false_positive_rate = fp / (fp + tn)

        print("\n========== MODEL EVALUATION ==========\n")

        print(f"Accuracy            : {accuracy:.4f}")
        print(f"Precision           : {precision:.4f}")
        print(f"Recall              : {recall:.4f}")
        print(f"False Positive Rate : {false_positive_rate:.4f}")
        print(f"ROC-AUC Score       : {roc_auc:.4f}")

        print("\nClassification Report\n")
        print(classification_report(y_test, predictions))

        os.makedirs("outputs", exist_ok=True)

        with open("outputs/metrics.txt", "w") as f:

            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall: {recall:.4f}\n")
            f.write(f"False Positive Rate: {false_positive_rate:.4f}\n")
            f.write(f"ROC-AUC Score: {roc_auc:.4f}\n\n")
            f.write(classification_report(y_test, predictions))

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)

        disp.plot()

        plt.savefig("outputs/confusion_matrix.png")

        plt.close()

        logging.info("Evaluation completed successfully.")

    except Exception as e:

        logging.error(e)


if __name__ == "__main__":

    evaluate_model()