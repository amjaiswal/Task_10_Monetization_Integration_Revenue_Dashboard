from flask import Flask, jsonify
import joblib
import numpy as np
import logging

from src.preprocess import preprocess_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

app = Flask(__name__)

MODEL_PATH = "models/model.pkl"


@app.route("/")
def home():
    return jsonify({
        "message": "Task 10 - Monetization Integration & Revenue Dashboard",
        "status": "Running"
    })


@app.route("/health")
def health():
    return jsonify({
        "status": "Healthy",
        "model_loaded": True
    })


@app.route("/predict")
def predict():

    try:

        model = joblib.load(MODEL_PATH)

        _, X_test, _, _, _ = preprocess_data(
            "data/breast_cancer.csv"
        )

        sample = X_test[0].reshape(1, -1)

        prediction = model.predict(sample)[0]

        probability = model.predict_proba(sample)[0]

        result = {
            "prediction": "Malignant" if prediction == 1 else "Benign",
            "benign_probability": round(float(probability[0]), 4),
            "malignant_probability": round(float(probability[1]), 4)
        }

        return jsonify(result)

    except Exception as e:

        logging.error(e)

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=True)