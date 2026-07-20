import os
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_data(file_path):
    """
    Load dataset with validation and error handling.
    """

    try:
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        # Load CSV
        df = pd.read_csv(file_path)

        # Check empty dataset
        if df.empty:
            raise ValueError("Dataset is empty.")

        logging.info(f"Dataset loaded successfully.")
        logging.info(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

        # Missing values
        missing = df.isnull().sum().sum()

        if missing > 0:
            logging.warning(f"Missing values found: {missing}")
        else:
            logging.info("No missing values found.")

        return df

    except Exception as e:
        logging.error(f"Error loading dataset: {e}")
        raise


if __name__ == "__main__":

    dataset_path = "data/breast_cancer.csv"

    df = load_data(dataset_path)

    print(df.head())

    print("\nDataset Shape:", df.shape)