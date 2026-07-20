import os
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def validate_file(file_path):
    """
    Check whether the dataset file exists.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")


def validate_dataframe(df):
    """
    Validate loaded dataframe.
    """
    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isnull().sum().sum() > 0:
        logging.warning("Dataset contains missing values.")
    else:
        logging.info("No missing values found.")


def create_directory(directory):
    """
    Create directory if it does not exist.
    """
    os.makedirs(directory, exist_ok=True)


def save_dataframe(df, file_path):
    """
    Save dataframe as CSV.
    """
    df.to_csv(file_path, index=False)
    logging.info(f"File saved: {file_path}")


def load_csv(file_path):
    """
    Load CSV with validation.
    """
    validate_file(file_path)

    df = pd.read_csv(file_path)

    validate_dataframe(df)

    return df


def setup_logging():
    """
    Configure logging.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )


def print_header(title):
    """
    Print formatted section header.
    """
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)