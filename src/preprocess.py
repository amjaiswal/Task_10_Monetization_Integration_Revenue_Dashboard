from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data


def preprocess_data(file_path):

    df = load_data(file_path)

    # Remove unnecessary columns
    df = df.drop(columns=["id"], errors="ignore")

    # Features and Target
    X = df.drop("diagnosis", axis=1)

    # Convert labels
    y = df["diagnosis"].map({"M": 1, "B": 0})

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":

    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        "data/breast_cancer.csv"
    )

    print("Training Samples :", X_train.shape)
    print("Testing Samples  :", X_test.shape)