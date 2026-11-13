from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "credit_default.csv"


def prepare_data():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["DEFAULT"])
    y = df["DEFAULT"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True).mul(100).round(2))
