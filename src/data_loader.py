

import pandas as pd
from pathlib import Path


# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATASET_PATH = PROJECT_DIR / "data" / "raw" / "spam.csv"


def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(
        DATASET_PATH,
        encoding="latin-1"
    )

    print("\n========== DATASET LOADED ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nDataset Information:")
    df.info()

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nLabel Distribution:")
    print(df["v1"].value_counts())

    return df


if __name__ == "__main__":
    df = load_dataset()
