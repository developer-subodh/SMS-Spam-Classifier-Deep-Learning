

import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Input dataset
INPUT_PATH = PROJECT_DIR / "data" / "processed" / "cleaned_spam.csv"

# Output directory
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

def split_dataset():

    print("\n========== DATA SPLITTING ==========")

    # Load cleaned dataset
    df = pd.read_csv(INPUT_PATH)

    # Features and target
    X = df["text"]
    y = df["label"]

    # First split: 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Second split: 15% validation, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    # Create DataFrames
    train_df = pd.DataFrame({
        "text": X_train,
        "label": y_train
    })

    val_df = pd.DataFrame({
        "text": X_val,
        "label": y_val
    })

    test_df = pd.DataFrame({
        "text": X_test,
        "label": y_test
    })

    # Reset indexes
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Save datasets
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    # Display results
    print("\nDataset Sizes:")

    print("Total:", len(df))
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    # Display class distribution
    for name, data in [
        ("TRAIN", train_df),
        ("VALIDATION", val_df),
        ("TEST", test_df)
    ]:

        print(f"\n{name} Class Distribution:")

        print(data["label"].value_counts())

        print("\nPercentage:")

        print(
            (data["label"].value_counts(normalize=True) * 100).round(2)
        )

    # Check overlap
    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])

    print("\n========== LEAKAGE CHECK ==========")

    print("Train-Val Overlap:", len(train_texts & val_texts))
    print("Train-Test Overlap:", len(train_texts & test_texts))
    print("Val-Test Overlap:", len(val_texts & test_texts))

    print("\nAll datasets saved successfully!")

if __name__ == "__main__":
    split_dataset()