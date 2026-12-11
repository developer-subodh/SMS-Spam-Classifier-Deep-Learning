

import pandas as pd
import re
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = PROJECT_DIR / "data" / "raw" / "spam.csv"

OUTPUT_PATH = PROJECT_DIR / "data" / "processed" / "cleaned_spam.csv"


def normalize_text(text):

    text = str(text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    # Convert to lowercase
    text = text.lower()

    return text


def clean_dataset():

    df = pd.read_csv(INPUT_PATH, encoding="latin-1")

    print("\n========== DATA CLEANING ==========")

    # Keep only required columns
    df = df[["v1", "v2"]].copy()

    # Remove missing values
    df = df.dropna(subset=["v1", "v2"])

    # Normalize text for duplicate detection
    df["text_norm"] = df["v2"].apply(normalize_text)

    # Remove empty messages
    df = df[df["text_norm"] != ""]

    # Check label conflicts before deduplication
    label_counts = df.groupby("text_norm")["v1"].nunique()
    conflict_count = (label_counts > 1).sum()

    print("\nConflicting Messages:", conflict_count)

    # Remove duplicate normalized messages
    df = df.drop_duplicates(
        subset=["text_norm"],
        keep="first"
    ).copy()

    # Encode labels
    df["label"] = df["v1"].map({
        "ham": 0,
        "spam": 1
    })

    # Remove original label column
    df = df.drop(columns=["v1"])

    # Rename columns
    df = df.rename(columns={
        "v2": "text"
    })

    # Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nOriginal Dataset Size:", 5572)
    print("Cleaned Dataset Size:", len(df))
    print("Duplicates Removed:", 5572 - len(df))

    print("\nFinal Label Distribution:")
    print(df["label"].value_counts())

    print("\nFinal Columns:")
    print(df.columns.tolist())

    print("\nSaved Dataset:", OUTPUT_PATH)

    return df


if __name__ == "__main__":
    clean_dataset()
