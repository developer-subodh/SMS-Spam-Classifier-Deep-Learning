


import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "tfidf"

MAX_FEATURES = 5000


def preprocess_tfidf():

    print("\n========== TF-IDF PREPROCESSING ==========")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load datasets
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df["text"].astype(str)
    X_val = val_df["text"].astype(str)
    X_test = test_df["text"].astype(str)

    y_train = train_df["label"].to_numpy(dtype=np.int32)
    y_val = val_df["label"].to_numpy(dtype=np.int32)
    y_test = test_df["label"].to_numpy(dtype=np.int32)

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        lowercase=True,
        dtype=np.float32
    )

    # Fit only on training data
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # Transform validation and test data
    X_val_tfidf = vectorizer.transform(X_val)
    X_test_tfidf = vectorizer.transform(X_test)

    # Convert sparse matrices to dense arrays
    X_train_array = X_train_tfidf.toarray().astype(np.float32)
    X_val_array = X_val_tfidf.toarray().astype(np.float32)
    X_test_array = X_test_tfidf.toarray().astype(np.float32)

    # Save vectorizer
    joblib.dump(
        vectorizer,
        OUTPUT_DIR / "tfidf_vectorizer.pkl"
    )

    # Save processed data
    np.savez_compressed(
        OUTPUT_DIR / "tfidf_data.npz",
        X_train=X_train_array,
        X_val=X_val_array,
        X_test=X_test_array,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test
    )

    print("\nDataset Shapes:")

    print("X_train:", X_train_array.shape)
    print("X_val:", X_val_array.shape)
    print("X_test:", X_test_array.shape)

    print("\nVocabulary Size:")
    print(len(vectorizer.vocabulary_))

    print("\nSample TF-IDF Vector:")
    print(X_train_array[0][:20])

    print("\nTF-IDF preprocessing completed!")


if __name__ == "__main__":
    preprocess_tfidf()
