

import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

from pathlib import Path

from keras.src.legacy.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences


# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "sequences"

TOKENIZER_PATH = OUTPUT_DIR / "tokenizer.pkl"


# Configuration
MAX_WORDS = 10000
OOV_TOKEN = "[UNK]"


def load_data():

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    return train_df, val_df, test_df


def preprocess_data():

    print("\n========== TEXT PREPROCESSING ==========")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load datasets
    train_df, val_df, test_df = load_data()

    X_train = train_df["text"].astype(str).tolist()
    X_val = val_df["text"].astype(str).tolist()
    X_test = test_df["text"].astype(str).tolist()

    y_train = train_df["label"].to_numpy(dtype=np.int32)
    y_val = val_df["label"].to_numpy(dtype=np.int32)
    y_test = test_df["label"].to_numpy(dtype=np.int32)

    # Create tokenizer
    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token=OOV_TOKEN
    )

    # Fit only on training data
    tokenizer.fit_on_texts(X_train)

    # Convert text into integer sequences
    train_sequences = tokenizer.texts_to_sequences(X_train)
    val_sequences = tokenizer.texts_to_sequences(X_val)
    test_sequences = tokenizer.texts_to_sequences(X_test)

    # Calculate sequence length using training data
    lengths = [len(seq) for seq in train_sequences]

    MAX_LENGTH = max(
        1,
        int(np.percentile(lengths, 95))
    )

    # Padding
    X_train_pad = pad_sequences(
        train_sequences,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    X_val_pad = pad_sequences(
        val_sequences,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    X_test_pad = pad_sequences(
        test_sequences,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    # Save tokenizer
    with open(TOKENIZER_PATH, "wb") as file:
        pickle.dump(tokenizer, file)

    # Save preprocessing configuration
    np.savez_compressed(
        OUTPUT_DIR / "processed_data.npz",
        X_train=X_train_pad,
        X_val=X_val_pad,
        X_test=X_test_pad,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        max_length=MAX_LENGTH,
        vocab_size=MAX_WORDS
    )

    # Display results
    print("\nDataset Shapes:")

    print("X_train:", X_train_pad.shape)
    print("X_val:", X_val_pad.shape)
    print("X_test:", X_test_pad.shape)

    print("\nLabel Shapes:")

    print("y_train:", y_train.shape)
    print("y_val:", y_val.shape)
    print("y_test:", y_test.shape)

    print("\nVocabulary Information:")

    print("Unique words:", len(tokenizer.word_index))
    print("Maximum vocabulary:", MAX_WORDS)

    print("\nSequence Information:")

    print("Maximum sequence length:", MAX_LENGTH)

    print("\nSample Original Text:")
    print(X_train[0])

    print("\nSample Integer Sequence:")
    print(train_sequences[0])

    print("\nSample Padded Sequence:")
    print(X_train_pad[0])

    print("\nPreprocessing Completed Successfully!")


if __name__ == "__main__":
    preprocess_data()
