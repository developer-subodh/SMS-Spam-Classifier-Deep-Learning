


import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight

from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy
from keras.metrics import BinaryAccuracy, Precision, Recall

from keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

from src.models.lstm import build_lstm


# Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "sequences" / "processed_data.npz"
)

MODEL_PATH = PROJECT_ROOT / "saved_models" / "lstm_model.keras"

HISTORY_PATH = (
    PROJECT_ROOT / "results" / "metrics" /
    "lstm_training_history.csv"
)


# Load Dataset
def load_data(data_path=DATA_PATH):

    with np.load(data_path) as data:

        dataset = {
            "X_train": data["X_train"],
            "X_val": data["X_val"],
            "X_test": data["X_test"],

            "y_train": data["y_train"],
            "y_val": data["y_val"],
            "y_test": data["y_test"],

            "vocab_size": int(data["vocab_size"]),
            "max_length": int(data["max_length"])
        }

    return dataset


# Validate Dataset
def validate_data(dataset):

    X_train = dataset["X_train"]
    X_val = dataset["X_val"]
    X_test = dataset["X_test"]

    vocab_size = dataset["vocab_size"]
    max_length = dataset["max_length"]

    assert X_train.ndim == 2
    assert X_val.ndim == 2
    assert X_test.ndim == 2

    assert X_train.shape[1] == max_length
    assert X_val.shape[1] == max_length
    assert X_test.shape[1] == max_length

    assert X_train.min() >= 0
    assert X_train.max() < vocab_size

    for label_name in ["y_train", "y_val", "y_test"]:

        labels = dataset[label_name]

        assert set(np.unique(labels)).issubset({0, 1})
        assert len(labels) > 0

    print("Dataset validation successful!")


# Calculate Class Weights
def get_class_weights(y_train):

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    return {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }


# Create and Compile LSTM
def create_lstm(vocab_size, max_length):

    model = build_lstm(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=128,
        lstm_units=128
    )

    model.compile(
        optimizer=Adam(learning_rate=0.001),

        loss=BinaryCrossentropy(),

        metrics=[
            BinaryAccuracy(name="accuracy"),
            Precision(name="precision"),
            Recall(name="recall")
        ]
    )

    return model


# Training Callbacks
def get_callbacks():

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )

    return [early_stopping, reduce_lr]


# Train LSTM
def train_lstm(model, dataset, epochs=30, batch_size=32):

    class_weights = get_class_weights(
        dataset["y_train"]
    )

    history = model.fit(
        dataset["X_train"],
        dataset["y_train"],

        validation_data=(
            dataset["X_val"],
            dataset["y_val"]
        ),

        epochs=epochs,
        batch_size=batch_size,

        class_weight=class_weights,

        callbacks=get_callbacks(),

        verbose=1
    )

    return history


# Save Model
def save_model(model, model_path=MODEL_PATH):

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model.save(model_path)

    print("Model saved:", model_path)


# Save Training History
def save_history(history, history_path=HISTORY_PATH):

    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(history.history).to_csv(
        history_path,
        index=False
    )

    print("Training history saved:", history_path)


# Main Training Pipeline
def run_training(
    epochs=30,
    batch_size=32,
    data_path=DATA_PATH,
    model_path=MODEL_PATH,
    history_path=HISTORY_PATH
):

    dataset = load_data(data_path)

    validate_data(dataset)

    model = create_lstm(
        dataset["vocab_size"],
        dataset["max_length"]
    )

    model.summary()

    history = train_lstm(
        model,
        dataset,
        epochs=epochs,
        batch_size=batch_size
    )

    save_model(model, model_path)

    save_history(history, history_path)

    print("\nLSTM Training Completed!")

    print(
        "Best Validation Accuracy:",
        max(history.history["val_accuracy"])
    )

    print(
        "Best Validation Loss:",
        min(history.history["val_loss"])
    )

    return model, history, dataset


if __name__ == "__main__":

    model, history, dataset = run_training()
