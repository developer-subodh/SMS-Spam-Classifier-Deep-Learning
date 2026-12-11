


import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight

from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.metrics import BinaryAccuracy, Precision, Recall

from src.models.mlp import build_mlp


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "tfidf" / "tfidf_data.npz"

MODEL_DIR = PROJECT_DIR / "saved_models"

RESULT_DIR = PROJECT_DIR / "results" / "metrics"


def train_mlp():

    print("\n========== MLP TRAINING ==========")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Load processed data
    data = np.load(DATA_PATH)

    X_train = data["X_train"]
    X_val = data["X_val"]

    y_train = data["y_train"]
    y_val = data["y_val"]

    print("\nTraining Data:", X_train.shape)
    print("Validation Data:", X_val.shape)

    # Calculate class weights
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = dict(zip(classes, weights))

    print("\nClass Weights:")
    print(class_weights)

    # Build model
    model = build_mlp(
        input_dim=X_train.shape[1]
    )

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),

        loss=BinaryCrossentropy(),

        metrics=[
            BinaryAccuracy(name="accuracy"),
            Precision(name="precision"),
            Recall(name="recall")
        ]
    )

    print("\nModel Architecture:")
    model.summary()

    # Callbacks
    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )

    ]

    # Train model
    history = model.fit(

        X_train,
        y_train,

        validation_data=(X_val, y_val),

        epochs=30,

        batch_size=32,

        class_weight=class_weights,

        callbacks=callbacks,

        verbose=1

    )

    # Save best model
    model_path = MODEL_DIR / "mlp_model.keras"

    model.save(model_path)

    # Save training history
    history_df = pd.DataFrame(history.history)

    history_df.to_csv(
        RESULT_DIR / "mlp_training_history.csv",
        index=False
    )

    print("\nTraining Completed!")

    print("\nModel Saved:", model_path)

    print(
        "History Saved:",
        RESULT_DIR / "mlp_training_history.csv"
    )


if __name__ == "__main__":
    train_mlp()
