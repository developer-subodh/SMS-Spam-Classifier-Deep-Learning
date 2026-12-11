

# import numpy as np
# import pandas as pd

# from pathlib import Path

# from sklearn.utils.class_weight import compute_class_weight

# from keras.optimizers import Adam
# from keras.losses import BinaryCrossentropy
# from keras.metrics import (
#     BinaryAccuracy,
#     Precision,
#     Recall
# )

# from keras.callbacks import (
#     EarlyStopping,
#     ReduceLROnPlateau
# )

# from src.models.cnn import build_cnn


# # Project paths
# DATA_PATH = Path("data/processed/sequences/processed_data.npz")
# MODEL_PATH = Path("saved_models/cnn_model.keras")
# HISTORY_PATH = Path("results/metrics/cnn_training_history.csv")


# # 1. Load sequence dataset
# def load_data(data_path=DATA_PATH):

#     with np.load(data_path) as data:

#         dataset = {
#             "X_train": data["X_train"],
#             "X_val": data["X_val"],
#             "X_test": data["X_test"],

#             "y_train": data["y_train"],
#             "y_val": data["y_val"],
#             "y_test": data["y_test"],

#             "vocab_size": int(data["vocab_size"]),
#             "max_length": int(data["max_length"])
#         }

#     return dataset


# # 2. Validate dataset
# def validate_data(dataset):

#     X_train = dataset["X_train"]
#     X_val = dataset["X_val"]
#     X_test = dataset["X_test"]

#     vocab_size = dataset["vocab_size"]
#     max_length = dataset["max_length"]

#     assert X_train.ndim == 2
#     assert X_val.ndim == 2
#     assert X_test.ndim == 2

#     assert X_train.shape[1] == max_length
#     assert X_val.shape[1] == max_length
#     assert X_test.shape[1] == max_length

#     assert X_train.min() >= 0
#     assert X_train.max() < vocab_size

#     assert set(np.unique(dataset["y_train"])).issubset({0, 1})

#     print("Dataset validation successful!")


# # 3. Calculate class weights
# def get_class_weights(y_train):

#     classes = np.unique(y_train)

#     weights = compute_class_weight(
#         class_weight="balanced",
#         classes=classes,
#         y=y_train
#     )

#     class_weights = {
#         int(cls): float(weight)
#         for cls, weight in zip(classes, weights)
#     }

#     return class_weights


# # 4. Build and compile CNN
# def create_cnn(vocab_size, max_length):

#     model = build_cnn(
#         vocab_size=vocab_size,
#         max_length=max_length,
#         embedding_dim=128,
#         filters=128,
#         kernel_size=5
#     )

#     model.compile(
#         optimizer=Adam(learning_rate=0.001),
#         loss=BinaryCrossentropy(),
#         metrics=[
#             BinaryAccuracy(name="accuracy"),
#             Precision(name="precision"),
#             Recall(name="recall")
#         ]
#     )

#     return model


# # 5. Create training callbacks
# def get_callbacks():

#     early_stopping = EarlyStopping(
#         monitor="val_loss",
#         patience=4,
#         restore_best_weights=True
#     )

#     reduce_lr = ReduceLROnPlateau(
#         monitor="val_loss",
#         factor=0.5,
#         patience=2,
#         min_lr=0.00001
#     )

#     return [early_stopping, reduce_lr]


# # 6. Train CNN
# def train_cnn(
#     model,
#     dataset,
#     epochs=30,
#     batch_size=32
# ):

#     class_weights = get_class_weights(dataset["y_train"])

#     history = model.fit(
#         dataset["X_train"],
#         dataset["y_train"],

#         validation_data=(
#             dataset["X_val"],
#             dataset["y_val"]
#         ),

#         epochs=epochs,
#         batch_size=batch_size,

#         class_weight=class_weights,
#         callbacks=get_callbacks(),

#         verbose=1
#     )

#     return history


# # 7. Save trained model
# def save_model(model, model_path=MODEL_PATH):

#     model_path = Path(model_path)
#     model_path.parent.mkdir(parents=True, exist_ok=True)

#     model.save(model_path)

#     print("Model saved:", model_path)


# # 8. Save training history
# def save_history(history, history_path=HISTORY_PATH):

#     history_path = Path(history_path)
#     history_path.parent.mkdir(parents=True, exist_ok=True)

#     history_df = pd.DataFrame(history.history)

#     history_df.to_csv(history_path, index=False)

#     print("Training history saved:", history_path)


# # 9. Complete training pipeline
# def run_training(
#     epochs=30,
#     batch_size=32,
#     data_path=DATA_PATH,
#     model_path=MODEL_PATH,
#     history_path=HISTORY_PATH
# ):

#     dataset = load_data(data_path)

#     validate_data(dataset)

#     model = create_cnn(
#         vocab_size=dataset["vocab_size"],
#         max_length=dataset["max_length"]
#     )

#     model.summary()

#     history = train_cnn(
#         model=model,
#         dataset=dataset,
#         epochs=epochs,
#         batch_size=batch_size
#     )

#     save_model(model, model_path)
#     save_history(history, history_path)

#     print("\nCNN training completed!")

#     print(
#         "Best Validation Accuracy:",
#         max(history.history["val_accuracy"])
#     )

#     print(
#         "Best Validation Loss:",
#         min(history.history["val_loss"])
#     )

#     return model, history, dataset


# # Run only when this file is executed directly
# if __name__ == "__main__":

#     model, history, dataset = run_training()



import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight

from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy
from keras.metrics import BinaryAccuracy, Precision, Recall
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

from src.models.cnn import build_cnn

from pathlib import Path

PROJECT_DIR = Path.cwd().parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "sequences" / "processed_data.npz"

MODEL_PATH = PROJECT_DIR / "saved_models" / "cnn_model.keras"

HISTORY_PATH = PROJECT_DIR / "results" / "metrics" / "cnn_training_history.csv"


# # Project paths
# DATA_PATH = Path("data/processed/sequences/processed_data.npz")
# MODEL_PATH = Path("saved_models/cnn_model.keras")
# HISTORY_PATH = Path("results/metrics/cnn_training_history.csv")


# Complete CNN Training Pipeline
def run_training(epochs=30, batch_size=32):

    # 1. Load Dataset
    with np.load(DATA_PATH) as data:

        X_train = data["X_train"]
        X_val = data["X_val"]
        X_test = data["X_test"]

        y_train = data["y_train"]
        y_val = data["y_val"]
        y_test = data["y_test"]

        vocab_size = int(data["vocab_size"])
        max_length = int(data["max_length"])

    print("Dataset Loaded Successfully!")

    # 2. Validate Dataset
    for X in [X_train, X_val, X_test]:

        assert X.ndim == 2, "Invalid input dimensions!"
        assert X.shape[1] == max_length, "Invalid sequence length!"
        assert X.min() >= 0, "Negative token ID found!"
        assert X.max() < vocab_size, "Token ID exceeds vocabulary!"

    for y in [y_train, y_val, y_test]:

        assert set(np.unique(y)).issubset({0, 1}), "Invalid labels!"

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)

    print("Dataset Validation Successful!")

    # 3. Calculate Class Weights
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }

    print("Class Weights:", class_weights)

    # 4. Build CNN Model
    model = build_cnn(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=128,
        filters=128,
        kernel_size=5
    )

    # 5. Compile Model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=BinaryCrossentropy(),
        metrics=[
            BinaryAccuracy(name="accuracy"),
            Precision(name="precision"),
            Recall(name="recall")
        ]
    )

    model.summary()

    # 6. Training Callbacks
    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001
        )

    ]

    # 7. Train CNN
    history = model.fit(
        X_train,
        y_train,

        validation_data=(X_val, y_val),

        epochs=epochs,
        batch_size=batch_size,

        class_weight=class_weights,
        callbacks=callbacks,

        verbose=1
    )

    # 8. Save Trained Model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model.save(MODEL_PATH)

    print("Model Saved:", MODEL_PATH)

    # 9. Save Training History
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    history_df = pd.DataFrame(history.history)

    history_df.to_csv(HISTORY_PATH, index=False)

    print("Training History Saved:", HISTORY_PATH)

    # 10. Training Results
    print("\n========== CNN TRAINING RESULTS ==========")

    print(
        "Best Validation Accuracy:",
        max(history.history["val_accuracy"])
    )

    print(
        "Best Validation Loss:",
        min(history.history["val_loss"])
    )

    print("\nCNN Training Completed Successfully!")

    return model, history, (X_test, y_test)


# Execute Training
if __name__ == "__main__":

    model, history, test_data = run_training()
