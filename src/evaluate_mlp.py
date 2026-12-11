


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

from keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "tfidf" / "tfidf_data.npz"

MODEL_PATH = PROJECT_DIR / "saved_models" / "mlp_model.keras"

HISTORY_PATH = PROJECT_DIR / "results" / "metrics" / "mlp_training_history.csv"

METRICS_DIR = PROJECT_DIR / "results" / "metrics"

PLOTS_DIR = PROJECT_DIR / "results" / "plots"


def evaluate_mlp():

    print("\n========== MLP EVALUATION ==========")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load validation data
    data = np.load(DATA_PATH)

    X_val = data["X_val"]
    y_val = data["y_val"]

    # Load trained model
    model = load_model(MODEL_PATH)

    # Predict probabilities
    probabilities = model.predict(X_val, verbose=0).ravel()

    # Convert probabilities into classes
    y_pred = (probabilities >= 0.5).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, zero_division=0
    )

    print("\n========== PERFORMANCE METRICS ==========")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    # Classification report
    report = classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["Ham", "Spam"],
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)

    # Save classification report
    with open(
        METRICS_DIR / "mlp_validation_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])

    print("\nConfusion Matrix:")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Ham", "Spam"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("MLP Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "mlp_confusion_matrix.png",
        dpi=300
    )

    plt.show()

    # Training history graphs
    history = pd.read_csv(HISTORY_PATH)

    # Loss graph
    plt.figure(figsize=(8, 5))

    plt.plot(history["loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")

    plt.title("MLP Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "mlp_loss.png",
        dpi=300
    )

    plt.show()

    # Accuracy graph
    plt.figure(figsize=(8, 5))

    plt.plot(history["accuracy"], label="Training Accuracy")
    plt.plot(history["val_accuracy"], label="Validation Accuracy")

    plt.title("MLP Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "mlp_accuracy.png",
        dpi=300
    )

    plt.show()

    print("\nEvaluation Completed Successfully!")

    print("\nResults saved in:", METRICS_DIR)
    print("Plots saved in:", PLOTS_DIR)


if __name__ == "__main__":
    evaluate_mlp()
