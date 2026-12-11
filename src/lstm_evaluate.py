

import numpy as np
import pandas as pd

from pathlib import Path

from keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Project Paths
PROJECT_ROOT =  Path(r"D:\Classifier\Email_classifier")

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "sequences" / "processed_data.npz"
)

MODEL_PATH = PROJECT_ROOT / "saved_models" / "lstm_model.keras"

RESULT_PATH = (
    PROJECT_ROOT / "results" / "metrics" /
    "lstm_evaluation_results.csv"
)


# Complete LSTM Evaluation Pipeline
def evaluate_lstm():

    # 1. Load Test Dataset
    with np.load(DATA_PATH) as data:

        X_test = data["X_test"]
        y_test = data["y_test"]

    print("Test Dataset Loaded:", X_test.shape)

    # 2. Load Trained LSTM Model
    model = load_model(MODEL_PATH)

    print("\nLSTM Model Loaded Successfully!")

    # 3. Generate Predictions
    y_probability = model.predict(
        X_test,
        verbose=1
    ).ravel()

    y_pred = (y_probability >= 0.5).astype(int)

    # 4. Calculate Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # 5. Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    # 6. Classification Report
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Ham", "Spam"],
        zero_division=0
    )

    # 7. Display Evaluation Results
    print("\n========== LSTM EVALUATION RESULTS ==========")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    # 8. Save Evaluation Results
    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df = pd.DataFrame([{
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }])

    results_df.to_csv(
        RESULT_PATH,
        index=False
    )

    print("\nEvaluation Results Saved:", RESULT_PATH)

    # 9. Return Results
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "predictions": y_pred,
        "probabilities": y_probability
    }


# Run Evaluation
if __name__ == "__main__":

    evaluate_lstm()
