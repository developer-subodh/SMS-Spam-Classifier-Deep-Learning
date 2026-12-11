

# SMS Spam Classification Using Deep Learning

## Project Overview

This project focuses on classifying SMS messages into two categories:

- **Ham:** Legitimate messages
- **Spam:** Unwanted or promotional messages

The project explores multiple Deep Learning architectures and compares their classification performance.

## Models Implemented

- Multi-Layer Perceptron (MLP)
- Convolutional Neural Network (1D CNN)
- Simple Recurrent Neural Network (Simple RNN)
- Long Short-Term Memory (LSTM)

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Project Workflow

1. Dataset Inspection
2. Data Cleaning and Duplicate Removal
3. Stratified Train, Validation and Test Split
4. Text Tokenization and Padding
5. Feature Preparation
6. Model Architecture Development
7. Model Training
8. Model Evaluation
9. Performance Comparison

## Dataset

SMS Spam Collection Dataset.

The dataset contains legitimate and spam SMS messages. Refer to the original dataset source for download and licensing information.

## Validation Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| MLP | 97.93% | 92.63% | 90.72% | 91.67% |
| CNN | 98.84% | 96.81% | 93.81% | 95.29% |
| Simple RNN | Pending | Pending | Pending | Pending |
| LSTM | Pending | Pending | Pending | Pending |

## Test Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| MLP | Pending | Pending | Pending | Pending |
| CNN | Pending | Pending | Pending | Pending |
| Simple RNN | 88.63% | 52.50% | 87.50% | 65.62% |
| LSTM | 97.29% | 84.40% | 95.83% | 89.76% |

### Test Dataset Classification Summary

**Simple RNN**
- Ham: Precision 0.98, Recall 0.89, F1-score 0.93
- Spam: Precision 0.53, Recall 0.88, F1-score 0.66

**LSTM**
- Ham: Precision 0.99, Recall 0.97, F1-score 0.98
- Spam: Precision 0.84, Recall 0.96, F1-score 0.90

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Download the dataset and prepare the processed data using the project pipeline.
5. Run the training scripts from the project root.

Example:

```bash
python -m src.train_cnn
python -m src.train_rnn
python -m src.train_lstm
```

## Project Status

Work in progress. Additional Deep Learning architectures, performance comparison and documentation are planned.