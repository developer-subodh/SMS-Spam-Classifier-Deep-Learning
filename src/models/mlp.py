
import tensorflow as tf

from keras.models import Sequential
from keras.layers import Input, Dense, Dropout


def build_mlp(input_dim):

    model = Sequential([

        # Input layer
        Input(shape=(input_dim,)),

        # Hidden layer 1
        Dense(256, activation="relu"),

        # Dropout
        Dropout(0.4),

        # Hidden layer 2
        Dense(128, activation="relu"),

        # Dropout
        Dropout(0.3),

        # Output layer
        Dense(1, activation="sigmoid")

    ])

    return model
