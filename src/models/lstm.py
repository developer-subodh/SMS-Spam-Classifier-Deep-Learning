


from keras.models import Sequential
from keras.layers import (
    Input,
    Embedding,
    LSTM,
    Dense,
    Dropout
)


def create_input_layer(max_length):
    return Input(shape=(max_length,))


def create_embedding_layer(vocab_size, embedding_dim):
    return Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim
    )


def create_lstm_layer(units):
    return LSTM(
        units=units,
        activation="tanh",
        recurrent_activation="sigmoid",
        return_sequences=False
    )


def create_classification_layers():
    return [
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ]


def build_lstm(
    vocab_size,
    max_length,
    embedding_dim=128,
    lstm_units=128
):

    model = Sequential([
        create_input_layer(max_length),

        create_embedding_layer(
            vocab_size,
            embedding_dim
        ),

        create_lstm_layer(lstm_units),

        *create_classification_layers()
    ])

    return model
