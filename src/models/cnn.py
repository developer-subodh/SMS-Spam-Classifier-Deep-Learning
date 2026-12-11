


from keras.models import Sequential

from keras.layers import (
    Input,
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout
)


# 1. Create Input Layer
def create_input_layer(max_length):

    return Input(shape=(max_length,))


# 2. Create Embedding Layer
def create_embedding_layer(vocab_size, embedding_dim):

    return Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim
    )


# 3. Create Convolution Layer
def create_conv_layer(filters, kernel_size):

    return Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        activation="relu"
    )


# 4. Create Pooling Layer
def create_pooling_layer():

    return GlobalMaxPooling1D()


# 5. Create Classification Layers
def create_classification_layers():

    return [
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ]


# 6. Build Complete CNN Model
def build_cnn(
    vocab_size,
    max_length,
    embedding_dim=128,
    filters=128,
    kernel_size=5
):

    model = Sequential([

        create_input_layer(max_length),

        create_embedding_layer(
            vocab_size,
            embedding_dim
        ),

        create_conv_layer(
            filters,
            kernel_size
        ),

        create_pooling_layer(),

        *create_classification_layers()

    ])

    return model
