"""The notebook's two models, plus a Transformer whose attention can see the prices."""

from __future__ import annotations

import keras
from keras import layers

STEPS = 5  # five days in, five days out


def lstm() -> keras.Model:
    return keras.Sequential([keras.Input((STEPS, 1)), layers.LSTM(200, activation="relu"),
                             layers.Dense(50, activation="relu"), layers.Dense(STEPS)])


def encoder(x, head_size=128, heads=4, ff_dim=2, dropout=0.1):
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.MultiHeadAttention(key_dim=head_size, num_heads=heads, dropout=dropout)(h, h)
    x = layers.Dropout(dropout)(h) + x
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.Dropout(dropout)(layers.Conv1D(ff_dim, 1, activation="relu")(h))
    return layers.Conv1D(x.shape[-1], 1)(h) + x


def notebook_transformer() -> keras.Model:
    """Blocks run on the single raw price feature. LayerNorm over one feature returns a constant,
    so attention and the feed-forward layers never see the input; only the skip path does."""
    inputs = keras.Input((STEPS, 1))
    x = inputs
    for _ in range(4):
        x = encoder(x)
    x = layers.GlobalAveragePooling1D(data_format="channels_first")(x)
    x = layers.Dropout(0.1)(layers.Dense(256, activation="relu")(x))
    return keras.Model(inputs, layers.Dense(STEPS)(x))


class Position(layers.Layer):
    def build(self, shape):
        self.table = self.add_weight(shape=shape[1:], initializer="random_normal", name="table")

    def call(self, x):
        return x + self.table


def transformer(width=32) -> keras.Model:
    """Same idea, with each day projected to 32 features and given a position first."""
    inputs = keras.Input((STEPS, 1))
    x = Position()(layers.Dense(width)(inputs))
    for _ in range(2):
        x = encoder(x, head_size=8, heads=4, ff_dim=64)
    x = layers.Flatten()(layers.LayerNormalization(epsilon=1e-6)(x))
    return keras.Model(inputs, layers.Dense(STEPS)(x))


MODELS = {"LSTM": lstm, "Transformer (notebook)": notebook_transformer, "Transformer (with embedding)": transformer}
