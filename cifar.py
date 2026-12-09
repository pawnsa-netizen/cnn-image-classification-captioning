"""Train a controlled CIFAR-10 baseline and regularized residual CNN."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(.1),
    layers.RandomZoom(.1),
])

# Residual block definition
def residual_block(x, filters, stride=1, dropout_rate=0.0):
    shortcut = x

    # Convolutional layer 1
    x = layers.Conv2D(filters, kernel_size=3, strides=stride, padding='same',
                      kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(dropout_rate)(x)

    # Convolutional layer 2
    x = layers.Conv2D(filters, kernel_size=3, strides=1, padding='same',
                      kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)

    # Adjust shortcut dimensions if needed
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, kernel_size=1, strides=stride,
                                 kernel_initializer='he_normal')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    # Combine the main path and shortcut
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x

# Build the deep residual network
def build_model(regularized):
    inputs = layers.Input(shape=(32, 32, 3))
    x = data_augmentation(inputs) if regularized else inputs

    # Initial convolutional layer
    x = layers.Conv2D(64, kernel_size=3, strides=1, padding='same',
                      kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    # Residual blocks with increasing filters and strides
    x = residual_block(x, 64, stride=1, dropout_rate=0.1 if regularized else 0)
    x = residual_block(x, 128, stride=2, dropout_rate=0.2 if regularized else 0)
    x = residual_block(x, 256, stride=2, dropout_rate=0.3 if regularized else 0)
    x = residual_block(x, 512, stride=2, dropout_rate=0.4 if regularized else 0)

    # Global average pooling and final dense layer
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(10, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("runs/cifar"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (x, y), (xt, yt) = tf.keras.datasets.cifar10.load_data()
    y, yt = y.ravel(), yt.ravel()
    x = x.astype("float32") / 255
    xt = xt.astype("float32") / 255
    train, val = train_test_split(np.arange(len(y)), test_size=.1,
                                  stratify=y, random_state=42)
    for name, regularized in [("baseline", False), ("regularized", True)]:
        tf.keras.utils.set_random_seed(42)
        model = build_model(regularized)
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(weight_decay=1e-4 if regularized else 0),
            loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        checkpoint = args.out / f"{name}.keras"
        history = model.fit(x[train], y[train], validation_data=(x[val], y[val]),
                            epochs=args.epochs, batch_size=args.batch_size, callbacks=[
            callbacks.ModelCheckpoint(checkpoint, save_best_only=True),
            callbacks.ReduceLROnPlateau(patience=3),
            callbacks.EarlyStopping(patience=8),
        ]).history
        best = models.load_model(checkpoint)
        scores = best.evaluate(xt, yt, return_dict=True, verbose=0)
        (args.out / f"{name}.json").write_text(json.dumps({
            "history": history, "test": scores,
        }, indent=2))
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for ax, metric in zip(axes, ["loss", "accuracy"]):
            ax.plot(history[metric], label="Training")
            ax.plot(history[f"val_{metric}"], label="Validation")
            ax.set(xlabel="Epoch (zero-based)", ylabel=metric)
            ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / f"{name}.png")
        plt.close(fig)
        print(name, scores)


if __name__ == "__main__":
    main()
