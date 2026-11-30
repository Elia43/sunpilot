"""Section H: a small Keras CNN that labels 64x64 sky images overcast, partly cloudy or clear.

Training takes a while, so run it in the background and keep the log:
    python -m src.vision.cnn > logs/cnn_train.log
It saves the network in models/sky_cnn.keras; src/vision/cnn_report.py measures it.
"""
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")        # hide TensorFlow's start-up messages
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")       # same rounding on every run

import keras
import numpy as np
from keras import layers

MODEL = Path(__file__).resolve().parents[2] / "models" / "sky_cnn.keras"
SEED, EPOCHS, BATCH_SIZE, PATIENCE = 0, 25, 64, 5


def build_model():
    """Three convolution + pooling blocks, then softmax over the three classes."""
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([
        layers.Input((64, 64, 3)),
        layers.Rescaling(1 / 255),
        # KEY: each filter is a 3x3 pattern that slides over the image; the same weights
        # everywhere, so a cloud is recognized wherever it is in the sky
        layers.Conv2D(16, 3, activation="relu"),
        # KEY: max pooling keeps the strongest answer of each 2x2 square and halves the size
        layers.MaxPooling2D(),
        # KEY: deeper layers combine small patterns (edges) into bigger ones (cloud shapes)
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        # KEY: dropout switches off random inputs while training, against overfitting
        layers.Dropout(0.4),
        # KEY: softmax turns three scores into the probabilities of the three sky classes
        layers.Dense(3, activation="softmax"),
    ])
    # KEY: cross-entropy loss with integer labels, minimised with Adam
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def train(X, y, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """Train with early stopping on the validation loss. Returns (model, history)."""
    model = build_model()
    # KEY: stop when the validation loss stops improving, and keep the best weights
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    run = model.fit(X, y, validation_data=(X_val, y_val), epochs=epochs, batch_size=batch_size,
                    callbacks=[stop], verbose=2)
    return model, run.history


def predict(model, images):
    """Most probable class of each image: (n, 64, 64, 3) uint8 -> (n,) of 0, 1, 2."""
    return model.predict(images, batch_size=256, verbose=0).argmax(axis=1)


def load_model():
    """The network saved by the training run."""
    return keras.models.load_model(MODEL)


def main():
    """Train on the sky images, save the model and print the train and validation accuracy."""
    from src.data.dataset import load_dataset
    data = load_dataset()
    train_part, val = data["train"], data["val"]
    # channels are reversed views of the file's BGR arrays; copy them once for Keras
    model, history = train(np.ascontiguousarray(train_part.images), train_part.labels,
                           np.ascontiguousarray(val.images), val.labels)
    MODEL.parent.mkdir(exist_ok=True)
    model.save(MODEL)
    best = int(np.argmin(history["val_loss"]))
    print(f"best epoch {best + 1}: train accuracy {history['accuracy'][best]:.3f}, "
          f"val accuracy {history['val_accuracy'][best]:.3f}")
    print(f"saved {MODEL.name} ({model.count_params():,} parameters)")


if __name__ == "__main__":
    main()
