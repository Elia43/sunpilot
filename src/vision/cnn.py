"""Section H: a small Keras CNN that labels 64x64 sky images overcast, partly cloudy or clear.

Training takes a while, so run it in the background and keep the log:
    python -m src.vision.cnn > logs/cnn_train.log
It saves the network in models/sky_cnn.keras; src/vision/cnn_report.py measures it.
"""
import os  # os: to set environment variables before TensorFlow loads
from pathlib import Path  # Path: for the file path of the saved model

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")        # hide TensorFlow's start-up messages
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")       # same rounding on every run

import keras  # Keras: the library that builds and trains the CNN
import numpy as np  # NumPy for array helpers
from keras import layers  # layers: the building blocks of the network

MODEL = Path(__file__).resolve().parents[2] / "models" / "sky_cnn.keras"  # where the trained model is saved: models/sky_cnn.keras
SEED, EPOCHS, BATCH_SIZE, PATIENCE = 0, 25, 64, 5  # random seed, epochs, batch size and early stopping patience


def build_model():  # make the CNN and compile it
    """Three convolution + pooling blocks, then softmax over the three classes."""
    keras.utils.set_random_seed(SEED)  # fix the random seed, so the weights start the same every run
    model = keras.Sequential([  # a plain stack of layers, one after the other
        layers.Input((64, 64, 3)),  # input: 64 x 64 pixel images with 3 colour channels
        layers.Rescaling(1 / 255),  # divide the pixel values by 255, so they run from 0 to 1
        # KEY: each filter is a 3x3 pattern that slides over the image; the same weights
        # everywhere, so a cloud is recognized wherever it is in the sky
        layers.Conv2D(16, 3, activation="relu"),
        # KEY: max pooling keeps the strongest answer of each 2x2 square and halves the size
        layers.MaxPooling2D(),
        # KEY: deeper layers combine small patterns (edges) into bigger ones (cloud shapes)
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),  # pooling again: halves the size
        layers.Conv2D(64, 3, activation="relu"),  # third convolution: 64 filters of 3x3, with ReLU
        layers.MaxPooling2D(),  # pooling again: halves the size
        layers.Flatten(),  # flatten the feature maps into one long vector
        # KEY: dropout switches off random inputs while training, against overfitting
        layers.Dropout(0.4),
        # KEY: softmax turns three scores into the probabilities of the three sky classes
        layers.Dense(3, activation="softmax"),
    ])
    # KEY: cross-entropy loss with integer labels, minimised with Adam
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model  # return the compiled model


def train(X, y, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE):  # train the network; the validation images are used for early stopping
    """Train with early stopping on the validation loss. Returns (model, history)."""
    model = build_model()  # a fresh network
    # KEY: stop when the validation loss stops improving, and keep the best weights
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    run = model.fit(X, y, validation_data=(X_val, y_val), epochs=epochs, batch_size=batch_size,  # train in mini-batches and measure the validation data every epoch
                    callbacks=[stop], verbose=2)  # use early stopping and print one line per epoch
    return model, run.history  # return the model and the history of losses and accuracies


def predict(model, images):  # predict the class of every image
    """Most probable class of each image: (n, 64, 64, 3) uint8 -> (n,) of 0, 1, 2."""
    return model.predict(images, batch_size=256, verbose=0).argmax(axis=1)  # class with the highest probability for each image, in batches of 256


def load_model():  # load the trained network from the file
    """The network saved by the training run."""
    return keras.models.load_model(MODEL)  # read the saved model file


def main():  # run the whole section H
    """Train on the sky images, save the model and print the train and validation accuracy."""
    from src.data.dataset import load_dataset  # import the data loader here
    data = load_dataset()  # load the training and validation images and labels
    train_part, val = data["train"], data["val"]  # pick the training part and the validation part
    # channels are reversed views of the file's BGR arrays; copy them once for Keras
    model, history = train(np.ascontiguousarray(train_part.images), train_part.labels,  # train on contiguous copies of the training images and their labels
                           np.ascontiguousarray(val.images), val.labels)  # and the validation images and their labels
    MODEL.parent.mkdir(exist_ok=True)  # create the models folder if it is missing
    model.save(MODEL)  # save the trained network to the MODEL file
    best = int(np.argmin(history["val_loss"]))  # index of the epoch with the lowest validation loss
    print(f"best epoch {best + 1}: train accuracy {history['accuracy'][best]:.3f}, "  # print the best epoch and its train accuracy
          f"val accuracy {history['val_accuracy'][best]:.3f}")  # and its validation accuracy
    print(f"saved {MODEL.name} ({model.count_params():,} parameters)")  # print the file name and the number of parameters


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
