"""The two sky features used by the perceptron and gradient descent (E and F)."""
import numpy as np

from src.data.dataset import load_dataset

FEATURES = ["mean brightness", "red-to-blue ratio"]


def sky_features(images):
    """(n, 64, 64, 3) RGB uint8 -> (n, 2): mean brightness in 0..1, mean red / mean blue."""
    # KEY: clouds are grey or white (red close to blue), a clear sky is blue (red below blue)
    mean_rgb = images.reshape(len(images), -1, 3).mean(axis=1)                  # (n, 3)
    brightness = mean_rgb.mean(axis=1) / 255
    ratio = mean_rgb[:, 0] / mean_rgb[:, 2]
    return np.column_stack([brightness, ratio])


def standardize(train, *others):
    """z = (x - mean) / std, with mean and std of the training set only. Same shapes."""
    # KEY: both features get mean 0 and spread 1; validation uses the training statistics
    mean, std = train.mean(axis=0), train.std(axis=0)
    return [(x - mean) / std for x in (train, *others)]


def shrink(images):
    """(n, 64, 64, 3) uint8 -> (n, 768): average every 4x4 block, divide by 255."""
    n = len(images)
    blocks = images.reshape(n, 16, 4, 16, 4, 3).mean(axis=(2, 4))
    return (blocks / 255).reshape(n, -1)


def sky_inputs():
    """Small images, centred on the training mean. Returns X_train, y_train, X_val, y_val."""
    data = load_dataset()
    X_train, X_val = shrink(data["train"].images), shrink(data["val"].images)
    mean = X_train.mean(axis=0)
    return X_train - mean, data["train"].labels, X_val - mean, data["val"].labels


def clear_vs_cloudy():
    """Standardized features and labels. Returns X_train, y_train, X_val, y_val.

    y = 1 clear, 0 cloudy (partly cloudy and overcast together). X is (n, 2), y is (n,).
    """
    data = load_dataset()
    X_train, X_val = (sky_features(data[name].images) for name in ("train", "val"))
    X_train, X_val = standardize(X_train, X_val)
    return X_train, (data["train"].labels == 2).astype(int), X_val, (data["val"].labels == 2).astype(int)
