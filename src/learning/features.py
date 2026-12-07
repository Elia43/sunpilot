"""The two sky features used by the perceptron and gradient descent (E and F)."""
import numpy as np  # NumPy does the array maths

from src.data.dataset import load_dataset  # the data without the low-sun images

FEATURES = ["mean brightness", "red-to-blue ratio"]  # the names of the two features


def sky_features(images):  # the two features of each image
    """(n, 64, 64, 3) RGB uint8 -> (n, 2): mean brightness in 0..1, mean red / mean blue."""
    # KEY: clouds are grey or white (red close to blue), a clear sky is blue (red below blue)
    mean_rgb = images.reshape(len(images), -1, 3).mean(axis=1)                  # (n, 3)
    brightness = mean_rgb.mean(axis=1) / 255  # mean brightness, scaled to the range 0 to 1
    ratio = mean_rgb[:, 0] / mean_rgb[:, 2]  # ratio of the mean red to the mean blue
    return np.column_stack([brightness, ratio])  # put the two features side by side as two columns


def standardize(train, *others):  # standardize the training set and any other sets
    """z = (x - mean) / std, with mean and std of the training set only. Same shapes."""
    # KEY: both features get mean 0 and spread 1; validation uses the training statistics
    mean, std = train.mean(axis=0), train.std(axis=0)
    return [(x - mean) / std for x in (train, *others)]  # return each set standardized with the training mean and std


def shrink(images):  # a small version of each image
    """(n, 64, 64, 3) uint8 -> (n, 768): average every 4x4 block, divide by 255."""
    n = len(images)  # n = number of images
    blocks = images.reshape(n, 16, 4, 16, 4, 3).mean(axis=(2, 4))  # average every 4x4 block of pixels
    return (blocks / 255).reshape(n, -1)  # scale to the range 0 to 1 and flatten each image to one row


def sky_inputs(parts=("train", "val")):  # small image inputs for the parts asked for
    """Small images, centred on the training mean. Returns X, y of each part: X (n, 768), y (n,)."""
    data = load_dataset()  # the data after the low-sun cut
    mean = shrink(data["train"].images).mean(axis=0)  # the mean small image of the training part
    return [array for name in parts for array in (shrink(data[name].images) - mean, data[name].labels)]  # for each part: small images minus that mean, and the labels


def clear_vs_cloudy(parts=("train", "val")):  # standardized features and clear (1) or cloudy (0) labels
    """Standardized features and labels. Returns X, y of each part: X (n, 2), y (n,).

    y = 1 clear, 0 cloudy (partly cloudy and overcast together).
    """
    data = load_dataset()  # the data after the low-sun cut
    features = {name: sky_features(data[name].images) for name in {"train", *parts}}  # the features of the training part and of each part asked for
    out = []  # an empty list for the results
    for name in parts:  # for each part
        _, X = standardize(features["train"], features[name])  # standardize it with the training statistics and keep its values
        out += [X, (data[name].labels == 2).astype(int)]  # add its inputs and its labels: 1 for clear, 0 for cloudy
    return out  # return the list
