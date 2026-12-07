"""Section H results: metrics on the official test days, confusion matrix, feature maps.

Run: python -m src.vision.cnn_report (after the CNN has been trained).
"""
import json  # json: to write the metrics file

import matplotlib.pyplot as plt  # pyplot: the plotting commands
import numpy as np  # NumPy does the array maths
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # scikit-learn metrics: confusion matrix, precision, recall and F1

from src.data.dataset import load_dataset  # the data without the low-sun images
from src.data.labels import CLASSES  # CLASSES: the label names
from src.learning import plots  # plots: shared figure style and the save helper
from src.vision import cnn      # sets the TensorFlow environment before keras loads
import keras  # keras: needed to get the feature maps of the model

METRICS = plots.RESULTS / "cnn_metrics.json"  # the file where the metrics are written


def confusion(true, predicted):  # confusion matrix of true against predicted classes
    """Counts (3, 3): row = true class, column = predicted class."""
    return confusion_matrix(true, predicted, labels=[0, 1, 2])  # counts: rows are true classes, columns are predicted classes


def metrics(true, predicted):  # accuracy, precision, recall and F1 of the predictions
    """Accuracy, and precision, recall and F1 averaged over the three classes (macro)."""
    # KEY: precision: of the images called X, how many are X; recall: of the true X, how many found
    p, r, f, n = precision_recall_fscore_support(true, predicted, labels=[0, 1, 2], zero_division=0)
    return {  # return a dictionary of numbers:
        "accuracy": float((true == predicted).mean()),  # accuracy: the share of right predictions
        # KEY: macro average: every class counts the same, so the rare overcast days matter
        "precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f.mean()),
        "always_clear_accuracy": float((true == 2).mean()),  # accuracy of always saying clear: the share of images labelled 2
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),  # precision, recall and F1 of each class,
                             "images": int(n[i])} for i, name in enumerate(CLASSES)},  # and the number of images of each class
    }


def feature_maps(model, image):  # the feature maps of the first convolutional layer
    """Output of the first convolutional layer for one image: (62, 62, 16)."""
    layer = next(l for l in model.layers if isinstance(l, keras.layers.Conv2D))  # the first convolutional layer of the model
    # KEY: a feature map shows where in the image a filter found its pattern
    first = keras.Model(model.layers[0].input, layer.output)
    return first.predict(image[None], verbose=0)[0]  # predict on a batch of one image and take its feature maps


def plot_confusion(cm):  # draw the confusion matrix
    """Confusion matrix in percent of each true class, with the counts."""
    share = cm / cm.sum(axis=1, keepdims=True)  # each row divided by its total: the share of each true class
    fig, ax = plots.new_axes(width=5.4, height=4.6)  # new figure and axes in the shared style
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)  # draw the shares as a blue grid
    for i in range(3):  # for each true class (row)...
        for j in range(3):  # ...and each predicted class (column)
            ax.text(j, i, f"{share[i, j]:.0%}\n{cm[i, j]}", ha="center", va="center",  # write the share and the count in the cell
                    color="white" if share[i, j] > 0.5 else "#191919")  # white text on dark cells, dark text on light cells
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,  # tick labels with the class names
           xlabel="predicted", ylabel="true", title="CNN on the official test days")  # axis labels and the title
    ax.grid(False)  # no grid lines
    plots.save(fig, "confusion_matrix.png")  # save the figure in the results folder


def plot_feature_maps(model, image):  # draw the filters of the first layer and their feature maps
    """The 16 filters of the first layer (as colours) and their 16 maps for one image."""
    layer = next(l for l in model.layers if isinstance(l, keras.layers.Conv2D))  # the first convolutional layer of the model
    kernels = layer.get_weights()[0]                                   # (3, 3, 3, 16)
    # every filter is stretched to 0..1 on its own, so this shows its pattern, not its strength
    kernels = (kernels - kernels.min((0, 1, 2))) / np.ptp(kernels, axis=(0, 1, 2))  # scale each filter to the range 0 to 1
    maps = feature_maps(model, image)  # the feature maps of the image
    fig, axes = plt.subplots(4, 9, figsize=(11, 5), layout="constrained")  # a figure with a grid of 4 rows and 9 columns
    for ax in axes.flat:  # for each cell of the grid...
        ax.axis("off")  # ...hide its axes
    axes[0, 0].imshow(image), axes[0, 0].set_title("sky image", fontsize=9)  # show the sky image at the top left, with a title
    for k in range(16):  # for each of the 16 filters
        row, column = divmod(k, 8)  # its row and its column in the grid
        axes[row, column + 1].imshow(kernels[..., k])  # draw the filter as colours
        axes[row + 2, column + 1].imshow(maps[..., k], cmap="viridis")  # draw its feature map two rows below
        axes[row, column + 1].set_title(f"filter {k + 1}", fontsize=8)  # title of the filter
        axes[row + 2, column + 1].set_title(f"map {k + 1}", fontsize=8)  # title of the map
    fig.suptitle("First convolutional layer: the 16 filters (top) and their feature maps (bottom)")  # title of the whole figure
    plots.save(fig, "feature_maps.png")  # save the figure in the results folder


def main():  # evaluate the saved model on the test days
    """Evaluate the saved model on the test days, write the metrics and the two figures."""
    if not cnn.MODEL.exists():  # if there is no saved model...
        cnn.main()                                   # no saved model: train first
    model, test = cnn.load_model(), load_dataset()["test"]  # load the saved model and the test part
    predicted = cnn.predict(model, test.images)  # predict the class of every test image
    result = metrics(test.labels, predicted)  # accuracy, precision, recall and F1 of the predictions
    result.update(test_images=len(test.labels), test_days=len(np.unique(test.times.astype("datetime64[D]"))))  # add the number of test images and of test days
    METRICS.write_text(json.dumps(result, indent=2))  # write the metrics to results/cnn_metrics.json
    print(json.dumps(result, indent=2))  # print the metrics
    plot_confusion(confusion(test.labels, predicted))  # draw the confusion matrix
    partly = np.flatnonzero(test.labels == 1)  # indices of the partly cloudy test images
    plot_feature_maps(model, test.images[partly[len(partly) // 2]])  # draw the feature maps of the middle partly cloudy image


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
