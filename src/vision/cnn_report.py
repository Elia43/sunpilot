"""Section H results: metrics on the official test days, confusion matrix, feature maps.

Run: python -m src.vision.cnn_report (after the CNN has been trained).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data.dataset import load_dataset
from src.data.labels import CLASSES
from src.learning import plots
from src.vision import cnn      # sets the TensorFlow environment before keras loads
import keras

METRICS = plots.RESULTS / "cnn_metrics.json"


def confusion(true, predicted):
    """Counts (3, 3): row = true class, column = predicted class."""
    return confusion_matrix(true, predicted, labels=[0, 1, 2])


def metrics(true, predicted):
    """Accuracy, and precision, recall and F1 averaged over the three classes (macro)."""
    # KEY: precision: of the images called X, how many are X; recall: of the true X, how many found
    p, r, f, n = precision_recall_fscore_support(true, predicted, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float((true == predicted).mean()),
        # KEY: macro average: every class counts the same, so the rare overcast days matter
        "precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f.mean()),
        "always_clear_accuracy": float((true == 2).mean()),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                             "images": int(n[i])} for i, name in enumerate(CLASSES)},
    }


def feature_maps(model, image):
    """Output of the first convolutional layer for one image: (62, 62, 16)."""
    layer = next(l for l in model.layers if isinstance(l, keras.layers.Conv2D))
    # KEY: a feature map shows where in the image a filter found its pattern
    first = keras.Model(model.layers[0].input, layer.output)
    return first.predict(image[None], verbose=0)[0]


def plot_confusion(cm):
    """Confusion matrix in percent of each true class, with the counts."""
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plots.new_axes(width=5.4, height=4.6)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{share[i, j]:.0%}\n{cm[i, j]}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "#191919")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="predicted", ylabel="true", title="CNN on the official test days")
    ax.grid(False)
    plots.save(fig, "confusion_matrix.png")


def plot_feature_maps(model, image):
    """The 16 filters of the first layer (as colours) and their 16 maps for one image."""
    layer = next(l for l in model.layers if isinstance(l, keras.layers.Conv2D))
    kernels = layer.get_weights()[0]                                   # (3, 3, 3, 16)
    # every filter is stretched to 0..1 on its own, so this shows its pattern, not its strength
    kernels = (kernels - kernels.min((0, 1, 2))) / np.ptp(kernels, axis=(0, 1, 2))
    maps = feature_maps(model, image)
    fig, axes = plt.subplots(4, 9, figsize=(11, 5), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(image), axes[0, 0].set_title("sky image", fontsize=9)
    for k in range(16):
        row, column = divmod(k, 8)
        axes[row, column + 1].imshow(kernels[..., k])
        axes[row + 2, column + 1].imshow(maps[..., k], cmap="viridis")
        axes[row, column + 1].set_title(f"filter {k + 1}", fontsize=8)
        axes[row + 2, column + 1].set_title(f"map {k + 1}", fontsize=8)
    fig.suptitle("First convolutional layer: the 16 filters (top) and their feature maps (bottom)")
    plots.save(fig, "feature_maps.png")


def main():
    """Evaluate the saved model on the test days, write the metrics and the two figures."""
    if not cnn.MODEL.exists():
        cnn.main()                                   # no saved model: train first
    model, test = cnn.load_model(), load_dataset()["test"]
    predicted = cnn.predict(model, test.images)
    result = metrics(test.labels, predicted)
    result.update(test_images=len(test.labels), test_days=len(np.unique(test.times.astype("datetime64[D]"))))
    METRICS.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    plot_confusion(confusion(test.labels, predicted))
    partly = np.flatnonzero(test.labels == 1)
    plot_feature_maps(model, test.images[partly[len(partly) // 2]])


if __name__ == "__main__":
    main()
