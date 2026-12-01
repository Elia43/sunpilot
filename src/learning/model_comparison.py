"""Every model on the train, validation and official test days, next to always saying clear.

Writes results/model_comparison.csv. Run: python -m src.learning.model_comparison
(after the CNN has been trained). The NumPy models are trained again with their own files' settings and
seeds, so they are the same models; nothing is chosen from the test scores.
"""
import numpy as np
import pandas as pd

from src.data.dataset import load_dataset
from src.learning import gradient_descent, nn_numpy, perceptron, plots
from src.learning.features import clear_vs_cloudy, sky_inputs
from src.vision import cnn
from src.vision.cnn_report import metrics

OUT = plots.RESULTS / "model_comparison.csv"
PARTS = ("train", "val", "test")
TWO, THREE, BOTH = "clear vs. cloudy", "three classes", "both tasks"


def row(model, task, true, predicted):
    """One line of the table. true, predicted: {part: labels (n,)}. Macro F1 and recall for three classes."""
    out = dict(model=model, task=task)
    for part in PARTS:
        out[f"{part}_accuracy"] = round(float((true[part] == predicted[part]).mean()), 4)
    if task != TWO:
        # KEY: accuracy counts images, so clear decides it; macro F1 counts each class the same
        scores = metrics(true["test"], predicted["test"])
        out["test_macro_f1"] = round(scores["f1"], 4)
        for name, values in scores["per_class"].items():
            out["recall_" + name.replace(" ", "_")] = round(values["recall"], 4)
    return out


def pairs(flat):
    """[X, y, X, y, X, y] in the order of PARTS -> two dictionaries {part: X} and {part: y}."""
    return dict(zip(PARTS, flat[::2])), dict(zip(PARTS, flat[1::2]))


def compare():
    """The table: perceptron, sigmoid neuron, NumPy network, CNN and always clear."""
    X, y = pairs(clear_vs_cloudy(PARTS))
    w, b, _ = perceptron.train(X["train"], y["train"], epochs=perceptron.REAL_EPOCHS)
    rows = [row("perceptron", TWO, y, {p: perceptron.predict(X[p], w, b) for p in PARTS})]
    w, b, _ = gradient_descent.train(X["train"], y["train"], gradient_descent.LEARNING_RATES["good"])
    neuron = {p: (gradient_descent.forward(X[p], w, b) > 0.5).astype(int) for p in PARTS}
    rows.append(row("sigmoid neuron", TWO, y, neuron))

    X, y = pairs(sky_inputs(PARTS))
    params, _ = nn_numpy.train(nn_numpy.init_params(X["train"].shape[1]), X["train"], y["train"])
    network = {p: nn_numpy.forward(params, X[p])["probs"].argmax(axis=1) for p in PARTS}
    rows.append(row("NumPy network", THREE, y, network))

    data, model = load_dataset(), cnn.load_model()
    rows.append(row("CNN", THREE, y, {p: cnn.predict(model, data[p].images) for p in PARTS}))
    # KEY: always saying clear has the same accuracy on both tasks: the share of clear images
    rows.append(row("always clear", BOTH, y, {p: np.full(len(y[p]), 2) for p in PARTS}))
    return pd.DataFrame(rows)


def main():
    """Write and print the table."""
    table = compare()
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
