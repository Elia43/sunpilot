"""Every model on the train, validation and official test days, next to always saying clear.

Writes results/model_comparison.csv. Run: python -m src.learning.model_comparison
(after the CNN has been trained). The NumPy models are trained again with their own files' settings and
seeds, so they are the same models; nothing is chosen from the test scores.
"""
import numpy as np  # NumPy does the array maths
import pandas as pd  # pandas: builds and saves the results table

from src.data.dataset import load_dataset  # the data without the low-sun images
from src.learning import gradient_descent, nn_numpy, perceptron, plots  # the models of sections E, F and G, and the plots helper
from src.learning.features import clear_vs_cloudy, sky_inputs  # features and labels for the two tasks
from src.vision import cnn  # cnn: the trained sky network
from src.vision.cnn_report import metrics  # metrics: accuracy, precision, recall and macro F1

OUT = plots.RESULTS / "model_comparison.csv"  # the table that is written: results/model_comparison.csv
PARTS = ("train", "val", "test")  # the three parts of the data
TWO, THREE, BOTH = "clear vs. cloudy", "three classes", "both tasks"  # names of the task types, used in the table


def row(model, task, true, predicted):  # one table row for one model
    """One line of the table. true, predicted: {part: labels (n,)}. Macro F1 and recall for three classes."""
    out = dict(model=model, task=task)  # start the row with the model and task names
    for part in PARTS:  # for each of the three parts
        out[f"{part}_accuracy"] = round(float((true[part] == predicted[part]).mean()), 4)  # accuracy on this part, rounded to 4 decimals
    if task != TWO:  # only for the tasks with three classes
        # KEY: accuracy counts images, so clear decides it; macro F1 counts each class the same
        scores = metrics(true["test"], predicted["test"])
        out["test_macro_f1"] = round(scores["f1"], 4)  # macro F1 on the test part
        for name, values in scores["per_class"].items():  # for each class
            out["recall_" + name.replace(" ", "_")] = round(values["recall"], 4)  # recall of this class on the test part
    return out  # return the row


def pairs(flat):  # split a flat list into inputs by part and labels by part
    """[X, y, X, y, X, y] in the order of PARTS -> two dictionaries {part: X} and {part: y}."""
    return dict(zip(PARTS, flat[::2])), dict(zip(PARTS, flat[1::2]))  # return the two dictionaries: inputs by part, labels by part


def compare():  # build the table of all models
    """The table: perceptron, sigmoid neuron, NumPy network, CNN and always clear."""
    X, y = pairs(clear_vs_cloudy(PARTS))  # inputs and labels of the clear-vs-cloudy task
    w, b, _ = perceptron.train(X["train"], y["train"], epochs=perceptron.REAL_EPOCHS)  # train the perceptron on the training part
    rows = [row("perceptron", TWO, y, {p: perceptron.predict(X[p], w, b) for p in PARTS})]  # table row: predictions of the perceptron on every part
    w, b, _ = gradient_descent.train(X["train"], y["train"], gradient_descent.LEARNING_RATES["good"])  # train the sigmoid neuron with the good learning rate
    neuron = {p: (gradient_descent.forward(X[p], w, b) > 0.5).astype(int) for p in PARTS}  # its predictions: a probability above 0.5 means clear
    rows.append(row("sigmoid neuron", TWO, y, neuron))  # table row for the sigmoid neuron

    X, y = pairs(sky_inputs(PARTS))  # now the inputs and labels for the three classes
    params, _ = nn_numpy.train(nn_numpy.init_params(X["train"].shape[1]), X["train"], y["train"])  # train the NumPy network on the training part
    network = {p: nn_numpy.forward(params, X[p])["probs"].argmax(axis=1) for p in PARTS}  # its predicted class is the most probable one
    rows.append(row("NumPy network", THREE, y, network))  # table row for the NumPy network

    data, model = load_dataset(), cnn.load_model()  # the data and the saved CNN
    rows.append(row("CNN", THREE, y, {p: cnn.predict(model, data[p].images) for p in PARTS}))  # table row for the CNN
    # KEY: always saying clear has the same accuracy on both tasks: the share of clear images
    rows.append(row("always clear", BOTH, y, {p: np.full(len(y[p]), 2) for p in PARTS}))
    return pd.DataFrame(rows)  # return the table


def main():  # write and print the table
    """Write and print the table."""
    table = compare()  # build the table
    table.to_csv(OUT, index=False)  # write the table to results/model_comparison.csv
    print(table.to_string(index=False))  # print the table


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
