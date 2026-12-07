"""Section I: L1 and L2 regularization on the NumPy network of section G.

total loss = cross-entropy + penalty
L1 penalty = lambda x sum |w|      gradient: lambda x sign(w)
L2 penalty = lambda x sum w^2      gradient: 2 x lambda x w

A small training subset makes overfitting visible. Run: python -m src.learning.regularization
"""
import numpy as np  # NumPy does the array maths; no ML library is used
import pandas as pd  # pandas: only to build and save the results table

from src.learning import nn_numpy as nn  # nn: the NumPy network of section G
from src.learning import plots  # plots: shared figure style and the save helper
from src.learning.features import sky_inputs  # small sky images and labels for train and validation

SUBSET, EPOCHS, LEARNING_RATE, SEED = 300, 600, 0.1, 0  # training subset size, epochs, learning rate and random seed
# (name, penalty, lambda). L1 was tried at 0.001, 0.002, 0.003, 0.005 and 0.01, L2 at 0.005, 0.01
# and 0.02; the lowest final validation loss was kept (with the labels of 30 Nov; unchanged since).
# The too-strong value shows underfitting.
METHODS = [("none", "none", 0.0), ("L1", "L1", 0.005), ("L2", "L2", 0.01), ("too strong", "L2", 0.1)]  # the four methods: no penalty, L1, L2, and a too strong L2



def penalty(params, kind, strength):  # the penalty value that is added to the loss
    """lambda x sum |w| (L1) or lambda x sum w^2 (L2) over the weights; biases are left out."""
    # KEY: L1 adds up absolute values, L2 adds up squares; big weights cost more
    size = {"none": lambda w: 0.0, "L1": lambda w: np.abs(w).sum(), "L2": lambda w: (w ** 2).sum()}[kind]
    return strength * (size(params["W1"]) + size(params["W2"]))  # lambda x (penalty of W1 + penalty of W2)


def penalty_gradient(params, kind, strength):  # the penalty's extra gradient for W1 and W2
    """What the penalty adds to the gradient of each weight array, same shapes."""
    if kind == "none":  # no penalty, so nothing to add
        return {}  # return an empty dict
    # KEY: L1 pulls every weight toward zero by the same amount, so small ones end near zero
    # KEY: L2 pulls in proportion to the weight, so big ones shrink most, none reach zero exactly
    pull = (lambda w: strength * np.sign(w)) if kind == "L1" else (lambda w: 2 * strength * w)
    return {name: pull(params[name]) for name in ("W1", "W2")}  # one extra gradient per weight array; the biases get none


def fit(X, y, X_val, y_val, kind, strength, epochs=EPOCHS):  # train the network with a penalty and keep the loss curves
    """Train with a penalty. Returns params, accuracies and the cross-entropy per epoch."""
    train_losses, val_losses = [], []  # empty lists for the loss after each epoch

    def watch(params):  # called by the training loop after every epoch
        # KEY: after each epoch, measure the loss on the training AND the validation images
        train_losses.append(nn.cross_entropy(nn.forward(params, X)["probs"], y))
        val_losses.append(nn.cross_entropy(nn.forward(params, X_val)["probs"], y_val))  # the same for the validation images

    # KEY: the network is the same; the only change is the extra gradient of the penalty
    params, _ = nn.train(nn.init_params(X.shape[1]), X, y, lr=LEARNING_RATE, epochs=epochs,
                         penalty_gradient=lambda p: penalty_gradient(p, kind, strength), watch=watch)
    return dict(params=params, train_losses=train_losses, val_losses=val_losses,  # return the trained weights and the loss curves,
                train_accuracy=nn.accuracy(params, X, y), val_accuracy=nn.accuracy(params, X_val, y_val))  # and the accuracy on the training and validation images


def compare():  # run the four methods on a small training set
    """Four methods on 300 training images. Returns (table, {method: fit result})."""
    X_train, y_train, X_val, y_val = sky_inputs()  # small image inputs and labels for train and validation
    rows = np.random.default_rng(SEED).choice(len(y_train), SUBSET, replace=False)  # pick a random subset of training images, fixed by the seed
    X, y = X_train[rows], y_train[rows]  # the small training set
    fits = {name: fit(X, y, X_val, y_val, kind, strength) for name, kind, strength in METHODS}  # train once for each method and keep its result
    table = pd.DataFrame([  # build the results table, one row per method
        dict(method=name, **{"lambda": strength}, train_accuracy=round(f["train_accuracy"], 4),  # method name, lambda and training accuracy
             val_accuracy=round(f["val_accuracy"], 4), train_loss=round(f["train_losses"][-1], 4),  # validation accuracy and final training loss
             val_loss=round(f["val_losses"][-1], 4),  # final validation loss
             # an L1 weight under 0.001 is effectively zero
             near_zero_weights=round(float(np.mean(np.abs(f["params"]["W1"]) < 1e-3)), 4))  # share of W1 weights with absolute value below 1e-3
        for (name, _, strength), f in zip(METHODS, fits.values())])  # one row for each method and its result
    return table, fits  # return the table and the results of the four fits


def plot_curves(fits):  # draw the loss curves
    """Training and validation loss per epoch, one panel per method."""
    fig, axes = plots.new_axes(columns=4, width=3.1, height=3.4, sharey=True)  # four panels in a row that share the y axis
    for ax, (name, f) in zip(axes, fits.items()):  # one panel for each method
        ax.plot(f["train_losses"], color=plots.BLUE, linewidth=2, label="training")  # training loss curve
        ax.plot(f["val_losses"], color=plots.ORANGE, linewidth=2, label="validation")  # validation loss curve
        ax.set(title=name, xlabel="epoch")  # the panel title is the method name
    axes[0].set_ylabel("cross-entropy loss")  # label of the y axis of the first panel
    axes[0].legend(frameon=False)  # legend on the first panel only, without a box
    fig.suptitle(f"Training vs. validation loss on {SUBSET} training images")  # title above all the panels
    plots.save(fig, "regularization_curves.png")  # save the figure in the results folder


def main():  # run the whole section I
    """Write the table and the curves."""
    table, fits = compare()  # run the four methods
    table.to_csv(plots.RESULTS / "regularization.csv", index=False)  # save the table as results/regularization.csv
    print(table.to_string(index=False))  # print the table
    plot_curves(fits)  # draw the loss curves


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
