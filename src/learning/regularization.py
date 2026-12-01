"""Section I: L1 and L2 regularization on the NumPy network of section G.

total loss = cross-entropy + penalty
L1 penalty = lambda x sum |w|      gradient: lambda x sign(w)
L2 penalty = lambda x sum w^2      gradient: 2 x lambda x w

A small training subset makes overfitting visible. Run: python -m src.learning.regularization
"""
import numpy as np
import pandas as pd

from src.learning import nn_numpy as nn
from src.learning import plots
from src.learning.features import sky_inputs

SUBSET, EPOCHS, LEARNING_RATE, SEED = 300, 600, 0.1, 0
# (name, penalty, lambda). L1 was tried at 0.001, 0.002, 0.003, 0.005 and 0.01, L2 at 0.005, 0.01
# and 0.02; the lowest final validation loss was kept (with the labels of 30 Nov; unchanged since).
# The too-strong value shows underfitting.
METHODS = [("none", "none", 0.0), ("L1", "L1", 0.005), ("L2", "L2", 0.01), ("too strong", "L2", 0.1)]



def penalty(params, kind, strength):
    """lambda x sum |w| (L1) or lambda x sum w^2 (L2) over the weights; biases are left out."""
    # KEY: L1 adds up absolute values, L2 adds up squares; big weights cost more
    size = {"none": lambda w: 0.0, "L1": lambda w: np.abs(w).sum(), "L2": lambda w: (w ** 2).sum()}[kind]
    return strength * (size(params["W1"]) + size(params["W2"]))


def penalty_gradient(params, kind, strength):
    """What the penalty adds to the gradient of each weight array, same shapes."""
    if kind == "none":
        return {}
    # KEY: L1 pulls every weight toward zero by the same amount, so small ones end near zero
    # KEY: L2 pulls in proportion to the weight, so big ones shrink most, none reach zero exactly
    pull = (lambda w: strength * np.sign(w)) if kind == "L1" else (lambda w: 2 * strength * w)
    return {name: pull(params[name]) for name in ("W1", "W2")}


def fit(X, y, X_val, y_val, kind, strength, epochs=EPOCHS):
    """Train with a penalty. Returns params, accuracies and the cross-entropy per epoch."""
    train_losses, val_losses = [], []

    def watch(params):
        # KEY: after each epoch, measure the loss on the training AND the validation images
        train_losses.append(nn.cross_entropy(nn.forward(params, X)["probs"], y))
        val_losses.append(nn.cross_entropy(nn.forward(params, X_val)["probs"], y_val))

    # KEY: the network is the same; the only change is the extra gradient of the penalty
    params, _ = nn.train(nn.init_params(X.shape[1]), X, y, lr=LEARNING_RATE, epochs=epochs,
                         penalty_gradient=lambda p: penalty_gradient(p, kind, strength), watch=watch)
    return dict(params=params, train_losses=train_losses, val_losses=val_losses,
                train_accuracy=nn.accuracy(params, X, y), val_accuracy=nn.accuracy(params, X_val, y_val))


def compare():
    """Four methods on 300 training images. Returns (table, {method: fit result})."""
    X_train, y_train, X_val, y_val = sky_inputs()
    rows = np.random.default_rng(SEED).choice(len(y_train), SUBSET, replace=False)
    X, y = X_train[rows], y_train[rows]
    fits = {name: fit(X, y, X_val, y_val, kind, strength) for name, kind, strength in METHODS}
    table = pd.DataFrame([
        dict(method=name, **{"lambda": strength}, train_accuracy=round(f["train_accuracy"], 4),
             val_accuracy=round(f["val_accuracy"], 4), train_loss=round(f["train_losses"][-1], 4),
             val_loss=round(f["val_losses"][-1], 4),
             # an L1 weight under 0.001 is effectively zero
             near_zero_weights=round(float(np.mean(np.abs(f["params"]["W1"]) < 1e-3)), 4))
        for (name, _, strength), f in zip(METHODS, fits.values())])
    return table, fits


def plot_curves(fits):
    """Training and validation loss per epoch, one panel per method."""
    fig, axes = plots.new_axes(columns=4, width=3.1, height=3.4, sharey=True)
    for ax, (name, f) in zip(axes, fits.items()):
        ax.plot(f["train_losses"], color=plots.BLUE, linewidth=2, label="training")
        ax.plot(f["val_losses"], color=plots.ORANGE, linewidth=2, label="validation")
        ax.set(title=name, xlabel="epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].legend(frameon=False)
    fig.suptitle(f"Training vs. validation loss on {SUBSET} training images")
    plots.save(fig, "regularization_curves.png")


def main():
    """Write the table and the curves."""
    table, fits = compare()
    table.to_csv(plots.RESULTS / "regularization.csv", index=False)
    print(table.to_string(index=False))
    plot_curves(fits)


if __name__ == "__main__":
    main()
