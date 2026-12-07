"""Section E: the perceptron, from scratch. Clear (1) vs. cloudy (0) from two sky features.

prediction = 1 if w . x + b > 0, else 0
update     = w + lr (y - prediction) x,  b + lr (y - prediction)

Run: python -m src.learning.perceptron
"""
import numpy as np  # NumPy does the array maths; no ML library is used

from src.learning import plots  # plots: shared figure style and the save helper
from src.learning.features import FEATURES, clear_vs_cloudy  # the two feature names and the clear-vs-cloudy data loader

SEED = 0  # fixed seed, so every run gives the same result
REAL_EPOCHS = 300        # the real classes overlap: the pocket needs many lines to choose from


def predict(X, w, b):  # give 1 (clear) or 0 (cloudy) for every row of X
    """Step rule: 1 where w . x + b > 0. X (n, 2) -> (n,)."""
    # KEY: the perceptron fires when the weighted sum of the features is above zero
    return (X @ w + b > 0).astype(int)


def accuracy(X, y, w, b):  # share of images where the prediction is right
    """Share of right predictions."""
    return float((predict(X, w, b) == y).mean())  # predict, compare with y, then average the True values


def update(w, b, x, y, lr):  # one learning step on a single example
    """One learning step on one example: x (2,), y 0 or 1. Returns new w (2,) and b."""
    # KEY: the error is +1 (should have fired), -1 (should not have fired) or 0 (right)
    error = y - (1 if x @ w + b > 0 else 0)
    # KEY: move the weights toward x if it was missed, away from x if it fired wrongly
    return w + lr * error * x, b + lr * error


def train(X, y, lr=0.1, epochs=100):  # train for a number of epochs with learning rate lr
    """Perceptron learning. Returns w (2,), b and the errors left after each epoch.

    The classes can overlap, and then the line keeps jumping, so the weights with the
    fewest errors are kept (the "pocket").
    """
    rng = np.random.default_rng(SEED)  # random generator with a fixed seed, to shuffle the examples
    w, b, errors = np.zeros(X.shape[1]), 0.0, []  # start with w = 0 and b = 0, and an empty error list
    best = (len(y) + 1, w, b)  # the pocket: best (errors, w, b) so far, starting worse than any real one
    for _ in range(epochs):  # one epoch = one pass over all training examples
        # KEY: visit the examples in a random order, correcting the weights after each one
        for i in rng.permutation(len(y)):
            w, b = update(w, b, X[i], y[i], lr)  # perceptron update on this example (no change if it was already right)
        errors.append(int((predict(X, w, b) != y).sum()))  # count the wrong predictions after this epoch and save the count
        # KEY: keep the best line seen so far
        if errors[-1] < best[0]:
            best = (errors[-1], w, b)  # pocket: remember these weights, they have the fewest errors so far
        if errors[-1] == 0:  # if there are no errors left...
            break  # ...stop early: the line separates the classes perfectly
    return best[1], best[2], errors  # return the pocket weights (not the last ones) and the error history


def show_update(X, y, w, b, lr=0.1):  # print one wrong prediction and the update it causes
    """Print one wrong prediction and the weight update it causes (for the slides)."""
    i = int(np.flatnonzero(predict(X, w, b) != y)[0])  # i = index of the first training image predicted wrongly
    new_w, new_b = update(w, b, X[i], y[i], lr)  # the weights and bias after learning from that image
    print(f"Wrong prediction on training image {i}: x = {X[i].round(3)}, true y = {y[i]}, "  # print the wrong image: its features and true label
          f"predicted {predict(X[i:i + 1], w, b)[0]} (score {X[i] @ w + b:+.3f})")  # print the prediction and its score w . x + b
    print(f"  update: w = {w.round(3)} -> {new_w.round(3)}, b = {b:.3f} -> {new_b:.3f}")  # print w and b before and after the update
    print(f"  new score on that image: {X[i] @ new_w + new_b:+.3f}")  # print the score of the same image after the update


def plot_boundary(X, y, w, b, shown=2500):  # draw the decision line over the two features
    """Scatter of the two features with the decision line w . x + b = 0."""
    rows = np.random.default_rng(SEED).choice(len(y), min(shown, len(y)), replace=False)  # random sample of images, so the plot is not too crowded
    fig, ax = plots.new_axes()  # new figure and axes in the shared style
    for value, name, color in ((1, "clear", plots.BLUE), (0, "cloudy", plots.ORANGE)):  # once for clear (1) and once for cloudy (0), with their colours
        group = rows[y[rows] == value]  # sample rows that belong to this class
        ax.scatter(*X[group].T, s=9, alpha=0.45, color=color, linewidths=0, label=name)  # scatter the points of this class
    line_x = np.array([X[:, 0].min(), X[:, 0].max()])  # left and right ends of the line: smallest and largest first feature
    ax.plot(line_x, -(w[0] * line_x + b) / w[1], color="#191919", linewidth=2, label="decision line")  # decision line w . x + b = 0, solved for the second feature
    ax.set_ylim(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3)  # leave some room above and below the points
    ax.set(xlabel=f"{FEATURES[0]} (standardized)", ylabel=f"{FEATURES[1]} (standardized)",  # axis labels with the feature names
           title="Perceptron: clear vs. cloudy on validation images")  # title of the figure
    ax.legend(frameon=False)  # show the legend without a box
    plots.save(fig, "perceptron_boundary.png")  # save the figure in the results folder


def main():  # run the whole section E
    """Train on the real features, print the results and draw the decision line."""
    X_train, y_train, X_val, y_val = clear_vs_cloudy()  # standardized features and labels for train and validation
    w, b, errors = train(X_train, y_train, epochs=REAL_EPOCHS)  # train for REAL_EPOCHS epochs and keep the pocket line
    print(f"weights w = {w.round(3)}, b = {b:.3f}; errors after epoch 1: {errors[0]}, "  # print the weights and the errors after epoch 1
          f"best of {len(errors)} epochs: {min(errors)} of {len(y_train)}")  # print the best error count over all epochs
    print(f"accuracy: train {accuracy(X_train, y_train, w, b):.3f}, val {accuracy(X_val, y_val, w, b):.3f}; "  # print train and validation accuracy
          f"always saying clear: {y_val.mean():.3f}")  # and the accuracy of always saying clear
    show_update(X_train, y_train, w, b)  # show one wrong prediction and its update
    plot_boundary(X_val, y_val, w, b)  # draw the decision line on the validation images


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
