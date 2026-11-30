"""Section E: the perceptron, from scratch. Clear (1) vs. cloudy (0) from two sky features.

prediction = 1 if w . x + b > 0, else 0
update     = w + lr (y - prediction) x,  b + lr (y - prediction)

Run: python -m src.learning.perceptron
"""
import numpy as np

from src.learning import plots
from src.learning.features import FEATURES, clear_vs_cloudy

SEED = 0
REAL_EPOCHS = 300        # the real classes overlap: the pocket needs many lines to choose from


def predict(X, w, b):
    """Step rule: 1 where w . x + b > 0. X (n, 2) -> (n,)."""
    # KEY: the perceptron fires when the weighted sum of the features is above zero
    return (X @ w + b > 0).astype(int)


def accuracy(X, y, w, b):
    """Share of right predictions."""
    return float((predict(X, w, b) == y).mean())


def update(w, b, x, y, lr):
    """One learning step on one example: x (2,), y 0 or 1. Returns new w (2,) and b."""
    # KEY: the error is +1 (should have fired), -1 (should not have fired) or 0 (right)
    error = y - (1 if x @ w + b > 0 else 0)
    # KEY: move the weights toward x if it was missed, away from x if it fired wrongly
    return w + lr * error * x, b + lr * error


def train(X, y, lr=0.1, epochs=100):
    """Perceptron learning. Returns w (2,), b and the errors left after each epoch.

    The classes can overlap, and then the line keeps jumping, so the weights with the
    fewest errors are kept (the "pocket").
    """
    rng = np.random.default_rng(SEED)
    w, b, errors = np.zeros(X.shape[1]), 0.0, []
    best = (len(y) + 1, w, b)
    for _ in range(epochs):
        # KEY: visit the examples in a random order, correcting the weights after each one
        for i in rng.permutation(len(y)):
            w, b = update(w, b, X[i], y[i], lr)
        errors.append(int((predict(X, w, b) != y).sum()))
        # KEY: keep the best line seen so far
        if errors[-1] < best[0]:
            best = (errors[-1], w, b)
        if errors[-1] == 0:
            break
    return best[1], best[2], errors


def show_update(X, y, w, b, lr=0.1):
    """Print one wrong prediction and the weight update it causes (for the slides)."""
    i = int(np.flatnonzero(predict(X, w, b) != y)[0])
    new_w, new_b = update(w, b, X[i], y[i], lr)
    print(f"Wrong prediction on training image {i}: x = {X[i].round(3)}, true y = {y[i]}, "
          f"predicted {predict(X[i:i + 1], w, b)[0]} (score {X[i] @ w + b:+.3f})")
    print(f"  update: w = {w.round(3)} -> {new_w.round(3)}, b = {b:.3f} -> {new_b:.3f}")
    print(f"  new score on that image: {X[i] @ new_w + new_b:+.3f}")


def plot_boundary(X, y, w, b, shown=2500):
    """Scatter of the two features with the decision line w . x + b = 0."""
    rows = np.random.default_rng(SEED).choice(len(y), min(shown, len(y)), replace=False)
    fig, ax = plots.new_axes()
    for value, name, color in ((1, "clear", plots.BLUE), (0, "cloudy", plots.ORANGE)):
        group = rows[y[rows] == value]
        ax.scatter(*X[group].T, s=9, alpha=0.45, color=color, linewidths=0, label=name)
    line_x = np.array([X[:, 0].min(), X[:, 0].max()])
    ax.plot(line_x, -(w[0] * line_x + b) / w[1], color="#191919", linewidth=2, label="decision line")
    ax.set_ylim(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3)
    ax.set(xlabel=f"{FEATURES[0]} (standardized)", ylabel=f"{FEATURES[1]} (standardized)",
           title="Perceptron: clear vs. cloudy on validation images")
    ax.legend(frameon=False)
    plots.save(fig, "perceptron_boundary.png")


def main():
    """Train on the real features, print the results and draw the decision line."""
    X_train, y_train, X_val, y_val = clear_vs_cloudy()
    w, b, errors = train(X_train, y_train, epochs=REAL_EPOCHS)
    print(f"weights w = {w.round(3)}, b = {b:.3f}; errors after epoch 1: {errors[0]}, "
          f"best of {len(errors)} epochs: {min(errors)} of {len(y_train)}")
    print(f"accuracy: train {accuracy(X_train, y_train, w, b):.3f}, val {accuracy(X_val, y_val, w, b):.3f}; "
          f"always saying clear: {y_val.mean():.3f}")
    show_update(X_train, y_train, w, b)
    plot_boundary(X_val, y_val, w, b)


if __name__ == "__main__":
    main()
