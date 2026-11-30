"""Section F: one sigmoid neuron trained with gradient descent on log loss, from scratch.

p      = sigmoid(w . x + b)
loss   = -mean( y ln p + (1 - y) ln(1 - p) )
w, b   = w - lr x gradient of the loss

Run: python -m src.learning.gradient_descent
"""
import numpy as np

from src.learning import plots
from src.learning.features import clear_vs_cloudy

# the three rates of the brief, chosen on the real features by trial
LEARNING_RATES = {"too small": 0.001, "good": 0.5, "too large": 50.0}
STEPS = 100


def sigmoid(z):
    """sigmoid(z) = 1 / (1 + e^-z), from 0 to 1. Any shape (z is clipped so e^-z stays finite)."""
    # KEY: squash any score into a probability between 0 and 1
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def forward(X, w, b):
    """Probability of clear for each row: p = sigmoid(X w + b). X (n, 2) -> (n,)."""
    return sigmoid(X @ w + b)


def log_loss(y, p):
    """-mean( y ln p + (1 - y) ln(1 - p) ). y, p (n,) -> number."""
    p = np.clip(p, 1e-12, 1 - 1e-12)          # ln(0) is infinite
    # KEY: the loss is small when the neuron gives a high probability to the true answer
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def gradient(X, y, w, b):
    """d loss / dw = X^T (p - y) / n (2,), d loss / db = mean(p - y)."""
    # KEY: the error of every example is the predicted probability minus the true answer
    error = forward(X, w, b) - y
    # KEY: each weight's slope is the average of error x that weight's input
    return X.T @ error / len(y), float(error.mean())


def step(X, y, w, b, lr):
    """One gradient-descent step over all examples."""
    grad_w, grad_b = gradient(X, y, w, b)
    # KEY: move against the slope; the learning rate is the size of the step
    return w - lr * grad_w, b - lr * grad_b


def train(X, y, lr, steps=STEPS):
    """Start from zero weights. Returns w (2,), b and the loss before and after every step."""
    w, b = np.zeros(X.shape[1]), 0.0
    losses = [log_loss(y, forward(X, w, b))]
    for _ in range(steps):
        w, b = step(X, y, w, b, lr)
        losses.append(log_loss(y, forward(X, w, b)))
    return w, b, losses


def compare_rates():
    """Loss curves of the three learning rates on the real training features."""
    X_train, y_train, _, _ = clear_vs_cloudy()
    return {name: train(X_train, y_train, lr)[2] for name, lr in LEARNING_RATES.items()}


def plot_rates(curves):
    """One panel per learning rate, because the losses have very different sizes."""
    fig, axes = plots.new_axes(columns=3, width=3.6, height=3.6)
    for ax, (name, losses), color in zip(axes, curves.items(), (plots.ORANGE, plots.BLUE, plots.RED)):
        ax.plot(losses, color=color, linewidth=2)
        ax.set(title=f"{name} (lr = {LEARNING_RATES[name]:g})", xlabel="step")
    axes[0].set_ylabel("log loss on the training set")
    fig.suptitle("Gradient descent with three learning rates (each panel has its own scale)")
    plots.save(fig, "learning_rates.png")


def main():
    """Train with the three rates, print the final losses and draw the curves."""
    curves = compare_rates()
    for name, losses in curves.items():
        print(f"{name:9} lr = {LEARNING_RATES[name]:<6g} loss {losses[0]:.4f} -> {losses[-1]:.4f} "
              f"(steps where it rose: {int((np.diff(losses) > 0).sum())} of {STEPS})")
    X_train, y_train, X_val, y_val = clear_vs_cloudy()
    w, b, _ = train(X_train, y_train, LEARNING_RATES["good"])
    print(f"accuracy at the good rate: train {((forward(X_train, w, b) > 0.5) == y_train).mean():.3f}, "
          f"val {((forward(X_val, w, b) > 0.5) == y_val).mean():.3f}")
    plot_rates(curves)


if __name__ == "__main__":
    main()
