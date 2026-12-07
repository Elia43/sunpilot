"""Section F: one sigmoid neuron trained with gradient descent on log loss, from scratch.

p      = sigmoid(w . x + b)
loss   = -mean( y ln p + (1 - y) ln(1 - p) )
w, b   = w - lr x gradient of the loss

Run: python -m src.learning.gradient_descent
"""
import numpy as np  # NumPy does the array maths; no ML library is used

from src.learning import plots  # plots: shared figure style and the save helper
from src.learning.features import clear_vs_cloudy  # standardized features and labels for train and validation

# the three rates of the brief, chosen on the real features by trial
LEARNING_RATES = {"too small": 0.001, "good": 0.5, "too large": 50.0}  # the three learning rates: too small, good, too large
STEPS = 100  # number of gradient descent steps


def sigmoid(z):  # sigmoid squashes any score into a number between 0 and 1
    """sigmoid(z) = 1 / (1 + e^-z), from 0 to 1. Any shape (z is clipped so e^-z stays finite)."""
    # KEY: squash any score into a probability between 0 and 1
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def forward(X, w, b):  # probability of clear for every image
    """Probability of clear for each row: p = sigmoid(X w + b). X (n, 2) -> (n,)."""
    return sigmoid(X @ w + b)  # weighted sum of the features, then sigmoid


def log_loss(y, p):  # log loss: how far the probabilities are from the true labels
    """-mean( y ln p + (1 - y) ln(1 - p) ). y, p (n,) -> number."""
    p = np.clip(p, 1e-12, 1 - 1e-12)          # ln(0) is infinite
    # KEY: the loss is small when the neuron gives a high probability to the true answer
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def gradient(X, y, w, b):  # slopes (gradients) of the loss for w and b
    """d loss / dw = X^T (p - y) / n (2,), d loss / db = mean(p - y)."""
    # KEY: the error of every example is the predicted probability minus the true answer
    error = forward(X, w, b) - y
    # KEY: each weight's slope is the average of error x that weight's input
    return X.T @ error / len(y), float(error.mean())


def step(X, y, w, b, lr):  # one update of w and b
    """One gradient-descent step over all examples."""
    grad_w, grad_b = gradient(X, y, w, b)  # slopes of the loss at the current w and b
    # KEY: move against the slope; the learning rate is the size of the step
    return w - lr * grad_w, b - lr * grad_b


def train(X, y, lr, steps=STEPS):  # gradient descent with learning rate lr for a number of steps
    """Start from zero weights. Returns w (2,), b and the loss before and after every step."""
    w, b = np.zeros(X.shape[1]), 0.0  # start with w = 0 and b = 0
    losses = [log_loss(y, forward(X, w, b))]  # list of losses, starting with the loss before any step
    for _ in range(steps):  # one round per step; the loop variable is not used
        w, b = step(X, y, w, b, lr)  # one gradient descent step on all training examples
        losses.append(log_loss(y, forward(X, w, b)))  # save the loss after this step
    return w, b, losses  # return the final w and b and the loss history


def compare_rates():  # train once per learning rate and collect the loss curves
    """Loss curves of the three learning rates on the real training features."""
    X_train, y_train, _, _ = clear_vs_cloudy()  # training features and labels; validation is not needed here
    return {name: train(X_train, y_train, lr)[2] for name, lr in LEARNING_RATES.items()}  # train for each learning rate and keep its list of losses


def plot_rates(curves):  # draw the loss curves
    """One panel per learning rate, because the losses have very different sizes."""
    fig, axes = plots.new_axes(columns=3, width=3.6, height=3.6)  # a figure with three panels side by side
    for ax, (name, losses), color in zip(axes, curves.items(), (plots.ORANGE, plots.BLUE, plots.RED)):  # one panel, one curve and one color for each learning rate
        ax.plot(losses, color=color, linewidth=2)  # draw the loss curve of this learning rate
        ax.set(title=f"{name} (lr = {LEARNING_RATES[name]:g})", xlabel="step")  # title shows the rate name and its learning rate
    axes[0].set_ylabel("log loss on the training set")  # label of the y axis of the first panel
    fig.suptitle("Gradient descent with three learning rates (each panel has its own scale)")  # title above all three panels
    plots.save(fig, "learning_rates.png")  # save the figure in the results folder


def main():  # run the whole section F
    """Train with the three rates, print the final losses and draw the curves."""
    curves = compare_rates()  # loss curves for the three learning rates
    for name, losses in curves.items():  # one printed line for each learning rate
        print(f"{name:9} lr = {LEARNING_RATES[name]:<6g} loss {losses[0]:.4f} -> {losses[-1]:.4f} "  # print the loss at the start and at the end of training
              f"(steps where it rose: {int((np.diff(losses) > 0).sum())} of {STEPS})")  # and count the steps where the loss went up
    X_train, y_train, X_val, y_val = clear_vs_cloudy()  # features and labels for train and validation
    w, b, _ = train(X_train, y_train, LEARNING_RATES["good"])  # train again with the good learning rate
    print(f"accuracy at the good rate: train {((forward(X_train, w, b) > 0.5) == y_train).mean():.3f}, "  # print train accuracy: probability above 0.5 counts as clear
          f"val {((forward(X_val, w, b) > 0.5) == y_val).mean():.3f}")  # and the validation accuracy in the same way
    plot_rates(curves)  # draw the three loss curves


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
