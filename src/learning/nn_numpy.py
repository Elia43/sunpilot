"""Section G: a neural network with one hidden layer, NumPy only.

input (n, d) -> W1, b1 -> ReLU (n, hidden) -> W2, b2 -> softmax (n, 3)
Why ReLU: it is cheap, and its slope of 1 for active units keeps gradients from shrinking.
Why softmax: it turns three scores into three probabilities that add up to 1.

Run: python -m src.learning.nn_numpy
"""
import numpy as np

from src.learning.features import shrink, sky_inputs

HIDDEN, CLASSES = 64, 3
LEARNING_RATE, EPOCHS, BATCH_SIZE, SEED = 0.05, 30, 64, 0


def init_params(inputs, hidden=HIDDEN, classes=CLASSES, seed=SEED):
    """Small random weights (He initialization) and zero biases."""
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)), "b1": np.zeros(hidden),
            "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden, classes)), "b2": np.zeros(classes)}


def relu(z):
    """relu(z) = max(0, z), any shape."""
    return np.maximum(0, z)


def softmax(scores):
    """softmax = e^score / sum of e^scores per row; the row maximum is subtracted first."""
    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def forward(params, X):
    """X (n, d) -> hidden activation a1 (n, hidden) and probabilities (n, 3)."""
    # KEY: hidden layer: weighted sum of the inputs, then ReLU sets the negatives to zero
    z1 = X @ params["W1"] + params["b1"]
    a1 = relu(z1)
    # KEY: output layer: scores from the hidden units, softmax turns them into probabilities
    return {"z1": z1, "a1": a1, "probs": softmax(a1 @ params["W2"] + params["b2"])}


def cross_entropy(probs, y):
    """loss = -mean( ln p[true class] ). probs (n, 3), y (n,)."""
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))


def backward(params, cache, X, y):
    """Backpropagation: gradient of the mean cross-entropy for every weight, same shapes."""
    n = len(y)
    d_scores = cache["probs"].copy()
    # KEY: for softmax + cross-entropy the output error is simply probability - true answer
    d_scores[np.arange(n), y] -= 1
    d_scores /= n
    # KEY: send the error back through W2; units that ReLU switched off get no gradient
    d_z1 = (d_scores @ params["W2"].T) * (cache["z1"] > 0)
    # KEY: each weight's gradient = the values entering the layer x the error leaving it
    return {"W2": cache["a1"].T @ d_scores, "b2": d_scores.sum(axis=0),
            "W1": X.T @ d_z1, "b1": d_z1.sum(axis=0)}


def gradient_check(params, X, y, eps=1e-6):
    """Largest relative error |a - n| / (|a| + |n|) between backpropagation and (L+ - L-) / 2 eps.

    Each parameter array is compared as one vector: |a - n| is the distance between them.
    """
    worst, analytic = 0.0, backward(params, forward(params, X), X, y)
    for name, weights in params.items():
        numeric = np.zeros_like(weights)
        for i in np.ndindex(weights.shape):
            old, losses = weights[i], []
            for shift in (eps, -eps):
                weights[i] = old + shift
                losses.append(cross_entropy(forward(params, X)["probs"], y))
            weights[i] = old
            numeric[i] = (losses[0] - losses[1]) / (2 * eps)
        gap = np.linalg.norm(analytic[name] - numeric)
        size = np.linalg.norm(analytic[name]) + np.linalg.norm(numeric)
        worst = max(worst, gap / (size + 1e-12))
    return worst


def train(params, X, y, lr=LEARNING_RATE, epochs=EPOCHS, batch_size=BATCH_SIZE, penalty_gradient=None,
          watch=None):
    """Mini-batch gradient descent. Returns the trained parameters and the loss after each epoch.

    penalty_gradient(params) adds the regularization part of the gradient (section I);
    watch(params) is called after every epoch.
    """
    params, rng, history = {k: v.copy() for k, v in params.items()}, np.random.default_rng(SEED), []
    for _ in range(epochs):
        # KEY: shuffle every epoch and learn from small batches instead of all images at once
        order = rng.permutation(len(y))
        for rows in (order[i:i + batch_size] for i in range(0, len(y), batch_size)):
            grads = backward(params, forward(params, X[rows]), X[rows], y[rows])
            extra = penalty_gradient(params) if penalty_gradient else {}
            # KEY: gradient descent: every weight moves against its own gradient
            for name in params:
                params[name] -= lr * (grads[name] + extra.get(name, 0))
        history.append(cross_entropy(forward(params, X)["probs"], y))
        if watch:
            watch(params)
    return params, history


def accuracy(params, X, y):
    """Share of rows whose most probable class is the true one."""
    return float((forward(params, X)["probs"].argmax(axis=1) == y).mean())


def main():
    """Gradient check, then train on the sky images and print the accuracies."""
    X_train, y_train, X_val, y_val = sky_inputs()
    error = gradient_check(init_params(12, 8), X_train[:10, :12], y_train[:10])
    print(f"gradient check: relative error {error:.1e} (must be below 1e-5)")
    params, history = train(init_params(X_train.shape[1]), X_train, y_train)
    print(f"loss: {history[0]:.3f} after epoch 1, {history[-1]:.3f} after epoch {EPOCHS}")
    print(f"accuracy on overcast / partly cloudy / clear: train {accuracy(params, X_train, y_train):.3f}, "
          f"val {accuracy(params, X_val, y_val):.3f}; always saying clear: {(y_val == 2).mean():.3f}")


if __name__ == "__main__":
    main()
