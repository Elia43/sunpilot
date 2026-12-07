"""Section G: a neural network with one hidden layer, NumPy only.

input (n, d) -> W1, b1 -> ReLU (n, hidden) -> W2, b2 -> softmax (n, 3)
Why ReLU: it is cheap, and its slope of 1 for active units keeps gradients from shrinking.
Why softmax: it turns three scores into three probabilities that add up to 1.

Run: python -m src.learning.nn_numpy
"""
import numpy as np  # NumPy does the array maths; no ML library is used

from src.learning.features import shrink, sky_inputs  # helpers that give the small sky images as inputs

HIDDEN, CLASSES = 64, 3  # number of hidden units and number of sky classes
LEARNING_RATE, EPOCHS, BATCH_SIZE, SEED = 0.05, 30, 64, 0  # learning rate, number of epochs, batch size and random seed


def init_params(inputs, hidden=HIDDEN, classes=CLASSES, seed=SEED):  # create the starting weights and biases
    """Small random weights (He initialization) and zero biases."""
    rng = np.random.default_rng(seed)  # random generator with a fixed seed
    return {"W1": rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)), "b1": np.zeros(hidden),  # W1 random with He scale, b1 zeros: input to hidden layer
            "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden, classes)), "b2": np.zeros(classes)}  # W2 and b2: hidden layer to the class scores


def relu(z):  # ReLU activation
    """relu(z) = max(0, z), any shape."""
    return np.maximum(0, z)  # negative values become 0, positive values stay the same


def softmax(scores):  # softmax: scores to probabilities
    """softmax = e^score / sum of e^scores per row; the row maximum is subtracted first."""
    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))  # subtract the row maximum so e^score cannot overflow
    return shifted / shifted.sum(axis=1, keepdims=True)  # divide by the row sum: the probabilities of a row add up to 1


def forward(params, X):  # forward pass: from the inputs to the class probabilities
    """X (n, d) -> hidden activation a1 (n, hidden) and probabilities (n, 3)."""
    # KEY: hidden layer: weighted sum of the inputs, then ReLU sets the negatives to zero
    z1 = X @ params["W1"] + params["b1"]
    a1 = relu(z1)  # ReLU of the weighted sums: the hidden activations
    # KEY: output layer: scores from the hidden units, softmax turns them into probabilities
    return {"z1": z1, "a1": a1, "probs": softmax(a1 @ params["W2"] + params["b2"])}


def cross_entropy(probs, y):  # cross-entropy loss
    """loss = -mean( ln p[true class] ). probs (n, 3), y (n,)."""
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))  # minus the mean of ln(probability given to the true class)


def backward(params, cache, X, y):  # backpropagation: gradient of the loss for every weight
    """Backpropagation: gradient of the mean cross-entropy for every weight, same shapes."""
    n = len(y)  # n = number of examples
    d_scores = cache["probs"].copy()  # start from the predicted probabilities, as a copy
    # KEY: for softmax + cross-entropy the output error is simply probability - true answer
    d_scores[np.arange(n), y] -= 1
    d_scores /= n  # divide by n, because the loss is a mean
    # KEY: send the error back through W2; units that ReLU switched off get no gradient
    d_z1 = (d_scores @ params["W2"].T) * (cache["z1"] > 0)
    # KEY: each weight's gradient = the values entering the layer x the error leaving it
    return {"W2": cache["a1"].T @ d_scores, "b2": d_scores.sum(axis=0),
            "W1": X.T @ d_z1, "b1": d_z1.sum(axis=0)}


def gradient_check(params, X, y, eps=1e-6):  # compare backpropagation with a numerical estimate of the slope
    """Largest relative error |a - n| / (|a| + |n|) between backpropagation and (L+ - L-) / 2 eps.

    Each parameter array is compared as one vector: |a - n| is the distance between them.
    """
    worst, analytic = 0.0, backward(params, forward(params, X), X, y)  # worst error so far, and the gradients from backpropagation
    for name, weights in params.items():  # each parameter array in turn: W1, b1, W2, b2
        numeric = np.zeros_like(weights)  # numerical gradient, same shape as these weights
        for i in np.ndindex(weights.shape):  # go through every single weight of this array
            old, losses = weights[i], []  # keep the old value, and an empty list for two losses
            for shift in (eps, -eps):  # shift the weight up by eps, then down by eps
                weights[i] = old + shift  # set the shifted weight
                losses.append(cross_entropy(forward(params, X)["probs"], y))  # loss with the shifted weight
            weights[i] = old  # put the weight back to its old value
            numeric[i] = (losses[0] - losses[1]) / (2 * eps)  # numerical slope = (L+ - L-) / (2 eps)
        gap = np.linalg.norm(analytic[name] - numeric)  # distance between the backpropagation and numerical gradients
        size = np.linalg.norm(analytic[name]) + np.linalg.norm(numeric)  # sum of the lengths of the two gradient vectors
        worst = max(worst, gap / (size + 1e-12))  # relative error, keeping the worst; 1e-12 avoids dividing by zero
    return worst  # return the worst relative error


def train(params, X, y, lr=LEARNING_RATE, epochs=EPOCHS, batch_size=BATCH_SIZE, penalty_gradient=None,  # mini-batch gradient descent, lr is the learning rate
          watch=None):  # watch: optional function called after every epoch
    """Mini-batch gradient descent. Returns the trained parameters and the loss after each epoch.

    penalty_gradient(params) adds the regularization part of the gradient (section I);
    watch(params) is called after every epoch.
    """
    params, rng, history = {k: v.copy() for k, v in params.items()}, np.random.default_rng(SEED), []  # copy the weights so the input stays unchanged; seeded generator; loss history
    for _ in range(epochs):  # one epoch = one pass over all training images
        # KEY: shuffle every epoch and learn from small batches instead of all images at once
        order = rng.permutation(len(y))
        for rows in (order[i:i + batch_size] for i in range(0, len(y), batch_size)):  # each batch is a slice of the shuffled order
            grads = backward(params, forward(params, X[rows]), X[rows], y[rows])  # gradients from backpropagation on this batch
            extra = penalty_gradient(params) if penalty_gradient else {}  # regularization gradient (section I), or nothing if there is no penalty
            # KEY: gradient descent: every weight moves against its own gradient
            for name in params:
                params[name] -= lr * (grads[name] + extra.get(name, 0))  # weight = weight - lr x (gradient + penalty gradient)
        history.append(cross_entropy(forward(params, X)["probs"], y))  # save the loss on all training images after this epoch
        if watch:  # if a watch function was given...
            watch(params)  # ...call it with the current weights
    return params, history  # return the trained weights and the loss history


def accuracy(params, X, y):  # accuracy of the predicted classes
    """Share of rows whose most probable class is the true one."""
    return float((forward(params, X)["probs"].argmax(axis=1) == y).mean())  # most probable class equals the true class, then average


def main():  # run the whole section G
    """Gradient check, then train on the sky images and print the accuracies."""
    X_train, y_train, X_val, y_val = sky_inputs()  # small image inputs and labels for train and validation
    error = gradient_check(init_params(12, 8), X_train[:10, :12], y_train[:10])  # gradient check on 10 images, 12 inputs and 8 hidden units
    print(f"gradient check: relative error {error:.1e} (must be below 1e-5)")  # print the check result, it must be below 1e-5
    params, history = train(init_params(X_train.shape[1]), X_train, y_train)  # train the network on the training images
    print(f"loss: {history[0]:.3f} after epoch 1, {history[-1]:.3f} after epoch {EPOCHS}")  # print the loss after epoch 1 and after the last epoch
    print(f"accuracy on overcast / partly cloudy / clear: train {accuracy(params, X_train, y_train):.3f}, "  # print the accuracy on the training images
          f"val {accuracy(params, X_val, y_val):.3f}; always saying clear: {(y_val == 2).mean():.3f}")  # and on the validation images, and for always saying clear


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
