"""Section G: forward pass, backpropagation and the gradient check."""
import numpy as np
import pytest

from nn_helpers import small_problem
from src.learning import nn_numpy as nn


def test_layer_shapes():
    params = nn.init_params(5, 8, 3)
    assert params["W1"].shape == (5, 8) and params["b1"].shape == (8,)
    assert params["W2"].shape == (8, 3) and params["b2"].shape == (3,)


def test_relu_by_hand():
    assert nn.relu(np.array([-2.0, 0.0, 3.0])).tolist() == [0, 0, 3]


def test_softmax_by_hand_and_stays_finite():
    assert nn.softmax(np.array([[0.0, np.log(3)]]))[0] == pytest.approx([0.25, 0.75])
    big = nn.softmax(np.array([[1000.0, 0.0, -1000.0]]))
    assert np.isfinite(big).all() and big[0] == pytest.approx([1, 0, 0])


def test_forward_gives_probabilities():
    X, _ = small_problem()
    probs = nn.forward(nn.init_params(5, 8, 3), X)["probs"]
    assert probs.shape == (12, 3) and (probs >= 0).all()
    assert probs.sum(axis=1) == pytest.approx(np.ones(12))


def test_forward_by_hand():
    """One hidden unit, two classes: z1 = 2*1 + 1 = 3, hidden = 3, scores = (3, -3)."""
    params = {"W1": np.array([[2.0]]), "b1": np.array([1.0]),
              "W2": np.array([[1.0, -1.0]]), "b2": np.zeros(2)}
    cache = nn.forward(params, np.array([[1.0]]))
    assert cache["a1"].tolist() == [[3.0]]
    assert cache["probs"][0] == pytest.approx([1 / (1 + np.exp(-6)), 1 / (1 + np.exp(6))])


def test_loss_by_hand():
    probs = np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]])
    assert nn.cross_entropy(probs, np.array([0, 1])) == pytest.approx(-(np.log(0.5) + np.log(0.8)) / 2)


# ---- the gradient check --------------------------------------------------------
@pytest.mark.parametrize("seed", range(3))
def test_backpropagation_matches_numerical_gradients(seed):
    """Relative error |a - n| / (|a| + |n|) of every weight must be below 1e-5."""
    X, y = small_problem(seed=seed)
    params = nn.init_params(5, 7, 3, seed=seed)
    error = nn.gradient_check(params, X, y)
    assert error < 1e-5


def test_gradient_check_notices_a_wrong_gradient(monkeypatch):
    """The check itself must be able to fail: break the backward pass and see it."""
    X, y = small_problem()
    params = nn.init_params(5, 7, 3)
    true_backward = nn.backward
    monkeypatch.setattr(nn, "backward", lambda p, c, X, y: {k: 1.1 * g for k, g in true_backward(p, c, X, y).items()})
    assert nn.gradient_check(params, X, y) > 1e-3
