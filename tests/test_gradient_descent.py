"""Section F: one sigmoid neuron trained with gradient descent on log loss."""
import numpy as np
import pytest

from src.learning import gradient_descent as gd


def toy(seed=0, n=200):
    """Two overlapping clouds of points, one per class."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    return rng.normal(0, 1, (n, 2)) + np.outer(2 * y - 1, [1.0, 0.5]), y


def test_sigmoid_by_hand():
    assert gd.sigmoid(np.array([0.0]))[0] == 0.5
    assert gd.sigmoid(np.array([np.log(3)]))[0] == pytest.approx(0.75)
    z = np.linspace(-5, 5, 11)
    assert gd.sigmoid(z) + gd.sigmoid(-z) == pytest.approx(np.ones(11))


def test_sigmoid_survives_huge_inputs():
    with np.errstate(all="raise"):
        assert gd.sigmoid(np.array([-1000.0, 1000.0])).tolist() == pytest.approx([0.0, 1.0])


def test_log_loss_by_hand():
    """y = 1 with p = 0.8 and y = 0 with p = 0.4: -(ln 0.8 + ln 0.6) / 2."""
    loss = gd.log_loss(np.array([1, 0]), np.array([0.8, 0.4]))
    assert loss == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)


def test_log_loss_stays_finite_when_the_neuron_is_sure_and_wrong():
    assert np.isfinite(gd.log_loss(np.array([1, 0]), np.array([0.0, 1.0])))


def test_gradient_matches_a_numerical_one():
    X, y = toy()
    w, b, e = np.array([0.3, -0.7]), 0.2, 1e-6
    grad_w, grad_b = gd.gradient(X, y, w, b)
    loss = lambda w, b: gd.log_loss(y, gd.forward(X, w, b))
    for i in range(2):
        step = np.eye(2)[i] * e
        assert grad_w[i] == pytest.approx((loss(w + step, b) - loss(w - step, b)) / (2 * e), abs=1e-7)
    assert grad_b == pytest.approx((loss(w, b + e) - loss(w, b - e)) / (2 * e), abs=1e-7)


def test_one_step_by_hand():
    """One example x = (1, 2), y = 1, weights 0: p = 0.5, gradient = (p - y) x = (-0.5, -1)."""
    w, b = gd.step(np.array([[1.0, 2.0]]), np.array([1]), np.zeros(2), 0.0, lr=0.1)
    assert w.tolist() == pytest.approx([0.05, 0.1]) and b == pytest.approx(0.05)


def test_the_loss_falls_at_a_good_learning_rate():
    X, y = toy()
    _, _, losses = gd.train(X, y, lr=gd.LEARNING_RATES["good"])
    assert (np.diff(losses) <= 1e-12).all()
    assert losses[-1] < 0.7 * losses[0]


def test_a_too_small_rate_is_slower():
    X, y = toy()
    small = gd.train(X, y, lr=gd.LEARNING_RATES["too small"])[2]
    good = gd.train(X, y, lr=gd.LEARNING_RATES["good"])[2]
    assert small[-1] < small[0] and small[-1] > good[-1]
    assert small[-1] > 0.9 * small[0]


def test_a_too_large_rate_makes_the_loss_rise_at_some_step():
    X, y = toy()
    losses = gd.train(X, y, lr=gd.LEARNING_RATES["too large"])[2]
    assert (np.diff(losses) > 0).any()


def test_history_starts_before_the_first_step_and_has_one_value_per_step():
    X, y = toy()
    _, _, losses = gd.train(X, y, lr=0.1, steps=7)
    assert len(losses) == 8
    assert losses[0] == pytest.approx(np.log(2))       # zero weights: p = 0.5 everywhere


def test_learned_neuron_beats_chance_on_the_toy_set():
    X, y = toy()
    w, b, _ = gd.train(X, y, lr=gd.LEARNING_RATES["good"])
    assert ((gd.forward(X, w, b) > 0.5) == y).mean() > 0.8


# ---- the real features ---------------------------------------------------------
def test_on_the_real_features_the_three_rates_behave_as_named():
    from src.data import load
    if not load.FILE.exists():
        pytest.skip("skippd_subset.npz is not here")
    curves = gd.compare_rates()
    assert (np.diff(curves["good"]) <= 1e-12).all()
    assert curves["too small"][-1] > curves["good"][-1]
    assert (np.diff(curves["too large"]) > 0).any() and max(curves["too large"]) > curves["too large"][0]
