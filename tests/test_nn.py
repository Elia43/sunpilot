"""Section G: the NumPy neural network: forward, backpropagation, training."""
import numpy as np
import pytest

from src.learning import nn_numpy as nn


def small_problem(n=12, inputs=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, inputs)), rng.integers(0, 3, n)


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


# ---- training --------------------------------------------------------------------
def test_training_lowers_the_loss_and_fits_a_curved_boundary():
    """Points inside or outside a circle: no straight line can do this, a hidden layer can."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, (600, 2))
    y = (np.hypot(*X.T) < 1.2).astype(int)
    params = nn.init_params(2, 32, 2)
    before = nn.accuracy(params, X, y)
    params, history = nn.train(params, X, y, lr=0.3, epochs=60)
    assert history[-1] < 0.5 * history[0]
    assert nn.accuracy(params, X, y) > max(0.95, before)


def test_training_repeats_exactly_and_does_not_touch_the_start():
    X, y = small_problem(n=60)
    start = nn.init_params(5, 8, 3)
    copy = {k: v.copy() for k, v in start.items()}
    first, _ = nn.train(start, X, y, epochs=5)
    second, _ = nn.train(start, X, y, epochs=5)
    assert all((first[k] == second[k]).all() for k in first)
    assert all((start[k] == copy[k]).all() for k in start)


def test_training_uses_every_image_once_per_epoch_in_a_new_order(monkeypatch):
    """Record the rows handed to the backward pass; column 0 of X holds the row number."""
    X, y = small_problem(n=50)
    X[:, 0] = np.arange(50)
    seen, original = [], nn.backward
    monkeypatch.setattr(nn, "backward", lambda p, c, X, y: (seen.append(X[:, 0].astype(int)), original(p, c, X, y))[1])
    nn.train(nn.init_params(5, 8, 3), X, y, lr=1e-4, epochs=2, batch_size=16)
    assert [len(rows) for rows in seen] == [16, 16, 16, 2] * 2
    first, second = np.concatenate(seen[:4]), np.concatenate(seen[4:])
    assert sorted(first) == sorted(second) == list(range(50))
    assert list(first) != list(range(50)) and list(first) != list(second)


def test_init_params_depends_on_its_seed_and_only_on_it():
    a, b, other = nn.init_params(5, 8, 3, seed=1), nn.init_params(5, 8, 3, seed=1), nn.init_params(5, 8, 3, seed=2)
    assert all((a[k] == b[k]).all() for k in a)
    assert not (a["W1"] == other["W1"]).all()


def test_train_adds_the_penalty_gradient_and_calls_watch_every_epoch():
    X, y = small_problem(n=40)
    start, calls = nn.init_params(5, 8, 3), []
    plain, _ = nn.train(start, X, y, epochs=3)
    punished, _ = nn.train(start, X, y, epochs=3, watch=lambda p: calls.append(p["W1"].copy()),
                           penalty_gradient=lambda p: {"W1": p["W1"]})
    assert len(calls) == 3 and (calls[-1] == punished["W1"]).all()
    assert np.abs(punished["W1"]).sum() < np.abs(plain["W1"]).sum()


# ---- the real images ---------------------------------------------------------------
def test_shrink_averages_blocks_of_4x4_pixels():
    image = np.zeros((1, 64, 64, 3), np.uint8)
    image[0, :4, :4, 0] = 255
    small = nn.shrink(image)
    assert small.shape == (1, 16 * 16 * 3)
    assert small[0, 0] == pytest.approx(1.0) and small[0, 1:].max() == 0


def test_shrink_takes_the_mean_of_a_block():
    """One bright pixel out of 16 in the block: 255 / 16 / 255."""
    image = np.zeros((1, 64, 64, 3), np.uint8)
    image[0, 0, 0, 0] = 255
    assert nn.shrink(image)[0, 0] == pytest.approx(1 / 16)


def test_sky_inputs_use_only_the_training_mean(monkeypatch):
    from types import SimpleNamespace as Part
    from src.learning import features
    rng = np.random.default_rng(0)
    images = {n: rng.integers(0, 256, (k, 64, 64, 3)).astype(np.uint8) for n, k in (("train", 6), ("val", 4), ("test", 4))}
    parts = {n: Part(images=v, labels=np.arange(len(v)) % 3) for n, v in images.items()}
    monkeypatch.setattr(features, "load_dataset", lambda: parts)
    X_train, y_train, X_val, y_val = features.sky_inputs()
    mean = nn.shrink(images["train"]).mean(axis=0)
    assert X_train == pytest.approx(nn.shrink(images["train"]) - mean)
    assert X_val == pytest.approx(nn.shrink(images["val"]) - mean)
    assert len(y_train) == 6 and len(y_val) == 4
