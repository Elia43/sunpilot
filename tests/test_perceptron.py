"""Section E: the perceptron and the two sky features."""
import numpy as np
import pytest

from src.learning import perceptron as p
from src.learning.features import FEATURES, sky_features, standardize


def toy(n=60, gap=1.0, seed=0):
    """A separable toy set: points above or below a line, with an empty band between them."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n * 4, 2))
    score = X @ [1.0, -2.0] + 0.5
    keep = np.abs(score) > gap
    return X[keep], (score[keep] > 0).astype(int)


def test_toy_set_is_learned_to_100_percent():
    X, y = toy()
    w, b, _ = p.train(X, y)
    assert (p.predict(X, w, b) == y).all()


@pytest.mark.parametrize("seed", range(5))
def test_every_separable_toy_set_is_learned(seed):
    X, y = toy(seed=seed)
    w, b, _ = p.train(X, y)
    assert p.accuracy(X, y, w, b) == 1.0


def test_update_by_hand():
    """Wrong by -1: w moves by -lr x, b by -lr. A right prediction changes nothing."""
    w, b = np.array([1.0, 1.0]), 0.0
    x = np.array([2.0, 1.0])                     # score 3 > 0, so the prediction is 1
    new_w, new_b = p.update(w, b, x, 0, lr=0.5)
    assert new_w.tolist() == [0.0, 0.5] and new_b == -0.5
    same_w, same_b = p.update(w, b, x, 1, lr=0.5)
    assert same_w.tolist() == [1.0, 1.0] and same_b == 0.0


def test_a_missed_positive_moves_the_other_way():
    w, b = np.array([-1.0, 0.0]), 0.0
    new_w, new_b = p.update(w, b, np.array([2.0, 1.0]), 1, lr=0.5)
    assert new_w.tolist() == [0.0, 0.5] and new_b == 0.5


def test_one_update_on_a_wrong_point_moves_its_score_the_right_way():
    X, y = toy()
    w, b = np.zeros(2), 0.0
    i = int(np.flatnonzero(p.predict(X, w, b) != y)[0])
    new_w, new_b = p.update(w, b, X[i], y[i], lr=0.1)
    before, after = X[i] @ w + b, X[i] @ new_w + new_b
    assert (after - before) * (1 if y[i] else -1) > 0


def test_prediction_is_1_only_above_zero():
    X = np.array([[1.0, 0.0], [0.0, 0.0], [-1.0, 0.0]])
    assert p.predict(X, np.array([1.0, 0.0]), 0.0).tolist() == [1, 0, 0]


def test_training_does_not_change_its_inputs_and_repeats():
    X, y = toy()
    copy = X.copy()
    first, second = p.train(X, y), p.train(X, y)
    assert (X == copy).all()
    assert (first[0] == second[0]).all() and first[1] == second[1]


def test_history_is_the_number_of_errors_per_epoch_and_the_best_weights_are_kept():
    X, y = toy()
    y = y.copy(); y[:6] = 1 - y[:6]            # no longer separable
    w, b, errors = p.train(X, y, epochs=15)
    assert len(errors) == 15
    assert (p.predict(X, w, b) != y).sum() == min(errors)


def test_show_update_prints_a_wrong_prediction_and_its_update(capsys):
    """x = (2, 1) scores 3, so it is predicted 1, but y = 0: the score must go down."""
    X, y = np.array([[-1.0, -1.0], [2.0, 1.0]]), np.array([0, 0])
    p.show_update(X, y, np.array([1.0, 1.0]), 0.0, lr=0.1)
    out = capsys.readouterr().out
    assert "training image 1" in out and "true y = 0, predicted 1" in out
    assert "score +3.000" in out and "[0.8 0.9]" in out and "+2.400" in out


# ---- features --------------------------------------------------------------
def test_features_by_hand():
    """One image: all pixels red 100, green 50, blue 200."""
    image = np.zeros((1, 4, 4, 3), np.uint8)
    image[..., 0], image[..., 1], image[..., 2] = 100, 50, 200
    brightness, ratio = sky_features(image)[0]
    assert brightness == pytest.approx((100 + 50 + 200) / 3 / 255)
    assert ratio == pytest.approx(100 / 200)
    assert len(FEATURES) == 2


def test_standardize_uses_only_training_statistics():
    train = np.array([[0.0, 10.0], [2.0, 30.0]])
    other = np.array([[1.0, 20.0]])
    s_train, s_other = standardize(train, other)
    assert s_train.mean(0) == pytest.approx([0, 0]) and s_train.std(0) == pytest.approx([1, 1])
    assert s_other[0] == pytest.approx([0, 0])


def test_real_features_and_labels_match_the_dataset():
    """Recompute everything from load_dataset(): features, training statistics and y = (k >= 0.85)."""
    from src.data import dataset, load
    from src.learning.features import clear_vs_cloudy
    if not load.FILE.exists():
        pytest.skip("skippd_subset.npz is not here")
    X_train, y_train, X_val, y_val = clear_vs_cloudy()
    data = dataset.load_dataset()
    raw = {}
    for name in ("train", "val"):
        rgb = data[name].images.astype(float).mean(axis=(1, 2))
        raw[name] = np.column_stack([rgb.mean(axis=1) / 255, rgb[:, 0] / rgb[:, 2]])
    mean, std = raw["train"].mean(0), raw["train"].std(0)
    assert X_train == pytest.approx((raw["train"] - mean) / std, abs=1e-9)
    assert X_val == pytest.approx((raw["val"] - mean) / std, abs=1e-9)
    assert (y_train == (data["train"].k >= 0.85)).all()
    assert (y_val == (data["val"].k >= 0.85)).all()
