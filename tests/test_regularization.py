"""Section I: L1 and L2 penalties on the NumPy network."""
import numpy as np
import pytest

from src.learning import nn_numpy as nn
from src.learning import regularization as reg


def tiny():
    return {"W1": np.array([[1.0, -2.0]]), "b1": np.array([5.0]), "W2": np.array([[3.0]]), "b2": np.array([7.0])}


# ---- the penalties -----------------------------------------------------------
def test_penalties_by_hand():
    """Weights 1, -2, 3: sum of |w| = 6, sum of w^2 = 14. Biases are not punished."""
    assert reg.penalty(tiny(), "L1", 0.1) == pytest.approx(0.6)
    assert reg.penalty(tiny(), "L2", 0.1) == pytest.approx(1.4)
    assert reg.penalty(tiny(), "none", 0.1) == 0


@pytest.mark.parametrize("kind", ["L1", "L2"])
def test_penalty_gradient_matches_a_numerical_one(kind):
    params, eps = tiny(), 1e-6
    grad = reg.penalty_gradient(params, kind, 0.1)
    for name in ("W1", "W2"):
        for i in np.ndindex(params[name].shape):
            values = []
            for shift in (eps, -eps):
                moved = {k: v.copy() for k, v in params.items()}
                moved[name][i] += shift
                values.append(reg.penalty(moved, kind, 0.1))
            assert grad[name][i] == pytest.approx((values[0] - values[1]) / (2 * eps), abs=1e-6)
    assert "b1" not in grad and "b2" not in grad


def test_no_penalty_has_no_gradient():
    assert reg.penalty_gradient(tiny(), "none", 0.1) == {}


# ---- effect on training ------------------------------------------------------
def problem(n=60, inputs=20, seed=0):
    """Few noisy examples, many inputs: easy to overfit."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, inputs))
    return X, np.where(X[:, 0] + 0.8 * rng.normal(size=n) > 0, 2, 0)


def weight_size(params):
    return sum(np.abs(params[k]).sum() for k in ("W1", "W2"))


@pytest.mark.parametrize("kind", ["L1", "L2"])
def test_a_penalty_makes_the_weights_smaller(kind):
    X, y = problem()
    free = reg.fit(X, y, X, y, "none", 0.0, epochs=40)["params"]
    punished = reg.fit(X, y, X, y, kind, 0.02, epochs=40)["params"]
    assert weight_size(punished) < weight_size(free)


def test_l1_pushes_more_weights_to_almost_zero_than_l2():
    X, y = problem()
    near_zero = {}
    for kind, strength in (("L1", 0.02), ("L2", 0.02)):
        W1 = reg.fit(X, y, X, y, kind, strength, epochs=150)["params"]["W1"]
        near_zero[kind] = (np.abs(W1) < 1e-2).mean()
    assert near_zero["L1"] > near_zero["L2"]


def test_a_very_strong_penalty_underfits():
    X, y = problem()
    free = reg.fit(X, y, X, y, "none", 0.0, epochs=60)
    strong = reg.fit(X, y, X, y, "L2", 1.0, epochs=60)
    assert strong["train_accuracy"] < free["train_accuracy"]


def test_fit_records_one_loss_pair_per_epoch():
    X, y = problem()
    result = reg.fit(X, y, X, y, "L2", 0.01, epochs=5)
    assert len(result["train_losses"]) == len(result["val_losses"]) == 5
    assert result["train_losses"][-1] == pytest.approx(
        nn.cross_entropy(nn.forward(result["params"], X)["probs"], y))


def test_the_loss_curves_leave_the_penalty_out():
    """Curves compare fit, so they show the cross-entropy alone for every method."""
    X, y = problem()
    result = reg.fit(X, y, X, y, "L2", 0.5, epochs=3)
    for losses in (result["train_losses"], result["val_losses"]):
        assert losses[-1] == pytest.approx(nn.cross_entropy(nn.forward(result["params"], X)["probs"], y))


def test_train_and_validation_losses_are_not_mixed_up():
    X, y = problem()
    X_val, y_val = problem(seed=1)
    result = reg.fit(X, y, X_val, y_val, "L2", 0.01, epochs=20)
    loss = lambda X, y: nn.cross_entropy(nn.forward(result["params"], X)["probs"], y)
    assert result["train_losses"][-1] == pytest.approx(loss(X, y))
    assert result["val_losses"][-1] == pytest.approx(loss(X_val, y_val))
    assert result["train_losses"][-1] != pytest.approx(result["val_losses"][-1])


# ---- the results on the real images ------------------------------------------
def test_table_compares_the_four_methods_on_a_small_subset(monkeypatch):
    from src.data import load
    if not load.FILE.exists():
        pytest.skip("skippd_subset.npz is not here")
    original, given = reg.fit, []
    monkeypatch.setattr(reg, "fit", lambda X, y, *rest: (given.append(X), original(X, y, *rest))[1])
    table, fits = reg.compare()
    X_train, _, X_val, _ = reg.sky_inputs()
    train_rows = {row.tobytes() for row in X_train}
    assert all(row.tobytes() in train_rows for X in given for row in X)
    assert given[0].tobytes() == given[1].tobytes() and len(given[0]) == reg.SUBSET
    losses = fits["none"]["val_losses"]
    assert losses[-1] > 1.3 * min(losses) and losses[-1] > 5 * fits["none"]["train_losses"][-1]
    assert list(table["method"]) == ["none", "L1", "L2", "too strong"]
    assert {"lambda", "train_accuracy", "val_accuracy", "train_loss", "val_loss"} <= set(table.columns)
    none, l1, l2, strong = (table[table["method"] == m].iloc[0] for m in table["method"])
    gap = lambda row: row["train_accuracy"] - row["val_accuracy"]
    assert none["train_accuracy"] > 0.95                         # overfits the small subset
    assert gap(l1) < gap(none) and gap(l2) < gap(none)            # the penalties close the gap
    assert strong["train_accuracy"] < l2["train_accuracy"]        # too strong: underfits
    assert strong["train_accuracy"] < none["train_accuracy"] - 0.1
