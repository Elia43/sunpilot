"""Section H: the Keras CNN and how it is trained."""
from types import SimpleNamespace

import numpy as np
import pytest

from cnn_helpers import fake_images, fake_parts
from src.vision import cnn


# ---- the network ---------------------------------------------------------------
def test_architecture_is_small_and_convolutional():
    model = cnn.build_model()
    assert model.output_shape == (None, 3)
    kinds = [type(layer).__name__ for layer in model.layers]
    assert kinds.count("Conv2D") >= 2 and "MaxPooling2D" in kinds and "Dropout" in kinds
    assert model.count_params() < 300_000


def test_outputs_are_probabilities_and_pixels_are_rescaled_inside():
    model = cnn.build_model()
    probs = model.predict(np.zeros((2, 64, 64, 3), np.uint8), verbose=0)
    assert probs.shape == (2, 3) and probs.sum(axis=1) == pytest.approx([1, 1], abs=1e-5)
    assert "Rescaling" in [type(layer).__name__ for layer in model.layers]


def test_the_same_seed_gives_the_same_starting_weights():
    first, second = (cnn.build_model().get_weights() for _ in range(2))
    assert all((a == b).all() for a, b in zip(first, second))


def test_training_learns_three_easy_classes():
    images, labels = fake_images()
    model, history = cnn.train(images, labels, images, labels, epochs=15, batch_size=16)
    assert history["loss"][-1] < history["loss"][0]
    assert (cnn.predict(model, images) == labels).mean() > 0.9


def test_early_stopping_watches_the_validation_loss_and_keeps_the_best_weights(monkeypatch):
    X, y = fake_images(9)
    X_val, y_val = fake_images(6, seed=1)
    seen = {}
    real_fit = cnn.keras.Sequential.fit
    monkeypatch.setattr(cnn.keras.Sequential, "fit",
                        lambda self, *a, **k: (seen.update(k), real_fit(self, *a, **k))[1])
    cnn.train(X, y, X_val, y_val, epochs=1)
    assert seen["validation_data"][0] is X_val and seen["validation_data"][1] is y_val
    (stop,) = seen["callbacks"]
    assert stop.monitor == "val_loss" and stop.restore_best_weights


def test_training_run_uses_train_and_validation_days_unflipped(monkeypatch, tmp_path):
    parts, seen = fake_parts(), []
    monkeypatch.setattr("src.data.dataset.load_dataset", lambda: parts)
    model = SimpleNamespace(save=lambda path: None, count_params=lambda: 0)
    history = {"val_loss": [1.0], "accuracy": [0.5], "val_accuracy": [0.5]}
    monkeypatch.setattr(cnn, "train", lambda *a: (seen.extend(a), (model, history))[1])
    monkeypatch.setattr(cnn, "MODEL", tmp_path / "m.keras")
    cnn.main()
    expected = [parts["train"].images, parts["train"].labels, parts["val"].images, parts["val"].labels]
    assert all((a == b).all() for a, b in zip(seen, expected))
