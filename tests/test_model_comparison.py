"""The table comparing every model on the train, validation and test days."""
import numpy as np
import pandas as pd
import pytest

from src.data import load
from src.data.dataset import load_dataset
from src.learning import model_comparison as mc
from src.learning.features import clear_vs_cloudy, shrink, sky_features, sky_inputs

needs_file = pytest.mark.skipif(not load.FILE.exists(), reason="skippd_subset.npz is not here")
needs_table = pytest.mark.skipif(not mc.OUT.exists(), reason="run_all.py has not been run yet")


def test_row_of_a_three_class_model_by_hand():
    """Test: 1 of 2 overcast, 2 of 2 partly cloudy and 1 of 2 clear right."""
    true = {"train": np.array([0, 1, 2, 2]), "val": np.array([2, 2]), "test": np.array([0, 0, 1, 1, 2, 2])}
    said = {"train": np.array([0, 1, 2, 0]), "val": np.array([2, 0]), "test": np.array([0, 1, 1, 1, 2, 1])}
    row = mc.row("m", mc.THREE, true, said)
    assert (row["train_accuracy"], row["val_accuracy"], row["test_accuracy"]) == (0.75, 0.5, 0.6667)
    assert (row["recall_overcast"], row["recall_partly_cloudy"], row["recall_clear"]) == (0.5, 1.0, 0.5)
    f1 = [2 * p * r / (p + r) for p, r in ((1, 0.5), (0.5, 1), (1, 0.5))]
    assert row["test_macro_f1"] == pytest.approx(np.mean(f1), abs=1e-4)


def test_row_of_a_two_class_model_leaves_the_three_class_columns_empty():
    y = {name: np.array([0, 1]) for name in ("train", "val", "test")}
    row = mc.row("m", mc.TWO, y, y)
    assert row["test_accuracy"] == 1.0 and "test_macro_f1" not in row


@needs_file
def test_test_features_use_the_training_statistics():
    data = load_dataset()
    raw_train, raw_test = sky_features(data["train"].images), sky_features(data["test"].images)
    _, _, X_test, y_test = clear_vs_cloudy(("train", "test"))
    assert X_test == pytest.approx((raw_test - raw_train.mean(0)) / raw_train.std(0), abs=1e-9)
    assert (y_test == (data["test"].k >= 0.80)).all()
    _, _, small, labels = sky_inputs(("train", "test"))
    expected = shrink(data["test"].images) - shrink(data["train"].images).mean(axis=0)
    assert small[::500] == pytest.approx(expected[::500], abs=1e-9)
    assert (labels == data["test"].labels).all()


@needs_file
@needs_table
def test_saved_table_has_every_model_and_the_right_baseline():
    table = pd.read_csv(mc.OUT).set_index("model")
    assert list(table.index) == ["perceptron", "sigmoid neuron", "NumPy network", "CNN", "always clear"]
    test = load_dataset()["test"].labels
    share = (test == 2).mean()
    always = table.loc["always clear"]
    assert always["test_accuracy"] == pytest.approx(share, abs=1e-4)
    assert always["test_macro_f1"] == pytest.approx(2 * share / (1 + share) / 3, abs=1e-4)
    three = table[table["task"] == mc.THREE]
    assert three["test_macro_f1"].notna().all() and "NumPy network" in three.index and "CNN" in three.index


@needs_file
@needs_table
def test_saved_cnn_row_matches_the_saved_metrics():
    import json
    from src.vision.cnn_report import METRICS
    saved = json.loads(METRICS.read_text())
    cnn = pd.read_csv(mc.OUT).set_index("model").loc["CNN"]
    assert cnn["test_accuracy"] == pytest.approx(saved["accuracy"], abs=1e-4)
    assert cnn["test_macro_f1"] == pytest.approx(saved["f1"], abs=1e-4)
