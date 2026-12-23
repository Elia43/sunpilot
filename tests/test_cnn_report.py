"""Section H: the metrics, the figures and the saved results."""
import json

import numpy as np
import pytest

from cnn_helpers import fake_images, fake_parts
from src.data import load
from src.vision import cnn, cnn_report as report


def test_report_evaluates_the_test_days_and_passes_true_classes_as_rows(monkeypatch, tmp_path):
    parts = fake_parts()
    monkeypatch.setattr(report, "load_dataset", lambda: parts)
    monkeypatch.setattr(report, "METRICS", tmp_path / "metrics.json")
    monkeypatch.setattr(cnn, "MODEL", tmp_path / "missing.keras")       # so it must train first
    trained, shown = [], {}
    monkeypatch.setattr(cnn, "main", lambda: trained.append(True))
    monkeypatch.setattr(cnn, "load_model", lambda: "model")
    predicted = np.array([0, 1, 2, 0, 1, 2, 0, 1, 0])                  # true is 0, 1, 2, 0, 1, 2, 0, 1, 2
    monkeypatch.setattr(cnn, "predict", lambda model, images: (shown.update(images=images), predicted)[1])
    monkeypatch.setattr(report, "plot_confusion", lambda cm: shown.update(cm=cm))
    monkeypatch.setattr(report, "plot_feature_maps", lambda model, image: None)
    report.main()
    assert trained == [True] and (shown["images"] == parts["test"].images).all()
    assert shown["cm"].tolist() == [[3, 0, 0], [0, 3, 0], [1, 0, 2]]      # row = true class
    saved = json.loads(report.METRICS.read_text())
    assert saved["test_images"] == 9 and saved["accuracy"] == pytest.approx(8 / 9)


# ---- metrics -------------------------------------------------------------------
def test_metrics_by_hand():
    """Class 0: 1 of 2 right, class 1: 2 of 2 right, class 2: 1 of 2 right and one false 1."""
    true = np.array([0, 0, 1, 1, 2, 2])
    predicted = np.array([0, 1, 1, 1, 2, 1])
    m = report.metrics(true, predicted)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["recall"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert m["precision"] == pytest.approx((1.0 + 2 / 4 + 1.0) / 3)
    f1 = [2 * p * r / (p + r) for p, r in ((1, 0.5), (0.5, 1), (1, 0.5))]
    assert m["f1"] == pytest.approx(sum(f1) / 3)
    assert m["always_clear_accuracy"] == pytest.approx(2 / 6)
    assert set(m["per_class"]) == {"overcast", "partly cloudy", "clear"}
    assert m["per_class"]["partly cloudy"]["recall"] == pytest.approx(1.0)


def test_metrics_average_the_classes_equally():
    """Four of class 0 right, one of class 1 wrong: macro recall is (1 + 0 + 0) / 3, not 4/5."""
    m = report.metrics(np.array([0, 0, 0, 0, 1]), np.zeros(5, int))
    assert m["recall"] == pytest.approx(1 / 3) and m["accuracy"] == pytest.approx(0.8)
    assert m["precision"] == pytest.approx(0.8 / 3)


def test_confusion_matrix_by_hand():
    cm = report.confusion(np.array([0, 0, 2]), np.array([0, 1, 2]))
    assert cm.tolist() == [[1, 1, 0], [0, 0, 0], [0, 0, 1]]


# ---- first convolutional layer -------------------------------------------------
def test_feature_maps_are_the_first_layer_applied_to_the_image():
    """Recompute one pixel of one map by hand: relu( sum(kernel x patch) + bias )."""
    model = cnn.build_model()
    image, _ = fake_images(3)
    maps = report.feature_maps(model, image[1])
    layer = next(l for l in model.layers if type(l).__name__ == "Conv2D")
    kernels, bias = layer.get_weights()
    assert maps.shape[-1] == kernels.shape[-1]
    patch = image[1][20:23, 30:33].astype(float) / 255
    expected = max(0.0, (kernels[..., 5] * patch).sum() + bias[5])
    padding = 1 if layer.padding == "same" else 0
    assert maps[20 + 1 - (1 - padding), 30 + 1 - (1 - padding), 5] == pytest.approx(expected, abs=1e-4)


# ---- the saved results ------------------------------------------------------------
needs_results = pytest.mark.skipif(not (report.METRICS.exists() and cnn.MODEL.exists()),
                                   reason="the CNN has not been trained yet")
needs_file = pytest.mark.skipif(not load.FILE.exists(), reason="skippd_subset.npz is not here")


@needs_results
def test_saved_metrics_have_the_four_numbers_of_the_brief():
    saved = json.loads(report.METRICS.read_text())
    for key in ("accuracy", "precision", "recall", "f1"):
        assert 0 < saved[key] < 1
    assert saved["test_images"] == 12004 and saved["test_days"] == 20
    assert saved["accuracy"] > saved["always_clear_accuracy"]


@needs_results
@needs_file
def test_saved_metrics_match_the_saved_model():
    from src.data.dataset import load_dataset
    test = load_dataset()["test"]
    again = report.metrics(test.labels, cnn.predict(cnn.load_model(), test.images))
    saved = json.loads(report.METRICS.read_text())
    for key in ("accuracy", "precision", "recall", "f1"):
        assert again[key] == pytest.approx(saved[key], abs=1e-4)


@needs_results
def test_figures_exist():
    for name in ("confusion_matrix.png", "feature_maps.png"):
        assert (report.METRICS.parent / name).stat().st_size > 10_000
