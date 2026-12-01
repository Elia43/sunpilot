"""The data step: loading, clear-sky labels and the split by whole days."""
import numpy as np
import pytest

from src import config as c
from src.data import dataset, labels, load

needs_file = pytest.mark.skipif(not load.FILE.exists(), reason="skippd_subset.npz is not here")


def minutes(day, start, count):
    """`count` consecutive minutes of one day, starting at hour `start`."""
    return np.datetime64(day, "s") + np.timedelta64(start, "h") + np.arange(count) * np.timedelta64(1, "m")


# ---- clear-sky index, on made-up data -----------------------------------------
def test_clear_sky_is_the_95th_percentile_at_the_same_time_of_day():
    """31 days at noon with outputs 1..31: the window of the middle day is all of them."""
    days = np.datetime64("2018-06-01", "s") + np.arange(31) * np.timedelta64(86400, "s")
    times, pv = days + np.timedelta64(12, "h"), np.arange(1.0, 32.0)
    middle = times[15:16]
    assert labels.clear_sky_pv(middle, times, pv)[0] == pytest.approx(np.percentile(pv, 95))


def test_clear_sky_ignores_days_outside_the_window_and_other_hours():
    near = np.datetime64("2018-06-10T12:00:00")
    far, other_hour = np.datetime64("2018-06-26T12:00:00"), np.datetime64("2018-06-10T14:00:00")
    times, pv = np.array([near, far, other_hour], "datetime64[s]"), np.array([5.0, 50.0, 70.0])
    assert labels.clear_sky_pv(times[:1], times, pv)[0] == 5.0


def test_window_reaches_15_days_each_way():
    """Exactly 15 days away is inside, 16 days away is outside."""
    base = np.datetime64("2018-06-16T12:00:00")
    shifts = np.array([-16, -15, 15, 16]) * np.timedelta64(86400, "s")
    times = (base + shifts).astype("datetime64[s]")
    got = labels.clear_sky_pv(np.array([base]), times, np.array([90.0, 10.0, 10.0, 90.0]))
    assert got[0] == 10.0


def test_label_thresholds_are_inclusive_on_the_right_side():
    k = np.array([0.0, 0.39, 0.40, 0.79, 0.80, 1.2])
    names = [labels.CLASSES[i] for i in labels.label_from_index(k)]
    assert names == ["overcast"] * 2 + ["partly cloudy"] * 2 + ["clear"] * 2


# ---- colours and the split ----------------------------------------------------
def test_bgr_is_turned_into_rgb():
    bgr = np.zeros((1, 2, 2, 3), np.uint8)
    bgr[..., 0] = 200                       # stored channel 0 = blue
    assert load.to_rgb(bgr)[0, 0, 0].tolist() == [0, 0, 200]


def test_split_by_day_keeps_whole_days_together_and_repeats():
    times = np.concatenate([minutes(f"2018-06-{d:02d}", 10, 60) for d in range(1, 21)])
    train, val = dataset.split_by_day(times)
    days = times.astype("datetime64[D]")
    assert set(days[train]).isdisjoint(days[val])
    assert len(np.unique(days[val])) == 4          # 20% of 20 days
    assert (train ^ val).all()                      # every image is in exactly one part
    again, _ = dataset.split_by_day(times)
    assert (train == again).all()


# ---- the real file --------------------------------------------------------------
@pytest.fixture(scope="module")
def data():
    return dataset.load_dataset()


@pytest.fixture(scope="module")
def before():
    """The three parts before the low-sun cut."""
    return dataset.load_all()


def test_low_sun_images_are_dropped_from_every_array():
    """Clear-sky PV 4.99 is dropped, 5.0 is kept, and all the arrays stay in step."""
    part = dataset.Part(*(np.arange(4) for _ in dataset.Part._fields[:-1]), np.array([4.99, 5.0, 0.1, 30.0]))
    kept = dataset.drop_low_sun(part)
    assert all(array.tolist() == [1, 3] for array in kept[:-1]) and kept.clear_pv.tolist() == [5.0, 30.0]


@needs_file
@pytest.mark.parametrize("name", ["train", "val", "test"])
def test_no_image_has_a_clear_sky_pv_below_the_cut(data, before, name):
    """Recompute the clear-sky PV from the raw series; the cut removes low-sun images and no other."""
    raw = np.load(load.FILE)
    clear = lambda times: labels.clear_sky_pv(times, raw["trainval_all_times"], raw["trainval_all_pv"])
    assert (clear(data[name].times) >= 5.0).all()
    full = clear(before[name].times)
    assert data[name].times.tolist() == before[name].times[full >= 5.0].tolist()
    assert (full < 5.0).any()


@needs_file
def test_sky_factors_are_the_mean_k_of_each_training_class(data):
    train = data["train"]
    for i, name in enumerate(labels.CLASSES):
        assert c.SKY_FACTOR[name] == round(float(train.k[train.labels == i].mean()), 2)


@needs_file
def test_real_split_shares_no_day(data):
    train, val, test = (set(data[part].times.astype("datetime64[D]")) for part in ("train", "val", "test"))
    assert not train & val and not train & test and not val & test
    assert len(train) + len(val) == 497 and len(test) == 20


@needs_file
def test_real_shapes_and_labels(data, before):
    assert sum(len(before[p].labels) for p in ("train", "val")) == 19650
    assert len(before["test"].labels) == 14003
    for part in data.values():
        assert part.images.shape == (len(part.labels), 64, 64, 3) and part.images.dtype == np.uint8
        assert np.isfinite(part.k).all() and (part.k >= 0).all()
        assert set(np.unique(part.labels)) == {0, 1, 2}
        assert (part.labels == labels.label_from_index(part.k)).all()


@needs_file
@pytest.mark.parametrize("name", ["train", "val", "test"])
def test_indices_come_from_the_full_trainval_series_in_5_minute_slots(data, name):
    """Recompute some indices straight from trainval_all_pv, one image at a time."""
    raw = np.load(load.FILE)
    all_times, all_pv = raw["trainval_all_times"], raw["trainval_all_pv"]
    minute = lambda t: (t - t.astype("datetime64[D]")).astype(int) // 60
    part = data[name]
    for i in range(0, len(part.k), 1500):
        t = part.times[i]
        same_time = minute(all_times) // 5 == minute(t) // 5
        near = np.abs((all_times.astype("datetime64[D]") - t.astype("datetime64[D]")).astype(int)) <= 15
        expected = part.pv[i] / np.percentile(all_pv[same_time & near], 95)
        assert part.k[i] == pytest.approx(expected, rel=1e-5)


@needs_file
def test_test_images_are_rgb_and_the_index_is_not_clipped(data, before):
    raw = np.load(load.FILE)["test_images"]
    for i in range(0, 14003, 2000):
        assert (before["test"].images[i] == raw[i][..., ::-1]).all()
    assert (data["test"].k > 1).any()


@needs_file
def test_clear_skies_are_bluer_than_overcast_ones(data):
    """If the channels were still BGR, red and blue would be swapped and this would fail."""
    part = data["train"]
    blue_minus_red = part.images[..., 2].mean((1, 2)) - part.images[..., 0].mean((1, 2))
    assert blue_minus_red[part.labels == 2].mean() > blue_minus_red[part.labels == 0].mean() > 0
