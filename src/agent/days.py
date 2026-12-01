"""The official test days as the agent meets them: one photo and one real solar value per hour."""
from collections import namedtuple

import numpy as np

from src import config as c
from src.agent.agent import real_solar
from src.data.dataset import Part, load_all
from src.data.labels import MIN_CLEAR_SKY_KW
from src.planner import pvgis

# photos[h] = the hour's first photo, or None; k[h] = the hour's real index; solar[h] in units
Day = namedtuple("Day", "date photos k solar")
SUN_HOURS = np.array(pvgis.clear_profile()) > 0           # the hours with sun in Beirut, (24,)


def build_day(part):
    """Turn one day's images (a Part, in time order) into a Day.

    k[h] = mean k of the hour's images above the low-sun cut. An hour without any takes the k of
    the nearest hour of that day that has some (the earlier one in a tie).
    """
    date = part.times[0].astype("datetime64[D]")
    hours = (part.times - date).astype("timedelta64[h]").astype(int)
    measured = part.clear_pv >= MIN_CLEAR_SKY_KW
    good = np.unique(hours[measured])
    photos, k = [], []
    for h in range(c.HOURS):
        # KEY: the hour's FIRST photo, the one the agent has when it decides; low sun gets none
        first = np.flatnonzero(hours == h)[:1]
        photos.append(part.images[first[0]] if len(first) and measured[first[0]] else None)
        nearest = good[np.abs(good - h).argmin()]
        k.append(float(part.k[measured & (hours == nearest)].mean()))
    return Day(str(date), photos, k, real_solar(k))


def load_days():
    """The 20 official test days, with their low-sun images."""
    test = load_all()["test"]
    dates = test.times.astype("datetime64[D]")
    return [build_day(Part(*(array[dates == date] for array in test))) for date in np.unique(dates)]


def mean_k(day):
    """Mean real k over the hours with sun in Beirut."""
    return float(np.mean(np.array(day.k)[SUN_HOURS]))


def clearest(test_days):
    """The day with the highest mean k."""
    return max(test_days, key=mean_k)


def most_changing(test_days):
    """The day whose hourly k varies most (largest standard deviation over the hours with sun)."""
    return max(test_days, key=lambda day: np.std(np.array(day.k)[SUN_HOURS]))
