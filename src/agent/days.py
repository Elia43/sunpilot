"""The official test days as the agent meets them: one photo and one real solar value per hour."""
from collections import namedtuple  # namedtuple: a small class with named fields

import numpy as np  # NumPy does the array maths

from src import config as c  # c holds the prices, tariffs and system sizes
from src.agent.agent import real_solar  # real_solar: turns the real k of each hour into solar
from src.data.dataset import Part, load_all  # Part is the data tuple; load_all gives every image before the cut
from src.data.labels import MIN_CLEAR_SKY_KW  # the low-sun limit for clear-sky PV, in kW
from src.planner import pvgis  # pvgis: the clear-day solar profile

# photos[h] = the hour's first photo, or None; k[h] = the hour's real index; solar[h] in units
Day = namedtuple("Day", "date photos k solar")  # Day: date, one photo, real k and real solar for each hour
SUN_HOURS = np.array(pvgis.clear_profile()) > 0           # the hours with sun in Beirut, (24,)


def build_day(part):  # turn one day's images into a Day
    """Turn one day's images (a Part, in time order) into a Day.

    k[h] = mean k of the hour's images above the low-sun cut. An hour without any takes the k of
    the nearest hour of that day that has some (the earlier one in a tie).
    """
    date = part.times[0].astype("datetime64[D]")  # the date of the day's first image
    hours = (part.times - date).astype("timedelta64[h]").astype(int)  # the hour of the day of each image
    measured = part.clear_pv >= MIN_CLEAR_SKY_KW  # True for the images above the low-sun cut
    good = np.unique(hours[measured])  # the hours that have at least one measured image
    photos, k = [], []  # empty lists for the photos and the k values
    for h in range(c.HOURS):  # for each hour of the day
        # KEY: the hour's FIRST photo, the one the agent has when it decides; low sun gets none
        first = np.flatnonzero(hours == h)[:1]
        photos.append(part.images[first[0]] if len(first) and measured[first[0]] else None)  # the hour's first photo if it is above the cut, else None
        nearest = good[np.abs(good - h).argmin()]  # the nearest hour that has measured images
        k.append(float(part.k[measured & (hours == nearest)].mean()))  # real k of this hour: the mean k of that hour's measured images
    return Day(str(date), photos, k, real_solar(k))  # return the Day, with its real solar made from k


def load_days():  # build the Day of every test day
    """The 20 official test days, with their low-sun images."""
    test = load_all()["test"]  # the test part, with all its images
    dates = test.times.astype("datetime64[D]")  # the date of each test image
    return [build_day(Part(*(array[dates == date] for array in test))) for date in np.unique(dates)]  # one Day for each date, built from the rows of that date


def mean_k(day):  # the mean real k of a day
    """Mean real k over the hours with sun in Beirut."""
    return float(np.mean(np.array(day.k)[SUN_HOURS]))  # mean k over the hours with sun in Beirut


def clearest(test_days):  # the day with the best sky
    """The day with the highest mean k."""
    return max(test_days, key=mean_k)  # the day with the highest mean k
