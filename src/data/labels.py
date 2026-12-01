"""Sky labels from the clear-sky index k = PV / clear-sky PV.

Clear-sky PV is the 95th percentile of output at the same time of day over the
surrounding 30 days, computed from trainval output only (also for the test days).
The index is not limited to 1: the edges of clouds can push output above it.
"""
import numpy as np

CLASSES = ["overcast", "partly cloudy", "clear"]      # label 0, 1, 2
THRESHOLDS = [0.40, 0.80]                             # k < 0.40, 0.40 to 0.80, k >= 0.80
MIN_CLEAR_SKY_KW = 5.0                                # below this the sun is too low for k to mean much
WINDOW_DAYS = 15                                      # days before and after the image's own day
BIN_MINUTES = 5                                       # "same time of day" = the same 5-minute slot


def day_and_slot(times):
    """Day number and 5-minute slot of the day, both (n,)."""
    days = times.astype("datetime64[D]")
    minutes = (times - days) // np.timedelta64(60, "s")
    return days.astype(int), minutes // BIN_MINUTES


def clear_sky_pv(times, all_times, all_pv):
    """95th percentile of all_pv at the same time of day over days within 15 days. (n,)"""
    days, slots = day_and_slot(times)
    all_days, all_slots = day_and_slot(all_times)
    clear = np.zeros(len(times))
    for day in np.unique(days):
        # KEY: compare with the output of the surrounding 30 days...
        near = np.abs(all_days - day) <= WINDOW_DAYS
        near_slots, near_pv = all_slots[near], all_pv[near]
        for slot in np.unique(slots[days == day]):
            # KEY: ...at the same time of day, and take the 95th percentile as "clear sky"
            same = near_pv[near_slots == slot]
            clear[(days == day) & (slots == slot)] = np.percentile(same, 95)
    return clear


def clear_sky_index(pv, clear_pv):
    """k = PV / clear-sky PV. (n,)"""
    # KEY: k near 1 means full sun for this hour and season; k near 0 means thick cloud
    return pv / clear_pv


def label_from_index(k):
    """0 overcast (k < 0.40), 1 partly cloudy (0.40 <= k < 0.80), 2 clear (k >= 0.80)."""
    # KEY: the two thresholds turn the index into a class number
    return np.digitize(k, THRESHOLDS)
