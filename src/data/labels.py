"""Sky labels from the clear-sky index k = PV / clear-sky PV.

Clear-sky PV is the 95th percentile of output at the same time of day over the
surrounding 30 days, computed from trainval output only (also for the test days).
The index is not limited to 1: the edges of clouds can push output above it.
"""
import numpy as np  # NumPy does the array maths

CLASSES = ["overcast", "partly cloudy", "clear"]      # label 0, 1, 2
THRESHOLDS = [0.40, 0.80]                             # k < 0.40, 0.40 to 0.80, k >= 0.80
MIN_CLEAR_SKY_KW = 5.0                                # below this the sun is too low for k to mean much
WINDOW_DAYS = 15                                      # days before and after the image's own day
BIN_MINUTES = 5                                       # "same time of day" = the same 5-minute slot


def day_and_slot(times):  # calendar day and 5-minute slot of each time
    """Day number and 5-minute slot of the day, both (n,)."""
    days = times.astype("datetime64[D]")  # the calendar day of each time
    minutes = (times - days) // np.timedelta64(60, "s")  # minutes since midnight
    return days.astype(int), minutes // BIN_MINUTES  # day numbers, and the 5-minute slot of the day


def clear_sky_pv(times, all_times, all_pv):  # clear-sky PV of every image
    """95th percentile of all_pv at the same time of day over days within 15 days. (n,)"""
    days, slots = day_and_slot(times)  # day and slot of each image
    all_days, all_slots = day_and_slot(all_times)  # day and slot of every point of the full PV series
    clear = np.zeros(len(times))  # clear-sky PV of each image, starting at 0
    for day in np.unique(days):  # for each different day
        # KEY: compare with the output of the surrounding 30 days...
        near = np.abs(all_days - day) <= WINDOW_DAYS
        near_slots, near_pv = all_slots[near], all_pv[near]  # the slots and PV values of the nearby days
        for slot in np.unique(slots[days == day]):  # for each time slot used on this day
            # KEY: ...at the same time of day, and take the 95th percentile as "clear sky"
            same = near_pv[near_slots == slot]
            clear[(days == day) & (slots == slot)] = np.percentile(same, 95)  # the 95th percentile of the nearby PV at this slot is the clear-sky PV
    return clear  # return the clear-sky PV of every image


def clear_sky_index(pv, clear_pv):  # k = PV / clear-sky PV
    """k = PV / clear-sky PV. (n,)"""
    # KEY: k near 1 means full sun for this hour and season; k near 0 means thick cloud
    return pv / clear_pv


def label_from_index(k):  # turn the index k into a class number
    """0 overcast (k < 0.40), 1 partly cloudy (0.40 <= k < 0.80), 2 clear (k >= 0.80)."""
    # KEY: the two thresholds turn the index into a class number
    return np.digitize(k, THRESHOLDS)
