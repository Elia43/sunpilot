"""Shared by the agent tests: made-up days whose photos are already labels."""
from src.agent import agent, days
from src.planner import pvgis

PROFILE = pvgis.clear_profile()
OVERCAST, PARTLY, CLEAR = 0, 1, 2


def read(photo):
    """Stands in for the CNN."""
    return photo


def make_day(k_by_hour, label_by_hour):
    """Photos (labels) from 8 to 16, none in the dark or at low sun."""
    photos = [label_by_hour(h) if 8 <= h <= 16 else None for h in range(24)]
    k = [k_by_hour(h) for h in range(24)]
    return days.Day("made up", photos, k, agent.real_solar(k))
