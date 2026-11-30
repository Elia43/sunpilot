"""Fixtures shared by the planner tests."""
import pytest

from planner_helpers import DAY_NAMES, SEARCHES
from src.planner.comparison import DAYS
from src.planner.energy import pv_forecast


@pytest.fixture(scope="session")
def solved():
    """The result of every search on every day, computed once."""
    return {(day, name): search(pv_forecast(DAYS[day]))
            for day in DAY_NAMES for name, search in SEARCHES.items()}
