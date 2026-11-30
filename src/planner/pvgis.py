"""Real Beirut sunlight: the clear-day solar profile from PVGIS (EU JRC).

The planner reads the saved file in data/pvgis/, so it runs offline.
`python -m src.planner.pvgis` downloads that file again (2 MB).
"""
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src import config as c

FILE = Path(__file__).resolve().parents[2] / "data" / "pvgis" / "beirut_november_hourly.csv"
URL = ("https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat=33.89&lon=35.50"
       "&startyear=2019&endyear=2023&pvcalculation=1&peakpower=5&loss=14"
       "&angle=30&aspect=0&outputformat=csv")


def save_november(lines, path=FILE):
    """Keep only the November rows: time (YYYYMMDD:HHMM, UTC) and output in watts."""
    rows = [line.split(",")[:2] for line in lines if line[:2] == "20" and line[4:6] == "11"]
    path.write_text("time_utc,pv_w\n" + "".join(f"{t},{w}\n" for t, w in rows))


def clear_profile():
    """Clear-day output per local hour, in kWh: 24 values.

    profile[h] = 95th percentile of the output at hour h over 150 November days.
    PVGIS gives one reading per hour, 9 minutes past; it stands for the whole hour,
    so watts / 1000 = kWh in that hour (an approximation).
    """
    table = pd.read_csv(FILE)
    utc_hour = table["time_utc"].str[9:11].astype(int)
    local_hour = (utc_hour + 2) % c.HOURS                  # Beirut winter time is UTC+2
    return [float(np.percentile(table["pv_w"][local_hour == h], 95)) / 1000
            for h in range(c.HOURS)]


if __name__ == "__main__":
    save_november(urlopen(URL).read().decode().splitlines())
    print(f"saved {FILE}")
