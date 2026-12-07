"""Real Beirut sunlight: the clear-day solar profile from PVGIS (EU JRC).

The planner reads the saved file in data/pvgis/, so it runs offline.
`python -m src.planner.pvgis` downloads that file again (2 MB).
"""
from pathlib import Path  # Path: for the file paths
from urllib.request import urlopen  # urlopen: to download the data from the internet

import numpy as np  # NumPy: for the percentile
import pandas as pd  # pandas: reads the csv file

from src import config as c  # c holds the prices, tariffs and system sizes

FILE = Path(__file__).resolve().parents[2] / "data" / "pvgis" / "beirut_november_hourly.csv"  # the saved csv file with the November rows
URL = ("https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat=33.89&lon=35.50"  # web address of the PVGIS service, with Beirut's position
       "&startyear=2019&endyear=2023&pvcalculation=1&peakpower=5&loss=14"  # the years, the peak power and the losses of the solar system
       "&angle=30&aspect=0&outputformat=csv")  # roof angle and direction, and the csv output format


def save_november(lines, path=FILE):  # save only the November rows in a csv file
    """Keep only the November rows: time (YYYYMMDD:HHMM, UTC) and output in watts."""
    rows = [line.split(",")[:2] for line in lines if line[:2] == "20" and line[4:6] == "11"]  # keep the time and the power of every line from November
    path.write_text("time_utc,pv_w\n" + "".join(f"{t},{w}\n" for t, w in rows))  # write the csv file: a header, then one line for each row


def clear_profile():  # the clear-day solar profile of Beirut
    """Clear-day output per local hour, in kWh: 24 values.

    profile[h] = 95th percentile of the output at hour h over 150 November days.
    PVGIS gives one reading per hour, 9 minutes past; it stands for the whole hour,
    so watts / 1000 = kWh in that hour (an approximation).
    """
    table = pd.read_csv(FILE)  # read the saved csv file
    utc_hour = table["time_utc"].str[9:11].astype(int)  # the UTC hour of each row
    local_hour = (utc_hour + 2) % c.HOURS                  # Beirut winter time is UTC+2
    return [float(np.percentile(table["pv_w"][local_hour == h], 95)) / 1000  # 95th percentile of the watts of each local hour, divided by 1000
            for h in range(c.HOURS)]  # for each of the 24 hours of the day


if __name__ == "__main__":  # run this only when the file is started directly:
    save_november(urlopen(URL).read().decode().splitlines())  # download the data and keep the November rows
    print(f"saved {FILE}")  # print the file that was saved
