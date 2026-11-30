beirut_november_hourly.csv: hourly output of a 5 kWp roof in Beirut, every November day of 2019 to 2023 (150 days).

- Source: PVGIS 5.3, EU JRC, https://re.jrc.ec.europa.eu/api/v5_3/seriescalc, downloaded 30 Nov 2026.
- Settings: latitude 33.89, longitude 35.50, database SARAH3, 5 kWp crystalline silicon, 14% system losses, 30 degree tilt facing south.
- Columns: `time_utc` (YYYYMMDD:HHMM; Beirut is UTC+2 in November) and `pv_w` (watts). The other PVGIS columns and months were dropped to keep the file small.

The planner's clear-day profile is the 95th percentile of each clock hour, the same idea as the clear-sky index used to label the images. src/planner/pvgis.py reads the file; running `python -m src.planner.pvgis` downloads it again (2 MB).
