"""Prices, tariffs and system sizes. Every price carries its source and month.

Energy is counted in whole units of 0.05 kWh, so battery arithmetic is exact.
"""
KWH_PER_UNIT = 0.05  # size of one energy unit, in kWh
HOURS = 24  # hours in a day


def units(kwh):  # turn kWh into whole energy units
    """Convert kWh to whole energy units."""
    return round(kwh / KWH_PER_UNIT)  # kWh divided by the unit size, rounded to a whole number


# ---- prices, USD per kWh -----------------------------------------------------
LBP_PER_USD = 89_700       # the Energy Ministry's tariff rate (L'Orient Today)
# Generator: LL52,840 per kWh for September 2026 (L'Orient Today; Daily Beirut).
# It changes every month.
P_GEN = 52_840 / LBP_PER_USD  # generator price in dollars per kWh: LBP price divided by LBP per USD
# EDL: 10 cents for the first 100 kWh a month and 27 cents above, unchanged since
# November 2022 (L'Orient Today and LBCI, 2026).
# The planner uses the 27-cent step, which applies once those 100 kWh are used.
P_EDL = 0.27  # EDL price in dollars per kWh: the 27-cent step
WEAR = 0.05                # assumption: battery wear per kWh discharged (LFP)
P_UNSERVED = 2.00          # assumption: penalty per kWh of demand left unserved

# ---- supply limits per hour --------------------------------------------------
GEN_CAP = units(2.2)       # a 10 A generator subscription at 220 V
EDL_CAP = units(3.5)       # assumption
EDL_HOURS = {2, 3, 17, 18}          # assumption: four hours of state power a day
EDL_ON = [hour in EDL_HOURS for hour in range(HOURS)]  # True for the hours when EDL is on, one value for each hour

# ---- battery (assumption: 10 kWh lithium, 3 kW inverter) ---------------------
BATTERY_CAP, BATTERY_MIN, BATTERY_START = units(10), units(2), units(5)  # battery size, minimum level and start level, in whole units
BATTERY_RATE = units(3)    # most it can charge or discharge in one hour
BATTERY_STEP = units(0.5)  # size of the planner's charge and part moves

# ---- demand (assumption: about 16 kWh base + 5 kWh of flexible loads a day) --
BASE_KWH = ([0.35] * 6 + [0.6, 1.0, 0.8] + [0.5] * 8  # base load of each hour in kWh: night, morning and day...
            + [0.9, 1.3, 1.5, 1.4, 1.1, 0.7, 0.5])  # ...and evening hours
BASE = [units(kwh) for kwh in BASE_KWH]  # base load of each hour, in whole units
PUMP, WASH, HEATER = units(1.0), units(1.0), units(1.5)   # energy per hour of running
PUMP_WIN, WASH_WIN, HEATER_WIN = range(6, 18), range(8, 21), range(0, 19)  # the hours in which the pump, washer and heater may run
HEATER_HOURS = 2  # the heater must run this many hours a day

# ---- solar -------------------------------------------------------------------
PV_KWP = 5                 # roof size, as in data/pvgis/
# The sky label scales the clear-day output: each value is the mean clear-sky index k of
# that class on the training images, printed by python -m src.data.dataset
# (clear k >= 0.80, partly cloudy 0.40 to 0.80, overcast < 0.40). Dec 2026, SKIPP'D.
SKY_FACTOR = {"clear": 0.93, "partly cloudy": 0.63, "overcast": 0.24}  # solar factor for each sky label: the mean k of that class

# ---- bargaining game (section D) ---------------------------------------------
GAME_ROUNDS = 4                      # each round: one seller turn, one buyer turn
GAME_PRICES = list(range(10, 55, 5)) # offers allowed, in cents per kWh (below P_GEN)
# The solar that the A* clear-day plan can neither use nor store (wasted_kwh of the clear
# day's A* row in results/planner_comparison.csv).
GAME_SPARE_KWH = 4.7  # kWh of spare solar that the game sells
