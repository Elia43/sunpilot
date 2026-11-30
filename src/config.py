"""Prices, tariffs and system sizes. Every price carries its source and month.

Energy is counted in whole units of 0.05 kWh, so battery arithmetic is exact.
"""
KWH_PER_UNIT = 0.05
HOURS = 24


def units(kwh):
    """Convert kWh to whole energy units."""
    return round(kwh / KWH_PER_UNIT)


# ---- prices, USD per kWh -----------------------------------------------------
LBP_PER_USD = 89_700       # exchange rate used in the ministry's tariffs (L'Orient Today,
                           # month of publication not recorded; used here with Sept 2026)
# Generator: LL52,840 per kWh, September 2026 (L'Orient Today). This is the newest
# month found on 30 Nov 2026. It changes every month.
P_GEN = 52_840 / LBP_PER_USD
# EDL: 27 cents per kWh above the first 100 kWh a month, 10 cents below (LBCI;
# the report's month was not recorded: taken from PLAN.md of November 2026, to be confirmed).
# The planner uses the 27-cent step, which applies once those 100 kWh are used.
P_EDL = 0.27
WEAR = 0.05                # assumption: battery wear per kWh discharged (LFP)
P_UNSERVED = 2.00          # assumption: penalty per kWh of demand left unserved

# ---- supply limits per hour --------------------------------------------------
GEN_CAP = units(2.2)       # a 10 A generator subscription at 220 V
EDL_CAP = units(3.5)       # assumption
EDL_HOURS = {2, 3, 17, 18}          # assumption: four hours of state power a day
EDL_ON = [hour in EDL_HOURS for hour in range(HOURS)]

# ---- battery (assumption: 10 kWh lithium, 3 kW inverter) ---------------------
BATTERY_CAP, BATTERY_MIN, BATTERY_START = units(10), units(2), units(5)
BATTERY_RATE = units(3)    # most it can charge or discharge in one hour
BATTERY_STEP = units(0.5)  # size of the planner's charge and part moves

# ---- demand (assumption: about 16 kWh base + 5 kWh of flexible loads a day) --
BASE_KWH = ([0.35] * 6 + [0.6, 1.0, 0.8] + [0.5] * 8
            + [0.9, 1.3, 1.5, 1.4, 1.1, 0.7, 0.5])
BASE = [units(kwh) for kwh in BASE_KWH]
PUMP, WASH, HEATER = units(1.0), units(1.0), units(1.5)   # energy per hour of running
PUMP_WIN, WASH_WIN, HEATER_WIN = range(6, 18), range(8, 21), range(0, 19)
HEATER_HOURS = 2

# ---- solar -------------------------------------------------------------------
PV_KWP = 5                 # roof size, as in data/pvgis/
# assumption: the sky label scales the clear-day output (one value inside each label's
# clear-sky-index band: clear >= 0.85, partly cloudy 0.4 to 0.85, overcast < 0.4)
SKY_FACTOR = {"clear": 1.0, "partly cloudy": 0.6, "overcast": 0.25}

# ---- bargaining game (section D) ---------------------------------------------
GAME_ROUNDS = 4                      # each round: one seller turn, one buyer turn
GAME_PRICES = list(range(10, 55, 5)) # offers allowed, in cents per kWh (below P_GEN)
GAME_SPARE_KWH = 6                   # assumption: the A* clear-day plan leaves 6.35 kWh unused
