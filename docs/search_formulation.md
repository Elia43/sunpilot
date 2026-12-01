# Search formulation (draft for slide 6)

**Problem.** For one day, choose each hour what the battery does and which flexible loads run, so that the day costs as little as possible.

| Element | Definition | Code |
|---|---|---|
| State | (hour, battery level, pump done?, washer done?, heater hours done) | src/planner/energy.py |
| Initial state | (0, 5 kWh, no, no, 0). When re-planning: the current hour, level and loads | `START_STATE` |
| Actions | which of pump, washer and heater run this hour (only inside their time windows), times one battery mode: auto, part, hold, charge, fill | `allowed`, `battery_moves` |
| Transition | hour + 1; level + battery move; loads that ran are marked done. The level stays between 2 and 10 kWh and moves at most 3 kWh an hour | `successors` |
| Goal test | hour 24, pump and washer done, 2 heater hours done, level at least 5 kWh | `is_goal` |
| Path cost | sum over the hours of EDL kWh × 0.27 + generator kWh × 0.589 + discharged kWh × 0.05 (wear) + unserved kWh × 2.00 | `step_cost` |

Levels and energies are whole units of 0.05 kWh, so there are finitely many states. Every action moves one hour forward, so there are no loops and every path to the goal has exactly 24 steps.

## Heuristic

h(s) = cheapest price still available today × max(0, M), where

M = demand left − solar left − (battery level − 5 kWh)

**Why it is admissible (never overestimates).** From s to the goal, energy must balance:

bought + unserved = demand left − solar left + (final level − level now) + wasted

1. The goal needs a final level of at least 5 kWh, and wasted ≥ 0. So bought + unserved ≥ M. It is also ≥ 0.
2. Every bought kWh costs at least the cheapest price left today. An unserved kWh costs 2.00, which is more.
3. Battery wear only adds cost.

So the true remaining cost is at least cheapest × max(0, M) = h(s).

**Why it is consistent.** In one step, M falls by at most the energy bought or left unserved in that hour, and each such kWh costs at least the cheapest price. The cheapest price left can only rise as hours pass, and a later hour with a higher cheapest price still pays at least that price for what is left. So what remains to show is h(s) ≤ step cost + h(s'): step cost ≥ cheapest(s) × (M − M'), and h(s') ≥ cheapest(s) × max(0, M'). Adding the two gives h(s). Because h is consistent, A* never needs to reopen an expanded state, and the cost it returns is optimal.

**Checked by tests** in tests/test_planner.py: A* cost = UCS cost on all three days, h ≤ true remaining cost on 41 states a day (the true cost comes from UCS), consistency on every sampled step, and UCS against brute force on small problems.

## What the four searches show

All numbers are in results/planner_comparison.csv (written by run_all.py).
- BFS finds the fewest steps, but every plan here has 24 steps, so it says nothing about cost. It is optimal only when all steps cost the same.
- DFS finds a plan after very few states, and it is a very expensive one.
- UCS and A* both return the cheapest plan of this model; A* expands fewer states. The gain is smaller under an overcast sky.
- The inverter rule needs no search, but it charges from EDL even before a sunny day.

## Simplifications to say out loud

- PVGIS gives one reading per hour (9 minutes past), which stands for the whole hour.
- Hourly steps, no battery round-trip losses, and a known EDL schedule.
- Battery moves are multiples of 0.5 kWh plus auto and fill, so "cheapest" means cheapest among these moves.
- The whole day's sky is known in this comparison. In the agent loop (Day 6) only the current sky is known, and it re-plans every hour.
- EDL is priced at its upper step (27 cents). The first 100 kWh a month cost 10 cents.
- The generator's fixed monthly fee is left out: no plan can change it.
- The clear day is the 95th percentile of each hour over 150 November days (PVGIS), scaled by 0.93, the mean clear-sky index of the images labelled clear.
