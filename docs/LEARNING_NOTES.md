# Learning notes

One section per module, added by /finish-module: what it does in plain words, its key equation, its KEY lines in order, and likely oral-exam questions with short answers.
/explain-back adds the questions you practised and what you got wrong.

## Setup (30 Nov 2026)
- **What it does:** a conda environment named `sunpilot` (Python 3.12.7, a version TensorFlow supports). It was built offline from the package files Anaconda had already cached, so nothing was downloaded. TensorFlow is not in it yet (Day 5).
- **Key equation and KEY lines:** none; this module has no algorithm.
- **Likely questions**
  1. *Why a separate environment?* It fixes the package versions, so the results can be reproduced and other projects can't break them.
  2. *Why Python 3.12 and not the newest?* TensorFlow lags behind new Python releases; 3.12 is supported.
  3. *How is the setup checked?* tests/test_setup.py: folders, imports, Python version, environment name, skills and git.

## Search planner (section C, 30 Nov 2026)
- **What it does:** picks each hour's battery move and which appliances run, so the day's bill is as low as possible. Four searches explore the same states: BFS and DFS ignore cost, UCS and A* use it. A* also uses a lower bound on the cost still to pay, so it opens fewer states than UCS. Files: src/planner/energy.py (the problem), search.py (the four searches), rule.py (replay a plan, and the inverter rule), pvgis.py (Beirut sun), comparison.py (the table).
- **Key equation:** f(s) = g(s) + h(s), with h(s) = cheapest price left today x max(0, demand left - solar left - (level - start level)).
- **KEY lines in order**
  - energy.py: (1) the sky label scales the solar, (2) a battery move can't break the level or 3 kW limits, (3) EDL before the generator, (4) the cost of one hour, (5) drop choices that leave a load no time, (6) drop levels that can't get back to the start by midnight, (7) the transition: hour + 1, new level, loads marked done, (8) the goal needs the battery back at its start level.
  - rule.py: (1) fixed appliance hours, (2) surplus solar charges the battery, (3) EDL charges it whenever it is on, (4) then battery, then generator, (5) a lower final level must be paid for.
  - search.py: (1) DFS takes the newest state, BFS the oldest, (2) both skip states already reached, (3) take the smallest f, (4) test the goal when a state is taken out, (5) keep only the cheapest path to a state, (6) energy that must still be bought, (7) priced at the cheapest tariff left, (8) UCS = A* with h = 0.
- **Likely questions**
  1. *Why is h admissible?* It assumes no solar is wasted and every missing kWh is bought at the best price left. The real cost can only be equal or higher.
  2. *What happens with h = 0?* A* becomes UCS: same cost, more states expanded.
  3. *Why test the goal when a state is taken out and not when it is put in?* When it is put in, a cheaper path to the goal may still be waiting. When it is taken out, nothing in the queue has a smaller f.
