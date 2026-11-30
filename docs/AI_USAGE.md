# AI use

The brief requires acknowledging AI-generated material. Each entry: the date, what the AI produced, and what I checked or changed myself.

## 18 to 30 Nov 2026: Claude (chat app)
- Compared project ideas against the brief and helped choose and scope this topic.
- Found the dataset (SKIPP'D, Stanford) and the sources for Lebanese generator and EDL prices.
- Wrote the planner prototype (sunpilot_planner_demo.py), PLAN.md, CLAUDE.md, the two Claude Code skills in .claude/skills/, and the Colab notebook that builds the data subset (notebooks/colab_make_subset.ipynb).
- What I checked or changed: (fill in)

## 30 Nov 2026: Claude Code (setup, Day 1 planner, Day 2 game)
- Setup: created the `sunpilot` conda environment (Python 3.12.7) offline from Anaconda's cached packages, moved the two skills into .claude/skills/, initialised git, extended tests/test_setup.py.
- Data: downloaded 2 MB of hourly PVGIS output for Beirut and kept the November rows in data/pvgis/.
- Search planner (section C): turned sunpilot_planner_demo.py (also written by Claude) into src/config.py and src/planner/ (energy.py, search.py, rule.py, pvgis.py, comparison.py), with tests, results/planner_comparison.csv and docs/search_formulation.md.
- Bargaining game (section D): wrote src/game/ (bargaining.py, search.py, results.py, play.py), its rules, tests and results/alphabeta_nodes.csv.
- Wrote run_all.py's two steps and the three sections of docs/LEARNING_NOTES.md. Fresh Claude subagents reviewed each milestone, and Claude fixed the gaps they found.
- Not verified by Claude: no generator tariff newer than September 2026 was found, the month of the EDL tariff and of the exchange rate was not recorded, and EDL hours, load profile, battery size and spare kWh are assumptions (marked in src/config.py).
- What I checked or changed: (fill in)
