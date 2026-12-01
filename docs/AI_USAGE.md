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

## 1 Dec 2026: Claude Code, overnight run (data, sections E, F, G, H and I)
- Milestone 0: committed the CLAUDE.md change made in the chat app and rewrote the price-source comments in src/config.py.
- Data step: src/data/ (load, labels, split by whole days) and its tests.
- Perceptron, gradient descent, neural network, regularization (NumPy): src/learning/ and their tests.
- CNN (Keras): src/vision/, models/sky_cnn.keras, and their tests; TensorFlow was linked from Anaconda's base.
- Figures and tables in results/, run_all.py, docs/QUESTIONS.md, docs/OVERNIGHT_REPORT.md and the sections of docs/LEARNING_NOTES.md.
- Fresh Claude subagents reviewed each module; Claude fixed the gaps they found. Two wrong claims of Claude's own were corrected (see the report).
- Claude chose every hyperparameter. Two choices are left for the student in docs/QUESTIONS.md: the low-sun images and the 0.85 threshold.
- What I checked or changed: (fill in)

## 1 Dec 2026: Claude Code, second run (data decisions, test-day comparison, agent, rebuild)
- Applied the two label decisions (low-sun cut, clear from 0.80). Claude recommended both in the chat app; the student accepted them by starting the run of docs/RUN_DEC1.md.
- Wrote src/data/figures.py, src/learning/model_comparison.py, src/agent/, demo.py and their tests, and changed the data step, features.py and run_all.py.
- Retrained every model with unchanged settings, and rebuilt results/ from an empty folder.
- Chose the replay's rules (the hour's photo, the real solar at low sun, how a decision is carried out, which day "changes most"): docs/RUN_DEC1_REPORT.md lists them.
- Wrote docs/RUN_DEC1_REPORT.md, the answers in docs/QUESTIONS.md and the new parts of docs/LEARNING_NOTES.md. A fresh Claude subagent reviewed each milestone; Claude fixed the gaps it found.
- What I checked or changed: (fill in)

## 1 Dec 2026: Claude Code, spare energy, demo day and the two lost days
- At the student's request: set GAME_SPARE_KWH to 4.7, changed the demo's days and added --day, and traced 2017-09-20 and 2019-08-10 for docs/LEARNING_NOTES.md. Updated the tests; ideas went to docs/LATER.md. Labels, models and their settings are frozen.
- What I checked or changed: (fill in)
