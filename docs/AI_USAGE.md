# AI use

The brief requires acknowledging AI-generated material. Each entry: the date, what the AI produced, and what I checked or changed myself.

## 18 to 30 Nov 2026: Claude (chat app)
- Compared project ideas against the brief and helped choose and scope this topic.
- Found the dataset (SKIPP'D, Stanford) and the sources for Lebanese generator and EDL prices.
- Wrote the planner prototype (sunpilot_planner_demo.py), PLAN.md, CLAUDE.md, the two Claude Code skills in .claude/skills/, and the Colab notebook that builds the data subset (notebooks/colab_make_subset.ipynb).
- What I checked or changed: I compared project ideas against the brief and chose this topic, asked for a data route that fits my laptop's disk space and Wi-Fi, ran the Colab notebook myself to build the data subset, checked the sample images, and moved the data file into the project.

## 30 Nov 2026: Claude Code (setup, Day 1 planner, Day 2 game)
- Setup: created the `sunpilot` conda environment (Python 3.12.7) offline from Anaconda's cached packages, moved the two skills into .claude/skills/, initialised git, extended tests/test_setup.py.
- Data: downloaded 2 MB of hourly PVGIS output for Beirut and kept the November rows in data/pvgis/.
- Search planner (section C): turned sunpilot_planner_demo.py (also written by Claude) into src/config.py and src/planner/ (energy.py, search.py, rule.py, pvgis.py, comparison.py), with tests, results/planner_comparison.csv and docs/search_formulation.md.
- Bargaining game (section D): wrote src/game/ (bargaining.py, search.py, results.py, play.py), its rules, tests and results/alphabeta_nodes.csv.
- Wrote run_all.py's two steps and the three sections of docs/LEARNING_NOTES.md. Fresh Claude subagents reviewed each milestone, and Claude fixed the gaps they found.
- Not verified by Claude: no generator tariff newer than September 2026 was found, the month of the EDL tariff and of the exchange rate was not recorded, and EDL hours, load profile, battery size and spare kWh are assumptions (marked in src/config.py).
- What I checked or changed: I started each run and read Claude Code's reports. I had not yet checked the code line by line; I do that with /explain-back from 1 Dec.

## 1 Dec 2026: Claude Code, overnight run (data, sections E, F, G, H and I)
- Milestone 0: committed the CLAUDE.md change made in the chat app and rewrote the price-source comments in src/config.py.
- Data step: src/data/ (load, labels, split by whole days) and its tests.
- Perceptron, gradient descent, neural network, regularization (NumPy): src/learning/ and their tests.
- CNN (Keras): src/vision/, models/sky_cnn.keras, and their tests; TensorFlow was linked from Anaconda's base.
- Figures and tables in results/, run_all.py, docs/QUESTIONS.md, docs/OVERNIGHT_REPORT.md and the sections of docs/LEARNING_NOTES.md.
- Fresh Claude subagents reviewed each module; Claude fixed the gaps they found. Two wrong claims of Claude's own were corrected (see the report).
- Claude chose every hyperparameter. Two choices are left for the student in docs/QUESTIONS.md: the low-sun images and the 0.85 threshold.
- What I checked or changed: I reviewed the report with Claude in the chat app, looked at results/label_samples.png, and accepted Claude's recommendation on both data questions: drop the low-sun images, and start clear at k = 0.80.

## 1 Dec 2026: Claude Code, second run (data decisions, test-day comparison, agent, rebuild)
- Applied the two label decisions (low-sun cut, clear from 0.80). Claude recommended both in the chat app; the student accepted them by starting the run of docs/RUN_DEC1.md.
- Wrote src/data/figures.py, src/learning/model_comparison.py, src/agent/, demo.py and their tests, and changed the data step, features.py and run_all.py.
- Retrained every model with unchanged settings, and rebuilt results/ from an empty folder.
- Chose the replay's rules (the hour's photo, the real solar at low sun, how a decision is carried out, which day "changes most"): docs/RUN_DEC1_REPORT.md lists them.
- Wrote docs/RUN_DEC1_REPORT.md, the answers in docs/QUESTIONS.md and the new parts of docs/LEARNING_NOTES.md. A fresh Claude subagent reviewed each milestone; Claude fixed the gaps it found.
- What I checked or changed: I started the run of docs/RUN_DEC1.md and reviewed its report with Claude in the chat app.

## 1 Dec 2026: Claude Code, spare energy, demo day and the two lost days
- At the student's request: set GAME_SPARE_KWH to 4.7, changed the demo's days and added --day, and traced 2017-09-20 and 2019-08-10 for docs/LEARNING_NOTES.md. Updated the tests; ideas went to docs/LATER.md. Labels, models and their settings are frozen.
- What I checked or changed: I accepted Claude's answers on the demo day (2019-10-19) and the spare energy (4.7 kWh). I ran python demo.py myself on 1 Dec: both days matched results/agent_replay.csv, and I played the bargaining game as the buyer.

The five "What I checked or changed" lines above were drafted by Claude (chat app) on 1 Dec 2026 from our conversation; I read them and correct anything that is not accurate.

## 1 Dec 2026: Claude (chat app), slides and report
- Drafted the 19 slides (Claude Slides) and the technical report (Claude Docs) from results/, logs/ and docs/, and exported them to deliverables/ (SunPilot_slides.pptx, SunPilot_report.docx, SunPilot_report.pdf).
- What I checked or changed: I studied the slides for my talk, and on 7 Dec I asked for a full check of the slides and the report against the brief (see the 7 Dec entry).

## 1 to 5 Dec 2026: Claude (chat app), study material
- Wrote three study files outside the project: a briefing for a tutor chat, a talk script with what to say on each slide, and a code guide that explains every file and lists live code changes to practise. The search and game changes were run on a copy of the code.
- What I checked or changed: I asked for these files to prepare for the oral exam, and I am studying the slides and the code with them.

## 7 Dec 2026: Claude (chat app), check against the brief and corrections
- Checked the slides and the report against the brief and the files in results/, together with a grading report from another Claude chat (6 Dec).
- Corrected five statements in the slides, their speaker notes and the report:
  - why A* saves more states on sunny days (re-measured on a copy of the planner);
  - how the test days were used;
  - what the seller's $0.35 in the game is (the 10-cent floor);
  - the AI-use wording (Claude also drafted the plan);
  - the battery goal (at least 5 kWh).
- Added the roles of the CNN's layers to slide 13 and to the report.
- Added to the report:
  - the backpropagation equations;
  - a note that the lambdas were chosen on the validation set;
  - a note that the sigmoid neuron only just beats always saying clear on validation;
  - a note that the 55% saving is measured against one inverter rule.
- Rewrote README.md.
- What I checked or changed: I asked for this check after my friends questioned parts of the project, gave Claude the grading report of 6 Dec to check against, and asked for every fix to be saved in deliverables/.

## 7 Dec 2026: Claude Code, end-of-line study comments
- Claude Code added plain-English end-of-line comments to the code files as a study aid. No code changed: line counts, syntax trees and the 216 tests were checked.
- What I checked: I asked for these comments to understand and explain my code, approved a sample of 10 commented lines before the full run, and read the final report: 216 tests passed and no code changed.

The four "What I checked" lines of 1 Dec (slides and report), 1 to 5 Dec and 7 Dec were drafted by Claude (chat app) on 7 Dec 2026 from our conversation; I read them and correct anything that is not accurate.

## 16 Dec 2026: Claude Code, public GitHub release
- Added a portfolio section to the top of README.md: a one-line pitch, a results table, a demo sample, a diagram of how the agent works with the CNN confusion matrix, the tech stack and the limitations. The text that was already there is kept below it (its title is now "## The course project" and the test time "about 7 minutes"), with a License section at the end. Every number comes from results/, and the demo sample comes from a new run of `python demo.py --no-game`.
- Added an MIT LICENSE for the code. The SKIPP'D data (CC BY 4.0) stays linked, not copied.
- Added `~$*` (PowerPoint lock files) to .gitignore, and pinned requirements.txt to the versions installed in the `sunpilot` environment.
- Checked that skippd_subset.npz and logs/ stay ignored and that no tracked file is over 50 MB, then ran the 216 tests (216 passed). No code or results changed, and Claude did not edit the deliverables.
- Committed the student's 10 Dec slides (deliverables/SunPilot_slides.pptx, the version presented) with this release.
- Created the public GitHub repository and added its description and topics.
- What I checked or changed: I asked for this release, had every README number checked against results/ by Claude in the chat app, chose to publish my 10 Dec slides and the working notes, and approved the commit and the push.

## 23 Dec 2026: Claude (chat app), automatic tests on GitHub
- Added .github/workflows/tests.yml: GitHub Actions installs the packages and runs the tests on every push.
- On a fresh copy without the sky images, tests/test_cnn_report.py::test_saved_metrics_match_the_saved_model failed because skippd_subset.npz was missing. It is now skipped when that file is missing, like the 17 other tests that need it. With the file, it runs as before.
- Ran the workflow's steps on a fresh copy: 198 passed, 18 skipped. Added a test badge and this detail to README.md. No code in src/ and no results changed.
- What I checked or changed: I approved this change before it was published.
