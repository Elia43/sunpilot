# Run of 1 Dec: clean labels, every model on the test days, the agent, a clean rebuild

Read CLAUDE.md, PLAN.md (Day 6), docs/QUESTIONS.md and docs/OVERNIGHT_REPORT.md first, then do milestones 7 to 10 below in order.

## How to work in this run
- The student is away. Don't ask questions: take the most reasonable reading, note it in the report and carry on.
- Close each milestone yourself with the steps of .claude/skills/finish-module/SKILL.md: tests with their output, a review by one fresh subagent (correctness and graded requirements only), KEY lines, LEARNING_NOTES, commit. Skip its question to the student: the student fills in the "What I checked or changed" lines of docs/AI_USAGE.md. Don't edit those lines.
- Keep every setting as it is (epochs, learning rates, layer sizes, lambdas), even if a validation score drops. No new features: ideas go to docs/LATER.md.
- Never choose anything from a test score: the test days are measured once, after training.
- Never weaken or delete a test to make code pass.
- Run training and run_all.py in the background, with logs in logs/. Don't touch Anaconda's base environment or the TensorFlow files it shares with sunpilot.
- If the usage limit is close, finish the current milestone, commit, write the report, then stop.

## The two decisions (docs/QUESTIONS.md)
Recommended by Claude in the chat app on 1 Dec after looking at results/label_samples.png. Running this file means the student accepted them.
1. Low-sun images, option (b): drop every image whose clear-sky PV is below 5 kW (about a sixth of the 30 kW peak) from training, validation and test. Why: k = PV / clear-sky PV is unreliable when the clear-sky PV is tiny (the samples show blue skies at sunrise labelled overcast), and the planner needs no sky label when there is almost no sun.
2. Clear threshold: 0.80 instead of 0.85; overcast stays below 0.40. Why: the reference is the 95th percentile, so an ordinary clear sky scores about 0.85 to 0.95, not 1; the samples show clear skies at k = 0.79 and 0.85 labelled partly cloudy.

Both were decided from the training data and the sample images, before retraining, and not from any model's score. Write them, dated, as answers in docs/QUESTIONS.md and in the data section of docs/LEARNING_NOTES.md, each with a likely question.

## Milestone 7: apply the decisions (data step)
- src/data/labels.py: MIN_CLEAR_SKY_KW = 5.0 and THRESHOLDS = [0.40, 0.80]. load_dataset drops the low-sun images from every part.
- Update everything that still says 0.85: comments, docstrings, tests, CLAUDE.md's Data section, LEARNING_NOTES and the SKY_FACTOR comment in src/config.py.
- SKY_FACTOR: set each class's value to the mean k of that class on the training images, printed by the data step, so the forecast matches the labels; say so in its comment. If the clear day's spare energy changes, fix GAME_SPARE_KWH's comment.
- Tests: no image in any part has a clear-sky PV below the cut; k = 0.80 is clear and k = 0.79 partly cloudy.
- `python -m src.data.dataset` prints how many images the cut removed from each part, the new class counts and each class's mean k, and saves results/label_samples.png again and results/k_histogram.png (k of the training images, with both thresholds drawn).

## Milestone 8: every model on the new labels and the test days
- Retrain on the new labels with the same settings: perceptron, sigmoid neuron, NumPy network, the regularization table and the CNN (background, log in logs/cnn_train.log).
- Measure the perceptron, the sigmoid neuron and the NumPy network on the 20 official test days too, once.
- results/model_comparison.csv, written by run_all.py: one row per model plus one for always saying clear; task, train, validation and test accuracy, and for the three-class models the test macro F1 and per-class recall. The cut raises the always-clear baseline, so say in the notes why macro F1 matters more than accuracy.

## Milestone 9: the agent (Day 6 of PLAN.md)
- src/agent/ and tests/test_agent.py; add src/agent/ to CLAUDE.md's Layout. Every hour the CNN labels that hour's photo of a test day; SunPilot assumes that sky for the rest of the day (forecast = the Beirut clear-day profile x SKY_FACTOR), re-plans with A* from the current hour and battery level, and carries out only this hour's decision. The hour's real solar is the Beirut profile x that hour's real k. Never give the planner a future photo.
- A photo below the low-sun cut gets no label: keep the last forecast (before the day's first label, assume clear). For the real solar in those hours, pick one simple rule, use it for every strategy, and write it in docs/.
- results/agent_replay.csv: each of the 20 test days' cost for four strategies facing the same real solar: SunPilot; a midnight plan that assumes a clear day and never re-plans (no camera); a perfect forecast (one A* plan that knows the day's real solar); the inverter rule. Add the totals.
- Tests, kept fast with one or two days: hour h's decision doesn't change when a later photo changes; the battery stays within its limits; the perfect forecast never costs more than SunPilot or the midnight plan on the same day.
- demo.py: replays the clearest test day and the test day whose sky changes most, printing each hour as it goes (time, CNN label, A* decision, the hour's cost), then plays the bargaining game with the user as the buyer. It loads the saved CNN, never retrains, and the replay takes under two minutes. When you run it yourself, pipe the buyer's answers or add a --no-game option.

## Milestone 10: clean rebuild and report
- Delete every file in results/ except .gitkeep, and models/sky_cnn.keras (git keeps the old ones). Run `python run_all.py` in the background with its log in logs/run_all.log. It must retrain the CNN and rebuild every figure and table, including model_comparison.csv and agent_replay.csv. Compare the CNN's test accuracy with milestone 8's: the same, or how far apart.
- `python -m pytest -q` passes.
- Add a dated entry for this run to docs/AI_USAGE.md.
- docs/RUN_DEC1_REPORT.md, short, tables first: what changed; the overnight numbers against the new ones (the test labels changed too, so this is not a pure model comparison); the model table; the agent's 20-day totals; what was not done; what the student should check first.

## The finish line (the student pastes this as /goal)
every milestone in docs/RUN_DEC1.md is done and committed, with this evidence shown in the conversation: the data step's printout (images removed from each part, new class counts, each class's mean k), python -m pytest -q passing, the end of logs/run_all.log from a run that started with an empty results folder and retrained the CNN, results/model_comparison.csv, the totals of results/agent_replay.csv, the replay part of python demo.py, and git log --oneline -6; or stop after 40 turns
