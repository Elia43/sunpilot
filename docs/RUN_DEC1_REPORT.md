# Report of the run of 1 Dec 2026 (milestones 7 to 10)

All four milestones are done. `python -m pytest -q`: 212 passed, 2 warnings (protobuf deprecation notes). `python run_all.py` ran from an empty results folder with no saved CNN, in 7 minutes, and ended with exit code 0 (logs/run_all.log).

## What changed

| Milestone | Commit | What |
|---|---|---|
| 7 data | 39eb8fa | images with clear-sky PV below 5 kW dropped; clear starts at k = 0.80; SKY_FACTOR = mean k of each training class |
| 8 models | 8ab220c | everything retrained with the same settings; results/model_comparison.csv |
| 9 agent | b536cdd | src/agent/, demo.py, results/agent_replay.csv |
| 10 rebuild | the commit with this report | clean rebuild, this report |

| Part | Images before | Removed | Left | Overcast | Partly cloudy | Clear |
|---|---|---|---|---|---|---|
| train | 15,828 | 2,590 (16%) | 13,238 | 974 (7%) | 1,707 (13%) | 10,557 (80%) |
| validation | 3,822 | 609 (16%) | 3,213 | 258 (8%) | 417 (13%) | 2,538 (79%) |
| test | 14,003 | 1,999 (14%) | 12,004 | 1,446 (12%) | 2,575 (21%) | 7,983 (67%) |

Mean k of each class (training), now SKY_FACTOR: overcast 0.24, partly cloudy 0.63, clear 0.93.

## Models: overnight against now

The labels changed, including the test labels, so this is not a pure model comparison.

| Model | Validation, overnight | Validation, now | Test, overnight | Test, now | Test macro F1, overnight | Test macro F1, now |
|---|---|---|---|---|---|---|
| Perceptron (clear vs. cloudy) | 0.720 | 0.833 | - | 0.758 | - | - |
| Sigmoid neuron (clear vs. cloudy) | 0.674 | 0.797 | - | 0.703 | - | - |
| NumPy network | 0.811 | 0.877 | - | 0.798 | - | 0.686 |
| CNN | 0.824 | 0.885 | 0.783 | 0.810 | 0.757 | 0.723 |
| Always clear | 0.647 | 0.790 | 0.530 | 0.665 | - | 0.266 |

- **Accuracy rose mostly because the baseline did.** The CNN was 0.253 above always-clear on the test days; now it is 0.145 above. Its macro F1 fell from 0.757 to 0.723, and its partly cloudy recall from 0.62 to 0.53.
- CNN test recall now: overcast 0.81, partly cloudy 0.53, clear 0.90. NumPy network: 0.63, 0.49, 0.93.
- **Regularization (300 images), train / validation accuracy:** none 1.000 / 0.833; L1 0.887 / 0.841; L2 0.907 / 0.852; too strong 0.810 / 0.790.
- **Clean rebuild against milestone 8:** the retrained CNN gives exactly the same test metrics (accuracy 0.8105). Every table came out byte for byte the same except planner_comparison.csv, which holds run times. The .keras file itself differs in its bytes.

## Agent: cost of the 20 test days

| Strategy | Total | Against SunPilot |
|---|---|---|
| Perfect forecast | $28.81 | -$5.07 |
| **SunPilot** | **$33.88** | |
| Midnight plan (no camera) | $36.29 | +$2.41 |
| Inverter rule | $74.71 | +$40.82 |

- Against the midnight plan, SunPilot is cheaper on 6 days, equal on 12 and dearer on 2 (2017-09-20 and 2019-08-10).
- **On 2017-09-20 SunPilot ($4.98) also lost to the inverter rule ($3.82).** The CNN said overcast every hour from 9:00 except 13:00 (clear), while the real k was 0.82 at 12:00 and about 0.4 around it; SunPilot bought 4.85 kWh from the generator against 2.70 for the midnight plan. I did not trace which hourly decision cost most. Most of the $40.82 comes from planning at all: the midnight plan has most of it too.
- The demo's two replays took 25 seconds. On both demo days all three A* strategies cost the same.

## Choices made without asking

- **The hour's photo** is its first one. **An hour's real k** is the mean over its images above the cut; an hour without any takes the nearest measured hour of that day. Written in docs/LEARNING_NOTES.md.
- **When the real sun differs from the forecast**, the plan keeps the battery mode and the inverter adapts the size. A plan that ends below the start level pays the gap at the generator's price.
- **"The day whose sky changes most"** is the largest standard deviation of hourly k over Beirut's sun hours: 2018-01-25. Its solar dips around 11:00 to 13:00 and drops from 15:00, but re-planning changes no cost there, and the demo does not show the camera's value. I did not switch to another measure after seeing the result. 2018-03-09 or 2019-10-19 would show it better: your choice.
- **The test days** were measured after training. The same fixed code then ran on them again (reviews, probes, rebuild, tests, demo) and gave the same numbers. Nothing was changed because of them.

## Not done, or weak

- GAME_SPARE_KWH is still 6, but the clear-day plan now leaves 4.70 kWh. Only its comment was changed, as the instructions say.
- Lambdas and the perceptron's 300 epochs were chosen on the old labels and kept.
- Some blue skies at low sun are still labelled partly cloudy (k = 0.61 at 18:06 in results/label_samples.png).
- The perfect forecast is a proven bound for SunPilot. For the midnight plan it is only tested, on all 20 days.
- California clock hours are used as Beirut clock hours, with summer time left in.
- The bargaining game in the demo was run with piped answers only.

## Check first

1. results/label_samples.png and k_histogram.png: do you agree with the two decisions you accepted?
2. `python demo.py`, and which day to show as the changing one.
3. The KEY lines of src/agent/agent.py, and why SunPilot lost on 2017-09-20.
4. GAME_SPARE_KWH: 6 or 4.7.
5. Your lines in docs/AI_USAGE.md.

## Update, later on 1 Dec

- GAME_SPARE_KWH is now 4.7. The node counts and moves in results/alphabeta_nodes.csv are unchanged; the values scale by 4.7 / 6.
- demo.py now shows the clearest day and 2019-10-19 (picked to illustrate), or any test day with `--day`. `most_changing` is gone.
- 2017-09-20 and 2019-08-10 are traced in docs/LEARNING_NOTES.md. The trace corrects this report: on 2017-09-20 the CNN's label was also not overcast at 18:00 (partly cloudy).
