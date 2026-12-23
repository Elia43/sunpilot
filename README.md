# SunPilot

[![tests](https://github.com/Elia43/sunpilot/actions/workflows/tests.yml/badge.svg)](https://github.com/Elia43/sunpilot/actions/workflows/tests.yml)

**An AI agent that runs the battery and appliances of a Lebanese solar home from sky photos: a CNN reads the sky, A* plans the day, and alpha-beta bargains with the neighbour.**

## Results

| What | Result |
|---|---|
| Electricity bill over 20 real test days | **$33.88** against $74.71 for a typical inverter rule (**55% less**) |
| A* against uniform-cost search (UCS) | Same cheapest plan, with **56% fewer states** searched on a clear day (7,555 against 17,357) |
| Alpha-beta against minimax | Same move after checking **312 positions instead of 1,259** (full depth) |
| Sky CNN (clear / partly cloudy / overcast) | **0.810 accuracy**, **0.723 macro F1** on 12,004 test images |

Every number here is written by `python run_all.py` into `results/`.

## Demo

`python demo.py --no-game` replays two test days hour by hour. Part of the cloudy day:

```text
A cloudy test day: 2019-10-19 (mean k 0.47)
time   CNN label                battery     appliances       solar     level      cost
08:00  no photo (clear)         hold        -                0.80 kWh   2.30 kWh  $0.00
09:00  overcast                 auto        -                0.80 kWh   2.60 kWh  $0.00
10:00  partly cloudy            auto        -                1.45 kWh   3.55 kWh  $0.00
11:00  partly cloudy            auto        -                2.95 kWh   6.00 kWh  $0.00
12:00  clear                    auto        heater           2.05 kWh   6.05 kWh  $0.00
13:00  overcast                 auto        -                1.90 kWh   7.45 kWh  $0.00
...
17:00  overcast                 fill        pump             0.00 kWh  10.00 kWh  $0.95
18:00  no photo (overcast)      hold        washer + heater  0.00 kWh  10.00 kWh  $1.12
...
Day's cost: SunPilot $3.16, midnight plan $4.01, perfect forecast $2.73, inverter rule $3.85
```

Because it re-plans every hour from the latest photo, SunPilot beats a plan fixed at midnight ($3.16 against $4.01).

## How it works

```text
 sky photo ──► CNN (Keras) ──► solar forecast ──► A* planner ──► carry out one hour
 (this hour)   clear /         Beirut hourly       battery use,       │
               partly cloudy / profile × label     pump, heater,      │
               overcast                            washer timing      │
     ▲                                                                │
     └──────────────────── next hour: new photo, re-plan ◄────────────┘
```

Spare daytime solar is offered to the neighbour in a bargaining game, solved with minimax and alpha-beta pruning.

How well the CNN reads the sky on the 20 test days:

![Confusion matrix of the sky CNN](results/confusion_matrix.png)

## Tech stack

- **Python 3.12**
- **NumPy**: the perceptron, gradient descent and a neural network with backpropagation, all written from scratch (no scikit-learn models, Keras or PyTorch for these)
- **Keras / TensorFlow 2.19**: the sky-image CNN
- **pytest**: 216 tests. GitHub Actions runs them on every push, except the 18 that need the sky images

## Limitations

- The sky images are Californian (SKIPP'D, Stanford), but the sun profile is Beirut's (PVGIS). The CNN was not tested on Beirut skies.
- There is one photo per hour and none at night, so the planner assumes the current sky lasts for the rest of the day.
- The 55% saving is measured against one inverter rule, not against every possible strategy.

---

## The course project

Artificial Intelligence course, final project · Elia Khater · December 2026

SunPilot runs a Lebanese home that has rooftop solar, a 10 kWh battery, a few hours of state power (EDL) a day and a generator subscription. Every hour it does four things:

1. It reads the sky from a camera image with a CNN.
2. It turns that label into a solar forecast for a Beirut roof.
3. It re-plans the battery and the appliances with A* search.
4. It carries out the first hour of the plan.

SunPilot also sells its spare daytime solar to the neighbour in a bargaining game, solved with minimax and alpha-beta pruning. Over 20 real test days its bill was $33.88, against $74.71 for a typical inverter rule.

## Deliverables

| Deliverable | Where |
|---|---|
| Presentation | `deliverables/SunPilot_slides.pptx` |
| Technical report | `deliverables/SunPilot_report.pdf` (also `.docx`) |
| Python code | `src/`, `run_all.py`, `demo.py`, `tests/` (216 tests) |
| Dataset | SKIPP'D, link under Data below |

## Where each part of the brief is

| Brief section | Code |
|---|---|
| Data and labels | `src/data/` |
| C. Search (BFS, DFS, UCS, A*) | `src/planner/` |
| D. Adversarial search (minimax, alpha-beta) | `src/game/` |
| E. Perceptron | `src/learning/perceptron.py` |
| F. Gradient descent | `src/learning/gradient_descent.py` |
| G. Neural network and backpropagation (NumPy) | `src/learning/nn_numpy.py` |
| H. CNN (Keras) | `src/vision/` |
| I. Regularization (L1, L2) | `src/learning/regularization.py` |
| Model comparison | `src/learning/model_comparison.py` |
| The agent and the 20-day replay | `src/agent/` |

Every price, size and setting is in `src/config.py`, each with its source or marked as an assumption.

## Setup

1. Use Python 3.12 and install the packages in `requirements.txt`. The project used a conda environment named `sunpilot`, and one test checks that name:

   ```
   conda create -n sunpilot python=3.12
   conda activate sunpilot
   pip install -r requirements.txt
   ```

2. Get the sky images. They are not included because the file is 281 MB.
   - Open `notebooks/colab_make_subset.ipynb` in Google Colab. It downloads SKIPP'D and builds `skippd_subset.npz`.
   - Put that file in `data/processed/`.
   - The Beirut sunlight data (`data/pvgis/`) and the trained CNN (`models/sky_cnn.keras`) are already included.

## Run

| Command | What it does |
|---|---|
| `python -m pytest -q` | Runs the 216 tests (about 7 minutes). Without the sky images, 18 of them are skipped |
| `python run_all.py` | Rebuilds every table and figure in `results/` in 10 steps |
| `python demo.py` | Replays a sunny and a cloudy test day hour by hour, then lets you play the buyer in the bargaining game |
| `python demo.py --day 2017-09-20 --no-game` | Replays any one of the 20 test days, without the game |
| `python -m src.planner.comparison` | BFS, DFS, UCS, A* and the inverter rule on three days |
| `python -m src.game.search` | Minimax against alpha-beta at full depth |

Every module in `src/` also runs on its own with `python -m src.<folder>.<file>`.

Two commands are slow and replace saved files:
- `python -m src.vision.cnn` retrains the CNN (about 6 minutes) and overwrites the saved model.
- `python -m src.planner.pvgis` downloads the sunlight data again.

## Data

- **SKIPP'D** (Stanford, 2017 to 2019, CC BY 4.0): sky images and the solar output of the same minute. Available at https://huggingface.co/datasets/torchgeo/skippd.
  - Nie Y, Li X, Scott A, Sun Y, Venugopal V, Brandt A. SKIPP'D: a sky images and photovoltaic power generation dataset for short-term solar forecasting. *Solar Energy* 255 (2023) 171–179.
- **PVGIS 5.3** (EU Joint Research Centre): hourly output of a 5 kWp roof in Beirut, every November day from 2019 to 2023. See `data/pvgis/README.md`.

## AI use

Claude (Anthropic) was used throughout this project:
- It helped scope the topic and find the data and price sources.
- It drafted the plan and wrote most of the code and tests.
- It drafted the report and the slides.

I made the final decisions on its recommendations. `docs/AI_USAGE.md` logs each use and what I checked.

## License

The code is under the [MIT License](LICENSE). The SKIPP'D data is CC BY 4.0 and is not included here. It is linked under Data above.
