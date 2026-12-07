# SunPilot: an AI energy agent for a Lebanese home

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
| `python -m pytest -q` | Runs the 216 tests (about 2–3 minutes) |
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
