# SunPilot: an AI energy agent for Lebanese homes

A home with rooftop solar, a battery, a few hours of EDL (state) power a day and a generator subscription. SunPilot:
- reads the sky with a CNN (clear, partly cloudy or overcast), which scales the solar forecast;
- plans each hour's battery use and appliance timing (water pump, heater, washing machine) at the lowest cost with A* search, re-planning every hour;
- bargains over selling spare noon solar to the neighbour with minimax and alpha-beta pruning.

Artificial Intelligence course, final project. Every graded section (C to I) runs on its own; see PLAN.md.

## Run
Inside the conda environment `sunpilot`:
- Tests: `python -m pytest -q`
- Rebuild every figure and table in results/: `python run_all.py`
- Demo: `python demo.py`

## Data
SKIPP'D, Stanford sky images and solar power output, 2017 to 2019 (CC BY 4.0): https://huggingface.co/datasets/torchgeo/skippd
notebooks/colab_make_subset.ipynb builds data/processed/skippd_subset.npz in Google Colab.

Nie Y, Li X, Scott A, Sun Y, Venugopal V, Brandt A. SKIPP'D: A SKy Images and Photovoltaic Power Generation Dataset for short-term solar forecasting. Solar Energy 255 (2023) 171-179.

## AI use
See docs/AI_USAGE.md.
