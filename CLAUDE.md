# SunPilot

University AI course final project. An agent for a Lebanese home with rooftop solar, a battery, a few hours of EDL (state power) a day and a generator subscription:
- a CNN reads sky images and labels them clear, partly cloudy or overcast, which scales the solar forecast;
- a search planner picks each hour's battery use and appliance timing (water pump, heater, washing machine) at the lowest cost;
- a minimax game bargains over selling spare daytime solar to the neighbour.

The professor will ask the student to explain any line and to change code live. Prefer short, clear code over clever code.

## Course rules
- Each graded section must be visible and runnable on its own: C search (BFS, DFS, UCS, A*), D minimax with alpha-beta, E perceptron, F gradient descent, G neural network with backpropagation, H CNN, I L1/L2 regularization.
- E, F, G and I: NumPy only, written from scratch. Never use scikit-learn models, Keras or PyTorch for them (scikit-learn metrics are fine).
- H: Keras.
- The brief requires acknowledging AI use. At the end of each session, append a dated entry to docs/AI_USAGE.md: what Claude wrote, and what the student checked or changed.

## Layout
- notebooks/     colab_make_subset.ipynb: builds the data subset in Google Colab
- src/data/      load the subset, labels, train/validation split
- src/learning/  perceptron.py, gradient_descent.py, nn_numpy.py, regularization.py
- src/vision/    cnn.py
- src/planner/   energy model and BFS/DFS/UCS/A* (start from sunpilot_planner_demo.py)
- src/game/      bargaining game, minimax, alpha-beta
- src/agent/     the hourly loop (see, forecast, re-plan, act), the test days, the four-strategy table
- src/config.py  prices, tariffs and system sizes, each with its source and month
- demo.py        terminal demo: hour-by-hour replay of a test day, then the bargaining game
- tests/         pytest, one file per module (test_planner.py, test_game.py, test_data.py, test_perceptron.py, ...)
- results/       figures and tables, all written by run_all.py
- logs/          logs of downloads and training runs
- docs/          LEARNING_NOTES.md, AI_USAGE.md, LATER.md
- .claude/skills/ finish-module and explain-back

## Commands
- Run everything inside the conda environment `sunpilot`, for example `conda run -n sunpilot python -m pytest -q`.
- Tests: `python -m pytest -q` (one file: `python -m pytest tests/test_planner.py -q`)
- Rebuild every figure and table: `python run_all.py`
- Demo: `python demo.py`

## This laptop
- Windows, with Anaconda in C:\Users\Eliak\anaconda3. conda may not be on PATH: use C:\Users\Eliak\anaconda3\Scripts\conda.exe.
- TensorFlow often lags the newest Python release: check which Python versions it supports before creating the environment.
- Less than 17 GB of free disk space: no large downloads or caches here. Heavy data work runs in Google Colab.
- Slow Wi-Fi: download as little as possible. Reuse what Anaconda already has (for example, clone the base environment offline if its Python suits TensorFlow), and install TensorFlow only when the CNN needs it on Day 5.

## Data
- SKIPP'D (Stanford sky images and PV output, 2017 to 2019, CC BY 4.0): https://huggingface.co/datasets/torchgeo/skippd. Never download it to this laptop: notebooks/colab_make_subset.ipynb builds data/processed/skippd_subset.npz in Google Colab. Never commit data/raw/ or data/processed/ (the small PVGIS profile in data/pvgis/ is committed).
- Keys in skippd_subset.npz:
  - trainval_images (19650, 64, 64, 3) uint8, trainval_pv (kW), trainval_times (datetime64[s]): every 18th image of every one of the 497 trainval days.
  - trainval_all_pv, trainval_all_times: the full minute-by-minute trainval series (349,372 values), for the clear-sky index.
  - test_images, test_pv, test_times: the official test split, 14,003 images over 20 days (10 sunny, 10 cloudy; tell them apart by their daily mean clear-sky index).
- The images are stored in BGR order (checked on 30 Nov: clear skies look orange as stored and blue after swapping channels). Convert to RGB when loading, with images[..., ::-1]: the red-to-blue ratio feature and every figure depend on it.
- Label with the clear-sky index k = PV / clear-sky PV, where clear-sky PV is the 95th percentile of output at the same time of day over the surrounding 30 days, computed from trainval_all_pv only (also for the test days). Labels: k >= 0.80 clear, 0.40 to 0.80 partly cloudy, below 0.40 overcast. Images whose clear-sky PV is below 5 kW (low sun) are dropped from train, validation and test. Both decided on 1 Dec, see docs/QUESTIONS.md. Save sample images per class so the student can check them by eye.
- The official test split is the test set. Take validation from trainval by whole days, never by random image: images minutes apart are near-duplicates and would leak.

## How to work
- Follow PLAN.md in order. Plan first for anything touching more than one file.
- Test first: write the module's tests from its goal in PLAN.md, run them and watch them fail, then write the code until they pass. Never weaken or delete a test to make it pass; if a test itself is wrong, stop and explain why.
- Show evidence, not claims: paste the test output, or the command you ran and what it printed.
- IMPORTANT: in every graded file, mark the 5 to 10 lines that carry the main idea with a `# KEY:` comment that says, in plain words, what the line does. The student learns these lines first.
- Short functions, each with a docstring giving the equation or rule it implements and the array shapes.
- Size budget: keep each new file under about 120 lines and pick the simplest version that meets the brief. If a file grows past that, simplify before adding more.
- Fix random seeds. Every number in the report must come from run_all.py.
- Run long jobs (downloads, training) in the background and write their logs to logs/.
- When reviewing, report only gaps that affect correctness or the brief. Don't add layers, classes or defensive code the project doesn't need.
- The student closes every module with /finish-module, which updates docs/LEARNING_NOTES.md and docs/AI_USAGE.md, then commits. Don't commit a module before that.

## Gotchas
- The A* heuristic (energy still to buy x cheapest price left today) must stay admissible. Test that A* finds the same cost as UCS.
- The camera sees only the current sky. In the agent loop, re-plan every hour from the current hour and battery level, assuming the current sky lasts for the rest of the day. Never give the planner future photos.
- The bargaining game is not strictly zero-sum: a missed deal hurts both sides. Present minimax as the price the seller can guarantee against the toughest buyer.
- Law 318/2023 allows direct sales only to an adjacent property, and no trading system runs yet. Describe the game as future-ready.
- SKIPP'D is Californian sky. Report results on Beirut photos separately, as a domain-shift check.
- The generator tariff changes every month: keep the month and source next to each price in src/config.py.
