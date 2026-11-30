# Overnight report, 1 Dec 2026

Milestones 0 to 6 are built, tested and committed. I stopped before Day 6 (the agent). Two questions about the data wait for you in docs/QUESTIONS.md; they blocked nothing.

## What was built

| Milestone | Section | Commit | Main files |
|---|---|---|---|
| 0 tidy-up | - | 413feca | CLAUDE.md, price sources in src/config.py |
| 1 data step | Day 2 | a7859b0 | src/data/load.py, labels.py, dataset.py |
| 2 perceptron | E | 179f64f | src/learning/features.py, perceptron.py, plots.py |
| 3 gradient descent | F | 80820c9 | src/learning/gradient_descent.py |
| 4 neural network | G | 9792c65 | src/learning/nn_numpy.py |
| 5 regularization | I | 061e9e6 | src/learning/regularization.py |
| 6 CNN | H | 7e71179 | src/vision/cnn.py, cnn_report.py, models/sky_cnn.keras |

## Test output

`conda run -n sunpilot python -m pytest -q`:

```
168 passed, 2 warnings in 110.18s (0:01:50)
```

I saw the last lines of that run and did not read the warnings there. In the CNN tests' own run, the two warnings are deprecation notes about protobuf.

`python run_all.py` also ran to the end. Afterwards git showed one changed results file, planner_comparison.csv (it holds run times, which differ on every run). It was run on top of the existing results folder. Its CNN step loaded the saved model and did not retrain it, so whether retraining gives the same model is untested.

## Key numbers

Validation = 99 whole days kept out of training. Test = the 20 official days, used only by the CNN.

| Model | Task | Train | Validation | Test | Always saying clear |
|---|---|---|---|---|---|
| Perceptron (300 epochs) | clear vs. cloudy | 0.704 | 0.720 | - | 0.647 (val) |
| Sigmoid neuron (lr 0.5) | clear vs. cloudy | 0.681 | 0.674 | - | 0.647 (val) |
| NumPy network | three classes | 0.836 | 0.811 | - | 0.647 (val) |
| CNN | three classes | 0.839 | 0.824 | 0.783 | 0.530 (test) |

- **Data:** 398 training days and 99 validation days, no day shared by any two parts. Class counts are in docs/LEARNING_NOTES.md.
- **Gradient descent, loss from 0.6931 after 100 steps:** lr 0.001: 0.6902; lr 0.5: 0.6256; lr 50: 2.9039.
- **Gradient check of the network:** 3.4e-09 (the limit is 1e-5).
- **Regularization (300 images), train / validation accuracy:** none 0.990 / 0.755; L1 0.850 / 0.756; L2 0.900 / 0.766; too strong 0.673 / 0.659.
- **CNN on the test days (macro):** precision 0.746, recall 0.775, F1 0.757. Recall: overcast 0.84, partly cloudy 0.62, clear 0.86.

## What to know before you present

- **Choices made while looking at validation scores:** the lambdas of section I, and the perceptron's 300 epochs (a review had shown me that 300 scored higher on validation than 20). The line itself is kept by training errors. The CNN's early stopping also uses validation. So validation scores are a little optimistic.
- **Corrections:** I first said 66% was the ceiling of a straight line on the two features. A review measured about 72%. I also first used lambda 0.002 for L1 and a comment said validation had chosen it; 0.005 was better and is used now.
- **Reviews:** a fresh subagent reviewed each module (E and F shared one). They found the code correct apart from the points above; most of the gaps were tests that missed deliberate bugs. After those reviews I added tests, and replaced three with stronger versions: the test-day index test (test_data.py), the once-per-epoch test (section G) and an assertion that could never fail (section I). The changes made after each review were not reviewed again.
- **File size:** five of the 47 Python files are over 120 lines: tests/test_perceptron.py 121, tests/test_regularization.py 123, src/learning/nn_numpy.py 124, tests/test_bargaining.py 127 and src/planner/energy.py 130. Some tests were split into more files to stay short; no test was dropped in the split.
- **KEY lines:** the files of sections E, F, G, H and I have 5 to 7 each. The helpers have fewer (features.py 2, cnn_report.py 3, the data files 1 to 4).
- **TensorFlow 2.19** was hard-linked from Anaconda's base, with protobuf, its two libraries and pygments from the local package cache. Because files are shared with base, don't edit them in place.
- **Disk:** 7.8 GB free at the end.

## Open questions

docs/QUESTIONS.md has both, with numbers and options:
1. What to do with low-sun images: 48% of the overcast training labels come from moments when even a clear sky gives under 5 kW.
2. Whether 0.85 is the right threshold for clear: 19% of the training images have k between 0.80 and 0.90.

Changing either means rerunning run_all.py and retraining the CNN (`python -m src.vision.cnn`).

## What to check first

1. results/label_samples.png, then answer the two questions: every model depends on the labels.
2. The "Likely questions" of each section in docs/LEARNING_NOTES.md, then `/explain-back` on one file a day.
3. results/confusion_matrix.png, feature_maps.png and regularization_curves.png: they go on the slides.
4. The line left for you in docs/AI_USAGE.md.
