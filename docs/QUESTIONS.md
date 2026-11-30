# Questions for the student

Decisions I did not make for you. Nothing here blocks the build: the code uses CLAUDE.md's rules as written.

## 1. Data: what to do with low-sun images (Day 2)
- **What I saw:** some images labelled overcast show a blue sky at sunrise or sunset (for example the first image of results/label_samples.png). Near the horizon the output is tiny and the ratio k is unreliable.
- **How much:** 48% of the overcast training labels (33% of partly cloudy, 4% of clear) come from moments when even a clear sky gives less than 5 kW (the peak is about 30 kW).
- **Why it matters:** it puts wrong labels in all the models, and it lowers how far any of them can get. It also makes the sky look cloudier at low sun than it is.
- **Options:** (a) keep it and report it as a limitation; (b) drop images whose clear-sky PV is below 5 kW from train, validation and test (one line in src/data/dataset.py, then rerun everything); (c) label those by something else. I did nothing: the brief's rule stays until you choose. I recommend (b), because the planner also needs no label when there is almost no sun.

## 2. Data: is 0.85 the right threshold for clear? (Day 2)
- **What I saw:** because the reference is the 95th percentile, an ordinary clear day scores about 0.85 to 0.95, so many clear skies sit just on the border. 19% of the training images have k between 0.80 and 0.90.
- **How much:** with 0.85, 64% of the training images and 53% of the test images are clear; with 0.80, 70% and 60%.
- **What to do:** look at results/label_samples.png (the images in the middle row with k near 0.85) and tell me whether to change `THRESHOLDS` in src/data/labels.py. Then rerun.
