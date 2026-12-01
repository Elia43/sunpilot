# Questions for the student

The images mentioned below are in the 30 Nov version of results/label_samples.png (commit a7859b0); the file has since been rebuilt. Decisions Claude left open on the night of 30 Nov. Both were answered on 1 Dec, from the training data and the sample images, before retraining and not from any model's score. Claude recommended the answers; the student accepted them by starting the run of docs/RUN_DEC1.md.

## 1. Data: what to do with low-sun images (Day 2)
- **What I saw:** some images labelled overcast show a blue sky at sunrise or sunset (for example the first image of results/label_samples.png). Near the horizon the output is tiny and the ratio k is unreliable.
- **How much:** 48% of the overcast training labels (33% of partly cloudy, 4% of clear) come from moments when even a clear sky gives less than 5 kW (the peak is about 30 kW).
- **Why it matters:** it puts wrong labels in all the models, and it lowers how far any of them can get. It also makes the sky look cloudier at low sun than it is.
- **Options:** (a) keep it and report it as a limitation; (b) drop images whose clear-sky PV is below 5 kW from train, validation and test (one line in src/data/dataset.py, then rerun everything); (c) label those by something else. I did nothing: the brief's rule stays until you choose. I recommend (b), because the planner also needs no label when there is almost no sun.

- **Answer (1 Dec 2026): option (b).** Every image whose clear-sky PV is below 5 kW is dropped from training, validation and test (`MIN_CLEAR_SKY_KW` in src/data/labels.py). k is a ratio, and with a tiny bottom number it is unreliable; the planner needs no sky label when there is almost no sun. It removed 2,590 of 15,828 training images, 609 of 3,822 validation images and 1,999 of 14,003 test images.
- **Likely question:** *Isn't dropping hard images cheating?* No: the rule uses the clear-sky PV, not the photo, the label or any model's score, and it is the same for every part. The labels there are unreliable, whatever the image looks like. The test days did become easier to label, so the old and new scores can't be compared directly.

## 2. Data: is 0.85 the right threshold for clear? (Day 2)
- **What I saw:** because the reference is the 95th percentile, an ordinary clear day scores about 0.85 to 0.95, so many clear skies sit just on the border. 19% of the training images have k between 0.80 and 0.90.
- **How much:** with 0.85, 64% of the training images and 53% of the test images are clear; with 0.80, 70% and 60%.
- **What to do:** look at results/label_samples.png (the images in the middle row with k near 0.85) and tell me whether to change `THRESHOLDS` in src/data/labels.py. Then rerun.
- **Answer (1 Dec 2026): 0.80.** `THRESHOLDS = [0.40, 0.80]`. The reference is the 95th percentile, so an ordinary clear sky scores about 0.85 to 0.95, not 1, and the samples showed clear skies at k = 0.79 and 0.85 labelled partly cloudy. Overcast stays below 0.40. With both decisions, 80% of the training images and 67% of the test images are clear.
- **Likely question:** *Why 0.80 and not 0.75 or 0.90?* The histogram (results/k_histogram.png) has one tall peak around 0.93 that ends near 0.80. A border inside the peak splits one kind of sky into two classes; one much lower would call real cloud clear. It is a judgement: no model's score was used.
