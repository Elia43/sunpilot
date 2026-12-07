# Learning notes

One section per module, added by /finish-module: what it does in plain words, its key equation, its KEY lines in order, and likely oral-exam questions with short answers.
/explain-back adds the questions you practised and what you got wrong.

## Setup (30 Nov 2026)
- **What it does:** a conda environment named `sunpilot` (Python 3.12.7, a version TensorFlow supports). It was built offline from the package files Anaconda had already cached, so nothing was downloaded. TensorFlow is not in it yet (Day 5).
- **Key equation and KEY lines:** none; this module has no algorithm.
- **Likely questions**
  1. *Why a separate environment?* It fixes the package versions, so the results can be reproduced and other projects can't break them.
  2. *Why Python 3.12 and not the newest?* TensorFlow lags behind new Python releases; 3.12 is supported.
  3. *How is the setup checked?* tests/test_setup.py: folders, imports, Python version, environment name, skills and git.

## Search planner (section C, 30 Nov 2026)
- **What it does:** picks each hour's battery move and which appliances run, so the day's bill is as low as possible. Four searches explore the same states: BFS and DFS ignore cost, UCS and A* use it. A* also uses a lower bound on the cost still to pay, so it opens fewer states than UCS. Files: src/planner/energy.py (the problem), search.py (the four searches), rule.py (replay a plan, and the inverter rule), pvgis.py (Beirut sun), comparison.py (the table).
- **Key equation:** f(s) = g(s) + h(s), with h(s) = cheapest price left today x max(0, demand left - solar left - (level - start level)).
- **KEY lines in order**
  - energy.py: (1) the sky label scales the solar, (2) a battery move can't break the level or 3 kW limits, (3) EDL before the generator, (4) the cost of one hour, (5) drop choices that leave a load no time, (6) drop levels that can't get back to the start by midnight, (7) the transition: hour + 1, new level, loads marked done, (8) the goal needs the battery back at its start level.
  - rule.py: (1) fixed appliance hours, (2) surplus solar charges the battery, (3) EDL charges it whenever it is on, (4) then battery, then generator, (5) a lower final level must be paid for.
  - search.py: (1) DFS takes the newest state, BFS the oldest, (2) both skip states already reached, (3) take the smallest f, (4) test the goal when a state is taken out, (5) keep only the cheapest path to a state, (6) energy that must still be bought, (7) priced at the cheapest tariff left, (8) UCS = A* with h = 0.
- **Likely questions**
  1. *Why is h admissible?* It assumes no solar is wasted and every missing kWh is bought at the best price left. The real cost can only be equal or higher.
  2. *What happens with h = 0?* A* becomes UCS: same cost, more states expanded.
  3. *Why test the goal when a state is taken out and not when it is put in?* When it is put in, a cheaper path to the goal may still be waiting. When it is taken out, nothing in the queue has a smaller f.

## Bargaining game (section D, 30 Nov 2026)
- **What it does:** SunPilot (MAX) and the neighbour (MIN) take turns over the price of spare daytime solar. Each turn a player accepts the other's offer or concedes; with no price left in between, a player may refuse. Every turn there is less energy left to sell. Minimax finds the amount the seller can guarantee; alpha-beta finds the same amount while visiting fewer positions. Files: src/game/bargaining.py (rules), search.py (minimax, alpha-beta), results.py (node table), play.py (you are the buyer: `python -m src.game.play`).
- **Key equations:** utility = price x energy left; energy left = 4.7 kWh x (1 - turn / 8); evaluation = midpoint of the two offers x energy left; prune when alpha >= beta.
- **KEY lines in order**
  - bargaining.py: (1) even turns are MAX, odd turns MIN, (2) an offer lies strictly between the two standing offers, (3) you can accept only an offer that exists, (4) nobody is forced: refuse when no offer is left, (5) a deal or sunset ends the game, (6) waiting costs energy, (7) MAX wants the utility high, MIN low, (8) the evaluation guesses a deal at the midpoint.
  - search.py: (1) finished games use the utility, cut-off ones the evaluation, (2) the seller keeps the highest value, the buyer the lowest, (3) the window (alpha, beta) is passed down, (4) MAX raises alpha, MIN lowers beta, (5) prune when alpha >= beta, (6) the root starts with a wide-open window.
- **Likely questions**
  1. *Is the game zero-sum?* Not strictly: without a deal both sides lose. Minimax assumes a buyer who only wants the seller to earn little, so it gives a guaranteed amount, not a prediction. (Law 318/2023 allows direct sales only to an adjacent property and no trading system runs yet, so the game is future-ready.)
  2. *Why does alpha-beta return the same move?* It skips only positions that the other player would never let the game reach, so they can't change the best move at the root.
  3. *Why does the value fall until depth 6 and then stay at $0.35, and why does the table start at depth 2?* A shallow search uses the midpoint estimate, which is optimistic; the full depth reaches real ends. At depth 1 every move of the root must be looked at once, so nothing can be pruned.

## Data step (Day 2, 30 Nov 2026)
- **What it does:** loads the SKIPP'D subset, turns the images from BGR to RGB, labels each one with the clear-sky index and splits the trainval days into training (398 days) and validation (99 days). The test set is the official 20 test days. Files: src/data/load.py, labels.py, dataset.py, figures.py (the two pictures). Run `python -m src.data.dataset`.
- **Key equation:** k = PV / clear-sky PV, where clear-sky PV is the 95th percentile of output in the same 5 minutes of the day over the surrounding 30 days, from trainval output only. k < 0.40 is overcast, 0.40 to 0.80 partly cloudy, from 0.80 clear.
- **KEY lines in order:** load.py: (1) the channels are stored as blue, green, red. labels.py: (2) the surrounding 30 days, (3) the same time of day, 95th percentile, (4) k near 1 is full sun, (5) two thresholds give the class. dataset.py: (6) shuffle and split days, not images, (7) every image of a validation day goes to validation, (8) low-sun images are dropped.
- **Two decisions, 1 Dec 2026** (Claude recommended, the student accepted; docs/QUESTIONS.md), made from the training data and the sample images and before retraining:
  - Images with a clear-sky PV below 5 kW are dropped from all three parts: 2,590 of 15,828 train, 609 of 3,822 validation, 1,999 of 14,003 test.
  - Clear starts at k = 0.80 instead of 0.85: an ordinary clear sky scores 0.85 to 0.95 against a 95th percentile.
- **Class counts after both:** train 13,238 images: 80% clear, 13% partly cloudy, 7% overcast; validation 3,213: 79%, 13%, 8%; test 12,004: 67%, 21%, 12%.
- **Mean k of each class (training):** overcast 0.24, partly cloudy 0.63, clear 0.93. These are SKY_FACTOR in src/config.py, so the planner's forecast matches the labels.
- **Likely questions**
  1. *Why split by days?* Images minutes apart are near-duplicates. A random split would put almost the same picture in training and validation, so the validation score would be too good.
  2. *Why not use the test days' output for the clear-sky reference?* It would leak information from the test set into its own labels.
  3. *Why drop images below 5 kW of clear-sky PV?* Near sunrise and sunset both numbers of the ratio are tiny, so k is noisy: blue skies were labelled overcast. The rule looks only at the clear-sky PV, so it never uses a model's score.
  4. *Why is clear k >= 0.80 and not 1?* The reference is the best 5% of the surrounding days, so an ordinary clear sky gives about 0.93. The peak of the histogram (results/k_histogram.png) ends near 0.80. At low sun some blue skies still fall below it (k = 0.61 at 18:06 in the samples), so the labels are better, not perfect.

## Perceptron (section E, 30 Nov 2026)
- **What it does:** decides clear or cloudy from two numbers, the mean brightness and the red-to-blue ratio of the image. It is the simplest model: one line through the plane of the two features. Files: src/learning/features.py, perceptron.py, plots.py. Run `python -m src.learning.perceptron`.
- **Key equations:** prediction = 1 if w . x + b > 0 else 0; w = w + lr (y - prediction) x; b = b + lr (y - prediction).
- **KEY lines in order:** features.py: (1) clouds are grey, a clear sky is blue, (2) standardize with training statistics only. perceptron.py: (1) fire above zero, (2) the error is +1, 0 or -1, (3) move toward a missed example, away from a wrongly fired one, (4) visit the examples in a random order, (5) keep the best line seen (the pocket).
- **Result (labels of 1 Dec):** 300 epochs, accuracy 0.826 train, 0.833 validation, 0.758 test, against 0.790 (validation) and 0.665 (test) for always saying clear. The classes overlap, so errors stay high and the line jumps every epoch; the pocket keeps the line with the fewest training errors (2,297 of 13,238).
- **Likely questions**
  1. *Why does it reach 100% on the toy set but not here?* The perceptron finds a separating line only if one exists. These sky classes overlap.
  2. *Why the pocket?* On overlapping classes the line never settles. The last line can be poor, so the best one is kept.
  3. *What happens with lr multiplied by 10?* With zero starting weights nothing in the predictions changes: lr only scales w and b together.

## Gradient descent (section F, 30 Nov 2026)
- **What it does:** trains one sigmoid neuron on the same two features by walking down the log loss. File: src/learning/gradient_descent.py. Run `python -m src.learning.gradient_descent`.
- **Key equations:** p = sigmoid(w . x + b); loss = -mean(y ln p + (1 - y) ln(1 - p)); gradient = X^T (p - y) / n; w = w - lr x gradient.
- **KEY lines in order:** (1) the sigmoid squashes a score into a probability, (2) the loss is small when the true answer got a high probability, (3) the error is p - y, (4) the slope is the average of error x input, (5) move against the slope.
- **Result after 100 steps from loss 0.6931 (labels of 1 Dec):** lr 0.001: 0.6826 (too small); lr 0.5: 0.3994 (good); lr 50: 3.2066, it rose in 60 of the 100 steps (too large). Accuracy at the good rate: 0.816 train, 0.797 validation, 0.703 test: it minimises log loss, not the number of errors, so it can score below the perceptron.
- **Likely questions**
  1. *Why is the loss 0.6931 at step 0?* With zero weights every probability is 0.5, and -ln 0.5 = 0.6931.
  2. *Why does a large rate fail?* Each step jumps over the bottom of the valley, so the loss rises.
  3. *How is this different from the perceptron?* It uses the probability instead of a yes/no answer, so every example gives a gradient, and it changes the weights by the average over all of them.

## Neural network (section G, 1 Dec 2026)
- **What it does:** a network with one hidden layer of 64 ReLU units, from the image shrunk to 16x16 pixels (768 numbers) to the probabilities of the three sky classes. Trained from scratch in NumPy. Files: src/learning/nn_numpy.py (network), features.py (`shrink`, `sky_inputs`). Run `python -m src.learning.nn_numpy`.
- **Key equations:** z1 = X W1 + b1; a1 = max(0, z1); probs = softmax(a1 W2 + b2); loss = -mean(ln probability of the true class); output error = probs - true answer.
- **Why ReLU and softmax:** ReLU is cheap and its slope of 1 keeps gradients from shrinking; softmax turns the scores into probabilities that add up to 1.
- **KEY lines in order:** (1) hidden layer, (2) output layer with softmax, (3) output error is p - true answer, (4) the error goes back through W2, and units that ReLU switched off get none, (5) gradient = values entering x error leaving, (6) shuffle and use small batches, (7) every weight moves against its gradient.
- **Result (labels of 1 Dec):** gradient check 2.0e-09 (the limit is 1e-5). Accuracy 0.902 train, 0.877 validation, 0.798 test, against 0.790 (validation) and 0.665 (test) for always saying clear. Test macro F1 0.686.
- **Likely questions**
  1. *What does backpropagation compute?* How much the loss changes for every weight, from the output backwards, reusing each layer's error for the layer before it.
  2. *How do you know it is right?* The gradient check: the same numbers come from nudging each weight by a tiny step and measuring the loss.
  3. *What happens with sigmoid instead of ReLU?* The slope of a sigmoid is at most 0.25, so the hidden layer's gradient shrinks and learning is slower.

## Regularization (section I, 1 Dec 2026)
- **What it does:** trains the network of section G on only 300 images, where it overfits, with no penalty, L1, L2 and a too-strong L2. File: src/learning/regularization.py. Run `python -m src.learning.regularization`.
- **Key equations:** loss = cross-entropy + lambda x sum |w| (L1) or + lambda x sum w^2 (L2). Extra gradient: lambda x sign(w) or 2 x lambda x w. Biases are not punished.
- **KEY lines in order:** (1) L1 adds absolute values, L2 squares, (2) L1 pulls every weight by the same amount, so small ones end near zero, (3) L2 pulls in proportion, so big ones shrink most, (4) measure training and validation loss after each epoch, (5) the network is unchanged: only the penalty's gradient is added.
- **Result (labels of 1 Dec; 600 epochs, train / validation accuracy, validation loss):** none 1.000 / 0.833, 0.646; L1 (0.005) 0.887 / 0.841, 0.391; L2 (0.01) 0.907 / 0.852, 0.363; too strong (L2 0.1) 0.810 / 0.790, 0.517. 99% of L1's first-layer weights are near zero, against 1% without a penalty.
- **How lambda was chosen:** by the final validation loss over a few values listed in the file, with the labels of 30 Nov. The same values were kept for the labels of 1 Dec, by decision. The test days were never used.
- **Likely questions**
  1. *How do you see overfitting?* Without a penalty the training loss falls to 0.02 while the validation loss falls to 0.36 (epoch 56) and then climbs to 0.65.
  2. *Why does L1 make weights near zero and L2 not?* L1 pulls with the same force however small the weight is, L2 pulls less and less as the weight shrinks.
  3. *What happens with a too-large lambda?* The weights are pushed so small that the network can't fit even the training images: training accuracy drops to 0.81 (underfitting; always saying clear gives about 0.80). Lambda = 0 is the network of section G.

## CNN (section H, 1 Dec 2026)
- **What it does:** a small Keras network (30,499 parameters) labels the 64x64 sky image. Three blocks of convolution and max pooling find patterns wherever they are in the sky; a softmax turns them into the three class probabilities. Files: src/vision/cnn.py (train: `python -m src.vision.cnn`, log in logs/cnn_train.log), cnn_report.py (metrics and figures). The trained network is models/sky_cnn.keras.
- **Key equation:** feature map = relu( sum of filter x image patch + bias ), with the same filter sliding over the whole image.
- **KEY lines in order (cnn.py):** (1) a filter is a 3x3 pattern that slides over the image, (2) pooling keeps the strongest answer of each 2x2 square, (3) deeper layers combine small patterns into bigger ones, (4) dropout switches off random inputs while training, (5) softmax gives the class probabilities, (6) cross-entropy loss with Adam, (7) stop when the validation loss stops improving and keep the best weights. cnn_report.py: (1) precision and recall, (2) macro average, (3) what a feature map shows.
- **Result (labels of 1 Dec):** best epoch 14 of 19: train accuracy 0.902 (0.907 measured again with dropout off), validation 0.885. On the 20 official test days (12,004 images): accuracy 0.810, precision 0.710, recall 0.746, F1 0.723 (macro), against 0.665 for always saying clear. Recall per class: overcast 0.81, partly cloudy 0.53, clear 0.90.
- **Against the labels of 30 Nov:** accuracy was 0.783 and macro F1 0.757 on 14,003 test images. Accuracy went up, but the always-clear share went from 0.530 to 0.665, and macro F1 went down. The test labels changed too, so this is not a pure model comparison.
- **How TensorFlow got into the environment:** 2.19 was hard-linked from Anaconda's base (no download, almost no disk), with protobuf and its libraries from the local package cache.
- **Likely questions**
  1. *Why convolution and not the network of section G?* The same small filter is used everywhere, so it needs far fewer weights and recognizes a cloud wherever it is in the picture.
  2. *Why is the test score lower than validation?* The test days are different days and half of them were chosen to be cloudy, so the classes are in other proportions (67% clear, not 80%).
  3. *What do the feature maps show?* Some filters light up around the sun and bright cloud, others follow the dark edge of the camera's circle.

## All models on the test days (1 Dec 2026)
- **What it does:** src/learning/model_comparison.py trains the NumPy models again with their own settings and seeds, loads the saved CNN, and measures all of them on the train, validation and official test days. It writes results/model_comparison.csv.
- **Key equation:** macro F1 = (F1 overcast + F1 partly cloudy + F1 clear) / 3, with F1 = 2 x precision x recall / (precision + recall).
- **KEY lines in order:** (1) accuracy counts images, macro F1 counts every class the same, (2) always saying clear has the same accuracy on both tasks.
- **Why macro F1 matters more than accuracy:** the low-sun cut and the 0.80 threshold raised the share of clear test images from 53% to 67%. A model that has learned nothing scores 0.665 accuracy, but only 0.266 macro F1, because it finds no overcast and no partly cloudy image. Overcast hours are the ones that matter to the planner.
- **Result (test):** perceptron 0.758 and sigmoid neuron 0.703 (clear vs. cloudy); NumPy network accuracy 0.798, macro F1 0.686; CNN accuracy 0.810, macro F1 0.723; always clear 0.665 and 0.266.
- **Likely questions**
  1. *Why is the CNN only 0.012 above the NumPy network in accuracy?* Clear images decide accuracy and both find about nine in ten of them. The gap shows in overcast recall: 0.81 against 0.63.
  2. *Why are the two-class and three-class accuracies not compared?* The tasks differ: calling partly cloudy "cloudy" is right in one and not enough in the other.
  3. *Did you choose anything from the test scores?* No. The settings were fixed before, and the models were only measured there after training.

## The agent (Day 6, 1 Dec 2026)
- **What it does:** replays the 20 official test days hour by hour. Every hour the CNN labels that hour's photo, SunPilot assumes this sky for the rest of the day, re-plans with A* from the current hour and battery level, and carries out only this hour's decision. Files: src/agent/agent.py (the loop and the strategies), days.py (photos and real solar of a test day), results.py (the table), demo.py (`python demo.py`, or `--no-game` for the replay alone). Table: results/agent_replay.csv.
- **Key equations:** forecast[h] = Beirut clear-day profile[h] x SKY_FACTOR[label]; real solar[h] = Beirut clear-day profile[h] x k[h].
- **Rules of the replay**
  - Photo: the hour's first one, the one the agent has when it decides. No photo, or a photo below the low-sun cut: keep the last label; before the day's first label, assume clear.
  - Real k of an hour: the mean k of its images above the cut. **An hour without any takes the k of the nearest hour of that day that has some (the earlier one in a tie).** The same real solar is used for all four strategies.
  - Carrying out: the plan fixes the appliances and the battery mode. "auto" follows the real surplus or shortfall, a discharge never exceeds the real shortfall, a charge stops when the battery is full.
  - End of day: a plan that ends below the start level pays the gap at the generator's price, and extra energy earns nothing. The inverter rule keeps its settlement of section C, which would also credit extra energy at EDL's price (it never happens on these days).
  - Clock hours are used as they are: the California hour h meets the Beirut hour h (the photos' summer time is not corrected).
- **KEY lines in order:** agent.py: (1) assume this sky for the rest of the day, (2) the plan decides the mode, the inverter adapts the size, (3) look at this hour's photo only, (4) re-plan from where we really are, (5) carry out the first decision only, (6) nobody has the perfect forecast. days.py: (7) the hour's first photo, low sun gets none. results.py: (8) all strategies face the same real solar.
- **Result, 20 days:** SunPilot $33.88, midnight plan $36.29, perfect forecast $28.81, inverter rule $74.71. SunPilot beats the midnight plan on 6 days, ties on 12 (nearly all clear) and loses on 2. The two losses, traced hour by hour (the agent was not changed):
- **2017-09-20:** SunPilot $4.98, midnight plan $4.88, perfect $3.09, inverter rule $3.82.
  - 12:00: the photo was overcast (k = 0.37) and the CNN was right, but the hour averaged 0.82. The plan said "charge 0.5", a fixed size, so 1.90 kWh was wasted; the midnight plan's "auto" wasted none.
  - 9:00 to 16:00: SunPilot put off all the appliances to 17:00 and 18:00, used EDL up to its limit (7.0 kWh) and stood at only 7.0 kWh. Needing 5 at midnight, it bought 2.9 kWh from the generator at 19:00 and 20:00 ($1.71).
  - The midnight plan ran pump and washer at 13:00 on 1.15 kWh of generator ($0.68) and ended 2.85 kWh short, billed at $1.68. SunPilot is dearer by $0.10 in the end. The CNN's two wrong labels (13:00 and 15:00) are not the main cause: with every photo labelled right the day still costs $4.93.
  - Why both lost to the rule: at midnight both assume a clear day, so they buy nothing at 2:00 and 3:00. The rule bought 6.4 kWh of EDL then, the perfect plan 3.2. So they paid the generator's price for 4.85 kWh (SunPilot) and 5.55 (midnight plan, gap included), the rule for 1.25.
- **2019-08-10:** SunPilot $2.13, midnight plan $2.06, perfect $1.33, inverter rule $3.72.
  - 12:00: again an overcast photo (k = 0.23, CNN right) in an hour that averaged 0.81: "charge 0.5" wasted 1.90 kWh.
  - SunPilot put off the pump and one heater hour to 17:00 and bought 5.45 kWh of EDL at 17:00 and 18:00, against 4.00 for the midnight plan: $0.39 more.
  - The midnight plan ran pump and washer at 13:00 and paid $0.32 for 0.55 kWh of generator that SunPilot did not need. The net loss is $0.07.
  - The perfect plan kept the battery for 7:00 by buying 0.7 kWh of EDL at 2:00 and 3:00, and wasted no solar.
- **Likely questions**
  1. *Could it see the future?* No. Hour h uses photo h only, and the forecast comes from the label, never from the real k. Two tests change later photos and later solar and check that the decisions up to that hour stay the same.
  2. *Why can the midnight plan win on a day?* SunPilot's forecast is only as good as "the current sky lasts". When the sky changes back, it has bought energy it did not need, or not bought what it did.
  3. *Why does the perfect forecast never lose?* Against SunPilot it can't: SunPilot's real moves are legal A* moves that end at or above the start level, and the perfect plan is A*'s optimum over those. Against the midnight plan it is tested on all 20 days, not proven: that plan can end short, and its missing energy is billed without the generator's hourly limit.
  4. *Why did SunPilot lose on 20 Sept 2017 when its camera read the sky correctly at noon?* A photo shows one minute and the plan acts for an hour. The photo was overcast and then the sun came out, and the planned charge had a fixed size, so the extra sun was wasted. And no photo exists at 2:00, when cheap EDL had to be bought for a cloudy day.
