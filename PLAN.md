# SunPilot build plan: 9 days, built with loops

About 35 hours, about 4 a day: setup tonight, build on days 1 to 6, slides and report on day 7, presentation practice on days 8 and 9.
Every graded criterion in the brief is covered.

## How you work: loops, not single prompts
You don't type every instruction yourself. You set a finish line and how to check it; Claude writes and tests the code, a separate model judges whether the finish line is met, and you learn each module before the next.

1. Test loop (inside Claude): write code, run the test, read the result, fix, repeat. CLAUDE.md makes this the default.
2. Goal loop: `/goal <finish line>`. After every turn, a separate small model checks the finish line against the evidence in the conversation, and Claude keeps going until it is met. Every goal ends with "or stop after N turns".
3. Module loop: plan, goal, `/finish-module`, `/explain-back`, `/clear`.
4. You: one module after another, in the order below. Your job is to approve plans, read the evidence and learn the KEY lines.

## Rules
- Update Claude Code first: `/goal` needs v2.1.139 or later. Check with `claude --version`; update with `claude update`.
- Recent versions start in auto mode, which lets goal turns run without asking you before each command. Check the mode in the status bar; Shift+Tab cycles through the modes.
- If `/goal`, the skills or the modes are missing in the VS Code panel, run `claude` in VS Code's terminal instead.
- One module per session: `/clear` between modules. If Claude fails twice at the same thing, run `/goal clear` and `/clear`, then start again with a sharper prompt.
- Model: keep Claude Code's default, Opus 5.5 (check with `/model`). If your usage limit keeps pausing the loops, use `/model sonnet` for the routine modules (data, perceptron, gradient descent, regularization, CNN, run_all): Sonnet 5.5 follows PLAN.md's precise steps well and uses less of your limit. Keep Opus for the hard ones: the Day 1 planner, the Day 4 neural network and the Day 6 agent. Don't pick Fable: it bills extra usage credits.
- Effort: medium, Opus 5.5's default (check with `/effort`). The tests do the checking, so more thinking mostly uses more of your limit. Raise it to high only if Claude skips steps, such as not running the tests, or gets stuck twice on the same bug. Never max.
- Agents: one main Claude builds. A small fast model checks each `/goal` finish line automatically, and a fresh subagent reviews each milestone. No parallel Claudes and no agent teams: at most two sessions at once (one building, one watching a long job such as CNN training). More only uses up your plan's limit faster; your bottleneck is learning, not typing.
- Loops use your plan's limit quickly. `/goal` with nothing after it shows the turns and tokens used so far. If you hit the limit, the goal pauses and can carry on after the limit resets.
- No new features. Ideas go in docs/LATER.md. Cut until after submission: the Gradio web app (use the terminal demo) and the Hugging Face Space.

## The module loop (repeat for every module)
1. Plan mode (Shift+Tab until the status bar shows plan mode): `Read the <module> section of PLAN.md and CLAUDE.md. Plan the files, functions and tests. Keep it small.` Correct the plan, then approve it.
2. Switch to auto mode and paste the module's `/goal` line from below. Do something else; come back when the goal shows as achieved.
3. `/finish-module <module>`: tests with evidence, a review in a fresh subagent, a check against this plan, KEY lines, notes, commit.
4. `/explain-back <main file>`: explain it in your own words until you answer 3 questions in a row correctly.
5. `/clear`.

## Tonight (Mon 30 Nov): setup, about 1.5 h
Your project folder is ready on your laptop: C:\Users\Eliak\Desktop\sunpilot. It already has the folder layout, README.md, requirements.txt, .gitignore, run_all.py, demo.py and a setup test.
- Data: done in Colab on 30 Nov (281 MB, in the sunpilot folder of your Google Drive). Download skippd_subset.npz into data/processed/. You need it only from Day 2, so a slow download doesn't hold anything up.
- Open the project folder in VS Code (File > Open Folder), then open Claude Code. When it asks whether you trust this folder, say yes: `/goal` needs that.
- Paste the setup goal:
  `/goal a conda environment named sunpilot exists with a Python version that TensorFlow supports (Anaconda is in C:\Users\Eliak\anaconda3), made with as few downloads as possible because the Wi-Fi is slow (reuse what Anaconda already has; TensorFlow waits until Day 5), the packages in requirements.txt import inside it, python -m pytest -q passes inside it (show the output), the two skill folders in claude-skills/ are moved into .claude/skills/ and claude-skills/ is removed, and git is initialised with a first commit (show git log), or stop after 15 turns`
  Claude Code asks before it writes into .claude/: approve it. If `/finish-module` isn't found afterwards, restart Claude Code once.
- Setup and Day 1 need no data. If you still have energy, start Day 1 tonight.

## Day 1 (Tue 1 Dec): search planner (section C), about 4 h
- Move sunpilot_planner_demo.py into src/planner/ and put prices in src/config.py, each with its month and source.
- Real Beirut sunlight: PVGIS hourly profile (EU JRC; latitude 33.89, longitude 35.50) for a 5 kWp roof, saved under data/pvgis/ so the planner runs offline.
- Compare BFS, DFS, UCS, A* and a typical inverter rule on three days (clear, clouds after 11:00, overcast): cost, states expanded, run time.
- `/goal pytest tests/test_planner.py -q passes (A* finds the same cost as UCS on all three days, the heuristic never exceeds the true remaining cost on sampled states, and the battery stays within its limits) and results/planner_comparison.csv lists cost, states expanded and run time for BFS, DFS, UCS, A* and the inverter rule on all three days (show the test output and the CSV), or stop after 20 turns`
- Then ask for a draft of the state-space formulation for slide 6 in docs/: initial state, goal, actions, transitions, path cost, and why the heuristic is admissible. Check it yourself.
- Latest prices I found: generator LL52,840 per kWh (about $0.59) for September 2026 (L'Orient Today); EDL 10 cents per kWh for the first 100 kWh a month and 27 cents above (LBCI). Use a newer month if you find one.

## Day 2 (Wed 2 Dec): bargaining game (section D) and the data, about 4 to 5 h
- Game: alternating offers over the price of spare daytime solar, with a fixed number of rounds before sunset. MAX is the seller, MIN is the buyer. Minimax and alpha-beta with node counts, plus an evaluation function for positions where the search stops early (the brief names all of these). Playable in the terminal, with the professor as the buyer.
- `/goal pytest tests/test_game.py -q passes (alpha-beta returns the same value and move as minimax at every depth tested) and results/alphabeta_nodes.csv shows fewer nodes with pruning at every depth (show both), or stop after 15 turns`
- Data (needs data/processed/skippd_subset.npz from the Colab notebook):
  `/goal src/data/ loads data/processed/skippd_subset.npz, labels every image from the clear-sky index (k >= 0.80 clear, 0.40 to 0.80 partly cloudy, below 0.40 overcast; 0.80 decided on 1 Dec), splits train and validation by whole days, a printed check shows that no day is in both, the class counts are printed, results/label_samples.png exists, and pytest tests/test_data.py -q passes (show the counts and the check), or stop after 20 turns`
- Open label_samples.png and check the classes by eye. Adjust the thresholds if they look wrong.

## Day 3 (Thu 3 Dec): perceptron (E) and gradient descent (F), about 4 h
- Perceptron: clear vs. cloudy from mean brightness and red-to-blue ratio, with the decision line plotted. Print one wrong prediction and the weight update it causes (for the slides).
- `/goal pytest tests/test_perceptron.py -q passes (100% on a linearly separable toy set), results/perceptron_boundary.png shows the decision line on the real image features, and the output prints one wrong prediction with the weight update it causes (show it), or stop after 15 turns`
- Gradient descent: one sigmoid neuron with log loss.
- `/goal pytest tests/test_gradient_descent.py -q passes (the loss falls at a good learning rate) and results/learning_rates.png shows loss curves for a too-small, a good and a too-large learning rate (show the final loss of each), or stop after 15 turns`

## Day 4 (Fri 4 Dec): neural network (G) and regularization (I), about 4 to 5 h
- NumPy network from scratch: one hidden layer with ReLU, softmax output over the three classes, forward propagation, backpropagation. Write one sentence justifying each activation function.
- `/goal pytest tests/test_nn.py -q passes, including a gradient check with relative error below 1e-5, and the network's train and validation accuracy on the three sky classes are printed (show them), or stop after 20 turns`
- Regularization: train on a small subset with none, L1 and L2, plus one λ that is too strong, to show underfitting.
- `/goal pytest tests/test_regularization.py -q passes, results/regularization.csv compares no regularization, L1, L2 and a too-strong λ (train and validation accuracy), and results/regularization_curves.png shows training vs. validation loss (show the table), or stop after 15 turns`

## Day 5 (Sat 5 Dec): CNN (section H), about 4 h
- Small Keras CNN on the 64x64 images, three classes. Show the filters and feature maps of the first convolutional layer for one sky image (section H names them).
- `/goal results/cnn_metrics.json holds accuracy, precision, recall and F1 on the official test days, results/confusion_matrix.png and results/feature_maps.png exist, and pytest tests/test_cnn.py -q passes (show the metrics). Train in the background with the log in logs/cnn_train.log. Or stop after 20 turns`
- Optional, in a second session while it trains: `/loop 10m summarize the newest lines of logs/cnn_train.log`
- First install TensorFlow into the sunpilot environment (about 0.5 GB to download; use a better connection if you can). If it won't install, train in Google Colab and copy the saved model and results back.

## Day 6 (Sun 6 Dec): the agent and all results, about 4 h
- The camera can't see the future, so the agent re-plans every hour: the CNN labels that hour's sky photo, SunPilot assumes this sky lasts for the rest of the day, re-plans with A* from the current hour and battery level, and carries out only this hour's decision. The hour's real solar is the Beirut profile scaled by that hour's real clear-sky index.
- `/goal python demo.py replays one sunny and one cloudy test day hour by hour (the CNN's sky label, the A* decision after re-planning, the hour's cost) and then runs the bargaining game, results/agent_replay.csv compares the day's cost for SunPilot, a perfect forecast and the inverter rule on both days (show the totals), and pytest tests/test_agent.py -q passes, or stop after 20 turns`
- `/goal python run_all.py rebuilds every figure and table in results/ starting from an empty results folder, including a table comparing the perceptron, the NumPy network and the CNN, and pytest -q passes (show the list of files it wrote), or stop after 15 turns`
- Every graded part now works. Commit.

## Day 7 (Mon 7 Dec): slides and report, about 4 h
- Bring your results to Claude in the chat app: it drafts the 15-slide deck and the short report. Review them and check every number against results/.
- The problem, objectives and AI formulation (section A) and the PEAS table (section B) go in both, and so do the limitations and possible improvements (section 5 of the brief asks for them).
- What you hand in (section 7 of the brief): the deck as a .pptx file, the code, the dataset link (https://huggingface.co/datasets/torchgeo/skippd) and the short technical report.
- Complete docs/AI_USAGE.md (the brief requires acknowledging AI use).

## Day 8 (Tue 8 Dec): practice explaining, about 3 h
- `/explain-back` on every module's main file, about 15 minutes each.
- Live-change drill. Make each change yourself in the editor, run it, explain the result, then undo it:
  - A*: set the heuristic to 0; it now behaves like UCS and expands more states.
  - Alpha-beta: turn pruning off and compare node counts.
  - Perceptron and gradient descent: multiply the learning rate by 10.
  - Network: swap ReLU for sigmoid; change the hidden layer size.
  - CNN: remove a convolutional layer or change the number of filters.
  - Regularization: λ = 0 vs. a very large λ.
- Ask Claude for a quiz on every chapter in section 8 of the brief, including chapters the project doesn't use.

## Day 9 (Wed 9 Dec): rehearse, about 2 to 3 h
- Rehearse the talk and the demo twice, and time yourself.
- Fix whatever slipped. If you present on day 9, rehearse on the evening of day 8 instead.
- Optional, with a spare hour: run the CNN on about 10 phone photos of the Beirut sky and report the result honestly as a domain-shift check. Phone photos are not fish-eye images, so expect lower accuracy.
