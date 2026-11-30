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
