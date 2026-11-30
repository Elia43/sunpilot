---
name: finish-module
description: Close out one SunPilot module - tests with evidence, a fresh-eyes review, a check against PLAN.md, KEY lines, notes and a commit.
disable-model-invocation: true
---

# Finish a module

Module to finish: $ARGUMENTS

1. Run the module's tests and show the output.
2. Review the uncommitted changes for correctness bugs with the bundled code-review skill. Fix real bugs only.
3. Use a subagent to check the module against its section in PLAN.md and the course rules in CLAUDE.md. Tell it to report only gaps that affect correctness or a graded requirement, and any test that was weakened or deleted to make the code pass, not style. Fix those gaps, then rerun the tests and show the output.
4. Check that every graded file in the module has 5 to 10 `# KEY:` lines. Add any that are missing.
5. Add the module to docs/LEARNING_NOTES.md: what it does in plain words, its key equation, its KEY lines in order, and 3 likely oral-exam questions with short answers.
6. Ask the student what they checked or changed themselves, and wait for the answer. Then add a dated entry to docs/AI_USAGE.md: what Claude wrote, and what the student checked or changed.
7. Show `git status`, then commit with a clear message.
