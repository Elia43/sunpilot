---
name: explain-back
description: Oral-exam practice on one file. The student explains it in their own words; Claude grades the explanation against the code and asks examiner-style questions.
disable-model-invocation: true
---

# Explain-back practice

The student will present this project to their professor, who may ask them to explain any line or to change the code live. Practise on: $ARGUMENTS

1. Read the file. Don't explain it yourself first.
2. Ask the student to explain, in their own words, what the file does and what each `# KEY:` line does. Then wait for the answer.
3. Grade the explanation against the code: what was right, and what was wrong or missing, with line numbers. Keep it short and plain.
4. Ask one examiner-style question at a time, and wait for each answer: "what happens if you change X?", "why this and not Y?", "where does Z happen?". Include one question about the course chapter behind this file. Grade each answer and explain anything missed.
5. Stop when the student answers 3 questions in a row correctly, or after 8 questions.
6. Add the questions, a one-line model answer for each, and the student's mistakes to docs/LEARNING_NOTES.md under this file's name.

Don't edit any code during this practice.
