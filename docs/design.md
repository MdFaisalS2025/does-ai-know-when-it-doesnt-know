# Design: Does AI know when it doesn't know?

## The question

When a chatbot says "I'm 90% sure", is it right 90% of the time? We ask two AI
models (Llama 3.1 8B from Meta and Qwen3 4B from Alibaba, both run free on a laptop with Ollama) hundreds of multiple-choice
questions, have each give an answer and a confidence, and check whether those
confidences are **calibrated**, **overconfident** or **underconfident**.

Who cares: anyone who trusts an AI's "I'm sure". If stated confidence means
nothing, people should stop relying on it.

## Goals

- Measure each AI's calibration with the course's **average gap**.
- Fit a small model that corrects each AI's confidence, and test it once on a
  **locked test set**.
- A website where the visitor answers the same questions with their own
  confidence and sees "You vs. AI" calibration.

## Non-goals

- Not a benchmark of which AI is smartest. Accuracy is reported, but the
  question is about honesty of confidence.
- No live AI calls from the website (the course forbids network use).

## Data

- Questions: MMLU (Hendrycks et al., MIT license), 57 subjects, sampled
  evenly: 11 questions per subject = 627 questions, fixed random seed.
- Answers: collected once by `scripts/collect.py`, saved to
  `data/answers_<model>.jsonl`. Never invented; failed replies are logged and
  counted, not filled in.

## Locked test set

Before any answer is collected, 25% of questions (chosen by seeded random
draw, stratified by subject) are written to `data/split.json` as `test`.
`scripts/analyze.py` refuses to read test answers unless run with
`--open-test`, which is done once at the end.

## The model's story

For each question i, the AI states confidence c_i (as a probability).
Whether it is right is a Bernoulli trial: right with chance p_i.

1. **Face-value model** (no parameters): p_i = c_i. If this scores well and
   the average gap is small, the AI is calibrated.
2. **Corrected model** (two parameters w, b): p_i = σ(w · logit(c_i) + b).
   w < 1 means the AI is overconfident (its confidences should be squashed
   toward 50%). Parameters found by climbing the score (log₁₀ likelihood) on
   the training questions.

Compared by score on the locked test set, and by the average gap.

## Website (later step)

1. The question + the visitor's guess-before-looking.
2. Reliability chart: stated confidence vs. how often right, both AIs.
3. "You vs. AI" quiz: 10 questions, visitor picks an answer and a confidence.
4. Corrected model: slider for w, b with live score.
5. How sure are we, and what didn't work.

## Decisions

- The student chose the topic and the free local models, and asked the AI assistant to make
  the remaining calls. The guess in `GUESS.md` is the assistant's and is labeled that way.
- Test set: 3 questions per subject = 171 of 627. Opened once on 2026-11-30.
