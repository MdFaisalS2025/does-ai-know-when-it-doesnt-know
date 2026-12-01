# AI notes

AI tool used: Claude Code (Claude Opus 5.5), an AI coding agent.

## What the student did or decided
- Asked the AI to propose project ideas; chose "Does AI know when it doesn't know?" (AI calibration).
- Chose to run free local models with Ollama (no paid API).
- Guess before looking: see `GUESS.md` (written by the student, before seeing any results).
- TODO (student): confirm the test-set size (171 of 627 questions, 3 per subject) and the models.

## What the AI did
- Proposed three project ideas; recommended the calibration one.
- Wrote `docs/design.md` (question, model story, test-set plan).
- Wrote `scripts/prepare_data.py`: samples 11 MMLU questions from each of 57 subjects
  (seed 2026) and locks 3 per subject (171 total) as the test set, before any AI answers exist.
- Wrote `scripts/collect.py`: asks a local Ollama model each question, records its answer and
  stated confidence. Prints no accuracy, so the guess stays blind.
- Wrote `scripts/analyze.py`: three models (ignore confidence / face value / corrected with
  w and b), score in log10 likelihood, average gap. Test set only opens with `--open-test`.
- Checked the analysis math on *simulated* data (an AI made overconfident on purpose); the
  fit recovered the true parameter (w = 0.52 vs 0.5). Simulated data isn't used in results.
- Collected all 627 answers from both models (0 unreadable replies) on 2026-11-30.
- Wrote the guess in `GUESS.md` itself, because the student chose not to guess. It is labeled
  as the AI's guess and was written before any results were seen.
- Ran the analysis on training questions, picked the quiz questions (training set only), then
  opened the locked test set once (`data/TEST_OPENED.txt`, 2026-11-30 22:05).
- Built the website in `app/` (React + Recharts), wrote all its text including the results and
  "what didn't work", and checked it with `tools/check.mjs` and in the browser.
- Made the thumbnail with `scripts/make_media.py`.
- At the student's request, remade the video as an animated 56-second piece with
  `scripts/make_video.py`: all animations are drawn from the real results, with subtitles, a
  synthesized background pad and stamp sounds. The narration is a Microsoft neural
  text-to-speech voice (Andrew, via the `edge-tts` package), reading a script the AI wrote.
  The student chose this voice option.
- Audited the website for the course's accessibility rules: darkened the Llama colour to
  pass 3:1 contrast, made the quiz buttons' borders visible, checked phone width and that no
  text is under 16 px.
- Wrote the README for GitHub.

## AI-use statement for the submit form (copy and edit)

I used Claude Code (an AI coding assistant, Claude Opus 5.5) for most of this project. I chose
the topic from ideas it proposed, and I chose to use free local AI models (Llama 3.1 8B and
Qwen3 4B, run with Ollama) as the subjects of the study. Claude Code wrote the Python scripts
that collect the data and fit the model, wrote the pre-registered guess (I chose not to make
one myself, and it is labeled as the AI's on the site), ran the analysis, built the website,
and made the thumbnail and the animated video, which is narrated by a Microsoft neural text-to-speech voice. The AI models
being studied only answered the exam questions. My own part was choosing the project, the
models and the direction, and reviewing the results.
