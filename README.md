# Does AI know when it doesn't know?

**A calibration study of two small AI models**, made as the final project for Stanford's
*Probability for AI* course.

When a chatbot says *"I'm 90% sure"*, is it right 90% of the time? I asked two free, local
language models (Llama 3.1 8B and Qwen3 4B, run with [Ollama](https://ollama.com)) 627
multiple-choice questions from the [MMLU](https://huggingface.co/datasets/cais/mmlu) exam.
I recorded how confident each one said it was, and measured whether those confidences are
**calibrated**. Then I fitted a small logistic-regression model that corrects them, and tested
it once on a locked test set.

![Thumbnail](thumbnail/thumbnail.png)

## What's here

| Path | What it is |
| --- | --- |
| `app/` | The interactive website (React + Recharts): a reliability chart, a "You vs. AI" quiz, live sliders for the model's parameters, and the locked-test results. |
| `scripts/prepare_data.py` | Samples 11 questions from each of 57 MMLU subjects and locks 171 away as a test set, before any AI answers. |
| `scripts/collect.py` | Asks a local Ollama model (or Gemini) each question and records its answer and stated confidence. |
| `scripts/analyze.py` | Fits and scores three probability stories (log₁₀ likelihood) and computes the average gap. Opens the test set only with `--open-test`. |
| `scripts/build_quiz.py` | Picks the website's quiz questions from the training set. |
| `scripts/make_media.py` | Draws the thumbnail from the results. |
| `scripts/make_video.py` | Renders the animated, narrated 56-second video (Pillow frames + ffmpeg + neural text-to-speech). |
| `data/` | The questions, the train/test split, every raw AI reply, and the results. |
| `GUESS.md` | The prediction written before any results were seen. |
| `AI-NOTES.md` | An honest record of what the AI assistant did and what the student decided. |
| `docs/design.md` | The design: question, model story, test plan. |

## The model

For each question the AI states a confidence *c*. Whether it is right is a Bernoulli trial
with chance *p*:

1. **Ignore confidence:** *p* = the overall accuracy (one parameter).
2. **Face value:** *p* = *c* (no parameters; wins if the AI is calibrated).
3. **Corrected:** *p* = σ(*w* · logit(*c*) + *b*) (two parameters, fitted by climbing the
   score). *w* < 1 means the AI is overconfident.

## Reproduce it

```bash
python -I scripts/prepare_data.py                 # once; refuses to overwrite the locked split
ollama pull llama3.1:8b && ollama pull qwen3:4b-instruct
python -I scripts/collect.py ollama llama3.1:8b
python -I scripts/collect.py ollama qwen3:4b-instruct
python -I scripts/analyze.py                      # training questions only
python -I scripts/build_quiz.py
python -I scripts/analyze.py --open-test          # once, at the end
python scripts/make_media.py                      # thumbnail
python -m pip install edge-tts && python scripts/make_video.py   # video (needs ffmpeg)
npm install && npm run dev                        # the website
node tools/check.mjs                              # the course's website checks
```

Python 3.10+. The analysis needs no extra packages; the thumbnail and video need Pillow, ffmpeg and `edge-tts`.

## Data and credits

- MMLU: Hendrycks et al., *Measuring Massive Multitask Language Understanding*, ICLR 2021. MIT license.
- Llama 3.1 (Meta, Llama 3.1 Community License) and Qwen3 (Alibaba, Apache 2.0), run locally.
- Starter bundle and course: Stanford *Probability for AI*.
- Built with help from Claude Code. See `AI-NOTES.md` for exactly what was AI-assisted.
