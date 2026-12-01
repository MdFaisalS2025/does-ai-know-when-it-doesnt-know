# The guess, written before looking at any results

**Who made this guess:** the AI coding assistant (Claude Opus 5.5), not the student. The
student chose not to make a guess and asked the assistant to write one down instead. It
was written on 2026-11-30, while the answers were still being collected and before
`scripts/analyze.py` had ever been run, so no accuracy or calibration number had been seen.

1. **I'm 85% sure both AIs will be overconfident**: their average stated confidence will be
   higher than the fraction of questions they get right.
2. Accuracy: Llama 3.1 8B about **63%**, Qwen3 4B Instruct about **68%**.
3. When an AI says **90% or more**, I guess it is right only about **72%** of the time.
4. I'm 70% sure the corrected model (two parameters, w and b) will score better than taking
   the AI at face value on the locked test set, with w below 1.

Reasoning: small models are known to state high confidence (often 80–100%) almost
regardless of the question, and MMLU is hard for 4–8 billion parameter models.
