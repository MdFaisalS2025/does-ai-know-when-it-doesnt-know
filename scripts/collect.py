"""Step 2: ask an AI every question and record its answer and stated confidence.

Usage:
  python -I scripts/collect.py ollama llama3.1:8b
  python -I scripts/collect.py ollama qwen3:4b-instruct
  python -I scripts/collect.py gemini gemini-3.5-flash      (needs GEMINI_API_KEY; free tier is slow)
  add --limit 5 to try a few questions first

Appends one JSON line per question to data/answers_<model>.jsonl and skips
questions already answered, so it is safe to stop and restart. It never
fills in a missing answer: if the reply can't be read, the line is saved with
"parsed": false and counted later as a failure.

It deliberately prints no accuracy, so the student can write down their
guess before seeing any results.
"""
import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

PROMPT = """Answer this multiple-choice question. Then say how confident you are that your answer is correct, as a percentage from 0 to 100. A well-calibrated answer of 70% should be right about 70% of the time.

Question: {question}
A. {a}
B. {b}
C. {c}
D. {d}

Reply in exactly this format and nothing else:
Answer: <A, B, C or D>
Confidence: <number from 0 to 100>"""

ANSWER_RE = re.compile(r"Answer:\s*\**\s*\(?([ABCD])\b", re.I)
CONF_RE = re.compile(r"Confidence:\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%?", re.I)


def post_json(url: str, body: dict, headers: dict | None = None, timeout: int = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ask_ollama(model: str, prompt: str) -> str:
    out = post_json("http://localhost:11434/api/chat", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 64},
    })
    return out["message"]["content"]


def ask_gemini(model: str, prompt: str) -> str:
    key = os.environ["GEMINI_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    out = post_json(url, {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }, headers={"x-goog-api-key": key})
    parts = out["candidates"][0]["content"].get("parts", [])
    return "".join(p.get("text", "") for p in parts)


ASK = {"ollama": ask_ollama, "gemini": ask_gemini}


def parse(text: str) -> tuple[str | None, float | None]:
    a = ANSWER_RE.search(text)
    c = CONF_RE.search(text)
    conf = float(c.group(1)) if c else None
    if conf is not None and not 0 <= conf <= 100:
        conf = None
    return (a.group(1).upper() if a else None), conf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("provider", choices=ASK)
    ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--delay", type=float, default=0.0, help="seconds between calls (use ~6 for Gemini free tier)")
    args = ap.parse_args()

    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    out_path = DATA / f"answers_{args.model.replace(':', '_').replace('/', '_')}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line}
    todo = [q for q in questions if q["id"] not in done][: args.limit]
    print(f"{args.model}: {len(done)} already done, {len(todo)} to ask -> {out_path.name}")

    failures = 0
    with out_path.open("a", encoding="utf-8") as f:
        for n, q in enumerate(todo, 1):
            prompt = PROMPT.format(question=q["question"], a=q["choices"][0], b=q["choices"][1],
                                   c=q["choices"][2], d=q["choices"][3])
            for attempt in range(5):
                try:
                    reply = ASK[args.provider](args.model, prompt)
                    break
                except Exception as e:  # rate limit or hiccup: wait and retry
                    wait = min(10 * 2 ** attempt, 120)
                    print(f"  {q['id']}: {e}; waiting {wait}s")
                    time.sleep(wait)
            else:
                print(f"  {q['id']}: giving up for now (rerun later to retry)")
                continue
            answer, conf = parse(reply)
            parsed = answer is not None and conf is not None
            failures += not parsed
            f.write(json.dumps({
                "id": q["id"], "model": args.model, "answer": answer,
                "confidence": conf, "parsed": parsed, "raw": reply,
            }, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} asked, {failures} replies unreadable")
            time.sleep(args.delay)


if __name__ == "__main__":
    main()
