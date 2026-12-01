"""Step 1: download MMLU questions and lock away a test set.

Samples PER_SUBJECT questions from each of MMLU's 57 subjects (test split),
then marks TEST_FRACTION of them (stratified by subject) as the locked test
set. Run once:  python -I scripts/prepare_data.py

Writes:
  data/questions.json  every sampled question with its correct answer
  data/split.json      {"train": [ids], "test": [ids]}   <- the lock
"""
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

SEED = 2026
PER_SUBJECT = 11
TEST_FRACTION = 0.25
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
API = "https://datasets-server.huggingface.co"


def get_json(path: str, **params) -> dict:
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.load(r)
            if "error" in data:
                raise RuntimeError(data["error"])
            return data
        except Exception as e:  # rate limits / flaky network: back off and retry
            print(f"  retry {attempt + 1} for {url}: {e}")
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"could not fetch {url}")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    if (DATA / "split.json").exists():
        raise SystemExit("data/split.json already exists. The test set is locked; not overwriting it.")

    splits = get_json("splits", dataset="cais/mmlu")["splits"]
    subjects = sorted({s["config"] for s in splits if s["split"] == "test"} - {"all", "auxiliary_train"})
    print(f"{len(subjects)} subjects")

    cache = DATA / "raw"
    cache.mkdir(exist_ok=True)
    questions, train, test = [], [], []
    for subject in subjects:
        cached = cache / f"{subject}.json"
        if not cached.exists():
            try:
                got = get_json("rows", dataset="cais/mmlu", config=subject, split="test", offset=0, length=100)
            except RuntimeError:  # some per-subject jobs crash on HF; same rows via the "all" config
                got = get_json("filter", dataset="cais/mmlu", config="all", split="test",
                               where=f"\"subject\"='{subject}'", offset=0, length=100)
            cached.write_text(json.dumps([r["row"] for r in got["rows"]]), encoding="utf-8")
        rows = json.loads(cached.read_text(encoding="utf-8"))
        rng = random.Random(f"{SEED}-{subject}")  # own seed per subject: same picks on any rerun
        picked = rng.sample(range(len(rows)), PER_SUBJECT)
        n_test = round(PER_SUBJECT * TEST_FRACTION)
        for k, idx in enumerate(picked):
            row = rows[idx]
            qid = f"{subject}-{idx}"
            questions.append({
                "id": qid,
                "subject": subject,
                "question": row["question"],
                "choices": row["choices"],
                "answer": "ABCD"[row["answer"]],
            })
            (test if k < n_test else train).append(qid)
        print(f"  {subject}: {len(rows)} rows, picked {PER_SUBJECT}")

    (DATA / "questions.json").write_text(json.dumps(questions, indent=1, ensure_ascii=False), encoding="utf-8")
    (DATA / "split.json").write_text(json.dumps({"seed": SEED, "train": train, "test": test}, indent=1),
                                     encoding="utf-8")
    print(f"{len(questions)} questions: {len(train)} train, {len(test)} locked test")


if __name__ == "__main__":
    main()
