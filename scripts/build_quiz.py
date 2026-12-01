"""Step 4: pick the website's quiz questions and its opening example.

Uses training questions only (never the locked test set). Writes app/quizdata.json.

  hero: a question that BOTH AIs answered wrong with the highest stated confidence.
  quiz: 8 questions, seeded random (seed 7), each from a different subject. Not filtered
        by whether the AIs got them right.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = {"llama3.1:8b": "Llama 3.1 8B", "qwen3:4b-instruct": "Qwen3 4B"}


def main() -> None:
    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    train = set(split["train"])
    questions = {q["id"]: q for q in json.loads((DATA / "questions.json").read_text(encoding="utf-8"))}
    answers: dict[str, dict] = {}
    for f in DATA.glob("answers_*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["parsed"] and r["id"] in train and r["model"] in MODELS:
                answers.setdefault(r["id"], {})[r["model"]] = {"answer": r["answer"], "confidence": r["confidence"]}
    both = {qid: a for qid, a in answers.items() if len(a) == len(MODELS)}

    def item(qid: str) -> dict:
        q = questions[qid]
        return {
            "id": qid, "subject": q["subject"].replace("_", " "), "question": q["question"],
            "choices": q["choices"], "answer": q["answer"],
            "ai": [{"name": MODELS[m], **both[qid][m]} for m in MODELS],
        }

    def wrong_conf(qid: str) -> float:
        a = both[qid]
        if any(v["answer"] == questions[qid]["answer"] for v in a.values()):
            return -1
        return min(v["confidence"] for v in a.values())

    short = [qid for qid in both if len(questions[qid]["question"]) < 220
             and max(len(c) for c in questions[qid]["choices"]) < 80]
    hero = max(short, key=wrong_conf)

    rng = random.Random(7)
    pool = [qid for qid in short if qid != hero]
    rng.shuffle(pool)
    quiz, seen = [], set()
    for qid in pool:
        subj = questions[qid]["subject"]
        if subj not in seen:
            quiz.append(qid)
            seen.add(subj)
        if len(quiz) == 8:
            break

    out = {"hero": item(hero), "quiz": [item(q) for q in quiz]}
    (ROOT / "app" / "quizdata.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("hero:", hero, both[hero])
    print("quiz:", quiz)


if __name__ == "__main__":
    main()
