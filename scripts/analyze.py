"""Step 3: is each AI calibrated? Fit and score the models.

Usage:
  python -I scripts/analyze.py                 training questions only
  python -I scripts/analyze.py --open-test     opens the locked test set (do this ONCE, at the end)

The model's story (one Bernoulli trial per question):
  The AI states confidence c. It is right with chance p, independent of other questions.

  Model 0, "ignore confidence": p = the AI's overall accuracy on training questions. One parameter.
  Model 1, "face value":        p = c. No parameters. If the AI is calibrated, this should do well.
  Model 2, "corrected":         p = sigmoid(w * logit(c) + b). Two parameters, w and b,
                                found by climbing the score on training questions.
                                w < 1 means the AI is overconfident (squash its confidences toward 50%).

Score = log10 likelihood (higher is better), reported per question so train and test compare.
Average gap = group answers into confidence bins; in each bin take |average confidence - fraction right|;
              average those gaps, weighting each bin by how many answers are in it.

Writes data/results_train.json (or data/results_test.json) and app/calibrationdata.json for the website.
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BINS = [(0, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 95), (95, 99), (99, 101)]
CLIP = 0.001  # stated 100% / 0% would give a score of minus infinity on one miss; clip to 99.9% / 0.1%


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def logit(p: float) -> float:
    p = min(max(p, CLIP), 1 - CLIP)
    return math.log(p / (1 - p))


def score(ps: list[float], ys: list[int]) -> float:
    """Average log10 likelihood per question."""
    total = 0.0
    for p, y in zip(ps, ys):
        p = min(max(p, CLIP), 1 - CLIP)
        total += math.log10(p if y else 1 - p)
    return total / len(ys)


def average_gap(cs: list[float], ys: list[int]) -> tuple[float, list[dict]]:
    rows, gap_sum = [], 0.0
    for lo, hi in BINS:
        idx = [i for i, c in enumerate(cs) if lo <= c * 100 < hi]
        if not idx:
            continue
        conf = sum(cs[i] for i in idx) / len(idx)
        right = sum(ys[i] for i in idx) / len(idx)
        gap_sum += len(idx) * abs(conf - right)
        rows.append({"bin": f"{lo}-{min(hi, 100)}%", "n": len(idx), "stated": round(conf, 4), "actual": round(right, 4)})
    return gap_sum / len(cs), rows


def fit_corrected(cs: list[float], ys: list[int], steps: int = 20000, lr: float = 0.05) -> tuple[float, float]:
    """Climb the score (gradient ascent on the log likelihood) for w and b."""
    xs = [logit(c) for c in cs]
    w, b = 1.0, 0.0
    for _ in range(steps):
        gw = gb = 0.0
        for x, y in zip(xs, ys):
            err = y - sigmoid(w * x + b)
            gw += err * x
            gb += err
        w += lr * gw / len(xs)
        b += lr * gb / len(xs)
    return w, b


def load(model_file: Path, keep: set[str], answer_key: dict[str, str]) -> dict:
    rows = [json.loads(line) for line in model_file.read_text(encoding="utf-8").splitlines() if line]
    rows = [r for r in rows if r["id"] in keep]
    ok = [r for r in rows if r["parsed"]]
    return {
        "model": rows[0]["model"] if rows else model_file.stem,
        "asked": len(rows),
        "unreadable": len(rows) - len(ok),
        "cs": [r["confidence"] / 100 for r in ok],
        "ys": [int(r["answer"] == answer_key[r["id"]]) for r in ok],
        "ids": [r["id"] for r in ok],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open-test", action="store_true")
    args = ap.parse_args()

    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    answer_key = {q["id"]: q["answer"] for q in questions}
    marker = DATA / "TEST_OPENED.txt"

    if args.open_test:
        if marker.exists():
            print(f"WARNING: the test set was already opened ({marker.read_text().strip()}). "
                  "Results below are no longer a clean test.")
        else:
            marker.write_text(f"opened {datetime.now().isoformat(timespec='seconds')}\n")
        train_results = json.loads((DATA / "results_train.json").read_text(encoding="utf-8"))
        part, keep = "test", set(split["test"])
    else:
        part, keep = "train", set(split["train"])

    results = []
    for f in sorted(DATA.glob("answers_*.jsonl")):
        d = load(f, keep, answer_key)
        if not d["ys"]:
            continue
        cs, ys = d["cs"], d["ys"]
        n = len(ys)
        if part == "train":
            acc = sum(ys) / n
            w, b = fit_corrected(cs, ys)
        else:  # test: use parameters learned on training questions, never refit
            t = next(r for r in train_results if r["model"] == d["model"])
            acc, w, b = t["params"]["accuracy"], t["params"]["w"], t["params"]["b"]
        corrected = [sigmoid(w * logit(c) + b) for c in cs]
        gap_face, bins_face = average_gap(cs, ys)
        gap_corr, bins_corr = average_gap(corrected, ys)
        r = {
            "model": d["model"], "part": part, "asked": d["asked"], "unreadable": d["unreadable"], "n": n,
            "accuracy_here": round(sum(ys) / n, 4),
            "mean_confidence": round(sum(cs) / n, 4),
            "said_100_and_wrong": sum(1 for c, y in zip(cs, ys) if c >= 1 and not y),
            "params": {"accuracy": acc, "w": w, "b": b},
            "score_per_question": {
                "ignore_confidence": score([acc] * n, ys),
                "face_value": score(cs, ys),
                "corrected": score(corrected, ys),
            },
            "average_gap": {"face_value": gap_face, "corrected": gap_corr},
            "bins": {"face_value": bins_face, "corrected": bins_corr},
            "points": [{"id": i, "c": c, "y": y} for i, c, y in zip(d["ids"], cs, ys)],
        }
        results.append(r)
        s = r["score_per_question"]
        verdict = "overconfident" if r["mean_confidence"] > r["accuracy_here"] else "underconfident"
        print(f"\n{d['model']} ({part}, {n} answers, {d['unreadable']} unreadable)")
        print(f"  accuracy {r['accuracy_here']:.1%}, average stated confidence {r['mean_confidence']:.1%} -> {verdict} on average")
        print(f"  said 100% and was wrong: {r['said_100_and_wrong']} times")
        print(f"  average gap: face value {gap_face:.3f}, corrected {gap_corr:.3f}")
        print(f"  score per question (log10): ignore {s['ignore_confidence']:.4f}, "
              f"face value {s['face_value']:.4f}, corrected {s['corrected']:.4f}")
        print(f"  corrected parameters: w = {w:.3f}, b = {b:.3f}")
        for row in bins_face:
            print(f"    said {row['bin']:>8}: n={row['n']:>3}, right {row['actual']:.0%} of the time")

    (DATA / f"results_{part}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    site = ROOT / "app" / "calibrationdata.json"
    site_data = json.loads(site.read_text(encoding="utf-8")) if site.exists() else {}
    site_data[part] = [{**{k: v for k, v in r.items() if k != "points"},
                        "cy": [[round(p["c"], 3), p["y"]] for p in r["points"]] if part == "train" else []}
                       for r in results]
    site.write_text(json.dumps(site_data, indent=1), encoding="utf-8")
    print(f"\nwrote data/results_{part}.json and app/calibrationdata.json")


if __name__ == "__main__":
    main()
