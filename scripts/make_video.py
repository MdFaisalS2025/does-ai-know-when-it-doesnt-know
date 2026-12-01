"""Make the animated, narrated 60-second video: video/video.mp4.

Every number comes from data/results_train.json, data/results_test.json and
app/quizdata.json. Narration uses Microsoft Edge neural text-to-speech
(`python -m pip install edge-tts`; only the narration text is sent to Microsoft).
Frames are drawn with Pillow and encoded with ffmpeg; the background pad and the
stamp sounds are synthesized here, so no outside music is used.

  python scripts/make_video.py
"""
import json
import math
import random
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FONTS = Path("C:/Windows/Fonts")
W, H, FPS = 1920, 1080, 30
VOICE, RATE = "en-US-AndrewMultilingualNeural", "+10%"
LEAD = 0.35   # silence before the voice starts in each scene
TAIL = 0.45   # silence after the voice ends in each scene
SR = 44100

PAPER = (233, 238, 242)
SHEET = (248, 250, 251)
INK = (22, 38, 58)
MUTED = (74, 90, 108)
RULE = (185, 197, 208)
AMBER = (224, 165, 38)
AMBER_BG = (253, 243, 217)
AMBER_INK = (122, 83, 0)
TEAL = (29, 116, 134)
RED = (181, 57, 31)
RED_BG = (248, 230, 225)
GREEN = (45, 122, 62)
GREEN_BG = (227, 241, 230)


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


_cache = {}


def F(kind, size):
    key = (kind, size)
    if key not in _cache:
        _cache[key] = font({"serif": "pala.ttf", "serifb": "palab.ttf", "sans": "segoeui.ttf",
                            "sansb": "segoeuib.ttf", "semi": "seguisb.ttf"}[kind], size)
    return _cache[key]


# ---------- easing and colour helpers ----------
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, start, dur):
    return clamp((t - start) / dur) if dur > 0 else float(t >= start)


def ease_out(p):
    return 1 - (1 - p) ** 3


def ease_in_out(p):
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def back_out(p, s=1.7):
    p -= 1
    return p * p * ((s + 1) * p + s) + 1


def mix(c1, c2, a):
    """Colour c1 faded in over c2 by amount a (0 = c2, 1 = c1)."""
    a = clamp(a)
    return tuple(int(c2[i] + (c1[i] - c2[i]) * a) for i in range(3))


def wrap(d, text, f, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if d.textlength(trial, font=f) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    lines.append(line)
    return lines


def stamp_layer(text, size, color, bg, ink, angle):
    f = F("serifb", size)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    tw = int(probe.textlength(text, font=f))
    pad = size // 3
    layer = Image.new("RGBA", (tw + pad * 2 + 10, size + pad * 2 + 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle((5, 5, layer.width - 5, layer.height - 5), radius=8, fill=bg + (255,), outline=color + (255,),
                        width=max(3, size // 12))
    d.text((layer.width / 2, layer.height / 2), text, font=f, fill=ink + (255,), anchor="mm")
    return layer.rotate(angle, expand=True, resample=Image.BICUBIC)


_stamps = {}


def stamp(img, center, text, size, p, color=AMBER, bg=AMBER_BG, ink=AMBER_INK, angle=-4):
    """A rubber stamp that slams in: big and transparent -> normal size, as p goes 0 -> 1."""
    if p <= 0:
        return
    key = (text, size, color, angle)
    if key not in _stamps:
        _stamps[key] = stamp_layer(text, size, color, bg, ink, angle)
    base = _stamps[key]
    scale = 1 + 1.4 * (1 - ease_out(p))
    layer = base.resize((max(1, int(base.width * scale)), max(1, int(base.height * scale))), Image.BILINEAR)
    if p < 1:
        alpha = layer.getchannel("A").point(lambda v: int(v * clamp(p * 1.8)))
        layer.putalpha(alpha)
    img.paste(layer, (int(center[0] - layer.width / 2), int(center[1] - layer.height / 2)), layer)


def subtitle(d, text):
    f = F("sans", 38)
    lines = wrap(d, text, f, 1600)
    y = H - 30 - len(lines) * 50
    d.rounded_rectangle((120, y - 14, W - 120, H - 22), radius=10, fill=(255, 255, 255))
    for i, line in enumerate(lines):
        d.text((W / 2, y + i * 50), line, font=f, fill=INK, anchor="ma")


# ---------- data ----------
def load():
    train = {r["model"]: r for r in json.loads((DATA / "results_train.json").read_text(encoding="utf-8"))}
    test = {r["model"]: r for r in json.loads((DATA / "results_test.json").read_text(encoding="utf-8"))}
    quiz = json.loads((ROOT / "app" / "quizdata.json").read_text(encoding="utf-8"))
    return train, test, quiz


def binom_pmf(n, k, p):
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log(1 - p))


def say_num(x: int) -> str:
    """Numbers spelled out so the voice reads them naturally."""
    ones = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
           "sixteen seventeen eighteen nineteen".split()
    tens = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
    if x < 20:
        return ones[x]
    if x < 100:
        return tens[x // 10] + ("" if x % 10 == 0 else "-" + ones[x % 10])
    rest = x % 100
    return ones[x // 100] + " hundred" + ("" if rest == 0 else " " + say_num(rest))


def build_scenes(train, test, quiz):
    ll, qw = train["llama3.1:8b"], train["qwen3:4b-instruct"]
    llt, qwt = test["llama3.1:8b"], test["qwen3:4b-instruct"]
    hero = quiz["hero"]

    q_hi = [b for b in qw["bins"]["face_value"] if b["stated"] >= 0.95]
    q_hi_n = sum(b["n"] for b in q_hi)
    q_hi_right = sum(b["n"] * b["actual"] for b in q_hi) / q_hi_n
    misses = round((1 - q_hi_right) * 100)

    n_test = qwt["n"]
    p_test = qwt["mean_confidence"]
    k_test = round(qwt["accuracy_here"] * n_test)
    tail = sum(binom_pmf(n_test, k, p_test) for k in range(k_test + 1))
    tail_exp = round(-math.log10(tail))
    conf_words = " and ".join(sorted({say_num(round(a["confidence"])) for a in hero["ai"]}))

    def gap_words(g):
        return "point " + " ".join(say_num(int(ch)) if ch != "0" else "oh" for ch in f"{g:.2f}"[2:])

    S = []
    S.append(dict(kind="hook", hero=hero,
                  say=f"Two A.I. models answered this question. Both were {conf_words} percent sure. Both were wrong.",
                  sub=f"Two AI models answered this question. Both were "
                      f"{' and '.join(sorted({f'{a['confidence']:g}%' for a in hero['ai']}))} sure. Both were wrong."))
    S.append(dict(kind="gauge",
                  say="So when an A.I. says it's ninety percent sure, is it right ninety percent of the time?",
                  sub="So when an AI says it's 90% sure, is it right 90% of the time?"))
    S.append(dict(kind="grid",
                  say="I asked two free A.I. models six hundred twenty-seven exam questions, and locked a hundred "
                      "seventy-one away as a test set.",
                  sub="I asked two free AI models 627 exam questions, and locked 171 away as a test set."))
    S.append(dict(kind="dots", misses=misses, q_hi_n=q_hi_n,
                  say=f"When Qwen says ninety-five percent sure, it should miss about five times in a hundred. "
                      f"It misses about {say_num(misses)}.",
                  sub=f"When Qwen says 95% sure, it should miss about 5 times in 100. It misses about {misses}."))
    S.append(dict(kind="chart", models=[ll, qw],
                  say=f"Both models sit far below the line of honesty. Llama claims {say_num(round(ll['mean_confidence'] * 100))} "
                      f"percent, but is right {say_num(round(ll['accuracy_here'] * 100))}.",
                  sub=f"Both sit far below the line of honesty. Llama claims {ll['mean_confidence']:.0%} "
                      f"but is right {ll['accuracy_here']:.0%}."))
    S.append(dict(kind="binom", n=n_test, p=p_test, k=k_test, exp=tail_exp,
                  say=f"Bad luck? If Qwen were honest, the chance of scoring this low is about one in ten to the "
                      f"{['', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', 'twentieth', 'twenty-first', 'twenty-second', 'twenty-third', 'twenty-fourth', 'twenty-fifth', 'twenty-sixth', 'twenty-seventh', 'twenty-eighth', 'twenty-ninth', 'thirtieth'][tail_exp] if 20 <= tail_exp <= 30 else say_num(tail_exp)}.",
                  sub=f"Bad luck? If Qwen were honest, the chance of scoring this low is about 1 in 10^{tail_exp}."))
    S.append(dict(kind="fix", rows=[("Llama 3.1 8B", llt, ll, AMBER), ("Qwen3 4B", qwt, qw, TEAL)],
                  say=f"But probability can fix it. A logistic regression with two parameters cut Llama's average gap "
                      f"from {gap_words(llt['average_gap']['face_value'])} to "
                      f"{gap_words(llt['average_gap']['corrected'])} on unseen questions.",
                  sub=f"Probability can fix it. A logistic regression with two parameters cut Llama's average gap from "
                      f"{llt['average_gap']['face_value']:.2f} to {llt['average_gap']['corrected']:.2f} on unseen questions."))
    S.append(dict(kind="end",
                  say="So when an A.I. says it's sure, check. Then try to beat them on my project page.",
                  sub="So when an AI says it's sure, check. Then try to beat them on my project page."))
    return S


# ---------- scenes: each draws frame at time t (seconds) of a scene lasting T ----------
def scene_hook(img, d, t, T, s):
    hero = s["hero"]
    d.text((160, 70), f"A real exam question \u00b7 {hero['subject']}", font=F("sans", 34), fill=MUTED)
    q = hero["question"]
    shown = q[: int(len(q) * prog(t, 0.2, 1.3))]
    d.rounded_rectangle((140, 120, W - 140, 365), radius=14, fill=SHEET, outline=RULE, width=2)
    y = 150
    for line in wrap(d, q, F("sansb", 52), W - 360):
        part = shown[:len(line)]
        shown = shown[len(line):].lstrip()
        d.text((180, y), part, font=F("sansb", 52), fill=INK)
        y += 70
    choices = "    ".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(hero["choices"]))
    d.text((180, y + 6), choices, font=F("sans", 40), fill=mix(MUTED, SHEET, prog(t, 1.4, 0.4)))

    names = {"Llama 3.1 8B": AMBER, "Qwen3 4B": TEAL}
    wrong_at = T - LEAD - TAIL - 1.4  # the voice says "Both were wrong" near the end
    for i, a in enumerate(hero["ai"]):
        start = 1.6 + i * 0.7
        p = ease_out(prog(t, start, 0.45))
        if p <= 0:
            continue
        color = names[a["name"]]
        bx0 = 160 if i == 0 else 1010
        by0 = 430 + (1 - p) * 60
        box = (bx0, by0, bx0 + 750, by0 + 300)
        d.rounded_rectangle(box, radius=26, fill=mix(SHEET, PAPER, p), outline=mix(color, PAPER, p), width=5)
        d.ellipse((bx0 + 30, by0 + 30, bx0 + 100, by0 + 100), fill=mix(color, PAPER, p))
        d.text((bx0 + 65, by0 + 65), a["name"][0], font=F("sansb", 40), fill=(255, 255, 255), anchor="mm")
        d.text((bx0 + 125, by0 + 40), a["name"], font=F("sansb", 40), fill=mix(INK, PAPER, p))
        idx = "ABCD".index(a["answer"])
        d.text((bx0 + 40, by0 + 130), f"Answer: {a['answer']}. {hero['choices'][idx]}", font=F("semi", 56),
               fill=mix(INK, PAPER, p))
        stamp(img, (bx0 + 600, by0 + 62), f"{a['confidence']:g}% sure", 44, prog(t, start + 0.5, 0.25), angle=-5)
        stamp(img, (bx0 + 610, by0 + 232), "WRONG", 62, prog(t, wrong_at + i * 0.25, 0.25),
              color=RED, bg=RED_BG, ink=RED, angle=8 if i == 0 else -7)
    pa = ease_out(prog(t, wrong_at + 0.8, 0.4))
    if pa > 0:
        ans = hero["answer"]
        txt = f"Correct answer: {ans}. {hero['choices']['ABCD'.index(ans)]}"
        w = d.textlength(txt, font=F("sansb", 48)) + 80
        x0 = (W - w) / 2
        d.rounded_rectangle((x0, 760, x0 + w, 850), radius=45, fill=mix(GREEN_BG, PAPER, pa),
                            outline=mix(GREEN, PAPER, pa), width=4)
        d.text((W / 2, 805), txt, font=F("sansb", 48), fill=mix(GREEN, PAPER, pa), anchor="mm")
    return [(1.6 + 0.5, "tick"), (2.3 + 0.5, "tick"), (wrong_at, "thud"), (wrong_at + 0.25, "thud")]


def scene_gauge(img, d, t, T, s):
    d.text((W / 2, 110), "When an AI says\u2026", font=F("serifb", 84), fill=INK, anchor="ma")
    cx, cy, r = W / 2, 760, 380
    d.arc((cx - r, cy - r, cx + r, cy + r), 180, 360, fill=RULE, width=46)
    val = 90 * back_out(prog(t, 0.4, 1.6), 1.2)
    if val > 0:
        d.arc((cx - r, cy - r, cx + r, cy + r), 180, 180 + 180 * min(val, 100) / 100, fill=AMBER, width=46)
    for k in range(0, 101, 10):
        ang = math.radians(180 + 1.8 * k)
        x1, y1 = cx + (r + 40) * math.cos(ang), cy + (r + 40) * math.sin(ang)
        d.text((x1, y1), f"{k}", font=F("sans", 30), fill=MUTED, anchor="mm")
    ang = math.radians(180 + 1.8 * val)
    d.line((cx, cy, cx + (r - 70) * math.cos(ang), cy + (r - 70) * math.sin(ang)), fill=INK, width=14)
    d.ellipse((cx - 30, cy - 30, cx + 30, cy + 30), fill=INK)
    d.text((cx, cy - 150), f"{val:.0f}% sure", font=F("serifb", 96), fill=AMBER_INK, anchor="mm")
    pq = prog(t, T * 0.5, 0.5)
    d.text((W / 2, 230), "\u2026is it right 90% of the time?", font=F("serif", 72), fill=mix(INK, PAPER, pq), anchor="ma")
    return []


_lock_rows = None


def scene_grid(img, d, t, T, s):
    global _lock_rows
    cols, rows, cell, gap = 57, 11, 24, 6
    x0 = (W - cols * (cell + gap)) / 2
    y0 = 330
    if _lock_rows is None:
        rng = random.Random(3)
        _lock_rows = [set(rng.sample(range(rows), 3)) for _ in range(cols)]
    fill_end = 2.2
    shown = int(627 * ease_in_out(prog(t, 0.2, fill_end)))
    lock_p = prog(t, T * 0.55, 1.0)
    d.text((W / 2, 90), f"{shown}", font=F("serifb", 140), fill=INK, anchor="ma")
    d.text((W / 2, 250), "multiple-choice questions \u00b7 57 subjects, from law to virology", font=F("sans", 40),
           fill=MUTED, anchor="ma")
    i = 0
    for c in range(cols):
        for r in range(rows):
            x, y = x0 + c * (cell + gap), y0 + r * (cell + gap)
            a = clamp((shown - i) / 25 + 1) if i < shown + 25 else 0
            i += 1
            if a <= 0:
                continue
            locked = r in _lock_rows[c]
            col = TEAL
            if locked and lock_p > 0:
                col = mix(INK, TEAL, ease_out(clamp(lock_p * 1.5 - c / cols * 0.5)))
            d.rounded_rectangle((x, y, x + cell, y + cell), radius=4, fill=mix(col, PAPER, a))
    if lock_p > 0:
        a = ease_out(lock_p)
        lx, ly = W / 2 - 330, 760
        # padlock icon
        d.rounded_rectangle((lx, ly + 34, lx + 70, ly + 100), radius=8, fill=mix(INK, PAPER, a))
        d.arc((lx + 12, ly, lx + 58, ly + 64), 180, 360, fill=mix(INK, PAPER, a), width=10)
        d.line((lx + 12, ly + 32, lx + 12, ly + 40), fill=mix(INK, PAPER, a), width=10)
        d.line((lx + 58, ly + 32, lx + 58, ly + 40), fill=mix(INK, PAPER, a), width=10)
        d.text((lx + 100, ly + 6), "171 locked away until the end", font=F("serifb", 64), fill=mix(INK, PAPER, a))
    d.rounded_rectangle((x0, 700, x0 + 30, 730), radius=4, fill=TEAL)
    d.text((x0 + 44, 696), "one question", font=F("sans", 30), fill=MUTED)
    return []


_dot_order = None


def scene_dots(img, d, t, T, s):
    global _dot_order
    misses = s["misses"]
    if _dot_order is None:
        rng = random.Random(11)
        _dot_order = list(range(100))
        rng.shuffle(_dot_order)
    d.text((140, 70), "100 answers where Qwen said \u201c95% sure\u201d", font=F("serifb", 70), fill=INK)
    honest_wrong = set(range(95, 100))
    flip_start, flip_dur = T * 0.42, T * 0.38
    n_flipped = int(misses * ease_in_out(prog(t, flip_start, flip_dur)))
    real_wrong = set(_dot_order[:n_flipped])
    phase2 = t >= flip_start
    gx, gy, sp, rad = 860, 230, 74, 28
    for i in range(100):
        r, c = divmod(i, 10)
        cx, cy = gx + c * sp, gy + r * sp
        a = ease_out(prog(t, 0.2 + i * 0.008, 0.3))
        if a <= 0:
            continue
        wrong = (i in real_wrong) if phase2 else (i in honest_wrong)
        col = RED if wrong else TEAL
        d.ellipse((cx - rad * a, cy - rad * a, cx + rad * a, cy + rad * a), fill=col)
        if wrong and a >= 1:
            d.line((cx - 11, cy - 11, cx + 11, cy + 11), fill=(255, 255, 255), width=5)
            d.line((cx - 11, cy + 11, cx + 11, cy - 11), fill=(255, 255, 255), width=5)
    right = 100 - (n_flipped if phase2 else 5)
    title = "Reality" if phase2 else "If it were honest"
    d.text((140, 300), title, font=F("serifb", 64), fill=RED if phase2 else INK)
    d.text((140, 420), f"{right}", font=F("serifb", 130), fill=TEAL)
    d.text((360, 470), "right", font=F("sans", 48), fill=TEAL)
    d.text((140, 590), f"{100 - right}", font=F("serifb", 130), fill=RED)
    d.text((360, 640), "wrong", font=F("sans", 48), fill=RED)
    if not phase2:
        d.text((140, 790), "That's what 95% should mean.", font=F("sans", 38), fill=MUTED)
    else:
        d.text((140, 790), f"Based on {s['q_hi_n']} real answers.", font=F("sans", 38), fill=MUTED)
    return [(flip_start + flip_dur, "thud")]


def scene_chart(img, d, t, T, s):
    x0, y0, x1, y1 = 140, 110, 1110, 900
    px0, py0, px1, py1 = x0 + 100, y0 + 30, x1 - 30, y1 - 90
    sx = lambda v: px0 + v * (px1 - px0)  # noqa: E731
    sy = lambda v: py1 - v * (py1 - py0)  # noqa: E731
    a = ease_out(prog(t, 0, 0.4))
    d.rectangle((x0, y0, x1, y1), fill=mix(SHEET, PAPER, a), outline=mix(RULE, PAPER, a), width=2)
    for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        d.line((sx(v), py0, sx(v), py1), fill=mix((211, 219, 226), PAPER, a))
        d.line((px0, sy(v), px1, sy(v)), fill=mix((211, 219, 226), PAPER, a))
        d.text((sx(v), py1 + 10), f"{int(v * 100)}%", font=F("sans", 28), fill=mix(MUTED, PAPER, a), anchor="ma")
        d.text((px0 - 12, sy(v)), f"{int(v * 100)}%", font=F("sans", 28), fill=mix(MUTED, PAPER, a), anchor="rm")
    d.text(((px0 + px1) / 2, py1 + 50), "What the AI said", font=F("sans", 32), fill=mix(INK, PAPER, a), anchor="ma")
    d.text((px0, y0 - 50), "How often right", font=F("sans", 32), fill=mix(INK, PAPER, a))
    pd = ease_in_out(prog(t, 0.4, 0.9))
    if pd > 0:
        d.line((sx(0), sy(0), sx(pd), sy(pd)), fill=INK, width=5)
        if pd >= 1:
            d.text((sx(0.02), sy(0.50)), "honest line", font=F("serifb", 40), fill=INK)
    colors = [AMBER, TEAL]
    for m, (r, col) in enumerate(zip(s["models"], colors)):
        bins = [b for b in r["bins"]["face_value"] if b["n"] >= 5]
        for j, b in enumerate(bins):
            st = 1.4 + m * 0.6 + j * 0.08
            appear = ease_out(prog(t, st, 0.25))
            fall = ease_in_out(prog(t, st + 0.35, 0.7))
            if appear <= 0:
                continue
            yv = b["stated"] + (b["actual"] - b["stated"]) * fall
            x, y = sx(b["stated"]), sy(yv)
            if fall > 0:
                d.line((x, sy(b["stated"]), x, y), fill=RED, width=4)
            rr = (10 + min(b["n"], 300) ** 0.5 * 1.7) * appear
            d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=col, outline=INK, width=2)
    # right panel
    y = 150
    for m, (r, col) in enumerate(zip(s["models"], colors)):
        pa = ease_out(prog(t, 1.6 + m * 0.6, 0.5))
        d.rectangle((1200, y, 1200 + 560 * pa, y + 10), fill=col)
        d.text((1200, y + 30), {0: "Llama 3.1 8B", 1: "Qwen3 4B"}[m], font=F("sansb", 50), fill=mix(INK, PAPER, pa))
        d.text((1200, y + 100), f"claims {r['mean_confidence']:.0%}", font=F("sans", 50), fill=mix(AMBER_INK, PAPER, pa))
        d.text((1200, y + 170), f"is right {r['accuracy_here']:.0%}", font=F("sans", 50), fill=mix(TEAL, PAPER, pa))
        y += 300
    st = T - LEAD - TAIL - 0.9
    stamp(img, (1480, 830), "OVERCONFIDENT", 64, prog(t, st, 0.25), color=RED, bg=RED_BG, ink=RED, angle=-6)
    d.text((x0, y1 + 10), "Groups with at least 5 answers; training questions.", font=F("sans", 26), fill=MUTED)
    return [(st, "thud")]


def scene_binom(img, d, t, T, s):
    n, p, k = s["n"], s["p"], s["k"]
    lo = 100
    x0, x1, base = 200, 1720, 800
    bw = (x1 - x0) / (n - lo + 1)
    pmax = max(binom_pmf(n, j, p) for j in range(lo, n + 1))
    grow = ease_out(prog(t, 0.2, 1.2))
    d.text((140, 60), f"If Qwen were honest, out of {n} locked test questions\u2026", font=F("serifb", 56), fill=INK)
    for j in range(lo, n + 1):
        h = binom_pmf(n, j, p) / pmax * 480 * grow
        x = x0 + (j - lo) * bw
        d.rectangle((x + 2, base - h, x + bw - 2, base), fill=TEAL)
    d.line((x0, base, x1, base), fill=INK, width=3)
    for j in range(lo, n + 1, 10):
        x = x0 + (j - lo + 0.5) * bw
        d.text((x, base + 12), str(j), font=F("sans", 30), fill=MUTED, anchor="ma")
    d.text(((x0 + x1) / 2, base + 56), "number of questions right", font=F("sans", 32), fill=INK, anchor="ma")
    peak = x0 + (round(n * p) - lo + 0.5) * bw
    d.text((peak, base - 520), f"it would get about {round(n * p)} right", font=F("sans", 40),
           fill=mix(TEAL, PAPER, grow), anchor="ma")
    pm = ease_out(prog(t, 1.8, 0.6))
    if pm > 0:
        x = x0 + (k - lo + 0.5) * bw
        top = base - 420 * pm
        d.line((x, top, x, base), fill=RED, width=6)
        d.polygon([(x - 16, base - 30), (x + 16, base - 30), (x, base - 2)], fill=RED)
        d.text((x + 24, top), f"It got {k}", font=F("serifb", 64), fill=RED)
    st = T - LEAD - TAIL - 1.6
    pc = prog(t, st, 0.25)
    if pc > 0:
        stamp(img, (1240, 470), "chance \u2248 1 in 10^" + str(s["exp"]), 64, pc, color=RED, bg=RED_BG, ink=RED, angle=-4)
    return [(st, "thud")]


def scene_fix(img, d, t, T, s):
    formula = "p = \u03c3( w \u00b7 logit(confidence) + b )"
    shown = formula[: int(len(formula) * prog(t, 0.1, 1.0))]
    d.text((W / 2, 80), shown, font=F("serif", 80), fill=INK, anchor="ma")
    d.text((W / 2, 200), "Logistic regression: two parameters, fitted on the training questions",
           font=F("sans", 38), fill=MUTED, anchor="ma")
    d.text((160, 300), "Average gap on the 171 locked test questions", font=F("serifb", 50), fill=INK)
    scale = 1500 / 0.3
    shrink = ease_in_out(prog(t, 2.0, 1.6))
    y = 420
    for name, tr, trn, col in s["rows"]:
        g0, g1 = tr["average_gap"]["face_value"], tr["average_gap"]["corrected"]
        g = g0 + (g1 - g0) * shrink
        d.text((160, y), name, font=F("sansb", 44), fill=INK)
        d.text((560, y + 4), f"w = {trn['params']['w']:.2f}", font=F("sans", 36), fill=MUTED)
        d.rectangle((160, y + 70, 160 + g0 * scale, y + 150), outline=col, width=3)
        d.rectangle((160, y + 70, 160 + g * scale, y + 150), fill=col)
        d.text((180 + g0 * scale, y + 84), f"{g:.3f}", font=F("serifb", 56), fill=INK)
        y += 240
    pb = ease_out(prog(t, 3.8, 0.5))
    d.text((160, 845), "Outline: taking the AI at its word.   Filled: after the correction.", font=F("sans", 36),
           fill=mix(MUTED, PAPER, pb))
    return []


def scene_end(img, d, t, T, s):
    a1 = ease_out(prog(t, 0.1, 0.6))
    a2 = ease_out(prog(t, 0.6, 0.6))
    a3 = ease_out(prog(t, T * 0.5, 0.6))
    d.text((W / 2, 170 + 30 * (1 - a1)), "An AI\u2019s \u201cI\u2019m sure\u201d", font=F("serifb", 120),
           fill=mix(INK, PAPER, a1), anchor="ma")
    d.text((W / 2, 320 + 30 * (1 - a2)), "is not a probability.", font=F("serifb", 120), fill=mix(RED, PAPER, a2),
           anchor="ma")
    d.text((W / 2, 520), "Play the quiz on the project page: can you out-score the AIs?", font=F("serif", 56),
           fill=mix(INK, PAPER, a3), anchor="ma")
    d.text((W / 2, 690), "Does AI know when it doesn\u2019t know?  \u00b7  Probability for AI, Stanford",
           font=F("sansb", 36), fill=mix(MUTED, PAPER, a3), anchor="ma")
    d.text((W / 2, 750), "Data: MMLU (MIT license). Models: Llama 3.1 8B, Qwen3 4B via Ollama. "
           "Voice: Microsoft neural text-to-speech. Built with Claude Code.", font=F("sans", 28),
           fill=mix(MUTED, PAPER, a3), anchor="ma")
    return []


SCENES = {"hook": scene_hook, "gauge": scene_gauge, "grid": scene_grid, "dots": scene_dots, "chart": scene_chart,
          "binom": scene_binom, "fix": scene_fix, "end": scene_end}


# ---------- audio ----------
def tts(text, out):
    subprocess.run(["python", "-m", "edge_tts", "--voice", VOICE, f"--rate={RATE}", "--text", text,
                    "--write-media", str(out)], check=True, capture_output=True)


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def write_fx(path, total, events):
    """Soft synthesized pad plus a stamp 'thud' / 'tick' at each event time."""
    n = int(total * SR)
    buf = [0.0] * n
    chord = [110.0, 164.81, 220.0, 277.18, 329.63]
    for i in range(n):
        t = i / SR
        env = min(1.0, t / 2.0, (total - t) / 2.0)
        swell = 0.55 + 0.45 * math.sin(2 * math.pi * t / 9.0)
        v = sum(math.sin(2 * math.pi * f * t + k) / (k + 1) for k, f in enumerate(chord))
        buf[i] = 0.018 * env * swell * v
    for when, kind in events:
        start = int(when * SR)
        length = int((0.35 if kind == "thud" else 0.08) * SR)
        for j in range(length):
            if start + j >= n:
                break
            tt = j / SR
            if kind == "thud":
                s = 0.55 * math.sin(2 * math.pi * (95 - 50 * tt) * tt) * math.exp(-14 * tt)
            else:
                s = 0.25 * math.sin(2 * math.pi * 1400 * tt) * math.exp(-60 * tt)
            buf[start + j] += s
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, v)) * 32767)) for v in buf))


def main():
    train, test, quiz = load()
    scenes = build_scenes(train, test, quiz)
    tmp = Path(tempfile.mkdtemp())

    # 1. voice per scene -> scene lengths
    wavs, t0 = [], 0.0
    for i, s in enumerate(scenes):
        mp3 = tmp / f"v{i}.mp3"
        tts(s["say"], mp3)
        s["T"] = LEAD + duration(mp3) + TAIL
        s["t0"] = t0
        t0 += s["T"]
        wav = tmp / f"v{i}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-af",
                        f"adelay={int(LEAD * 1000)}:all=1,apad", "-t", f"{s['T']:.3f}", "-ar", str(SR), "-ac", "1",
                        str(wav)], check=True)
        wavs.append(wav)
    total = t0
    print(f"total length {total:.1f} s")
    if total > 59.5:
        raise SystemExit("too long: shorten the narration")
    lst = tmp / "voice.txt"
    lst.write_text("".join(f"file '{w.as_posix()}'\n" for w in wavs), encoding="utf-8")
    voice = tmp / "voice.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(voice)], check=True)

    # 2. frames -> silent video, collecting sound-effect times
    silent = tmp / "silent.mp4"
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                            "-pix_fmt", "yuv420p", str(silent)], stdin=subprocess.PIPE)
    events = set()
    frames = int(total * FPS)
    for f in range(frames):
        t = f / FPS
        s = next(x for x in reversed(scenes) if t >= x["t0"])
        lt = t - s["t0"]
        img = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(img)
        fade = min(1.0, lt / 0.25)
        for when, kind in SCENES[s["kind"]](img, d, lt, s["T"], s) or []:
            events.add((round(s["t0"] + when, 3), kind))
        subtitle(d, s["sub"])
        if fade < 1:
            img = Image.blend(Image.new("RGB", (W, H), PAPER), img, fade)
        enc.stdin.write(img.tobytes())
        if f % 300 == 0:
            print(f"  frame {f}/{frames}")
    enc.stdin.close()
    enc.wait()

    # 3. sound effects + mix
    fx = tmp / "fx.wav"
    write_fx(fx, total, sorted(events))
    out = ROOT / "video" / "video.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(voice), "-i", str(fx),
                    "-filter_complex", "[1:a][2:a]amix=inputs=2:normalize=0,alimiter=limit=0.95[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
                    "-movflags", "+faststart", str(out)], check=True)
    (ROOT / "video" / "narration.txt").write_text("\n\n".join(s["say"] for s in scenes), encoding="utf-8")
    print(f"wrote {out} ({total:.1f} s)")


if __name__ == "__main__":
    main()
