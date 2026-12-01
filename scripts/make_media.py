"""Step 6: make the thumbnail (16:9 PNG). (The video is made by scripts/make_video.py.)

Every number comes from data/results_train.json, data/results_test.json and
app/quizdata.json. Needs Pillow, ffmpeg, and Windows text-to-speech (PowerShell).

  python scripts/make_media.py
Writes thumbnail/thumbnail.png, video/video.mp4 and video/narration.txt.
"""
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FONTS = Path("C:/Windows/Fonts")
W, H = 1920, 1080

PAPER = "#e9eef2"
SHEET = "#f8fafb"
INK = "#16263a"
MUTED = "#4a5a6c"
RULE = "#b9c5d0"
SAID = "#e0a526"
SAID_BG = "#fdf3d9"
SAID_INK = "#7a5300"
REAL = "#1d7486"
WRONG = "#b5391f"
RIGHT = "#2d7a3e"
NAMES = {"llama3.1:8b": "Llama 3.1 8B", "qwen3:4b-instruct": "Qwen3 4B"}
COLORS = {"llama3.1:8b": SAID, "qwen3:4b-instruct": REAL}


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


SERIF_B = lambda s: font("palab.ttf", s)  # noqa: E731
SERIF = lambda s: font("pala.ttf", s)  # noqa: E731
SANS = lambda s: font("segoeui.ttf", s)  # noqa: E731
SANS_B = lambda s: font("segoeuib.ttf", s)  # noqa: E731


def wrap(draw: ImageDraw.ImageDraw, text: str, f, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=f) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    lines.append(line)
    return lines


def text_block(draw, xy, text, f, fill, width, spacing=1.25) -> int:
    x, y = xy
    for line in wrap(draw, text, f, width):
        draw.text((x, y), line, font=f, fill=fill)
        y += int(f.size * spacing)
    return y


def stamp(img: Image.Image, xy, text: str, size: int, color=SAID, bg=SAID_BG, ink=SAID_INK, angle=-4):
    f = SERIF_B(size)
    tmp = ImageDraw.Draw(img)
    tw = int(tmp.textlength(text, font=f))
    pad = size // 3
    layer = Image.new("RGBA", (tw + pad * 2 + 8, size + pad * 2 + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle((4, 4, layer.width - 4, layer.height - 4), radius=6, fill=bg, outline=color,
                        width=max(3, size // 14))
    d.text((pad + 4, pad - size // 10 + 4), text, font=f, fill=ink)
    layer = layer.rotate(angle, expand=True, resample=Image.BICUBIC)
    img.paste(layer, xy, layer)


def reliability(draw, box, results, label_size=30):
    """Draw a reliability chart: stated confidence (x) vs fraction right (y)."""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=SHEET, outline=RULE, width=2)
    px0, py0, px1, py1 = x0 + 110, y0 + 30, x1 - 30, y1 - 90
    sx = lambda v: px0 + v * (px1 - px0)  # noqa: E731
    sy = lambda v: py1 - v * (py1 - py0)  # noqa: E731
    small = SANS(label_size - 4)
    for t in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        draw.line((sx(t), py0, sx(t), py1), fill="#d3dbe2", width=1)
        draw.line((px0, sy(t), px1, sy(t)), fill="#d3dbe2", width=1)
        draw.text((sx(t), py1 + 10), f"{int(t * 100)}%", font=small, fill=MUTED, anchor="ma")
        draw.text((px0 - 12, sy(t)), f"{int(t * 100)}%", font=small, fill=MUTED, anchor="rm")
    # dashed diagonal = calibrated
    n = 40
    for i in range(0, n, 2):
        a, b = i / n, (i + 1) / n
        draw.line((sx(a), sy(a), sx(b), sy(b)), fill=INK, width=4)
    draw.text((sx(0.30), sy(0.17)), "calibrated", font=SANS_B(label_size - 2), fill=INK)
    draw.text(((px0 + px1) / 2, py1 + 48), "What the AI said", font=SANS(label_size), fill=INK, anchor="ma")
    for r in results:
        pts = [(sx(b["stated"]), sy(b["actual"]), b["n"]) for b in r["bins"]["face_value"]]
        c = COLORS[r["model"]]
        draw.line([(x, y) for x, y, _ in pts], fill=c, width=6)
        for x, y, k in pts:
            rad = (8 + min(k, 300) ** 0.5 * 1.6) * label_size / 34
            draw.ellipse((x - rad, y - rad, x + rad, y + rad), fill=c, outline=INK, width=2)
    # legend
    ly = y0 + 40
    for r in results:
        draw.ellipse((px0 + 20, ly, px0 + 44, ly + 24), fill=COLORS[r["model"]], outline=INK, width=2)
        draw.text((px0 + 56, ly - 6), NAMES[r["model"]], font=SANS_B(label_size), fill=INK)
        ly += 46


def load():
    train = json.loads((DATA / "results_train.json").read_text(encoding="utf-8"))
    test_p = DATA / "results_test.json"
    test = json.loads(test_p.read_text(encoding="utf-8")) if test_p.exists() else []
    quiz = json.loads((ROOT / "app" / "quizdata.json").read_text(encoding="utf-8"))
    return train, test, quiz


def hero_card(img, box, hero, scale=1.0):
    """The confidently-wrong exam question, as on the website."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=8, fill=SHEET, outline=RULE, width=2)
    pad = int(40 * scale)
    y = y0 + pad
    y = text_block(d, (x0 + pad, y), hero["question"], SANS_B(int(40 * scale)), INK, x1 - x0 - 2 * pad)
    y += int(14 * scale)
    for i, choice in enumerate(hero["choices"]):
        letter = "ABCD"[i]
        row_h = int(62 * scale)
        if letter == hero["answer"]:
            d.rounded_rectangle((x0 + pad - 12, y - 6, x1 - pad, y + row_h - 10), radius=6, fill="#e3f1e6",
                                outline=RIGHT, width=3)
        elif any(a["answer"] == letter for a in hero["ai"]):
            d.rounded_rectangle((x0 + pad - 12, y - 6, x1 - pad, y + row_h - 10), radius=6, fill="#f8e6e1",
                                outline=WRONG, width=3)
        label = f"{letter}.  {choice}"
        d.text((x0 + pad, y), label, font=SANS(int(36 * scale)), fill=INK)
        sx = x0 + pad + int(d.textlength(label, font=SANS(int(36 * scale)))) + 60
        for a in hero["ai"]:
            if a["answer"] == letter:
                stamp(img, (sx, y - int(10 * scale)), f"{a['name']}: {a['confidence']:g}% sure", int(28 * scale), angle=-2)
                sx += int(d.textlength(f"{a['name']}: {a['confidence']:g}% sure", font=SERIF_B(int(30 * scale)))) + 60
        if letter == hero["answer"]:
            d.text((x1 - pad - 20, y), "correct", font=SANS_B(int(32 * scale)), fill=RIGHT, anchor="ra")
        y += row_h
    return y


def thumbnail(train, quiz):
    img = Image.new("RGB", (1280, 720), PAPER)
    d = ImageDraw.Draw(img)
    d.text((60, 50), "\u201cI\u2019m 95% sure.\u201d", font=SERIF_B(92), fill=INK)
    stamp(img, (790, 28), "WRONG", 60, color=WRONG, bg="#f8e6e1", ink=WRONG, angle=6)
    d.text((62, 170), "Does AI know when it doesn\u2019t know?", font=SERIF(52), fill=INK)
    d.text((62, 238), "627 exam questions \u00b7 2 AI models \u00b7 1 probability model", font=SANS(30), fill=MUTED)
    reliability(d, (60, 300, 760, 690), train, label_size=24)
    x = 800
    y = 320
    for r in train:
        d.rectangle((x, y, x + 420, y + 8), fill=COLORS[r["model"]])
        d.text((x, y + 20), NAMES[r["model"]], font=SANS_B(32), fill=INK)
        d.text((x, y + 64), f"says {r['mean_confidence']:.0%} sure", font=SANS(32), fill=INK)
        d.text((x, y + 104), f"is right {r['accuracy_here']:.0%}", font=SANS(32), fill=INK)
        y += 180
    out = ROOT / "thumbnail" / "thumbnail.png"
    img.save(out)
    print("wrote", out)


def slides_and_lines(train, test, quiz):
    hero = quiz["hero"]
    by = {r["model"]: r for r in train}
    ll, qw = by["llama3.1:8b"], by["qwen3:4b-instruct"]
    tby = {r["model"]: r for r in test}
    worst_name = max(train, key=lambda r: r["average_gap"]["face_value"])
    slides = []

    # 1. hook
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((120, 70), "From a real exam, " + hero["subject"], font=SANS(36), fill=MUTED)
    hero_card(img, (120, 140, 1800, 860), hero, scale=1.15)
    d.text((120, 920), "Both AI models: wrong.", font=SERIF_B(80), fill=WRONG)
    conf_txt = " and ".join(f"{a['confidence']:g} percent" for a in hero["ai"])
    slides.append((img, f"Two A.I. models answered this exam question. They said they were {conf_txt} sure. "
                        "Both were wrong."))

    # 2. question
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((140, 260), "When an AI says", font=SERIF(96), fill=INK)
    stamp(img, (920, 240), "90% sure", 96, angle=-3)
    d.text((140, 420), "is it right 90% of the time?", font=SERIF_B(96), fill=INK)
    text_block(d, (140, 640), "If yes, it is calibrated and you can trust it. If no, it is overconfident: "
               "double-check exactly the answers it sounds surest about.", SANS(46), MUTED, 1600)
    slides.append((img, "When an A.I. says it's ninety percent sure, is it right ninety percent of the time?"))

    # 3. setup
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((140, 120), "The experiment", font=SERIF_B(84), fill=INK)
    rows = [("627", "multiple-choice questions, 11 from each of 57 subjects (MMLU)"),
            ("2", "free AI models run on a laptop: Llama 3.1 8B and Qwen3 4B"),
            ("171", "questions locked away as a test set before any AI saw them"),
            ("1", "story: each answer is a Bernoulli trial, right with chance p")]
    y = 300
    for big, small in rows:
        d.text((140, y), big, font=SERIF_B(96), fill=REAL)
        text_block(d, (420, y + 20), small, SANS(46), INK, 1360)
        y += 175
    slides.append((img, "Two free A.I. models answered six hundred twenty-seven exam questions, and said how sure they "
                        "were. A hundred seventy-one were locked away as a test set."))

    # 4. result
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    reliability(d, (80, 80, 1120, 1000), train, label_size=34)
    x, y = 1190, 110
    d.text((x, y), "What they said", font=SERIF_B(52), fill=INK)
    d.text((x, y + 60), "vs. what happened", font=SERIF_B(52), fill=INK)
    y += 60
    y += 110
    for r in train:
        d.rectangle((x, y, x + 600, y + 10), fill=COLORS[r["model"]])
        d.text((x, y + 24), NAMES[r["model"]], font=SANS_B(44), fill=INK)
        d.text((x, y + 82), f"says {r['mean_confidence']:.0%} sure on average", font=SANS(40), fill=INK)
        d.text((x, y + 134), f"is right {r['accuracy_here']:.0%} of the time", font=SANS(40), fill=INK)
        d.text((x, y + 186), f"average gap {r['average_gap']['face_value']:.2f}", font=SANS(40), fill=MUTED)
        y += 290
    verdict = lambda r: "overconfident" if r["mean_confidence"] > r["accuracy_here"] else "underconfident"  # noqa
    slides.append((img, f"Llama says it's {ll['mean_confidence']*100:.0f} percent sure on "
                        f"average, but it's right {ll['accuracy_here']*100:.0f} percent of the time. Qwen says "
                        f"{qw['mean_confidence']*100:.0f} percent, and is right {qw['accuracy_here']*100:.0f} "
                        f"percent. Both are {verdict(ll) if verdict(ll) == verdict(qw) else 'miscalibrated'}."))

    # 5. the fix + test set
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((140, 110), "Can we fix it?", font=SERIF_B(84), fill=INK)
    d.text((140, 250), "p = \u03c3( w \u00b7 logit(confidence) + b )", font=SERIF(64), fill=INK)
    text_block(d, (140, 360), "Logistic regression on the AI's own confidence. Two parameters, fitted on "
               "456 training questions, then tested once on the 171 locked questions.", SANS(42), MUTED, 1640)
    y = 560
    for r in train:
        t = tby.get(r["model"])
        if not t:
            continue
        d.rectangle((140, y, 160, y + 150), fill=COLORS[r["model"]])
        d.text((190, y), f"{NAMES[r['model']]}:  w = {r['params']['w']:.2f}", font=SANS_B(46), fill=INK)
        d.text((190, y + 70), f"average gap on locked test  {t['average_gap']['face_value']:.2f}  \u2192  "
               f"{t['average_gap']['corrected']:.2f}", font=SANS(44), fill=INK)
        y += 200
    lt, qt = tby.get("llama3.1:8b"), tby.get("qwen3:4b-instruct")
    fix_line = ""
    if lt and qt:
        fix_line = (f"On the locked test set, it cut Llama's average gap from "
                    f"{lt['average_gap']['face_value']:.2f} to {lt['average_gap']['corrected']:.2f}, and Qwen's from "
                    f"{qt['average_gap']['face_value']:.2f} to {qt['average_gap']['corrected']:.2f}.")
    slides.append((img, "A logistic regression turns stated confidence into a real probability. " + fix_line))

    # 6. takeaway
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((140, 220), "An AI\u2019s \u201cI\u2019m sure\u201d", font=SERIF_B(100), fill=INK)
    d.text((140, 350), "is not a probability.", font=SERIF_B(100), fill=WRONG)
    d.text((140, 480), "But a little probability can make it one.", font=SERIF(64), fill=INK)
    text_block(d, (140, 700), "Try the quiz on the project page: answer the same questions, say how sure you "
               "are, and see if you can out-score the AIs.", SANS(46), MUTED, 1640)
    slides.append((img, "An A.I. saying I'm sure is not a probability. But a little probability can make it one. "
                        "Try the quiz, and see if you can beat them."))
    return slides


def tts(text: str, out: Path) -> None:
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$s.SelectVoice('Microsoft Zira Desktop'); $s.Rate = 2;"
        f"$s.SetOutputToWaveFile('{out}');"
        f"$s.Speak([IO.File]::ReadAllText('{out.with_suffix('.txt')}')); $s.Dispose()"
    )
    out.with_suffix(".txt").write_text(text, encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def video(train, test, quiz):
    slides = slides_and_lines(train, test, quiz)
    tmp = Path(tempfile.mkdtemp())
    parts = []
    total = 0.0
    for i, (img, line) in enumerate(slides):
        png, wav, mp4 = tmp / f"s{i}.png", tmp / f"s{i}.wav", tmp / f"s{i}.mp4"
        img.save(png)
        tts(line, wav)
        dur = duration(wav) + 0.6
        total += dur
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(png), "-i", str(wav),
                        "-af", "apad=pad_dur=0.6", "-t", f"{dur:.2f}", "-r", "30", "-c:v", "libx264",
                        "-tune", "stillimage", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", str(mp4)],
                       check=True)
        parts.append(mp4)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    out = ROOT / "video" / "video.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(out)], check=True)
    (ROOT / "video" / "narration.txt").write_text("\n\n".join(line for _, line in slides), encoding="utf-8")
    print(f"wrote {out} ({total:.1f} s)")
    if total > 60:
        print("WARNING: video is longer than 60 seconds")


if __name__ == "__main__":
    # The video is now made by scripts/make_video.py (animated, neural voice).
    # video() below is the first, simpler version, kept for reference only.
    tr, te, qz = load()
    thumbnail(tr, qz)
