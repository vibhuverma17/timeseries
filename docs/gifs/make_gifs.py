"""Draw the animated GIF used by the README and docs/index.html.

    uv run --with pillow python docs/gifs/make_gifs.py
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W, H, S = 840, 360, 2
BG, INK, MUTED, PANEL, EDGE = "#ffffff", "#1f2328", "#656d76", "#f6f8fa", "#d0d7de"
LINE, WINDOW, FORECAST, TRUE = "#b5b3aa", "#8fb4ff", "#f76707", "#2da44e"
FONTS = ["/System/Library/Fonts/SFNS.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def font(size: int):
    path = next((p for p in FONTS if Path(p).exists()), None)
    return ImageFont.truetype(path, size * S) if path else ImageFont.load_default(size=size * S)


def walk_forward() -> None:
    rng, window, steps = random.Random(4), 14, 9
    y = [0.0]
    for _ in range(27):
        y.append(y[-1] + rng.gauss(0.1, 1))
    lo, hi = min(y), max(y)
    X = lambda i: (50 + i * (W - 100) / (len(y) - 1)) * S
    Y = lambda v: (270 - (v - lo) / (hi - lo) * 190) * S
    frames, durations, errors = [], [], []

    for k in range(steps):
        t = window + k  # the day being forecast
        guess = y[t - 1] + 0.1
        for stage, caption in enumerate((f"Fit on days {k + 1}–{t}", f"Forecast day {t + 1}", f"Day {t + 1} arrives: record the error, slide forward")):
            img = Image.new("RGB", (W * S, H * S), BG)
            d = ImageDraw.Draw(img)
            d.text((28 * S, 26 * S), "Walk-forward testing", font=font(21), fill=INK, anchor="lm")
            if stage == 2:
                errors.append(abs(guess - y[t]))
            mean = f"mean error {sum(errors) / len(errors):.2f} over {len(errors)}" if errors else ""
            d.text(((W - 28) * S, 26 * S), mean, font=font(14), fill=MUTED, anchor="rm")
            d.rounded_rectangle([X(k) - 8 * S, 55 * S, X(t - 1) + 8 * S, 285 * S], radius=8 * S, fill="#eef4ff", outline=WINDOW, width=S)
            seen = t + (stage == 2)
            d.line([(X(i), Y(v)) for i, v in enumerate(y[:seen])], fill=LINE, width=3 * S, joint="curve")
            for i in range(seen):
                c, r = (WINDOW if k <= i < t else TRUE if i == t else LINE), 4 * S
                d.ellipse([X(i) - r, Y(y[i]) - r, X(i) + r, Y(y[i]) + r], fill=c)
            if stage:
                r = 6 * S
                d.line([(X(t - 1), Y(y[t - 1])), (X(t), Y(guess))], fill=FORECAST, width=2 * S)
                d.ellipse([X(t) - r, Y(guess) - r, X(t) + r, Y(guess) + r], outline=FORECAST, width=3 * S)
            if stage == 2:
                d.line([(X(t), Y(guess)), (X(t), Y(y[t]))], fill=TRUE, width=2 * S)
            d.rounded_rectangle([24 * S, 302 * S, (W - 24) * S, 346 * S], radius=10 * S, fill=PANEL, outline=EDGE)
            d.text((W / 2 * S, 324 * S), caption, font=font(16), fill=INK, anchor="mm")
            frames.append(img.resize((W, H), Image.LANCZOS).quantize(64))
            durations.append((500, 600, 900)[stage])
    frames[0].save(HERE / "walk_forward.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


if __name__ == "__main__":
    walk_forward()
