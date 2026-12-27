"""Train each model on raw prices and on returns, three seeds each, and compare with no change."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import close

START, END, STEPS, SEEDS = "1980-12-12", "2025-03-15", 5, 3
NAMES = ("LSTM", "Transformer (notebook)", "Transformer (with embedding)")


def split() -> tuple[np.ndarray, np.ndarray]:
    p = close("AAPL", START, END).to_numpy()
    cut = round(len(p) * 0.8)
    return p[:cut], p[cut:]


def pairs(p: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    w = np.lib.stride_tricks.sliding_window_view(p, 2 * STEPS)[::stride]
    return w[:, :STEPS], w[:, STEPS:]


def train_one(job: tuple[str, str, int]) -> dict:
    name, inputs, seed = job
    import keras
    import tensorflow as tf

    from .models import MODELS

    tf.config.threading.set_intra_op_parallelism_threads(2)
    keras.utils.set_random_seed(seed)
    train, test = split()
    x, y = pairs(train)
    xt, yt = pairs(test, stride=STEPS)  # each test day is forecast once
    last, last_t = x[:, -1:], xt[:, -1:]
    if inputs == "returns":  # log price relative to the last known day, in training standard deviations
        scale = np.log(y / last).std()
        x, y, xt_in = np.log(x / last) / scale, np.log(y / last) / scale, np.log(xt / last_t) / scale
    else:
        xt_in = xt

    # The last 10% of training days pick the stopping epoch, for every model alike. The gap stops overlap.
    cut = int(0.9 * len(x))
    model, t0 = MODELS[name](), time.time()
    model.compile(optimizer="adam", loss="mse")
    h = model.fit(x[:cut - 2 * STEPS, :, None], y[:cut - 2 * STEPS], validation_data=(x[cut:, :, None], y[cut:]), epochs=25,
                  batch_size=32, verbose=0, callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    f = model.predict(xt_in[:, :, None], verbose=0)
    f = last_t * np.exp(f * scale) if inputs == "returns" else f
    return {"model": name, "inputs": inputs, "seed": seed, "mape": float(np.mean(np.abs(f / yt - 1))), "params": model.count_params(),
            "epochs": len(h.history["loss"]), "seconds": round(time.time() - t0, 1), "forecast": f.tolist()}


def attention_sees_input() -> dict[str, bool]:
    """Does changing the input change what the first attention layer receives?"""
    import keras

    from .models import MODELS

    a, b = np.random.default_rng(0).uniform(1, 200, (2, 1, STEPS, 1))
    seen = {}
    for name in NAMES[1:]:
        m = MODELS[name]()
        norm = next(l for l in m.layers if isinstance(l, keras.layers.LayerNormalization))
        probe = keras.Model(m.input, norm.output)
        seen[name] = not np.allclose(probe.predict(a, verbose=0), probe.predict(b, verbose=0), atol=1e-4)
    return seen


def reproduce(out: Path) -> dict:
    train, test = split()
    xt, yt = pairs(test, stride=STEPS)
    naive = float(np.mean(np.abs(xt[:, -1:] / yt - 1)))
    jobs = [(m, i, s) for i in ("raw prices", "returns") for m in NAMES for s in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        runs = list(pool.map(train_one, jobs))
        seen = pool.submit(attention_sees_input).result()

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    dates = close("AAPL", START, END).index[-len(test):][STEPS:STEPS + yt.size]
    for a, inputs in zip(ax, ("raw prices", "returns")):
        a.plot(dates, yt.ravel(), color="#5F5E5A", lw=1.4, label="Actual")
        for name, c in zip(NAMES, ("#185FA5", "#993C1D", "#0F6E56")):
            f = next(r["forecast"] for r in runs if (r["model"], r["inputs"], r["seed"]) == (name, inputs, 0))
            a.plot(dates, np.ravel(f), lw=1, label=name, color=c, alpha=.85)
        a.set_title(f"Trained on {inputs}"); a.set_ylabel("USD")
    ax[0].legend()
    fig.tight_layout(); fig.savefig(out / "predictions.png", dpi=130); plt.close(fig)
    for r in runs:
        del r["forecast"]
    return {"train_days": len(train), "test_days": len(test), "naive_mape": naive, "attention_sees_input": seen, "runs": runs}


def format_report(r: dict) -> str:
    lines = [f"AAPL, {START} to {END}: {r['train_days']} training days, {r['test_days']} test days",
             f"MAPE over the next five closes, mean ± std of {SEEDS} seeds", "",
             f"{'Model':<32}{'Parameters':>11}{'Raw prices':>18}{'Returns':>18}", f"{'No change':<32}{0:>11}{r['naive_mape']:>18.2%}{r['naive_mape']:>18.2%}"]
    for m in NAMES:
        cells = ""
        for i in ("raw prices", "returns"):
            v = np.array([x["mape"] for x in r["runs"] if x["model"] == m and x["inputs"] == i]) * 100
            cells += f"{f'{v.mean():.2f} ± {v.std(ddof=1):.2f}%':>18}"
        lines.append(f"{m:<32}{next(x['params'] for x in r['runs'] if x['model'] == m):>11,}{cells}")
    lines += ["", "Does the first attention layer's input depend on the prices?"]
    return "\n".join(lines + [f"  {k}: {'yes' if v else 'no'}" for k, v in r["attention_sees_input"].items()])
