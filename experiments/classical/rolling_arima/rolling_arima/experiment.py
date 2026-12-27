"""Refit on the last 100 days, forecast tomorrow, move on a day."""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA

from .data import close

START, END, WINDOW = "2023-01-01", "2025-03-15", 100
ORDERS = {"ARIMA(1,0,1) on returns": (1, 0, 1), "ARIMA(1,1,1) on returns": (1, 1, 1)}


def one_step(args: tuple[np.ndarray, tuple[int, int, int]]) -> float:
    warnings.simplefilter("ignore")
    window, order = args
    return float(ARIMA(window, order=order).fit().forecast(1)[0])


def reproduce(out: Path) -> dict:
    price = close("AAPL", START, END)
    r = np.log(price).diff().dropna().to_numpy() * 100  # percent, which keeps the optimizer well scaled
    windows = np.lib.stride_tricks.sliding_window_view(r, WINDOW)[:-1]  # window i ends the day before target i
    target = r[WINDOW:]
    before, after = price.to_numpy()[WINDOW:-1], price.to_numpy()[WINDOW + 1:]

    pred = {"No change": np.zeros(len(target)), "Window average": windows.mean(axis=1)}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, order in ORDERS.items():
            pred[name] = np.array(list(pool.map(one_step, [(w, order) for w in windows], chunksize=16)))

    results = {"forecasts": len(target), "models": {}}
    base = (before - after) ** 2
    for name, p in pred.items():
        sq = (before * np.exp(p / 100) - after) ** 2
        results["models"][name] = {
            "rmse": float(np.sqrt(sq.mean())),
            "direction": None if name == "No change" else float(np.mean(np.sign(p) == np.sign(target))),
            "p_vs_no_change": None if name == "No change" else float(stats.ttest_rel(sq, base).pvalue)}
    results["up_days"] = float(np.mean(target > 0))

    n = 60
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dates = price.index[WINDOW + 1:][-n:]
    ax.plot(dates, after[-n:], color="#5F5E5A", lw=1.6, label="Actual")
    ax.plot(dates, (before * np.exp(pred["ARIMA(1,0,1) on returns"] / 100))[-n:], color="#993C1D", lw=1.4, ls="--", label="ARIMA(1,0,1), one day ahead")
    ax.plot(dates, before[-n:], color="#185FA5", lw=1.1, ls=":", label="Yesterday's price")
    ax.set_ylabel("USD"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "one_step.png", dpi=130); plt.close(fig)
    return results


def format_report(r: dict) -> str:
    lines = [f"AAPL, {START} to {END}: {r['forecasts']} one-day-ahead forecasts, {WINDOW}-day window", "",
             f"{'Model':<26}{'RMSE (USD)':>11}{'Direction right':>17}{'p vs no change':>16}"]
    for m, v in r["models"].items():
        d = "-" if v["direction"] is None else f"{v['direction']:.1%}"
        p = "-" if v["p_vs_no_change"] is None else f"{v['p_vs_no_change']:.2f}"
        lines.append(f"{m:<26}{v['rmse']:>11.3f}{d:>17}{p:>16}")
    return "\n".join(lines + ["", f"The price rose on {r['up_days']:.1%} of these days."])
