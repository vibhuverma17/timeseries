"""Fit every model on the first 80% of daily price changes and forecast the rest in one go."""

from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.vector_ar.var_model import VAR

from .data import close

START, END = "2024-01-01", "2025-03-15"
MODELS = {
    "No change": "baseline", "Average change": "baseline",
    "AR(30)": "one series", "MA(30)": "one series", "ARMA(7,7)": "one series",
    "ARIMA(7,1,7)": "one series", "SARIMA(7,1,7)(0,1,1,12)": "one series",
    "VAR(7)": "AAPL + TSLA", "VMA(7)": "AAPL + TSLA", "VARMA(1,1)": "AAPL + TSLA",
}


def forecast(name: str, train: pd.DataFrame, n: int) -> tuple[np.ndarray, float]:
    """n steps of AAPL's daily change, made on the last training day."""
    warnings.simplefilter("ignore")
    t0, x, both = time.time(), train["AAPL"].to_numpy(), train.to_numpy()
    if name == "No change":
        f = np.zeros(n)
    elif name == "Average change":
        f = np.full(n, x.mean())
    elif name == "AR(30)":
        f = AutoReg(x, lags=30).fit().forecast(n)
    elif name == "MA(30)":
        f = ARIMA(x, order=(0, 0, 30)).fit().forecast(n)
    elif name == "ARMA(7,7)":
        f = ARIMA(x, order=(7, 0, 7)).fit().forecast(n)
    elif name == "ARIMA(7,1,7)":
        f = ARIMA(x, order=(7, 1, 7)).fit().forecast(n)
    elif name.startswith("SARIMA"):
        f = SARIMAX(x, order=(7, 1, 7), seasonal_order=(0, 1, 1, 12)).fit(disp=False).forecast(n)
    elif name == "VAR(7)":
        f = VAR(both).fit(7).forecast(both[-7:], n)[:, 0]
    elif name == "VMA(7)":
        f = VARMAX(both, order=(0, 7)).fit(disp=False).forecast(n)[:, 0]
    elif name == "VARMA(1,1)":
        f = VARMAX(both, order=(1, 1)).fit(disp=False).forecast(n)[:, 0]
    return np.asarray(f), time.time() - t0


def granger(cause: pd.Series, effect: pd.Series, lag: int = 14) -> float:
    data = np.column_stack([effect, cause])  # tests whether column 2 helps predict column 1
    return float(grangercausalitytests(data, maxlag=[lag])[lag][0]["ssr_ftest"][1])


def reproduce(out: Path) -> dict:
    warnings.simplefilter("ignore")
    prices = pd.DataFrame({t: close(t, START, END) for t in ("AAPL", "TSLA")}).dropna()
    changes = prices.diff().dropna()
    cut = int(0.8 * len(changes))
    train, test = changes[:cut], changes[cut:]

    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {m: pool.submit(forecast, m, train, len(test)) for m in MODELS}
        done = {m: j.result() for m, j in jobs.items()}

    actual = test["AAPL"].to_numpy()
    results = {"train_days": len(train), "test_days": len(test), "models": {}}
    for m, (f, seconds) in done.items():
        price_error = np.cumsum(f) - np.cumsum(actual)
        results["models"][m] = {"kind": MODELS[m], "mse_change": float(np.mean((f - actual) ** 2)),
                                "rmse_price": float(np.sqrt(np.mean(price_error**2))), "seconds": round(seconds, 1)}
    results["granger_p"] = {
        "levels": {"AAPL→TSLA": granger(prices["AAPL"], prices["TSLA"]), "TSLA→AAPL": granger(prices["TSLA"], prices["AAPL"])},
        "changes": {"AAPL→TSLA": granger(changes["AAPL"], changes["TSLA"]), "TSLA→AAPL": granger(changes["TSLA"], changes["AAPL"])},
    }
    # The notebook lagged AAPL a day, so TSLA's "past" included the same day as the AAPL price being predicted.
    lagged = pd.DataFrame({"aapl": prices["AAPL"].shift(), "tsla": prices["TSLA"]}).dropna()
    results["granger_p_notebook"] = granger(lagged["tsla"], lagged["aapl"])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(test.index, actual, color="#B5B3AA", lw=1.4, label="Actual")
    for m, c in (("AR(30)", "#185FA5"), ("ARMA(7,7)", "#0F6E56"), ("SARIMA(7,1,7)(0,1,1,12)", "#993C1D"), ("VAR(7)", "#534AB7")):
        ax.plot(test.index, done[m][0], lw=1.4, label=m, color=c)
    ax.set_ylabel("Daily change, USD"); ax.legend(ncols=5, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "forecasts.png", dpi=130); plt.close(fig)
    return results


def format_report(r: dict) -> str:
    lines = [f"AAPL daily change, {START} to {END}: {r['train_days']} training days, {r['test_days']} test days,",
             "all forecast from the last training day", "",
             f"{'Model':<26}{'Uses':<14}{'MSE, change':>12}{'RMSE, price':>13}{'Fit (s)':>9}"]
    for m, v in r["models"].items():
        lines.append(f"{m:<26}{v['kind']:<14}{v['mse_change']:>12.2f}{v['rmse_price']:>13.2f}{v['seconds']:>9.1f}")
    lines += ["", "Granger causality, p at lag 14"]
    for k, v in r["granger_p"].items():
        lines.append(f"  on {k:<9}" + "   ".join(f"{d} {p:.3f}" for d, p in v.items()))
    lines.append(f"  notebook's setup (AAPL lagged one day, which leaks): TSLA→AAPL {r['granger_p_notebook']:.4f}")
    return "\n".join(lines)
