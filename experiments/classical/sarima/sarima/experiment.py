"""Let auto_arima pick a seasonal model on log prices, then forecast the last 10% of days."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .data import close

START, END, WEEK = "2023-04-26", "2025-03-15", 5  # the notebook's first usable day, and five trading days a week
ORIGINS, HORIZON = 20, 20


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def reproduce(out: Path) -> dict:
    warnings.simplefilter("ignore")
    price = close("AAPL", START, END)
    y, cut = np.log(price.to_numpy()), int(0.9 * len(price))
    train, test, n = y[:cut], price.to_numpy()[cut:], len(price) - cut

    model = auto_arima(train, seasonal=True, m=WEEK, suppress_warnings=True)
    f, ci = model.predict(n, return_conf_int=True)
    drift = train[-1] + np.arange(1, n + 1) * (train[-1] - train[0]) / (len(train) - 1)
    results = {"train_days": cut, "test_days": n, "order": list(model.order), "seasonal_order": list(model.seasonal_order),
               "aic": float(model.aic()),
               "single": {"Auto SARIMA": rmse(np.exp(f), test), "Last price": rmse(np.exp(train[-1]), test), "Drift": rmse(np.exp(drift), test)},
               "inside_95": float(np.mean((np.log(test) > ci[:, 0]) & (np.log(test) < ci[:, 1])))}

    # One test window says little, so repeat from 20 start days with the order fixed.
    errors: dict[str, list[float]] = {"Auto SARIMA": [], "Last price": [], "Drift": []}
    for origin in np.linspace(len(y) // 2, len(y) - HORIZON, ORIGINS).astype(int):
        past, future, steps = y[:origin], price.to_numpy()[origin:origin + HORIZON], np.arange(1, HORIZON + 1)
        fit = SARIMAX(past, order=model.order, seasonal_order=model.seasonal_order,
                      trend="c" if model.with_intercept else None).fit(disp=False)
        errors["Auto SARIMA"].append(rmse(np.exp(fit.forecast(HORIZON)), future))
        errors["Last price"].append(rmse(np.exp(past[-1]), future))
        errors["Drift"].append(rmse(np.exp(past[-1] + steps * (past[-1] - past[0]) / (origin - 1)), future))
    results["repeated"] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for k, v in errors.items()}
    results["sarima_beats_last_price"] = int(np.sum(np.array(errors["Auto SARIMA"]) < np.array(errors["Last price"])))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(price.index[cut - 120:], price.to_numpy()[cut - 120:], color="#5F5E5A", lw=1.6, label="Actual")
    ax.plot(price.index[cut:], np.exp(f), color="#993C1D", lw=1.6, ls="--", label="Auto SARIMA")
    ax.fill_between(price.index[cut:], np.exp(ci[:, 0]), np.exp(ci[:, 1]), color="#993C1D", alpha=.12, label="95% interval")
    ax.axhline(np.exp(train[-1]), xmin=.7, color="#185FA5", lw=1.2, ls=":", label="Last price")
    ax.set_ylabel("USD"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out / "forecast.png", dpi=130); plt.close(fig)
    return results


def format_report(r: dict) -> str:
    lines = [f"AAPL, {START} to {END}: {r['train_days']} training days, {r['test_days']} test days",
             f"auto_arima chose {tuple(r['order'])}{tuple(r['seasonal_order'])}, AIC {r['aic']:.1f}", "",
             f"{'RMSE (USD)':<16}{'Last ' + str(r['test_days']) + ' days':>14}{f'Mean of {ORIGINS} starts, {HORIZON} days ahead':>38}"]
    for m, v in r["single"].items():
        q = r["repeated"][m]
        lines.append(f"{m:<16}{v:>14.2f}{q['mean']:>30.2f} ± {q['std']:.2f}")
    return "\n".join(lines + ["", f"SARIMA beat the last price from {r['sarima_beats_last_price']} of {ORIGINS} start days.",
                              f"The 95% interval held {r['inside_95']:.0%} of the test prices."])
