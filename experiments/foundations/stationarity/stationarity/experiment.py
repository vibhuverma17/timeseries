"""Which transformations make a share price stationary, and what the decompositions look like."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss

from .data import close

START, END, PERIOD = "2024-01-01", "2025-03-15", 30


def transforms(y: pd.Series) -> dict[str, pd.Series]:
    t = np.arange(len(y))
    boxcox, _ = stats.boxcox(y.to_numpy())
    seasonal = seasonal_decompose(y, model="multiplicative", period=PERIOD).seasonal
    return {
        "Price": y,
        "Log": np.log(y),
        "Square root": np.sqrt(y),
        "Box-Cox": pd.Series(boxcox, index=y.index),
        "Minus linear trend": y - np.polyval(np.polyfit(t, y, 1), t),
        "Seasonally adjusted": y / seasonal,
        "Minus 12-day average": y - y.rolling(12).mean(),
        "First difference": y.diff(),
        "Second difference": y.diff().diff(),
    }


def tests(x: pd.Series) -> dict[str, float]:
    x = x.dropna().to_numpy()
    half = len(x) // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS p-values are clipped to [0.01, 0.1]
        k = kpss(x, regression="c", nlags="auto")
        a = adfuller(x)
    return {"adf_stat": float(a[0]), "adf_p": float(a[1]), "kpss_stat": float(k[0]), "kpss_p": float(k[1]),
            "ks_p": float(stats.ks_2samp(x[:half], x[half:]).pvalue)}


def reproduce(out: Path) -> dict:
    y = close("AAPL", START, END)
    results = {"days": len(y), "tests": {name: tests(x) for name, x in transforms(y).items()}}

    rng = np.random.default_rng(42)
    noise = rng.standard_normal(len(y))
    series = {"White noise": noise, "Random walk": noise.cumsum(), "AAPL price": y, "AAPL daily change": y.diff().dropna()}
    results["ljung_box_p"] = {k: float(acorr_ljungbox(v, lags=[10])["lb_pvalue"].iloc[0]) for k, v in series.items()}

    classical, stl = seasonal_decompose(y, model="additive", period=PERIOD), STL(y, period=PERIOD).fit()
    fig, ax = plt.subplots(4, 2, figsize=(11, 8), sharex=True)
    for j, (title, d) in enumerate((("Classical decomposition", classical), ("STL (LOESS)", stl))):
        for i, (label, part) in enumerate((("Price", y), ("Trend", d.trend), ("Seasonal", d.seasonal), ("Residual", d.resid))):
            ax[i, j].plot(y.index, part, lw=1.2, color="#185FA5")
            ax[i, j].set_ylabel(label)
        ax[0, j].set_title(title)
    save(fig, out / "decomposition.png")
    results["residual_std"] = {"classical": float(classical.resid.std()), "stl": float(stl.resid.std())}

    fig, ax = plt.subplots(2, 2, figsize=(11, 6))
    for i, (label, x) in enumerate((("price", y), ("daily change", y.diff().dropna()))):
        plot_acf(x, ax=ax[i, 0], lags=30, title=f"ACF, {label}")
        plot_pacf(x, ax=ax[i, 1], lags=30, title=f"PACF, {label}")
    save(fig, out / "acf_pacf.png")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # trading days have no fixed frequency
        v = y.to_numpy()
        smooth = {"SMA (20 days)": y.rolling(20).mean(), "EMA (span 20)": y.ewm(span=20, adjust=False).mean(),
                  "SES (α = 0.2)": SimpleExpSmoothing(v, initialization_method="estimated").fit(smoothing_level=0.2, optimized=False).fittedvalues,
                  "Holt (α = 0.2)": ExponentialSmoothing(v, trend="add").fit(smoothing_level=0.2).fittedvalues}
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(y.index, y, color="#B5B3AA", lw=1.2, label="Price")
    for (label, s), c in zip(smooth.items(), ("#185FA5", "#993C1D", "#0F6E56", "#534AB7")):
        ax.plot(y.index, s, lw=1.4, label=label, color=c)
    ax.set_ylabel("USD"); ax.legend()
    save(fig, out / "smoothing.png")
    return results


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def format_report(r: dict) -> str:
    lines = [f"AAPL daily close, {START} to {END}, {r['days']} days", "",
             f"{'Series':<22}{'ADF p':>9}{'KPSS p':>9}{'KS p':>9}   ADF and KPSS agree on"]
    for name, t in r["tests"].items():
        a, k = t["adf_p"] < 0.05, t["kpss_p"] >= 0.05
        verdict = "stationary" if a and k else "not stationary" if not a and not k else "nothing (they disagree)"
        lines.append(f"{name:<22}{t['adf_p']:>9.3f}{t['kpss_p']:>9.3f}{t['ks_p']:>9.3f}   {verdict}")
    lines += ["", "KPSS p-values are clipped to 0.01-0.10.", "", "Ljung-Box p at lag 10 (small = autocorrelated, so not white noise)"]
    lines += [f"  {k:<20}{v:.3f}" for k, v in r["ljung_box_p"].items()]
    lines += ["", "Residual std (USD): " + ", ".join(f"{k} {v:.2f}" for k, v in r["residual_std"].items())]
    return "\n".join(lines)
