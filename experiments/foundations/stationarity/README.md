# Stationarity and decomposition

Apple's daily close from January 2024 to mid-March 2025 (301 days), split into trend, season and noise, then
transformed nine ways and tested for stationarity.

**Results: [report](results/report.txt).** Only differencing and subtracting a short moving average make the
price stationary by both tests.

**In short:** transformations that rescale a price (log, square root, Box-Cox) do not remove its trend.
Differencing does, and what is left looks like white noise.

![Price split into trend, seasonal and residual parts by two methods](results/figures/decomposition.png)

## Quick start

```bash
uv sync
uv run python run.py reproduce        # a few seconds
uv run python run.py report
```

Output goes to `runs/`; the saved copy is in `results/`.

## Results

| Series | ADF p | KPSS p | Two halves alike (KS p) | Verdict |
|---|---|---|---|---|
| Price | 0.626 | 0.01 | 0.000 | not stationary |
| Log | 0.644 | 0.01 | 0.000 | not stationary |
| Square root | 0.635 | 0.01 | 0.000 | not stationary |
| Box-Cox | 0.595 | 0.01 | 0.000 | not stationary |
| Seasonally adjusted | 0.642 | 0.01 | 0.000 | not stationary |
| Minus linear trend | 0.491 | 0.10 | 0.000 | tests disagree |
| Minus 12-day average | 0.000 | 0.10 | 0.166 | stationary |
| First difference | 0.000 | 0.10 | 0.628 | stationary |
| Second difference | 0.000 | 0.10 | 0.215 | stationary |

The two tests ask opposite questions. ADF starts from "not stationary", so a small p is good; KPSS starts from
"stationary", so a small p is bad. KPSS p-values are only reported between 0.01 and 0.10. One difference is enough:
the second adds nothing.

**Is anything left to predict?** The Ljung-Box test on daily changes gives p = 0.84, no sign of autocorrelation.
The price itself gives p ≈ 0, which says it is not white noise. That alone does not make it a random walk; the
evidence for that is that its *changes* look like white noise.

**The "seasonal" part is not a real season.** Both methods return a 30-day pattern because they were told to look
for one. STL's version keeps changing shape, a sign there is no fixed cycle.

![Autocorrelation of the price and of its daily changes](results/figures/acf_pacf.png)

**Smoothing lags.** Moving averages and exponential smoothing remove noise, but each turns later than the price does.

![Apple's price with four smoothed versions](results/figures/smoothing.png)

## Code

- `stationarity/data.py`: downloads and caches the prices.
- `stationarity/experiment.py`: the transformations, tests, decompositions and figures.

## Differences from the notebook

The original is [`notebook/TS_Analysis.ipynb`](notebook/TS_Analysis.ipynb); its forecasting half became
[ARIMA family](../../classical/arima_family/).

- **Fixed dates.** The notebook downloads up to the day it runs, so its numbers change each time.
- **Ljung-Box wording.** The notebook reads a small p-value as "random walk"; it only means "not white noise".
- **One run-time error fixed:** three tests in the notebook failed with "Column 'Close' not found".
