# Rolling ARIMA

Walk-forward testing: fit on the last 100 daily returns, forecast tomorrow's price, move on one day, 450 times.

**Results: [report](results/report.txt).** ARIMA is slightly but reliably worse than yesterday's price.

**In short:** a one-day-ahead plot always looks good, because each forecast starts from yesterday's price.
Only the comparison with that price shows whether the model adds anything.

![One-day-ahead forecasts trailing the actual price by a day](results/figures/one_step.png)

## Quick start

```bash
uv sync
uv run python run.py reproduce        # about 15 seconds
uv run python run.py report
```

## Results

| Model | RMSE ($) | Direction right | p against no change |
|---|---|---|---|
| **No change** | **2.863** | – | – |
| Average of the window | 2.889 | 51.3% | 0.09 |
| ARIMA(1,1,1) on returns | 2.927 | 53.6% | 0.01 |
| ARIMA(1,0,1) on returns | 2.951 | 53.6% | 0.002 |

The p-values are paired t-tests on squared errors; here a small p means reliably *worse*. Getting the direction
right 53.6% of the time is no skill either: the price rose on 54.7% of these days, so always saying "up" does better.

## Code

- `rolling_arima/data.py`: downloads and caches the prices.
- `rolling_arima/experiment.py`: the rolling windows, models, scores and figure.

## Differences from the notebook

The original is [`notebook/ARIMA_WINDOW_PREDICTIONS.ipynb`](notebook/ARIMA_WINDOW_PREDICTIONS.ipynb).

- **Dates aligned.** The notebook added each forecast to the price of the day being forecast, not the day before, so
  it started from the answer. It also plotted a single forecast.
- **Scores added**, with a baseline; the notebook had a plot only.
- **More forecasts**: 26 months of prices instead of 12.
- **Returns in percent**, which removes most of the optimizer's convergence warnings.
