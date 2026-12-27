# Auto SARIMA

`auto_arima` searches for a seasonal model of Apple's log price with a five-day week, then forecasts the last 10% of
days (48) at once.

**Results: [report](results/report.txt).** It loses to the last known price on the notebook's test window and
ties with it over 20 start days.

**In short:** choosing orders by AIC finds the best ARIMA, not a useful one. The honest output is the interval: it is
wide, and it held 90% of the actual prices.

![SARIMA forecast rising while the price falls, inside a wide 95% interval](results/figures/forecast.png)

## Quick start

```bash
uv sync
uv run python run.py reproduce        # about 10 seconds
uv run python run.py report
```

## Results

Chosen model: (0,1,1)(1,0,0,5), AIC −2454.3.

| Model | RMSE, last 48 days ($) | Mean RMSE, 20 start days, 20 days ahead ($) |
|---|---|---|
| Auto SARIMA | 18.51 | 9.41 ± 5.00 |
| Last price | 12.77 | 9.67 ± 4.78 |
| Drift | 17.98 | 9.47 ± 5.06 |

SARIMA beats the last price from 13 of the 20 start days, by an average of $0.26 against a spread of $5. The start days
overlap, so they are not 20 independent tests. The orders were chosen once, on the first 90% of days, which
gives SARIMA a small advantage in the second column.

## Code

- `sarima/data.py`: downloads and caches the prices.
- `sarima/experiment.py`: the order search, the forecasts and the repeated test.

## Differences from the notebook

The original is [`notebook/SARIMA.ipynb`](notebook/SARIMA.ipynb). It picked the same orders with the same AIC, and scored
$18.64; the small gap comes from later dividend adjustments to the prices.

- **Baselines and repeated start days added.**
- **Technical indicators dropped.** The notebook computes 22 of them and tests them for Granger causality, but
  the model never uses them.
