# The ARIMA family

Eight models fitted on 240 days of Apple's price changes, each forecasting the next 60 days in one go from the last
training day. Vector models also see Tesla.

**Results: [report](results/report.txt).** Every model loses to predicting no change.

**In short:** from one starting point the forecasts settle to a near-constant within days, so extra
parameters add error, not information.

![Forecasts of daily changes stay near zero while the actual changes swing widely](results/figures/forecasts.png)

## Quick start

```bash
uv sync
uv run python run.py reproduce        # about 10 seconds
uv run python run.py report
```

## Results

| Model | Uses | MSE, daily change | RMSE, price ($) |
|---|---|---|---|
| **No change** | baseline | **17.50** | **14.66** |
| Average change | baseline | 17.87 | 22.60 |
| AR(30) | Apple | 18.19 | 24.84 |
| MA(30) | Apple | 18.14 | 29.62 |
| ARMA(7,7) | Apple | 17.81 | 22.30 |
| ARIMA(7,1,7) | Apple | 17.91 | 21.38 |
| SARIMA(7,1,7)(0,1,1,12) | Apple | 18.57 | 33.21 |
| VAR(7) | Apple + Tesla | 17.97 | 23.65 |
| VMA(7) | Apple + Tesla | 17.91 | 23.45 |
| VARMA(1,1) | Apple + Tesla | 17.85 | 22.85 |

This is one 60-day window, in which the price fell. Models that learned the earlier upward drift are
punished for it, so read the order among them loosely. [Rolling ARIMA](../rolling_arima/) repeats the
comparison over 450 days.

**The large models are numerically fragile.** Yahoo's adjusted prices vary by up to $0.00006 between downloads. Over
several runs that alone moved ARIMA(7,1,7) between 17.62 and 17.91, and SARIMA between 18.48 and 18.75, so the order among
the models can change. In every run, none beat "no change".

**Does one stock help predict the other?** Granger tests at 14 lags say no, in both directions:

| Data | Apple → Tesla | Tesla → Apple |
|---|---|---|
| Prices | p = 0.13 | p = 0.67 |
| Daily changes | p = 0.13 | p = 0.67 |
| Notebook's setup, Apple lagged a day | – | p = 0.0002 |

The last row is a leak, not a finding. Lagging Apple by a day lines its price up with *tomorrow's* row, so
Tesla's "past" includes the same day being predicted, and the two stocks do move together on the same day.

## Code

- `arima_family/data.py`: downloads and caches the prices.
- `arima_family/experiment.py`: the models, the baselines and the Granger tests.

## Differences from the notebook

The original is the second half of
[`TS_Analysis.ipynb`](../../foundations/stationarity/notebook/TS_Analysis.ipynb).

- **VMA and VARIMA scores.** The notebook scored the VAR forecasts three times, so all three showed an MSE of 13.46.
  Each model is now scored on its own forecast.
- **SARIMA had no season.** Its seasonal order was defined but never passed, so it matched ARIMA exactly (13.79).
- **Granger test.** The dates are aligned, and the direction is read correctly: the function tests whether the
  *second* column helps predict the first.
- **Baselines added**, and all models share one split and one target.
- **VARMA(1,1)** replaces the notebook's (14,14), which has well over 100 parameters for 270 days.
- As in the notebook, ARIMA and SARIMA are fitted to changes, so their `d = 1` differences the price twice.
