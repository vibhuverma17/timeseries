# timeseries

Forecasting a share price, from decomposition and stationarity tests to ARIMA models, an LSTM and a
Transformer: one illustrated page that explains the methods, and a small experiment for each, all run
on a Mac and all compared with the simplest possible forecast, "tomorrow's price is today's".

**Read the page: [Time Series Forecasting, from Decomposition to Transformers](https://vibhuverma17.github.io/timeseries/)**

![A forecast window sliding along a series: fit, predict one day, compare, move on](docs/gifs/walk_forward.gif)

**What came out:** on Apple's daily share price, nothing here reliably beats "no change". That is what a
series close to a random walk should give, and it only shows because every experiment includes the baseline.

## The three parts

| Part | What it covers | Code |
|---|---|---|
| [I. Foundations](https://vibhuverma17.github.io/timeseries/#part-one) | Trend, seasonality, stationarity, autocorrelation, smoothing | [1 experiment](experiments/foundations/) |
| [II. Classical models](https://vibhuverma17.github.io/timeseries/#part-two) | AR, MA, ARIMA, SARIMA, vector models, Granger causality, walk-forward testing | [3 experiments](experiments/classical/) |
| [III. Deep learning](https://vibhuverma17.github.io/timeseries/#part-three) | An LSTM against a Transformer, and why the inputs matter more than either | [1 experiment](experiments/deep_learning/) |

[`docs/`](docs/) lists every section.

## Experiments

Every forecast is scored on days after the ones the model was fitted on. Each project's README has the setup, the full results and
what changed from the original notebook.

| Experiment | Main result here | "No change" baseline |
|---|---|---|
| **Part I** | | |
| [Stationarity](experiments/foundations/stationarity/) | Differencing makes the price stationary; log, square root and Box-Cox do not | – |
| **Part II** | | |
| [ARIMA family](experiments/classical/arima_family/) | None of eight models wins: MSE 17.81 to 18.57 on daily changes | 17.50 |
| [Rolling ARIMA](experiments/classical/rolling_arima/) | One-day-ahead RMSE $2.93 at best, over 450 forecasts | $2.86 |
| [Auto SARIMA](experiments/classical/sarima/) | RMSE $18.51 over 48 days; $9.41 averaged over 20 start days | $12.77; $9.67 |
| **Part III** | | |
| [Transformer vs LSTM](experiments/deep_learning/transformer_vs_lstm/) | Trained on returns, both reach 2.12% MAPE; on raw prices, 2.58% and 2.84% | 2.14% |

## Run one

Every project is self-contained and uses [uv](https://docs.astral.sh/uv/). For example, the smallest:

```bash
cd experiments/foundations/stationarity
uv sync
uv run python run.py reproduce    # a few seconds
uv run python run.py report
```

The others follow the same pattern. Prices download from Yahoo Finance on the first run and are cached in
`data/`, with fixed start and end dates. Yahoo's prices vary in the fifth decimal between downloads, so the larger
models can land slightly differently on your machine.

## Layout

- [`docs/`](docs/): the page (`index.html`), its GIF and figures, and the script that draws the GIF.
- [`experiments/`](experiments/): one folder per part, one project per experiment, each with its code,
  results and the original notebook.

For learning only: nothing here is investment advice.
