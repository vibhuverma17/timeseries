# Transformer vs LSTM

Three networks read five daily closes of Apple and predict the next five. They train on 1980 to 2016 and are tested on
2016 to March 2025, once on raw prices and once on returns.

**Results: [report](results/report.txt).** On returns, all three match "no change". On raw prices, all are worse.

**In short:** the input matters more than the architecture. Raw prices ask a network to work far outside the range it
trained on; returns don't.

![Predictions on raw prices and on returns, 2016 to 2025](results/figures/predictions.png)

## Quick start

```bash
uv sync
uv run python run.py reproduce        # about 2 minutes on a CPU, 18 training runs
uv run python run.py report
```

## Results

Mean absolute percentage error over the next five closes, mean ± standard deviation of three seeds:

| Model | Parameters | Raw prices | Returns |
|---|---|---|---|
| **No change** | 0 | 2.14% | 2.14% |
| LSTM | 171,905 | 2.84 ± 0.46% | 2.12 ± 0.00% |
| Transformer (notebook) | 17,205 | 2.58 ± 0.08% | 2.12 ± 0.00% |
| Transformer (with embedding) | 18,181 | 66.28 ± 1.07% | 2.13 ± 0.00% |

**1. On returns, the networks learn to say "almost no change".** Their 0.02-point edge is just
drift: raising the last price by the average training return, with no network at all, also scores 2.12%.

**2. The notebook's Transformer never uses attention.** Each block starts with layer normalization over a single
feature, and normalizing one number always gives the same constant. A check in the code confirms that the
first attention layer receives the same input whatever the prices are. Prices only travel along the skip
connections, so the model is really a small feed-forward network.

**3. Fixing that makes raw prices fail completely.** With each day projected to 32 features, attention works, but the
final layer normalization bounds the output. The model cannot go above the prices it trained on (at most $30),
while the test set reaches $257. The notebook's version escapes this only because its ReLU layers have no such bound: they keep rising in a straight line.

## Code

- `transformer_vs_lstm/data.py`: downloads and caches the prices.
- `transformer_vs_lstm/models.py`: the three networks.
- `transformer_vs_lstm/experiment.py`: windows, training, the attention check and the figure.

## Differences from the notebook

The original is [`notebook/TRANSFORMER_VS_LSTM.ipynb`](notebook/TRANSFORMER_VS_LSTM.ipynb), which reports 2.42% for the
LSTM and 4.38% for the Transformer from one run each, on raw prices.

- **Fair stopping rule.** The notebook stopped the LSTM using the test set and the Transformer using training
  loss. Here both use the last 10% of the training days.
- **Added:** the baseline, returns as inputs, three seeds, and the Transformer with an embedding.
