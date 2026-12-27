# Part III: deep learning

One experiment for [Part III of the page](https://vibhuverma17.github.io/timeseries/#part-three). For the statistical models it follows, see
[classical models](../classical/).

## [Transformer vs LSTM](transformer_vs_lstm/)

![Predictions on raw prices and on returns, 2016 to 2025](transformer_vs_lstm/results/figures/predictions.png)

**Idea:** Learn the next five closes from the last five, with a recurrent network and with attention.

**Our result:** What goes in matters more than the architecture. On returns, all three networks land within 0.02
points of "no change" (2.14% MAPE). On raw prices all are worse, and a Transformer with a proper embedding fails
outright (66%), because test prices are up to almost nine times higher than any it trained on.

[Code and full results](transformer_vs_lstm/) · [Explained on the page](https://vibhuverma17.github.io/timeseries/#p-deep)
