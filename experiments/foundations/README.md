# Part I: foundations

What to check before fitting anything, from [Part I of the page](https://vibhuverma17.github.io/timeseries/#part-one). For the models
themselves, see [classical models](../classical/).

## [Stationarity](stationarity/)

![Price split into trend, seasonal and residual parts by two methods](stationarity/results/figures/decomposition.png)

**Idea:** Most classical models assume the mean, variance and autocorrelation stay the same over time. A share
price breaks that, so it has to be transformed first, and tests say whether the transformation worked.

**Our result:** Differencing works (ADF and KPSS agree). Log, square root and Box-Cox do not: they steady the
variance, not the trend. The daily changes look like white noise (Ljung-Box p = 0.84), so past changes
hold little that a linear model could use.

[Code and full results](stationarity/) · [Explained on the page](https://vibhuverma17.github.io/timeseries/#p-stationary)
