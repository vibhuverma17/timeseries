# Part II: classical models

Three experiments for [Part II of the page](https://vibhuverma17.github.io/timeseries/#part-two), all on Apple's daily close. For the tests that
come first, see [foundations](../foundations/); for neural networks, [deep learning](../deep_learning/).

## [ARIMA family](arima_family/)

![Forecasts of daily changes stay near zero while the actual changes swing widely](arima_family/results/figures/forecasts.png)

**Idea:** Predict from past values (AR), past errors (MA), both (ARMA), after differencing (ARIMA), with a season
(SARIMA), or from several series at once (VAR, VMA, VARMA).

**Our result:** All eight lose to predicting no change (MSE 17.81 to 18.57, against 17.50). Tesla's price does
not help predict Apple's, or the reverse, once a one-day leak is removed.

[Code and full results](arima_family/) · [Explained on the page](https://vibhuverma17.github.io/timeseries/#p-arima)

## [Rolling ARIMA](rolling_arima/)

![One-day-ahead forecasts trailing the actual price by a day](rolling_arima/results/figures/one_step.png)

**Idea:** Refit on the last 100 days, forecast tomorrow, slide forward a day and repeat, as you would in real use.

**Our result:** Over 450 forecasts, ARIMA's error is $2.93 to $2.95 against $2.86 for yesterday's price. The plot looks
impressive only because every forecast sits next to yesterday's price.

[Code and full results](rolling_arima/) · [Explained on the page](https://vibhuverma17.github.io/timeseries/#p-walk)

## [Auto SARIMA](sarima/)

![SARIMA forecast rising while the price falls, inside a wide 95% interval](sarima/results/figures/forecast.png)

**Idea:** Let `auto_arima` search for the orders by AIC instead of choosing them by hand.

**Our result:** It picks (0,1,1)(1,0,0,5). On the last 48 days it loses to the last known price ($18.51 against
$12.77). Averaged over 20 start days the two are level ($9.41 and $9.67), so neither window alone settles it.

[Code and full results](sarima/) · [Explained on the page](https://vibhuverma17.github.io/timeseries/#p-sarima)
