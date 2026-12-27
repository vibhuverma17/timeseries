# The page

[`index.html`](index.html) is the whole page, published at **https://vibhuverma17.github.io/timeseries/**. GitHub Pages serves this folder, so
pushing a change to `main` updates the site. Its images are in [`figures/`](figures/) and [`gifs/`](gifs/).

The figures are copies of the ones in each experiment's `results/figures/`. To redraw the GIF, run this from the
repo root:

```bash
uv run --with pillow python docs/gifs/make_gifs.py
```

## Every section

### [Part I · Foundations](https://vibhuverma17.github.io/timeseries/#part-one)

- **1** · [What a series is made of](https://vibhuverma17.github.io/timeseries/#p-parts)
- **2** · [Decomposition](https://vibhuverma17.github.io/timeseries/#p-decompose)
- **3** · [Stationarity](https://vibhuverma17.github.io/timeseries/#p-stationary)
- **4** · [White noise, random walks and autocorrelation](https://vibhuverma17.github.io/timeseries/#p-walkrandom)
- **5** · [Smoothing](https://vibhuverma17.github.io/timeseries/#p-smooth)

### [Part II · Classical models](https://vibhuverma17.github.io/timeseries/#part-two)

- **6** · [From AR to SARIMA](https://vibhuverma17.github.io/timeseries/#p-arima)
- **7** · [Several series at once](https://vibhuverma17.github.io/timeseries/#p-vector)
- **8** · [Testing forecasts honestly](https://vibhuverma17.github.io/timeseries/#p-walk)
- **9** · [Letting a search choose](https://vibhuverma17.github.io/timeseries/#p-sarima)

### [Part III · Deep learning](https://vibhuverma17.github.io/timeseries/#part-three)

- **10** · [LSTM and Transformer](https://vibhuverma17.github.io/timeseries/#p-deep)
- **11** · [What goes in matters more than the model](https://vibhuverma17.github.io/timeseries/#p-inputs)

### [Checklist · Before you model](https://vibhuverma17.github.io/timeseries/#part-prep)
