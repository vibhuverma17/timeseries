# The page

[`index.html`](index.html) is the whole page. It is self-contained apart from the images in [`figures/`](figures/) and
[`gifs/`](gifs/), so it opens in any browser straight from this folder. To publish it as a site, serve this folder with
GitHub Pages.

The figures are copies of the ones in each experiment's `results/figures/`. To redraw the GIF, run this from the
repo root:

```bash
uv run --with pillow python docs/gifs/make_gifs.py
```

## Every section

### [Part I · Foundations](index.html#part-one)

- **1** · [What a series is made of](index.html#p-parts)
- **2** · [Decomposition](index.html#p-decompose)
- **3** · [Stationarity](index.html#p-stationary)
- **4** · [White noise, random walks and autocorrelation](index.html#p-walkrandom)
- **5** · [Smoothing](index.html#p-smooth)

### [Part II · Classical models](index.html#part-two)

- **6** · [From AR to SARIMA](index.html#p-arima)
- **7** · [Several series at once](index.html#p-vector)
- **8** · [Testing forecasts honestly](index.html#p-walk)
- **9** · [Letting a search choose](index.html#p-sarima)

### [Part III · Deep learning](index.html#part-three)

- **10** · [LSTM and Transformer](index.html#p-deep)
- **11** · [What goes in matters more than the model](index.html#p-inputs)

### [Checklist · Before you model](index.html#part-prep)
