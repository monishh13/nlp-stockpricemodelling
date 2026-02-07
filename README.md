# Stock Price Modeling (AAPL) — README

This project explores time-series modelling of Apple (AAPL) daily closing prices (last year → to-date). It loads real AAPL data, checks stationarity, difference the series where required, inspects ACF/PACF, fits AR/MA/ARMA/ARIMA variants using `statsmodels`, runs residual diagnostics and produces a short 10-step forecast. The notebook / report you provided is attached here: .

---

## Contents of this README

1. Project purpose
2. Files (what's in the upload)
3. Data (source & preprocessing highlights)
4. Methods & notebook workflow (step-by-step)
5. Key findings & values reported in the notebook
6. How to reproduce (commands)
7. Required packages
8. Limitations, known issues & suggested improvements
9. Contact / next steps

---

## 1) Project purpose

To model short-term behaviour of AAPL closing prices using classical time-series tools (ADF test, differencing, ACF/PACF, AR/MA/ARMA/ARIMA) and produce a short (10-step) forecast. The goal is diagnostic — to show model building, selection (via AIC/BIC), residual checks, and a basic forecast.

---

## 2) Files

* `StockPricesModelling.pdf` — the project notebook exported to PDF (10 pages). The notebook contains the code cells, plots and model summaries. See the PDF for the exact printed outputs. 

(If you also have the raw notebook `.ipynb` or the CSV file used, keep them in the same directory to reproduce runs.)

---

## 3) Data

* The notebook reads a CSV like `AAPL_StockPrice.csv` (path shown in the notebook). The CSV contains columns: `Close/Last`, `Volume`, `Open`, `High`, `Low` and a `Date` index.
* The `Close/Last` field was cleaned to remove leading `$` signs and converted to float (see page 1 of the PDF for code & `data.head()` snapshot). 
* The `Date` column is parsed as datetime; ensure the CSV's date format is compatible with `pd.read_csv(..., parse_dates=['Date'], index_col='Date')`.

---

## 4) Methods & notebook workflow (high-level)

1. **Load & preview data** — plot raw closing price time series (page 2). 
2. **Stationarity test** — Augmented Dickey–Fuller (ADF) on raw series. The initial ADF indicated non-stationarity. (results printed in the notebook). 
3. **Differencing** — take first difference `data['Close_diff'] = data['Close/Last'].diff().dropna()` and re-run ADF (differenced series became stationary). (plot + ADF printed). 
4. **ACF & PACF plots** — inspected to select candidate `p` and `q`. (plots shown, pages 3–4). 
5. **Model fitting** — the notebook fits multiple candidate models with `statsmodels`:

   * AR model (example: ARIMA(2,1,0)) — summary printed (page 5). 
   * MA model (example: ARIMA(0,1,2)) — summary printed (page 6). 
   * ARMA/ARIMA combined (ARIMA(2,1,2)) — summary printed (page 7). 
6. **Residual diagnostics** — residual plot, ACF of residuals, and Ljung–Box test p-values reported (pages 8–9). High Ljung–Box p-values indicate no significant autocorrelation left in residuals for many lags. An outlier/spike in residuals is visible near the end of sample. 
7. **Forecast** — `arma_model_fit.forecast(steps=10)` plotted against actual series (final plot on page 10). Note: there is an axis / alignment issue that places the forecast point far from the main time axis (see "Known issues" below). 

---

## 5) Key numeric results reported (from the notebook)

* **Initial ADF (raw series)**: ADF statistic ≈ `-1.8790`, p-value ≈ `0.3420` → non-stationary. (page 2). 
* **ADF (first difference)**: ADF statistic ≈ `-8.4162`, p-value ≈ `2.04e-13` → stationary. (page 3). 
* **Example model AIC/BIC**:

  * ARIMA(2,1,0) — AIC ≈ `1433.166`, BIC ≈ `1443.731`. (page 5). 
  * ARIMA(0,1,2) — AIC ≈ `1431.498`, BIC ≈ `1442.063`. (page 6). 
  * ARIMA(2,1,2) — AIC ≈ `1433.826`, BIC ≈ `1451.434`. (page 7). 
* **Residual diagnostics**: Ljung–Box test p-values across many lags are high (close to 1 for many lags), suggesting residuals are approximately white noise (pages 8–9). However, there is a large residual spike at the sample end (page 8 figure). 

---

## 6) How to reproduce (example)

1. Create & activate venv:

```bash
python -m venv venv
source venv/bin/activate   # mac/linux
venv\Scripts\activate      # windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

(See next section for a suggested `requirements.txt`.)

3. Place the CSV `AAPL_StockPrice.csv` in the notebook folder (or update the path in the notebook). Then run the notebook:

```bash
jupyter lab
# open the notebook or run with nbconvert
jupyter nbconvert --to notebook --execute StockPricesModelling.ipynb
```

---

## 7) Recommended `requirements.txt` (minimum)

```
pandas>=1.5
numpy>=1.21
matplotlib>=3.4
statsmodels>=0.13
scipy>=1.7
scikit-learn>=1.0
pmdarima>=1.8    # optional, for auto_arima if you add it
```

---

## 8) Limitations, known issues & suggested improvements

### Known issues (observed in the notebook/pdf)

* **Forecast alignment/plotting issue:** The forecast point(s) appear far from the main time-series axis (plot shows forecast marker around year 1970). This usually happens when you call `.forecast()` which returns a numpy array without an index, then plotting it directly against a `DatetimeIndex` can create misaligned x-axis. Fix by creating an index for forecast dates:

```python
last_date = data.index[-1]
future_idx = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_steps, freq='B')  # business days
forecast_series = pd.Series(forecast, index=future_idx)
plt.plot(data['Close/Last'])
plt.plot(forecast_series)
```

* **Residual spike:** A large residual near the end suggests either an outlier or regime change — look at that date and check for corporate events, splits, dividends, or data errors.

### Methodological limitations

* **ARMA/ARIMA is simplistic for stock prices.** Financial returns are typically modelled on log-returns and often show heteroskedasticity — using GARCH for volatility or regime-switching models may be more appropriate. Models here use levels and a first difference; forecasting levels can be sensitive to structural changes.
* **No train/test split or cross-validation** — the notebook fits on the whole sample and forecasts ahead 10 steps. For performance evaluation, hold out a test period or use rolling-origin backtesting.
* **No performance metrics reported (MSE/RMSE/MAE) for forecast** — add numeric error evaluation against held-out data.
* **No seasonality check** — while daily stock prices rarely show strong deterministic seasonality, check and consider SARIMA if seasonality is suspected (e.g., weekly patterns).
* **No hyperparameter automation** — consider `pmdarima.auto_arima()` to choose `(p,d,q)` with seasonal orders if needed.


