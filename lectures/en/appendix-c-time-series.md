---
id: "C"
order: 16
act: 5
title: "Time Series & Forecasting"
subtitle: "Decomposition, Stationarity, Temporal Splits & Model Selection"
leitfrage: "What distinguishes time-dependent data from standard tables, why do random train/test splits fail, and when do simple baselines outperform complex models?"
duration: "Reference (~10 min)"
hasSlides: false
status: "ready"
---

## Overview and Relevance

Hourly electricity consumption, weekly supermarket demand, daily emergency-room visits, website traffic, or supply-chain inventories: in countless real-world problems, observations are not independent table rows, but **ordered measurements along time** $y_1, y_2, \dots, y_N$. They form an important special case of sequential data from [Lecture 10](/en/10-sequences-transformers-llms/), where the symbol $t$ uniformly denotes the step for sequences and time series throughout the course.

Treating a time series blindly like a regular table from [Lecture 04](/en/04-supervised-learning-regression/) or [Lecture 05](/en/05-supervised-learning-classification/) almost guarantees falling into two serious traps: **temporal data leakage** from random shuffling during splitting, and **blind extrapolation** with tree models. This compact reference chapter (~10 minutes of reading) summarizes the core concepts and practical rules [@hyndman2021fpp3].

---

## 1. Anatomy of a Time Series: Decomposition & Stationarity

Before fitting any model, it pays to visually decompose a time series $y_t$ into three (or four) components (**classical decomposition** or **STL decomposition**, *Seasonal and Trend decomposition using Loess*, Hyndman & Athanasopoulos [@hyndman2021fpp3]):

1. **Trend ($T_t$):** Long-term upward or downward movement (e.g., growing electricity demand over several years).
2. **Seasonality ($S_t$):** Regularly repeating patterns with a **fixed period** $m$ (e.g., $m = 7$ days for retail weekends, $m = 12$ months for heating oil consumption, $m = 24$ hours for daily cycles). Multiple seasonalities often overlap at once (daily, weekly, yearly).
3. **Cycle & Remainder / Noise ($R_t$):** Non-strictly periodic fluctuations (e.g., business cycles) plus short-term, often temporally correlated noise (*autocorrelation*: if today is unusually hot, tomorrow is usually warm as well).

Depending on whether the seasonal amplitude stays constant or scales with the series level, we distinguish an **additive** decomposition ($y_t = T_t + S_t + R_t$) from a **multiplicative** one ($y_t = T_t \cdot S_t \cdot R_t$, which becomes additive again after taking logarithms, assuming $y_t > 0$).

### Stationarity: Why Classical Methods Take Differences

A time series is called **(weakly) stationary** if its mean, variance, and temporal dependence structure (*autocovariance*) remain constant over time, meaning neither a trend nor shifting spread is present. Many classical statistical models (especially **ARMA**, *AutoRegressive Moving Average*, and **ARIMA**, *AutoRegressive Integrated Moving Average*) assume stationarity. Simple **differencing** $\Delta y_t = y_t - y_{t-1}$ removes linear trends; **seasonal differencing** $\Delta_m y_t = y_t - y_{t-m}$ removes stable seasonality.

---

## 2. Iron Rule: `TimeSeriesSplit` & Protection Against Temporal Leakage

In [Lecture 06](/en/06-model-evaluation/), you saw the real financial-crisis example in the *UCI Bank Marketing* dataset: under a random split, the model achieved ROC-AUC = 0.812, yet as soon as it was evaluated strictly on the future (2010, after the interest-rate drop), performance plunged to 0.565. For forecasting, one rule holds without exception:

> **Arrow-of-Time Rule:** Training data must **always precede** validation and test data strictly ($t_{\text{train}} < t_{\text{val}} < t_{\text{test}}$). Random shuffling (`train_test_split(..., shuffle=True)`) destroys temporal order and causes severe **temporal leakage**, because the model can "peek backward" from the neighboring future day $t + 1$.

For robust evaluation across multiple time spans, use **expanding-window splits** (growing training window, available in `scikit-learn` as `TimeSeriesSplit`) or **rolling-origin splits** (fixed sliding window, especially helpful under strong *concept drift*):

```text
Fold 1: [==== Train ====][ Val ]
Fold 2: [======= Train =======][ Val ]
Fold 3: [========== Train ==========][ Val ]
Final:  [============= Train + Val =============][ Test Vault (Future) ]
```

**Three hidden sources of temporal leakage to watch for as well:**

- **Rolling windows without `.shift(1)`:** Computing `df["demand"].rolling(7).mean()` without a preceding `.shift(1)` folds the target value $y_t$ itself into the feature! The safe pattern is always `df["demand"].shift(1).rolling(7).mean()`.
- **Future knowledge in auxiliary variables (*exogenous features*):** Weather or price columns may enter test evaluation only as realistic *forecasts* or calendar attributes known in advance (holidays, day of week), never as actual values measured only after the fact.
- **Global scaling / imputation:** As always in [Lecture 06](/en/06-model-evaluation/), estimate means, standard deviations, or target encodings strictly per fold on the training data alone.

---

## 3. Mandatory Baselines & Model Families Compared

Before training any complex model, beat **two trivial yet surprisingly strong forecasting baselines** [@hyndman2021fpp3]:

1. **Naive Baseline:** Today's forecast simply carries forward the last observed value ($\hat{y}_t = y_{t-1}$). On many stock prices (*random walk*, cf. [Lecture 04](/en/04-supervised-learning-regression/)), this zero-effort baseline is nearly unbeatable over the long run.
2. **Seasonal Naive Baseline:** Next Monday's forecast equals last Monday's value ($\hat{y}_t = y_{t-m}$).

Only after beating those baselines is it worth choosing among three major model families:

| Model Family | Core Idea | Strengths | Typical Limits |
|---|---|---|---|
| **Classical statistical: ETS & ARIMA** [@box1970timeseries; @hyndman2021fpp3] | *Exponential Smoothing* (ETS: Error, Trend, Seasonality) or $\text{ARIMA}(p, d, q)$ ($p$ autoregressive lags, $d$-fold differencing, $q$ past forecast errors) | Very strong on single, short time series; clean analytical trend extrapolation & uncertainty intervals | Hard to combine with dozens of external features (discounts, weather, holidays) or thousands of related series |
| **Tabular ML with lag features (Ridge, LightGBM, XGBoost, Histogram-based Gradient Boosting / HGB)** [@makridakis2022m5] | Converts the time series into a supervised regression table via `shift(1)`, `shift(7)`, rolling averages, and calendar features | Won the M5 retail forecasting competition [@makridakis2022m5]; effortlessly handles thousands of products together (*global models*) plus exogenous features | **Tree models cannot extrapolate linear trends beyond the previously seen value range!** (Fix: difference the trend beforehand or combine with a linear model) |
| **Deep Learning & Time-Series Foundation Models** | Recurrent networks (RNN/LSTM), temporal CNNs ([Lec&nbsp;08](/en/08-computer-vision-cnn/)), Transformer variants ([Lec&nbsp;10](/en/10-sequences-transformers-llms/)) | Very long, high-frequency, multimodal series with large datasets | High data and compute requirements; on typical small business time series often no better than ETS or Gradient Boosting |

### Reproducible Hands-On Experiment: Temporal Leakage & the Tree Extrapolation Trap

To illustrate both effects, we generate a fully reproducible three-year daily demand series (1,095 days) in Python (`uv`) with a linear upward trend, an annual winter peak, a weekend dip, and autoregressive AR(1) noise (each day's error depends 65% on the previous day; random seed 42 via `default_rng(42)`). Performance is measured with **MAE** (*Mean Absolute Error*) and **RMSE** (*Root Mean Squared Error*, cf. [Lecture 04](/en/04-supervised-learning-regression/)). The script below reproduces **every measured value** in the results table underneath:

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Reproducible synthetic 3-year daily series (for illustration)
rng = np.random.default_rng(42)
n_days = 3 * 365
dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
t = np.arange(n_days)
eps = np.zeros(n_days)
for i in range(1, n_days):
    eps[i] = 0.65 * eps[i - 1] + rng.normal(0, 4.0)
y = (
    100.0
    + 0.035 * t
    + 18.0 * np.cos(2 * np.pi * (t - 15) / 365.25)
    + np.where(dates.day_of_week >= 5, -14.0, 4.0)
    + eps
)

# Strict lag and calendar features (always .shift(1) before .rolling()!)
df = pd.DataFrame({"date": dates, "demand": y})
df["lag_1"] = df["demand"].shift(1)
df["lag_7"] = df["demand"].shift(7)
df["lag_14"] = df["demand"].shift(14)
df["roll_mean_7"] = df["demand"].shift(1).rolling(7).mean()
df["roll_std_7"] = df["demand"].shift(1).rolling(7).std()
df["dow"] = df["date"].dt.day_of_week
df["is_weekend"] = (df["date"].dt.day_of_week >= 5).astype(int)
df["sin_year"] = np.sin(2 * np.pi * df["date"].dt.day_of_year / 365.25)
df["cos_year"] = np.cos(2 * np.pi * df["date"].dt.day_of_year / 365.25)
df = df.dropna().reset_index(drop=True)

num_cols = [
    "lag_1", "lag_7", "lag_14", "roll_mean_7",
    "roll_std_7", "is_weekend", "sin_year", "cos_year",
]
feat_cols = num_cols + ["dow"]
pre = ColumnTransformer([
    ("num", "passthrough", num_cols),
    ("dow", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["dow"]),
])


def make_ridge():
    return Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))])


def make_hgb():
    reg = HistGradientBoostingRegressor(
        max_depth=4, learning_rate=0.05, max_iter=150, random_state=42
    )
    return Pipeline([("pre", pre), ("reg", reg)])


def report(label, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    print(f"{label:<26}: MAE={mae:.2f}, RMSE={rmse:.2f}")


# 1. WRONG: Random 80/20 split (temporal leakage!)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
    df[feat_cols], df["demand"], test_size=0.20, shuffle=True, random_state=42
)
pred_wrong = make_hgb().fit(Xr_tr, yr_tr).predict(Xr_te)
report("WRONG Random Split HGB", yr_te, pred_wrong)

# 2. CORRECT: Temporal 80/20 holdout (last 20% as strict future)
split_idx = int(len(df) * 0.80)
X_train, X_test = df[feat_cols].iloc[:split_idx], df[feat_cols].iloc[split_idx:]
y_train, y_test = df["demand"].iloc[:split_idx], df["demand"].iloc[split_idx:]
report("Holdout Naive", y_test, X_test["lag_1"])
report("Holdout Seasonal Naive", y_test, X_test["lag_7"])
for name, model in [("Holdout Ridge", make_ridge()), ("Holdout HGB", make_hgb())]:
    report(name, y_test, model.fit(X_train, y_train).predict(X_test))

# 3. 5-Fold TimeSeriesSplit across expanding windows
tscv = TimeSeriesSplit(n_splits=5)
scores = {k: ([], []) for k in ["Seasonal Naive", "Ridge", "HGB"]}
for tr_idx, val_idx in tscv.split(df):
    X_tr, X_val = df[feat_cols].iloc[tr_idx], df[feat_cols].iloc[val_idx]
    y_tr, y_val = df["demand"].iloc[tr_idx], df["demand"].iloc[val_idx]
    preds = {
        "Seasonal Naive": X_val["lag_7"],
        "Ridge": make_ridge().fit(X_tr, y_tr).predict(X_val),
        "HGB": make_hgb().fit(X_tr, y_tr).predict(X_val),
    }
    for k, p in preds.items():
        scores[k][0].append(mean_absolute_error(y_val, p))
        scores[k][1].append(root_mean_squared_error(y_val, p))

for k, (maes, rmses) in scores.items():
    print(f"5-Fold TSS {k:<15}: MAE={np.mean(maes):.2f}, RMSE={np.mean(rmses):.2f}")
```

| Evaluation & Model | MAE | RMSE | Key Takeaway |
|---|---:|---:|---|
| **WRONG: Random 80/20 Split (`HistGradientBoosting`)** | **3.61** | **4.61** | **Illusion from temporal leakage!** Fakes a 15.6% lower error than the temporal holdout (4.28) because neighboring future days sit inside the training set. |
| Temporal Holdout: **Naive** ($\hat{y}_t = y_{t-1}$) | 7.39 | 10.26 | Struggles with sharp weekend jumps. |
| Temporal Holdout: **Seasonal Naive** ($\hat{y}_t = y_{t-7}$) | 6.41 | 8.18 | Captures weekly seasonality with zero training effort. |
| Temporal Holdout: **Ridge** (lag + calendar, incl. `is_weekend` & `OneHotEncoder`) | **3.13** | **4.04** | **Clear winner!** Captures the weekend step cleanly and extrapolates the linear upward trend accurately into the future. |
| Temporal Holdout: **HistGradientBoosting** (lag + calendar) | 4.28 | 5.47 | Trails Ridge because trees cap the rising trend at the upper training boundary. |
| **5-Fold `TimeSeriesSplit` (average across all 5&nbsp;future folds):** | | | |
| Seasonal Naive (5-Fold `TimeSeriesSplit`) | 6.22 | 7.77 | Robust benchmark across both early and late periods. |
| **Ridge (lag + calendar, 5-Fold `TimeSeriesSplit`)** | **3.62** | **4.51** | **Decisive winner across expanding windows**, because early folds can project the future trend linearly! |
| HistGradientBoosting (lag + calendar, 5-Fold `TimeSeriesSplit`) | 5.29 | 6.63 | In early folds, trees cannot extrapolate beyond the maximum value seen so far (*trend capping*). |

:::vertiefung{title="Multi-Step Forecasts (Horizon h > 1) & Forecasting Metrics"}
In the example above, we forecast exactly **one day ahead** ($h = 1$). For longer horizons (e.g., $h = 14$ days), two strategies exist:

1. **Recursive forecasting:** A 1-step model predicts $\hat{y}_{t+1}$ and feeds that prediction back as `lag_1` to predict $\hat{y}_{t+2}$ (errors compound over long horizons).
2. **Direct forecasting:** For each horizon $h \in \{1, \dots, H\}$, you train a separate model on target $y_{t+h}$ using only lags up to time $t$ (rolling windows must then use `.shift(h)` instead of `.shift(1)`).

**Metric note:** Avoid **MAPE** (*Mean Absolute Percentage Error*) whenever the target series contains zeros (division by zero) or fluctuates widely (asymmetric penalty). Prefer **MAE**, **RMSE**, or **MASE** (*Mean Absolute Scaled Error*, scaled relative to the Seasonal Naive baseline; values $< 1.0$ mean better than Seasonal Naive [@hyndman2021fpp3]).
:::

---

## Practical Checklist for Time Series Projects

1. **Plot and decompose first:** Make trend, seasonality, holidays, structural breaks (e.g., a pandemic or financial crisis as in [Lecture 06](/en/06-model-evaluation/)), and outliers visible before modeling.
2. **Never break the arrow of time:** Always use a temporal holdout or `TimeSeriesSplit` instead of random shuffling; always place `.shift(1)` ahead of every `.rolling()`.
3. **Measure Naive and Seasonal Naive first:** No ML model goes into production before clearly beating the Seasonal Naive baseline across multiple time windows.
4. **Take simple models seriously:** On individual series, ETS/ARIMA and linear models with calendar and lag features are often more accurate, more robust, and better calibrated than deep networks. For tree models, difference strong trends beforehand (*detrending*).
5. **Connection to the rest of the course:** For temporal drift in live operation, see **MLOps & Concept Drift** ([Lecture 06](/en/06-model-evaluation/)); for general sequence models (RNN/LSTM, Transformers, State Space Models), see [Lecture 10](/en/10-sequences-transformers-llms/).

---

## References and Further Reading

### References

<!-- bibliography -->

### Verified Open-Access Sources for Time Series

- **Rob J. Hyndman & George Athanasopoulos: *Forecasting: Principles and Practice* (3rd edition, completely free online):** The globally recognized textbook on decomposition, baselines, ETS, ARIMA, and temporal cross-validation: [otexts.com/fpp3](https://otexts.com/fpp3/) [@hyndman2021fpp3].
- **scikit-learn User Guide: *Time-related feature engineering & TimeSeriesSplit*:** Practical Python walkthrough of cyclical calendar features and temporal splits: [scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html) [@pedregosa2011sklearn].
