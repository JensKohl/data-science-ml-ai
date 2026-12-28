---
id: "C"
order: 16
act: 5
title: "Zeitreihen & Prognosen"
subtitle: "Time Series Forecasting: Zerlegung, Stationarität, zeitliche Splits & Modellwahl"
leitfrage: "Was unterscheidet zeitabhängige Daten von klassischen Tabellen, warum scheitern zufällige Train/Test-Splits, und wann schlagen einfache Baselines komplexe Modelle?"
duration: "Referenz (~10 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Stromverbrauch pro Stunde, wöchentliche Supermarkt-Nachfrage, tägliche Notaufnahme-Zahlen, Website-Traffic oder Lieferketten-Bestände: In unzähligen Praxisproblemen sind Beobachtungen keine unabhängigen Tabellenzeilen, sondern **geordnete Messungen entlang der Zeit** $y_1, y_2, \dots, y_N$. Sie bilden einen wichtigen Spezialfall sequentieller Daten aus [Vorlesung 10](/10-sequenzen-transformer-llm/), wobei das Symbol $t$ im gesamten Kurs einheitlich den Schritt bei Sequenzen und Zeitreihen bezeichnet.

Wer eine Zeitreihe blind wie eine normale Tabelle aus [Vorlesung 04](/04-ueberwachtes-lernen-regression/) oder [05](/05-ueberwachtes-lernen-klassifikation/) behandelt, tappt fast garantiert in zwei gravierende Fallen: **zeitliches Data Leakage** durch zufälliges Mischen beim Split und **blinde Extrapolation** bei Baummodellen. Dieses kompakte Referenzkapitel (~10 Minuten Lesedauer) faßt die wichtigsten Grundlagen und Praxisregeln zusammen [@hyndman2021fpp3].

---

## 1. Anatomie einer Zeitreihe: Zerlegung & Stationarität

Vor jedem Modell lohnt es sich, eine Zeitreihe $y_t$ visuell in drei (bzw. vier) Komponenten zu zerlegen (**klassische Zerlegung** oder **STL-Zerlegung**, *Seasonal and Trend decomposition using Loess*, Hyndman & Athanasopoulos [@hyndman2021fpp3]):

1. **Trend ($T_t$):** Langfristige Aufwärts- oder Abwärtsbewegung (z. B. wachsender Strombedarf über mehrere Jahre).
2. **Saisonalität ($S_t$):** Regelmäßig wiederkehrende Muster mit **fester Periode** $m$ (z. B. $m = 7$ Tage für Wochenenden im Einzelhandel, $m = 12$ Monate für Heizölverbrauch, $m = 24$ Stunden für Tagesprofile). Oft überlagern sich mehrere Saisonalitäten gleichzeitig (Tag, Woche, Jahr).
3. **Zyklus & Rest / Rauschen ($R_t$):** Nicht streng periodische Schwankungen (z. B. Konjunktur) sowie kurzfristiges, oft zeitlich korreliertes Rauschen (*Autokorrelation*: Ist es heute ungewöhnlich heiß, ist es morgen meist ebenfalls warm).

Je nachdem, ob die saisonale Amplitude konstant bleibt oder mit dem Niveau mitwächst, unterscheidet man eine **additive** ($y_t = T_t + S_t + R_t$) von einer **multiplikativen** Zerlegung ($y_t = T_t \cdot S_t \cdot R_t$, nach Logarithmierung wieder additiv, vorausgesetzt $y_t > 0$).

### Stationarität: Warum klassische Verfahren Differenzen bilden

Eine Zeitreihe heißt **(schwach) stationär**, wenn Mittelwert, Varianz und zeitliche Abhängigkeitsstruktur (*Autokovarianz*) über die Zeit hinweg konstant bleiben, also weder Trend noch wechselnde Streuung vorliegen. Viele klassische statistische Modelle (insbesondere **ARMA**, *AutoRegressive Moving Average*, sowie **ARIMA**, *AutoRegressive Integrated Moving Average*) setzen Stationarität voraus. Eine einfache **Differenzierung** $\Delta y_t = y_t - y_{t-1}$ entfernt lineare Trends; eine **saisonale Differenzierung** $\Delta_m y_t = y_t - y_{t-m}$ entfernt stabile Saisonalität.

---

## 2. Eiserne Regel: `TimeSeriesSplit` & Schutz vor Zeit-Leakage

In [Vorlesung 06](/06-modell-evaluation/) haben Sie das reale Finanzkrisen-Beispiel im *UCI Bank Marketing*-Datensatz gesehen: Im zufälligen Split erreichte das Modell ROC-AUC = 0,812, doch sobald streng auf die Zukunft (2010, nach dem Zinssturz) getestet wurde, fiel die Leistung auf 0,565 ab. Bei Prognosen gilt deshalb ausnahmslos:

> **Zeitpfeil-Regel:** Trainingsdaten liegen **immer strikt vor** den Validierungs- und Testdaten ($t_{\text{Train}} < t_{\text{Val}} < t_{\text{Test}}$). Zufälliges Mischen (`train_test_split(..., shuffle=True)`) zerstört die zeitliche Ordnung und erzeugt massives **Zeit-Leakage**, weil das Modell aus dem Nachbartag $t + 1$ „zurückblicken“ kann.

Für robuste Evaluation über mehrere Zeiträume hinweg verwenden Sie **Expanding-Window-** (wachsendes Trainingsfenster, in `scikit-learn` als `TimeSeriesSplit`) oder **Rolling-Origin-Splits** (festes gleitendes Fenster, besonders sinnvoll bei starkem *Concept Drift*):

```text
Fold 1: [==== Train ====][ Val ]
Fold 2: [======= Train =======][ Val ]
Fold 3: [========== Train ==========][ Val ]
Final:  [============= Train + Val =============][ Test-Tresor (Zukunft) ]
```

**Drei versteckte Zeit-Leakage-Quellen, auf die Sie zusätzlich achten müssen:**

- **Rollende Fenster ohne `.shift(1)`:** Wer `df["demand"].rolling(7).mean()` ohne vorheriges `.shift(1)` berechnet, schließt den gesuchten Zielwert $y_t$ selbst in das Merkmal ein! Korrekt ist immer `df["demand"].shift(1).rolling(7).mean()`.
- **Zukunftswissen in Begleitvariablen (*Exogene Features*):** Wetter- oder Preis-Spalten dürfen im Test nur als reale *Vorhersage* bzw. bereits vorab bekannte Kalenderwerte (Feiertag, Wochentag) eingehen, niemals als erst nachträglich gemessener Ist-Wert.
- **Globale Skalierung / Imputation:** Wie immer in [Vorlesung 06](/06-modell-evaluation/) werden Mittelwerte, Standardabweichungen oder Ziel-Encodings streng pro Fold nur auf den Trainingsdaten geschätzt.

---

## 3. Pflicht-Baselines & Modellfamilien im Vergleich

Bevor Sie ein komplexes Modell trainieren, schlagen Sie **zwei triviale, aber überraschend starke Prognose-Baselines** [@hyndman2021fpp3]:

1. **Naïve Baseline:** Der heutige Wert wird als letzter bekannter Wert fortgeschrieben ($\hat{y}_t = y_{t-1}$). Bei vielen Aktienkursen (*Random Walk*, vgl. [Vorlesung 04](/04-ueberwachtes-lernen-regression/)) ist diese Null-Aufwand-Baseline langfristig kaum schlagbar.
2. **Seasonal Naïve Baseline:** Der Wert am kommenden Montag entspricht dem Wert am letzten Montag ($\hat{y}_t = y_{t-m}$).

Erst danach lohnt sich die Wahl zwischen drei großen Modellwelten:

| Modellfamilie | Kernidee | Stärken | Typische Grenzen |
|---|---|---|---|
| **Klassisch statistisch: ETS & ARIMA** [@box1970timeseries; @hyndman2021fpp3] | *Exponential Smoothing* (ETS: Error, Trend, Seasonality) bzw. $\text{ARIMA}(p, d, q)$ ($p$ autoregressive Lags, $d$-fache Differenzierung, $q$ vergangene Prognosefehler) | Sehr stark auf einzelnen, kurzen Zeitreihen; saubere analytische Trend-Extrapolation & Unsicherheitsintervalle | Schwer mit dutzenden externen Merkmalen (Rabatte, Wetter, Feiertage) oder Tausenden verknüpften Reihen kombinierbar |
| **Tabellarisches ML mit Lag-Features (Ridge, LightGBM, XGBoost, Histogram-based Gradient Boosting / HGB)** [@makridakis2022m5] | Wandelt die Zeitreihe per `shift(1)`, `shift(7)`, rollenden Mitteln und Kalendermerkmalen in eine überwachte Regressionstabelle um | Gewann den M5-Einzelhandels-Wettbewerb [@makridakis2022m5]; verarbeitet spielend tausende Produkte gleichzeitig (*globale Modelle*) plus Exogene | **Baummodelle können lineare Trends nicht über den gesehenen Wertebereich hinaus extrapolieren!** (Lösung: Trend vorher differenzieren oder lineares Modell kombinieren) |
| **Deep Learning & Time-Series Foundation Models** | Rekurrente Netze (RNN/LSTM), temporale CNNs ([VL&nbsp;08](/08-computer-vision-cnn/)), Transformer-Varianten ([VL&nbsp;10](/10-sequenzen-transformer-llm/)) | Sehr lange, hochfrequente, multimodale Reihen mit großen Datenmengen | Hoher Daten- und Rechenbedarf; auf typischen kleinen Geschäfts-Zeitreihen oft nicht besser als ETS oder Gradient Boosting |

### Reproduzierbares Praxis-Experiment: Zeit-Leakage & Baum-Extrapolationsfalle

Zur Illustration erzeugen wir in Python (`uv`) eine vollständig reproduzierbare dreijährige Tages-Nachfrage-Zeitreihe (1.095 Tage) mit linearem Aufwärtstrend, jährlicher Winterspitze, Wochenend-Absenkung und autoregressivem AR(1)-Rauschen (jeder Tagesfehler hängt zu 65 % vom Vortag ab; Zufalls-Seed 42 via `default_rng(42)`). Gemessen wird mit den Fehlermaßen **MAE** (*Mean Absolute Error*) und **RMSE** (*Root Mean Squared Error*, vgl. [Vorlesung 04](/04-ueberwachtes-lernen-regression/)). Das folgende Skript reproduziert **alle real gemessenen Werte** der Ergebnistabelle darunter:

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

# Reproduzierbare synthetische 3-Jahres-Tagesreihe (zur Illustration)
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

# Strikte Lag- und Kalender-Features (immer mit .shift(1) vor .rolling()!)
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


# 1. FALSCH: Zufälliger 80/20-Split (Zeit-Leakage!)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
    df[feat_cols], df["demand"], test_size=0.20, shuffle=True, random_state=42
)
pred_wrong = make_hgb().fit(Xr_tr, yr_tr).predict(Xr_te)
report("FALSCH Zufalls-Split HGB", yr_te, pred_wrong)

# 2. KORREKT: Zeitlicher 80/20-Holdout (letzte 20 % als strikte Zukunft)
split_idx = int(len(df) * 0.80)
X_train, X_test = df[feat_cols].iloc[:split_idx], df[feat_cols].iloc[split_idx:]
y_train, y_test = df["demand"].iloc[:split_idx], df["demand"].iloc[split_idx:]
report("Holdout Naive", y_test, X_test["lag_1"])
report("Holdout Seasonal Naive", y_test, X_test["lag_7"])
for name, model in [("Holdout Ridge", make_ridge()), ("Holdout HGB", make_hgb())]:
    report(name, y_test, model.fit(X_train, y_train).predict(X_test))

# 3. 5-Fold TimeSeriesSplit über wachsende Zeitfenster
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

| Auswertung & Modell | MAE | RMSE | Was wir daraus lernen |
|---|---:|---:|---|
| **FALSCH: Zufälliger 80/20-Split (`HistGradientBoosting`)** | **3,61** | **4,61** | **Illusion durch Zeit-Leakage!** Täuscht 15,6&nbsp;% niedrigeren Fehler vor als im zeitlichen Holdout (4,28), weil Nachbartage aus der Zukunft im Training liegen. |
| Zeitlicher Holdout: **Naïve** ($\hat{y}_t = y_{t-1}$) | 7,39 | 10,26 | Scheitert an starken Wochenend-Sprüngen. |
| Zeitlicher Holdout: **Seasonal Naïve** ($\hat{y}_t = y_{t-7}$) | 6,41 | 8,18 | Erfaßt die Wochensaisonalität mit 0 Trainingsaufwand. |
| Zeitlicher Holdout: **Ridge** (Lag + Kalender, inkl. `is_weekend` & `OneHotEncoder`) | **3,13** | **4,04** | **Klarer Sieger!** Erfaßt die Wochenend-Stufe sauber und extrapoliert den linearen Aufwärtstrend exakt in die Zukunft. |
| Zeitlicher Holdout: **HistGradientBoosting** (Lag + Kalender) | 4,28 | 5,47 | Bleibt hinter Ridge zurück, weil Bäume den steigenden Trend am oberen Rand deckeln. |
| **5-Fold `TimeSeriesSplit` (Ø über alle 5&nbsp;Zukunfts-Folds):** | | | |
| Seasonal Naïve (5-Fold `TimeSeriesSplit`) | 6,22 | 7,77 | Robuste Vergleichsmarke über frühe wie späte Perioden. |
| **Ridge (Lag + Kalender, 5-Fold `TimeSeriesSplit`)** | **3,62** | **4,51** | **Deutlicher Sieger über wachsende Zeitfenster**, weil frühe Folds den künftigen Trend linear fortschreiben können! |
| HistGradientBoosting (Lag + Kalender, 5-Fold `TimeSeriesSplit`) | 5,29 | 6,63 | Bäume können im frühen Fold nicht über das bisher gesehene Maximum hinaus extrapolieren (*Trend-Deckelung*). |

:::vertiefung{title="Mehrstufige Prognosen (Horizont h > 1) & Prognose-Metriken"}
In dem Beispiel oben haben wir genau **einen Tag voraus** ($h = 1$) geschätzt. Für längere Horizonte (z. B. $h = 14$ Tage) existieren zwei Strategien:

1. **Rekursive Prognose:** Ein $1$-Schritt-Modell sagt $\hat{y}_{t+1}$ voraus und füttert diese Vorhersage als `lag_1` für $\hat{y}_{t+2}$ zurück (Fehler schaukeln sich über lange Horizonte auf).
2. **Direkte Prognose:** Für jeden Horizont $h \in \{1, \dots, H\}$ trainieren Sie ein eigenes Modell auf Zielvariable $y_{t+h}$, das ausschließlich Lags bis Zeitpunkt $t$ nutzt (rollende Fenster benötigen dann entsprechend `.shift(h)` statt `.shift(1)`).

**Metrik-Hinweis:** Vermeiden Sie **MAPE** (*Mean Absolute Percentage Error*), sobald die Zielreihe Nullwerte enthält (Division durch Null) oder stark schwankt (asymmetrische Strafe). Bevorzugen Sie **MAE**, **RMSE** oder **MASE** (*Mean Absolute Scaled Error*, normiert auf die Seasonal-Naïve-Baseline; Werte $< 1{,}0$ bedeuten besser als Seasonal Naïve [@hyndman2021fpp3]).
:::

---

## Praxis-Checkliste für Zeitreihen-Projekte

1. **Zuerst plotten und zerlegen:** Trend, Saisonalität, Feiertage, Strukturbrüche (z. B. Pandemie oder Finanzkrise wie in [Vorlesung 06](/06-modell-evaluation/)) und Ausreißer sichtbar machen.
2. **Zeitpfeil niemals brechen:** Immer zeitlichen Holdout oder `TimeSeriesSplit` statt zufälligem Mischen; vor jedem `.rolling()` zwingend `.shift(1)`.
3. **Naïve und Seasonal Naïve zuerst messen:** Kein ML-Modell geht in Produktion, bevor es die saisonal-naive Baseline über mehrere Zeitfenster klar schlägt.
4. **Einfache Modelle ernst nehmen:** Auf einzelnen Reihen sind ETS/ARIMA und lineare Modelle mit Kalender- und Lag-Features häufig genauer, robuster und besser kalibriert als tiefe Netze. Bei Baummodellen starke Trends vorher differenzieren (*Detrending*).
5. **Verbindung zum Rest des Kurses:** Für zeitlichen Drift im laufenden Betrieb siehe **MLOps & Concept Drift** ([Vorlesung 06](/06-modell-evaluation/)); für allgemeine Sequenzmodelle (RNN/LSTM, Transformer, State Space Models) siehe [Vorlesung 10](/10-sequenzen-transformer-llm/).

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Geprüfte Open-Access-Quellen für Zeitreihen

- **Rob J. Hyndman & George Athanasopoulos: *Forecasting: Principles and Practice* (3. Auflage, komplett frei online):** Das weltweit anerkannte Lehrbuch zu Zerlegung, Baselines, ETS, ARIMA und zeitlicher Kreuzvalidierung: [otexts.com/fpp3](https://otexts.com/fpp3/) [@hyndman2021fpp3].
- **scikit-learn User Guide: *Time-related feature engineering & TimeSeriesSplit*:** Praxisnahes Python-Beispiel zu zyklischen Kalendermerkmalen und zeitlichen Splits: [scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html) [@pedregosa2011sklearn].
