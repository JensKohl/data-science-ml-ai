---
id: "E1"
order: 18
act: 5
title: "Fallbeispiel E1: Klassisches ML End-to-End (Titanic)"
subtitle: "Von der Target-Leakage-Diagnose über lecksichere Pipelines bis zu Fehleranalyse & XAI"
leitfrage: "Wie führen Sie ein klassisches tabellarisches ML-Projekt Schritt für Schritt sauber, reproduzierbar und lecksicher von den Rohdaten bis zur Fehleranalyse durch?"
duration: "Fallstudie (~15 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Die Vorlesungen [02](/02-grundlagen-data-science/) bis [06](/06-modell-evaluation/) und [09](/09-explainable-ai-fairness/) vertiefen jedes einzelne Werkzeug (EDA, Feature Engineering, Baseline, Baum-Ensembles, Evaluation, Data Leakage und XAI) an jeweils eigenen Datensätzen. Dieser Anhang führt den **gesamten klassischen ML-Workflow aus einem Guß** an einem kompakten, weltbekannten historischen Datensatz zusammen: der vollständigen Passagierliste der **RMS Titanic** (1.309 Passagiere ohne Besatzung, 14 Spalten; Dawson [@dawson1995titanic]).

Warum lohnt sich dieses klassische Fallbeispiel trotz seiner Bekanntheit? Weil auf genau diesen 1.309 Zeilen **vier zentrale Lektionen des gesamten Kurses** auf kleinstem Raum zusammenkommen:

1. **Verstecktes Target Leakage erkennen (`boat` & `body`):** Im vollständigen `titanic3`-Datensatz liegen gleich zwei Post-hoc-Spalten; allein die Rettungsboot-Spalte `boat` genügt bereits, um eine völlig wertlose 96,6-%-Scheingenauigkeit zu erzeugen.
2. **Domänen-Feature-Engineering ohne Cross-Row-Leakage:** Die soziale Anrede (`title`) aus `name` trennt Jungen (`Master`) sauber von erwachsenen Männern (`Mr`).
3. **Rudins Prinzip auf kleinen Tabellen [@rudin2019stop]:** Eine schlanke, voll interpretierbare Logistische Regression erreicht bereits fast die komplette Güte komplexer Baum-Ensembles.
4. **Subgruppen-Fehleranalyse & XAI:** Hinter einer globalen Accuracy von 85,1 % verbergen sich drastisch ungleiche Fehlerquoten zwischen den Passagiergruppen.

> **Reproduzierbares `uv`- & Colab-Notebook:** Alle Schritte und Meßzahlen dieses Kapitels stammen aus dem direkt ausführbaren Begleit-Notebook ([Übung `.ipynb`](/notebooks/exercises/e1_titanic_end_to_end.ipynb) · [Übung in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/e1_titanic_end_to_end.ipynb) · [Musterlösung `.ipynb`](/notebooks/solutions/e1_titanic_end_to_end_loesung.ipynb) · [Lösung in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/e1_titanic_end_to_end_loesung.ipynb); Datensatz lokal in `datasets/titanic3.csv`).
> **Quellen- & Lizenzhinweis:** Historische Passagierdaten (*Encyclopedia Titanica* / Vanderbilt Biostatistics `titanic3.csv`, dokumentiert bei Dawson [@dawson1995titanic]; historische Fakten gemeinfrei, öffentlicher Lehrdatensatz). Notebook-Code unter `GPL-3.0-or-later`.

---

## 1. Fragestellung, Rohdaten & die Target-Leakage-Falle

**Fragestellung:** Wie gut läßt sich aus Informationen, die **vor dem Auslaufen** der *RMS Titanic* bekannt waren (Passagierklasse, Geschlecht, Alter, Familienanhang, Ticketpreis, Einschiffungshafen, Kabinenbuchung), das Überleben eines Passagiers (`survived ∈ {0, 1}`) vorhersagen, und welche Faktoren erklären die verbleibenden Fehler?

Ein erster Blick (`df.shape`, `df.isna().sum()`) auf `datasets/titanic3.csv` zeigt:
- **1.309 Passagiere**, davon **500 Überlebende (38,2 %)** und **809 Verstorbene (61,8 %)**.
- **Fehlende Werte:** `cabin` (1.014 fehlend, überwiegend 2./3. Klasse), `home.dest` (564), `age` (263), `embarked` (2), `fare` (1).
- **Kritische Post-hoc-Spalten:** `boat` (823 fehlend = Rettungsboot-Nummer) und `body` (1.188 fehlend = Identifikationsnummer einer geborgenen Leiche).

Abbildung 1 zeigt bereits vor dem ersten Modell die beiden prägendsten Zusammenhänge nach Geschlecht, Passagierklasse und Alter:

![Explorative Datenanalyse des Titanic-Datensatzes: Überlebensrate nach Geschlecht und Passagierklasse sowie Altersverteilung](/figures/anhang-e1-titanic-eda.png)

*Abbildung 1: Explorative Datenanalyse auf `datasets/titanic3.csv` (1.309 Passagiere). Links: Überlebensrate nach Geschlecht und Passagierklasse samt Fallzahlen (Frauen 1. Klasse: 96,5 % vs. Männer 2./3. Klasse: ~15 %). Rechts: Altersverteilung Überlebender und Verstorbener mit überproportionaler Rettung junger Kinder. Eigene Darstellung nach Dawson [@dawson1995titanic].*

**Real ausgeführtes Leakage-Experiment:** Läßt man `has_boat = df["boat"].notna()` versehentlich als Merkmal im Modell, springt selbst eine simple Logistische Regression auf **96,6 % Test-Accuracy** und **ROC-AUC = 0,988**! Fachlich ist dieses Modell völlig wertlos: Wer eine Rettungsboot-Nummer besitzt, hat fast sicher überlebt; die Spalte entsteht erst *nach* dem Ereignis (**Target Leakage**, vgl. [Vorlesung 06](/06-modell-evaluation/) [@kaufman2012leakage; @kapoor2023leakage]). Deshalb werden `boat` und `body` sofort entfernt, ebenso freie Identifikatoren (`ticket`, `home.dest`).

---

## 2. Zeilenbasiertes Feature Engineering & lecksichere `Pipeline`

Vor dem Split dürfen ausschließlich **rein zeilenbasierte** Transformationen stattfinden, die keine Statistik über andere Passagiere hinweg berechnen:

1. **`title` aus `name`:** Regulärer Ausdruck extrahiert die Anrede (`Mr`, `Miss`, `Mrs`, `Master`; französische/seltene Varianten normiert auf `Miss`/`Mrs` bzw. `Rare`).
2. **`family_size = sibsp + parch + 1`** und **`is_alone = (family_size == 1)`:** Bündelt Geschwister/Ehepartner und Eltern/Kinder zu einer klaren Gruppengröße.
3. **`has_cabin = cabin.notna()`:** Statt die zu 77,5 % leere Spalte `cabin` blind zu verwerfen, kodiert das binäre Merkmal, ob überhaupt eine dokumentierte Kabine vorlag (ein starker Wohlstands- und Decks-Indikator).

Anschließend frieren wir einen **stratifizierten 80/20-Split** ein (**1.047 Trainings-** und **262 ungesehene Testpassagiere**, `random_state = 42`). Sämtliche datenabhängigen Schritte (Median-Imputation für `age`/`fare`, Modus-Imputation für `embarked`, `StandardScaler` für das lineare Modell, `OneHotEncoder(handle_unknown="ignore")`) laufen strikt innerhalb einer `scikit-learn`-`Pipeline` mit `ColumnTransformer` [@pedregosa2011sklearn]:

```python
pre_linear = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]),
        num_cols,
    ),
    (
        "cat",
        Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]),
        cat_cols,
    ),
])
```

So schätzt jeder der fünf Folds der Kreuzvalidierung seine Imputations-Mediane und Skalierungsparameter ausschließlich auf seinen eigenen Trainingsdaten.

---

## 3. Systematischer Modellvergleich (Baseline bis Gradient Boosting)

Alle vier Modellstufen werden zuerst per **5-Fold Stratified Cross-Validation (CV)** auf den 1.047 Trainingspassagieren verglichen und erst danach auf dem bislang unangetasteten **Testtresor (262 Passagiere)** geprüft (Schwelle $\tau = 0{,}50$):

| Modellstufe | 5-Fold CV ROC-AUC | Test-Accuracy | Test-ROC-AUC | Test-PR-AUC | Test-F1 | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline (`DummyClassifier`)** | 0,500&nbsp;±&nbsp;0,000 | 61,8&nbsp;% | 0,500 | 0,382 | 0,000 | 0,382 |
| **1. Logistische Regression (Glass-Box)** | 0,848&nbsp;±&nbsp;0,008 | 84,4&nbsp;% | 0,883 | 0,847 | 0,794 | 0,125 |
| **2. Random Forest (`max_depth=7`)** | **0,852&nbsp;±&nbsp;0,013** | **85,1&nbsp;%** | **0,894** | **0,872** | **0,800** | **0,119** |
| **3. Gradient Boosting (HistGradientBoosting)** | 0,847&nbsp;±&nbsp;0,009 | 81,7&nbsp;% | **0,894** | 0,845 | 0,750 | 0,123 |

**Drei zentrale Erkenntnisse aus diesen realen Meßwerten:**

1. **Ohne Baseline keine Einordnung:** Schon ein triviales Modell, das immer „nicht überlebt“ vorhersagt, erreicht 61,8 % Accuracy (bei F1 = 0,000).
2. **Auf kleinen Tabellen schlägt Regularisierung blinde Komplexität:** Der tiefenbegrenzte **Random Forest** (`n_estimators=300, max_depth=7, min_samples_leaf=4`) erzielt den besten 5-Fold-CV-Score (0,852), die höchste Test-Accuracy (85,1 %), die beste PR-AUC (0,872) und den niedrigsten Brier Score (0,119, also bestkalibrierte Wahrscheinlichkeiten).
3. **Glass-Box fast gleichauf:** Die vollständig interpretierbare **Logistische Regression** liegt mit 84,4 % Accuracy und 0,883 ROC-AUC nur 0,7 Prozentpunkte hinter dem Random Forest. Genau für solche Fälle empfiehlt Cynthia Rudin [@rudin2019stop] (vgl. [Vorlesung 09](/09-explainable-ai-fairness/)), den minimalen Gütegewinn kritisch gegen volle Nachvollziehbarkeit abzuwägen.

---

## 4. Fehleranalyse nach Untergruppen & XAI-Check

Eine globale Accuracy von 85,1 % (Konfusionsmatrix des Random Forest auf den 262 Testpassagieren: **TN = 145**, **FP = 17**, **FN = 22**, **TP = 78**, insgesamt 39 Fehler) verrät noch nicht, *wo* das Modell irrt. Die Aufschlüsselung nach **`sex × pclass`** offenbart ein bemerkenswert klares Muster:

| Untergruppe (`sex × pclass`) | Testfälle $n$ | Reale Überlebensquote | Fehlerquote (Random Forest) | Falsch-Positiv (FP) | Falsch-Negativ (FN) |
|---|---:|---:|---:|---:|---:|
| Frauen, 1. Klasse | 34 | 94,1&nbsp;% | 5,9&nbsp;% | 2 | 0 |
| Frauen, 2. Klasse | 22 | 100,0&nbsp;% | **0,0&nbsp;%** | 0 | 0 |
| **Frauen, 3. Klasse** | **38** | **44,7&nbsp;%** | **31,6&nbsp;%** | **12** | 0 |
| **Männer, 1. Klasse** | **40** | **35,0&nbsp;%** | **32,5&nbsp;%** | 1 | **12** |
| Männer, 2. Klasse | 35 | 11,4&nbsp;% | 2,9&nbsp;% | 0 | 1 |
| Männer, 3. Klasse | 93 | 11,8&nbsp;% | 11,8&nbsp;% | 2 | 9 |

**Interpretation:** Allein **25 der 39 Gesamtfehler (64,1 %)** fallen auf zwei sozialhistorisch uneindeutige Gruppen: **Frauen in der 3. Klasse** (12 Fehler: Das Modell prognostiziert durchweg Rettung, doch der räumliche Zugang zum Bootsdeck war stark erschwert, so daß 12 fälschlich als Überlebende eingestuft werden) und **Männer in der 1. Klasse** (13 Fehler = 12 FN + 1 FP: Das Modell sagt fast allen Männern Tod voraus, übersieht 12 gerettete Erstklasse-Männer und stuft 1 verstorbenen Erstklasse-Mann fälschlich als gerettet ein). Alle übrigen Untergruppen liegen zwischen 0 % und 11,8 % Fehlerquote. Hier stößt die **Grenze des irreduziblen Fehlers** (*Bayes Error*, [Vorlesung 06](/06-modell-evaluation/)) der verfügbaren Spalten durch: Ohne Angaben zu exakter Kabinenlage, Sprachbarrieren oder individueller Reaktionszeit in der Unglücksnacht läßt sich dieser Restzufall nicht weiter komprimieren.

### XAI-Check: Permutation Importance & Log-Odds-Koeffizienten

Um den Random Forest und die Logistische Regression fachlich gegenzuprüfen ([Vorlesung 09](/09-explainable-ai-fairness/)), messen wir die **Permutation Importance** auf den 262 ungesehenen Testpassagieren (`n_repeats = 30`, Metrik ROC-AUC [@breiman2001randomforest; @molnar2025iml]):

- **Top-Treiber im Random Forest ($\Delta\text{ROC-AUC}$):** `sex` (+0,1279), `title` (+0,0331), `pclass` (+0,0262), `has_cabin` (+0,0137), `fare` (+0,0136). Dagegen liefern `parch` (−0,0009) und `embarked` (−0,0019) nach Aufnahme von `family_size` und `pclass` praktisch keinen Zusatznutzen.
- **Plausibilitäts-Check in der Logistischen Regression:** Die beiden extremsten Log-Odds-Koeffizienten bestätigen exakt den Wert unseres Feature Engineerings: **`title_Master` = +1,101** (Jungen mit Kindertitel wurden überproportional gerettet) gegenüber **`title_Mr` = −0,995** (erwachsene Männer) und **`sex_female` = +0,783** gegenüber **`sex_male` = −0,765** (da `OneHotEncoder` ohne `drop="first"` verwendet wird, verteilt die $L_2$-Regularisierung der Logistischen Regression das Geschlechtsgewicht symmetrisch auf beide Indikator-Spalten). Ohne `title` hätte das lineare Modell Jungen nicht sauber von erwachsenen Männern trennen können.

> **Erweiterungen im Begleit-Notebook (Querverbindungen zu VL 05, 06 & 09):** Das ausführbare Übungs- und Lösungs-Notebook vertieft diesen Kern-Workflow um sechs weitere Bausteine: (1) den **2-Panel-EDA-Plot**, (2) einen voll interpretierbaren **Einzelbaum (`DecisionTreeClassifier(max_depth=3, min_samples_leaf=10)` + `plot_tree`)** samt lecksicherer **`GridSearchCV`**, (3) **ROC-Kurven**, `brier_score_loss` und einen **Schwellenwert-Vergleich** ($\tau \in \{0{,}30;\; 0{,}50;\; 0{,}70\}$), (4) den direkten Nachweis des **Kardinalitäts-Bias** (*Mean Decrease in Impurity*, MDI: `feature_importances_` vs. `permutation_importance`), (5) einen **Subgruppen-Fairness-Check** (Richtig-/Falsch-Positiv-Rate, TPR/FPR, nach `sex` und `pclass`) sowie (6) die **„Kate, Leo & Billy“-Überlebensprognose** (Rose: 93,9 %, Jack: 14,6 %, Cal: 32,7 % im Random Forest) inklusive **`TreeSHAP`-Waterfall-Plots** für Jack und Rose.

---

## Übertragbare 6-Schritte-Checkliste für eigene Tabellenprojekte

1. **Zielvariable & Zeitpunkt klären:** Welche Spalten sind erst *nach* der Entscheidung bekannt? (Strikter Target-Leakage-Filter wie bei `boat`/`body`.)
2. **Split einfrieren vor jeder Statistik:** Stratifiziert bei Klassifikation (`stratify=y`), zeitlich bei Zeitreihen ([Anhang C](/anhang-c-zeitreihen/)), gruppiert bei wiederholten Personen/Patienten (`GroupKFold`, [Vorlesung 06](/06-modell-evaluation/)).
3. **Lecksichere `Pipeline` bauen:** Imputation, Skalierung und Encoding gehören ausnahmslos in `ColumnTransformer` + `Pipeline`.
4. **Baselines zuerst:** `DummyClassifier` → interpretierbare lineare/logistische Referenz → Random Forest / Gradient Boosting.
5. **Subgruppen-Fehleranalyse statt nur Gesamtnote:** Wo konzentrieren sich FP und FN, und sind die Fehler durch fehlende Daten (Bayes Error) oder fehlende Features bedingt?
6. **XAI-Gegenprobe:** Stimmen Permutation Importance und Glass-Box-Gewichte mit dem Fachwissen überein, oder hat das Modell einen Shortcut gelernt?

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Direkt nutzbare Kurs-Dateien

- **Übungs-Notebook (`uv` / Colab):** [e1_titanic_end_to_end.ipynb](/notebooks/exercises/e1_titanic_end_to_end.ipynb) ([Direkt in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/e1_titanic_end_to_end.ipynb))
- **Vollständige Musterlösung (`uv` / Colab):** [e1_titanic_end_to_end_loesung.ipynb](/notebooks/solutions/e1_titanic_end_to_end_loesung.ipynb) ([Lösung in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/e1_titanic_end_to_end_loesung.ipynb))
- **Weiterführendes `autoresearch`-Projekt auf Tabellen:** `examples/tabular_autoresearch/` (UCI Default of Credit Card Clients mit asymmetrischen Fehlerkosten FN = 5 × FP und `Hidden Test Vault`, vgl. [Vorlesung 12](/12-agentic-ai/) und [Anhang E2](/anhang-e2-productionalizing-agents/)).
