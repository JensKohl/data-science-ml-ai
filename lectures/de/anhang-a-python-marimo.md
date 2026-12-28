---
id: "A"
order: 14
act: 5
title: "Übersicht: Programmier- und Entwicklungsumgebung"
subtitle: "Python, uv, Google Colab, Jupyter & Marimo für den schnellen Praxis-Einstieg"
leitfrage: "Wie lesen, starten und reproduzieren Sie Python-Code, Google-Colab-Notebooks und interaktive Marimo-Labore sicher in diesem Kurs?"
duration: "Referenz (~15–20 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Für diesen Kurs benötigen Sie **keine Programmier-Vorkenntnisse**. Gleichzeitig hilft ein grundlegendes Leseverständnis von Python enorm, weil jede Vorlesung kurze Code-Beispiele, interaktive Browser-Labore und ausführbare Übungs-Notebooks mitbringt. Dieser Anhang dient als kompakter Schnellstart (~15 bis 20 Minuten Lesedauer) und als Nachschlagewerk über alle vier Kursteile hinweg (**Teil I** bis **Teil IV**):

- **Abschnitt 1 (Einstieg ohne Vorkenntnisse):** Die vier Arbeitsumgebungen im Kurs (Browser-Labore, Google Colab, Jupyter lokal und Marimo) sowie reproduzierbare Python-Umgebungen mit **`uv`**.
- **Abschnitt 2 (Python in 5 Minuten lesen):** Variablen, Listen, Dictionaries, Schleifen, Funktionen und *List Comprehensions* so knapp, daß Sie jedes Code-Snippet im Buch direkt verstehen.
- **Abschnitt 3 (Der Data-Science- & ML-Stack):** Die fünf Kernbibliotheken **NumPy**, **pandas**, **Matplotlib**, **scikit-learn** und **PyTorch** (mit kursweit einheitlicher 3-stufiger Gerätewahl `cuda → mps → cpu`).
- **Abschnitt 4 (Vertiefung & geprüfte Open-Access-Kurse):** Reproduzierbarkeit, typische Anfängerfallen und frei zugängliche Standardwerke.

---

## 1. Ihre vier Arbeitsumgebungen: Browser, Colab, Jupyter & Marimo

Sie müssen nicht sofort alles lokal installieren. Wählen Sie einfach den Weg, der zu Ihrer aktuellen Aufgabe paßt:

| Umgebung | Wann nutzen? | Installation nötig? | Kurs-Dateien |
|---|---|---|---|
| **Marimo im Webbook (WebAssembly, WASM)** | Konzept-Slider, Visualisierungen, interaktive Labore direkt im Kapitel | **Nein** (läuft direkt im Browser) | Alle eingebetteten Labore (VL&nbsp;01–13) |
| **Google Colab** | Übungs- und Lösungs-Notebooks (`.ipynb`), auch mit kostenlosem Cloud-Grafikprozessor (GPU) | **Nein** (nur Google-Konto im Browser) | `notebooks/exercises/*.ipynb` & `notebooks/solutions/*.ipynb` (VL&nbsp;02–13 & E1) |
| **Lokal mit `uv` + Jupyter** | Eigene Experimente, Datenschutz (lokale Daten), Projektarbeit, Agenten | Einmalig `uv` installieren (~2&nbsp;Min.) | Gesamt-Repository, `examples/` |
| **Lokal mit `uv run marimo`** | Interaktive reaktive Python-Notebooks ohne versteckten Zellzustand | Einmalig `uv` installieren | `notebooks/marimo/*.py` |

### Warum dieser Kurs `uv` statt roher Einzelinstallationen nutzt

Ein klassisches Ärgernis bei Python-Projekten lautet *„Auf meinem Laptop lief es gestern noch“*: Unterschiedliche Python-Versionen und Bibliothekskonflikte zerstören reproduzierbare Ergebnisse. Der moderne Paket- und Projektmanager **`uv`** (entwickelt von Astral, geschrieben in Rust) löst dieses Problem in Sekunden:

1. **`pyproject.toml`** beschreibt, welche Python-Version und Bibliotheken ein Projekt braucht.
2. **`uv.lock`** friert die exakten getesteten Versionen aller Abhängigkeiten ein.
3. **`uv sync`** erstellt automatisch eine isolierte virtuelle Umgebung (`.venv`) exakt nach dieser Sperrdatei, ohne Ihr Betriebssystem zu verschmutzen.
4. **`uv run ...`** führt Skripte oder Notebooks direkt in dieser Umgebung aus.

**Einmalige Einrichtung lokal (Terminal öffnen):**

<div class="os-tabs" style="margin:0.8rem 0 1rem;border:1px solid #cbd5e1;border-radius:10px;overflow:hidden;background:#0f172a;">
  <div style="display:flex;gap:4px;padding:6px 8px;background:#1e293b;border-bottom:1px solid #334155;">
    <button type="button" onclick="var p=this.closest('.os-tabs');p.querySelector('[data-os=unix]').style.display='block';p.querySelector('[data-os=win]').style.display='none';this.style.background='#0f5c6e';this.style.color='#fff';this.nextElementSibling.style.background='transparent';this.nextElementSibling.style.color='#cbd5e1';" style="border:none;border-radius:6px;padding:5px 12px;font-size:0.82rem;font-weight:700;cursor:pointer;background:#0f5c6e;color:#fff;">macOS / Linux (zsh / bash)</button>
    <button type="button" onclick="var p=this.closest('.os-tabs');p.querySelector('[data-os=unix]').style.display='none';p.querySelector('[data-os=win]').style.display='block';this.style.background='#0f5c6e';this.style.color='#fff';this.previousElementSibling.style.background='transparent';this.previousElementSibling.style.color='#cbd5e1';" style="border:none;border-radius:6px;padding:5px 12px;font-size:0.82rem;font-weight:700;cursor:pointer;background:transparent;color:#cbd5e1;">Windows (PowerShell)</button>
  </div>
  <pre data-os="unix" style="margin:0;padding:12px 14px;color:#e2e8f0;font-size:0.86rem;line-height:1.5;overflow-x:auto;"><code># uv einmalig installieren (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh
# Alternative auf macOS mit Homebrew:
# brew install uv</code></pre>
  <pre data-os="win" style="display:none;margin:0;padding:12px 14px;color:#e2e8f0;font-size:0.86rem;line-height:1.5;overflow-x:auto;"><code># uv einmalig installieren (Windows PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"</code></pre>
</div>

**Danach im Kurs-Repository starten (identisch auf macOS, Linux und Windows):**

```bash
git clone https://github.com/JensKohl/data-science-ml-ai.git
cd data-science-ml-ai

# 1. Vollständige Kurs-Umgebung reproduzierbar anlegen
uv sync

# 2. Jupyter Lab für alle .ipynb-Notebooks starten
uv run jupyter lab

# 3. Oder ein interaktives Marimo-Labor lokal in derselben Umgebung öffnen
uv run marimo edit notebooks/marimo/06_schwellenwert_gewinnkurve.py

# 4. Eigenständige Beispielprojekte (z. B. wiki_research_agent, tabular_autoresearch)
cd examples/wiki_research_agent
uv run agent.py --mock research "Wie reduzieren ReAct-Agenten Halluzinationen?"
```

*(Hinweis: Für eigenständige Marimo-Dateien mit eingebetteten Abhängigkeiten außerhalb des Kurs-Repositories können Sie auch `uvx marimo edit --sandbox ...` nutzen; innerhalb des geklonten Kurses greift `uv run marimo edit ...` direkt auf alle per `uv sync` installierten Bibliotheken zu.)*

### Jupyter vs. Marimo: Warum Reaktivität Fehler vermeidet

Klassische **Jupyter-Notebooks** (`.ipynb`) speichern Zellen als JSON-Datei und erlauben es, Zellen in beliebiger Reihenfolge auszuführen. Das führt oft zu *verborgenem Zustand* (*Hidden State*): Sie ändern Zelle 2, vergessen Zelle 3 neu auszuführen und erhalten in Zelle 5 scheinbar gute Ergebnisse auf veralteten Variablen. **Marimo** speichert Notebooks dagegen als reine, Git-freundliche `.py`-Dateien und baut einen gerichteten Abhängigkeitsgraphen (DAG) zwischen allen Zellen auf: Ändern Sie eine Variable oder einen Schieberegler, werden alle abhängigen Zellen automatisch und deterministisch neu berechnet. Deshalb nutzen wir **Marimo** für die interaktiven Browser-Labore und **`.ipynb` (Jupyter / Google Colab)** für schrittweise Übungs- und GPU-Notebooks.

---

## 2. Python in fünf Minuten lesen lernen

Die meisten Code-Blöcke in diesem Buch verwenden nur sechs Sprachbausteine. Wenn Sie das folgende kompakte Beispiel verstehen, können Sie fast jedes Snippet in den Vorlesungen 01 bis 13 lesen:

```python
# 1. Variablen & Grundtypen (int, float, str, bool)
threshold = 0.30              # Entscheidungsschwelle tau (Gleitkommazahl)
model_name = "RandomForest"   # Zeichenkette (String)
is_calibrated = True          # Wahrheitswert (Boolean)

# 2. Listen (geordnet, Index startet bei 0!) und Dictionaries (Schlüssel -> Wert)
scores = [0.72, 0.85, 0.19, 0.64]
first_score = scores[0]       # 0.72 (erster Eintrag hat immer Index 0)
costs = {"FP": 8, "FN": 80}   # Nachschlagetabelle für Fehlerkosten

# 3. Funktion definieren (Einrückung mit 4 Leerzeichen legt den Block fest)
def classify(probabilities: list[float], tau: float = 0.50) -> list[int]:
    """Wandelt Wahrscheinlichkeiten oberhalb von tau in Klasse 1 um."""
    return [1 if p >= tau else 0 for p in probabilities]  # List Comprehension

# 4. Aufruf & formatierte Ausgabe (f-String)
preds = classify(scores, tau=threshold)
print(
    f"{model_name} (tau={threshold:.2f}): "
    f"Vorhersagen = {preds}, FN-Kosten = {costs['FN']} EUR"
)
```

Achten Sie auf vier Details, die anfangs am häufigsten verwirren:

1. **Einrückung ersetzt geschweifte Klammern:** Alles, was unter `def`, `if` oder `for` um vier Leerzeichen eingerückt steht, gehört zu diesem Block.
2. **Null-basierte Indizierung:** Das erste Element einer Liste `scores` ist `scores[0]`, das letzte `scores[-1]`. Ein Ausschnitt (*Slice*) `scores[0:2]` enthält die Indizes 0 und 1 (der rechte Rand ist ausgeschlossen).
3. **Schlüsselwort-Argumente:** Aufrufe wie `classify(scores, tau=0.30)` benennen Parameter explizit; das macht ML-Code (etwa `max_depth=5`, `random_state=42`) selbsterklärend.
4. **Typ-Hinweise (`list[float]`, `-> list[int]`):** Sie dokumentieren, welche Daten hinein- und herausgehen, ohne die Ausführung zu verlangsamen.

---

## 3. Die fünf Kernbibliotheken des Kurses

Im gesamten Kurs begegnen Ihnen fünf aufeinander aufbauende Bibliotheken:

### 3.1 NumPy: Vektorisiertes Rechnen auf Arrays

Reine Python-Schleifen über Millionen Zahlen sind langsam. **NumPy** [@harris2020numpy] speichert homogene Zahlenfelder (*Arrays*) zusammenhängend im Arbeitsspeicher und führt mathematische Operationen in kompiliertem C-Code auf einen Schlag aus (*Vektorisierung*):

```python
import numpy as np

# Reproduzierbarer Zufallsgenerator (immer Seed setzen!)
rng = np.random.default_rng(42)
x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.1, 3.9, 6.2, 7.8])

# Vektorisierte Berechnung von Vorhersage und MSE ohne Python-Schleife
w, b = 1.95, 0.10
y_hat = w * x + b
mse = np.mean((y - y_hat) ** 2)
print(f"Form: {x.shape}, Skalarprodukt: {x @ y:.2f}, MSE: {mse:.4f}")
```

Der Operator `@` steht in Python/NumPy/PyTorch für das **Skalarprodukt** bzw. die **Matrixmultiplikation** (siehe [Anhang B](/anhang-b-mathematik/)). Das Attribut `.shape` verrät Ihnen bei fast jedem Formfehler (*Shape Mismatch*) sofort, wie viele Zeilen und Spalten ein Array tatsächlich besitzt.

### 3.2 pandas: Tabellarische Daten (DataFrames)

Sobald Daten verschiedene Spaltentypen enthalten (Zahlen, Kategorien, Zeitstempel, Text), verwenden wir **pandas** [@mckinney2010pandas; @vanderplas2016pdsh]. Eine Tabelle heißt `DataFrame`, eine einzelne Spalte `Series`:

```python
import pandas as pd

# Typische EDA-Routine (wie in Vorlesung 02)
df = pd.read_csv("datasets/titanic3.csv")
print(df.shape)                      # (Zeilen, Spalten)
print(df.isna().sum())               # Fehlende Werte je Spalte
summary = (
    df.groupby(["pclass", "sex"], observed=True)["survived"]
      .agg(["count", "mean"])
      .round(3)
)
print(summary)
```

Merken Sie sich für die Fehlerdiagnose vier Handgriffe: `df.head()` (erste 5 Zeilen), `df.info()` (Datentypen & fehlende Werte), `df.describe()` (Verteilungen & Ausreißer) und `df.loc[zeilen_bedingung, ["spalte_a", "spalte_b"]]` für sauberes Filtern ohne Warnungen.

### 3.3 Matplotlib (und Seaborn): Klare Visualisierungen

Für reproduzierbare Diagramme nutzen wir **Matplotlib** [@hunter2007matplotlib] mit dem objektorientierten Muster `fig, ax = plt.subplots(...)`, weil Achsenbeschriftungen, Titel und mehrere Teilgrafiken damit sauber kontrollierbar bleiben:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.hist(df["age"].dropna(), bins=25, color="#156082", edgecolor="white")
ax.axvline(df["age"].median(), color="#d96b5c", linestyle="--", label="Median")
ax.set_title("Altersverteilung im Datensatz")
ax.set_xlabel("Alter (Jahre)")
ax.set_ylabel("Anzahl Personen")
ax.legend()
fig.tight_layout()
plt.show()
```

### 3.4 scikit-learn: Einheitliche Programmierschnittstelle (API) und lecksichere Pipelines

Die Stärke von **scikit-learn** [@pedregosa2011sklearn] liegt in genau **drei Methoden**, die für fast jedes klassische ML-Verfahren aus [Vorlesung 03](/03-unueberwachtes-lernen/) bis [06](/06-modell-evaluation/) identisch bleiben:

- **`.fit(X_train, y_train)`:** Lernt Parameter (z. B. Skalierungs-Mittelwerte, Gewichte oder Baum-Splits) **ausschließlich** auf den Trainingsdaten.
- **`.transform(X)`:** Wendet gelernte Vorverarbeitung (Skalierung, Imputation, One-Hot-Encoding) konsistent auf Trainings- oder Testdaten an.
- **`.predict(X_test)` / `.predict_proba(X_test)`:** Erzeugt Klassenvorhersagen bzw. geschätzte Klassenwahrscheinlichkeiten für ungesehene Daten.

Indem Sie Vorverarbeitung und Modell in einer **`Pipeline`** mit **`ColumnTransformer`** bündeln, verhindern Sie *Preprocessing Data Leakage* ([Vorlesung 06](/06-modell-evaluation/)) technisch zuverlässig:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Strikter Split VOR jeder Berechnung (stratify erhält Klassenanteile)
X = df[["pclass", "sex", "age", "fare"]]
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 2. Spaltenspezifische Vorverarbeitung in einer Pipeline kapseln
num_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, ["pclass", "age", "fare"]),
    ("cat", cat_pipe, ["sex"]),
])
pipe = Pipeline([("pre", preprocessor), ("clf", LogisticRegression(max_iter=1000))])

# 3. Fit NUR auf X_train; Testdaten durchlaufen exakt dieselbe Transformation
pipe.fit(X_train, y_train)
test_probs = pipe.predict_proba(X_test)[:, 1]
```

### 3.5 PyTorch: Tensoren, Autograd und die 3-stufige Gerätewahl

Ab [Vorlesung 07](/07-neuronale-netze/) arbeiten wir mit **PyTorch** [@paszke2019pytorch]. PyTorch-Tensoren verhalten sich fast wie NumPy-Arrays, können jedoch zusätzlich (a) auf Grafikprozessoren rechnen und (b) über **Autograd** automatisch Ableitungen für Backpropagation berechnen.

In sämtlichen PyTorch-Notebooks (ab [Vorlesung 07](/07-neuronale-netze/)) nutzen wir eine **einheitliche 3-stufige Gerätewahl** (`cuda → mps → cpu`). Derselbe Code läuft damit ohne Anpassung auf NVIDIA-GPUs (Linux, Windows, Google Colab), auf Apple-Silicon-Macs (M-Serie über Metal Performance Shaders `mps`) sowie auf jedem normalen Prozessor (`cpu`):

```python
import torch
import torch.nn as nn

# Verbindliche 3-stufige Hardware-Wahl in allen PyTorch-Notebooks
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    else "cpu"
)
print("Verwendetes Rechengerät:", device)

# Modell und Daten gemeinsam auf dasselbe Gerät legen
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# Der 5-Zeilen-Standard-Trainingsschritt (Vorlesung 07)
x_batch = torch.randn(16, 10, device=device)
y_batch = torch.randint(0, 2, (16,), device=device)

model.train()                # Aktiviert Dropout / BatchNorm-Updates
optimizer.zero_grad()        # 1. Alte Gradienten löschen!
logits = model(x_batch)      # 2. Forward Pass (ohne Softmax vor CrossEntropyLoss!)
loss = criterion(logits, y_batch)  # 3. Verlust berechnen
loss.backward()              # 4. Backpropagation (Gradienten füllen)
optimizer.step()             # 5. Gewichte aktualisieren

# Bei der Evaluation IMMER umschalten und Gradienten abschalten:
model.eval()
with torch.no_grad():
    val_logits = model(x_batch)
```

---

## 4. Vertiefung: Typische Stolpersteine & Reproduzierbarkeit

:::vertiefung{title="Die fünf häufigsten Python- & ML-Fehlerquellen (und ihre Sofort-Diagnose)"}
1. **Zufallszahlen nicht fixiert:** Ohne `random_state=42` (scikit-learn), `np.random.default_rng(42)` (NumPy) oder `torch.manual_seed(42)` ändert sich Ihr Ergebnis bei jedem Lauf. Fixieren Sie Seeds am Anfang jedes Notebooks, aber prüfen Sie wichtige Ergebnisse idealerweise trotzdem über mehrere Seeds (*Seed-Varianz*, vgl. [Vorlesung 13](/13-reinforcement-learning/)).
2. **`SettingWithCopyWarning` in pandas:** Wenn Sie eine Teilmenge `sub = df[df["pclass"] == 1]` weiterbearbeiten, arbeiten Sie möglicherweise auf einer unsicheren Ansicht statt einer Kopie. Nutzen Sie immer explizit `.copy()` (`sub = df[df["pclass"] == 1].copy()`).
3. ***Shape Mismatch* (`(N,)` vs. `(N, 1)`):** `scikit-learn` erwartet Merkmale `X` als 2D-Matrix `(n_samples, n_features)`, die Zielvariable `y` jedoch meist als 1D-Vektor `(n_samples,)`. Doppelte eckige Klammern `df[["age"]]` liefern 2D; einfache Klammern `df["age"]` liefern 1D.
4. **Vergessenes `optimizer.zero_grad()` oder `model.eval()` in PyTorch:** Ohne `zero_grad()` addiert PyTorch Gradienten über alle Batches auf; ohne `model.eval()` bleibt Dropout während der Test-Auswertung aktiv und verfälscht Ihre Metriken.
5. **Doppeltes Softmax vor `nn.CrossEntropyLoss()`:** `CrossEntropyLoss` erwartet rohe Logits und wendet intern numerisch stabiles `log_softmax` an. Ein zusätzliches `nn.Softmax()` am Modellende verschlechtert das Training erheblich.
:::

:::vertiefung{title="Reproduzierbare Projektstruktur für eigene Seminar- und Abschlußarbeiten"}
Wenn Sie nach diesem Kurs ein eigenes Daten- oder ML-Projekt aufsetzen, genügt eine schlanke, klare Ordnerstruktur nach dem Vorbild von `examples/tabular_autoresearch/`:

```text
mein-ml-projekt/
├── pyproject.toml       # Abhängigkeiten & Python-Version (verwaltet via uv)
├── uv.lock              # Exakte Sperrdatei für 100 % Reproduzierbarkeit
├── data/                # Unveränderliche Rohdaten (große Dateien in .gitignore)
├── notebooks/           # Explorative Analysen (.ipynb oder Marimo .py)
├── src/                 # Wiederverwendbare Pipeline-, Trainings- & Eval-Skripte
└── README.md            # Fragestellung, Datenquelle + Lizenz, Startbefehl (uv run ...)
```

Mit `uv init mein-ml-projekt` und `uv add pandas scikit-learn matplotlib` erstellen Sie diese Umgebung in unter zehn Sekunden sauber auf jedem Betriebssystem.
:::

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Geprüfte Open-Access-Kurse & Nachschlagewerke

- **Jake VanderPlas: *Python Data Science Handbook* (Open Access):** Vollständiges Online-Lehrbuch zu NumPy, pandas, Matplotlib und scikit-learn als direkt ausführbare Notebooks: [jakevdp.github.io/PythonDataScienceHandbook](https://jakevdp.github.io/PythonDataScienceHandbook/) [@vanderplas2016pdsh].
- **Offizielle Python-Dokumentation (Tutorial):** Präzises, kostenfreies Einstiegstutorial der Python Software Foundation: [docs.python.org/3/tutorial](https://docs.python.org/3/tutorial/).
- **Astral `uv`-Dokumentation:** Kompakte Referenz für virtuelle Umgebungen, `uv run`, `uv sync` und `uvx`: [docs.astral.sh/uv](https://docs.astral.sh/uv/).
- **Marimo-Dokumentation & Online-Playground:** Reaktive Python-Notebooks direkt im Browser testen: [docs.marimo.io](https://docs.marimo.io/).
- **scikit-learn User Guide:** Hervorragend geschriebene Theorie- und Praxis-Anleitungen zu Pipelines, Metriken und Modellen: [scikit-learn.org/stable/user_guide.html](https://scikit-learn.org/stable/user_guide.html) [@pedregosa2011sklearn].
- **PyTorch Beginner Tutorials:** Schritt-für-Schritt-Einführung in Tensoren, `DataLoader`, Autograd und `nn.Module`: [pytorch.org/tutorials/beginner/basics/intro.html](https://pytorch.org/tutorials/beginner/basics/intro.html) [@paszke2019pytorch].
