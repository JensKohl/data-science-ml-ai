# Forschungs-Spezifikation (`program.md`): Tabular AutoResearch

> **Vorbild:** Andrej Karpathys 3-Dateien-`autoresearch`-Architektur (Vorlesung 12, Abschnitt 7), übertragen auf klassisches tabellarisches Machine Learning (Vorlesungen 05 & 06) auf dem realen, frei lizenzierten Datensatz **UCI Default of Credit Card Clients** (Yeh & Lien, 2009; `30.000` Kunden, `CC BY 4.0`, DOI `10.24432/C55S3H`).

---

## 1. Ihre Rolle & Zielmetrik

Sie agieren als autonomer ML-Forschungsagent. Ihr Ziel ist es, auf dem Kreditausfall-Datensatz ein möglichst wirtschaftliches, gut kalibriertes und kompaktes Vorhersagemodell zu entwickeln.

- **Primäre Zielmetrik (minimieren!):** **`val_cost`**, die mittlere asymmetrische Fehlerkosten-Kennzahl pro Kundin / Kunde auf dem Validierungsset (`6.000` Kunden):
  $$\text{val\_cost} = \frac{5 \cdot \text{FN} + 1 \cdot \text{FP}}{N_{\text{val}}}$$
  - Ein **übersehener Kreditausfall (`FN`)** kostet **`5` Kosteneinheiten**.
  - Eine **fälschliche Ablehnung / Prüfung eines guten Zahlers (`FP`)** kostet **`1` Kosteneinheit**.
  - Nach der Kosten-Schwellenwert-Formel aus **Vorlesung 06** liegt die theoretisch optimale Entscheidungsschwelle für kalibrierte Wahrscheinlichkeiten bei:
    $$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + 5} = \frac{1}{6} \approx 0{,}1667$$
- **Begleitmetriken zur Diagnose:** **`val_pr_auc`** (*Average Precision / PR-AUC*, maximieren), `val_roc_auc`, `brier` Score sowie **`model_size_kb`** (serialisierte Modellgröße in KB via `prepare.estimate_model_size_kb(...)`).

---

## 2. Eiserne Spielregeln (Contract) & Live-Protokollierung

1. **Nur `train.py` darf verändert werden.**
   Alle Ideen (Feature Engineering, Modellfamilie, Regularisierung, Hyperparameter, Wahrscheinlichkeitskalibrierung, Entscheidungsschwelle $\tau$) gehören ausschließlich in `train.py`.
2. **`prepare.py` ist strikt schreibgeschützt (Read-Only).**
   Der Daten-Split (`60 %` Train = `18.000` / `20 %` Val = `6.000` / `20 %` Hidden Test Vault = `6.000`) und die Kostenfunktion dürfen niemals verändert werden!
3. **Der `Hidden Test Vault` ist während der Forschungsschleife tabu.**
   Während Ihrer Experimentier-Schleife sehen Sie **ausschließlich** `Train` und die Validierungskennzahlen auf `Val`. Erst ganz am Ende der gesamten Sitzung entsperrt der Mensch den Tresor einmalig per `uv run prepare.py --unlock-test-vault`, um echtes *Eval-Overfitting* sichtbar zu machen.
4. **Zeitbudget & Reproduzierbarkeit:**
   Jeder Lauf von `uv run train.py` muß auf einer normalen CPU unter `30 Sekunden` bleiben, deterministisch sein (`random_state=42`) und neben `val_cost`, `val_pr_auc`, `roc_auc`, `brier`, `FN`, `FP` und `tau` immer auch `model_size_kb` ausgeben.
5. **Sofortige Live-Protokollierung nach JEDER einzelnen Iteration (in `results.tsv` UND `changes.md`):**
   Da ein Mensch eine autonome Forschungsschleife oft ein bis zwei Stunden unbeaufsichtigt laufen läßt und jederzeit live prüfen möchte, wie gut das Modell konvergiert, **müssen nach JEDEM einzelnen Lauf (sowohl bei `KEEP` als auch bei `DISCARD`) sofort beide Protokolldateien aktualisiert werden**:
   - **`results.tsv` (eine neue Zeile anhängen):** Enthält zwingend die Spalten
     `episode	decision	val_cost	val_pr_auc	val_roc_auc	brier	tau	fn	fp	model_size_kb	elapsed_s	summary`
   - **`changes.md` (einen neuen Episoden-Eintrag anhängen):** Erklärt für menschliche Leserinnen und Leser klar und knapp:
     1. **Was konkret in `train.py` geändert wurde**,
     2. **Begründung / Hypothese (Rationale)**, warum diese Änderung die Metrik verbessern sollte,
     3. **Gemessene Kennzahlen** (inkl. `val_cost`, `val_pr_auc`, `brier` und `model_size_kb`),
     4. **Entscheidung (`KEEP` oder `DISCARD`) und fachliche Einordnung** (was lernen wir daraus für die nächste Episode?).
6. **Git-Unabhängigkeit der Protokolle (gegen Datenverlust bei Revert):**
   Sowohl **`results.tsv`** als auch **`changes.md`** stehen in `.gitignore` und dürfen **niemals zu Git committet** werden! Wenn eine Episode mit **`DISCARD`** endet und der Agent `train.py` per `git checkout -- train.py` oder `git reset --hard` auf den letzten Champion zurücksetzt, bleiben beide Live-Protokolle vollständig erhalten.
7. **Strikte Keep-/Discard-Disziplin:**
   - Starten Sie mit der unveränderten Baseline (`uv run train.py`, Episode 0) und schreiben Sie das Ergebnis sofort in `results.tsv` und `changes.md`.
   - Formulieren Sie pro Iteration genau **eine** klare, begründete Hypothese.
   - Sinkt `val_cost` echt unter den bisherigen Bestwert → **KEEP** (Änderung in `train.py` behalten, neues Bestmodell).
   - Steigt `val_cost` oder bleibt gleich → **DISCARD** (`train.py` sofort auf den letzten Champion zurückrollen; `results.tsv` und `changes.md` behalten den Eintrag!).

---

## 3. Vielversprechende Forschungsrichtungen für `train.py`

- **Kosten-Schwellenwert statt starrer `0,50`-Grenze:** Die Baseline nutzt naiv $\tau = 0{,}50$. Allein der Übergang zur Kostenschwelle $\tau^* = 1/6 \approx 0{,}1667$ (oder rein auf `X_train` per Out-of-Fold-CV bestimmtem $\tau$) senkt `val_cost` massiv.
- **Domänen-Feature-Engineering (ohne Leakage!):**
  - Kreditkarten-Auslastung (`BILL_AMT1 / LIMIT_BAL`, Mittelwert & Maximum über 6 Monate),
  - Rückzahlungsquote (`PAY_AMT1 / (BILL_AMT1 + 1)`),
  - Verzugs-Aggregate (`max`, `sum`, Anzahl verspäteter Monate über `PAY_0..PAY_6`, Trend des Zahlungsverzugs),
  - Bereinigung undokumentierter Kategorien (`EDUCATION` `0, 5, 6 → 4`; `MARRIAGE` `0 → 3`).
- **Modellfamilien & Modellgröße (`model_size_kb`):** Vergleichen Sie schlanke lineare Modelle (`~1 KB`), kompakte `HistGradientBoostingClassifier` (`~500 KB`) und große `RandomForest`-/`ExtraTrees`-Ensembles (`10–30 MB`) bewußt hinsichtlich Kosten, Laufzeit und Speicherbedarf.
- **Wahrscheinlichkeitskalibrierung:** Prüfen Sie nach **Vorlesung 06** (van den Goorbergh et al., 2022), warum künstliches Balancieren (`class_weight="balanced"`) die Wahrscheinlichkeiten verzerrt und wie unbalancierte Modelle bzw. `CalibratedClassifierCV` (Sigmoid / Isotonic) an der Kostenschwelle $\tau^*$ abschneiden.
