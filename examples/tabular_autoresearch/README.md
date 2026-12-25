# Tabular AutoResearch (Karpathys 3-Dateien-Ansatz für klassisches ML)

Eigenständiges, reproduzierbares `uv`-Beispielprojekt zu **Vorlesung 12 (*Agentic AI*, Abschnitt 7: Ebene-1-Selbstverbesserung & Karpathys `autoresearch`)**, aufgebaut auf dem realen, frei lizenzierten Datensatz **UCI Default of Credit Card Clients** (Yeh & Lien, 2009; `30.000` Kunden, `23` Merkmale, `22,12 %` Ausfallquote, **Lizenz `CC BY 4.0`**, DOI [`10.24432/C55S3H`](https://doi.org/10.24432/C55S3H)).

## Die reine 3-Dateien-Architektur + Live-Protokolle

| Datei | Rolle | Git-Status |
|---|---|---|
| **`program.md`** | Menschliche Forschungs-Spezifikation (Zielmetrik `val_cost`, Spielregeln, Pflicht zur Live-Protokollierung in `results.tsv` & `changes.md`) | Versioniert (Mensch) |
| **`prepare.py`** | **Schreibgeschützter Evaluator:** deterministischer stratifizierter `60 / 20 / 20`-Split (`18.000` Train / `6.000` Val / `6.000` **Hidden Test Vault**), Kostenmetrik **`FN = 5 × FP`**, **`PR-AUC`** & **`estimate_model_size_kb()`** | Versioniert (**Read-Only!**) |
| **`train.py`** | Einzige editierbare Modelldatei (Feature Engineering, Modellfamilie, Kalibrierung, Entscheidungsschwelle $\tau$; enthält aktuell Champion Episode 2) | Versioniert (Agent/Mensch) |
| **`results.tsv`** | **Live-Kennzahlen-Tabelle** nach jedem Lauf (inkl. **`model_size_kb`**) | **`.gitignore` (untracked!)** |
| **`changes.md`** | **Live-Forschungsprotokoll** nach jedem Lauf (Änderung, Rationale, Kennzahlen, *KEEP*/*DISCARD*) | **`.gitignore` (untracked!)** |

**Warum stehen `results.tsv` und `changes.md` in `.gitignore`?**
Wenn eine autonome Forschungsschleife ein bis zwei Stunden läuft und nach einem `DISCARD` per `git checkout -- train.py` oder `git reset --hard` auf den letzten Champion zurückrollt, bleiben beide Live-Protokolle vollständig erhalten. So können Sie jederzeit verfolgen, welche Hypothesen geprüft wurden und wie gut das Modell konvergiert.

## Asymmetrische Kostenmetrik & Test-Tresor

- **Primäre Zielmetrik (minimieren):**
  $$\text{val\_cost} = \frac{5 \cdot \text{FN} + 1 \cdot \text{FP}}{N_{\text{val}}}$$
  Ein übersehener Kreditausfall (`FN`) wiegt fünfmal schwerer als eine fälschliche Prüfung eines guten Zahlers (`FP`). Für kalibrierte Wahrscheinlichkeiten liegt die theoretische Kostenschwelle (Vorlesung 06) bei $\tau^* = \frac{1}{1+5} = \frac{1}{6} \approx 0{,}1667$.
- **Begleitmetriken:** **`PR-AUC`**, `ROC-AUC`, `Brier Score` und **`model_size_kb`** (serialisierte Modellgröße).
- **Schutz vor *Eval-Overfitting*:** `train.py` hat während der Schleife keinen Zugriff auf den `Hidden Test Vault` (`6.000` zurückgehaltene Kunden). Erst ganz am Schluß entsperrt der Mensch den Tresor einmalig über `--unlock-test-vault`.

## Schnellstart mit `uv`

```bash
cd examples/tabular_autoresearch

# 1. Datensatz- & Split-Prüfung (nutzt lokalen Kurs-Datensatz oder lädt direkt von UCI)
uv run prepare.py --info

# 2. Aktuellen Stand von train.py (Champion Episode 2) auf Validation ausführen
uv run train.py

# 3. Eigene Hypothese in train.py testen -> `uv run train.py` -> Ergebnis sofort in results.tsv & changes.md eintragen!

# 4. Ganz am Ende einer eigenen Sitzung: Test-Tresor einmalig entsperren
uv run prepare.py --unlock-test-vault
```

## Kurzbilanz unseres 10-Episoden-Referenzlaufs

- **Baseline (Episode 0: `LogisticRegression`, $\tau = 0{,}50$, `2,1 KB`):** `val_cost = 0,85233` (`Test Vault = 0,85117`, `PR-AUC = 0,4978`)
- **Episode 1 (`LogisticRegression`, $\tau^* = 1/6$, `2,1 KB`):** `val_cost = 0,68233` (**KEEP**, `-19,9 %` allein durch die Kostenschwelle!)
- **Episode 2 (`HistGradientBoostingClassifier`, $\tau^* = 1/6$, `241,6 KB`):** **`val_cost = 0,53400`** (**KEEP**, **Champion** über alle 10 Episoden, `PR-AUC = 0,5530`)
- **Episoden 3–10 (`8× DISCARD`):** Kalibrierungsfalle `class_weight="balanced"` (Ep. 3: `0,69550`, `Brier = 0,1765`), `RandomForest` (`14.974,0 KB` = `62×` größer, Ep. 4: `0,53950`), `+12` Domänen-Features (Ep. 5: `0,54700`), Overfitting bei tiefen Bäumen (Ep. 6: `566,6 KB`, `0,54433`), stärkere Regularisierung (Ep. 7: `0,54533`), Kategorie-Bereinigung (Ep. 8: `0,53717`), 5-Fold Sigmoid-Kalibrierung (Ep. 9: `1.469,6 KB`, bestes `PR-AUC 0,5582` / `Brier 0,1337`, `val_cost 0,53667`) und 5-Seed-HGB-Ensemble (Ep. 10: `1.766,5 KB`, `0,54117`).
- **Einmalige Öffnung des `Hidden Test Vault` (Champion Episode 2):** **`test_cost = 0,57717`** (`-32,2 %` vs. Baseline `0,85117`, `PR-AUC = 0,5476`, `ROC-AUC = 0,7757`, Generalisierungs-Lücke `+0,04317`).

## Lizenzen
- **Code dieses Beispielprojekts:** `GPL-3.0-or-later`
- **Datensatz:** *UCI Default of Credit Card Clients* (I-Cheng Yeh & Che-Hui Lien, 2009 / UCI ID 350, `CC BY 4.0`, DOI `10.24432/C55S3H`)
