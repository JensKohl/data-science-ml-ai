# Phase 5.1 Gesamt-Audit-Report: Konsistenz, Querverweise, Übergänge, Recht, Lizenzen & Prioritäten

> **Scope:** Alle 13 Vorlesungen (`lectures/de/01..13*.md`), `lectures/de/kurs-abschluss.md`, `notebooks/`, `assets/figures/`, `web/src/` und `scripts/`.
> **Status:** Rein analytische Bestandsaufnahme (Phase 5.1) — exakte Arbeitsgrundlage für **Phase 5.2**.
> **Aktueller `scripts/check.mjs --strict`-Lauf:** `[PASS] All automated quality checks passed with 0 errors.` (weil mehrere neue Regeln noch nicht deterministisch geprüft werden; siehe Abschnitt 7).

---

## 1. Cross-Reference-Audit (Vorwärts-/Rückwärtsverweise & interne Links)

### 1.1 Inhaltlich unpräzise oder fehlerhafte Verweise (korrigieren in Phase 5.2)

| Kapitel & Zeile | Aktueller Text | Befund | Konkrete Korrektur |
|---|---|---|---|
| `01-einfuehrung-und-uebersicht.md:L564` | `Moderation (VL 8/9), Embeddings & Retrieval (VL 3/10), Ranking (VL 5/7) und Fairness/Safety (VL 9)` | **Retrieval/RAG liegt in VL 11** (nicht VL 10!); Inhaltsmoderation wird in VL 8 nur als Bildklassifikations-Kontext gestreift. | Präzisieren: `Bildklassifikation/Moderation (VL 8), Embeddings & Retrieval (VL 3/11), Ranking (VL 5/7) und Fairness/Safety (VL 9)` |
| `01-einfuehrung-und-uebersicht.md:L369` & `L388` | `Betrieb und Überwachung produktiver Modelle vertiefen wir in Vorlesung 6 (MLOps) und Vorlesung 12.` / `(Case Study & VL 12)` | Korrekt, aber präziser wenn klar zwischen klassischem MLOps (VL 06) und Agentic AI at Scale (VL 12) getrennt wird. | Beibehalten & direkt verlinken (`[Vorlesung 06](/06-modell-evaluation/)`, `[Vorlesung 12](/12-agentic-ai/)`). |
| `04-ueberwachtes-lernen-regression.md:L138` | `Modelltraining ist nur ein Baustein zwischen Datenarbeit (VL 02), Evaluation (VL 06) und Betrieb (VL 12).` | Klassischer ML-Betrieb/MLOps steht in VL 06, Agenten-Betrieb in VL 12; zudem soll hier die Ablauf-Grafik `06-training-vs-evaluation-ablauf.drawio.svg` verankert werden (Continuity-Log). | `04-orig-ml-workflow.jpeg` durch `06-training-vs-evaluation-ablauf.drawio.svg` ersetzen und auf VL 06 (MLOps) & VL 12 (Agentic AI at Scale) verlinken. |
| `01..13` (alle übrigen Vorwärtsverweise) | Über 160 geprüfte Vorwärtsverweise in VL 02–13 & `kurs-abschluss.md` | **Inhaltlich erstaunlich konsistent:** Alle großen Brücken (VL 05 → VL 06 Thresholding/Klinikfälle, VL 08 → VL 09 Malaria Grad-CAM, VL 09 → VL 10 DINOv2/Self-Attention, VL 10 → VL 11 Halluzinationen/RAG, VL 11 → VL 12 AGENTS.md-Wiki/Self-Hosting, VL 12 → VL 13 Weight-Level RSI/STaR/GRPO) wurden **100 % eingelöst**! | Alle wichtigen Kapitel- und Anhangs-Verweise im Webbook-Fließtext als **klickbare Markdown-Links** ausführen. |

### 1.2 Technischer Bug-Fund für interne Links unter GitHub Pages (`BASE_PATH`)
- In `web/src/plugins/remark-lecture-directives.mjs` (Zeile 210) erweitert der HTML-Rewriter `BASE_PATH` derzeit nur für `/(?:figures|diagrams|marimo|notebooks|slides|anhang-)`, **nicht** für `/01-...` bis `/13-...`, `/kurs-abschluss/` oder `/glossar/`!
- *(Markdown-Links `[text](/06-...)` werden in Zeile 204 bereits über `withBase` umgeschrieben, HTML-Links in `:::slides-and-book`/Tabellen jedoch nicht.)*
- **Fix in Phase 5.2:** Regex in Zeile 210 auf alle internen Root-Pfade erweitern.

---

## 2. Konsolidierung von Abschnitt 5, Abschnitt 6 (ohne „IEEE“) & Übergangsfolien

### 2.1 Abschnitt 5 (`## Zusammenfassung und Ausblick`) — Ist-Zustand vs. Ziel-Standard

**Verbindlicher Ziel-Standard (aktualisiert in Phase 5.2a für alle 13 Kapitel + `AUTHORING_GUIDE.md` + `scripts/check.mjs`):**
Statt eines kombinierten Abschnitts `## Zusammenfassung und Ausblick` mit doppelten Unterüberschriften erhält jeder Bereich ein eigenes `##`-Kapitel:
5. `## Zusammenfassung` *(darunter das variierende Praxisformat wie `### Praxis-Checkliste: …`, `### Entscheidungs-Kompaß: …`, `### Mythos vs. Realität` oder `### Kernprinzipien`)*
6. `## Ausblick` *(über Vorlesungsniveau hinaus + Vorschau auf die nächste Vorlesung; auf den Folien eigene Schlußfolie getrennt von der Zusammenfassung)*
7. `## Selbsttest und Übungen` *(einheitlich als eigener Abschnitt am Kapitelende vor dem Literaturverzeichnis)*
8. `## Literatur und weitere Links` (`### Literaturverzeichnis` ohne `(IEEE)` + `### Kommentierte Leseempfehlungen & weitere Links`)

| Kapitel | Aktuelle Reihenfolge & Benennung | Änderungsbedarf in Phase 5.2 |
|---|---|---|
| **VL 01–03** | Checkliste → **Selbsttest** → `Ausblick (über Vorlesungsniveau hinaus)` | Reihenfolge drehen (`Ausblick` vor `Selbsttest`), 1. H3 einheitlich einleiten (`Zusammenfassung: ...`). |
| **VL 04–07** | Kompaß/Checkliste → **Selbsttest** → `Ausblick: ...` *(Folien VL 04 & 06 verschmelzen `Zusammenfassung & Ausblick`)* | Reihenfolge drehen, Überschrift auf `Ausblick (über Vorlesungsniveau hinaus)` vereinheitlichen, Folien in VL 04 & 06 sauber in Zusammenfassung + Ausblick trennen. |
| **VL 08–09** | Kompaß/Checkliste → `Ausblick: ...` → `Selbsttest` | Reihenfolge paßt bereits! Nur H3-Titel vereinheitlichen (`Zusammenfassung: ...` & `Ausblick (über Vorlesungsniveau hinaus)`). |
| **VL 10** | Mythos vs. Realität → **Selbsttest** → `Ausblick: ...` | Reihenfolge drehen (`Ausblick` vor `Selbsttest`) & Titel vereinheitlichen. |
| **VL 11–13** | Bilanz → `Ausblick: ...` → `Selbsttest` | Reihenfolge paßt bereits! Titel vereinheitlichen (in VL 11 zudem `Ehrliche Gesamtbilanz` → Füllwort `Ehrliche` entfernen!). |

### 2.2 Abschnitt 6 (`## Literatur und weitere Links`) — „ohne (IEEE)“

| Ort | Aktuelle Überschrift | Ziel-Überschrift (ohne „IEEE“) |
|---|---|---|
| **VL 01, 02, 03** | `### Verifizierte Quellen (IEEE)` | `### Literaturverzeichnis` |
| **VL 04–08** | `### Kommentierte Leseempfehlungen für Studierende` | `### Literaturverzeichnis` (+ `### Kommentierte Leseempfehlungen & weitere Links`) |
| **VL 09** | `### Vollständiges Literaturverzeichnis (IEEE)` | `### Literaturverzeichnis` |
| **VL 10** | `### Primärliteratur und Lehrbücher (IEEE)` | `### Literaturverzeichnis` |
| **VL 11, 12, 13** | `### Zitierte Literatur & Primärquellen` | `### Literaturverzeichnis` |
| **`scripts/build-slides.mjs:L269`** | `# Verwendete Quellen (IEEE)${partSuffix}` | `# Verwendete Quellen${partSuffix}` |

### 2.3 Übergangsfolien (`layout="section"`) über alle 13 Decks

| Kapitel | Aktuelle `layout="section"`-Folien | Konkrete Lücken (H2→H2 und große H3→H3-Übergänge) |
|---|---:|---|
| **VL 01** | **1** | Fehlen vor `Kurze Einführung`, `Detaillierung`, großen H3-Blöcken (*Historie / Paradigmen / 4 Voraussetzungen*) und `Zusammenfassung und Ausblick` (aktuell nur vor Case Study!). |
| **VL 02** | **1** | Fehlen vor `Kurze Einführung`, `Detaillierung`, großen H3-Blöcken (*Visualisierung*, *Deskriptive Statistik / EDA*, *Data Cleaning & Bias*) und `Zusammenfassung und Ausblick`. |
| **VL 03–06** | **6–8** | Bereits gut abgedeckt; im Slidev-Review auf einheitliches Design & alle großen H3→H3-Übergänge feinprüfen. |
| **VL 07–09** | **4** | Fehlen jeweils vor `Zusammenfassung und Ausblick` sowie bei einzelnen großen H3-Wechseln (z. B. VL 07 Hyperparameter/PyTorch, VL 08 Data Augmentation, VL 09 Visuelles XAI). |
| **VL 10** | **4** | Fehlen vor `Kurze Einführung`, großen H3-Wechseln in Detaillierung (Tokenisierung → Attention → Architektur) und `Zusammenfassung und Ausblick`. |
| **VL 11** | **6** | Gut abgedeckt; fehlt noch vor `Kurze Einführung` und `Zusammenfassung und Ausblick`. |
| **VL 12** | **4** | Fehlen vor `Kurze Einführung`, größeren H3-Wechseln und `Zusammenfassung und Ausblick`. |
| **VL 13** | **3** | Fehlen vor `Kurze Einführung`, `Detaillierung` (Taxonomie/Q-Learning/PPO) und `Zusammenfassung und Ausblick`. |

---

## 3. Notation, Sprache, Zitate, `uv` & Hardware (exakte Fundstellen)

| Prüfpunkt | Anzahl Fundstellen | Exakte betroffene Dateien & Zeilen |
|---|---:|---|
| **`u. a.` → `et al.` (bzw. „unter anderem“)** | **21 Zeilen** | VL 01 (`L418`), VL 02 (`L214, L222`), VL 04 (`L528`), VL 05 (`L361, L597, L979, L1022`), VL 06 (`L949`), VL 07 (`L457, L532, L919`), VL 08 (`L617, L921, L937, L938, L1020–1023`), VL 11 (`L1111` → „unter anderem“) |
| **Schwellenwert $t$ → $\tau$** | **37 Zeilen + 2 Grafiken** | VL 06 (`36` Zeilen: `L429–L871`) + VL 08 (`L828`) + Skript `assets/figures/src/06_generate_figures.py` (`06-roc-vs-pr-kurve.png`, `06-pr-kurve-einzeln.png` und ggf. Gewinn-/Klinik-Grafiken neu rendern!) |
| **Getrennte Mehrfachzitate `[@a], [@b]` → `[@a; @b]`** | **19 Zeilen** | VL 02 (`L242`), VL 03 (`L22, L101`), VL 04 (`L180, L271, L478, L577, L667, L770`), VL 05 (`L38, L136, L350, L394, L461, L473, L542, L553, L875, L931`) |
| **Alte Rechtschreibung (Ausrutscher)** | **3 Stellen** | VL 01 (`L241, L632`: `Kompass` → `Kompaß`), VL 10 (`L960`: `dass` → `daß`) *(in Phase 5.2 zusätzlich breiteren Voll-Check per `scripts/check.mjs` laufen lassen)* |
| **Verbotene Füllwörter / Zeitstempel (`(Stand 2026)`, `ehrlich`)** | **5 Stellen** | VL 04 (`L728, L835`: `ehrlicher Testvergleich/Test-Split`), VL 08 (`L828`: `Ehrliche Evaluation`), VL 09 (`L789`: `(Stand 2026)` in H3), VL 11 (`L1123`: `Ehrliche Gesamtbilanz`) |
| **`pip install` statt `uv`** | **2 Notebooks** | `notebooks/exercises/10_qwen3_einblick_pytorch.ipynb` & `notebooks/solutions/10_qwen3_einblick_pytorch_loesung.ipynb` (`pip install -q ...`) |
| **PyTorch 3-Stufen-Gerätewahl (`cuda → mps → cpu`)** | **0 Notebook-Lücken** | Alle PyTorch-Notebooks `07..13` (Übung & Lösung) enthalten bereits sowohl `cuda` als auch `mps`! In Phase 5.2 noch die Code-Snippets im Fließtext von `07-neuronale-netze.md` selbst gegenprüfen. |

---

## 4. Gesetzes- & „Schmidhuber“-Abgleich (Erfinder-Prioritäten)

### 4.1 Rechtsstand (EU AI Act, DSGVO, EuGH, § 51 UrhG)
- **Befund:** **Hochgradig konsistent!** Zwischen VL 09 und VL 11 sind alle Artikel, Daten und Fristen des **EU AI Act (`VO (EU) 2024/1689`)** samt **Digital Omnibus on AI (`VO (EU) 2026/1744`)** deckungsgleich (Art. 4, Art. 4a, Art. 5 inkl. Deepfake/CSAM ab 2. Dez. 2026, GPAI Aug. 2025, Art. 50 Aug./Dez. 2026, Hochrisiko Anhang III 2. Dez. 2027 / Anhang I 2. Aug. 2028) sowie DSGVO Art. 22 + Art. 15 Abs. 1 lit. h + EuGH `C-634/21` (SCHUFA). Kein früheres Kapitel enthält widersprüchliche Altfristen („August 2026“).
- **Einzige Korrektur:** `(Stand 2026)` aus der H3-Überschrift in `09-explainable-ai-fairness.md:L789` entfernen.

### 4.2 Historische Erfinder-Prioritäten („Schmidhuber“-Abgleich)
- **Befund:** VL 04, VL 07, VL 08, VL 09, VL 10, VL 11, VL 12 und VL 13 halten die wissenschaftlichen Prioritäten vorbildlich ein (Gauß/Legendre; Ivakhnenko & Lapa 1965; Fukushima 1969/1980; Linnainmaa 1970 → Werbos 1974 → Rumelhart 1986; Hanson 1990 Dropout; Schmidhuber 1990 World Models / 1991–92 Fast Weights / 1992 Predictability Minimization / 1987–2013 Gödel Machine; Waibel 1989; Weng 1993; Hochreiter 1991 & Hochreiter/Schmidhuber 1997 LSTM; Gers 2000; Štrumbelj & Kononenko 2010 vor SHAP; Cireșan/Meier/Schmidhuber 2012 vor AlexNet; Highway Networks 2015 vor ResNet 2016).
- **Einzige Nachschärfung:** In **`01-einfuehrung-und-uebersicht.md:L183`** steht noch verkürzt `2012 (AlexNet): Tiefe neuronale Netze auf GPUs bringen den Durchbruch in der Bilderkennung.` → präzisieren auf **`2011/2012 (GPU-CNNs & AlexNet)`** (mit Verweis auf frühe tiefe GPU-CNNs von Cireșan, Meier & Schmidhuber 2011/2012 neben AlexNet 2012, nahtlos passend zu VL 08!).

---

## 5. Lizenz- & Urheberrechts-Audit (`CC BY-SA 4.0`-Tauglichkeit aller Medien & Datensätze)

- **`NC`- / `ND`-Prüfung:** **0 Treffer** in allen 13 Kapiteln, `README.md` und `references.bib` — alle Datensätze (Spotify/UCI Online Retail/California Housing/Krankenhaus/UCI Bank Marketing/UCI HAR/NIH Malaria/UCI German Credit/Weltliteratur Public Domain/Qwen3 Apache 2.0) sind 100 % `CC BY-SA 4.0`-kompatibel!
- **WICHTIGER BEFUND bei den 31 aus den Alt-PPTX übernommenen `*-orig-*`-Medien:**
  Für ein öffentliches GitHub-Repo unter `CC BY-SA 4.0` müssen wir diese 31 Dateien sauber in **3 Ampel-Kategorien** trennen:

| Kategorie | Dateien | Empfohlene Maßnahme vor Public Release |
|---|---|---|
| **GRÜN (Frei / Eigen / CC BY-SA-kompatibel)** | `01-orig-moores-law-owid.png` (CC BY), `01-orig-california-housing.png` (eigener Plot), `02-orig-john-snow.png` (PD 1855), `02-orig-minard.png` (PD 1869), `02-orig-spotify-*.png` (eigene Plots), `03-orig-regeln-tabelle.png` & `03-orig-spotify-schritt1..4.png` (eigene Plots/Grafiken), `04-orig-underfit-overfit.png` (eigene Skizze), `08-malaria-zellraster-original.png` (NIH PD), `11-style-transfer-lindau*.jpg` (Julian Herzog CC BY 4.0 + Van Gogh PD), `11-prompt-vergleich-*.jpg` & `11-blueprint-*.jpg` (eigene KI-Grafiken, Art. 50) | **Direkt behalten** (Lizenz-/Quellenangabe prüfen). |
| **GELB (Echtes wissenschaftliches Bild-/Videozitat nach § 51 UrhG)** | `01-orig-alphago-move37.png`, `02-orig-bad-pie.jpeg`, `02-orig-bad-cbs.jpeg`, `02-orig-bad-ard.jpeg`, `02-orig-icecream-drowning.jpeg`, `03-orig-xandr-segmente.png`, `13-orig-sonic-looping.jpg`, `13-sonic-*.mp4`, `13-orig-atari-dqn.gif`, `13-orig-alphago.jpg`, `13-orig-wayve-drive.png`, `anhang-e2-kohl-test-pyramid.png` (Fig. 2 aus Kohl et al., 2026 / `©2025 IEEE`) | **Behalten**, aber in `LICENSE-CONTENT` ausdrücklich als **„Dritt-Bild-/Videozitate nach § 51 UrhG (von CC BY-SA 4.0 ausgenommen)“** auflisten und in VL 01–03 ebenso explizit mit `§ 51 UrhG` kennzeichnen wie in VL 13. |
| **ROT (Fremde Produktfotos / Lehrbuch-Grafiken ohne freie Lizenz — Risiko bei CC BY-SA!)** | `01-orig-dicaprio.jpeg` (Reddit-Chart), `01-orig-maradona.png` (StatsBomb), `01-orig-transistor-1947.jpeg` (Bell Labs — PD-Quelle prüfen), `01-orig-apple-m4.jpeg` (TechInsights/Apple), `01-orig-nvidia-blackwell.jpeg` (NVIDIA), `02-orig-drew-conway.png` (Conway 2010), `02-orig-cs109-workflow.png` (Harvard), `02-orig-build-measure-learn.png` (Ries), `03-orig-amazon-kunden.png` (Amazon), `03-orig-kmeans.gif` (Shabalin), `04-orig-supervised-vs-unsupervised.png` & `05-orig-algorithmen-kompass.png` (*Kollege KI*, Verlag!), `04-orig-ml-workflow.jpeg` (Drittquelle), `05-orig-notaufnahme.png` (Stockfoto?), `06-orig-schwangerschaft-konfusionsmatrix.jpeg` (Ellis 2010) | **Empfehlung für Phase 5.2:** Einfache Diagramme/Charts (`dicaprio`, `drew-conway`, `cs109-workflow`, `build-measure-learn`, `supervised-vs-unsupervised`, `algorithmen-kompass`, `ml-workflow` [wird ohnehin durch VL-06-SVG ersetzt!], `schwangerschaft-konfusionsmatrix`, `kmeans`-Demo) als **eigene `CC BY-SA 4.0`-Draw.io-SVGs / Matplotlib-Plots („Eigene Darstellung nach …“)** neu zeichnen; Produktfotos (`apple-m4`, `nvidia-blackwell`, `notaufnahme`, `maradona`, `amazon`) entweder durch freie Wikimedia-CC-Bilder/eigene Grafiken ersetzen oder bewußt per § 51 UrhG/Ausnahme prüfen. |

---

## 6. Inhaltliche Lücken für Phase 5.2 (bereits abgestimmt)
1. **VL 06 (`06-modell-evaluation.md`):** Kompakter neuer Unterabschnitt + Folie zu **Machine Learning auf unbalancierten Daten** (`class_weight="balanced"`, `scale_pos_weight`, `SMOTE` nur in der Pipeline vs. Wahrscheinlichkeitskalibrierung + Kosten-Threshold $\tau^*$ nach van den Goorbergh et al. 2022).
2. **VL 10 (`10-sequenzen-transformer-llm.md`):** Kompakter neuer Absatz im Ausblick zu **Recursive / Looped Transformers & latentem Test-Time Compute** (Universal Transformer Dehghani et al. 2019; Looped Transformers Giannou et al. 2023; Huginn / latentes Reasoning Geiping et al. 2025).
3. **`examples/` & `notebooks/`:**
   - Auskoppeln von `examples/qwen3_lora_rlvr/` (aus `assets/figures/src/run_13_qwen3_rlvr.py`).
   - Neues `examples/tabular_autoresearch/` (Karpathys 3-Dateien-Ansatz auf *UCI Default of Credit Card Clients*, 30.000 Kunden, `CC BY 4.0`, asymmetrische Kostenmetrik + `PR-AUC`, `Train / Val / Hidden Test Vault`).
   - Zwei neue `uv`/Colab-Übungs- & Lösungs-Notebooks: **VL 02 (Spotify EDA)** und **VL 04 (California Housing Regression)**.

---

## 7. Geplante deterministische Erweiterungen für `scripts/check.mjs` (Start von Phase 5.2)
Damit kein bereinigter Fehler jemals zurückkehrt, ergänzen wir `scripts/check.mjs` zu Beginn von Phase 5.2 um automatische Prüfungen für:
1. `u. a.` in Prosa/Zitaten (Hard Error bzw. Warnung).
2. `pip install` in Markdown-Dateien & `notebooks/**/*.ipynb` (mit sauberer Ausnahme für explizit markierte Colab-Hinweiszeilen).
3. `(IEEE)` in Literatur-Überschriften (`##` / `###`).
4. Abschnitt-5-Reihenfolge (`Zusammenfassung` → `Ausblick (über Vorlesungsniveau hinaus)` → `Selbsttest und Übungen`).
5. Häufigste Neue-Rechtschreibungs-Fallen (`dass`, `muss`, `müsste`, `lässt`, `Schluss`, `Abschluss`, `Prozess`, `Kompromiss`, `Kompass`, `bewusst`, `passt`, `verlässlich`, `sodass`).
6. Verbotene `NC`/`ND`-Lizenzmarker (`CC BY-NC`, `CC BY-ND`, `NC-SA`).
7. Verbotene Zeitstempel `(Stand 202x)` und Füllwort-Kombinationen (`ehrlicher Test`).
8. Interne tote Kapitel-Links (`/01-...` bis `/13-...`, `/anhang-...`, `/kurs-abschluss/`).

---

## 8. Abgestimmte verbindliche Entscheidungen & Phasenplan (Phase 5.2 bis 5.5)

> **Verbindliche Leitplanken für alle Folge-Chats (Phase 5.2a, 5.2b, 5.3, 5.4, 5.5):**

- **Git & Stil:** Niemals selbst zu Git committen (Commits erfolgen nach jeder Phase durch den Autor). Strikte Einhaltung von `AUTHORING_GUIDE.md` (höfliches „Sie“, alte deutsche Rechtschreibung, keine Geviertstriche `—`, `et al.`, $\tau$ statt $t$ für Schwellenwerte, striktes Rot-Protokoll, IEEE `[@key]` im Text, `uv` für alle Python-Beispiele, 3-stufige PyTorch-Gerätewahl `cuda -> mps -> cpu`, keine `NC`/`ND`-Assets).
- **Medien & Urheberrecht (`§ 51 UrhG` vs. Nachzeichnen):**
  - *Kollege-KI-Grafiken* (`04-orig-supervised-vs-unsupervised.png`, `05-orig-algorithmen-kompass.png`): als eigene `CC BY-SA 4.0`-SVGs (*„Eigene Darstellung nach Gröner & Heinecke, 2019“*) nachzeichnen und ersetzen.
  - `04-orig-ml-workflow.jpeg`: durch die eigene Ablauf-Grafik `06-training-vs-evaluation-ablauf.drawio.svg` ersetzen.
  - *Bekannte Originale* (Drew Conway, Harvard CS109, Eric Ries Build-Measure-Learn, Ellis Schwangerschaftstest, Maradona, AlphaGo Move 37, ARD/CBS/Shannon-Pie, Icecream-Drowning, Xandr, Sonic 2, Atari, Wayve) **sowie das DiCaprio-Bild (`01-orig-dicaprio.jpeg`)**: im Original belassen, sauber mit `§ 51 UrhG` kennzeichnen und in `LICENSE-CONTENT` ausdrücklich von `CC BY-SA 4.0` ausnehmen.
  - *Übrige Produkt-/Stockfotos* (`01-orig-apple-m4.jpeg`, `01-orig-nvidia-blackwell.jpeg`, `05-orig-notaufnahme.png`, `03-orig-amazon-kunden.png`): durch saubere freie Alternativen (Wikimedia CC/PD) ersetzen, falls verfügbar; ansonsten ebenfalls sauber mit `§ 51 UrhG` kennzeichnen.
- **Hochschule-Fresenius-Logo:** **Option A** (im Repo behalten, in `LICENSE-CONTENT` per Markenrechts-Vorbehalt ausdrücklich von `CC BY-SA 4.0` ausnehmen und in `slides/styles/index.css` / `README.md` Fork-Austausch dokumentieren).
- **[x] Phase 5.2a (Harness + VL 01–06 + Notebooks VL 02/04) — ERLEDIGT:**
  - [x] `AUTHORING_GUIDE.md` & `scripts/check.mjs` erweitert (verbindliche 8-Abschnitte-Struktur mit getrennten `## Zusammenfassung` → `## Ausblick` → `## Selbsttest und Übungen` → `## Literatur und weitere Links` mit `### Literaturverzeichnis` ohne `(IEEE)`, Übergangsfolien-Regel, deterministische Checks aus Abschnitt 7).
  - [x] `scripts/build-slides.mjs` (`Verwendete Quellen` ohne `(IEEE)`) und `web/src/plugins/remark-lecture-directives.mjs` (`BASE_PATH`-Fix für interne Kapitel-Links `/01-..` bis `/13-..`, `/kurs-abschluss/`, `/glossar/`).
  - [x] Vollständige Konsolidierung von **VL 01 bis VL 06** gemäß Abschnitt 1–5 oben (inkl. Imbalanced Data in VL 06 nach van den Goorbergh et al. 2022, $t \to \tau$ + Neurendering aller 6 VL-06-Grafiken, Übergangsfolien, klickbare Querverweise, Kollege-KI-SVGs & `§ 51 UrhG`-Kennzeichnung, 0 Fehler & 0 Warnungen in `scripts/check.mjs --strict`).
  - [x] Zwei neue `uv`/Colab-Übungs- & Lösungs-Notebooks: **VL 02 (Spotify EDA)** und **VL 04 (California Housing Regression)** (ausgeführt & verifiziert).
- **[x] Phase 5.2b (VL 07–13 + `examples/` + Slidev-Review) — ERLEDIGT:**
  - [x] Vollständige Konsolidierung von **VL 07 bis VL 13** sowie `kurs-abschluss.md` (getrennte Kapitel `## Zusammenfassung` → `## Ausblick` → `## Selbsttest und Übungen` → `## Literatur und weitere Links` mit `### Literaturverzeichnis` + `<!-- bibliography -->` ohne `(IEEE)`, Übergangsfolien `layout="section"`, klickbare interne Querverweise, `u. a.` → `et al.` / „unter anderem“, `dass` → `daß`, $t \to \tau$ in VL 08 & `glossary.md`, Füllwörter/Zeitstempel entfernt, 3-stufige PyTorch-Gerätewahl in VL 07, `uv`-Fix in VL-10-Notebooks, **Recursive / Looped Transformers** im Ausblick von VL 10 mit verifizierten Primärquellen Dehghani et al. 2019 / Giannou et al. 2023 / Geiping et al. 2025).
  - [x] Zwei neue eigenständige `uv`-Beispielprojekte in `examples/` erstellt und lauffähig verifiziert:
    1. `examples/qwen3_lora_rlvr/` (aus `assets/figures/src/run_13_qwen3_rlvr.py` ausgekoppelt, 3-stufige Gerätewahl, `selftest` bestanden, verknüpft in VL 13).
    2. `examples/tabular_autoresearch/` (Karpathys 3-Dateien-Ansatz auf *UCI Default of Credit Card Clients*, 30.000 Kunden, `CC BY 4.0`, asymmetrische Kostenmetrik `FN = 5 × FP` + `PR-AUC`, `Train / Val / Hidden Test Vault`, reale 10-Episoden-Forschungsschleife + `results.tsv` + ausführliches Leser-Protokoll `changes.md` + einmalige Vault-Prüfung verifiziert, verknüpft in VL 12).
  - [x] Vollständiges Slidev-Review über alle 13 Decks (inkl. Bereinigung aller 9 Einzel-Bullets & dreizeiliger VL-12-Section-Header), `node scripts/check.mjs --strict` mit **0 Fehlern und 0 Warnungen**, kompletter Slidev- (VL 01–13) & Astro-Build fehlerfrei.
- **[x] Phase 5.3 (Anhänge) — ERLEDIGT:**
  - [x] **Anhang A (`lectures/de/anhang-a-python-marimo.md`, Titel „Übersicht: Programmier- und Entwicklungsumgebung“, `status: "ready"`):** Kompakte Einführung + Vertiefung (~15–20 Min) zu Python, `uv` (mit macOS/Linux- vs. Windows-PowerShell-Tabs), Google Colab / Jupyter, Marimo, NumPy, pandas, Matplotlib, scikit-learn (lecksichere `Pipeline`) und PyTorch (`cuda -> mps -> cpu`) + geprüfte Open-Access-Links.
  - [x] **Anhang B (`lectures/de/anhang-b-mathematik.md`, `status: "ready"`):** Vollständiger Mathematischer Werkzeugkasten geordnet nach erster Verwendungswoche (Woche 2–13: deskriptive Statistik, Vektoren/Normen/Kosinus-Ähnlichkeit/PCA, Matrizen/Gradienten/Ridge & Lasso, Sigmoid/Log-Loss/Gini/Entropie, Bayes & Kostenschwelle $\tau^*$, Kettenregel/Backprop/Softmax, 2D-Faltung, Shapley/Grad-CAM/Fairness-Identität, Informationstheorie/KL-Divergenz/Scaled Dot-Product Attention, MDP/Bellman/PPO/GRPO).
  - [x] **Anhang C (`lectures/de/anhang-c-zeitreihen.md`, `status: "ready"`):** Kompaktes Referenzkapitel (~10 Min) zu Zeitreihen & Prognosen (Zerlegung, Stationarität, `TimeSeriesSplit`, Schutz vor Zeit-Leakage, Naïve/Seasonal-Naïve, ARIMA/ETS vs. Lag-Features + reproduzierbares Python-Experiment zur Zeit-Leakage- und Baum-Extrapolationsfalle; Querverweise auf VL 06 & VL 10).
  - [x] **Anhang D (`lectures/de/anhang-d-projektarbeit.md`):** **Unberührt gelassen** (`status: "planned"`), bis die konkrete Semesterend-Aufgabenstellung vorgegeben wird.
  - [x] **Anhang E1 (`lectures/de/anhang-e1-titanic-end-to-end.md`, `status: "ready"`):** Fokussiertes End-to-End-Fallbeispiel *Klassisches ML auf Titanic* (`datasets/titanic3.csv`, 1.309 Passagiere, Dawson 1995) mit eigenem schlankem, ausgeführtem & verifiziertem `uv`/Colab-Übungs- und Lösungs-Notebook (`notebooks/exercises/e1_titanic_end_to_end.ipynb`, `notebooks/solutions/e1_titanic_end_to_end_loesung.ipynb`), Target-Leakage-Diagnose (`boat` → `96,6 % / ROC-AUC 0,988`), lecksicherer `Pipeline`, 4-Stufen-Vergleich (Dummy `61,8 %` → LogReg `84,4 % / 0,883` → Random Forest `85,1 % / 0,894` → HGB `81,7 % / 0,894`), Subgruppen-Fehleranalyse (`sex × pclass`) & XAI-Check (Permutation Importance & `title_Master`-Koeffizient).
  - [x] **Anhang E2 (`lectures/de/anhang-e2-productionalizing-agents.md`, `status: "ready"`):** End-to-End *Productionalizing Agents* auf Basis von `examples/wiki_research_agent/` (abgeglichen gegen Chip Huyen *AI Engineering*, Anthropic Engineering, OWASP LLM Top 10, OpenTelemetry GenAI Semantic Conventions & vLLM/PagedAttention), 3-Wege-Betriebsmodell (Managed EU-Cloud AWS Bedrock / Vertex AI vs. lokales Einzelplatz-Self-Hosting mit Ollama/LM Studio vs. Enterprise-GPU-Cluster mit vLLM), Lethal Trifecta & Defence in Depth, Evals (`pass@k` vs. `pass^k`), ausführliche Observability (`traces/*.jsonl` → OpenTelemetry mit Trace-Waterfall-Grafik `anhang-e2-otel-trace-waterfall.png` & PII-Redaktion) sowie Querverweisen auf den *Career Coach* (VL 12) und `examples/tabular_autoresearch/`.
  - [x] **Anhang F (`lectures/de/anhang-f-forschungsfronten.md`, Titel „Zukunftsthemen“, `status: "ready"`):** Vertieftes Kapitel zu 5 tiefen Zukunftsthemen (jeweils: Warum gewählt?, Kernidee mit eigener Visualisierung `anhang-f-01..05*.png`, Nutzen, aktuelle Hindernisse) und verifizierten Primärquellen in `references.bib` (Recursive/Looped Transformers & latentes Test-Time Compute, Causal ML / Pearl & DML, World Models & Physical/Embodied AI inkl. Schmidhuber 1990 / Schmidhuber & Prelinger PMAX 1993 → LeCun JEPA / V-JEPA 2 & $\pi_0$, Mechanistische Interpretierbarkeit / Attribution Graphs & Scalable Oversight / Weak-to-Strong, On-Device-/Post-Transformer-Effizienz / Mamba, xLSTM & BitNet b1.58).
  - [x] **Webbook-Integration & Build:** Alle neuen Anhänge (A, B, C, E1, E2, F; Anhang D weiter `planned`) in `web/src/course.config.ts`, Sidebar, Startseite und `kurs-abschluss.md` eingebunden, `node scripts/check.mjs --strict` mit **0 Fehlern und 0 Warnungen** sowie vollständiger Astro-Build fehlerfrei bestanden.
- **[x] Phase 5.4 (Webbook-Politur, Lizenzen, Feedback, Charity-Spende, Transparenz & i18n) — ERLEDIGT:**
  - [x] `LICENSE-CONTENT` (`CC BY-SA 4.0` inkl. Marken-/Logo-Vorbehalt für `slides/styles/fresenius-logo.jpeg` [Option A] und vollständiger `§ 51 UrhG`-Ausnahmeliste), `LICENSE-CODE` (vollständiger `GPL-3.0-or-later`-Text), `CITATION.cff` (ohne Hochschul-Affiliation, GitHub „Cite this repository“), `WALL_OF_GOOD.md` und aktualisiertes `README.md` (Dual-Lizenz, Forking-/Reuse-Guide inkl. Logo-Austausch in `slides/styles/index.css`, Mensch-KI-Transparenz & Charity-Hinweis).
  - [x] Aufgewertete Startseite (`web/src/pages/index.astro`), vervollständigte Kapitel-Icons (`web/src/components/ChapterIcon.astro` für VL 01–13, `★` & Anhänge A–F), erweiterte `ConceptMap.astro` (alle 4 Akte + Abschluß & Anhänge A–F), neue durchsuchbare Glossar-Seite `/glossar/` (`web/src/pages/glossar.astro` aus `glossary.md` mit KaTeX & Kapitel-Filtern), einheitlicher `Footer.astro` sowie vollständiges `@media print`-PDF-Stylesheet (`web/src/styles/global.css`).
  - [x] **Feedback:** 1-Klick-GitHub-PR (*„Seite auf GitHub bearbeiten“*) + vorausgefülltes GitHub-Issue (*„Fehler melden / Feedback geben“*) + standardmäßig zugeklapptes In-Page-Feedback via **Giscus** (`web/src/components/FeedbackBox.astro`, zentral konfigurierbar in `web/src/course.config.ts` mit sauberem Fallback auf GitHub Discussions) auf jeder Kapitelseite sowie dezenter Folien-Feedback-Link pro Slidev-Folie (`scripts/build-slides.mjs` & `slides/styles/index.css`).
  - [x] **Open-Source- & Charity-Spenden-Aufruf:** Zweisprachiger Text (DE & EN, freie Empfängerwahl mit weltweiten Bereichen) als Box auf der Startseite + eigene `/spenden/`-Seite (`web/src/pages/spenden.astro`) mit Git-PR-gestützter **„Wall of Good“-Tabelle (`WALL_OF_GOOD.md`)** und vorbereitetem **Giscus „Wall of Good“-Slot (`GiscusWall.astro`)** plus Kurz-Hinweis in `lectures/de/kurs-abschluss.md` & `README.md`.
  - [x] **Transparenz zur Mensch-KI-Entstehung:** Klar dokumentiert auf der Startseite (`#danksagung`), in `README.md` und dezent im `Footer.astro` (Basis: eigene Hochschulunterlagen; Ausarbeitung im Mensch-KI-Tandem entlang `AUTHORING_GUIDE.md`; Steuerung, Review & Verantwortung: Dr. Jens Kohl).
  - [x] Saubere **i18n-Vorbereitung** (`web/src/i18n/de.ts`) für alle UI-Strings als direkte Basis für spätere `lectures/en/`.
  - [x] **Verifikation:** `node scripts/check.mjs --strict` mit **0 Fehlern und 0 Warnungen**, Slidev-Test-Build (`VL 01`) sowie vollständiger Astro-Build (24 Seiten inkl. `/glossar/` & `/spenden/`) fehlerfrei.
- **Phase 5.5 (Aufräumen, CI & Release-Audit — erst ganz am Schluß vor Veröffentlichung):**
  - Aufräumen nicht mehr benötigter/interner Dateien (`wikimedia_cache`, `__pycache__`, `.DS_Store`, `.gitignore` für private PPTX-Inventare & Reports, `course_outline.md` aktualisieren).
  - `research/improvement-log.md` anlegen; GitHub-Actions-CI um `scripts/check.mjs --strict` erweitern.
  - Finaler Lauf `node scripts/check.mjs --strict --check-links`, vollständiger Astro- & Slidev-Build und Browser-Endabnahme.

