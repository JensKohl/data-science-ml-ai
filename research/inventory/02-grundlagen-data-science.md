# Material-Analyse: Vorlesung 02 (Grundlagen Data Science)

**Analysierte Originalquellen in `original_material/`:**
- `Vorlesung 02 - Grundlagen Data Science.pptx` (82 Folien inkl. Backup, 117 Medien)
- `Vorlesung 03 - Vorgehen Data Science Use Case Fallbeispiel Spotify.pptx` (52 Folien inkl. Backup, 57 Medien)
- `Vorlesung 04 - Case Study Data Science.pptx` (5 Folien, Kreditdaten-Übung)
- 5 relevante Jupyter-Notebooks:
  - `V04_Data Science - Spotify Case study.ipynb` (52 Zellen, ~90.000 Songs, 4 konkrete Hypothesen)
  - `Titanic_Notebook_Update_2026.ipynb` (187 Zellen, univariate & multivariate Analyse)
  - `V04_Data_Science_Use_Case_mit_FeatureEngineering.ipynb` (101 Zellen, bewußt fehlerhafte CSV-Daten, Data Cleaning & Outlier Detection)
  - `V03_Explorative_Datenanalyse - IMDB.ipynb` (50 Zellen) & `V03_Explorative_Datenanalyse_Sustainability - open Ended.ipynb` (35 Zellen)

## Inhaltliche Bestandsaufnahme
1. **Begriff & Wandel von Data Science** (VL 02 Folien 5–8): Harvard CS109, Drew Conway (2010), Brendan Tierney (2012/13), Gartner (2016), NIST (2019).
2. **Workflow & Hypothesentesten** (VL 02 Folien 9–17): 5-Schritte-Workflow nach Harvard CS109 (*Ask an interesting question → Get the Data → Explore the Data → Model the Data → Communicate/Visualize*) + Eric Ries *The Lean Startup* (2011) *Build-Measure-Learn* & MVP-Übung.
3. **Daten, Datenqualität & Datenmanagement** (VL 02 Folien 18–29 & Backup 60–82): Datentypen (Audio, Bild/Pixel, Text/UTF-8), Datenqualitätskriterien (MIT TDQM / DGIQ), Google Dataflow / ETL, Relationale DB, Data Warehouse (Star Schema), NoSQL.
4. **Visualisierung: Schlechte vs. Gute Klassiker** (VL 02 Folien 30–37): Verzerrtes Kreisdiagramm (33% vs. 67%), ARD-Sonntagsfrage (17% kürzer als 15%), Statista Eiscreme vs. Ertrinken (*Correlation ≠ Causation*), Joseph Priestley (1769), John Snow Cholera-Karte (1855), Charles Joseph Minard Rußlandfeldzug (1869).
5. **Deskriptive & Explorative Statistik (EDA) & Data Cleaning** (VL 03 Folien 8–28 & VL 04): Lageparameter (Mean, Median, Modus, Quantile), Streuungsmaße (Spannweite, Varianz, Standardabweichung, Schiefe), Plot-Auswahl (Abela / Seaborn), Data Cleaning (Imputation, Duplikate, Datentypen, Ausreißer, Feature Engineering).
6. **Fallstudien:** Spotify (~90.000 Songs, 4 Hypothesen), Titanic (univariat/multivariat), Loan-Datensatz mit bewußten Fehlern (`;` statt `,`, `"Siebzig"`, Ausreißer `3,365e12`).

## Bewertung (1–5) & Kernbefunde
- **Korrektheit (4.5/5):** Starke Grundlagen und echte Praxisbeispiele. Einzige kleine Schwächen: In den alten Spotify-Zellen sind rohe GenAI-Prompt-Artefakte sichtbar; **Anscombe's Quartet** (warum reine Kennzahlen wie Mean/Varianz ohne Plot täuschen!) fehlt noch und paßt perfekt als Ergänzung.
- **Didaktische Klarheit (4.0/5):** Hervorragende Originalgrafiken (ARD, Shannon-Pie, Eiscreme/Ertrinken, John Snow, Minard). Durch Zusammenführung von VL 02 + VL 03 + VL 04 in eine 90-Minuten-Vorlesung müssen wir die Folien strikt fokussieren (≤ 28 Folien) und die Tiefe (Datenbanken/ETL, Verteilungen, Titanic-Bonus) ins Webbook bzw. in `:::vertiefung`-Boxen auslagern.
- **Wiederverwendbare Originalbilder (direkt aus `research/extracted/vl02/`):**
  - `image9.png` (Drew Conway 2010 Data Science Venn Diagram)
  - `image57.jpeg` (Shannon-Pie 33% größer als 67%)
  - `image58.jpeg` (ARD Bericht aus Berlin 17% kürzer als 15%)
  - `image59.jpeg` (Statista 2020 Drowning Deaths vs. Ice Cream Consumption)
  - `image63.png` (John Snow 1855 Cholera-Karte, Public Domain)
  - `image64.png` (Charles Joseph Minard 1869 Rußlandfeldzug, Public Domain)
