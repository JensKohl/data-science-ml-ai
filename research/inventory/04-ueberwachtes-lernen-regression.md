# Bestandsaufnahme & Mapping: Vorlesung 04 (Überwachtes Lernen I: Regression)

## 1. Gesichertes Ausgangsmaterial (`original_material/`)
- `Vorlesung 06 - Grundlagen ueberwachtes Lernen (tabellarische Daten).pptx` (83 Folien, teilt sich in Regression VL 04, Klassifikation/Ensembles VL 05 und Evaluation VL 06)
- `Vorlesung 07 - Anwendungsfall - Überwachtes Lernen (tabellarische Daten).pptx` (34 Folien, end-to-end Tabellen-Workflow)
- `V06_Supervised Learning Regression.ipynb` (Verrauschte Sinuskurve mit 80 Trainingspunkten `RandomState(1)`: Lineare Regression, Polynom, k-NN `uniform` vs. `distance`, Entscheidungsbaum)

## 2. Übernommen, geschärft & ergänzt in `lectures/de/04-ueberwachtes-lernen-regression.md`
- **Originalgrafiken übernommen (`assets/figures/`):**
  - `04-orig-supervised-vs-unsupervised.png` (Vergleichstabelle Überwacht vs. Unüberwacht nach Gröner & Heinecke, *Kollege KI*, 2019)
  - `04-orig-ml-workflow.jpeg` (End-to-End-ML-Workflow von Business Problem Framing bis Monitoring & Re-Training)
  - `04-orig-underfit-overfit.png` (Dreiervergleich Underfit / Optimal / Overfit)
  - `01-orig-california-housing.png` (Kalifornien-Karte aus VL 01 als visueller Rückgriff für die Case Study)
- **Fachliche Korrekturen, historische Präzisierung & neue Grafiken:**
  - **Historie Kleinste Quadrate:** Präzisiert auf A.-M. Legendre (1805, Erstpublikation) und C. F. Gauß (bereits **1795** entwickelt und angewandt, 1801 Bahnbestimmung von Ceres, **1809** publiziert in *Theoria motus*).
  - **Verlustfunktionen & Ausreißer (`04-mse-vs-mae-ausreisser.png`):** Fehlerquadrate geometrisch visualisiert und an 10 Wohnungen + 1 Luxus-Penthouse (`3.450 €`) gezeigt, warum MSE kippt und MAE stabil bleibt.
  - **Gradient Descent & Lernrate $\eta$ (`04-supervised-lernzyklus.drawio.svg`, `04-gradient-descent-lernrate.drawio.svg`):** 4-Schritt-Lernzyklus sowie Gegenüberstellung zu kleiner, optimaler und divergierender Lernrate $\eta$.
  - **Entlarvung der In-Sample-Falle im Sinus-Notebook (`04-sinus-modellvergleich.png` + Live-Demo `04_regression_sinus_gradient`):** Im Alt-Notebook wurde `r2_score(y, model.predict(X))` nur auf den 80 verrauschten Trainingspunkten gemessen (`k-NN distance` ergab scheinbar perfektes `R² = 1,00`). Jetzt wird konsequent **Train-$R^2$** gegen das **wahre Test-$R^2$ auf $\sin(x)$** gestellt (`Polynom Grad 4 + Ridge` erreicht `0,98` gegen `0,91` bei `k-NN distance`), ergänzt um Funktionsprinzip sowie `+`/`−` Vor- und Nachteile aller vier Modellfamilien.
  - **Regularisierung (`04-ridge-vs-lasso.png`):** Polynom Grad 12 ohne Strafe vs. Ridge ($L_2$, Hoerl & Kennard 1970) und Lasso ($L_1$, Tibshirani 1996, setzt 11 von 12 Termen exakt auf null).
  - **Fokussierung (Option 3B):** VL 04 bleibt 100 % auf stetige Regression fokussiert; die **Logistische Regression** eröffnet nahtlos **Vorlesung 05** als einfachster Klassifikator samt Modellvergleich aller Klassifikationsverfahren.
  - **Case Study California Housing (`04-california-housing-case.png`):** 20.640 Zensus-Bezirke (Pace & Barry 1997), 4-Stufen-Modellaufbau (Baseline `RMSE 114.486 $ / R² 0,00` $\rightarrow$ Polynom Grad 2 + Ridge `RMSE 63.076 $ / R² 0,70`), Zensus-Deckelung bei `500.000 $` und Koeffizientenvergleich OLS vs. Lasso.
