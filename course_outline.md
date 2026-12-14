# Einführung in Machine Learning & Künstliche Intelligenz: 13-Wochen-Kursplan

> **Zielgruppe:** Interdisziplinäre Einführung für Studierende aller Fachrichtungen (z. B. Wirtschaftswissenschaften, Psychologie, Sozial-, Natur- und Ingenieurwissenschaften sowie Selbstlernende auf GitHub).
> **Sprache:** Deutsch (Basisversion; spätere Übersetzung ins Englische vorgesehen).
> **Prinzip:** **Single Source of Truth**. Jede Vorlesung liegt in genau einer Markdown-Datei.
> - **Webseite (Skript):** Vollständiger, flüssig lesbarer Lehrtext ohne 90-Minuten-Limit, inklusive ausführlicher Beispiele, interaktiver Marimo-Notebooks, Diagramme und klar markierter **optionaler Vertiefungen** (*„Vertiefung (optional): Für alle, die tiefer in Mathematik & Technik einsteigen möchten“*).
> - **Folien (90-Minuten-Vorlesung):** Kuratierte, visuelle Auswahl (~30 bis 40 Folien) aus derselben Markdown-Datei mittels Markern (`:::slide` für gemeinsame Kerninhalte und Diagramme, `:::slide-only` für Folientitel, Roadmap und kompakte Stichpunkte, `:::vertiefung` rein für die Webseite).

---

## Kursarchitektur im Überblick (4 Parts, 13 Wochen)

| Part | Woche | Titel | Leitfrage |
|---|---|---|---|
| **I. Grundlagen: Daten & Muster** | 01 | Einführung & Übersicht: Von Daten zu Künstlicher Intelligenz | Warum verändern Daten, ML & KI heute fast jede Disziplin, und wie kam es zu diesem Durchbruch? |
| | 02 | Grundlagen Data Science: Workflow, Visualisierung & EDA | Wie entdecken *Menschen* systematisch Muster und Hypothesen in Daten? Wie lassen sich diese verifizieren? |
| | 03 | Unüberwachtes Lernen: Muster, Anomalien & Embeddings | Wie entdeckt erstmals die *Maschine* selbstständig Muster, Anomalien, Gruppen und Ähnlichkeiten? |
| **II. Klassisches Machine Learning** | 04 | Überwachtes Lernen I: Regression | Wie lernt ein Modell selbständig aus Beispielen und eigenen Fehlern präzise Vorhersagen zu treffen, ohne Zufälle bloß auswendig zu lernen? |
| | 05 | Überwachtes Lernen II: Klassifikation, Entscheidungsbäume & Ensembles | Wie treffen moderne Modelle Entscheidungen für tabellarische Daten? |
| | 06 | Modell-Evaluation, Generalisierung & Fallstricke in der Praxis | Woher wissen wir, ob ein Modell wirklich gut ist oder uns täuscht? Welche systematischen Schwächen gibt es, und was kann man dagegen tun? |
| **III. Deep Learning & Verantwortung** | 07 | Neuronale Netze & Deep Learning Grundlagen *(PyTorch)* | Wie funktionieren Neuronale Netze, und warum lösen sie Probleme, an denen klassische Modelle scheitern? |
| | 08 | Computer Vision: CNNs, Data Augmentation & Transfer Learning *(PyTorch)* | Wie „sehen“ Maschinen Bilder? Wie nutzen wir vortrainiertes Wissen und was bringt das? |
| | 09 | Explainable AI (XAI), Bias, Fairness & KI-Regulierung | Warum trifft ein Modell eine Entscheidung? Sind solche Entscheidungen fair und legal? Was sind Herausforderungen und wie kann man diese lösen? |
| **IV. GenAI, Agenten & Praxis** | 10 | Sequentielle Daten, Transformer & wie LLMs entstehen | Wie verarbeiten Maschinen Sprache, Zeitreihen und Kontext? Wieso hat sich der Transformer durchgesetzt? |
| | 11 | Generative AI in der Praxis: Prompting, RAG, Halluzinationen & Diffusion | Wie nutzen wir LLMs & Bild-KI effektiv? Wo liegen ihre Grenzen? Was sind systematische Herausforderungen und wie kann man diese lösen? |
| | 12 | Agentic AI: Von Chatbots zu autonomen Systemen | Wie werden aus Chatbots autonome Agenten, und wie baut man sie zuverlässig und sicher für die Praxis? |
| | 13 | Reinforcement Learning: Von Spielen zu Reasoning-Modellen | Wie lernen Systeme durch Ausprobieren, Belohnung und Feedback? Wieso ist das relevant für LLMs? Was sind die Vor- und Nachteile von RL? |

---

## Vorlesung 01: Einführung & Übersicht: Von Daten zu Künstlicher Intelligenz

- [ ] **Übersicht & Alltagsrelevanz**
  - Wo begegnet uns ML/KI im studentischen Alltag? (Spotify-Mix, Instagram-/TikTok-Feed, Navigations-ETA, Spam-Filter, ChatGPT/Claude, medizinische Diagnostik, Forschungs-Tools).
  - Warum sollte man, unabhängig vom Studienfach, verstehen, wie diese Systeme funktionieren, was sie leisten können und wo sie scheitern?
- [ ] **Kurze Einführung**
  - Abgrenzung: **Data Science** (Mensch gewinnt Erkenntnisse aus Daten) vs. **Machine Learning** (Algorithmus lernt Muster aus Daten) vs. **Deep Learning** vs. **Generative AI & Agenten**.
  - Kernidee: **Regelbasierte Programmierung vs. Lernen aus Daten**.
  - **Kurze Historie der KI:** 1950 Turing & 1956 Dartmouth, KI-Winter, 1997 Deep Blue, 2012 Deep Learning (AlexNet/GPUs), 2017 Transformer, ab 2022 GenAI & Agenten.
  - Die 4 Grundvoraussetzungen moderner KI: **Algorithmen, Rechenleistung (Moore's Law / GPUs), Daten, Menschen**.
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:* Kurze Historie & Meilensteine (Deep Blue, AlphaGo „Move 37“, AlphaFold, GenAI & Coding-/Research-Agenten); Übersicht der 3 ML-Paradigmen (Unsupervised, Supervised, Reinforcement); Datenbasierte Systeme & Geschäftsmodelle; warum moderne Datenmengen und Rechenleistung verteilte **Cloud-Infrastruktur** (AWS, Google Cloud, Azure) statt einzelner Laptops erfordern.
  - *Web-Skript-Extras:* Ausführlichere Historie der KI-Winter und Durchbrüche; interaktive Zeitleiste; Business Model Canvas für datenbasierte Anwendungen.
  - *Vertiefung (optional):* Skalierungsgesetze (Daten vs. Rechenleistung vs. Modellgröße) und Back-of-the-Envelope-Kapazitätsabschätzung für datenintensive Systeme.
- [ ] **Case Study: Wie funktioniert ein daten- und ML-intensives System? (Instagram & YouTube)**
  - *Kern (Folien & Web-Skript):* **Instagram** vom datenintensiven verteilten System bis zur KI-Schicht (Anforderungen, Speicher-/Leselast in TB/PB, APIs, Grob- vs. skalierbare Architektur) erweitert um Metas publizierte **ML-Architektur**: Computer-Vision-/NLP-Moderation beim Upload (`UploadImage`) sowie **2-stufiges Recommender-System** (`GetFeed`: Candidate Retrieval mit Embeddings → Deep-Learning-Ranking).
  - *Web-Skript-Vergleich & Literaturanker:* **YouTube Recommendations** (Covington et al., Google 2016) als klassisches peer-reviewtes Paper desselben 2-Stufen-Musters (Video-Korpus → Candidate Generation → Ranking).
  - *Lernziel:* Verstehen, woher die riesigen Datenmengen für ML stammen, warum reale Systeme verteilte Cloud-Infrastruktur benötigen und wie fast alle Themen dieses Kurses in einer einzigen Alltags-App zusammenspielen *(wird in Vorlesung 6 und 12 wieder aufgegriffen)*.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - AI for Science (AlphaFold, AlphaEvolve, Wetterprognose, Medikamentenentwicklung) und der Übergang von Werkzeugen zu autonomen Forschungs- und Software-Agenten.
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Taxonomie KI → ML → Deep Learning → GenAI; KI-Zeitleiste; Regeln vs. Lernen; High-Level-Datenpipeline.
  - *Draw.io:* Skalierbare Instagram-Systemarchitektur (Grob- vs. skaliertes Design).
  - *Marimo (WASM):* Mini-Demo „Regel vs. ML-Modell“ (interaktiv: selbst Schwellenwerte raten vs. Algorithmus lernt Grenze aus Daten).
- [ ] **Literatur**
  - Gröner & Heinecke: *Kollege KI*
  - Domingos (2012): *A Few Useful Things to Know About Machine Learning*
  - Covington, Adams & Sargin (2016): *Deep Neural Networks for YouTube Recommendations* (Google)
  - Meta Engineering Blog: *Powered by AI: Instagram's Explore Recommender System*
  - Kleppmann: *Designing Data-Intensive Applications* (Kap. 1 für Interessierte)
- [ ] **Weitere Links**
  - AlphaGo-Dokumentation (YouTube), DeepMind AlphaFold Blog, Stanford AI Index Report (aktuell).

---

## Vorlesung 02: Grundlagen Data Science: Workflow, Visualisierung & Explorative Datenanalyse (EDA)

- [ ] **Übersicht & Alltagsrelevanz**
  - Daten und Grafiken begegnen uns täglich in Nachrichten, Studien, Social Media und im Studium, und oft werden sie bewusst oder unbewusst irreführend eingesetzt.
  - Warum Data Science das unverzichtbare Fundament für ML ist (*„Garbage in, garbage out“*): Bevor der Computer lernt, müssen Menschen Daten verstehen, säubern, Hypothesen formulieren und verifizieren.
- [ ] **Kurze Einführung**
  - Der generische **5-Schritte-Workflow** (nach Harvard CS109): *Ask an interesting question → Get the Data → Explore the Data → Model the Data → Communicate/Visualize*.
  - **Iteratives Hypothesentesten (Build–Measure–Learn / MVP):** Warum man Hypothesen früh und mit minimalem Aufwand an echten Daten prüft und verifiziert, statt monatelang im Blindflug zu bauen (Brücke zwischen wissenschaftlicher Methode und Lean Startup).
  - Datentypen (tabellarisch, Text, Bild, Audio) und Kernkriterien guter Datenqualität.
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:* Gute vs. schlechte Visualisierungen (abgeschnittene Achsen, verzerrte Maßstäbe; historische Klassiker: John Snows Cholera-Karte, Minards Russlandfeldzug); **Korrelation ≠ Kausalität** (Scheinkorrelationen & Confounder); Deskriptive Statistik (Mean, Median, Modus, Quantile, Varianz, Standardabweichung, Schiefe); Explorative Datenanalyse (EDA), visuelle Hypothesenprüfung und Grundlagen des Data Cleaning / Feature Engineering (Imputation, Duplikate, Ausreißer, neue Merkmale bilden).
  - *Web-Skript-Extras:* Ausführlicher Plot-Auswahl-Guide (wann Histogramm, Boxplot, Scatterplot, Violinplot?); zweites Vergleichsbeispiel **Titanic** (univariate & multivariate Überlebensanalysen) als ergänzendes Selbstlern-Kapitel.
  - *Vertiefung (optional):* (1) Datenmanagement at Scale: Relationale Datenbanken, Data Warehouses (Star Schema), NoSQL & ETL-Pipelines; (2) Wichtige statistische Verteilungen (Normal-, Poisson-, Exponential-, Gleichverteilung), Schiefe & Wölbung sowie Grundidee statistischer Hypothesentests.
- [ ] **Case Study: Explorative Analyse von 90.000 Songs (Spotify-Datensatz)**
  - Vollständiger Durchlauf des 5-Schritte-Workflows: Fragestellungen und Hypothesen formulieren (*Was macht beliebte Songs aus? Hängen Energy, Danceability und Popularity zusammen?*), Daten inspizieren (`describe`), bereinigen, neue Features bauen und Hypothesen visuell überprüfen.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Kausale Inferenz (Randomisierte Experimente / A/B-Tests, Simpson's Paradox, Directed Acyclic Graphs) und modernes Data Engineering (Lakehouse-Architekturen, DuckDB/Polars).
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* 5-Schritte-Data-Science-Workflow; Build–Measure–Learn-Schleife; Entscheidungsbaum „Welcher Plot für welche Frage?“.
  - *Draw.io:* Datenmanagement-Pipeline (Rohdaten → ETL → Analyse) für das Web-Skript.
  - *Marimo (WASM):* Interaktives EDA-Notebook auf Spotify-Auszug (Filter für Genre, Vergleich Mean vs. Median bei Ausreißern, interaktive Histogramme & Scatterplots mit Altair/Matplotlib/Seaborn) sowie Bonus-Notebook Titanic.
- [ ] **Literatur**
  - James, Witten, Hastie & Tibshirani: *An Introduction to Statistical Learning (ISLP)* (freies E-Book)
  - Spiegelhalter: *The Art of Statistics: Learning from Data*
  - Ries: *The Lean Startup* (Konzept Build–Measure–Learn)
  - Huff: *How to Lie with Statistics* / Wheelan: *Naked Statistics*
- [ ] **Weitere Links**
  - Harvard CS109 Data Science, Spurious Correlations (tylervigen.com), From Data to Viz (data-to-viz.com), PyGWalker & Seaborn Galerie.

---

## Vorlesung 03: Unüberwachtes Lernen: Muster, Anomalien & Embeddings

- [ ] **Übersicht & Alltagsrelevanz**
  - Wie gruppiert Spotify Millionen Songs in Stimmungen, wie erkennen Banken verdächtige Buchungen ohne vorherige Betrugsbeispiele, und wie clustern Werbenetzwerke Nutzerprofile?
  - Nahtlose Brücke aus Vorlesung 2: Was wir in Data Science mühsam von Hand gesucht haben (Muster, Gruppen, Ausreißer, Ähnlichkeiten), übernimmt jetzt erstmals der Algorithmus automatisch und **ohne vorgegebene Labels**.
- [ ] **Kurze Einführung**
  - Was ist **Unsupervised Learning**? Lernen von verborgenen Strukturen, Gruppen und Repräsentationen ohne Zielvariable $y$.
  - Die drei Kernanwendungen: **Clustering** (Gruppen finden), **Anomalieerkennung** (Ausreißer isolieren) und **Repräsentationslernen / Embeddings** (Ähnlichkeit messbar machen).
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:* **K-Means-Algorithmus** Schritt für Schritt (Zentroide, Distanz, Neuberechnung, Konvergenz) samt Wahl von $k$ mit der **Ellbogen-Methode** (und Grenzen von K-Means); **Anomalieerkennung mit Isolation Forest** (Ausreißer bereinigen *vor* dem Clustering); Datenschutz-Realitätscheck (Xandr-Leak: automatisches Nutzer-Clustering); **Embeddings & Ähnlichkeitssuche** (Objekte als Vektoren im Raum).
  - *Web-Skript-Extras:* **Warenkorbanalyse / Assoziationsregeln** (Support, Confidence, Lift am Online-Retail-Beispiel); **DBSCAN** (Cluster beliebiger Form) & **Dimensionsreduktion (PCA)** intuitiv erklärt; Vor- und Nachteile von Unsupervised Learning (menschliche Interpretation bleibt nötig!).
  - *Vertiefung (optional):* (1) Zielfunktion von K-Means (Within-Cluster Sum of Squares), Silhouette-Score & K-Means++ Initialisierung; (2) Kosinus-Ähnlichkeit vs. Euklidische Distanz & Intuition der Hauptkomponentenanalyse (PCA / Varianzmaximierung).
- [ ] **Case Study: Kundensegmentierung & Spotify-Musikempfehlungen at Scale**
  - *Hands-on Teil:* Ausreißer-Filterung (Isolation Forest) und K-Means-Clustering auf einem realen Datensatz (z. B. Kredit-/App-Nutzungsdaten) inkl. Ellbogen-Plot und inhaltlicher Interpretation der Segmente.
  - *At-Scale-Teil:* Wie Spotify 100 Mio. Songs vollautomatisch empfiehlt (Öffentliche Playlists → Song-Embeddings → K-Means-Vorfilterung → Approximate Nearest Neighbors in Millisekunden).
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Self-Supervised Learning (die Brücke zu modernen Foundation Models), UMAP/t-SNE für hochdimensionale Visualisierung und Vektordatenbanken (Grundlage für RAG in Vorlesung 11).
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Unsupervised-Workflow; Spotify-Empfehlungspipeline (Playlists → Embeddings → K-Means → ANN).
  - *Draw.io:* Geometrische Intuition von Vektorraum & Embeddings („ähnliche Songs liegen nah beieinander“).
  - *Marimo (WASM):* Interaktiver K-Means- & Isolation-Forest-Spielplatz (Slider für Anzahl Cluster $k$, Contamination-Rate und Schritt-für-Schritt-Iteration der Zentroide mit Live-Ellbogenkurve).
- [ ] **Literatur**
  - James et al.: *An Introduction to Statistical Learning* (Kap. 12: Unsupervised Learning)
  - Géron: *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Kap. 8 & 9)
  - Thorndike (1953): *Who Belongs in the Family?* (Ursprung der Ellbogen-Methode)
- [ ] **Weitere Links**
  - Interaktive K-Means-Visualisierung (shabal.in/visuals/kmeans), Visualizing DBSCAN (naftaliharris.com), TensorFlow Embedding Projector (projector.tensorflow.org).

---

## Vorlesung 04: Überwachtes Lernen I: Regression, Verlustfunktionen & Gradient Descent

- [ ] **Übersicht & Alltagsrelevanz**
  - Wie schätzen Immobilienportale den Mietpreis einer Wohnung, wie prognostiziert die Bahn Verspätungen oder ein Energieversorger den Strombedarf morgen?
  - Warum diese Vorlesung der Schlüssel zu allem Folgenden ist: Hier verstehen Studierende zum ersten Mal den **Kernmechanismus, wie fast jedes ML- und Deep-Learning-Modell tatsächlich lernt** (Vorhersage, Fehler messen, Parameter verbessern).
- [ ] **Kurze Einführung**
  - Was ist **Supervised Learning**? Lernen einer Abbildung $X \to y$ aus gelabelten Beispielen.
  - Unterschied **Regression** (stetiger Zahlenwert, z. B. Mietpreis) vs. **Klassifikation** (diskrete Kategorie, z. B. krank/gesund).
  - Grundprinzip der **Linearen Regression**: Die „beste“ Gerade (bzw. Hyperebene) durch Datenpunkte finden.
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:* **Verlustfunktionen (Loss Functions)** intuitiv (MAE, MSE, RMSE und Gütemaß $R^2$: warum bestraft MSE Ausreißer stärker?); **Gradient Descent** anschaulich (*„Abstieg ins Tal bei Nebel“*, Bedeutung der **Lernrate** $\eta$: zu klein vs. zu groß); **Interaktiver Modellvergleich an der verrauschten Sinuskurve** (Lineare Regression, Polynom/Ridge, k-NN, SVR, Entscheidungsbaum mit Funktionsweise, Vor-/Nachteilen und Train- vs. Test-$R^2$); Features skalieren & kodieren (One-Hot-Encoding, Standardisierung); Problem zu vieler Features / Overfitting und Intuition von **Regularisierung** (Ridge/Lasso als „Komplexitätsbremse“).
  - *Web-Skript-Extras:* Multiple Regression und Interpretation von Koeffizienten (inkl. Warnung vor Multikollinearität & Kausalitätsfehlschlüssen); Vergleich Lineare vs. Polynomielle Regression.
  - *Vertiefung (optional):* (1) Analytische Lösung (Ordinary Least Squares / Normalengleichung) vs. iterative Optimierung mit partiellen Ableitungen im Gradient Descent; (2) L1- (Lasso) vs. L2-Regularisierung (Ridge) geometrisch (Raute vs. Kreis und Sparsity).
- [ ] **Case Study: Wohnungs- & Immobilienpreise vorhersagen (California Housing / Mietspiegel)**
  - Vollständiger Supervised-Workflow in Python (`scikit-learn`): Features inspizieren, Train/Test-Split, Lineare Regression trainieren, Residuen analysieren, Regularisierung testen und Koeffizienten kritisch interpretieren.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Stochastischer Gradient Descent (SGD) & adaptive Optimizer (Adam als direkter Übergang zu Neuronalen Netzen in Vorlesung 7), Generalisierte Lineare Modelle (GLMs) und Quantilregression für Unsicherheitsintervalle.
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Supervised-Learning-Zyklus (Daten → Modell → Loss → Optimierer → Update); Regression vs. Klassifikation.
  - *Draw.io:* Verlustlandschaft (Loss Surface) mit Gradient-Descent-Schritten (optimale, zu kleine, zu große Lernrate); Sigmoid-Übergang.
  - *Marimo (WASM):* Interaktiver Regressions- & Gradient-Descent-Simulator (Slider für Steigung, Achsenabschnitt, Lernrate & Polynomgrad mit Live-Darstellung von Datenpunkten, Residuen und Loss-Kurve).
- [ ] **Literatur**
  - James et al.: *An Introduction to Statistical Learning* (Kap. 3: Linear Regression, Kap. 4: Logistic Regression)
  - Burkov: *The Hundred-Page Machine Learning Book*
  - Géron: *Hands-On Machine Learning* (Kap. 4: Training Models)
- [ ] **Weitere Links**
  - MLU-Explain: Linear & Logistic Regression (mlu-explain.github.io), StatQuest: Gradient Descent (YouTube), Seeing Theory (seeing-theory.brown.edu).

---

## Vorlesung 05: Überwachtes Lernen II: Klassifikation, Entscheidungsbäume & Ensembles

- [ ] **Übersicht & Alltagsrelevanz**
  - Viele reale Entscheidungen sind nicht linear, z. B. ob eine Patientin stationär aufgenommen werden muss, ob eine Transaktion Betrug ist oder ob ein Studienabbruch droht.
  - Warum baumbasierte **Ensemble-Modelle** (Random Forest, XGBoost) trotz des Deep-Learning-Hypes bis heute der **Goldstandard für tabellarische Daten** in Wissenschaft, Medizin und Wirtschaft sind.
- [ ] **Kurze Einführung**
  - Einstieg mit dem einfachsten linearen Klassifikator: **Logistische Regression** (Sigmoid-Kurve wandelt $w^\top x + b$ in Wahrscheinlichkeiten zwischen 0 und 1; Log-Loss / Binary Cross-Entropy) und ihre Grenze bei nichtlinearen Entscheidungsgrenzen.
  - Grundidee von **Entscheidungsbäumen (Decision Trees):** Daten schrittweise durch gezielte Ja/Nein-Fragen in möglichst „reine“ Gruppen aufteilen (wie das Spiel „Wer bin ich?“).
  - Stärken (nicht-linear, gut interpretierbar, kaum Skalierung nötig) und die zentrale Schwäche: **starke Neigung zu Overfitting** (Auswendiglernen einzelner Datenpunkte).
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:* Visueller & methodischer Vergleich der wichtigsten Klassifikations-Modellfamilien (**Logistische Regression, k-NN, SVM, Naive Bayes, Entscheidungsbaum, Random Forest, XGBoost**); wie wählt ein Baum die beste Trennfrage? (Intuition von Reinheit / Informationsgewinn); Kontrolle der Baumtiefe (Overfitting vs. Underfitting); **Ensemble Learning** (*„Weisheit der Vielen“*):
    - **Bagging → Random Forest:** Viele unabhängige Bäume auf Zufallsstichproben stimmen ab (reduziert Varianz).
    - **Boosting → Gradient Boosting (XGBoost / LightGBM):** Bäume lernen nacheinander gezielt aus den Fehlern der Vorgänger (höchste Genauigkeit auf Tabellen).
    - **Feature Importance:** Welche Merkmale treiben die Entscheidung?
  - *Web-Skript-Extras:* Kompakter Algorithmen-Kompass für klassisches ML: **k-Nearest Neighbors (kNN)**, **Support Vector Machines (SVM)** und **Naive Bayes** im direkten Vergleich (Stärken, Schwächen, typische Einsatzgebiete).
  - *Vertiefung (optional):* (1) Berechnung von Gini-Impurity & Entropie / Information Gain an einem Mini-Datensatz; (2) Mathematische Intuition von Gradient Boosting (Fitten auf Pseudo-Residuen) und Vergleich Bagging vs. Boosting.
- [ ] **Case Study: Stationäre Krankenhaus-Einweisung vorhersagen (`Krankenhaus.csv`)**
  - Praxislauf mit realen Laborwerten (4.400 Patienten): Datentypen & Encoding bereinigen → Baseline → Decision Tree (~69 % Genauigkeit, Overfitting sichtbar machen) → Random Forest → XGBoost/HistGradientBoosting → Vergleich von Performance & Feature Importance.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Tabular Foundation Models (z. B. TabPFN als vortrainierter Transformer für kleine tabellarische Datensätze) und AutoML-Pipelines.
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Entscheidungsbaum-Beispiel; Bagging (parallel) vs. Boosting (sequentiell); Algorithmen-Entscheidungsmatrix für tabellarische Daten.
  - *Draw.io:* Vergleich von Entscheidungsgrenzen (Linear vs. Einzelbaum vs. Random Forest vs. Boosting).
  - *Marimo (WASM):* Interaktiver Baum- & Ensemble-Explorer (Slider für `max_depth`, Anzahl Bäume `n_estimators` und Vergleich Decision Tree vs. Random Forest vs. Gradient Boosting auf dem Krankenhaus-Datensatz).
- [ ] **Literatur**
  - James et al.: *An Introduction to Statistical Learning* (Kap. 8: Tree-Based Methods)
  - Chen & Guestrin (2016): *XGBoost: A Scalable Tree Boosting System*
  - Grinsztajn et al. (2022): *Why do tree-based models still outperform deep learning on tabular data?*
- [ ] **Weitere Links**
  - R2D3: *Eine visuelle Einführung ins maschinelle Lernen* (r2d3.us, auf Deutsch), MLU-Explain: Decision Trees & Random Forest, Scikit-Learn User Guide.

---

## Vorlesung 06: Modell-Evaluation, Generalisierung & Fallstricke in der Praxis

- [ ] **Übersicht & Alltagsrelevanz**
  - Ein Betrugs- oder Krankheitstest mit **„99 % Genauigkeit“** kann in der Praxis völlig wertlos sein, und ein Modell, das im Labor glänzt, kann im Alltag katastrophal versagen.
  - Warum Evaluation die wichtigste Kompetenz für alle ist, die KI-Ergebnisse bewerten, kritisch hinterfragen oder verantworten müssen (egal ob in Psychologie, Medizin, Wirtschaft oder Technik).
- [ ] **Kurze Einführung**
  - Das Ziel von ML ist **Generalisierung** (Leistung auf *unbekannten* Daten), nicht Auswendiglernen.
  - **Bias–Variance Trade-off** anschaulich (Prüfungsvorbereitungs-Analogie: Underfitting = zu wenig gelernt, Overfitting = Altklausuren auswendig gelernt).
  - Warum man **immer** mit einer simplen **Baseline** startet.
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus (Systematische Schwächen & konkrete Gegenmaßnahmen):*
    - Saubere Datenaufteilung: **Train / Validation / Test** und **k-Fold Cross-Validation**.
    - **Data Leakage** (die gefährlichste Praxis-Falle) und wie man es verhindert: Zielvariable leakt in Features, Skalierung vor dem Split, zeitliches Leakage bei Zeitreihen → Gegenmaßnahme: strikte Pipelines & zeitliche Splits.
    - **Unbalancierte Daten & Confusion Matrix:** Accuracy-Paradoxon, True/False Positives & Negatives, **Precision, Recall, Spezifität, F1-Score** und **Schwellenwert-Steuerung (Thresholding)** je nach Fehlerkosten (z. B. übersehene Krankheit vs. Fehlalarm).
    - **Bayes'sches Denken & die Base-Rate Fallacy (Prävalenz-Falle):** Warum ein Test mit 99 % Sensitivität und 95 % Spezifität bei einer seltenen 1-%-Erkrankung überwiegend Fehlalarme liefert, und wie sich Wahrscheinlichkeiten durch neue Evidenz aktualisieren.
  - *Web-Skript-Extras:* **ROC-Kurve & AUC** vs. **Precision-Recall-Kurve**; systematische Hyperparameter-Optimierung (Grid Search, Random Search, Bayesian Optimization); zweites Übungsbeispiel **Direktmarketing (Bank)** mit expliziter Kosten-/Nutzen-Abwägung.
  - *Vertiefung (optional):* (1) **Formales Bayes-Theorem & Bayes'sche Inferenz** ($P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$), mehrstufiges Updating nach einem zweiten Test und Brücke zum Naive-Bayes-Klassifikator; (2) Stratified & Time-Series Cross-Validation, Nested CV und formale Bias–Variance-Zerlegung.
- [ ] **Case Study: Seltene Diagnose & Direktmarketing: Wenn Fehler unterschiedlich teuer sind**
  - Interaktive Analyse eines stark unbalancierten Datensatzes (z. B. medizinische Diagnose / Direktmarketing-Kampagne): Vergleich von Accuracy vs. Precision/Recall, Aufdecken und Beheben eines eingebauten Data-Leakage-Bugs und Finden des optimalen Entscheidungsschwellenwerts unter realen Fehlerkosten.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - **Vom Notebook in die Cloud (MLOps & Data Drift):** Was passiert, nachdem ein Modell evaluiert wurde und in Produktion (AWS, Google Cloud, Azure) geht? Warum sich Datenverteilungen über die Zeit verschieben (Data/Concept Drift) und kontinuierliches Monitoring sowie AutoML-Pipelines nötig sind *(Callback zu Vorlesung 1)*.
  - Wahrscheinlichkeitskalibrierung, Conformal Prediction und Evaluation generativer Systeme (Ausblick auf LLM-Evals in Vorlesung 12).
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Train/Val/Test vs. 5-Fold Cross-Validation; Data-Leakage-Checkliste; Confusion Matrix & Fehlerarten; MLOps-Lifecycle mit Data-Drift-Schleife.
  - *Draw.io:* Bias–Variance-U-Kurve; Bayes-Häufigkeitsbaum („1.000 Personen“-Visualisierung der Base-Rate Fallacy).
  - *Marimo (WASM):* (1) **Interaktiver Bayes- & Base-Rate-Simulator** (Slider für Prävalenz, Sensitivität, Spezifität zeigen live die positive Vorhersagekraft); (2) **Interaktiver Threshold- & Confusion-Matrix-Explorer** (Slider verschiebt Entscheidungsgrenze, Precision, Recall, F1 und Gesamtkosten aktualisieren sich live).
- [ ] **Literatur**
  - Ng: *Machine Learning Yearning* (freies E-Book)
  - Google Research: *Deep Learning Tuning Playbook*
  - Kapoor & Narayanan (2023): *Leakage and the Reproducibility Crisis in Machine-Learning-Based Science*
  - Gigerenzer: *Risk Savvy / Risiko* (natürliche Häufigkeiten & Base-Rate Fallacy)
- [ ] **Weitere Links**
  - MLU-Explain: Precision & Recall, ROC & AUC, Bias–Variance Trade-off; 3Blue1Brown: *Bayes theorem, the geometry of changing beliefs* (YouTube).

---

## Vorlesung 07: Neuronale Netze & Deep Learning Grundlagen *(PyTorch)*

- [ ] **Übersicht & Alltagsrelevanz**
  - Klassische tabellarische Modelle stoßen bei Bildern, Sprache, Musik und Video an harte Grenzen. Fast jeder moderne KI-Durchbruch (Spracherkennung, Übersetzung, Bild- & Text-KI) basiert auf **Neuronalen Netzen**.
  - Ziel dieser Vorlesung: Die „Black Box“ öffnen und verstehen, dass ein Neuronales Netz kein geheimnisvolles Gehirn ist, sondern geschickt zusammengeschaltete Bausteine aus Vorlesung 4 (Gewichte, Bias, Loss, Gradient Descent).
- [ ] **Kurze Einführung**
  - Vom linearen Modell zum **Perceptron / künstlichen Neuron** (Inputs, Gewichte $w_i$, Bias $b$, gewichtete Summe, **Aktivierungsfunktion**).
  - Warum brauchen wir **Aktivierungsfunktionen** (ReLU, Sigmoid, Softmax) und mehrere **Hidden Layers** (Multi-Layer Perceptron / Deep Learning)? Ohne Nicht-Linearität bricht jedes tiefe Netz zu einer simplen Geraden zusammen.
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:* Architektur (Input, Hidden, Output Layer; Fully Connected / `nn.Linear`); Der 4-Schritte-Trainingszyklus: **Forward Pass → Loss-Berechnung → Backpropagation (Fehleranteil zurückreichen) → Gewichts-Update (Optimizer)**; Die wichtigsten **Hyperparameter** im Zusammenspiel: **Epochen, Batch Size, Learning Rate, Optimizer (SGD vs. Adam)**; Overfitting bekämpfen mit **Dropout** und **Early Stopping**.
  - *Web-Skript-Extras:* Ausführlicher Vergleich der Aktivierungsfunktionen (ReLU, GELU, Sigmoid, Tanh, Softmax); Verlustfunktionen für Regression vs. binäre vs. Mehrklassen-Klassifikation; saubere Einführung in die Grundstruktur eines **PyTorch-Modells** (`nn.Module`, Training-Loop).
  - *Vertiefung (optional):* (1) **Backpropagation & Kettenregel** konkret durchgerechnet an einem 2-Schichten-Mini-Netzwerk; (2) Universal Approximation Theorem, Vanishing Gradients & Weight Initialization (He/Xavier).
- [ ] **Case Study: Komplexe Muster lernen: Interaktives Neuronales Netz mit PyTorch**
  - Vergleich: Warum scheitert eine lineare/logistische Grenze an verschachtelten Mustern (z. B. Spiralen, Kreise oder nicht-lineare Patientengruppen), und wie lernt ein kleines PyTorch-MLP Schritt für Schritt eine präzise Entscheidungsgrenze? Live-Beobachtung von Trainings- vs. Validierungskurven (Underfitting, Optimum, Overfitting und Dropout).
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Residual Connections (Skip Connections: warum Netze mit hunderten Schichten trainierbar wurden), Normalisierungsschichten (BatchNorm, LayerNorm) und Hardware-Beschleunigung (GPUs/TPUs & Matrixmultiplikation).
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Aufbau eines Neurons; 4-Schritte-Trainingszyklus (Forward → Loss → Backprop → Update); Hyperparameter-Wirkungsmatrix.
  - *Draw.io:* Mehrschichtiges MLP mit hervorgehobenen Gewichten, Aktivierungen und Dropout-Maskierung.
  - *Marimo (WASM) / PyTorch-Notebook:* Interaktiver Entscheidungsgrenzen-Simulator (wie TensorFlow Playground, in eigenem Marimo-Notebook: Anzahl Hidden-Neuronen, Aktivierung, Lernrate und Dropout live verstellbar) sowie sauberes PyTorch-Starter-Notebook.
- [ ] **Literatur**
  - Nielsen: *Neural Networks and Deep Learning* (freies Online-Buch)
  - Raschka: *Machine Learning with PyTorch and Scikit-Learn*
  - Goodfellow, Bengio & Courville: *Deep Learning* (Referenzwerk)
- [ ] **Weitere Links**
  - TensorFlow Playground (playground.tensorflow.org), 3Blue1Brown: *Neural Networks*-Serie (YouTube), PyTorch Beginner Tutorials (pytorch.org/tutorials).

---

## Vorlesung 08: Computer Vision: CNNs, Data Augmentation & Transfer Learning *(PyTorch)*

- [ ] **Übersicht & Alltagsrelevanz**
  - Face ID am Smartphone, medizinische Bilddiagnostik (Röntgen, Mikroskopie), Qualitätskontrolle und Verkehrszeichenerkennung im Auto: Computer Vision macht visuelle Daten für Maschinen lesbar.
  - Gleichzeitig die wichtigste Praxis-Lektion im modernen Deep Learning: **Fast niemand trainiert große Modelle komplett von Null**, sondern man nutzt **Transfer Learning**.
- [ ] **Kurze Einführung**
  - Wie „sieht“ ein Computer ein Bild? (Pixel-Matrizen & RGB-Kanäle; 48 Megapixel entsprechen riesigen Eingabedaten).
  - Warum scheitern normale MLPs an Bildern? (Parameter-Explosion und fehlende Verschiebungsinvarianz: Eine Katze links oben ist für ein MLP ein völlig anderes Bild als rechts unten).
  - Kernidee von **Convolutional Neural Networks (CNNs):** Kleine lernbare Filter gleiten über das Bild und lernen Hierarchien, von Kanten über Texturen bis zu Objekten.
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:* Bausteine eines CNNs: **Convolutional Layer (`Conv2D`)** mit Kernel, Stride & Padding; **Max-Pooling** (Dimensionsreduktion & Robustheit); **Flatten / Global Average Pooling + Klassifikationskopf**; **Data Augmentation** (Drehen, Spiegeln, Helligkeit für mehr Datenvielfalt gegen Overfitting, *nur auf Trainingsdaten!*); **Transfer Learning**: Vortrainierte Backbones (**MobileNetV2, ResNet50, EfficientNet**) laden, Feature-Extractor einfrieren (`requires_grad = False`), eigenen Klassifikationskopf trainieren und Modelle vergleichen (Genauigkeit vs. Parameterzahl vs. Inferenzzeit).
  - *Web-Skript-Extras:* Detaillierte Architektur-Steckbriefe (VGG16, ResNet50 mit Skip-Connections, EfficientNet, MobileNetV2); Fine-Tuning (oberste Schichten auftauen mit kleiner Lernrate); zweites Einstiegsbeispiel **Fashion-MNIST** als leichtgewichtige Übung.
  - *Vertiefung (optional):* (1) Output-Dimensionen, Parameteranzahl und Receptive Field einer `Conv2D`-Schicht berechnen; (2) Wie **Vision Transformer (ViT)** Bilder in 16×16-Patches zerlegen und ohne Faltungen mit Self-Attention klassifizieren (Teaser für Vorlesung 10).
- [ ] **Case Study: Automatische Malaria-Erkennung auf Mikroskopbildern (PyTorch)**
  - Realer medizinischer Datensatz (NIH Malaria Cell Images, ~27.500 Zellen): Daten inspizieren (unterschiedliche Größen, lila Parasiten-Einschlüsse) → Data Augmentation (`torchvision.transforms`) → **Experiment 1: Eigenes kleines CNN** → **Experiment 2: Transfer Learning mit MobileNetV2** → Vergleich von Trainingszeit, Genauigkeit und Fehlklassifikationen (inkl. Diskussion der Lücke zwischen kuratiertem Datensatz und realer Klinik-Praxis).
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Von Bildklassifikation zu Objekterkennung (YOLO), Segmentierung (SAM: Segment Anything) und multimodalen Vision-Language-Modellen (CLIP, Vision Transformer).
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* CNN-Architektur-Pipeline (Input → Conv/ReLU/Pool-Blöcke → GAP → Classifier); Transfer-Learning-Workflow (Frozen Backbone + neuer Kopf).
  - *Draw.io:* Faltungsoperation (3×3-Kernel gleitet über Bildmatrix → Feature Map) und Max-Pooling-Veranschaulichung.
  - *Marimo (WASM) + PyTorch/Colab:* (1) Interaktiver 3×3-Filter- & Kanten-Explorer in Marimo (eigene Kernel-Werte eintippen und Effekt auf ein Beispielbild live sehen); (2) Vollständiges PyTorch-Colab-Notebook für den Malaria-Vergleich (Vanilla CNN vs. MobileNetV2).
- [ ] **Literatur**
  - He et al. (2015): *Deep Residual Learning for Image Recognition (ResNet)*
  - Sandler et al. (2018): *MobileNetV2: Inverted Residuals and Linear Bottlenecks*
  - Dosovitskiy et al. (2020): *An Image is Worth 16x16 Words (Vision Transformer)*
- [ ] **Weitere Links**
  - CNN Explainer (poloclub.github.io/cnn-explainer), Stanford CS231n Notes, Fast.ai *Practical Deep Learning for Coders*, PyTorch `torchvision.models` Übersicht.

---

## Vorlesung 09: Explainable AI (XAI), Bias, Fairness & KI-Regulierung

- [ ] **Übersicht & Alltagsrelevanz**
  - Würdest du einem Black-Box-Algorithmus vertrauen, der deinen Studienplatz, deine Bewerbung, deinen Kredit oder eine Krebsdiagnose ablehnt, ohne Begründung?
  - Warum diese Vorlesung für *alle* Fachrichtungen zentral ist: Technik allein reicht nicht. Psychologie, Ethik, Recht und Wirtschaft treffen hier direkt auf ML-Modelle.
- [ ] **Kurze Einführung**
  - Das **Black-Box-Problem** (Trade-off zwischen Modellkomplexität und direkter Interpretierbarkeit).
  - Warum Erklärbarkeit entscheidend ist: **Scheinkorrelationen aufdecken** („Clever-Hans“-Effekt), Vertrauen aufbauen, Fehler debuggen und gesetzliche Anforderungen erfüllen.
  - Unterschied zwischen **globaler** (*Was ist dem Modell insgesamt wichtig?*) und **lokaler** Erklärbarkeit (*Warum wurde genau dieser Einzelfall so entschieden?*).
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus (Herausforderungen & konkrete Lösungsansätze):*
    - Modellübergreifende XAI-Verfahren: **Permutation Feature Importance**, **LIME** (lokale Störungen) und **SHAP** (faire Aufteilung des Vorhersagebeitrags auf jedes Feature).
    - **Wichtige Warnung: SHAP ≠ Kausalität!** (XAI erklärt das *Modell*, nicht zwingend die kausale Realität).
    - Bild-XAI: **Feature Maps & Grad-CAM** (Heatmaps zeigen, *wohin* das CNN schaut).
    - **Menschliche & algorithmische Biases und Gegenmaßnahmen:** Wie Verzerrungen über Trainingsdaten, historische Diskriminierung und Proxy-Variablen (z. B. Postleitzahl, Vorname) in Modelle gelangen; Datenschutz-Risiken (Rückblick Xandr-Leak); Gegenmaßnahmen (Daten-Audits, Fairness-Checks, Human-in-the-Loop, bessere Trainingsdaten).
    - **Regulierung (Der EU AI Act):** Die 4 Risikoklassen (Unannehmbares Risiko, Hochrisiko wie HR, Kredit, Bildung und Medizin, Begrenztes Risiko mit Transparenzpflichten, Minimales Risiko) und daraus folgende Pflichten in der Praxis.
  - *Web-Skript-Extras:* Historische Bias-Fallbeispiele (Recruiting-Tools, Gesichtserkennung, COMPAS-Rückfallprognose); Concept-based XAI & Human-in-the-Loop-Design; Checkliste „Verantwortungsvolles ML-Projekt“.
  - *Vertiefung (optional):* (1) **Shapley-Werte aus der kooperativen Spieltheorie** (formale Idee der marginalen Beiträge über alle Feature-Koalitionen); (2) **Unmöglichkeitstheorem der Fairness:** Warum sich mathematische Fairness-Definitionen (*Demographic Parity* vs. *Equalized Odds* vs. *Calibration*) bei unterschiedlichen Basisraten gegenseitig ausschließen können.
- [ ] **Case Study: Zwei Detektiv-Fälle: Malaria Grad-CAM & SHAP-Bias-Audit**
  - *Fall 1 (Vision):* **Grad-CAM auf unserem MobileNetV2 aus Vorlesung 8.** Trotz >93 % Accuracy zeigt die Heatmap, dass der eingefrorene Feature-Extractor teils auf Zellränder statt auf den Parasiten schaut, und wir besprechen, wie man das Problem durch Fine-Tuning löst.
  - *Fall 2 (Tabellarisch):* **SHAP-Waterfall- & Summary-Analyse** auf einem Bewerbungs-/Kreditmodell. Wir decken eine versteckte Proxy-Diskriminierung auf und prüfen, warum bloßes Löschen sensibler Spalten das Problem oft nicht löst.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Mechanistische Interpretierbarkeit bei LLMs (wie verstehen wir, was *in* Milliarden Parametern von ChatGPT oder Claude passiert?), Differential Privacy und KI-Auditing als Berufsfeld.
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Taxonomie der XAI-Verfahren (intrinsisch vs. post-hoc, global vs. lokal); EU AI Act Risikopyramide; Bias-Entstehungskette (Welt → Daten → Modell → Entscheidung → Feedback-Loop).
  - *Draw.io:* Grad-CAM-Prinzip (Feature Maps × Gradienten → Heatmap); SHAP-Waterfall-Anatomie.
  - *Marimo (WASM):* Interaktiver Bias- & Fairness-Simulator (wie unterschiedliche Schwellenwerte Demographic Parity vs. Equalized Odds beeinflussen) sowie SHAP-Auswertungs-Notebook auf Beispieldaten.
- [ ] **Literatur**
  - Molnar: *Interpretable Machine Learning* (freies Online-Buch, Standardwerk)
  - Lundberg & Lee (2017): *A Unified Approach to Interpreting Model Predictions (SHAP)*
  - Selvaraju et al. (2017): *Grad-CAM: Visual Explanations from Deep Networks*
  - O'Neil: *Weapons of Math Destruction* / Christian: *The Alignment Problem*
- [ ] **Weitere Links**
  - Christoph Molnars Online-Buch (christophm.github.io/interpretable-ml-book), EU AI Act Explorer (artificialintelligenceact.eu), Google What-If Tool / PAIR Explorables (pair.withgoogle.com/explorables).

---

## Vorlesung 10: Sequentielle Daten, Transformer & wie LLMs entstehen

- [ ] **Übersicht & Alltagsrelevanz**
  - Sprache, Musik, Herzschlag-EKGs, Wetterverläufe und Videos: Ein Großteil der Welt besteht aus **Sequenzen**, in denen die Reihenfolge alles entscheidet (*„Der Hund beißt den Mann“ ≠ „Der Mann beißt den Hund“*).
  - Warum sich die **Transformer-Architektur** durchgesetzt hat und die heutige Revolution der Large Language Models (LLMs) überhaupt erst möglich machte.
- [ ] **Kurze Einführung**
  - Statische Daten (Tabellen, Einzelbilder) vs. **sequentielle Daten** (zeitliche und kontextuelle Abhängigkeit).
  - Warum Sprache für Computer schwer ist (Mehrdeutigkeit, Grammatik, Langzeitkontext, verschiedene Sprachen).
  - Das Grundprinzip moderner Sprachmodelle: **Next-Token Prediction** (aus der bisherigen Wortfolge die Wahrscheinlichkeitsverteilung für das nächste Token vorhersagen).
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:*
    - **Warum der Transformer sich durchsetzte (kurzer Kontrast zu RNNs/LSTMs):** Frühere Sequenzmodelle (RNNs & LSTMs) lasen Texte streng Wort für Wort nacheinander. Das machte sie langsam, kaum parallelisierbar auf GPUs und vergesslich bei langen Kontexten. Attention brach diesen Flaschenhals auf.
    - **Die Transformer-Architektur Schritt für Schritt** (*„Attention Is All You Need“*, 2017):
      1. **Tokenisierung** (Subword-Token statt ganzer Wörter, Vokabulargröße).
      2. **Token-Embeddings** (Brücke zu Vorlesung 3: Wörter als dichte Vektoren) & **Positional Encoding** (Reihenfolge bewahren).
      3. **Self-Attention & Multi-Head Attention** (jedes Wort schaut parallel auf alle relevanten anderen Wörter, z. B. worauf bezieht sich „es“?).
      4. **Feed-Forward, LayerNorm & Residual Connections** im gestapelten Transformer-Block.
    - **Wie ein LLM trainiert wird & antwortet:** Pre-Training (Internet-Texte → Basismodell) → Post-Training (Supervised Fine-Tuning + RLHF → hilfreicher Assistent) → Autoregressive Inferenz & **Temperatur** (Kreativität vs. Determinismus).
  - *Web-Skript-Extras:* **Ausführlicher Exkurs zu RNNs & LSTMs** (Hochreiter & Schmidhuber, TU München 1997; Forget-, Input- und Output-Gate am Beispiel; warum LSTMs bei Zeitreihen und Edge-Audio weiterhin genutzt werden); klassische NLP-Vorverarbeitung (Stemming, Lemmatization, TF-IDF); Encoder-Only (BERT) vs. Decoder-Only (GPT/Claude/Llama) vs. Encoder-Decoder; kompakte LLM-Meilensteine (GPT-1 bis GPT-4, InstructGPT, Open-Weight-Revolution ab Llama).
  - *Vertiefung (optional):* (1) **Scaled Dot-Product Attention** $\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$ schrittweise an einem 3-Wort-Satz durchgerechnet; (2) Token-Sampling-Strategien (Greedy, Top-$k$, Top-$p$/Nucleus) & quadratische Laufzeitkomplexität $O(n^2)$ des Kontextfensters.
- [ ] **Case Study: Ins Innere eines Sprachmodells schauen: Tokenisierung, Embeddings & Attention**
  - Hands-on-Exploration: Wie zerlegt ein Tokenizer deutsche vs. englische Sätze (und warum beeinflusst das Kosten und Rechenleistung)? Visualisierung von Attention-Gewichten auf mehrdeutigen Sätzen (*„Die Bank am Fluss…“* vs. *„Die Bank gibt einen Kredit…“*) sowie interaktives Beobachten der Next-Token-Wahrscheinlichkeiten bei verschiedenen Temperaturen.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Sub-quadratische Sequenzarchitekturen als Comeback rekurrenter Ideen: **Mamba (State Space Models)** und **xLSTM** (lineare Laufzeit statt $O(n^2)$), Mixture-of-Experts (MoE) und Kontextfenster mit Millionen Tokens.
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Kontrast Sequentiell (RNN/LSTM) vs. Parallel (Transformer); LLM-Lebenszyklus (Pre-Training → SFT → RLHF → Inferenz); Autoregressive Generierungsschleife.
  - *Draw.io:* Vereinfachte Decoder-Transformer-Architektur (Token → Embedding + Position → Masked Multi-Head Attention → LayerNorm → FFN → Softmax); LSTM-Zelle mit 3 Gates (für Web-Skript).
  - *Marimo (WASM):* Interaktiver Tokenizer-, Temperatur- & Attention-Explorer (Wahrscheinlichkeitsverteilung der nächsten Tokens unter Temperatur/Top-p live verändern sowie kleine Self-Attention-Matrix auf eigenem Satz berechnen).
- [ ] **Literatur**
  - Vaswani et al. (2017): *Attention Is All You Need*
  - Hochreiter & Schmidhuber (1997): *Long Short-Term Memory*
  - Raschka (2024): *Build a Large Language Model (From Scratch)*
  - Alammar & Grootendorst (2024): *Hands-On Large Language Models*
- [ ] **Weitere Links**
  - Transformer Explainer (poloclub.github.io/transformer-explainer), Jay Alammar: *The Illustrated Transformer*, Andrej Karpathy: *Let's build GPT* (YouTube) & *nanoGPT*, Christopher Olah: *Understanding LSTMs*, Tiktokenizer (tiktokenizer.vercel.app).

---

## Vorlesung 11: Generative AI in der Praxis: Prompting, RAG, Halluzinationen & Diffusion

- [ ] **Übersicht & Alltagsrelevanz**
  - Fast alle Studierenden nutzen heute ChatGPT, Claude, Gemini oder Bild-KIs zum Lernen, Schreiben und Gestalten. Entscheidend ist zu verstehen, wie man sie wirklich effektiv einsetzt, **warum sie systematisch halluzinieren** und wie man diese Schwächen gezielt löst.
- [ ] **Kurze Einführung**
  - Diskriminative KI (Vorlesung 4 bis 8: *„Was ist auf dem Bild?“*) vs. **Generative KI** (*„Erzeuge neuen Text, Code, Bilder oder Audio“*).
  - Die drei Praxis-Hebel für bessere LLM-Ergebnisse: **Prompt Engineering** (bessere Anleitung), **RAG** (besserer Kontext und Quellen), **Fine-Tuning** (angepasstes Verhalten).
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus (Effektiver Einsatz, systematische Grenzen & konkrete Lösungen):*
    - **Kernmuster des Prompt Engineering:** Klarer Kontext & Rolle (Context Anchor), Few-Shot-Beispiele, strukturiertes Ausgabeformat, **Chain-of-Thought** (Zwischenschritte), Zerlegung / Prompt Chaining, Grenzen setzen (*„Antworte nur aus dem Kontext“*) & Selbstprüfung (Reflexion / Verification).
    - **Systematische LLM-Herausforderungen & Lösungen:** Warum **Halluzinationen** prinzipbedingt entstehen (statistische Wahrscheinlichkeit statt symbolischem Wahrheitsverständnis, veranschaulicht an Wortwahrscheinlichkeiten), Trainingsdaten-Kontamination, Sensitivität & Sycophancy, und wie man ihnen mit **Grounding, Boundaries, Verification und RAG** begegnet.
    - **Retrieval-Augmented Generation (RAG):** Eigene Dokumente (z. B. Vorlesungsskripte, Gesetze, Studien) an ein LLM anbinden: Chunking → **Embeddings (aus Vorlesung 3)** → Vektorsuche → Kontext im Prompt → zitierfähige Antwort.
    - **Generative AI für Bilder & Multimodalität:** Kurzer Bogen GANs & Style Transfer → **Diffusion Models (Stable Diffusion / Flux / multimodale Modelle):** Vorwärts-Verrauschen im Training, schrittweises Ent-Rauschen bei der Generierung, Text-Steuerung über **CLIP**; Risiken & Gegenmaßnahmen (Deepfakes, Urheberrecht, Kennzeichnung).
  - *Web-Skript-Extras:* Komplette Bibliothek fortgeschrittener Prompt-Templates (Multi-Perspective, Chain-of-Verification, Reversal Prompting, Confidence-Weighted Prompting, Iterative Refinement Loop, strukturiertes JSON-Bild-Prompting); Vergleichstabelle *Prompting vs. RAG vs. Fine-Tuning*; NotebookLM als praktischer Studien-Workflow.
  - *Vertiefung (optional):* (1) **Latent Diffusion im Detail:** Zusammenspiel von VAE (Latent Space), U-Net / Diffusion Transformer (DiT) und Cross-Attention mit CLIP; (2) **RAG-Qualitätsoptimierung:** Hybrid Search (BM25 + Vektorsuche), Reranking und typische RAG-Fehlerquellen.
- [ ] **Case Study: Eigener Studien-Assistent (Prompting vs. RAG) & Diffusion-Pipeline**
  - *Teil A (Text/RAG):* Direkter Vergleich auf echten Vorlesungs- und Studientexten: Blankes LLM (halluziniert Details) vs. strukturierter Prompt mit Grenzen vs. **Mini-RAG-Pipeline** in Python mit echten Quellenangaben.
  - *Teil B (Bild/Multimodal):* Schrittweise Inspektion einer Diffusion-Pipeline (*Prompt → Tokens → schrittweises Denoising*) inkl. Analyse, wie Prompt-Struktur und negative Prompts das Ergebnis steuern.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Native multimodale Modelle (Text, Bild, Audio, Video in einer Architektur), Videogenerierung & World Models sowie Wasserzeichen und Provenienz-Standards (C2PA) gegen Deepfakes.
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Entscheidungsbaum Prompting vs. RAG vs. Fine-Tuning; RAG-Architektur (Indexing + Retrieval + Generation); Diffusion Training (Forward Noise) vs. Inferenz (Reverse Denoising).
  - *Draw.io:* Entstehung einer Halluzination anhand von Token-Wahrscheinlichkeiten; Stable-Diffusion-Gesamtpipeline mit CLIP & Latent Space.
  - *Marimo (WASM) / Notebook:* Interaktive **Mini-RAG-Demo** in Marimo (Chunks durchsuchen per Kosinus-Ähnlichkeit und live sehen, welche Textstellen im Prompt landen) sowie Verknüpfung zum Diffusion Explainer.
- [ ] **Literatur**
  - Alammar & Grootendorst (2024): *Hands-On Large Language Models*
  - Rombach et al. (2022): *High-Resolution Image Synthesis with Latent Diffusion Models*
  - Lewis et al. (2020): *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
  - Goodfellow et al. (2014): *Generative Adversarial Nets*
- [ ] **Weitere Links**
  - Diffusion Explainer (poloclub.github.io/diffusion-explainer), Jay Alammar: *The Illustrated Stable Diffusion*, Anthropic Prompt Engineering Guide & Prompt Library, PromptingGuide.ai.

---

## Vorlesung 12: Agentic AI: Von Chatbots zu autonomen Systemen

- [ ] **Übersicht & Alltagsrelevanz**
  - Klassische Chatbots können nur Text antworten. Moderne KI-Systeme (Coding-Agenten, Research-Assistenten, Reise- und Bewerbungs-Agenten) planen selbstständig Schritte, recherchieren im Web, nutzen Tools und prüfen ihre eigenen Ergebnisse.
  - Warum das Bauen *zuverlässiger* Agenten eine ganz neue Disziplin ist (Sicherheit, Kostenkontrolle, Architektur und automatisierte Tests).
- [ ] **Kurze Einführung**
  - Grenzen reiner LLMs (statisches Wissen, keine Interaktion mit der Außenwelt, fehlende Selbstkorrektur).
  - Was ist ein **KI-Agent**? Ein LLM als „Gehirn“ in einer Schleife aus **Denken → Handeln (Tools) → Beobachten → Anpassen** (**ReAct-Loop**).
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:*
    - **Anatomie eines Agenten:** Inputs/Modalitäten, **Brain (Planning & ReAct)**, **Memory** (Short-Term / Context Window vs. Long-Term / Datenbanken & Vektorspeicher), **Tools & Skills** (standardisierte Schnittstellen wie Function Calling / MCP) und **Multi-Agent-Muster** (hierarchisch / Sub-Agenten).
    - **Risiken, Guardrails & Evals:** Halluzinierte Tool-Calls, Endlosschleifen und Token-Kosten, **Prompt Injection** durch unvertrauenswürdige externe Daten → Gegenmaßnahmen durch **Guardrails** und systematische **Evals** (warum man nicht-deterministische Agenten mehrfach gegen Testfälle prüfen muss).
    - **Agentic AI at Scale (8-Stufen-Produktions-Stack nach Chip Huyen):** Basis-LLM → Kontext/RAG → Guardrails → Model Routing & Gateway → Caching → Agentic Tools → Observability/Tracing → User Feedback *(schließt den Architektur-Bogen zurück zu Vorlesung 1)*.
  - *Web-Skript-Extras:* Ausführliche Gegenüberstellung Kunden- vs. Betreibersicht (Latenz, Datenschutz, Sicherheit, Kosten); Schritt-für-Schritt-Installations- und Experimentier-Anleitung (`uv`, `.env`, Smoke-Tests) für die Case Study; Überblick Multi-Agent-Kollaborationsformen und NotebookLM-Vertiefung.
  - *Vertiefung (optional):* (1) Anatomie eines Tool-Schemas (JSON Schema) und sauberer Agent-Loop-Architektur (Context Engineering, Sliding Window vs. Summarization); (2) Systematisches Eval-Design (deterministische Checks vs. LLM-as-a-Judge, Pass@k-Metriken).
- [ ] **Case Study: „Career Coach“: Ein vollständiger Python-Agent zum Anfassen**
  - Code-Walkthrough eines realen, kompakten Lehr-Agenten (6 überschaubare Module: `agent.py` ReAct-Loop, `llm.py` API-Call, `tools.py`, `skills/`, `subagents.py`, `guardrails.py` gegen Prompt Injection), Live-Demo (Stellensuche über API, isoliertes Gedächtnis des Sub-Agenten) und Ausführen der automatisierten `evals.py`.
  - Bewusster Abgleich: Was fehlt noch zum skalierten Real-World-Produkt? (Direkte Brücke zum 8-Stufen-Stack).
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Model Context Protocol (MCP) als universeller Tool-Standard, Computer-Use-Agenten, langlebige autonome Workflows sowie Governance- und Haftungsfragen bei handelnder KI.
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* ReAct-Schleife am konkreten Beispiel; Multi-Agent-Delegation (Hauptagent → Sub-Agent mit leerem Kontext); 8-Stufen-Architektur nach Huyen.
  - *Draw.io:* Gesamtarchitektur des Career-Coach-Agenten (User, Brain, Memory, Tools, Guardrails, Environment).
  - *Python / `uv`-Repository (lokal) + Marimo-Trace-Viewer:* Interaktive Ansicht echter Agent-Traces & Eval-Läufe auf der Webseite sowie vollständiger Link zum `UseCase_LLMAgent_Teaching`-Repo zum lokalen Starten.
- [ ] **Literatur**
  - Huyen (2024/2025): *AI Engineering: Building Applications with Foundation Models*
  - Xi et al. (2025): *The Rise and Potential of Large Language Model Based Agents: A Survey*
  - Yao et al. (2022): *ReAct: Synergizing Reasoning and Acting in Language Models*
  - Anthropic (2024): *Building Effective Agents*
- [ ] **Weitere Links**
  - GitHub-Repo Career Coach (`UseCase_LLMAgent_Teaching`), Anthropic Engineering Blog (*Building Effective Agents*), Model Context Protocol Docs.

---

## Vorlesung 13: Reinforcement Learning: Von Spielen zu Reasoning-Modellen

- [ ] **Übersicht & Alltagsrelevanz**
  - Wie lernt eine KI Go, Schach oder Videospiele auf übermenschlichem Niveau, wie lernen Roboter laufen, und wie wurden moderne „Reasoning“-LLMs (wie o1/o3, DeepSeek-R1, Gemini Thinking) plötzlich so gut im Lösen schwerer Probleme?
  - Der große Abschlussbogen: **Reinforcement Learning (RL)** ist das dritte große ML-Paradigma und schließt den Kreis zurück zu Vorlesung 1 (AlphaGo) und Vorlesung 10 bis 12 (LLMs & Agenten).
- [ ] **Kurze Einführung**
  - Abgrenzung der drei ML-Welten: Unsupervised (Muster ohne Ziel) vs. Supervised (Lernen aus Beispiel-Antworten) vs. **Reinforcement Learning** (Lernen durch Interaktion und Belohnung).
  - Die Grundschleife: **Agent → Action $A_t$ → Environment → neuer State $S_{t+1}$ & Reward $R_{t+1}$**.
  - Kernkonzepte: **Policy** (Strategie), **langfristige statt kurzfristige Belohnung** (Discounting) und das **Exploration-vs.-Exploitation-Dilemma** (bekanntes Lieblingsrestaurant vs. neues ausprobieren).
- [ ] **Detaillieren**
  - *90-Min-Folien-Fokus:*
    - Warum Supervised Learning bei Spielen & Robotik scheitert (riesiger Zustandsraum, verzögerte Belohnung, eigene Aktionen verändern die Zukunft).
    - Überblick der RL-Verfahren: **Value-based (Q-Learning & DQN)** vs. **Policy-based / Actor-Critic (PPO: Proximal Policy Optimization)**.
    - **Die Kunst & Gefahr der Belohnungsfunktion (Reward Shaping & Reward Hacking):** Warum Agenten gnadenlos jede Lücke in einer schlecht definierten Belohnung ausnutzen.
    - **Warum RL für moderne LLMs zentral ist:** Reines Next-Token-Pretraining reicht nicht aus → **RLHF (mit PPO)**, **Direct Preference Optimization (DPO)** und **Self-Play / Reasoning mit verifizierbaren Belohnungen (STaR / RLVR)**.
    - **Vor- und Nachteile von Reinforcement Learning:** Stärken (übermenschliche Strategien entdecken, Lernen ohne gelabelte Musterlösungen, dynamische Anpassung) vs. Schwächen (extremer Daten- und Rechenhunger, instabiles Training, Reward Hacking, schwer in der realen Welt sicher zu testen).
  - *Web-Skript-Extras:* Weitere Meilensteine (Atari DQN, AlphaGo/AlphaZero, Robotik & *Learning to Drive in a Day*); ausführliche Schritt-für-Schritt-Vergleichstabellen für RLHF (PPO), DPO und STaR mit konkreten Rechenbeispielen; Abschluss-Wegweiser *„Und was jetzt? Wie lerne ich weiter?“*.
  - *Vertiefung (optional):* (1) **Markov Decision Processes (MDP)**, Diskontierungsfaktor $\gamma$ und Intuition der **Bellman-Gleichung**; (2) Warum PPO Updates „clippt“ (Stabilität im Training) und wie DPO ohne separates Reward-Modell auskommt.
- [ ] **Case Study: Sonic the Hedgehog 2 mit PPO & Interaktive Gridworld**
  - *Praxis-Story (Sonic 2 mit CNN + PPO):* Schrittweise Herleitung der Belohnungsfunktion (Fortschritt nach rechts, Ringe, Leben, Zeit) und eindrucksvolle Demonstration von **Reward Hacking** (wenn Ringe zu stark gewichtet werden, bleibt der Agent stehen; wenn nur Rechtslaufen zählt, rennt er in Gegner) bis zum funktionierenden Level-Durchlauf.
  - *Interaktive Demo:* Einfaches **Gridworld- / Cliff-Walking-Q-Learning** direkt im Browser (Marimo), damit Studierende Exploration ($\varepsilon$), Lernrate und Reward Shaping in Sekunden selbst erleben können.
- [ ] **Ausblick (über VL-Niveau hinaus)**
  - Embodied AI / Robotik-Foundation-Models, Test-Time Compute & selbstverifizierende Reasoning-Agenten sowie offene Herausforderungen bei AI Alignment (*Specification Gaming* im großen Maßstab).
- [ ] **Diagramme & Code-Beispiele**
  - *Mermaid:* Agent–Environment–Reward-Schleife; Taxonomie der RL-Verfahren (Value-based, Policy-based, Model-based); Vergleichspipeline RLHF vs. DPO vs. Online-Self-Play/Reasoning.
  - *Draw.io:* Schematischer Ablauf CNN + PPO bei Sonic 2 (Frames → CNN → Policy/Value → Aktion → Environment).
  - *Marimo (WASM):* Interaktiver **Gridworld Q-Learning-Spielplatz** (Slider für Exploration $\varepsilon$, Diskontierungsfaktor $\gamma$, Schritt-Strafe und Hindernisse aktualisieren die gelernte Policy-Pfeilkarte live).
- [ ] **Literatur**
  - Sutton & Barto: *Reinforcement Learning: An Introduction* (freies Standardwerk)
  - Russell & Norvig: *Artificial Intelligence: A Modern Approach*
  - Lapan: *Deep Reinforcement Learning Hands-On*
  - Mnih et al. (2015): *Human-level control through deep reinforcement learning (DQN)*
  - Schulman et al. (2017): *Proximal Policy Optimization Algorithms (PPO)*
  - Rafailov et al. (2023): *Direct Preference Optimization (DPO)*
- [ ] **Weitere Links**
  - David Silver: *Introduction to Reinforcement Learning* (UCL/DeepMind Vorlesungsreihe, YouTube), OpenAI Spinning Up in Deep RL (spinningup.openai.com), Hugging Face Deep RL Course, *best-of-ml-python* (github.com/lukasmasuch/best-of-ml-python).

---

## Anhang (Webbook-Referenzkapitel)

Ergänzende Kapitel in der Web-Navigation für Einsteigerinnen, Einsteiger und vertiefende Themen außerhalb der 13 regulären Vorlesungswochen:

- **Anhang A: Python, Notebooks & Marimo**
  - Kompakter Einstieg ohne Programmier-Vorkenntnisse sowie Vertiefung (Variablen, Listen, DataFrames mit `pandas`, Plots, Arbeiten mit interaktiven Marimo-Notebooks im Browser und Google Colab) plus Links zu umfangreichen Kursen.
- **Anhang B: Mathematischer Werkzeugkasten**
  - Kompakt-Einführung und Vertiefung der nötigen Mathematik (Statistik, Vektoren/Distanzen, Ableitungen/Gradienten, Satz von Bayes, Matrizen & Kettenregel), geordnet nach der Woche ihrer ersten Verwendung, plus Links zu weiterführenden Lehrbüchern.
- **Anhang C: Zeitreihen & Prognosen (Time Series Forecasting)**
  - Besonderheiten zeitabhängiger Daten (Trend, Saisonalität, Stationarität), warum zufällige Train/Test-Splits hier zu Data Leakage führen (zeitliche Splits & Walk-Forward-Validierung), klassische Baselines (Naive, ARIMA) vs. ML mit Lag-Features (XGBoost, Prophet).
- **Anhang D: Projektarbeit & Semesterprojekt**
  - Leitfaden, wöchentliche Meilensteine entlang der 13 Vorlesungen (Idee → Daten → Baseline → Verbesserung → Evaluation → Präsentation), Bewertungskriterien und 3 bis 5 interdisziplinäre Projektideen.
