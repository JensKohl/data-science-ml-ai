# Kurs-Kontinuitätsprotokoll (`continuity-log.md`)

Wird nach Abschluss jeder Vorlesung um 4 kompakte Einträge ergänzt, damit Notation, kanonische Konzepte, Datensätze und Vorwärtsverweise über alle 13 Wochen hinweg konsistent bleiben.

| Woche | Kanonische Konzepte | Genutzte Notation | Datensätze / Fallstudien | Vorwärtsversprechen |
|---|---|---|---|---|
| **01** | Data Science vs. KI vs. ML vs. Deep Learning vs. GenAI; Regeln vs. Lernen; Kernthese (Kompression → Generalisierung); 3 ML-Paradigmen; 4 Grundvoraussetzungen; Cloud-Grundprinzip; Data-Intensive Distributed System; 2-/4-Stufen-Recommender (Retrieval + Ranking + Reranking) | $X$ (Merkmale), $y$ (Zielvariable), $N$ (Parameter), $D$ (Tokens), $C$ (Compute), $P(\cdot)$ (Wahrscheinlichkeit) | Leo's Law (stilisiert), Prüfungs-Mini-Datensatz (Marimo), Instagram Explore (Meta 2023), YouTube (Google 2016) | VL 2 (Data Science, EDA, ETL, Korrelation≠Kausalität); VL 3 (Embeddings & Spotify ANN); VL 4 (Regression, California Housing, `fit`); VL 6 (Overfitting, Evaluation, MLOps); VL 8/9 (CV-Moderation, XAI, Bias, EU AI Act); VL 12 (Agenten-Stack); VL 13 (RL); Anhang A & D |

## Vorlesung 02: Grundlagen Data Science (`02-grundlagen-data-science.md`)
- **Eingeführte Konzepte:** Data Science Definition (Donoho 2017, ISLP 2023), Drew Conway Venn Diagram, 5-Schritte-Workflow (Harvard CS109) + Build-Measure-Learn/MVP (Ries), Datentypen & 5 Qualitätskriterien, Gute vs. schlechte Visualisierungen (Cleveland & McGill 1984, Shannon-Pie, ARD-Sonntagsfrage, Eiscreme/Ertrinken Confounder, John Snow 1855, Minard 1869), Deskriptive Statistik (Mean, Median, Modus, Quantile, Varianz, Std, IQR, Schiefe), Anscombe's Quartet (1973), Plot-Auswahl-Kompaß, Data Cleaning & Feature Engineering, Survivorship Bias (Wald 1943), Simpson's Paradox (UC Berkeley 1975, Bickel et al.), Case Study Spotify (90.000 Songs, 4 Hypothesen).
- **Vertiefungen (Webbook):** Datenmanagement at Scale (SQL, Data Warehouse/Star Schema, NoSQL, ETL), Statistische Verteilungen & p-Wert.
- **Vorgemerkt:**
  - **Anhang E:** Durchgängiges Fallbeispiel Titanic (inkl. aufgeräumtem Colab-Notebook).
  - **Public-Launch-Reminder:** Sobald `data-science-ml-ai` öffentlich geschaltet wird, „Fehler melden / Feedback geben“-Button (GitHub Issues Template + optional GitHub Discussions) in jedes Kapitel und auf die Startseite einbauen!
