# Einführung in Machine Learning & Künstliche Intelligenz: Finaler 13-Wochen-Kursplan

> **Zielgruppe:** Interdisziplinäre Einführung für Studierende aller Fachrichtungen (z. B. Wirtschaftswissenschaften, Psychologie, Sozial-, Natur- und Ingenieurwissenschaften sowie Selbstlernende auf GitHub).
> **Sprache:** Deutsch (`lectures/de/`; i18n-Vorbereitung in `web/src/i18n/de.ts` für die spätere englische Ausgabe `lectures/en/`).
> **Prinzip:** **Single Source of Truth**. Jede Vorlesung und jeder Anhang liegt in genau einer Markdown-Datei.
> - **Webbook (Skript):** Vollständiger, flüssig lesbarer Lehrtext ohne 90-Minuten-Limit, inklusive reproduzierbarer Diagramme und Abbildungen, 18 interaktiver Browser-Labore, 13 `uv`/Colab-Notebook-Paare (je Übung & Musterlösung, 26 `.ipynb`-Dateien), 3 eigenständiger `uv`-Beispielprojekte (`examples/`), durchsuchbarem DE↔EN-Glossar (`/glossar/`), Spenden-Seite & „Wall of Good“ (`/spenden/`) sowie optionaler `:::vertiefung`-Boxen.
> - **Slidev-Folien (90-Minuten-Vorlesung):** Kuratierte, visuelle Auswahl (~30–40 Folien je Vorlesung) aus derselben Markdown-Datei mittels Markern (`:::slides-and-book`, `:::slides-only`, `:::vertiefung`, `:::marimo`).
> **Status:** Alle 13 Vorlesungen, der Große Kurs-Abschluß (`★`) sowie die Anhänge **A, B, C, E1, E2 und F** sind vollständig fertiggestellt (`status: "ready"`). **Anhang D** (Projektarbeit & Semesterprojekt) bleibt bewußt als geplanter Platzhalter (`status: "planned"`) für die konkrete Semesterend-Aufgabenstellung reserviert.

---

## Kursarchitektur im Überblick (4 Akte + Abschluß & Anhänge A–F)

| Akt | Nr. | Titel (`lectures/de/...`) | Status | Leitfrage |
|---|---|---|---|---|
| **I. Grundlagen: Daten & Muster** | 01 | Einführung & Übersicht (`01-einfuehrung-und-uebersicht.md`) | `[x]` Ready | Warum verändern Daten, ML & KI heute fast jede Disziplin, und wie kam es zu diesem Durchbruch? |
| | 02 | Grundlagen Data Science (`02-grundlagen-data-science.md`) | `[x]` Ready | Wie entdecken *Menschen* systematisch Muster und Hypothesen in Daten, und wie lassen sich diese verifizieren? |
| | 03 | Unüberwachtes Lernen (`03-unueberwachtes-lernen.md`) | `[x]` Ready | Wie entdeckt erstmals die *Maschine* selbständig Muster, Anomalien, Gruppen und Ähnlichkeiten? |
| **II. Klassisches Machine Learning** | 04 | Überwachtes Lernen I: Regression (`04-ueberwachtes-lernen-regression.md`) | `[x]` Ready | Wie lernt ein Modell selbständig aus Beispielen und eigenen Fehlern präzise Vorhersagen zu treffen, ohne Zufälle bloß auswendig zu lernen? |
| | 05 | Überwachtes Lernen II: Klassifikation (`05-ueberwachtes-lernen-klassifikation.md`) | `[x]` Ready | Wie lernen Modelle, Daten verläßlich in Kategorien einzuteilen? |
| | 06 | Modell-Evaluation & typische Fehlerquellen (`06-modell-evaluation.md`) | `[x]` Ready | Woher wissen wir, ob ein Modell wirklich gut ist oder uns täuscht? Welche systematischen Schwächen gibt es, und was kann man dagegen tun? |
| **III. Deep Learning & Verantwortung** | 07 | Neuronale Netze & Deep Learning Grundlagen (`07-neuronale-netze.md`) | `[x]` Ready | Wie funktionieren Neuronale Netze, und warum lösen sie Probleme, an denen klassische Modelle scheitern? |
| | 08 | Computer Vision: CNNs, Data Augmentation & Transfer Learning (`08-computer-vision-cnn.md`) | `[x]` Ready | Wie „sehen“ Maschinen Bilder? Wie nutzen wir vortrainiertes Wissen und was bringt das? |
| | 09 | Explainable AI (XAI), Bias, Fairness & KI-Regulierung (`09-explainable-ai-fairness.md`) | `[x]` Ready | Warum trifft ein Modell eine Entscheidung? Sind solche Entscheidungen fair und legal? |
| **IV. GenAI, Agenten & RL** | 10 | Sequentielle Daten, Transformer & wie LLMs entstehen (`10-sequenzen-transformer-llm.md`) | `[x]` Ready | Wie verarbeiten Maschinen Sprache, Zeitreihen und Kontext? Wieso hat sich der Transformer durchgesetzt? |
| | 11 | Generative AI für Texte und Bilder (`11-generative-ai-praxis.md`) | `[x]` Ready | Wie nutzen wir LLMs & Bild-KI effektiv, wo liegen ihre Grenzen, und wie begegnen wir systematischen Schwächen? |
| | 12 | Agentic AI (`12-agentic-ai.md`) | `[x]` Ready | Wie werden aus Chatbots autonome Agenten, und wie baut man sie zuverlässig und sicher für die Praxis? |
| | 13 | Reinforcement Learning (`13-reinforcement-learning.md`) | `[x]` Ready | Wie lernen Systeme durch Ausprobieren, Belohnung und Feedback, und warum ist RL zentral für moderne Reasoning-LLMs? |
| **Abschluß & Anhänge** | ★ | Großer Kurs-Abschluß (`kurs-abschluss.md`) | `[x]` Ready | Wie greifen alle 13 Wochen ineinander, und welche fünf zeitlosen Prinzipien bleiben? |
| | A | Übersicht: Programmier- und Entwicklungsumgebung (`anhang-a-python-marimo.md`) | `[x]` Ready | Wie starten Sie mit Python, `uv`, Colab, Jupyter, Marimo und dem ML-Stack? |
| | B | Mathematischer Werkzeugkasten (`anhang-b-mathematik.md`) | `[x]` Ready | Welche mathematischen Konzepte tragen die Wochen 2 bis 13 (geordnet nach erster Verwendung)? |
| | C | Zeitreihen & Prognosen (`anhang-c-zeitreihen.md`) | `[x]` Ready | Wie modelliert und evaluiert man zeitabhängige Daten ohne Zeit-Leakage? |
| | D | Projektarbeit & Semesterprojekt (`anhang-d-projektarbeit.md`) | `[ ]` Planned | Platzhalter für die konkrete Semesterend-Aufgabenstellung. |
| | E1 | Fallbeispiel E1: Klassisches ML End-to-End (Titanic) (`anhang-e1-titanic-end-to-end.md`) | `[x]` Ready | Wie verläuft ein vollständiges tabellarisches ML-Projekt von der Leakage-Diagnose bis zum XAI-Check? |
| | E2 | Fallbeispiel E2: Productionalizing Agents End-to-End (`anhang-e2-productionalizing-agents.md`) | `[x]` Ready | Wie überführt man einen Lehr-Agenten (`wiki_research_agent`) entlang Chip Huyens 8 Stufen sicher in den Betrieb? |
| | F | Zukunftsthemen (`anhang-f-forschungsfronten.md`) | `[x]` Ready | Welche fünf tiefen Forschungsfronten prägen ML und KI über die nächsten Jahre? |

---

## Verbindliche 8-Abschnitte-Struktur je Vorlesung

Jede der 13 Vorlesungen folgt derselben einheitlichen Struktur (geprüft durch `scripts/check.mjs --strict`):
1. `## Übersicht und Relevanz` (Alltags-Hook, Rückbezug, Lernziele)
2. `## Kurze Einführung` (Kernidee ohne Formeln, Abgrenzung)
3. `## Detaillierung` (Intuition vor Formalismus, systematische Herausforderungen & Gegenmaßnahmen, `:::vertiefung`-Boxen)
4. `## Case Study` (realer Datensatz bzw. Open-Source-Code, reproduzierbare Meßwerte, interaktives Browser-Labor & `uv`/Colab-Notebook)
5. `## Zusammenfassung` (variierendes Praxisformat: Praxis-Checkliste, Entscheidungs-Kompaß, Mythos vs. Realität oder Kernprinzipien)
6. `## Ausblick` (über Vorlesungsniveau hinaus + Brücke zur nächsten Vorlesung)
7. `## Selbsttest und Übungen` (Stufe 1 / Stufe 2 / Stufe 3 + Lösungshinweise in `:::vertiefung`)
8. `## Literatur und weitere Links` (`### Literaturverzeichnis` aus `references.bib` im IEEE-Stil + `### Kommentierte Leseempfehlungen & weitere Links`)

---

## Die 13 Vorlesungen im Überblick

### Akt I: Grundlagen: Daten & Muster

- [x] **Vorlesung 01: Einführung & Übersicht** (`01-einfuehrung-und-uebersicht.md`)
  - **Kerninhalte:** Abgrenzung Data Science vs. ML vs. Deep Learning vs. GenAI & Agenten; Regeln vs. Lernen; KI-Historie (Turing, Dartmouth, KI-Winter, Deep Blue, GPU-CNNs & AlexNet 2011/2012, AlphaGo „Move 37“, Transformer 2017, GenAI & Agenten); 4 Voraussetzungen (Algorithmen, Hardware/Moore's Law/GPUs, Daten, Menschen); 3 ML-Paradigmen; Cloud-Skalierung.
  - **Case Study:** Daten- und ML-Architektur von Instagram & YouTube (Covington et al. 2016): zweistufiges Retrieval- und Ranking-Muster.
  - **Labor:** `01_regeln_vs_ml` (Regel-Schwellenwert vs. datengetriebenes Modell).

- [x] **Vorlesung 02: Grundlagen Data Science** (`02-grundlagen-data-science.md`)
  - **Kerninhalte:** Drew Conway Venn-Diagramm, Harvard CS109 5-Schritte-Workflow, Build-Measure-Learn (Ries); gute vs. irreführende Visualisierungen (John Snow, Minard, ARD/CBS/Shannon-Pie); Korrelation vs. Kausalität & Confounder; deskriptive Statistik (Mean, Median, Quantile, Streuung, Anscombe's Quartet); EDA, Data Cleaning & Bias-Quellen; Vertiefung Datenmanagement (ETL/Star Schema) & Verteilungen.
  - **Case Study:** Explorative Datenanalyse auf dem Spotify-Datensatz (90.000 Songs).
  - **Labor & Notebook:** `02_eda_ausreisser_korrelation`; `02_spotify_eda.ipynb` (+ Lösung).

- [x] **Vorlesung 03: Unüberwachtes Lernen** (`03-unueberwachtes-lernen.md`)
  - **Kerninhalte:** Unsupervised Learning ohne Zielvariable $y$; K-Means Schritt für Schritt, Skalierungspflicht (`StandardScaler`), Ellbogen-Methode & Silhouette-Score; Anomalieerkennung mit Isolation Forest; Datenschutz-Realitätscheck (Xandr-Segmente); Embeddings & Kosinus-Ähnlichkeit; Warenkorbanalyse (Support, Confidence, Lift), DBSCAN & PCA.
  - **Case Study:** Kundensegmentierung (Isolation Forest + K-Means) & Spotify-Musikempfehlungen at Scale (Playlists → Embeddings → K-Means → ANN).
  - **Labore & Notebook:** `03_clustering_skalierung`, `03_isolation_forest`; `03_online_retail_unsupervised.ipynb` (+ Lösung).

### Akt II: Klassisches Machine Learning

- [x] **Vorlesung 04: Überwachtes Lernen I: Regression** (`04-ueberwachtes-lernen-regression.md`)
  - **Kerninhalte:** Supervised Learning ($X \to y$), Regression vs. Klassifikation; Lineare Regression, Verlustfunktionen (MAE, MSE, RMSE, $R^2$); Gradient Descent & Lernrate $\eta$; Modellvergleich an verrauschter Sinuskurve (Linear, Polynom/Ridge, k-NN, SVR, Entscheidungsbaum); Feature-Skalierung, Encoding & Regularisierung (Ridge/L2 vs. Lasso/L1).
  - **Case Study:** Immobilienpreise vorhersagen auf dem California-Housing-Datensatz.
  - **Labor & Notebook:** `04_regression_sinus_gradient`; `04_california_housing_regression.ipynb` (+ Lösung).

- [x] **Vorlesung 05: Überwachtes Lernen II: Klassifikation** (`05-ueberwachtes-lernen-klassifikation.md`)
  - **Kerninhalte:** Logistische Regression (Sigmoid & Log-Loss); Entscheidungsbäume (Gini-Impurity, Entropie, Information Gain, Baumtiefe & Overfitting); Ensemble Learning: Bagging (**Random Forest**) vs. Boosting (**Gradient Boosting / XGBoost / HistGradientBoosting**); Feature Importance; Algorithmen-Kompaß (k-NN, SVM, Naive Bayes vs. Bäume/Ensembles auf Tabellendaten).
  - **Case Study:** Stationäre Krankenhaus-Einweisung (`Krankenhaus.csv`, 4.400 Patienten).
  - **Labor & Notebook:** `05_klassifikation_grenzen_baeume`; `05_krankenhaus_klassifikation.ipynb` (+ Lösung).

- [x] **Vorlesung 06: Modell-Evaluation & typische Fehlerquellen** (`06-modell-evaluation.md`)
  - **Kerninhalte:** Generalisierung, Bias-Variance-Trade-off, Baselines; Train/Validation/Test & k-Fold Cross-Validation; **Data Leakage** & lecksichere `Pipeline`; Konfusionsmatrix, Precision, Recall, Spezifität, F1, ROC-AUC vs. PR-AUC; **Bayes'sches Denken & Base-Rate Fallacy**; asymmetrische Fehlerkosten & optimaler Schwellenwert $\tau^*$; **Unbalancierte Daten** (`class_weight`, `SMOTE` vs. Kalibrierung & Kosten-Threshold nach van den Goorbergh et al. 2022); MLOps & Data Drift (AWS-Referenzarchitektur).
  - **Case Study:** Direktmarketing-Kampagne (UCI Bank Marketing) mit Kostenmatrix & Leakage-Diagnose.
  - **Labor & Notebook:** `06_evaluation_schwelle_bayes`; `06_direktmarketing_evaluation.ipynb` (+ Lösung).

### Akt III: Deep Learning & Verantwortung

- [x] **Vorlesung 07: Neuronale Netze & Deep Learning Grundlagen** (`07-neuronale-netze.md`)
  - **Kerninhalte:** Künstliches Neuron, Aktivierungsfunktionen (ReLU, GELU, Sigmoid, Tanh, Softmax), Multi-Layer Perceptron (MLP); 4-Schritte-Trainingszyklus (Forward Pass → Loss → Backpropagation / Kettenregel → Optimizer SGD/Adam); Hyperparameter (Epochen, Batch Size, Learning Rate); Regularisierung (Dropout, Early Stopping, Weight Decay); PyTorch `nn.Module` mit 3-stufiger Gerätewahl (`cuda -> mps -> cpu`).
  - **Case Study:** Smartphone-Aktivitäts-Erkennung (UCI HAR) mit PyTorch-MLP.
  - **Labor & Notebook:** `07_mlp_spielplatz`; `07_smartphone_aktivitaet_pytorch.ipynb` (+ Lösung).

- [x] **Vorlesung 08: Computer Vision: CNNs, Data Augmentation & Transfer Learning** (`08-computer-vision-cnn.md`)
  - **Kerninhalte:** Pixel-Tensoren & warum MLPs an Bildern scheitern; Convolutional Layer (`Conv2D`, Kernel, Stride, Padding), Pooling, Global Average Pooling; historische Linie (Fukushima, Waibel, LeCun, Cireșan/Meier/Schmidhuber 2011/2012, AlexNet, ResNet/Highway Networks, MobileNetV2, EfficientNet, Vision Transformer); Data Augmentation; zweiphasiges Transfer Learning (eingefrorener Backbone → Fine-Tuning).
  - **Case Study:** Malaria-Erkennung auf Mikroskopbildern (NIH Malaria Cell Images, PyTorch: MLP vs. eigenes CNN vs. MobileNetV2 & EfficientNet-B0).
  - **Labor & Notebook:** `08_cnn_filter_explorer`; `08_malaria_cnn_transfer_pytorch.ipynb` (+ Lösung).

- [x] **Vorlesung 09: Explainable AI (XAI), Bias, Fairness & KI-Regulierung** (`09-explainable-ai-fairness.md`)
  - **Kerninhalte:** Black-Box-Problem & Rudin-Check (Glass-Box vs. Post-hoc); globale vs. lokale Erklärbarkeit; Permutation Feature Importance (vs. Gini-Falle), LIME, **SHAP** (Shapley-Werte; Warnung: SHAP ≠ Kausalität); visuelles XAI (**Grad-CAM** inkl. Sanity-Check & DINOv2 Attention Heads); algorithmischer Bias, Proxy-Variablen & Unmöglichkeitstheorem der Fairness; **EU AI Act (`VO (EU) 2024/1689` + Digital Omnibus `VO (EU) 2026/1744`)** & DSGVO Art. 22 / EuGH `C-634/21`.
  - **Case Study:** Zweifacher Detektiv-Fall: Malaria Grad-CAM (Phase 1 vs. Phase 2 Fine-Tuning) & SHAP-/Proxy-Fairness-Audit auf UCI German Credit.
  - **Labor & Notebook:** `09_fairness_threshold_explorer`; `09_xai_gradcam_shap_fairness.ipynb` (+ Lösung).

### Akt IV: GenAI, Agenten & Reinforcement Learning

- [x] **Vorlesung 10: Sequentielle Daten, Transformer & wie LLMs entstehen** (`10-sequenzen-transformer-llm.md`)
  - **Kerninhalte:** Sequentielle Daten & Next-Token Prediction; Kontrast RNNs/LSTMs (Hochreiter & Schmidhuber 1997) vs. Transformer (Vaswani et al. 2017); BPE-Tokenisierung über Sprachen & Weltliteratur; Token-Embeddings & Positional Encoding (RoPE); Scaled Dot-Product & Multi-Head Self-Attention; Pre-Training → Post-Training (SFT/RLHF) → Autoregressive Inferenz & Sampling (Temperatur, Top-$k$, Top-$p$); Ausblick auf Mamba/xLSTM, MoE sowie **Recursive / Looped Transformers & latentes Test-Time Compute** (Dehghani et al. 2019, Giannou et al. 2023, Geiping et al. 2025).
  - **Case Study:** Blick ins Innere von Qwen3 (Tokenisierung, Attention-Muster & Next-Token-Verteilungen).
  - **Labore & Notebook:** `10_bpe_freitext_demo`, `10_transformer_qwen3_explorer`; `10_qwen3_einblick_pytorch.ipynb` (+ Lösung).

- [x] **Vorlesung 11: Generative AI für Texte und Bilder** (`11-generative-ai-praxis.md`)
  - **Kerninhalte:** Diskriminative vs. generative KI; Prompt Engineering (Kontext, Few-Shot, Chain-of-Thought, Struktur, Grenzen, Selbstprüfung); systematische LLM-Schwächen (Halluzinationen, Sycophancy, Kontamination) & Gegenmaßnahmen (Grounding, Boundaries, Verification); **Retrieval-Augmented Generation (RAG)** (Chunking, Embeddings, Hybrid Search, Reranking); Bildgenerierung von GANs & Style Transfer (Hafen Lindau + Van Gogh) zu **Latent Diffusion Models** (VAE, U-Net/DiT, CLIP); EU AI Act Art. 50 & Self-Hosting (Ollama/LM Studio).
  - **Case Study:** Grounding- & Mini-RAG-Vergleich auf Kurstexten sowie Inspektion einer Diffusion-Pipeline.
  - **Labore & Notebook:** `11_grounding_vergleich_explorer`, `11_diffusion_training_und_inferenz`; `11_grounding_und_diffusion_pytorch.ipynb` (+ Lösung).

- [x] **Vorlesung 12: Agentic AI** (`12-agentic-ai.md`)
  - **Kerninhalte:** Vom Chatbot zum autonomen Agenten (**ReAct-Loop**); Anatomie (Brain, Memory, Tools/Function Calling/MCP, Skills, Multi-Agent-Delegation); deterministische Workflows vs. offene Agenten; Sicherheitsrisiken (**Lethal Trifecta**, indirekte Prompt Injection), Guardrails & systematische **Evals** (`pass@k` vs. `pass^k`); **Agentic AI at Scale** (8-Stufen-Stack nach Chip Huyen); autonomes Experimentieren (`tabular_autoresearch`).
  - **Case Study:** Lehr-Agenten *Wiki Research Agent* (`examples/wiki_research_agent/`), *Career Coach* sowie das autonome 3-Dateien-Experimentierprojekt `examples/tabular_autoresearch/` (UCI Default of Credit Card Clients, 10 Episoden + Hidden Test Vault).
  - **Labore, Notebook & Projekte:** `12_career_coach_labor`, `12_huyen_architektur_stepper`, `12_wiki_research_labor`; `12_wiki_research_agent.ipynb` (+ Lösung); `examples/wiki_research_agent/` & `examples/tabular_autoresearch/`.

- [x] **Vorlesung 13: Reinforcement Learning** (`13-reinforcement-learning.md`)
  - **Kerninhalte:** Agent–Environment–Reward-Schleife, MDP, Diskontierung $\gamma$, Exploration vs. Exploitation ($\varepsilon$-Greedy); Value-based (Q-Learning, DQN) vs. Policy-based / Actor-Critic (**PPO**); **Reward Shaping & Reward Hacking**; **RL für LLMs**: RLHF (PPO), **DPO**, **STaR** und **RLVR / GRPO** (DeepSeek-R1); Risiko **Model Collapse** (Shumailov et al. 2024) & Schutz durch harte Verifier; Vor- und Nachteile von RL.
  - **Case Study:** *Sonic the Hedgehog 2* mit CNN + PPO (reale Videos: Stehenbleiben durch Überbestrafung, Looping-Fehler, erfolgreiche V18-Policy) & reproduzierbares Qwen3-LoRA-RLVR-Projekt (`examples/qwen3_lora_rlvr/`).
  - **Labore, Notebook & Projekt:** `13_gridworld_qlearning_labor`, `13_llm_rl_und_collapse_labor`; `13_reinforcement_learning_praxis.ipynb` (+ Lösung); `examples/qwen3_lora_rlvr/`.

---

## Großer Kurs-Abschluß & Anhänge (Webbook-Referenzkapitel)

- [x] **Großer Kurs-Abschluß (`★`, `lectures/de/kurs-abschluss.md`):**
  - Gesamte 13-Wochen-Landkarte (`13-kurs-gesamtbild.drawio.svg`), 5 zeitlose Prinzipien, kursübergreifender Methoden-Wegweiser, Weiterlern-Empfehlungen, großer 8-Aufgaben-Gesamtkurs-Selbsttest mit Musterlösungen sowie Verweise auf `/glossar/` und `/spenden/`.
- [x] **Anhang A: Übersicht: Programmier- und Entwicklungsumgebung (`lectures/de/anhang-a-python-marimo.md`):**
  - Kompakte Einführung + Vertiefung zu Python, `uv` (macOS/Linux & Windows PowerShell), Google Colab, Jupyter, Marimo, NumPy, pandas, Matplotlib, scikit-learn (lecksichere `Pipeline`) und PyTorch (`cuda -> mps -> cpu`) samt geprüften Open-Access-Kurslinks.
- [x] **Anhang B: Mathematischer Werkzeugkasten (`lectures/de/anhang-b-mathematik.md`):**
  - Alle tragenden Formeln geordnet nach erster Verwendungswoche (Woche 2 bis 13): Statistik, Vektoren/Kosinus/PCA, Gradienten/Regularisierung, Sigmoid/Log-Loss/Gini/Entropie, Bayes & Kostenschwelle $\tau^*$, Backpropagation/Softmax, 2D-Faltung, Shapley/Grad-CAM/Fairness, KL-Divergenz/Attention sowie MDP/Bellman/PPO/GRPO.
- [x] **Anhang C: Zeitreihen & Prognosen (`lectures/de/anhang-c-zeitreihen.md`):**
  - Zerlegung, Stationarität, `TimeSeriesSplit`, Schutz vor Zeit-Leakage, Naïve/Seasonal-Naïve, ARIMA/ETS vs. Lag-Features samt reproduzierbarem Python-Experiment zur Zeit-Leakage- und Baum-Extrapolationsfalle.
- [ ] **Anhang D: Projektarbeit & Semesterprojekt (`lectures/de/anhang-d-projektarbeit.md`):**
  - Geplanter Platzhalter (`status: "planned"`), bleibt unberührt bis zur Vorgabe der konkreten Semesterend-Aufgabenstellung.
- [x] **Anhang E1: Fallbeispiel E1: Klassisches ML End-to-End (Titanic) (`lectures/de/anhang-e1-titanic-end-to-end.md`):**
  - Kompaktes End-to-End-Projekt auf `titanic3.csv` (1.309 Passagiere): Target-Leakage-Diagnose (`boat`), lecksichere `Pipeline`, 4-Stufen-Modellvergleich (Dummy → LogReg → Random Forest → HGB), Subgruppen-Fehleranalyse & XAI-Check samt ausgeführtem `uv`/Colab-Notebook (`e1_titanic_end_to_end.ipynb` + Lösung).
- [x] **Anhang E2: Fallbeispiel E2: Productionalizing Agents End-to-End (`lectures/de/anhang-e2-productionalizing-agents.md`):**
  - Architektonischer Walkthrough entlang Chip Huyens 8 Produktionsstufen auf Basis von `examples/wiki_research_agent/`: 3-Wege-Betriebsmodell (Managed EU-Cloud, lokales Self-Hosting, Enterprise-vLLM), Lethal Trifecta & Defence in Depth, Evals (`pass@k` vs. `pass^k`), OpenTelemetry-Observability (`anhang-e2-otel-trace-waterfall.png`) & PII-Redaktion.
- [x] **Anhang F: Zukunftsthemen (`lectures/de/anhang-f-forschungsfronten.md`):**
  - Fünf vertiefte Forschungsfronten mit eigenen Visualisierungen (`anhang-f-01..05*.png`) und Primärquellen: (1) Recursive/Looped Transformers & latentes Test-Time Compute, (2) Causal ML (Pearl & DML), (3) World Models & Physical/Embodied AI (Schmidhuber 1990 / PMAX 1993 → JEPA / V-JEPA 2 & $\pi_0$), (4) Mechanistische Interpretierbarkeit & Scalable Oversight, (5) On-Device- & Post-Transformer-Effizienz (Mamba, xLSTM, BitNet b1.58).

---

## Zusätzliche Webbook-Seiten & Infrastruktur

- [x] **Interaktives Kurs-Glossar (`/glossar/`):** Automatisch aus `glossary.md` generiert mit Volltextsuche, Kapitel-Filtern und KaTeX-Formeln.
- [x] **Spenden-Seite & „Wall of Good“ (`/spenden/`):** Zweisprachiger Charity-Aufruf (DE/EN), Git-PR-gestützte Tabelle (`WALL_OF_GOOD.md`) und vorbereiteter Giscus-Slot (`GiscusWall.astro`).
- [x] **Feedback & Lizenzen:** 1-Klick-GitHub-PR, vorausgefüllte GitHub-Issues, vorbereitete Giscus-Integration (`web/src/course.config.ts`), Folien-Feedback-Link auf jeder Slidev-Folie, Dual-Lizenz (`LICENSE-CONTENT` `CC BY-SA 4.0` + `LICENSE-CODE` `GPL-3.0-or-later`) sowie `CITATION.cff`.
