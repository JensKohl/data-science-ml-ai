---
id: "★"
order: 13.5
act: 5
title: "Großer Kurs-Abschluß"
subtitle: "Die 13-Wochen-Landkarte, 5 zeitlose Prinzipien & Gesamtkurs-Selbsttest"
leitfrage: "Wie greifen alle dreizehn Kurswochen ineinander, wie wählen Sie das richtige Verfahren für neue Probleme, und was nehmen Sie dauerhaft mit in Studium und Praxis?"
duration: "Synthese"
hasSlides: false
status: "ready"
---

## Die gesamte 13-Wochen-Landkarte

Sie haben in diesen **dreizehn Vorlesungswochen** das gesamte Spektrum moderner Daten- und KI-Systeme durchschritten: von der einfachen Mittelwert-Baseline und explorativer Datenanalyse über klassische Klassifikation, tiefe neuronale Netze und Erklärbarkeit bis zu Sprachmodellen, autonomen Agenten und Reinforcement Learning. Diese eigenständige Abschlußseite bündelt das Gesamtbild des 13-Wochen-Kurses (Abbildung 1) und hilft Ihnen beim Wiederholen und Verbinden aller vier Teile.

![Das Gesamtbild des 13-Wochen-Kurses in vier Teilen](/diagrams/13-kurs-gesamtbild.drawio.svg)

*Abbildung 1: Die vollständige Architektur des 13-Wochen-Kurses über alle vier Teile (VL 01–13) samt typischen Fehlerfallen sowie den Werkzeugkästen, Fallbeispielen und Zukunftsthemen in den Anhängen A bis F. Eigene Darstellung.*

Unter der Oberfläche verbindet **eine einzige gemeinsame Leitidee** alle dreizehn Wochen:
> **Kernthese des Kurses:** Machine Learning komprimiert wiederkehrende Muster aus Daten oder Erfahrungen so, daß sie auf unbekannte Fälle generalisieren; jedes Verfahren ist dabei ein eigener Kompromiß aus Leistungsfähigkeit, Datenbedarf, Kosten, Erklärbarkeit und Risiko.

- **Teil I ([VL 01](/01-einfuehrung-und-uebersicht/)–[03](/03-unueberwachtes-lernen/), Daten & Muster):** Bevor ein einziges Modell trainiert wird, entscheiden Datenqualität, visuelle Exploration (EDA), saubere Skalierung und das Erkennen von Scheinkorrelationen (*Confoundern*) über jeden Erfolg. Im Unüberwachten Lernen entdecken wir Gruppen (K-Means), Ausreißer (Isolation Forest) und Bedeutungsräume (Embeddings).
- **Teil II ([VL 04](/04-ueberwachtes-lernen-regression/)–[06](/06-modell-evaluation/), Klassisches ML & Prüfen):** Regression, Bäume, Random Forests und Gradient Boosting (XGBoost) lösen den Großteil realer Tabellenprobleme schnell und zuverlässig. Entscheidend ist nicht der Trainingsfehler, sondern nüchterne Evaluation mit Kreuzvalidierung, Basisraten (Bayes), echten Fehlerkosten, kalibrierten Wahrscheinlichkeiten, kostenoptimalen Schwellenwerten $\tau^*$ und striktem Schutz vor *Data Leakage*.
- **Teil III ([VL 07](/07-neuronale-netze/)–[09](/09-explainable-ai-fairness/), Deep Learning & Verantwortung):** Mehrschichtige Netze (MLPs) und Faltungsnetze (CNNs mit Transfer Learning) erschließen unstrukturierte Bild- und Signaldaten. Gleichzeitig zeigen XAI-Verfahren (SHAP, Grad-CAM), Bias-Audits und der *EU AI Act*, warum Erklärbarkeit, Datenschutz und menschliche Aufsicht ab dem ersten Projekttag unverzichtbar sind.
- **Teil IV ([VL 10](/10-sequenzen-transformer-llm/)–[13](/13-reinforcement-learning/), GenAI, Agenten & Reinforcement Learning):** Transformer und Attention erzeugen Sprache und Bilder; Prompting, Retrieval-Augmented Generation (RAG) und abgesicherte Agenten-Workflows machen sie im Alltag nutzbar. **Reinforcement Learning** (von *Sonic 2* mit PPO bis zu *RLHF*, *DPO*, *STaR* und *RLVR/GRPO*) zeigt schließlich, wie Systeme durch Belohnung und harte Prüfer sogar ihre eigenen Gewichte verbessern können.

---

## 5 zeitlose Prinzipien

Modelle, Frameworks und Produktnamen wechseln heute im Halbjahrestakt. Die folgenden **fünf Grundprinzipien** bleiben dagegen gültig, ganz gleich welches neue System in den nächsten Jahren erscheint:

1. **Mehr Daten in guter Qualität schlagen Modellkomplexität und -tuning (VL 02, 06):** Mehr saubere, repräsentative Daten und eine leckfreie Trennung bringen in der Praxis fast immer mehr als ein noch komplexeres Modell oder langwieriges Hyperparameter-Tuning. Kein noch so tiefes neuronales Netz rettet fehlerhafte Meßwerte, Scheinkorrelationen oder *Data Leakage*.
2. **Kompression statt Auswendiglernen (VL 01–13):** Ob Ridge-Regression, begrenzte Baumtiefe, Dropout, Weight Decay oder KL-Regularisierung bei RLHF/PPO: Gutes Machine Learning trennt verallgemeinerbare Struktur von Zufallsrauschen.
3. **Immer gegen Baselines und reale Fehlerkosten prüfen (VL 06, 12):** Eine isolierte „99 % Accuracy“ ist ohne Basisrate (Prävalenz), Konfusionsmatrix und Kostenabwägung zwischen Fehlalarm und übersehenem Risiko praktisch aussagelos; bei stochastischen Agenten braucht es zusätzlich Mehrfach-Tests (`pass^k`).
4. **Verantwortung, Erklärbarkeit und der Mensch bleiben unverzichtbar (VL 09–12):** XAI (SHAP, Grad-CAM), Fairness-Prüfungen, Datenschutz (inklusive lokalem Self-Hosting), Guardrails und der *EU AI Act* sind keine lästige Bürokratie, sondern Voraussetzung für verläßliche Systeme.
5. **Objektive Prüfung von außen schützt vor Illusionen (VL 11–13):** Ob Quellenpflicht gegen Halluzinationen (RAG), feste Berechtigungsgrenzen gegen Prompt Injection oder automatische Tests gegen Reward Hacking und Model Collapse: Erst wenn Aussagen und Ergebnisse gegen echte Fakten, Regeln oder Meßdaten geprüft werden, bleibt ein KI-System dauerhaft verläßlich.

---

## Kursübergreifender Methoden-Wegweiser (VL 01–13)

Wenn Sie im Studium, im Praktikum oder im Beruf vor einer neuen Fragestellung stehen, hilft dieser kompakte Wegweiser bei der ersten Einordnung:

| Ihre Ausgangslage in der Praxis | Passender Ansatz (Vorlesung) | Sinnvolle erste Baseline | Typische Hauptfalle |
|---|---|---|---|
| Unbekannter Datensatz, Hypothesen klären | **EDA, Kennzahlen & Visualisierung** ([VL 02](/02-grundlagen-data-science/)) | Verteilungen, Scatterplots, fehlende Werte prüfen | Scheinkorrelationen (*Confounder*) als Kausalität deuten |
| Kundengruppen, Themen oder Ausreißer ohne Labels finden | **Unsupervised Learning:** K-Means, Isolation Forest, Embeddings ([VL 03](/03-unueberwachtes-lernen/)) | Standardisierung + einfaches K-Means / PCA | Unskalierte Merkmale (z. B. Gehalt dominiert Alter) |
| Zahlen oder Kategorien aus **Tabellen** vorhersagen | **Klassisches Supervised ML:** Ridge/Lasso, Logistische Regression, **XGBoost** ([VL 04](/04-ueberwachtes-lernen-regression/)–[06](/06-modell-evaluation/)) | Mittelwert-/Mehrheitsklasse + lineare/logistische Baseline | *Data Leakage*, Overfitting, ignorierte Fehlerkosten |
| **Bilder** klassifizieren oder Objekte erkennen | **Deep Learning / Computer Vision:** Vortrainiertes CNN + **Transfer Learning** ([VL 07](/07-neuronale-netze/)–[08](/08-computer-vision-cnn/)) | Eingefrorenes MobileNetV2 / ResNet + lineare Ausgabeschicht | *Shortcut Learning* (z. B. Wasserzeichen statt Objekt, vgl. Grad-CAM in [VL 09](/09-explainable-ai-fairness/)) |
| Hochrisiko-Entscheidung (Kredit, Medizin, Personalwesen) absichern | **XAI, Fairness-Audit & EU AI Act** ([VL 09](/09-explainable-ai-fairness/)) | Globale/lokale SHAP-Werte + Subgruppen-Metriken | Verdeckte *Proxy-Variablen* (z. B. Postleitzahl) |
| Firmendokumente durchsuchen, zusammenfassen oder beantworten | **Prompting + RAG** mit Quellenangabe ([VL 10](/10-sequenzen-transformer-llm/)–[11](/11-generative-ai-praxis/)) | Klare Struktur-Prompts + Hybrid-Suche + Quellenpflicht | Halluzinationen ohne Grounding, veraltete Chunks |
| Mehrstufiger Geschäftsprozeß mit Werkzeugen & APIs | **Deterministischer Workflow** vor autonomem **Agenten** ([VL 12](/12-agentic-ai/)) | Feste Schrittfolge + Guardrails + Evals (`pass^k`) | *Lethal Trifecta* (Prompt Injection + Daten + schreibendes Tool) |
| Stil / Tonalität eines eigenen Sprachmodells anpassen | **DPO** auf Präferenzpaaren ([VL 13](/13-reinforcement-learning/)) | Zuerst Prompting und Supervised Fine-Tuning (SFT) ausreizen, dann DPO | Zu kleine oder widersprüchliche Vergleichsdaten |
| Sequentielle Steuerung oder objektiv prüfbares Schlußfolgern | **Online-RL:** **PPO** (Steuerung) oder **RLVR / GRPO** (LLM + Verifier) ([VL 13](/13-reinforcement-learning/)) | Heuristik / Imitation / Workflow als Vergleichsmaßstab | **Reward Hacking**, Sample-Ineffizienz & **Model Collapse** |

---

## „Und was jetzt?“: Weiterlernen, Anhänge & eigene Projekte

Alle Kapitel, interaktiven Browser-Labore, Diagramme und `uv`-Notebooks dieses Kurses bleiben dauerhaft offen verfügbar. Vier konkrete nächste Schritte bieten sich unmittelbar nach dem Semester an:

1. **Werkzeugkästen, End-to-End-Fallbeispiele & Ausblick in den Kurs-Anhängen nutzen:**
   - [Anhang A: Übersicht: Programmier- und Entwicklungsumgebung](/anhang-a-python-marimo/) für den schnellen praktischen Einstieg ohne Vorkenntnisse (`uv`, Colab, Jupyter, Marimo, NumPy/pandas/scikit-learn/PyTorch).
   - [Anhang B: Mathematischer Werkzeugkasten](/anhang-b-mathematik/) zum gezielten Nachschlagen von Statistik, Vektoren, Gradienten, Bayes, Informationstheorie, Attention und Bellman-Gleichungen (Wochen 2 bis 13).
   - [Anhang C: Zeitreihen & Prognosen](/anhang-c-zeitreihen/) für zeitabhängige Daten, `TimeSeriesSplit`, Schutz vor Zeit-Leakage und Modellwahl (ARIMA/ETS vs. Lag-Features).
   - [Anhang D: Projektarbeit & Semesterprojekt](/anhang-d-projektarbeit/) als Platzhalter für die konkrete Semesterend-Aufgabenstellung.
   - [Fallbeispiel E1: Klassisches ML End-to-End (Titanic)](/anhang-e1-titanic-end-to-end/) als kompaktes Gesamtprojekt von der Target-Leakage-Diagnose über lecksichere Pipelines bis zu Fehleranalyse & XAI (inklusive `uv`/Colab-Notebook).
   - [Fallbeispiel E2: Productionalizing Agents End-to-End](/anhang-e2-productionalizing-agents/) als architektonischer Walkthrough entlang Chip Huyens 8 Stufen plus moderner Agentic-Erweiterung (Stufe 9) auf Basis von `examples/wiki_research_agent/` (Cloud vs. Self-Hosting, Lethal Trifecta, strukturelles Testen mit Testpyramide & `pass^k`-Evals, OpenTelemetry-Observability, Career Coach & `examples/tabular_autoresearch/`).
   - [Anhang F: Zukunftsthemen](/anhang-f-forschungsfronten/) zu fünf tiefen Entwicklungslinien (Recursive/Looped Transformers, Causal ML, World Models & Physical AI inkl. PMAX/JEPA, Mechanistische Interpretierbarkeit & Scalable Oversight, On-Device-Effizienz).
2. **Eigene Experimente lokal oder kostenlos in der Cloud starten:**
   - Sämtliche Übungs- und Lösungs-Notebooks sowie die drei eigenständigen **`uv`-Beispielprojekte** (`examples/wiki_research_agent/`, `examples/tabular_autoresearch/` und `examples/qwen3_lora_rlvr/`) laufen reproduzierbar auf dem eigenen Rechner (`cuda -> mps -> cpu`). Für rechenintensivere Deep-Learning- oder RL-Experimente bieten **Google Colab** sowie die kostenlosen Bildungs- und Einsteiger-Kontingente der großen Cloud-Plattformen (AWS, Google Cloud, Microsoft Azure) praktische GPU-Ressourcen ohne eigene Hardware-Investition.
3. **Kuratierte Open-Source-Sammlungen durchstöbern:**
   - [`best-of-ml-python`](https://github.com/lukasmasuch/best-of-ml-python) liefert eine gepflegte Übersicht der wichtigsten Python-Bibliotheken für Data Science, MLOps, Vision, NLP und RL.
   - Die drei eigenen Kurs-Repositories [`UseCase_LLMAgent_Teaching`](https://github.com/JensKohl/UseCase_LLMAgent_Teaching) (Career Coach [@kohl2026careercoach]), [`Sonic2_ReinforcementLearning`](https://github.com/JensKohl/Sonic2_ReinforcementLearning) [@kohl2026sonic2] und [`AutoResearch_SuperMarioBros`](https://github.com/JensKohl/AutoResearch_SuperMarioBros) [@kohl2026marioresearch] laden zum direkten Nachbauen und Experimentieren ein.
4. **Vertiefende Open-Access-Standardwerke & kostenlose Kurse (über alle 4 Teile):**
   - **Data Science & Klassisches ML (Teil I–II):** [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/) (Jake VanderPlas [@vanderplas2016pdsh], frei online), [An Introduction to Statistical Learning with Python (ISLP)](https://www.statlearning.com/) (James, Witten, Hastie, Tibshirani & Taylor [@james2023islp], freies PDF) und der ausführliche [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html).
   - **Deep Learning, Vision & Erklärbarkeit (Teil III):** [Dive into Deep Learning (`d2l.ai`)](https://d2l.ai/) (Zhang et al. [@zhang2023d2l], interaktives PyTorch-Lehrbuch), [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (Simon J. D. Prince [@prince2023udl], freies PDF), [Deep Learning](https://www.deeplearningbook.org/) (Goodfellow, Bengio & Courville [@goodfellow2016deeplearning], frei online), [Deep Learning in Neural Networks: An Overview](https://arxiv.org/abs/1404.7828) (Jürgen Schmidhuber [@schmidhuber2015deeplearning], freier Überblicksartikel auf arXiv) sowie [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) (Christoph Molnar [@molnar2025iml], Standardwerk zu XAI & SHAP).
   - **NLP, LLMs & Reasoning (Teil IV):** [Speech and Language Processing (3. Aufl.)](https://web.stanford.edu/~jurafsky/slp3/) (Jurafsky & Martin [@jurafsky2025slp], frei online), Sebastian Raschkas *Build a Large Language Model (From Scratch)* [@raschka2024llm] und *Build a Reasoning Model (From Scratch)* [@raschka2025reasoning], der kostenlose [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/) sowie die Video-Reihen [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) (Andrej Karpathy) und [3Blue1Brown: Deep Learning & Transformers](https://www.3blue1brown.com/topics/neural-networks).
   - **Reinforcement Learning (VL 13):** *Reinforcement Learning: An Introduction* (Sutton & Barto, 2. Aufl., Open Access [@sutton2018rl]), [*Reinforcement Learning: An Overview*](https://arxiv.org/pdf/2412.05265) (Kevin P. Murphy, aktuelles freies arXiv-PDF [@murphy2025rloverview]), *David Silver Lectures* (University College London [@silver2015lectures]), [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/) und der kostenlose [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction).
   - **Praxiskurs für den direkten Einstieg:** [fast.ai: Practical Deep Learning for Coders](https://course.fast.ai/) (Top-down-Ansatz mit PyTorch).

---

## Großer Gesamtkurs-Selbsttest (Vorlesungen 01 bis 13)

Mit den folgenden **acht interdisziplinären Fallfragen** prüfen Sie, wie sicher Sie die wichtigsten Konzepte aus allen dreizehn Kurswochen miteinander verknüpfen können. Bearbeiten Sie die Fragen idealerweise zunächst selbständig, bevor Sie die Musterlösungen aufklappen!

1. **Datenqualität & Scheinkorrelation (VL 02):** Ein Krankenhaus beobachtet, daß Patienten, die von besonders erfahrenen Chefärztinnen operiert werden, im Durchschnitt eine leicht höhere Komplikationsrate aufweisen als Patienten von Assistenzärzten. Ein voreiliger Bericht folgert, Erfahrung schade dem Operationserfolg. Welcher statistische Denkfehler liegt vor, und wie überprüfen Sie ihn?
2. **Clustering & Skalierung (VL 03):** Eine Marketing-Abteilung clustert Kundendaten mit **K-Means** anhand zweier Merkmale: `Alter` (18 bis 80 Jahre) und `Jahresumsatz` (500 bis 120.000 €). Ohne Vorverarbeitung landen fast alle Kunden in strikten Umsatz-Bändern, während das Alter scheinbar keine Rolle spielt. Warum passiert das, und wie beheben Sie es in einem Schritt?
3. **Data Leakage & Evaluation (VL 06):** Ein Team füllt fehlende Werte per Mittelwert über den *gesamten* Datensatz auf, skaliert alle Spalten gemeinsam und teilt erst danach in 80 % Training und 20 % Test. Der Test-Score liegt bei beeindruckenden 96 %, bricht im Produktivbetrieb aber ein. Was ist schiefgelaufen, und warum reicht die reine Accuracy bei einer seltenen Betrugsquote von 0,5 % (Prävalenz) ohnehin nicht aus?
4. **Tabellen vs. Bilder & Overfitting (VL 05, 07, 08):** Sie sollen zwei Aufgaben lösen: (a) Kündigungsvorhersage (*Churn*) für 40.000 Mobilfunkkunden aus 35 tabellarischen Vertragsmerkmalen; (b) automatische Erkennung von Schimmelspuren auf 800 Mikroskop-Fotos. Welches Verfahren wählen Sie jeweils als erste starke Architektur, und warum nutzen Sie bei (b) nicht ein von Grund auf zufällig initialisiertes tiefes Netz?
5. **Erklärbarkeit, Shortcuts & Fairness (VL 09):** Ein CNN erkennt Lungenentzündungen auf Röntgenbildern im Testset mit 94 % Genauigkeit. Beim Prüfen mit **Grad-CAM** fällt auf, daß die stärksten Aktivierungen nicht auf der Lunge liegen, sondern auf einem kleinen Metallbuchstaben („PORTABLE“) in der Bildecke. Was hat das Modell tatsächlich gelernt, und welche Parallele gibt es zu verdeckten *Proxy-Variablen* im Kredit-Scoring?
6. **Transformer, RAG & Halluzinationen (VL 10, 11):** Eine Rechtsabteilung möchte ein Sprachmodell interne Verträge auswerten lassen. Warum genügt ein großes vortrainiertes Basismodell allein nicht, um verläßliche Auskünfte über aktuelle Hausverträge zu geben, und wie reduziert **RAG** Halluzinationen?
7. **Autonome Agenten & Sicherheit (VL 12):** Ein neu gebauter E-Mail-Agent darf (1) eingehende externe E-Mails lesen, (2) auf vertrauliche Kundendatenbanken zugreifen und (3) selbständig Antworten an beliebige Adressen versenden. Welches Sicherheitsmuster aus Vorlesung 12 liegt hier exakt vor, welches Risiko entsteht durch *indirekte Prompt Injection*, und wie entschärfen Sie die Architektur?
8. **Reinforcement Learning, Reward Hacking & Model Collapse (VL 13):** Vergleichen Sie zwei Trainingsstrategien für ein Sprachmodell: Strategie A läßt das Modell 15 Generationen lang frei Aufsätze schreiben und trainiert es immer wieder ungefiltert auf seinen eigenen Texten nach. Strategie B trainiert per **GRPO + RLVR** mit einem harten Python-Unit-Test-Prüfer auf Programmieraufgaben. Welches Risiko tritt bei Strategie A auf, und welches verbleibende Risiko müssen Sie selbst bei Strategie B im Blick behalten?

:::vertiefung{title="Musterlösungen zum Großen Gesamtkurs-Selbsttest (alle 8 Aufgaben)"}
- **Zu 1 (VL 02: Confounder & Selektionsbias):**
  Hier wirkt die **Schwere des Falls als Störvariable (*Confounder*)**: Besonders komplexe, lebensbedrohliche Risikofälle werden gezielt an erfahrene Chefärztinnen überwiesen, während Routineeingriffe häufiger von Assistenzärzten durchgeführt werden. Ein naiver Gesamtvergleich verwechselt Korrelation mit Kausalität (*Simpson’s Paradox*). **Überprüfung:** Stratifizierung nach Risikogruppe / Fallschwere (Vergleich innerhalb gleicher Schwierigkeitsgrade).
- **Zu 2 (VL 03: Skalierung bei euklidischer Distanz):**
  K-Means minimiert quadrierte euklidische Abstände. Weil `Jahresumsatz` eine rund 2.000-mal größere Spannweite hat als `Alter`, dominiert der Umsatz den Abstand fast zu 100 %. **Lösung:** Vor dem Clustering alle numerischen Merkmale standardisieren (z. B. `StandardScaler`: Mittelwert 0, Standardabweichung 1), damit beide Dimensionen vergleichbar gewichtet werden.
- **Zu 3 (VL 06: Data Leakage & Prävalenz):**
  Durch Imputation und Skalierung *vor* dem Train/Test-Split flossen Informationen aus dem Testset (Mittelwert, Varianz) in die Trainingsdaten ein (**Data Leakage**), was den Test-Score künstlich aufblähte. Lösung: Immer eine `scikit-learn Pipeline` ausschließlich auf den Trainingsdaten fitten (`fit_transform` auf Train, `transform` auf Test). Bei 0,5 % Betrugs-Prävalenz erzielt zudem schon ein triviales Modell, das immer „kein Betrug“ sagt, **99,5 % Accuracy** bei 0 % Nutzen; hier braucht man Precision/Recall, PR-AUC, Bayes-Basisrate und eine an realen Fehlerkosten ausgerichtete Entscheidungsschwelle $\tau$.
- **Zu 4 (VL 05, 07, 08: Verfahrenswahl & Transfer Learning):**
  - *(a) Tabellarischer Churn (40.000 Zeilen):* Nach einer einfachen logistischen Baseline ist **Gradient Boosting (z. B. XGBoost / LightGBM)** auf tabellarischen Daten typischerweise die stärkste, schnellste und robusteste Wahl.
  - *(b) 800 Mikroskop-Fotos:* **Transfer Learning** mit einem vortrainierten CNN (z. B. MobileNetV2 / ResNet / EfficientNet) plus Daten-Augmentation. Ein von Grund auf neu initialisiertes tiefes Netz besitzt Millionen Parameter und würde auf nur 800 Bildern sofort massiv auswendiglernen (**Overfitting**), während vortrainierte Kanten- und Texturfilter bereits nützliche visuelle Merkmale mitbringen.
- **Zu 5 (VL 09: Shortcut Learning & Proxy-Bias):**
  Das CNN hat einen **Shortcut** gelernt: Schwerkranke Intensivpatienten werden häufiger mit mobilen („PORTABLE“) Röntgengeräten im Bett aufgenommen als gesunde ambulante Patienten. Das Modell erkannte also den Gerätetyp statt der Krankheit und versagt in jeder anderen Klinik! Genau dieselbe Struktur haben **Proxy-Variablen** im Kredit-Scoring: Selbst wenn man geschützte Merkmale wie Geschlecht oder Herkunft löscht, kann das Modell über stark korrelierte Ersatzmerkmale (z. B. Postleitzahl oder Teilzeitquote) indirekt weiter diskriminieren.
- **Zu 6 (VL 10, 11: Wissensgrenze & RAG):**
  Ein vortrainiertes Sprachmodell speichert nur statistische Sprachmuster bis zu seinem Trainingsstichtag und kennt weder private Hausverträge noch deren exakte Klauseln; bei Wissenslücken generiert es dennoch plausibel klingenden Text (**Halluzination**). **Retrieval-Augmented Generation (RAG)** trennt Sprachfähigkeit von Faktenwissen: Zuerst sucht ein Retriever die relevanten Vertragsabschnitte aus der eigenen Datenbank heraus und fügt sie als Kontext in den Prompt ein, verbunden mit einer Quellenpflicht (*Grounding*), so daß jede Aussage nachprüfbar bleibt.
- **Zu 7 (VL 12: Lethal Trifecta & Prompt Injection):**
  Es liegt exakt die **Lethal Trifecta** vor: (1) Verarbeitung nicht-vertrauenswürdiger externer Inhalte + (2) Zugriff auf sensible private Daten + (3) Fähigkeit zur externen Kommunikation. Eine versteckte Anweisung in einer fremden E-Mail (*indirekte Prompt Injection*) kann den Agenten dazu bringen, vertrauliche Kundendaten aus der Datenbank auszulesen und per E-Mail an einen Angreifer zu senden. **Entschärfung:** Mindestens eine Säule brechen, z. B. strenge Leserechte (Least Privilege), strikte Trennung von Daten und Instruktionen sowie **Human-in-the-Loop-Freigabe** vor jedem externen Versand.
- **Zu 8 (VL 13: Model Collapse vs. Verifier-Reward-Hacking):**
  - Bei **Strategie A** droht unweigerlich **Model Collapse** (Shumailov et al. [@shumailov2024collapse]): Ohne frische Realdaten oder externen Realitätsanker schrumpft die Verteilung über Generationen zusammen, seltene Ausdrucksformen verschwinden und das Modell kippt in eintönige Wiederholungen.
  - **Strategie B** verhindert Model Collapse durch den harten externen Unit-Test-Prüfer, bleibt aber anfällig für **Reward Hacking gegen schwache Tests**: Sind die Unit-Tests zu eng oder unvollständig (z. B. prüfen sie nur 2 Beispielwerte), kann das Modell einfach Sonderfälle hartcodieren oder Test-Lücken ausnutzen, statt den allgemeinen Algorithmus sauber zu lösen.
:::

---

## Offener Kurs, Glossar & Gutes weitergeben

Alle Fachbegriffe aus sämtlichen dreizehn Vorlesungen und Anhängen können Sie jederzeit im durchsuchbaren [Kurs-Glossar (Deutsch ↔ Englisch)](/glossar/) nachschlagen. Dieser gesamte Kurs steht dauerhaft kostenlos unter offenen Lizenzen (`CC BY-SA 4.0` für Inhalte, `GPL-3.0-or-later` für Code) zur Verfügung. Falls Ihnen das Webbook oder die Folien im Studium, Beruf oder anderweitig geholfen haben, würde ich mich sehr über eine kleine Spende an eine gemeinnützige Organisation Ihrer freien Wahl sowie einen freiwilligen Eintrag auf unserer [Spenden-Seite & „Wall of Good“](/spenden/) freuen.

---

## Literaturverzeichnis

<!-- bibliography -->
