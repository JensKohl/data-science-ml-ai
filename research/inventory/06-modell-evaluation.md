# Bestandsaufnahme, Kritik & Primärquellen: Vorlesung 06 (Modell-Evaluation, Generalisierung & Fallstricke in der Praxis)

## 1. Gesichertes Ausgangsmaterial (`original_material/`)
- `Vorlesung 06 - Grundlagen ueberwachtes Lernen (tabellarische Daten).pptx` (83 Folien):
  - **Folien 12–14:** Generischer Supervised-Workflow inkl. Deployment, kontinuierlichem Monitoring (*Modelldrift*, *Parameterdrift*), Retraining/A-B-Testing sowie **AWS-Referenzarchitektur** (`image10.png`: API Gateway → Lambda → SageMaker Fraud/Anomaly Detection → Kinesis → S3 → QuickSight).
  - **Folie 38 & 68:** Train/Validation/Test-Split (`70/30` bzw. `70/20/10` / `60/20/20`) und Führerschein-/Prüfungsbogen-Eselsbrücke.
  - **Folien 48–50:** Klassifikationsmetriken (Accuracy, Confusion Matrix, Precision, Recall, Spezifität, F1-Score, ROC/AUC) sowie die klassische **Schwangerschaftstest-Konfusionsmatrix** (`image31.jpeg`: Typ-I-Fehler / False Positive vs. Typ-II-Fehler / False Negative).
  - **Folie 51:** Overfitting (hohe Varianz) vs. Underfitting (hoher Bias) mit Prüfungs-Eselsbrücke und 3-Panel-Skizze (`image30.png`).
  - **Folie 52:** Baseline-Hierarchie (Zufallsraten → simples Modell → Human Baseline).
  - **Folien 53, 57, 60–61:** Hyperparameter-Tuning (`RandomizedSearchCV` mit 5-Fold Cross-Validation auf `Krankenhaus.csv`).
  - **Folie 62:** Literaturhinweise u. a. auf Andrew Ng (*Machine Learning Yearning*) und Google Research (*Deep Learning Tuning Playbook*).
- `Vorlesung 07 - Case Study überwachtes Lernen (tabellarische Daten).pptx` (6 Folien) + `V07_Supervised_Case_study_Direktmarketing_Kampagne.ipynb` (90 Zellen):
  - Portugiesischer Bank-Direktmarketing-Datensatz (`bank-additional-full.csv`, 41.188 Zeilen, Mai 2008 – November 2010, stark unbalanciert: ~88,7 % `nein`, ~11,3 % `ja`).
  - Enthält das klassische Praxis-Phänomen **Target Leakage** über die Spalte `duration` (Gesprächsdauer erst *nach* dem Anruf bekannt!).
- `Vorlesung 13 - Ausblick, Machine Learning in der Cloud und Reinforcement Learning.pptx` (Folien 5–8):
  - Cloud-Ökonomie (AWS, Azure, Google Cloud; Spitzenlast beim Training vs. laufende Inferenz) als Brücke für den Ausblick *MLOps & Data Drift*.

## 2. Kritik & fachliche Bewertung des Ausgangsmaterials (1–5)

| Kriterium | Bewertung | Konkreter Befund & Verbesserungshebel für VL 06 |
|---|---:|---|
| **Korrektheit** | 3,0 / 5 | In `V07_Direktmarketing.ipynb` führt die Beibehaltung von `duration` zu massivem **Target Leakage** (Zelle 90 deutet `duration` fälschlich als „plausibelsten Indikator“ für zukünftige Anrufe!). Zudem mehrere Code-Fehler: `Model_accuracy(y_test, y_pred)` vertauscht Argumente (Zelle 75), Zelle 88 wertet das ungetunte Modell aus, `LabelEncoder` wird als „Embedding“ bezeichnet und vor dem Split auf nominale Spalten angewendet, `train_test_split` erfolgt ohne `stratify=y` und ignoriert die chronologische Reihenfolge (2008–2010 → temporales Leakage). Auf V06-Folie 49 ist die Recall-Kurzdefinition unscharf (*„wie viele Elemente korrekt vorhergesagt“* statt Anteil korrekt erkannter *wirklich positiver* Fälle). |
| **Aktualität** | 3,5 / 5 | `ROC-AUC` wird nur als Stichwort genannt, **Precision-Recall-Kurven** für stark unbalancierte Daten (Saito & Rehmsmeier 2015), **systematische Leakage-Typologie** (Kapoor & Narayanan 2023) und **Kosten-optimiertes Thresholding** fehlen noch. |
| **Didaktische Klarheit** | 3,5 / 5 | Prüfungs-Eselsbrücke, Baseline-Hierarchie und Schwangerschaftstest-Grafik sind didaktisch hervorragend. Was fehlte, war die konsequente Verbindung zwischen **Konfusionsmatrix → Fehlerkosten → Schwellenwert → Satz von Bayes (Base-Rate Fallacy)**. |
| **Niveau-Passung** | 4,0 / 5 | Sehr gut für gemischtes Publikum geeignet, insbesondere wenn der Satz von Bayes nach Gigerenzer & Hoffrage (1995) zuerst über **natürliche Häufigkeiten („1.000 Personen“)** eingeführt wird, bevor die Formel erscheint. |
| **Visuelle Qualität** | 3,5 / 5 | `v06_image31.jpeg` (Schwangerschaftstest-Konfusionsmatrix) und `v06_image10.png` (AWS-Referenzarchitektur) sind stark und können direkt übernommen werden. Alle Datenkurven (Bias-Varianz, ROC vs. PR, Leakage-Vergleich, Gewinnkurve) werden reproduzierbar im Kursstil neu gezeichnet. |

## 3. Verifizierte Primärquellen für `references.bib`
1. **Kohavi (1995):** *A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection*, IJCAI '95, S. 1137–1145 (Standardwerk zu stratifizierter k-Fold CV).
2. **Bergstra & Bengio (2012):** *Random Search for Hyper-Parameter Optimization*, JMLR 13(10), S. 281–305 (warum Random Search Grid Search systematisch schlägt).
3. **Fawcett (2006):** *An introduction to ROC analysis*, Pattern Recognition Letters 27(8), S. 861–874, DOI `10.1016/j.patrec.2005.10.010`.
4. **Saito & Rehmsmeier (2015):** *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*, PLOS ONE 10(3), e0118432, DOI `10.1371/journal.pone.0118432` (Open Access).
5. **Kaufman, Rosset, Perlich & Stitelman (2012):** *Leakage in Data Mining: Formulation, Detection, and Avoidance*, ACM TKDD 6(4), Article 15, DOI `10.1145/2382577.2382579`.
6. **Kapoor & Narayanan (2023):** *Leakage and the reproducibility crisis in machine-learning-based science*, Patterns 4(9), 100804, DOI `10.1016/j.patter.2023.100804` (Open Access).
7. **Bayes (1763):** *An Essay towards solving a Problem in the Doctrine of Chances*, Phil. Trans. R. Soc. Lond. 53, S. 370–418, DOI `10.1098/rstl.1763.0053`.
8. **Eddy (1982):** *Probabilistic reasoning in clinical medicine: Problems and opportunities*, in Kahneman, Slovic & Tversky (Hrsg.), *Judgment under Uncertainty*, Cambridge Univ. Press, DOI `10.1017/CBO9780511809477.019`.
9. **Gigerenzer & Hoffrage (1995):** *How to Improve Bayesian Reasoning Without Instruction: Frequency Formats*, Psychological Review 102(4), S. 684–704, DOI `10.1037/0033-295X.102.4.684`.
10. **Sculley et al. (2015):** *Hidden Technical Debt in Machine Learning Systems*, NeurIPS 28, S. 2503–2511 (MLOps & System-Komplexität).
11. **Moro, Cortez & Rita (2014):** *A data-driven approach to predict the success of bank telemarketing*, Decision Support Systems 62, S. 22–31, DOI `10.1016/j.dss.2014.03.001` + UCI Dataset DOI `10.24432/C5K306` (CC BY 4.0).
12. Bereits in `references.bib`: `james2023islp` (Kap. 5: Resampling Methods), `sadikin2020ehr` (`krankenhaus.csv`), `domingos2012`.
