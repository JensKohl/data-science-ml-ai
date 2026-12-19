# Bestandsaufnahme, Kritik & Primärquellen: Vorlesung 05 (Überwachtes Lernen II: Klassifikation)

## 1. Gesichertes Ausgangsmaterial (`original_material/`)
- `Vorlesung 06 - Grundlagen ueberwachtes Lernen (tabellarische Daten).pptx` (83 Folien):
  - Folien 7–10: Übersicht Supervised Learning & Abgrenzung Klassifikation vs. Regression.
  - Folien 15–61: Durchgängiges Fallbeispiel *Einweisung Krankenhaus* (`Krankenhaus.csv`, 4.412 Patienten, 10 Merkmale + Zielvariable `SOURCE` `in`/`out`), inkl. Entscheidungsbaum (`image24.png`), R2D3-Demo-Link, Random Forest (`image32.png`), Feature Importance und Ausblick auf `RandomizedSearchCV`.
  - Backup-Folien 75–83: Kompakte Steckbriefe zu **Logistischer Regression**, **Support Vector Machine (SVM)**, **Naive Bayes**, **k-Nearest Neighbors (k-NN)**, **Decision Tree**, **Ensemble Learning** (Bagging & Boosting nach Russell & Norvig), **Random Forest** und **XGBoost** anhand des Iris-Datensatzes.
- `V06_Case_Study_Supervised_Learning_Krankenhaus.ipynb`:
  - Enthält den vollständigen Datensatz `Krankenhaus.csv` (4.412 Zeilen, 11 Spalten, keine fehlenden Werte) direkt im Upload-Output.
  - Vergleicht `LogisticRegression`, `DecisionTreeClassifier`, `SVC` und `RandomForestClassifier` inkl. `feature_importances_`.
- `V06_Supervised Learning_Classification of Iris Flowers.ipynb` (75 Zellen) & `V06_Supervised Learning Mammography.ipynb` (38 Zellen, Übungsgerüst):
  - Iris-2D-Entscheidungsgrenzen für alle Klassifikationsfamilien; Mammography als kompakte Übungsidee.
- `Vorlesung 07 - Case Study überwachtes Lernen (tabellarische Daten).pptx` + `V07_Supervised_Case_study_Direktmarketing_Kampagne.ipynb`:
  - Direktmarketing-Kampagne (stark unbalancierter Datensatz, Fehlerkosten-Abwägung) → bleibt planmäßig der Schwerpunkt für **Vorlesung 06** (Evaluation, Unbalanciertheit, Thresholding & Bayes).

## 2. Kritik & fachliche Bewertung des Ausgangsmaterials (1–5)

| Kriterium | Bewertung | Konkreter Befund & Verbesserungshebel für VL 05 |
|---|---:|---|
| **Korrektheit** | 3,5 / 5 | In `V06_Krankenhaus.ipynb` läuft `LogisticRegression` ohne `StandardScaler` in eine `ConvergenceWarning`; `SVC()` ebenfalls unskaliert (Recall für `in` bricht auf `0,37` ein). Auf Backup-Folie 79 steht bei k-NN fälschlich „ohne Labels einsetzbar“ (k-NN-Klassifikation benötigt zwingend gelabelte Trainingspunkte!). Auf Folie 80 steht bei Decision Trees „robust bei fehlenden Daten“ (klassische `sklearn`-CARTs werfen erst seit jüngeren Versionen begrenzt keinen Fehler; `HistGradientBoosting`/`XGBoost` sind nativ robust). |
| **Aktualität** | 3,5 / 5 | `plot_confusion_matrix` in `V06_Mammography.ipynb` ist seit `scikit-learn` 1.2 entfernt. `HistGradientBoostingClassifier` (nativ in `scikit-learn`, LightGBM-inspiriert) und aktuelle Forschung zu Tabular Foundation Models (TabPFN v2, *Nature* 2025) sowie die systematische Erklärung von Grinsztajn et al. (NeurIPS 2022) fehlen. |
| **Didaktische Klarheit** | 3,5 / 5 | Das Krankenhaus-Beispiel ist hervorragend motiviert, aber der Weg von der linearen Grenze (Logistische Regression) über Einzelbäume (Overfitting!) hin zu Bagging (Random Forest) und Boosting (XGBoost/HistGradientBoosting) war bislang über Hauptteil und Backup verstreut. Zudem fehlten eine Mehrheitsklassen-Baseline (`59,6 %`) und der direkte Train-vs.-Test-Nachweis des Baum-Overfittings (`100 %` vs. `66,1 %`). |
| **Niveau-Passung** | 4,0 / 5 | Medizinische Blutwerte und das Notaufnahme-Foto (`image11.png`) holen alle Fachrichtungen sofort ab. Die Begriffe Gini-Impurity, Entropie und Pseudo-Residuen brauchen eine intuitive Erklärung im Haupttext und erst danach Formeln in `:::vertiefung`. |
| **Visuelle Qualität** | 3,5 / 5 | `image11.png` (Notaufnahme), `image23.png` (Algorithmen-Auswahl nach Gröner & Heinecke) und `image24.png` (Entscheidungsbaum-Schema) sind stark und werden übernommen. `image32.png` (Google-Lens-Icon) und `image64.png` (PDF-Browser-Screenshot) werden sauber als Vektor-/Python-Grafiken im Kursstil neu erstellt. |

## 3. Reproduzierte Echtwerte auf `Krankenhaus.csv` (Sadikin 2020, 4.412 Patienten)
Stratified 70/30-Split (`3.088` Train / `1.324` Test, `random_state=42`, Klassenverteilung: `59,6 %` ambulant `out`, `40,4 %` stationär `in`):

| Modell | Train-Acc | Test-Acc | Recall (`in`) | Precision (`in`) | F1 (`in`) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy-Baseline (Mehrheitsklasse) | 59,6 % | 59,6 % | 0,0 % | 0,0 % | 0,000 | 0,500 |
| Gaussian Naive Bayes | 69,8 % | 68,7 % | 50,3 % | 64,5 % | 0,565 | 0,743 |
| Logistische Regression (skaliert) | 72,1 % | 71,7 % | 51,0 % | 70,7 % | 0,593 | 0,761 |
| Entscheidungsbaum (unbegrenzt) | **100,0 %** | **66,1 %** | 58,7 % | 57,9 % | 0,583 | 0,649 |
| Entscheidungsbaum (`max_depth=5`) | 75,6 % | **73,9 %** | 59,8 % | 71,1 % | 0,650 | 0,775 |
| k-NN (`k=11`, skaliert) | 76,9 % | 73,6 % | 58,7 % | 71,0 % | 0,643 | 0,784 |
| SVM (RBF-Kernel, skaliert) | 78,4 % | 74,9 % | 56,4 % | 75,3 % | 0,645 | 0,800 |
| Random Forest (200 Bäume) | 100,0 % | **76,0 %** | **64,7 %** | 72,8 % | **0,685** | 0,808 |
| Gradient Boosting (`GradientBoosting`) | 79,6 % | **75,8 %** | 61,7 % | **74,0 %** | 0,673 | **0,815** |
| `HistGradientBoosting` (LightGBM-Prinzip) | 85,6 % | 75,2 % | 62,6 % | 72,4 % | 0,671 | 0,805 |

## 4. Verifizierte Primärquellen für `references.bib`
1. **Cox (1958):** *The Regression Analysis of Binary Sequences*, JRSS Series B, 20(2), 215–232, DOI `10.1111/j.2517-6161.1958.tb00292.x` (Logistische Regression).
2. **Cover & Hart (1967):** *Nearest Neighbor Pattern Classification*, IEEE Trans. Information Theory, 13(1), 21–27, DOI `10.1109/TIT.1967.1053964` (k-NN).
3. **Cortes & Vapnik (1995):** *Support-Vector Networks*, Machine Learning, 20, 273–297, DOI `10.1007/BF00994018` (SVM).
4. **Hand & Yu (2001):** *Idiot's Bayes: Not So Stupid After All?*, International Statistical Review, 69(3), 385–398, DOI `10.1111/j.1751-5823.2001.tb00465.x` (Naive Bayes).
5. **Breiman, Friedman, Olshen & Stone (1984):** *Classification and Regression Trees*, Wadsworth / CRC Press, ISBN `978-0-412-04841-8`, DOI `10.1201/9781315139470` (CART & Gini-Impurity).
6. **Quinlan (1986):** *Induction of Decision Trees*, Machine Learning, 1, 81–106, DOI `10.1023/A:1022643204877` (ID3 & Information Gain) + **Shannon (1948):** *A Mathematical Theory of Communication*, Bell System Technical Journal, 27(3), 379–423, DOI `10.1002/j.1538-7305.1948.tb01338.x` (Entropie).
7. **Breiman (1996):** *Bagging Predictors*, Machine Learning, 24(2), 123–140, DOI `10.1007/BF00058655` (Bagging).
8. **Breiman (2001):** *Random Forests*, Machine Learning, 45(1), 5–32, DOI `10.1023/A:1010933404324` (Random Forest).
9. **Friedman (2001):** *Greedy Function Approximation: A Gradient Boosting Machine*, The Annals of Statistics, 29(5), 1189–1232, DOI `10.1214/aos/1013203451` (Gradient Boosting).
10. **Chen & Guestrin (2016):** *XGBoost: A Scalable Tree Boosting System*, KDD '16, DOI `10.1145/2939672.2939785`, arXiv:1603.02754.
11. **Ke et al. (2017):** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NIPS 30 (2017) (Histogramm-Boosting / Vorbild für `HistGradientBoostingClassifier`).
12. **Grinsztajn, Oyallon & Varoquaux (2022):** *Why do tree-based models still outperform deep learning on tabular data?*, NeurIPS 2022, arXiv:2207.08815.
13. **Hollmann et al. (2025):** *Accurate predictions on small data with a tabular foundation model*, Nature, DOI `10.1038/s41586-024-08328-6` (TabPFN v2).
14. **Sadikin (2020):** *EHR Dataset for Patient Treatment Classification*, Mendeley Data, DOI `10.17632/7kv3rctx7m.1` (Datensatzquelle für `Krankenhaus.csv`).
15. Bereits in `references.bib`: `james2023islp` (ISLP Kap. 4 & 8), `groener2019kollege`.
