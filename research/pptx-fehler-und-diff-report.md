# Original-PPTX & Notebook Fehler-, Korrektur- und Streichungs-Report (VL 01–13)

> **Zweck dieses internen Reports (Phase 5.1):**
> 1. **Korrekturliste für Ihre eigenen Original-PPTX und -Notebooks** in `original_material/` (fachliche Fehler, Rechenfehler, Code-Bugs, veraltete APIs/Fristen, doppelte Folien, vergessene Prompts und Tippfehler mit exakter Folien-/Zellennummer).
> 2. **Transparenz-Übersicht „Was wurde gestrichen oder verschoben?“** beim Neubau von `lectures/de/01..13*.md`, damit Sie prüfen können, ob irgendeine gestrichene Folie zurück soll.
>
> *Hinweis: Dieses Dokument ist intern und wird vor der öffentlichen GitHub-Freigabe in Phase 5.5 per `.gitignore` vom öffentlichen Repository ausgeschlossen.*

---

## 1. Priorisierte Top-10-Fehler in den Original-PPTX & Notebooks (sofort fixenswert)

| Priorität | Originaldatei | Folie / Zelle | Konkreter Fehler | Korrekte Fassung |
|---|---|---|---|---|
| **1 (Kritisch)** | `Vorlesung 01 - Einführung und Übersicht.pptx` | **Folie 45** | **Rechenfehler um Faktor 1.000** bei der Instagram-Schreiblast: `1 Mrd. × 3 Fotos × 300 KB` ist dort als `900 GB/Tag (~10 MB/s)` angegeben. | `1 Mrd. × 3 × 300 KB` = **900 TB/Tag (~10 GB/s)** (bzw. bei realistischeren `100 Mio.` Uploads/Tag = **30 TB/Tag ≈ 350 MB/s**). |
| **2 (Kritisch)** | `V08_und_V09_CNN_and_Transfer_Learning_Malaria.ipynb` | **Zelle 73** | **Kritischer Preprocessing-Bug:** `MobileNetV2` wird mit `train_generator_ResNet50` / `test_generator_ResNet50` trainiert und getestet (`BGR` und `[-123, +151]` statt `RGB [-1, +1]`), weshalb `MobileNetV2` fälschlich auf `89,75 %` abstürzt. | Eigenes `mobilenet_v2.preprocess_input` (oder einheitliches PyTorch `weights.transforms()`); damit erreicht `MobileNetV2` > 95–96 %. |
| **3 (Kritisch)** | `V07_Supervised_Case_study_Direktmarketing_Kampagne.ipynb` | **Gesamtes NB / Zelle 75, 88, 90** | **Massives Target Leakage:** `duration` (Gesprächsdauer, erst *nach* dem Anruf bekannt) bleibt im Training; Zelle 90 deutet `duration` fälschlich als „plausibelsten Indikator“. Zudem vertauscht `Model_accuracy(y_test, y_pred)` Argumente (Zelle 75), `LabelEncoder` wird als „Embedding“ bezeichnet und vor dem Split gefittet, und der zeitliche Split (2008–2010) wird ignoriert. | `duration` vor dem Training strikt entfernen, lecksichere `scikit-learn Pipeline` + zeitlichen Split nutzen und Kosten-Threshold $\tau^*$ statt Accuracy anwenden. |
| **4 (Kritisch)** | `V10_Background Information_RNN Case Study Generating Text.ipynb` | **API-Setup** | **Hartcodierter Genius-API-Token** im Notebook sowie urheberrechtlich geschützte Taylor-Swift-Songtexte. | Token sofort entfernen / rotieren; offenen Textkorpus (Public Domain) verwenden. |
| **5 (Hoch)** | `Vorlesung 08 - Grundlagen überwachtes Lernen (Bilddaten)-v2.pptx` | **Folien 09, 26, 28, 43, 55, 60, 76** | Gleich **sechs fachliche Fehler** in einem Deck: (1) F. 09 & 55 zeigen $\tanh(z) \in (-1, 1)$ bei Sigmoid/Softmax; (2) F. 09 nennt „Wertebereich 0 bis 1“ pauschal (falsch für ReLU); (3) F. 26 vertauscht `width_shift_range` / `heigth_shift_range` (Typo + Achsen vertauscht) und nutzt veraltetes `ImageDataGenerator`; (4) F. 28 nennt Maximalpixelwert `256` statt **`255`**; (5) F. 43 schreibt Max-Pooling **`Stride = 0`** statt **`Stride = 2`**; (6) F. 76 zieht $\eta \cdot w$ statt **$\eta \cdot \frac{\partial \mathcal{L}}{\partial w}$** ab (und F. 60 schreibt „Testen“ statt „Training“). | Alle 6 Stellen korrigieren (siehe Detailtabelle VL 07/08 unten). |
| **6 (Hoch)** | `Vorlesung 11 - Generative AI mit Texten und Prompt Engineering.pptx` | **Folie 24, 35, 40, 45/46** | (1) F. 24: **`1288` Spalten** statt **`12288`** (die dort angegebene `~75 %`-Reduktion gegenüber `50.257` stimmt nur bei `12.288`, nicht bei `1.288`!); (2) F. 35 Few-Shot: „Who won the Stanley Cup in 2024? → Edmonton Oilers 1990“ (falsch/verwirrend, 2024 gewannen die Florida Panthers); (3) F. 40 verlinkt bei *Reflexion* versehentlich auf `/techniques/knowledge`; (4) F. 45 & 46 sind identische Duplikate. | `12288` korrigieren, Few-Shot-Beispiel korrigieren, Link auf `/techniques/reflexion` umstellen, doppelte F. 46 löschen. |
| **7 (Hoch)** | `Vorlesung 10 - Grundlagen Generative AI.pptx` & `Vorlesung 11 ...pptx` (Backup) | **V10 F. 13, 48, 49, 54** (= **V11 F. 82, 83, 88**) | (1) V10 F. 13: Doppel-Typo **`GENERAL ADVERSIAL NETWORKS`** (statt `GENERATIVE ADVERSARIAL NETWORKS`); (2) F. 48 / F. 82: **`Self-headed attention`** (falscher Fachbegriff → `Self-Attention` / `Multi-Head Attention`); (3) F. 49 / F. 83: Residual addiere „zum Positions-Encoding“ (korrekt: zum Eingabevektor der jeweiligen Teilschicht); (4) F. 54 / F. 88: irreführende `Flatten`-Analogie zum CNN. | Begriffe korrigieren und das 21-Folien-Backup-Duplikat zwischen V10 und V11 bereinigen. |
| **8 (Hoch)** | `Vorlesung 01 - Einführung und Übersicht.pptx` | **Folie 14** | Ordnet **Deep Blue (1997)** fälschlich unter **„Überwachtes Lernen“** ein. | Deep Blue war klassische regel-/suchbasierte KI (Alpha-Beta-Suche + handcodierte Bewertungsfunktion), kein ML. |
| **9 (Hoch)** | `Vorlesung 06 - Grundlagen ueberwachtes Lernen (tabellarische Daten).pptx` | **Folien 49, 79, 80** + `V06_Krankenhaus.ipynb` | (1) F. 49: Recall unscharf definiert (*„wie viele Elemente korrekt vorhergesagt“* statt Anteil korrekt erkannter *tatsächlich positiver* Fälle); (2) Backup F. 79: k-NN sei „ohne Labels einsetzbar“ (falsch für k-NN-Klassifikation!); (3) F. 80: Decision Trees pauschal „robust bei fehlenden Daten“ (bei klassischem `sklearn`-CART erst eingeschränkt); (4) `V06_Krankenhaus.ipynb`: `LogisticRegression` & `SVC` ohne `StandardScaler` (`ConvergenceWarning`, Recall bricht auf `0,37` ein); (5) `V06_Supervised Learning Regression.ipynb`: In-Sample-$R^2$ auf Trainingspunkten suggeriert `k-NN distance = 1,00` als Sieger. | Definitionen schärfen, `StandardScaler` in `Pipeline` setzen, stets auf Testdaten auswerten. |
| **10 (Mittel)** | `Vorlesung 13 - Ausblick ...pptx` | **Folien 11, 31, 39** | (1) F. 11: Typo **`Reward At+1` / `State At+1`** statt $R_{t+1}, S_{t+1}$; (2) F. 31 & 39: Rohe **Google-Gemini-Prompts** sichtbar auf der Folie stehengeblieben (`Gemini Prompt: build a table to explain RLHF with DPO...`). | Indizes auf $R_{t+1}, S_{t+1}$ korrigieren und rohe Prompt-Texte entfernen. |

---

## 2. Kapitelweise Detail-Übersicht: Fehler in Original-PPTX & was gestrichen/verschoben wurde

### Vorlesung 01 (`Vorlesung 01 - Einführung und Übersicht.pptx`, 48 Folien)
- **Fehler / Unkorrektheiten in Ihrer PPTX:**
  - **Folie 02:** Mehrfache Fragezeichen (`??`, `???`) als Entwurfs-Marker.
  - **Folie 14:** Deep Blue (1997) fälschlich als „Überwachtes Lernen“ klassifiziert (tatsächlich symbolische Suche + handgeschriebene Heuristik).
  - **Folie 45:** Rechenfehler um Faktor 1.000 bei der Instagram-Schreiblast (`900 GB/Tag` statt `900 TB/Tag` bei `1 Mrd. × 3 × 300 KB`).
  - **Folien 41 & 46:** Schwer lesbare Screenshot-Textwände.
- **Was gestrichen oder verschoben wurde:**
  - **Folien 1–5 (Prüfungsleistung & Gruppenarbeit):** Nach **Anhang D (Projektarbeit)** verschoben, damit der öffentliche Kurs fachlich neutral bleibt.
  - **Folien 11–26 (20 Showcase-Folien am Stück, z. B. BMW-Assistent, generische Produkt-Demos):** Stark verdichtet auf wenige ikonische Meilensteine (Deep Blue, AlphaGo Move 37, AlphaFold/Golkov 2016, GraphCast, AlphaEvolve) und um den roten Faden *Regeln vs. Lernen* sowie die *Kompressions-Kernthese* ergänzt.
  - **Business Model Canvas (Folie 40/41):** Gestrichen/verkürzt zugunsten der modernen 4-Stufen-Recommender-Architektur (Instagram + YouTube).

### Vorlesung 02 (`Vorlesung 02` [82 F.] + `Vorlesung 03 Spotify` [52 F.] + `Vorlesung 04 Case Study` [5 F.])
- **Fehler / Unkorrektheiten in Ihren PPTX & Notebooks:**
  - **V02 Folie 08:** Roher Entwurfs-Marker `SKALIERUNG???`.
  - **V02 Folie 57:** Semester-organisatorischer Platzhalter (`ToDo: Google Account eröffnen`).
  - **V02 Folie 64:** UTF-8-Bitmuster-Platzhalter `0 xxxxxxx`.
  - **`Vorlesung 03 - Vorgehen Data Science Use Case.pptx`:** Datei ist technisch beschädigt bzw. kein gültiges `.pptx`-ZIP-Archiv (nur das zugehörige PDF war lesbar).
  - **`V04_Data Science - Spotify Case study.ipynb`:** Rohe GenAI-Prompt-Artefakte in alten Markdown-/Code-Zellen.
- **Was gestrichen oder verschoben wurde:**
  - Drei alte Vorlesungen (139 Folien inkl. Backup) wurden zu einer fokussierten 90-Minuten-Vorlesung verdichtet.
  - **Datenmanagement at Scale (SQL, Star Schema, NoSQL, ETL; V02 Backup F. 60–82)** und **Statistische Verteilungen & p-Wert** wurden nicht gestrichen, sondern sauber in `:::vertiefung`-Boxen im Webbook verlagert.
  - **Titanic-Notebook (`Titanic_Notebook_Update_2026.ipynb`, 187 Zellen):** Bewußt aus VL 02 herausgehalten → wird in Phase 5.3 als fokussierter **Anhang E1 (End-to-End Klassisches ML)** sauber neu aufgebaut.
  - **IMDB- & Sustainability-Übungsnotebooks (`V03_...`):** Gestrichen zugunsten der durchgängigen Spotify-Case-Study + interaktivem EDA-Marimo-Labor.
  - **Kreditdaten-Cleaning-Übung (`V04` / `Loan_Data` mit bewußten Fehlern):** Kernprinzipien in VL 02 integriert, Datensatz selbst weiterverwendet in VL 03.

### Vorlesung 03 (`Vorlesung 05 - Grundlagen unüberwachtes Lernen.pptx`, 60 Folien)
- **Fehler / Unkorrektheiten in Ihrer PPTX:**
  - **Backup-Folie zur Ellbogen-Methode / SSE:** Unsaubere/fehlerhafte SSE-Formulierung (im Webbook sauber als Summe quadrierter Abstände zum eigenen Zentroid $\mu_j$ + Silhouetten-Koeffizient korrigiert).
  - **Einseitige Bewertung von Unsupervised Learning** („einfach anwendbar“ ohne Warnung vor Skalierungsabhängigkeit, beliebiger Cluster-Interpretation und t-SNE/UMAP-Abstandsfallen).
- **Was gestrichen oder verschoben wurde:**
  - Backup-Folien ohne eigenen Erkenntnisgewinn gestrafft; dafür massiv aufgewertet um **StandardScaler-Pflichtschritt**, **DBSCAN**, **PCA / t-SNE / UMAP**, **Word2Vec / Item2Vec** und die doppelte Fallstudie (*Spotify 100 Mio. Songs* + *UCI Online Retail*).

### Vorlesung 04 (`Vorlesung 06` [Regressionsteil] + `V06_Supervised Learning Regression.ipynb`)
- **Fehler / Unkorrektheiten in Ihrer PPTX & Notebook:**
  - **`V06_Supervised Learning Regression.ipynb`:** Mißt `r2_score(y, model.predict(X))` ausschließlich **In-Sample auf den 80 verrauschten Trainingspunkten**, wodurch `k-NN (distance)` fälschlich als perfektes Modell (`R² = 1,00`) erscheint statt als Lehrbuch-Overfitting!
  - **Historie Kleinste Quadrate:** Unpräzise ohne Trennung zwischen Legendre (Erstpublikation 1805) und Gauß (Entwicklung 1795, Publikation 1809).
- **Was gestrichen oder verschoben wurde:**
  - Die alte 83-Folien-Vorlesung 06 wurde didaktisch sauber auf **VL 04 (Regression)**, **VL 05 (Klassifikation & Ensembles)** und **VL 06 (Evaluation, Leakage & Bayes)** aufgeteilt.

### Vorlesung 05 (`Vorlesung 06` [Klassifikation/Bäume/Ensembles] + `V06_Krankenhaus / Iris / Mammography`)
- **Fehler / Unkorrektheiten in Ihrer PPTX & Notebooks:**
  - **V06 Folie 42:** Unsicheres `http://www.r2d3.us/...` statt `https://`.
  - **V06 Backup Folie 79 (k-NN):** Behauptet fälschlich „ohne Labels einsetzbar“ (k-NN-Klassifikation ist ein überwachtes Verfahren und braucht zwingend gelabelte Trainingsdaten!).
  - **V06 Backup Folie 80 (Decision Tree):** Pauschales „robust bei fehlenden Daten“ (trifft nativ auf `XGBoost` / `LightGBM` / `HistGradientBoosting` zu, nicht uneingeschränkt auf klassische `sklearn`-CARTs).
  - **`V06_Krankenhaus.ipynb`:** `LogisticRegression` und `SVC()` laufen ohne `StandardScaler` (`ConvergenceWarning`; `SVC`-Recall für stationäre Fälle bricht auf `0,37` ein); Mehrheitsklassen-Baseline (`59,6 %`) fehlte.
  - **`V06_Supervised Learning Mammography.ipynb`:** Nutzt `plot_confusion_matrix` (seit `scikit-learn` 1.2 entfernt → läuft nicht mehr!).
- **Was gestrichen oder verschoben wurde:**
  - **Iris** und **Mammography** als separate Notebooks gestrichen (Iris-Logik im 2D-Modellvergleich auf Halbmonden & Krankenhaus integriert; Krankenhaus als durchgängige Haupt-Fallstudie ausgebaut).

### Vorlesung 06 (`Vorlesung 06` [Evaluation/MLOps] + `Vorlesung 07` [6 F.] + `V07_Direktmarketing.ipynb`)
- **Fehler / Unkorrektheiten in Ihrer PPTX & Notebook:**
  - **V06 Folie 49:** Recall-Kurzdefinition unscharf (*„wie viele Elemente korrekt vorhergesagt“* statt Anteil korrekt gefundener *tatsächlich positiver* Fälle).
  - **`V07_Supervised_Case_study_Direktmarketing_Kampagne.ipynb`:**
    1. **Target Leakage durch `duration`** (und Fehlinterpretation in Zelle 90 als „plausibelster Indikator“).
    2. **Zelle 75:** `Model_accuracy(y_test, y_pred)` vertauscht Funktionsargumente.
    3. **Zelle 88:** Wertet versehentlich das ungetunte Basismodell statt des getunten Modells aus.
    4. `LabelEncoder` wird fälschlich als „Embedding“ bezeichnet und auf den gesamten Datensatz vor dem Split angewendet (*Preprocessing Leakage*).
    5. `train_test_split` ohne `stratify=y` und unter Ignorierung der Zeitachse 2008–2010 (verdeckt den Finanzkrisen-Drift!).
- **Was gestrichen oder verschoben wurde:**
  - Nichts Wesentliches gestrichen; vielmehr um **systematische Leakage-Typologie**, **PR-AUC**, **Kosten-Thresholding $\tau^*$** und **Satz von Bayes / Prävalenz-Falle** massiv ausgebaut.

### Vorlesung 07 (`Vorlesung 08 - Bilddaten-v2.pptx`, allgemeine NN-Folien)
- **Fehler / Unkorrektheiten in Ihrer PPTX:**
  - **Folie 09 & Folie 55:** Eingebettete Grafik `image8.png` zeigt **$\tanh(z) \in (-1, 1)$**, steht aber unter der Überschrift *Sigmoid* bzw. *Softmax*.
  - **Folie 09:** Nennt „begrenzte Wertemenge (0 bis 1)“ als pauschale Eigenschaft von Aktivierungsfunktionen (widerspricht ReLU $\in [0, \infty)$).
  - **Folie 60:** Tippfehler „Testen“ statt „Training“.
  - **Backup-Folie 76:** Falsche Gradient-Descent-Update-Formel: zieht $\eta \cdot w$ statt **$\eta \cdot \frac{\partial \mathcal{L}}{\partial w}$** ab!
  - **Folie 14:** Unsicheres `http://cs231n.stanford.edu/2022/` (veraltetes Jahr + `http://`).
  - **Veralteter Framework- & Buchstand:** TensorFlow/Keras statt PyTorch; Link auf Michael Nielsens Online-Buch (inzwischen offline).
- **Was gestrichen oder verschoben wurde:**
  - Saubere Trennung: **0 % CNN** in VL 07 (alle Bild-/CNN-Folien vollständig nach VL 08); dafür volle Tiefe zu Perzeptron, XOR, Backpropagation-Priorität (Linnainmaa/Werbos/Rumelhart), AdamW, Dropout und realer PyTorch-Sensordaten-Fallstudie (UCI HAR).

### Vorlesung 08 (`Vorlesung 08 - Bilddaten-v2.pptx` [CNN-Teil] + `Vorlesung 09 - Transfer Learning.pptx` [42 F.])
- **Fehler / Unkorrektheiten in Ihren PPTX & Notebooks:**
  - **V08-v2 Folie 26 & V09 Folie 42:** Veraltetes Keras `ImageDataGenerator` (in Keras 3 entfernt); außerdem auf F. 26 **`width_shift_range` mit „Vert. Schieben“** und **`heigth_shift_range` (Tippfehler!) mit „Horiz. Schieben“** vertauscht!
  - **V08-v2 Folie 28:** Nennt `256` als maximalen 8-Bit-Pixelwert (korrekt: **`255`** bei `0..255`).
  - **V08-v2 Folie 43:** Nennt „Max-Pooling mit 2×2 Filter und **Stride = 0**“ (korrekt: **`Stride = 2`**; Stride 0 wäre eine Endlosschleife!).
  - **V09 Architektur-Steckbrief:** Jahreszahl zu *EfficientNet* (Tan & Le) war `2020` statt **ICML 2019**.
  - **`V08_und_V09_CNN_and_Transfer_Learning_Malaria.ipynb`:**
    1. **Zelle 73:** Kritischer Preprocessing-Bug (`MobileNetV2` mit `ResNet50`-Generator trainiert).
    2. **Patienten-Leakage:** `splitfolders.ratio` verteilt Zellen desselben Patienten auf Train und Test.
    3. **Flatten-Parameterfalle:** Das „Simple CNN“ hatte durch `Flatten → Dense(512)` **21,59 Mio. Parameter** (fast 10× mehr als `MobileNetV2`!).
- **Was gestrichen oder verschoben wurde:**
  - **`V08_CNN_mit_Fashion_MNIST.ipynb`:** Bewußt gestrichen (zu trivial im Vergleich zur NIH-Malaria-Fallstudie + 3×3-Filter-Labor).
  - **V09 Folien 30–35 & 38 (Feature Maps, Grad-CAM, DINOv2-Attention):** Planmäßig nach **Vorlesung 09 (XAI, Bias & Regulierung)** verschoben.
  - **`Vorlesung Use Case Autonomous Driving with GTA.pptx` (4 Folien):** Bisher nicht integriert (aufgrund proprietärer Windows-/GTA-Abhängigkeit als Code-Projekt ungeeignet; bei Bedarf optional als reines Architektur-Lesestück im Anhang).

### Vorlesung 09 (`Vorlesung 09`, Folien 30–35, 38)
- **Fehler / Unkorrektheiten:** Keine groben Folienfehler in den 6 kurzen XAI-Folien, jedoch fehlten tabellarisches XAI (SHAP/LIME/Permutation Importance), Bias/Proxy-Diskriminierung, Fairness-Unmöglichkeitstheorem, DSGVO Art. 22 und die EU-AI-Act-Details vollständig (neu aufgebaut).
- **Was gestrichen wurde:** Nichts; alle 6 Originalfolien wurden übernommen und zu einer vollwertigen 90-Minuten-Vorlesung mit zwei Fallstudien (Malaria Grad-CAM + German Credit SHAP/Fairness) ausgebaut.

### Vorlesung 10 & 11 (`Vorlesung 10 - Grundlagen GenAI.pptx` [57 F.] & `Vorlesung 11 - GenAI Texte & Prompting.pptx` [91 F.])
- **Fehler / Unkorrektheiten in Ihren PPTX & Notebooks:**
  - **V10 Folie 11:** Veralteter Stand (`Stand 2023`) + Typo `von links nach recht` (statt `rechts`).
  - **V10 Folie 12:** Schreibweise `Open Ai:` (statt `OpenAI`).
  - **V10 Folie 13:** Doppel-Typo **`GENERAL ADVERSIAL NETWORKS`** (statt `GENERATIVE ADVERSARIAL NETWORKS`).
  - **V10 Folie 41 (= V11 F. 75):** Grammatik `häufigst eingesetzte` (statt `am häufigsten eingesetzten`) + veraltete Einschätzung, LSTM sei aktuell noch meistgenutzt.
  - **V10 Folie 48 (= V11 F. 82):** Falscher Fachbegriff **`Self-headed attention`** (korrekt: **Self-Attention** / **Multi-Head Attention**).
  - **V10 Folie 49 (= V11 F. 83):** Fachliche Ungenauigkeit: *„Residual: Der vorherige Ausgabevektor wird zum Positions-Encoding addiert“* (korrekt: zum Eingabevektor der jeweiligen Teilschicht $x + \text{Sublayer}(x)$).
  - **V10 Folie 54 (= V11 F. 88):** Irreführende Analogie der Ausgabe-Projektion zum `Flatten`-Vektor eines CNN.
  - **V11 Folie 24:** Zahlentypo **`1288` Spalten** statt **`12288`** (sonst paßt die `~75 %`-Reduktion gegenüber `50.257` nicht!).
  - **V11 Folie 26 & 28:** Identischer Textblock zu LayerNorm zweimal copy-pasted.
  - **V11 Folie 27:** Grammatik `ein “normale” Neuronales Netz` (statt `ein „normales“ Neuronales Netz`).
  - **V11 Folie 35:** Falsches/irreführendes Few-Shot-Beispiel (`Who won the Stanley Cup in 2024?` → `Edmonton Oilers 1990`).
  - **V11 Folie 36:** Komma-Fehler (`daß dem Modell gesagt, wird was zu tun ist`).
  - **V11 Folie 40 (Reflexion):** Copy-Paste-Link zeigt auf `/techniques/knowledge` statt `/techniques/reflexion`.
  - **V11 Folie 45 & 46:** Exaktes Folien-Duplikat (`Context anchor with boundaries`).
  - **V11 Folie 69:** Karpathy-YouTube-Link doppelt direkt hintereinander eingefügt.
  - **V10 Folien 37–57 vs. V11 Folien 71–91:** Kompletter 21-Folien-Backup-Block ist identisch in beiden PPTX dupliziert.
  - **`V10_Background Information_RNN Case Study Generating Text.ipynb`:** Hartcodierter Genius-API-Token, urheberrechtlich geschützte Taylor-Swift-Texte, veraltetes Keras.
- **Was gestrichen oder verschoben wurde:**
  - **Saubere thematische Neusortierung:** Sequenzen/RNN/LSTM/Transformer/LLM-Architektur (V10 Backup + V11 Teil 1) → vollständig in **VL 10**; Bild-GenAI/Diffusion (V10 Hauptteil) + Text-Prompting/Halluzinationen/RAG (V11 Teil 2) → vollständig in **VL 11**.
  - **V10 Folien 23–34 (10+ einzelne X/Twitter-Beispiele zu Nano Banana, Making Movies, „Exkurs: wir bauen einen digitalen Avatar“):** Gestrafft auf 2 eigene, reproduzierbare, urheberrechtlich saubere Bild-Prompting- & Blueprint-Beispiele (*Bibliothek* + *Puente Romano · Córdoba* + *Catedral de Sevilla*); X-Links und Avatar-Exkurs bewußt gestrichen (kurzlebig & nicht lizenzkompatibel).
  - **V11 Folien 41–56 (16 sehr ähnliche Prompt-Template-Folien am Stück, z. B. Reversal Prompts, Confidence-weighted Prompting):** Verdichtet auf die **6-Bausteine-Prompt-Anatomie + 5 moderne Praxismuster** (inkl. Verbalized Sampling & kopierbarem Template) plus strukturierte Webbook-Bibliothek.

### Vorlesung 12 (`Vorlesung 12 - Agentic AI.pptx`, 54 Folien)
- **Fehler / Unkorrektheiten in Ihrer PPTX:**
  - **Folie 08:** Zusammengeschriebenes `basedagents` im Literaturzitat Xi et al.
  - **Fast alle Folien (Footer):** Fehlendes Leerzeichen `Vorlesung 12 –Agentic AI`.
  - **Folie 25:** Erscheinungsjahr Chip Huyen *AI Engineering* als `2024` angegeben (offizielle Buchausgabe O'Reilly: **Januar 2025**; 2024 war Early Release).
  - **Folie 27:** Grammatik `Einfachstes Design-Entwurf` (statt `Einfachster Design-Entwurf`).
  - **Folie 29:** Rechtschreibung `in dem Ein- und Ausgaben` (statt `indem`).
  - **Folien 36 & 50:** `http://github.com/JensKohl/UseCase_LLMAgent_Teaching` (`http://` statt `https://`).
  - **Folie 54:** Fehlendes Leerzeichen `Wei et al.:”Chain-of-Thought`.
- **Was gestrichen oder verschoben wurde:**
  - **Folien 19–22 (NotebookLM-Anwendungsbeispiel mit X/Twitter-Links):** Bewußt ersetzt durch das offene, lokal reproduzierbare **Karpathy `AGENTS.md`-LLM-Wiki + Research Multi-Agent (`examples/wiki_research_agent/`)** inklusive lokalem Ollama/LM-Studio-Self-Hosting-Tutorial (kein Lock-in auf ein proprietäres Google-Produkt).
  - **Alle Kerninhalte (Xi-Anatomie, ReAct, Huyen 8 Stufen, kompletter Career-Coach-Codewalkthrough & Evals)** wurden vollständig übernommen und um *Lethal Trifecta*, *MCP/A2A*, *Prompt Caching*, *`pass@k` vs. `pass^k`* und *RSI Ebene 1 (AlphaEvolve, autoresearch)* erweitert.

### Vorlesung 13 (`Vorlesung 13 - Ausblick, ML in der Cloud & RL.pptx`, 40 Folien)
- **Fehler / Unkorrektheiten in Ihrer PPTX:**
  - **Folie 11:** Index-Typo **`Reward At+1`** und **`State At+1`** statt $R_{t+1}$ und $S_{t+1}$.
  - **Folie 31 & Backup-Folie 39:** Rohe **Gemini-Prompt-Texte** sichtbar auf den Folien stehengeblieben (`Prompt für Google Gemini: “create an image...”` bzw. `Gemini Prompt: build a table to explain RLHF with DPO...`).
  - **Folien 38–40:** Gemischte Sprache (englische Tabellen in deutschem Deck).
  - **Hinweis zur Datei `...-v2.pptx`:** Ließ sich nicht als Standard-PPTX-Folienstruktur parsen (möglicherweise fehlerhafter Keynote-Export); die reguläre `Vorlesung 13 ...pptx` (40 Folien) ist vollständig intakt.
- **Was gestrichen oder verschoben wurde:**
  - **Folien 5–8 (ML in der Cloud):** Bewußt nicht als eigener Block wiederholt, da bereits kanonisch in **VL 01**, **VL 06 (AWS-Architektur)** und **VL 12** behandelt (in VL 13 stattdessen gezielter Rückbezug bei RL-Sample-Ineffizienz + Cloud/Colab-Hinweis im Kurs-Abschluß).
  - **Backup-Folien 25 & 37:** Redundant zusammengeführt; Backup-Folien 38–40 (RLHF, DPO, STaR) auf Deutsch nach vorne geholt und um **GRPO/RLVR**, **Model Collapse**, **`AutoResearch_SuperMarioBros`** und das lauffähige **Qwen3-LoRA-RLVR-Experiment** ergänzt.
