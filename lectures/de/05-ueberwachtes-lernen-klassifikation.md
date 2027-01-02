---
id: "05"
order: 5
act: 2
title: "Überwachtes Lernen II: Klassifikation"
subtitle: "Logistische Regression, Entscheidungsbäume & Ensembles"
leitfrage: "Wie lernen Modelle, Daten verläßlich in Kategorien einzuteilen?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

In [Vorlesung 04](/04-ueberwachtes-lernen-regression/) haben wir gelernt, wie ein überwachtes Modell aus historischen Beispielen $(X, y)$ eine Vorhersageformel für **stetige Zahlenwerte** ($y \in \mathbb{R}$) berechnet, etwa einen Immobilienpreis in Dollar oder eine Fahrzeit in Minuten, bei denen die genaue Größe der Abweichung zählt. Viele wichtige Entscheidungen im Alltag, in der Medizin, in der Psychologie und in der Wirtschaft verlangen am Ende jedoch keine beliebige Kommazahl, sondern ein **klares Urteil zwischen diskreten, das heißt endlich vielen (abzählbaren) Kategorien** ($y \in \{0, 1, \dots, K-1\}$):

- **Notaufnahme und klinische Ersteinschätzung:** Muß eine Patientin anhand ihrer Blutwerte und ihres Alters **stationär aufgenommen** werden (Klasse 1), oder genügt eine **ambulante Behandlung** (Klasse 0) [@sadikin2020ehr]? Genau diesen medizinischen Anwendungsfall modellieren wir heute in unserer Case Study auf 4.412 Patientenakten Schritt für Schritt.
- **Zahlungsverkehr und Betrugserkennung:** Wenn Sie im Ausland mit Ihrer Karte bezahlen, entscheidet ein Modell in wenigen Dutzend Millisekunden zwischen *regulärer Zahlung* (0) und *Kreditkartenbetrug: Karte sperren* (1).
- **Kommunikation und Studium:** Ihr E-Mail-Postfach trennt laufend *wichtige Nachrichten* von *Spam und Phishing*; Hochschulen und Beratungsstellen nutzen Frühwarnmodelle auf Studienverlaufsdaten, um *abbruchgefährdete Studierende* rechtzeitig zu unterstützen.
- **Kreditvergabe, Personal und Kundenbindung:** Ob ein Kreditantrag bewilligt wird, ob ein Abonnent im nächsten Monat kündigt (*Churn Prediction*) oder in welche Risikostufe ein Versicherungsfall fällt: Überall dort liegt ein **Klassifikationsproblem (*Classification*)** vor [@james2023islp].

:::slides-only{minutes="3" subtitle="Motivation & Alltagsrelevanz"}
### Von Zahlen zu Entscheidungen: Wo Klassifikation Ihren Alltag steuert
- **Rückblick VL 04 (Regression):** Vorhersage einer **stetigen Zahl** $y \in \mathbb{R}$ (Mietpreis, Lieferzeit), bei der die **Größe des Abstands zählt** (10 € Fehler ist viel besser als 500 € Fehler).
- **Heute in VL 05 (Klassifikation):** Einteilung in **diskrete (endlich viele) Kategorien** $y \in \{0, 1, \dots\}$ samt Wahrscheinlichkeit:
  - **Klinik & Medizin:** Stationäre Aufnahme (1) oder ambulante Behandlung (0) aus Laborwerten [@sadikin2020ehr]?
  - **Finanzen & Sicherheit:** Echte Kartenzahlung oder Betrugsversuch in Millisekunden erkennen.
  - **Alltag & Hochschule:** Spam- und Phishing-Filter; Frühwarnsysteme gegen Studienabbruch.
  - **Wirtschaft:** Kreditwürdigkeit, Kundenabwanderung (*Churn*) oder Qualitätsprüfung in der Produktion.

> Während Regression fragt *„Wie viel?“*, beantwortet Klassifikation die Frage *„Welche Kategorie, und mit welcher Wahrscheinlichkeit?“*
<!-- notes -->
Mit einer Alltagssituation einsteigen: Jede und jeder im Hörsaal hat heute morgen schon mehrere Klassifikatoren ausgelöst (Spam-Filter im Postfach, Entsperrung am Smartphone, Betrugsprüfung beim kontaktlosen Bezahlen). Wichtig beim Kontrast zu VL 04: Bei Regression zählte der numerische Abstand in Euro oder Minuten; bei Klassifikation gibt es keine beliebige Zwischenzahl wie „0,37 Katze“, sondern diskrete Klassen und Wahrscheinlichkeiten!
:::

Zugleich räumt dieses fünfte Kapitel mit einem verbreiteten Irrtum auf. Wer heute Berichte über Künstliche Intelligenz liest, gewinnt leicht den Eindruck, tiefe neuronale Netze hätten alle älteren Verfahren abgelöst. Für Bilder, Audio und Sprache trifft das tatsächlich zu (**Teil III & IV** ab [Vorlesung 07](/07-neuronale-netze/)). Sobald Daten jedoch als **strukturierte Tabelle mit Zeilen und fachlich benannten Spalten** (*tabellarische Daten*) vorliegen, zeigt die Forschung ein anderes Bild: Dort sind **baumbasierte Ensemble-Verfahren**, insbesondere **Random Forests** [@breiman2001randomforest] und **Gradient Boosting** (`XGBoost`, `LightGBM`, `HistGradientBoosting`) [@chen2016xgboost; @ke2017lightgbm], bis heute der praktische Standard und übertreffen tiefe neuronale Netze auf typischen Tabellengrößen regelmäßig in Genauigkeit, Trainingsgeschwindigkeit und Robustheit [@grinsztajn2022tabular].

Wie sich die Verfahren der letzten drei Wochen und unsere heutigen Klassifikatoren in eine gemeinsame Übersicht einfügen, zeigt das Auswahlschema nach **Stefan Gröner und Stephanie Heinecke** [@groener2019kollege] in Abbildung 1:

:::slides-and-book{minutes="3" subtitle="Methoden-Landkarte" title="Welcher Algorithmus wofür? Einordnung in den Gesamtkurs"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/05-algorithmen-kompass.drawio.svg" alt="Entscheidungsdiagramm zur Algorithmenauswahl nach Gröner und Heinecke: Ohne gelabelte Daten führen die Pfade zu Clustering und Dimensionsreduktion; mit gelabelten Daten verzweigt der Pfad je nach numerischer Vorhersage zur Regression oder bei Kategorien zur Klassifikation mit Logistischer Regression, Entscheidungsbaum, Naive Bayes, k-NN, Stützvektormaschine und Entscheidungsbaum-Ensembles" />
<span><strong>Abbildung 1:</strong> Algorithmen-Auswahlschema im Gesamtkurs, eigene Darstellung nach S. Gröner &amp; S. Heinecke [@groener2019kollege].</span>
</div>
<div class="ml-card">
<strong>Unser Weg durch die Landkarte &amp; zwei Pole bei tabellarischen Daten</strong>
<ul>
<li><strong>Kursverlauf:</strong> Ohne Labels y (VL 03: Clustering &amp; PCA) → stetige Zahl y (VL 04: Regression) → <strong>Kategorie y (heute, VL 05: Klassifikation)</strong>.</li>
<li><strong>Zwei Pole auf Tabellen:</strong> <em>Einfach &amp; lesbar</em> (Logistische Regression, flacher Baum) gegen <em>höchste Genauigkeit</em> (Random Forest, Gradient Boosting [@grinsztajn2022tabular]).</li>
</ul>
</div>
</div>

> **Roter Faden:** Von der **Logistischen Regression** über die klassischen Verfahren und **Entscheidungsbäume** bis zu **Random Forest & Gradient Boosting**.
<!-- notes -->
Das Übersichtsdiagramm oben zeigt den Studierenden auf einen Blick, wie VL 03 (grüner Kasten oben links), VL 04 (Regression oben rechts) und VL 05 (Klassifikation unten) zusammengehören und wo die zwei Pole Lesbarkeit vs. Genauigkeit liegen.
:::

Nach diesem fünften Kapitel können Sie:
1. Erklären, wie die **Sigmoid-Funktion** unsere lineare Gleichung $w^\top x + b$ aus Vorlesung 4 in eine Wahrscheinlichkeit zwischen 0 und 1 übersetzt (**Logistische Regression**), warum dort **Kreuzentropie (*Log-Loss*)** statt MSE minimiert wird und woran rein lineare Trennlinien scheitern.
2. **Sieben zentrale Klassifikationsalgorithmen** (**Logistische Regression**, **Naive Bayes**, **k-NN**, **Support Vector Machine**, **Entscheidungsbaum**, **Random Forest** und **Gradient Boosting**) anhand ihrer Funktionsweise, ihrer **Trennlinien im Diagramm**, ihrer Skalierungsanforderungen sowie ihrer Stärken und Schwächen vergleichen.
3. Nachvollziehen, nach welchem Prinzip ein **Entscheidungsbaum (*Decision Tree*)** Schritt für Schritt die beste Ja/Nein-Frage für eine Einteilung auswählt und warum zu viele Einteilungen zum Auswendiglernen (*Overfitting*) führen.
4. Die beiden großen Prinzipien des **Ensemble-Lernens** voneinander abgrenzen: **Bagging $\rightarrow$ Random Forest** (parallele, gleichgewichtete Zufallsbäume senken die Streuung / Varianz) gegen **Boosting $\rightarrow$ Gradient Boosting / XGBoost / LightGBM** (sequentielle Bäume lernen gezielt die Restfehler der Vorgänger).
5. Auf einem veröffentlichten anonymisierten Krankenhaus-Datensatz (`krankenhaus.csv`, 4.412 Patientenakten) eine vollständige Klassifikations-Pipeline inklusive **stratifiziertem Split**, **Mehrheitsklassen-Baseline** und **Merkmalswichtigkeit (*Feature Importance*)** umsetzen und kritisch beurteilen, warum die bloße Gesamt-Trefferquote (*Accuracy*) bei medizinischen Entscheidungen täuschen kann.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## 5-Phasen-Ablauf, Wahrscheinlichkeiten, Baseline & Grundideen
:::

### Einordnung in den 5-Phasen-Ablauf des überwachten Lernens

Genau wie bei der Regression in [Vorlesung 04](/04-ueberwachtes-lernen-regression/) folgt jedes saubere Klassifikationsprojekt demselben durchgängigen **5-Phasen-Ablauf** (Abbildung 2): Nach der explorativen Datenarbeit (**Phase 1**, VL 02) stehen heute insbesondere die saubere Datenaufteilung mit `stratify=y` und Pipeline-Vorbereitung (**Phase 2**) sowie das Training und Vergleichen unserer sieben Klassifikationsverfahren (**Phase 3**) im Mittelpunkt. Die systematische Bewertung des eingefrorenen Modells auf `X_test`, Fehlerkosten-Schwellenwerte (**Phase 4**) und MLOps im laufenden Betrieb (**Phase 5**) bilden den Schwerpunkt von [Vorlesung 06](/06-modell-evaluation/).

:::slides-and-book{minutes="2" subtitle="Orientierung in Teil II" title="Der 5-Phasen-Ablauf im überwachten Machine Learning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/04-ml-lebenszyklus-5-phasen.drawio.svg" alt="Fünfphasiges Ablaufdiagramm des überwachten Machine Learning: 1. Daten und EDA mit Rohdaten, Prüfung und Zielgröße (VL 02); 2. Aufbereiten und Split in Trainings-, Validierungs- und zurückgehaltene Testdaten samt Pipeline; 3. Training und Tuning mit offenen Gewichten durch Vorwärtsrechnung, Fehlerfunktion und Parameter-Update (Kern von VL 04 und VL 05); 4. Prüfung und Urteil mit fest eingefrorenen Gewichten auf X_test, Metriken und Schwellenwert (Kern von VL 06); 5. Live-Betrieb mit API-Inferenz, Monitoring und kontrolliertem Retraining" />
<span class="ml-caption">Abbildung 2: Einheitlicher 5-Phasen-Ablauf über Teil II (VL 04–06), eigene Darstellung nach CRISP-DM (Chapman et al. [@chapman2000crispdm]) und Amershi et al. [@amershi2019se4ml]. In dieser Vorlesung schauen wir uns vor allem in <strong>Phase 2</strong> (stratifizierter Split &amp; Pipeline) und <strong>Phase 3</strong> (Training von sieben Klassifikationsverfahren) an.</span>
</div>

> **Orientierung:** Solange Gewichte, Splits oder Hyperparameter angepaßt werden, befinden Sie sich in **Phase 3**; die **Testdaten aus Phase 2** bleiben bis zur abschließenden Prüfung (**Phase 4**) unberührt.
<!-- notes -->
Denselben 5-Phasen-Ablauf wie in VL 04 kurz aufgreifen: Heute vertiefen wir Phase 2 (stratifizierter Split statt Zufalls-Split) und Phase 3 (sieben Klassifikationsverfahren), bevor nächste Woche in VL 06 Phase 4 (Evaluation, Fehlerkosten, Bayes) und typische Fehlerquellen über alle 5 Phasen im Mittelpunkt stehen.
:::

### Klassen, Wahrscheinlichkeiten, Datenaufteilung und die Mehrheitsklassen-Baseline

In der Klassifikation nimmt die Zielvariable $y$ endlich viele diskrete Werte an. Bei genau zwei Ausprägungen sprechen wir von **binärer Klassifikation** ($y \in \{0, 1\}$, etwa 0 = ambulant, 1 = stationär), bei drei oder mehr Kategorien von **Mehrklassen-Klassifikation** (*Multiclass Classification*, etwa zehn Handschriftziffern 0 bis 9 oder drei Pflanzenarten).

Ein zentraler Grundgedanke gleich zu Beginn: **Moderne Klassifikatoren geben intern nicht sofort eine nackte Klassenzahl 0 oder 1 aus, sondern schätzen zuerst eine Wahrscheinlichkeit** $\hat{p}_i = P(y_i = 1 \mid x_i)$ zwischen 0 (0 %) und 1 (100 %). Erst im zweiten Schritt ordnet ein **Entscheidungsschwellenwert $\tau$ (*Decision Threshold*, Standard $\tau = 0{,}50$)** den Fall einer konkreten Klasse zu (Klasse 1 ab der Schwelle $\tau$, sonst Klasse 0; `scikit-learn`s `.predict()` ordnet exakte Gleichstände bei 0,50 per `argmax` der Klasse 0 zu). Dieser Zwischenschritt ist in der Praxis sehr hilfreich: Eine Notaufnahme bewertet eine geschätzte Einweisungswahrscheinlichkeit von 0,96 anders als einen Grenzfall mit 0,51, und in [Vorlesung 06](/06-modell-evaluation/) passen wir diesen Schwellenwert $\tau$ gezielt an, sobald ein übersehener Krankheitsfall schwerer wiegt als eine vorsorgliche Nachuntersuchung.

Vor jedem Training gelten zwei methodische Grundlagen für die Datenaufteilung und den Vergleichsmaßstab:

1. **Stratifizierter Train/Test-Split (`stratify=y`) und die Wahl des Teilungsverhältnisses:**
   Beim Aufteilen in Trainings- und Testmenge sorgt der Parameter `stratify=y` dafür, daß das Verhältnis der Klassen in beiden Teilen gleich bleibt (z. B. jeweils 40,4 % stationäre Fälle in Training und Test). Zwei häufige Praxisfragen gehören direkt dazu:
   - *Wann wählt man 70 : 30 (bzw. 60 : 20 : 20), wann 80 : 20 oder 95 : 5?* Das hängt vor allem von der **Gesamtzahl der Datenzeilen** ab: Bei kleineren bis mittleren Tabellen (500 bis 10.000 Zeilen, wie unseren 4.412 Patientenakten) nutzt man **70 : 30 oder 80 : 20** (bzw. **60 : 20 : 20**, wenn zusätzlich eine eigene Validierungsmenge für das Einstellen von Hyperparametern gebraucht wird), damit im Testset genügend Fälle jeder Klasse für eine verläßliche Bewertung liegen. Hat ein Konzern oder ein Deep-Learning-Projekt dagegen **1.000.000 Zeilen**, genügen oft **95 : 5 oder 98 : 2**, weil selbst 2 % bereits 20.000 Testfälle umfassen.
   - *Was tut man, wenn man den wahren Klassenanteil in der Realität nicht genau kennt?* In der Regel ist der vorliegende Datensatz Ihre beste Schätzung der Realität; `stratify=y` stellt dann sicher, daß Trainings- und Testmenge fair vergleichbar aus derselben Verteilung stammen. Wurde der Datensatz jedoch **bewußt künstlich zusammengestellt** (z. B. je 500 Betrugsfälle und 500 normale Zahlungen für das Training, obwohl Betrug im echten Alltag nur 0,2 % aller Zahlungen ausmacht), darf das Testset **nicht** künstlich bei 50 : 50 bleiben, sondern muß die echte Alltagsquote widerspiegeln (oder die geschätzten Wahrscheinlichkeiten müssen nachträglich auf die reale Grundquote umgerechnet werden, siehe [Vorlesung 06](/06-modell-evaluation/)).

2. **Münzwurf (50 %) vs. Mehrheitsklassen-Baseline (`DummyClassifier`):**
   Wie gut ist pures Raten bei zwei Klassen? Wer **ohne Blick in die Daten eine faire Münze wirft**, liegt bei zwei Kategorien tatsächlich im Schnitt zu **50,0 %** richtig. Sobald die beiden Klassen in den Daten aber **ungleich häufig** vorkommen, gibt es eine noch simplere Strategie, die jedes echte Machine-Learning-Modell schlagen muß: die **Mehrheitsklassen-Baseline (*Majority-Class Baseline*)**. Sind in unserem Krankenhaus-Datensatz 59,6 % aller Patienten ambulant (0) und 40,4 % stationär (1), erreicht ein Programm, das ohne Blick auf die Blutwerte immer nur die häufigste Trainingsklasse vorhersagt (*„alle ambulant“*), bereits **59,6 % Trefferquote (*Accuracy*)** (und bei 99 % legitimen Kartenzahlungen sogar 99,0 %!). Deshalb ist nicht 50 %, sondern immer der **Anteil der häufigsten Klasse** die wahre Mindestlatte [@james2023islp].

:::slides-only{minutes="3" subtitle="Grundbegriffe & methodische Grundlagen"}
### Was ein Klassifikator schätzt (und die Mindestlatte)
<div class="ml-cols">
<div class="ml-card">
<strong>Wahrscheinlichkeit statt bloßer Klassenzuweisung</strong>
<ul>
<li><strong>Binär:</strong> y ∈ {0, 1} (z. B. <em>ambulant / stationär</em>); <strong>Mehrklassen:</strong> y ∈ {0, …, K−1}.</li>
<li>Modelle schätzen zuerst eine Wahrscheinlichkeit <strong>p = P(y = 1 | x) ∈ [0, 1]</strong>.</li>
<li>Erst ein Schwellenwert (Standard 0,50) ordnet daraus <strong>Klasse 0 oder Klasse 1</strong> zu.</li>
</ul>
</div>
<div class="ml-card">
<strong>Aufteilung &amp; Vergleichsmaßstab</strong>
<ul>
<li><strong>Stratifizierter Split (<code>stratify=y</code>):</strong> Gleiche Klassenanteile in Train &amp; Test (bei ~4.000 Zeilen typisch 70 : 30 oder 80 : 20).</li>
<li><strong>Münzwurf vs. Mehrheits-Baseline:</strong> Blindes Münzwerfen trifft 50 %; sind aber 59,6 % ambulant, schafft stures <em>„immer Klasse 0“</em> (<code>DummyClassifier</code>) schon <strong>59,6 % Genauigkeit</strong>!</li>
</ul>
</div>
</div>

> **Merksatz:** Beurteilen Sie die Genauigkeit (*Accuracy*) eines Klassifikators immer im Vergleich zur Häufigkeit der größten Klasse (Mehrheits-Baseline)!
<!-- notes -->
Den Unterschied zwischen 50 % Münzwurf und 59,6 % Mehrheits-Baseline klar betonen: Bei exakt 50:50 verteilten Klassen fallen beide zusammen. Sobald eine Klasse häufiger ist (z. B. 60:40 im Krankenhaus oder 99:1 bei Kreditkartenbetrug), wäre ein Modell mit 58 % bzw. 98 % Accuracy sogar schlechter als der DummyClassifier, der immer nur die häufigste Klasse nennt!
:::

### Zwei Grundideen: Geometrische Trennlinien vs. Wenn-Dann-Regeln

Wie trennt ein Computer nun Klassen anhand von Merkmalen? Stellen Sie sich ein zweidimensionales Koordinatensystem vor: Jedes gemessene Merkmal bildet eine Achse, etwa waagerecht die Blutplättchen (*Thrombozyten*) und senkrecht die weißen Blutkörperchen (*Leukozyten*). Jeder Patient ist ein Punkt in diesem Diagramm, blau für ambulant (0) und orange für stationär (1). Die meisten Verfahren dieser Vorlesung folgen einer von zwei Grundideen (während *Naive Bayes* ergänzend rein probabilistisch über Spaltenwahrscheinlichkeiten vorgeht):

- **Geometrische Gleichungen und Abstände (*Logistische Regression, SVM, k-NN*):** Diese Verfahren rechnen direkt mit Koordinaten und Abständen im Diagramm. Eine mathematische Gleichung wie $w_1 x_1 + w_2 x_2 + b = 0$ definiert dabei eine **durchgehende Gerade**, kompliziertere Abstandsfunktionen (wie bei SVM oder k-NN) eine **geschwungene Kurve**, die den Raum in einen „ambulanten“ und einen „stationären“ Bereich teilt (**Entscheidungsgrenze**, engl. *Decision Boundary*). Weil eine Spalte mit großen Zahlen (z. B. Einkommen in Euro) jede Abstandsmessung dominieren würde, benötigen diese Verfahren zwingend eine **Standardisierung (`StandardScaler`)** aus Vorlesung 3 und 4.
- **Wenn-Dann-Entscheidungsbäume (*Decision Tree, Random Forest, Gradient Boosting*):** Ein Entscheidungsbaum rechnet keine schrägen Linien über mehrere Spalten gleichzeitig aus. Stattdessen stellt er nacheinander einfache Schwellenfragen an jeweils **eine einzelne Spalte**: *„Liegen die Thrombozyten unter 145? Falls nein: Liegen die Leukozyten über 12,5?“* Weil jede Frage nur eine Achse bei einem festen Zahlenwert teilt, entsteht im Diagramm ein **senkrechter oder waagerechter Schnitt**, der die Fläche Schritt für Schritt in **rechteckige Bereiche (Boxen)** zerlegt. Da sich die Antwort auf *Alter > 50 Jahre?* nicht ändert, wenn man das Alter in Monaten angibt, benötigen Bäume **keinerlei Skalierung** [@breiman1984cart; @james2023islp]. Stellt ein einzelner Baum jedoch viel zu viele Fragen hintereinander, umzäunt er einzelne Zufallspunkte mit winzigen Mini-Rechtecken (**Auswendiglernen / *Overfitting***); erst das Kombinieren vieler Bäume (**Ensemble**) löst dieses Problem.

:::slides-only{minutes="3" subtitle="Mentales Modell"}
### Zwei Grundideen: Geometrie vs. Wenn-Dann-Regeln
<div class="ml-cols">
<div class="ml-card">
<strong>Geometrie &amp; Abstände</strong><br />
<em>Logistische Regression, SVM, k-NN</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Jedes Merkmal ist eine Koordinatenachse → Gleichungen oder Abstände trennen die Punktwolken durch eine <strong>Gerade oder Kurve</strong>.</li>
<li class="ml-pm-plus">Sehr gut für fließende Übergänge zwischen Gruppen.</li>
<li class="ml-pm-minus"><strong>Skalierungspflicht:</strong> Ohne <code>StandardScaler</code> verzerren große Maßeinheiten den Abstand!</li>
</ul>
</div>
<div class="ml-card">
<strong>Wenn-Dann-Entscheidungsbäume</strong><br />
<em>Entscheidungsbaum, Random Forest, Gradient Boosting</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Jede Frage prüft eine Schwelle in <strong>einer Spalte</strong> (z. B. Leukozyten &gt; 12?) → waagerechte &amp; senkrechte Schnitte formen <strong>Rechteck-Bereiche</strong>.</li>
<li class="ml-pm-plus"><strong>Keine Skalierung nötig;</strong> ideal für gemischte Tabellenspalten.</li>
<li class="ml-pm-minus">Ein tiefer Einzelbaum lernt leicht Zufälle auswendig (<strong>Overfitting</strong>) → erst viele kombinierte Bäume (<strong>Ensemble</strong>) lösen das!</li>
</ul>
</div>
</div>

> **Kurzüberblick:** Geometrische Modelle trennen Klassen durch Linien oder Kurven (**Skalierung nötig**); Entscheidungsbäume teilen Daten durch Wenn-Dann-Fragen in Rechteck-Bereiche (**keine Skalierung nötig**).
<!-- notes -->
Diese beiden Bilder an der Tafel oder mit den Händen kurz in die Luft zeichnen: Links eine schräge Linie/Kurve quer durch die Punktwolke, rechts waagerechte und senkrechte Schnitte wie beim Aufteilen eines Grundstücks in rechteckige Parzellen! Ergänzend erwähnen, daß Naive Bayes als probabilistisches Verfahren Spaltenwahrscheinlichkeiten direkt multipliziert.
:::

---

## Detaillierung

*Stufe 2: Alle sieben Klassifikationsverfahren im einheitlichen Aufbau (Intuition, Mechanik, Stärken & Schwächen) sowie visueller Vergleich*

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung I: Klassische Verfahren
## Logistische Regression, Naive Bayes, k-NN & Support Vector Machine
:::

### 1. Logistische Regression: Sigmoid-Funktion und Kreuzentropie (Log-Loss)

Knüpfen wir direkt dort an, wo [Vorlesung 04](/04-ueberwachtes-lernen-regression/) aufgehört hat. Dort berechnete die multiple lineare Regression aus den Merkmalen $x = (x_1, \dots, x_p)$ zunächst eine gewichtete Summe:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b = w^\top x + b$$

Warum können wir diese Gerade nicht unverändert auf 0/1-Klassen (0 = ambulant, 1 = stationär) anwenden? Abbildung 3 zeigt das Problem sofort: Eine Gerade liefert für kleine $z$-Werte Ergebnisse unter 0 (z. B. −0,25, eine unmögliche „negative Wahrscheinlichkeit“) und für große $z$-Werte Zahlen über 1 (+1,30). Außerdem ziehen weit außen liegende Fälle am Rand die gesamte Gerade flacher und verschieben den kritischen Übergangspunkt bei 0,50.

Die Lösung formulierte der britische Statistiker **David R. Cox (1958)** [@cox1958logistic]: Wir berechnen im ersten Schritt exakt denselben linearen Punktwert $z = w^\top x + b \in (-\infty, +\infty)$ wie in Vorlesung 4, übersetzen ihn im zweiten Schritt aber über eine S-förmige Kurve in eine gültige Wahrscheinlichkeit zwischen 0 und 1, die **Sigmoid-Funktion (*Sigmoid Function*, auch *logistische Funktion*)**:

$$\hat{p} = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Trotz ihres Namens ist die **Logistische Regression (*Logistic Regression*)** also **kein Regressionsverfahren für beliebige Zahlen, sondern ein Klassifikator**. Drei Beispielwerte machen das Verhalten der Sigmoid-Kurve in Abbildung 3 und im 3-Schritt-Ablauf von Abbildung 4 sofort greifbar:
- **Großer positiver Wert ($z = +5$):** Wegen $e^{-5} \approx 0{,}0067$ ergibt sich $\sigma(+5) = \frac{1}{1 + 0{,}0067} \approx 0{,}993$, also **99,3 % Wahrscheinlichkeit für Klasse 1**.
- **Großer negativer Wert ($z = -5$):** Wegen $e^{-(-5)} = e^{5} \approx 148{,}4$ folgt $\sigma(-5) = \frac{1}{1 + 148{,}4} \approx 0{,}007$, also nur **0,7 % Wahrscheinlichkeit für Klasse 1** (fast sicher Klasse 0).
- **Genau in der Mitte ($z = 0$):** Wegen $e^{0} = 1$ gilt $\sigma(0) = \frac{1}{1 + 1} = 0{,}50$ (**50 : 50 unentschieden**). Bei der Standardschwelle 0,50 liegt die **Entscheidungsgrenze** somit genau dort, wo $w^\top x + b = 0$ gilt, also geometrisch auf einer **Geraden** (bei 2 Merkmalen) bzw. einer flachen **Trennebene** (bei $p$ Merkmalen) [@james2023islp].

:::slides-and-book{minutes="2.5" subtitle="Gerade vs. Sigmoid" title="Warum eine Gerade für Vorhersage von Klassen nicht geeignet ist"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-gerade-vs-sigmoid.png" class="ml-book-tall" alt="Vergleich einer rot gestrichelten linearen Regressionsgeraden mit der grünen S-förmigen Sigmoid-Kurve auf 0/1-Klassendaten über dem linearen Punktwert z = w mal x plus b: Die Gerade schießt links in den unmöglichen Bereich unter 0 (p kleiner 0) und rechts über 1 (p größer 1) hinaus, während die Sigmoid-Kurve glatt zwischen 0 und 1 bleibt und bei p = 0,50 (z = 0) die Grenze zwischen Klasse 0 und Klasse 1 bildet" style="max-height:230px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 3:</strong> Lineare Gerade (rot gestrichelt) vs. exakte Sigmoid-Kurve <em>σ</em>(<em>z</em>) (grün) auf 0/1-Klassen [@cox1958logistic].</span>
</div>
<div class="ml-card">
<strong>Was die Grafik Schritt für Schritt zeigt</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Rote Gerade versagt:</strong> Liefert unmögliche Werte unter 0 % (p &lt; 0) und über 100 % (p &gt; 1).</li>
<li class="ml-pm-plus"><strong>Grüne Sigmoid-Kurve σ(z):</strong> Hält jede Vorhersage garantiert zwischen 0 und 1 [@cox1958logistic].</li>
<li class="ml-pm-plus"><strong>Schwelle p = 0,50 (bei z = 0):</strong> Links davon Vorhersage <em>Klasse 0</em>, rechts <em>Klasse 1</em>.</li>
</ul>
</div>
</div>

> Eine Gerade schießt unter 0 und über 1 hinaus; erst die S-förmige **Sigmoid-Kurve** macht aus dem linearen Punktwert $z = w^\top x + b$ eine gültige Wahrscheinlichkeit zwischen 0 % und 100 %.
<!-- notes -->
Links im Plot die beiden rot hinterlegten Verbotszonen zeigen: Eine Wahrscheinlichkeit von minus 25 % oder plus 125 % ergibt keinen Sinn. Die grüne Sigmoid-Kurve legt sich dagegen flach an 0 % und 100 % an und hat ihren steilsten Übergang genau bei 50 % (z = 0).
:::

:::slides-and-book{minutes="3" subtitle="Nahtlose Brücke aus VL 04" title="Funktionsweise logistische Regression"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/05-sigmoid-logistische-regression.drawio.svg" alt="Dreistufiges Architekturdiagramm der Logistischen Regression: Schritt 1 berechnet aus den Eingabemerkmalen die bekannte lineare Summe z = w1 x1 + ... + wp xp + b mit Wertebereich von minus unendlich bis plus unendlich; Schritt 2 schickt z durch die S-förmige Sigmoid-Kurve sigma(z) = 1 / (1 + exp(-z)) mit Wert 0,50 bei z = 0; Schritt 3 gibt die Wahrscheinlichkeit p = P(y = 1 | x) zwischen 0 und 1 aus und teilt ab p >= 0,50 der Klasse 1, darunter der Klasse 0 zu, während unten der Log-Loss per Gradient Descent die Gewichte anpaßt" />
<span class="ml-caption">Abbildung 4: Schritt 1 übernimmt unverändert die lineare Formel aus Vorlesung 4; Schritt 2 übersetzt den Zahlenwert <em>z</em> über die S-förmige Sigmoid-Kurve in eine Wahrscheinlichkeit zwischen 0 und 1, aus der Schritt 3 ab der Schwelle 0,50 die Klasse bestimmt [@cox1958logistic].</span>
</div>

> **Kernprinzip:** Die Logistische Regression berechnet zuerst wie in Vorlesung 4 einen Zahlenwert $z = w^\top x + b$ und übersetzt ihn mit der S-förmigen Sigmoid-Kurve in eine Wahrscheinlichkeit zwischen 0 und 1.
<!-- notes -->
Die drei Kästen ruhig von links nach rechts erklären: 1. Links wird für jeden Patienten ein Punktwert z berechnet (positiv spricht für stationär, negativ für ambulant). 2. In der Mitte staucht die S-Kurve diesen Punktwert sanft zwischen 0 und 1, wobei z = 0 genau 50 % entspricht. 3. Rechts fällt ab 50 % die Entscheidung für Klasse 1, darunter für Klasse 0.
:::

Mit welcher Verlustfunktion lernt die Logistische Regression nun ihre Gewichte $w$ und $b$ per **Gradient Descent**? Würde man die Sigmoid-Wahrscheinlichkeit direkt in den quadratischen Fehler **MSE** aus Vorlesung 4 einsetzen, wäre die Fehlerkurve an den flachen Enden der S-Kurve fast waagerecht: Das Modell läge komplett falsch, bekäme dort aber kaum noch Steigung für die Korrektur.

Deshalb nutzt man in der Klassifikation den **Kreuzentropie-Verlust (*Binary Cross-Entropy* oder *Log-Loss*)**, der auf Claude Shannons Informationstheorie (1948) [@shannon1948entropy] zurückgeht. Für einen Datenpunkt mit wahrer Klasse $y_i \in \{0, 1\}$ und vom Modell geschätzter Wahrscheinlichkeit $\hat{p}_i$ lautet er:

$$\mathcal{L}_{\text{Log}}(y_i, \hat{p}_i) = -\Bigl[\, y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \,\Bigr]$$

Weil $y_i$ nur 1 oder 0 sein kann, bleibt für jeden Fall nur eine der beiden Hälften übrig (Abbildung 5):
- **Wahre Klasse ist 1 ($y_i = 1$):** Der Verlust lautet $-\ln(\hat{p}_i)$. Schätzt das Modell passend $\hat{p}_i = 0{,}95$, ist der Fehlerwert $-\ln(0{,}95) \approx 0{,}05$ fast null. Ist es unentschieden ($\hat{p}_i = 0{,}50$), liegt der Fehler moderat bei 0,69. Schätzt es bei einem kranken Patienten jedoch fälschlich nur **$\hat{p}_i = 0{,}08$ (8 % Risiko für Klasse 1)**, steigt der Strafwert steil auf $-\ln(0{,}08) \approx 2{,}53$ (und nahe $\hat{p}_i \to 0$ gegen unendlich).
- **Wahre Klasse ist 0 ($y_i = 0$):** Der Verlust lautet $-\ln(1 - \hat{p}_i)$ und bestraft umgekehrt einen Fehlalarm mit fälschlich hoher Wahrscheinlichkeit nahe 1,0 besonders stark.

Über alle Trainingspunkte gemittelt bildet der Log-Loss wieder ein **einziges glattes Fehlertal ohne Nebenmulden**, in dem Gradient Descent zuverlässig die optimalen Gewichte findet [@james2023islp].

:::slides-and-book{minutes="2.5" subtitle="Verlustfunktion der Klassifikation" title="Wie der Log-Loss falsche Wahrscheinlichkeiten bestraft"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-logloss-kurve.png" class="ml-book-tall" alt="Fehlerkurve der Kreuzentropie (Log-Loss) für einen wahren Krankheitsfall y = 1 über der geschätzten Wahrscheinlichkeit p von 0 bis 1 mit drei markierten Beispielpunkten: Punkt 1 weit daneben bei p = 0,08 mit sehr hohem Fehler 2,53; Punkt 2 unsicher 50:50 bei p = 0,50 mit mittlerem Fehler 0,69; Punkt 3 fast richtig bei p = 0,95 mit Fehler fast null bei 0,05" style="max-height:248px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 5:</strong> Kreuzentropie (Log-Loss) für einen echten Fall der Klasse 1 (<em>krank</em>) [@shannon1948entropy].</span>
</div>
<div class="ml-card">
<strong>Beispiel: Patient gehört in Wahrheit zu Klasse 1</strong>
<ol>
<li><strong>Weit daneben (p = 0,08, rot):</strong> Nur 8 % geschätzt trotz Krankheit → <strong>hoher Strafwert (2,53)</strong>!</li>
<li><strong>Unsicher (p = 0,50, gelb):</strong> Modell schätzt 50 : 50 → <strong>mittlerer Fehler (0,69)</strong>.</li>
<li><strong>Fast richtig (p = 0,95, grün):</strong> Modell schätzt 95 % → <strong>Fehler fast null (0,05)</strong>.</li>
</ol>
</div>
</div>

> Je weiter die geschätzte Wahrscheinlichkeit von der wahren Klasse abweicht, desto steiler wächst der **Log-Loss** und zwingt Gradient Descent zu einer kräftigen Gewichtskorrektur.
<!-- notes -->
Die drei Punkte auf der grünen Kurve von rechts nach links durchgehen: Der Patient gehört in Wahrheit ins Krankenhaus (Klasse 1). Schätzt das Modell 95 %, ist der Fehler fast 0. Sagt es vorsichtig 50:50, ist der Fehler 0,69. Sagt es aber fälschlich nur 8 % voraus, schießt der Fehler steil nach oben auf 2,53!
:::

Auf standardisierten Merkmalen zeigt das Vorzeichen jedes Gewichts $w_j$ direkt die Wirkrichtung an ($w_j > 0$ erhöht, $w_j < 0$ senkt die Wahrscheinlichkeit für Klasse 1). Zugleich stößt die gerade Trennlinie $w^\top x + b = 0$ bei **beidseitigen Gefahrenschwellen** an eine strukturelle Grenze: Bei der Körpertemperatur (34 °C Unterkühlung = Notfall, 36,8 °C = gesund, 40,5 °C hohes Fieber = Notfall) oder bei **Thrombozyten** im Blut (Normalbereich ca. 150–400 Tsd./µl; sowohl stark erniedrigte als auch stark erhöhte Werte sind Warnsignale) liegt „gesund“ in der Mitte; eine einzelne Gerade kann niemals gleichzeitig beide Ränder als Klasse 1 abtrennen.

:::slides-and-book{minutes="2.5" subtitle="Einordnung · Logistische Regression" title="Stärken und Schwächen der Logistischen Regression"}
<div class="ml-cols">
<div class="ml-card">
<strong>Stärken der Logistischen Regression [@cox1958logistic]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Schnelle Referenz:</strong> Trainiert in Millisekunden und findet garantiert das eindeutige Fehlerminimum.</li>
<li class="ml-pm-plus"><strong>Realistische Wahrscheinlichkeiten (Kalibrierung):</strong> Ein Wert p = 0,80 aus <code>predict_proba()</code> entspricht rund 80 % tatsächlicher Häufigkeit von Klasse 1.</li>
<li class="ml-pm-plus"><strong>Ablesbare Wirkrichtung:</strong> Auf skalierten Spalten erhöht w<sub>j</sub> &gt; 0 die Wahrscheinlichkeit für Klasse 1, w<sub>j</sub> &lt; 0 senkt sie.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen der Logistischen Regression</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Beidseitige Risikoschwellen:</strong> Bei Körpertemperatur oder Blutplättchen sind <em>zu niedrige</em> <strong>und</strong> <em>zu hohe</em> Werte kritisch; eine Gerade trennt aber nur eine Seite ab.</li>
<li class="ml-pm-minus"><strong>Kombinierte Bedingungen:</strong> Zusammenhänge wie <em>„nur kritisch, wenn Fieber hoch UND Leukozyten niedrig“</em> erkennt sie nicht automatisch.</li>
<li class="ml-pm-minus"><strong>Skalierungspflicht:</strong> Verlangt <code>StandardScaler</code> in einer <code>Pipeline</code> für stabile Optimierung und Regularisierung.</li>
</ul>
</div>
</div>

> **Praxisregel:** Nutzen Sie die **Logistische Regression** (mit `StandardScaler`) in jedem Klassifikationsprojekt als **schnelles, transparentes erstes Vergleichsmodell** direkt nach der Mehrheits-Baseline!
<!-- notes -->
Das Temperatur- und Blutplättchen-Beispiel macht sofort klar, warum wir gleich nicht-lineare Klassifikatoren und Entscheidungsbäume brauchen: Überall dort, wo „gesund“ oder „optimal“ ein Korridor in der Mitte ist, stößt eine einzelne Gerade an ihre geometrische Grenze.
:::

### 2. Naive Bayes (`GaussianNB` und `MultinomialNB`)

Statt eine geometrische Trennlinie durch den Raum zu legen, betrachtet **Naive Bayes** (früh für die automatische Dokumentklassifikation eingesetzt von **M. E. Maron, 1961** [@maron1961indexing]; systematisch analysiert von **David J. Hand und Keming Yu, 2001** [@hand2001naivebayes]) die Trainingsdaten **für jede Klasse getrennt Spalte für Spalte** und wendet darauf den **Satz von Bayes** an *(den wir in [Vorlesung 06](/06-modell-evaluation/) ausführlich herleiten)*:

- *Wie funktioniert das konkret?* Das Modell prüft für jede einzelne Spalte: *„Wie wahrscheinlich ist dieser Meßwert bei einem stationären Patienten, und wie wahrscheinlich ist er bei einem ambulanten Patienten?“* Bei **stetigen Zahlenwerten** (wie Blutwerten oder Alter) schätzt **`GaussianNB`** dafür pro Spalte und Klasse Mittelwert und Streuung einer Gaußschen Glockenkurve. Bei **Textdokumenten** (wie E-Mails im Spam-Filter) zählt **`MultinomialNB`** stattdessen, wie häufig bestimmte Wörter (*„Gewinn“*, *„Passwort“*, *„Vorlesung“*) in Spam-Mails gegenüber normalen Mails vorkommen.
- *Warum heißt das Verfahren „naiv“?* Um aus allen Einzelspalten ein Gesamturteil zu berechnen, multipliziert der Algorithmus die Einzelhinweise aller Spalten miteinander. Er tut rechnerisch also so, **als wären sämtliche Spalten bedingt unabhängig voneinander**. Bei Wortzählungen im Spam-Filter funktioniert diese Vereinfachung erstaunlich gut und sehr schnell; enthalten Daten jedoch **mehrere eng zusammenhängende Spalten** (wie *Hämatokrit*, *Hämoglobin* und *Erythrozyten* im Blutbild), zählt Naive Bayes denselben biologischen Hinweis mehrfach und liefert verzerrte Wahrscheinlichkeiten.

<div class="ml-cols">
<div class="ml-card">
<strong>Stärken von Naive Bayes [@maron1961indexing; @hand2001naivebayes]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Sehr schnell &amp; genügsam:</strong> Benötigt kaum Rechenzeit, keine Skalierung und funktioniert schon auf sehr kleinen Trainingsmengen.</li>
<li class="ml-pm-plus"><strong>Stark bei hochdimensionalen Textdaten:</strong> Klassischer, robuster Schnellstart für Spam-Filter und Dokumentklassifikation (<code>MultinomialNB</code>).</li>
<li class="ml-pm-plus"><strong>Kaum Hyperparameter:</strong> Läuft ohne aufwendiges Tuning sofort als transparente probabilistische Referenz.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen von Naive Bayes</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Unabhängigkeitsannahme verletzt:</strong> Stark korrelierte Spalten (wie die 6 Werte des roten Blutbilds) werden mehrfach gezählt und senken die Genauigkeit.</li>
<li class="ml-pm-minus"><strong>Schlechte Wahrscheinlichkeitskalibrierung:</strong> Durch das Multiplizieren vieler Faktoren schießen die geschätzten Wahrscheinlichkeiten oft zu nah an 0 oder 1.</li>
<li class="ml-pm-minus"><strong>Feste Verteilungsform:</strong> <code>GaussianNB</code> unterstellt pro Spalte eine symmetrische Glockenkurve und paßt bei stark schiefen oder multimodalen Spalten schlechter.</li>
</ul>
</div>
</div>

### 3. k-Nächste-Nachbarn-Klassifikator (*k-Nearest Neighbors*, k-NN)

Der **k-Nächste-Nachbarn-Klassifikator**, begründet von **Evelyn Fix und Joseph L. Hodges (1951)** [@fix1951discriminatory] sowie theoretisch fundiert von **Thomas M. Cover und Peter E. Hart (1967)** [@cover1967knn], funktioniert analog zur k-NN-Regression aus Vorlesung 4: Das Modell lernt keine globale Formel, sondern speichert alle gelabelten Trainingspunkte. Für einen neuen Patienten mißt es im **standardisierten** Merkmalsraum den Abstand zu allen Trainingsfällen, greift die $k$ ähnlichsten Nachbarn heraus (z. B. $k = 7$) und läßt diese per **Mehrheitswahl** abstimmen (5 stationär, 2 ambulant $\Rightarrow \hat{p} = 5/7 \approx 0{,}71$). Kleines $k$ (etwa $k = 1$) reagiert überempfindlich auf Rauschpunkte (*Overfitting*), sehr großes $k$ verwischt feine Gruppen (*Underfitting*).

<div class="ml-cols">
<div class="ml-card">
<strong>Stärken von k-NN [@fix1951discriminatory; @cover1967knn]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Intuitiv &amp; lokal flexibel:</strong> Keine feste Annahme über die Form der Trennlinie; paßt sich gekrümmten oder mehrteiligen Punktwolken unmittelbar an.</li>
<li class="ml-pm-plus"><strong>Kein iteratives Training:</strong> Neue Trainingsfälle lassen sich ohne kompletten Neudurchlauf direkt in die Datenbank aufnehmen.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen von k-NN</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Skalierungspflicht &amp; Fluch der Dimensionalität:</strong> Zwingend auf <code>StandardScaler</code> angewiesen; viele irrelevante Zusatzspalten verwässern die Abstände.</li>
<li class="ml-pm-minus"><strong>Langsame Vorhersage bei großen Tabellen:</strong> Muß für jede neue Anfrage Abstände zu allen Trainingszeilen berechnen und speichert den gesamten Datensatz.</li>
</ul>
</div>
</div>

### 4. Support Vector Machine (*Stützvektormaschine*, SVM)

Die **Support Vector Machine** beruht auf drei historischen Meilensteinen: dem Prinzip der Trennebene mit maximalem Sicherheitsabstand von **Vladimir N. Vapnik und Alexey Ya. Chervonenkis (1974)** [@vapnik1974pattern], der Einführung nicht-linearer Grenzen über den **Kernel-Trick** durch **Bernhard E. Boser, Isabelle M. Guyon und Vladimir N. Vapnik (1992)** [@boser1992optimalmargin] sowie der fehlertoleranten *Soft-Margin*-Standardform von **Corinna Cortes und Vladimir Vapnik (1995)** [@cortes1995svm].

Stellen Sie sich vor, Sie sollen auf einem Blatt Papier eine Gerade zwischen blauen und orangen Punkten ziehen, und es gibt viele mögliche Linien, die beide Gruppen trennen. Welche ist die sicherste? Die SVM legt bildlich gesprochen eine **möglichst breite freie Straße** zwischen beide Punktwolken. Die **Mittellinie dieser Straße** ist die Entscheidungsgrenze, die Straßenbreite heißt **Sicherheitsabstand (*Margin*)**, und die wenigen grenznahen Punkte beider Klassen, die direkt am linken und rechten „Bordstein“ stehen und die Lage der Straße festlegen, heißen **Stützvektoren (*Support Vectors*)**. Lassen sich die Gruppen (wie die Halbmonde weiter unten) nicht durch eine gerade Straße trennen, rechnet der **Kernel-Trick** (meist `kernel="rbf"`) die Abstände implizit in einen höherdimensionalen Raum um, so daß im ursprünglichen Diagramm eine glatte, geschwungene Trennlinie mit maximalem Sicherheitsabstand entsteht.

<div class="ml-cols">
<div class="ml-card">
<strong>Stärken der Support Vector Machine [@boser1992optimalmargin; @cortes1995svm]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Präzise, glatte Entscheidungsgrenzen:</strong> Auf sauber skalierten kleinen bis mittelgroßen Datensätzen (bis ca. 20.000–50.000 Zeilen) sehr trennscharf.</li>
<li class="ml-pm-plus"><strong>Hohe Generalisierungsstabilität:</strong> Die Maximierung des Sicherheitsabstands schützt besonders bei vielen Merkmalen effektiv vor Overfitting.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen der Support Vector Machine</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Skalierung &amp; Tuning Pflicht:</strong> Verlangt zwingend <code>StandardScaler</code> sowie sorgfältige Wahl von <code>C</code> (Fehlertoleranz) und <code>gamma</code> (Krümmung).</li>
<li class="ml-pm-minus"><strong>Rechenaufwand &amp; Lesbarkeit:</strong> Skaliert quadratisch bis kubisch mit der Zeilenzahl (langsam ab &gt; 50.000 Zeilen) und liefert keine direkt kalibrierten Wahrscheinlichkeiten ohne Zusatzschritt.</li>
</ul>
</div>
</div>

:::slides-only{minutes="3" subtitle="Klassifikations-Kompaß"}
### Drei klassische Verfahren im Vergleich: Naive Bayes, k-NN & SVM
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.55rem;">
<div class="ml-card">
<strong>2. Naive Bayes [@maron1961indexing; @hand2001naivebayes]</strong><br />
<em>Wertet jede Spalte einzeln per Satz von Bayes aus (Glockenkurve oder Wortzählung).</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Sehr schnell, keine Skalierung, stark bei wenig Daten &amp; Text/Spam.</li>
<li class="ml-pm-minus">Rechnet Spalten als unabhängig → zählt korrelierte Blutwerte doppelt!</li>
</ul>
</div>
<div class="ml-card">
<strong>3. k-NN-Klassifikator [@fix1951discriminatory; @cover1967knn]</strong><br />
<em>Mehrheitsabstimmung der k ähnlichsten Trainingspunkte.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Ohne feste Kurvenform, paßt sich lokalen Gruppen flexibel an.</li>
<li class="ml-pm-minus">Skalierungspflicht; langsam bei vielen Zeilen &amp; empfindlich bei vielen Spalten.</li>
</ul>
</div>
<div class="ml-card">
<strong>4. SVM (RBF-Kernel) [@boser1992optimalmargin; @cortes1995svm]</strong><br />
<em>Legt die „breiteste freie Straße“ (Margin) mit Kernel-Trick zwischen beide Klassen.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Sehr präzise, glatte Kurvengrenzen bei mittleren Datenmengen.</li>
<li class="ml-pm-minus">Skalierung + Tuning (<code>C</code>, <code>gamma</code>) Pflicht; langsam ab &gt; 50.000 Zeilen.</li>
</ul>
</div>
</div>

> **Zwischenbilanz:** Auf gemischten Tabellen (Zahlen + Kategorien + Ausreißer + unwichtige Spalten) verlangen diese Verfahren sorgfältige Vorarbeit; genau dort spielen nun **Entscheidungsbäume & Ensembles** ihre Stärken aus!
<!-- notes -->
Die drei Bilder im Kopf verankern: Naive Bayes = jede Spalte einzeln wie beim Spam-Wörterzählen; k-NN = Befragung der 7 nächsten Nachbarn; SVM = die breiteste Straße zwischen beide Gruppen legen (mit Kernel-Trick nach Boser, Guyon & Vapnik 1992 und Soft Margin nach Cortes & Vapnik 1995)!
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung II: Bäume & Ensembles
## Vom einzelnen Entscheidungsbaum zu Random Forest & Gradient Boosting
:::

### 5. Entscheidungsbäume (CART): Wenn-Dann-Fragen, Reinheit und Overfitting

Wie gelingt es einem Algorithmus, ganz ohne Skalierung sowohl beidseitige Blutwert-Schwellen als auch kombinierte Bedingungen wie *„Kein Eigenheim UND Einkommen > 5.000 €“* selbständig zu entdecken? Das **CART-Verfahren (*Classification and Regression Trees*)**, 1984 von **Leo Breiman, Jerome Friedman, Richard Olshen und Charles Stone** vorgestellt [@breiman1984cart] (parallel zu **J. Ross Quinlans ID3-Verfahren** von 1986 [@quinlan1986id3]), baut von oben nach unten einen Baum aus einfachen *Ja/Nein*-Fragen auf (Abbildung 6):
1. **Wurzelknoten (*Root Node*):** Ganz oben starten alle Trainingsfälle gemeinsam in einer gemischten Ausgangsgruppe.
2. **Innere Entscheidungsknoten (*Splits*):** Auf jeder Stufe prüft der Computer jede Spalte und jeden möglichen Schwellenwert (z. B. *Alter > 50 Jahre?*) und teilt die Gruppe in einen linken (*Ja*) und einen rechten (*Nein*) Teilast auf.
3. **Blattknoten (*Leaf Nodes*):** Wo die Aufteilung endet, gibt das Endblatt den Klassenanteil der dort gelandeten Trainingsfälle als Wahrscheinlichkeit sowie die häufigere Klasse als Entscheidung aus.

:::slides-and-book{minutes="2.5" subtitle="Baum-Grundprinzip" title="Entscheidungsbaum auf einen Blick: Schrittweise Aufteilung durch Ja/Nein-Fragen"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/05-entscheidungsbaum-kredit.drawio.svg" alt="Vektordiagramm eines Entscheidungsbaums zur Kreditvergabe: Wurzelknoten fragt Alter über 50 Jahre; bei Ja folgt Hochschulabschluß (Ja führt zu Kredit Ja, Nein zu Kein Kredit); bei Nein folgt Eigenheim vorhanden (Ja führt direkt zu Kredit Ja, Nein prüft Einkommen über 5.000 Euro im Monat mit Kredit Ja bei Ja und Kein Kredit bei Nein)" />
<span class="ml-caption">Abbildung 6: Beispiel eines Entscheidungsbaums zur Kreditvergabe, eigene Darstellung nach S. Gröner &amp; S. Heinecke [@groener2019kollege].</span>
</div>

> Ein Entscheidungsbaum teilt Daten schrittweise durch einfache Wenn-Dann-Fragen in möglichst einheitliche Gruppen auf und entdeckt mehrstufige Kombinationen selbständig.
<!-- notes -->
Am Beispielbaum zeigen: Rechts führt „Alter ≤ 50 → Eigenheim: Nein → Einkommen > 5.000 €: Ja“ zu „Kredit: Ja“. Der Baum entdeckt solche mehrstufigen Kombinationen vollautomatisch aus den Trainingsdaten, ganz ohne Skalierung!
:::

:::slides-and-book{minutes="2" subtitle="Einordnung · Entscheidungsbaum" title="Stärken und Schwächen eines einzelnen Entscheidungsbaums"}
<div class="ml-cols">
<div class="ml-card">
<strong>Stärken eines Entscheidungsbaums [@breiman1984cart]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Leicht nachvollziehbar:</strong> Jeder Pfad von oben nach unten ist eine klare <em>Wenn-Dann</em>-Regel, die Fachleute direkt prüfen können.</li>
<li class="ml-pm-plus"><strong>Keine Skalierung nötig:</strong> Ob Einkommen in Euro oder Tausend Euro steht, ändert keine einzige Schwellenfrage.</li>
<li class="ml-pm-plus"><strong>Kombinationen &amp; Schwellen automatisch:</strong> Untere Fragen gelten gezielt im Kontext der oberen Fragen und erfassen auch beidseitige Risikoschwellen.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen eines einzelnen Baums</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Instabil (hohe Varianz):</strong> Schon kleine Änderungen in den Trainingsdaten können die oberste Wurzelfrage und damit den ganzen Baum kippen.</li>
<li class="ml-pm-minus"><strong>Starkes Overfitting ohne Stoppregel:</strong> Ohne Tiefenbegrenzung (<code>max_depth</code>) lernt der Baum einzelne Zufallsfälle auswendig.</li>
<li class="ml-pm-minus"><strong>Achsenparallele Treppenstufen:</strong> Glatte schräge Trennlinien müssen durch viele rechteckige Stufen angenähert werden.</li>
</ul>
</div>
</div>

> **Einordnung:** Ein flacher Entscheidungsbaum (`max_depth=3..5`) ist hervorragend lesbar, aber für höchste Vorhersagegüte zu instabil; genau dieses Problem lösen gleich die **Baum-Ensembles**.
<!-- notes -->
Die beiden Seiten klar trennen: Links die Gründe, warum Fachabteilungen flache Bäume lieben (Regelwerk auf einer Seite, keine Skalierung). Rechts die beiden großen Grenzen eines einzelnen Baums (Instabilität und Overfitting), die direkt zu Gini-Kriterium, Tiefenbegrenzung und Ensembles führen.
:::

Nach welchem mathematischen Maßstab entscheidet der Computer aber, welche Frage an einem Knoten „die beste“ ist? Das Ziel jeder Frage ist es, eine gemischte Gruppe in zwei Untergruppen zu teilen, die in sich jeweils möglichst **einheitlich („rein“)** sind, also überwiegend nur noch *eine* Klasse enthalten. Dafür mißt der Algorithmus die **Unreinheit (*Impurity*)** eines Knotens mit einer von zwei eng verwandten Kennzahlen (Abbildung 7):

1. **Gini-Unreinheit (*Gini Impurity*, Standard in `scikit-learn` / CART [@breiman1984cart]):**
   Stellen Sie sich einen Baumknoten als Schachtel mit **10 Patientenakten** vor. Sie ziehen blind eine Akte heraus und raten deren Klasse zufällig nach dem Mischungsverhältnis in dieser Schachtel. Wie oft liegen Sie dabei im Schnitt falsch?
   - Liegen **10 stationäre und 0 ambulante** Akten in der Schachtel (100 % eine Klasse, Anteile $p_1 = 1{,}0$ und $p_0 = 0{,}0$), raten Sie immer stationär und liegen **nie falsch**: Die **Gini-Unreinheit ist 0,00 (perfekt rein)**.
   - Liegen **5 stationäre und 5 ambulante** Akten bunt gemischt in der Schachtel (50 : 50, Anteile $p_1 = 0{,}5$ und $p_0 = 0{,}5$), liegen Sie in der **Hälfte aller Fälle falsch**: Die **Gini-Unreinheit erreicht ihren Höchstwert 0,50 (maximale Durchmischung)**.
   - Allgemein berechnet die Formel für $K$ Klassen mit den Anteilen $p_1, \dots, p_K$ genau diese Fehlgriff-Wahrscheinlichkeit:
     $$G = 1 - \sum_{k=1}^{K} p_k^2 \quad \text{(bei 2 Klassen mit } p = p_1\text{: } G(p) = 1 - p^2 - (1-p)^2 = 2p(1 - p)\text{)}$$
     Setzen wir unsere Beispiele ein, folgt sofort $G(1{,}0) = 2 \cdot 1 \cdot 0 = 0{,}00$ und $G(0{,}5) = 2 \cdot 0{,}5 \cdot 0{,}5 = 0{,}50$.

2. **Entropie und Informationsgewinn (*Entropy & Information Gain*, genutzt in ID3/C4.5 [@quinlan1986id3; @shannon1948entropy]):**
   Die **Entropie** mißt nach Claude Shannon den **Grad der Ungewißheit (oder Überraschung)** in einem Knoten: Besteht ein Knoten zu 100 % aus einer einzigen Klasse, herrscht null Ungewißheit (**Entropie $H = 0$**); stehen die Klassen 50 : 50, ist der Ausgang offen und die Ungewißheit am größten (**Entropie $H = 1{,}0$** bei zwei Klassen):
   $$H = -\sum_{k=1}^{K} p_k \log_2(p_k)$$
   Der **Informationsgewinn (*Information Gain*)** einer Frage ist die Differenz: *Ungewißheit vor der Frage minus gewichtete Ungewißheit nach der Frage*, also um wie viel klarer die Einteilung durch diese Frage geworden ist. In der Praxis liefern Gini-Unreinheit und Entropie in über 95 % aller Fälle nahezu dieselben Baumstrukturen [@james2023islp].

Warum mittelt der Baum die beiden neuen Teilgruppen nach einer Frage nicht ungewichtete 50 : 50, sondern berechnet ihre **nach Gruppengröße gewichtete durchschnittliche Unreinheit**? Ein kurzes Zahlenbeispiel zeigt den Grund: Angenommen, Sie haben 100 gemischte Patienten (50 stationär, 50 ambulant, $G_{\text{vorher}} = 0{,}50$). Eine spitzfindige Frage wie *Alter > 97 Jahre?* trennt links **2 Patienten** ab, die beide stationär sind ($G_{\text{links}} = 0{,}00$, perfekt rein), läßt aber rechts **98 Patienten** fast unverändert bunt gemischt zurück ($G_{\text{rechts}} \approx 0{,}50$). Ohne Gewichtung sähe $(0{,}00 + 0{,}50) / 2 = 0{,}25$ nach einem großen Fortschritt aus, obwohl für 98 von 100 Menschen gar nichts geklärt wurde. Gewichtet man dagegen fair mit den Gruppenanteilen $\frac{2}{100} \cdot 0{,}00 + \frac{98}{100} \cdot 0{,}50 = 0{,}49$, erkennt der Computer sofort, daß diese Frage insgesamt kaum hilft, und wählt stattdessen eine Frage, die **große und zugleich deutlich reinere Teilgruppen** schafft.

:::slides-and-book{minutes="2.5" subtitle="Auswahlkriterium im Baum" title="Wie wählt ein Entscheidungsbaum die beste Frage aus? (Reinheit / Gini)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-baum-gini-reinheit.png" class="ml-book-tall" alt="Bogenkurve der Gini-Unreinheit G(p) = 2p(1-p) und halbierten Entropie H(p)/2 über dem Klassenanteil p von 0 % bis 100 % mit drei visuellen Punkte-Gruppen: links bei 0 % sechs blaue Punkte mit Gini = 0,00 (rein), oben in der Mitte bei 50:50 drei blaue und drei orange Punkte mit größter Unordnung Gini = 0,50, rechts bei 100 % sechs orange Punkte mit Gini = 0,00 (rein)" style="max-height:248px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 7:</strong> Unreinheit eines Baumknotens von 0 % bis 100 % [@breiman1984cart; @quinlan1986id3].</span>
</div>
<div class="ml-card">
<strong>Prinzip der besten Ja/Nein-Frage</strong>
<ul>
<li><strong>Ziel:</strong> Jede Frage soll eine gemischte Gruppe in zwei möglichst <strong>einheitliche („reine“) Teilgruppen</strong> spalten.</li>
<li><strong>Gini = 0,00 (links &amp; rechts):</strong> Nur eine einzige Klasse in der Gruppe → perfekt einheitlich.</li>
<li><strong>Gini = 0,50 (Mitte, 50 : 50):</strong> Größte Durchmischung → der Baum wählt die Frage, die den gewichteten Gini-Wert am stärksten Richtung 0 senkt!</li>
</ul>
</div>
</div>

> Ein Entscheidungsbaum probiert an jedem Knoten alle möglichen Schwellenfragen durch und wählt diejenige, nach der die beiden Teilgruppen am wenigsten gemischt sind (**Gini möglichst nahe 0**).
<!-- notes -->
Die drei Punkte-Boxen in der Grafik zeigen: Oben bei 50:50 liegen blaue und orange Fälle bunt gemischt (Gini = 0,50, maximale Unordnung). Der Baum sucht nun genau diejenige Frage (z. B. Thrombozyten < 140?), die die Daten möglichst weit nach links unten (fast nur blau, Gini nahe 0) und rechts unten (fast nur orange, Gini nahe 0) auseinandersortiert!
:::

:::vertiefung{title="Vertiefung 1: Gini-Unreinheit & Informationsgewinn konkret an 10 Patienten nachgerechnet"}
Rechnen wir einen kompletten Baum-Split an **$n = 10$ Patienten** von Hand durch, davon **6 ambulant (0)** und **4 stationär (1)**, also $p_0 = 0{,}6$ und $p_1 = 0{,}4$:

- **Ausgangs-Unreinheit im Elternknoten:**
  $$G_{\text{Eltern}} = 1 - (0{,}6^2 + 0{,}4^2) = 1 - (0{,}36 + 0{,}16) = \mathbf{0{,}480}$$
  $$H_{\text{Eltern}} = -\bigl(0{,}6 \log_2 0{,}6 + 0{,}4 \log_2 0{,}4\bigr) \approx \mathbf{0{,}971}$$

Der Computer vergleicht zwei mögliche Trennfragen:
1. **Frage A (*Thrombozyten < 140?*):** Links (*Ja*, $n_L = 4$) landen **3 stationäre** und **1 ambulanter** Fall ($p_1 = 0{,}75 \Rightarrow G_L = 1 - (0{,}75^2 + 0{,}25^2) = 0{,}375$). Rechts (*Nein*, $n_R = 6$) landen **1 stationärer** und **5 ambulante** Fälle ($p_1 = 1/6 \Rightarrow G_R = 1 - ((1/6)^2 + (5/6)^2) \approx 0{,}278$).
   - Gewichtete Unreinheit nach Frage A: $G_{\text{nach A}} = \frac{4}{10} \cdot 0{,}375 + \frac{6}{10} \cdot 0{,}278 = 0{,}150 + 0{,}167 = \mathbf{0{,}317}$.
   - **Reinheitsgewinn durch Frage A:** $\Delta G_A = 0{,}480 - 0{,}317 = \mathbf{+0{,}163}$ (Informationsgewinn $\Delta H_A \approx +0{,}256$).
2. **Frage B (*Geschlecht = weiblich?*):** Links ($n_L = 5$) wie rechts ($n_R = 5$) landen je 2 stationäre und 3 ambulante Fälle ($G_L = G_R = 0{,}480$).
   - Gewichtete Unreinheit nach Frage B: $G_{\text{nach B}} = 0{,}480 \Rightarrow \Delta G_B = \mathbf{0{,}000}$ (keinerlei Verbesserung).

Der Algorithmus wählt eindeutig **Frage A**. *(Die Rechenregeln für Logarithmen und Wahrscheinlichkeiten finden Sie bei Bedarf in [Anhang B](/anhang-b-mathematik/).)*
:::

Was passiert jedoch, wenn man einen einzelnen Baum ohne Stoppregel immer weiter teilen läßt (`max_depth=None`)? Abbildung 8 zeigt das Ergebnis auf unserem **Krankenhaus-Datensatz**: Mit jeder zusätzlichen Frageschicht schnürt der Baum kleinere Sonderblätter für einzelne Trainingspersonen, bis seine Trainings-Genauigkeit bei Tiefe 20 auf **100,0 %** steigt, während die Test-Genauigkeit auf neuen Patienten ab **Tiefe 5 (73,9 %)** kontinuierlich bis auf **66,1 %** fällt. Ein einzelner Entscheidungsbaum braucht daher immer eine **Begrenzung der Komplexität**, vor allem über die maximale Fragetiefe `max_depth` oder eine Mindestgröße je Blatt `min_samples_leaf`.

:::slides-and-book{minutes="2.5" subtitle="Grenze des Einzelbaums" title="Warum zu viele Fragen einem einzelnen Baum schaden (Overfitting)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-baum-tiefe-overfitting.png" class="ml-book-tall" alt="Verlauf von Trainings- und Test-Genauigkeit eines einzelnen Entscheidungsbaums über die Fragetiefe max_depth von 1 bis 20 mit drei Zonen: Zu flach (1 bis 2), Gute Balance mit bestem Testergebnis bei 5 Fragen hintereinander (73,9 %), und Zu tief (ab 7 Fragen) mit Auswendiglernen, wo die rote Trainingskurve bei Tiefe 20 auf 100,0 % steigt und die blaue Testkurve auf 66,1 % sinkt" style="max-height:248px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 8:</strong> Trainings- vs. Test-Genauigkeit eines einzelnen Baums über <code>max_depth</code> [@sadikin2020ehr].</span>
</div>
<div class="ml-card">
<strong>Drei Zonen der Baumtiefe (<code>max_depth</code>)</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Zu flach (1–2 Fragen):</strong> Zu grobe Einteilung, wichtige Muster fehlen (<em>Underfitting</em>).</li>
<li class="ml-pm-plus"><strong>Gute Balance (~5 Fragen):</strong> Bestes Ergebnis auf neuen Fällen (<strong>73,9 % Test-Genauigkeit</strong>).</li>
<li class="ml-pm-minus"><strong>Zu tief (&gt; 6 Fragen):</strong> Blätter enthalten Einzelpersonen → <strong>100,0 % Train</strong> (ab Tiefe 20), aber Absturz auf <strong>66,1 % Test</strong>!</li>
</ul>
</div>
</div>

> Ein einzelner Entscheidungsbaum muß in seiner Fragetiefe begrenzt werden (`max_depth`), sonst lernt er Zufälle auswendig; noch besser kombiniert man viele Bäume zum **Ensemble**!
<!-- notes -->
Die Schere im Plot wirkt sofort selbsterklärend: Bis zu 5 Fragen lernen beide Kurven gemeinsam echte Muster. Ab Frage 6 klettert nur noch die rote Trainingskurve bis auf 100,0 %, während die blaue Testkurve auf neuen Patienten wieder nach unten kippt. Und genau diese Schwäche eines einzelnen Baums motiviert jetzt im nächsten Abschnitt das Ensemble-Lernen!
:::

### Ensemble Learning: Kombinieren vieler Bäume (Bagging und Boosting)

Ein einzelner Entscheidungsbaum steckt in einer Zwickmühle: Begrenzen wir ihn auf sehr wenige Fragen (`max_depth=2`), bleibt er stabil, übersieht aber feinere Zusammenhänge (**Underfitting**); lassen wir ihn tief wachsen, reagiert er stark empfindlich auf zufällige Ausreißer im Trainingsdatensatz (**hohe Varianz / Overfitting**).

Das **Ensemble-Lernen (*Ensemble Learning*)** löst diesen Zielkonflikt, indem es nicht *einen* Baum allein entscheiden läßt, sondern **viele Bäume rechnerisch kombiniert**. Dafür gibt es zwei grundverschiedene Baupläne (Abbildung 9): **Bagging (parallel)** und **Boosting (sequentiell)**.

:::slides-and-book{minutes="3" subtitle="Zwei Ensemble-Strategien" title="Ensemble Learning: Bagging (parallel) vs. Boosting (sequentiell)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/05-bagging-vs-boosting.drawio.svg" alt="Zweigeteiltes Architekturdiagramm: Links zeigt Bagging (Random Forest), wie aus den Trainingsdaten parallel viele unabhängige tiefe Bäume auf Zufallsstichproben mit Zufalls-Spalten trainiert werden und per gleichgewichteter Mehrheitsabstimmung ein gemeinsames Urteil bilden, was Zufallsschwankungen verringert; rechts zeigt Boosting (Gradient Boosting / XGBoost), wie flache Bäume nacheinander trainiert werden, wobei Baum 2 gezielt den Fehler r1 von Baum 1 lernt und alle Korrekturen gedämpft mit Lernrate eta aufaddiert werden" />
<span class="ml-caption">Abbildung 9: Die beiden zentralen Ensemble-Strategien im Vergleich: <strong>Bagging</strong> trainiert unabhängige Bäume parallel und mittelt ihre Vorhersagen [@breiman1996bagging; @breiman2001randomforest]; <strong>Boosting</strong> baut flache Korrekturbäume Schritt für Schritt hintereinander auf [@friedman2001gbm; @chen2016xgboost].</span>
</div>

> **Grundunterschied:** **Bagging (Random Forest)** trainiert viele Bäume unabhängig parallel und mittelt ihre Vorhersagen gleichgewichtet (verringert Zufallsschwankungen). **Boosting** trainiert flache Bäume nacheinander, wobei jeder neue Baum gezielt die Fehler der bisherigen Bäume korrigiert.
<!-- notes -->
Die beiden Seiten klar gegenüberstellen: Links arbeiten 200 Bäume unabhängig nebeneinander (läßt sich auf vielen Prozessorkernen gleichzeitig berechnen) und jede Stimme zählt gleich viel. Rechts baut Baum 2 direkt auf den Fehlern von Baum 1 auf; deshalb müssen die Bäume beim Boosting zwingend nacheinander trainiert werden!
:::

#### 6. Random Forest (Bagging)

Damit eine Abstimmung über 200 Entscheidungsbäume einen Mehrwert bringt, dürfen die 200 Bäume **nicht alle identisch aussehen** (denn 200 Kopien desselben Baums machen 200 Mal denselben Fehler). **Leo Breiman** kombinierte deshalb zwei gezielte Zufallsmechanismen zum **Random Forest (*Zufallswald*)** [@breiman1996bagging; @breiman2001randomforest] (Abbildung 9 links und Abbildung 10):
1. **Zufällige Datenzeilen pro Baum (*Bootstrap-Stichprobe / Bagging*, 1996):** Hat die Trainingstabelle $n$ Zeilen, zieht jeder Baum vor seinem Training $n$ Zeilen **zufällig mit Zurücklegen**. Dadurch erhält jeder Baum eine etwas andere Trainingsmischung (rund 63,2 % der Originalzeilen, manche doppelt).
2. **Zufällige Merkmalsspalten pro Knoten (*Feature Subsampling*, 2001):** Würde man nur die Zeilen variieren, gäbe es ein Problem: Existiert eine besonders starke Spalte (wie die *Thrombozyten* in unserer Klinik-Tabelle), würde trotzdem fast jeder Baum ganz oben zuerst nach den Thrombozyten fragen, und alle Bäume würden sich stark ähneln. Deshalb bekommt ein Random Forest **an jedem einzelnen Knoten nur eine kleine, neu ausgeloste Teilmenge von $m \approx \sqrt{p}$ Spalten zur Auswahl** (bei $p = 10$ Spalten also nur 3 zufällige Spalten pro Frage). Fehlt darunter die Thrombozyten-Spalte, muß der Baum eigenständige Muster in *Leukozyten*, *Hämatokrit* oder *Alter* nutzen.

Am Schluß geben alle $B$ Bäume (z. B. 200 Bäume) **gleichgewichtet** ihre Stimme ab. Weil die einzelnen Bäume ihre Ausreißer-Fehler nun an unterschiedlichen Stellen machen, gleichen sich diese Zufallsfehler im Durchschnitt gegenseitig aus (**starke Reduktion der Varianz**): Mehr Bäume im Random Forest führen **nicht** zu neuem Overfitting, sondern stabilisieren die Vorhersage.

:::slides-and-book{minutes="3" subtitle="Ensemble-Methode 1 · Vielfalt gegen Overfitting" title="Random Forest: Doppelte Zufälligkeit"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/05-random-forest-prinzip.drawio.svg" alt="Schaubild zum Random Forest: Aus der Original-Tabelle mit 10 Spalten erhalten Baum 1, Baum 2 bis Baum 200 jeweils eigene Zufalls-Zeilen (Bootstrap) und an jedem Knoten nur 3 zufällig ausgeloste Spalten (Wurzel aus 10); am Ende werden alle 200 Einzelurteile gleichgewichtet zu p = 0,74 für Klasse 1 gemittelt" />
<span><strong>Abbildung 10:</strong> Doppelte Zufälligkeit im Random Forest (Bootstrap-Zeilen + Zufalls-Spalten pro Knoten) mit gleichgewichteter Abstimmung [@breiman1996bagging; @breiman2001randomforest].</span>
</div>
<div class="ml-card">
<strong>Warum müssen die Bäume verschieden sein?</strong>
<ul>
<li><strong>Zufall 1 (Zeilen) [@breiman1996bagging]:</strong> Jeder Baum trainiert auf einer eigenen Zufallsauswahl mit Zurücklegen (<em>Bootstrap</em>).</li>
<li><strong>Zufall 2 (Spalten) [@breiman2001randomforest]:</strong> Pro Knoten stehen nur √p zufällige Spalten zur Wahl → verhindert, daß eine dominante Spalte alle Bäume gleichschaltet; alle B Stimmen zählen am Ende gleich viel.</li>
</ul>
</div>
</div>

> **Großer Praxisvorteil:** Ein `RandomForestClassifier(n_estimators=200)` liefert oft schon **ohne aufwendiges Einstellen von Hyperparametern** sehr starke Ergebnisse und läßt sich komplett parallel berechnen!
<!-- notes -->
Im Schaubild konkret zeigen: Baum 1 darf am Knoten nur aus {Thrombozyten, Alter, MCV} wählen, Baum 2 nur aus {Leukozyten, Hämatokrit, Geschlecht}. So entdeckt jeder Baum andere Teilaspekte, und am Ende stimmen 148 Bäume für „Stationär“ und 52 für „Ambulant“ → Wahrscheinlichkeit p = 148/200 = 0,74!
:::

<div class="ml-cols">
<div class="ml-card">
<strong>Stärken von Random Forest [@breiman2001randomforest]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Wartungsarmer Allrounder:</strong> Liefert meist schon mit Standardparametern (<code>n_estimators=200</code>) starke Ergebnisse, ohne Skalierung.</li>
<li class="ml-pm-plus"><strong>Robust gegen Overfitting durch mehr Bäume:</strong> Zusätzliche Bäume senken die Varianz, statt Zufallsrauschen nachzulernen; vollständig parallelisierbar.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen von Random Forest</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Verlust der direkten Lesbarkeit:</strong> 200 tiefe Bäume lassen sich nicht mehr auf einer Seite ablesen (Erklärung über Feature Importance / SHAP in VL 09).</li>
<li class="ml-pm-minus"><strong>Speicher- &amp; Genauigkeitsdecke:</strong> Große Wälder aus tiefen Bäumen brauchen mehr Speicher und erreichen auf sehr großen Tabellen oft etwas weniger Genauigkeit als fein abgestimmtes Gradient Boosting.</li>
</ul>
</div>
</div>

#### 7. Gradient Boosting: `XGBoost`, `LightGBM` und `HistGradientBoosting`

Das **Gradient Boosting**, 2001 von **Jerome H. Friedman** eingeführt [@friedman2001gbm], erreicht seine Genauigkeit auf dem umgekehrten Weg (Abbildung 9 rechts und Abbildung 11): Statt vieler tiefer Einzelbäume verwendet es **flache, vorsichtige Bäume** (typischerweise `max_depth=3` bis 5), die **nacheinander** jeweils die verbleibenden Fehler ihrer Vorgänger korrigieren *(in Abbildung 11 zur Anschauung auf der Wahrscheinlichkeitsskala dargestellt; intern addiert das Modell die Korrekturen auf dem Log-Odds-Score $F_m$ vor der Sigmoid-Funktion $\sigma(F_m)$, siehe Vertiefung 2)*:
- **Schritt 0 (Basis-Startwert):** Das Modell beginnt für alle Fälle mit einer groben Grundschätzung, etwa der allgemeinen Klinikquote $p_0 = 0{,}40$. Für einen tatsächlich kranken Patienten ($y = 1{,}00$) bleibt damit ein **Restfehler (*Pseudo-Residuum*)** von $1{,}00 - 0{,}40 = +0{,}60$ offen.
- **Schritt 1 (Flacher Baum 1):** Der erste kleine Baum lernt nicht mehr die Originalklasse $y$, sondern **versucht gezielt diesen Restfehler vorherzusagen**. Um nicht über das Ziel hinauszuschießen, addiert das Modell den Korrekturvorschlag des Baums nur gedämpft mit einer kleinen **Lernrate $\eta$** (z. B. 0,05, *Shrinkage*), wodurch die Schätzung für unseren Patienten etwa von 0,40 auf 0,65 steigt (neuer, kleinerer Restfehler: +0,35).
- **Schritte 2 bis $M$:** Jeder weitere flache Baum kümmert sich gezielt um die Fälle, bei denen die bisherige Summe $F_m(x) = F_0 + \eta h_1(x) + \dots + \eta h_m(x)$ noch danebenliegt.

Drei eng verwandte Implementierungen prägen heute die Praxis auf tabellarischen Daten:
- **`XGBoost` (Tianqi Chen & Carlos Guestrin, 2016 [@chen2016xgboost]):** Ergänzte Gradient Boosting um eingebaute Gewichts-Regularisierung (analog zu Ridge und Lasso aus Vorlesung 4) sowie einen automatisch mitgelernten Abzweig für fehlende Werte (`NaN`).
- **`LightGBM` (Guolin Ke et al., 2017 [@ke2017lightgbm]) & `HistGradientBoostingClassifier` (direkt in `scikit-learn` enthalten):** Ein klassischer Baum muß bei 100.000 Patienten tausende exakte Kommawerte pro Spalte als mögliche Trennschwelle durchprobieren. **Histogramm-Boosting** faßt jede Zahlenspalte vor dem Training in höchstens **255 feste Werte-Intervalle (Histogramm-Körbe)** zusammen und prüft Schnitte nur noch an diesen 255 Intervallgrenzen. Dadurch läuft das Training **10- bis 20-mal schneller**, braucht viel weniger Speicher und verarbeitet fehlende Werte (`NaN`) sowie kategoriale Spalten direkt ohne Vorab-Umwandlung.

:::slides-and-book{minutes="3" subtitle="Ensemble-Methode 2 · Sequentielle Korrektur" title="Gradient Boosting: Schrittweise Fehlerkorrektur"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/05-gradient-boosting-prinzip.drawio.svg" alt="Schaubild zum Gradient Boosting an einem kranken Patienten mit wahrem Ziel y = 1,00: Schritt 0 startet bei Grundquote p0 = 0,40 (Fehler +0,60 fehlt); Flacher Baum 1 korrigiert gedämpft mit Lernrate eta um +0,25 auf p1 = 0,65 (Restfehler +0,35); Flache Bäume 2 bis M korrigieren weiter auf pm = 0,88 (Treffer Klasse 1), schematisch auf der Wahrscheinlichkeitsskala dargestellt" />
<span><strong>Abbildung 11:</strong> Schrittweise Fehlerkorrektur im Gradient Boosting (schematisch auf der Wahrscheinlichkeitsskala; intern Addition auf Log-Odds <em>F</em><sub>m</sub>) [@friedman2001gbm].</span>
</div>
<div class="ml-card">
<strong>Prinzip &amp; Praxis-Bibliotheken [@friedman2001gbm; @chen2016xgboost; @ke2017lightgbm]</strong>
<ul>
<li>Flache Bäume (Tiefe 3–5) lernen <strong>nacheinander die Restfehler</strong> y − p mit kleiner Lernrate η (~0,05) und <em>Early Stopping</em>.</li>
<li><strong>XGBoost</strong> (Regularisierung &amp; <code>NaN</code>-Pfade) sowie <strong>LightGBM / <code>HistGradientBoosting</code></strong> (255 Histogramm-Körbe → 10–20× schneller).</li>
</ul>
</div>
</div>

> **Random Forest vs. Gradient Boosting:** **Random Forest** ist der wartungsarme Allrounder ohne viel Tuning; **Gradient Boosting** erreicht mit abgestimmter Lernrate $\eta$ und geringer Tiefe auf tabellarischen Daten meist die höchste Genauigkeit!
<!-- notes -->
Im Zahlenbeispiel durchgehen: Der Patient gehört in Wahrheit ins Krankenhaus (Ziel 1,00). Startwert ist 0,40 (Fehler +0,60). Baum 1 schiebt vorsichtig um +0,25 auf 0,65; die nächsten flachen Bäume schieben den Rest auf 0,88. Statt eines einzigen großen Sprungs führen viele kleine Korrekturschritte sicher ans Ziel!
:::

<div class="ml-cols">
<div class="ml-card">
<strong>Stärken von Gradient Boosting [@friedman2001gbm; @chen2016xgboost; @ke2017lightgbm]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Höchste Genauigkeit auf Tabellen:</strong> Baut systematische Abweichungen (<em>Bias</em>) gezielt ab und bildet scharfe Schwellen sowie Wechselwirkungen präzise ab.</li>
<li class="ml-pm-plus"><strong>Schnell &amp; <code>NaN</code>-fähig:</strong> Moderne Histogramm-Verfahren (<code>LightGBM</code>, <code>HistGradientBoosting</code>, <code>XGBoost</code>) verarbeiten fehlende Werte direkt und skalieren auf große Tabellen.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen von Gradient Boosting</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Overfitting-Risiko ohne Gegensteuerung:</strong> Zu viele Schritte bei zu großer Lernrate η lernen Zufallsrauschen nach → kleine Lernrate, flache Tiefe und <em>Early Stopping</em> nötig.</li>
<li class="ml-pm-minus"><strong>Sequentielles Training &amp; Tuning:</strong> Bäume bauen aufeinander auf (weniger trivial parallelisierbar über Bäume als Random Forest) und verlangen sorgfältigere Hyperparameter-Wahl.</li>
</ul>
</div>
</div>

:::vertiefung{title="Vertiefung 2: Warum heißt es Gradient Boosting? Pseudo-Residuen als Gradient Descent im Funktionenraum"}
Der Name **Gradient Boosting** schlägt eine direkte mathematische Brücke zu unserem **Gradientenabstieg** aus [Vorlesung 04](/04-ueberwachtes-lernen-regression/) [@friedman2001gbm]: Statt einzelner Gewichte $w_j$ aktualisiert Gradient Boosting direkt den **Vorhersage-Score $F(x_i)$ an jedem Trainingspunkt $x_i$**. Setzt man $\hat{p}_i = \sigma(F_i) = \frac{1}{1 + e^{-F_i}}$ in den Log-Loss ein, lautet der Verlust:

$$\mathcal{L}\bigl(y_i, F_i\bigr) = -y_i \ln \sigma(F_i) - (1 - y_i) \ln\bigl(1 - \sigma(F_i)\bigr) = \ln(1 + e^{F_i}) - y_i F_i$$

Leitet man diesen Verlust nach dem aktuellen Score $F_i$ ab (Kettenregel, vgl. [Anhang B](/anhang-b-mathematik/)), kürzt sich fast alles heraus:

$$\frac{\partial \mathcal{L}(y_i, F_i)}{\partial F_i} = \frac{e^{F_i}}{1 + e^{F_i}} - y_i = \sigma(F_i) - y_i = \hat{p}_i - y_i$$

Die **negative Ableitung** (also genau die Abstiegsrichtung ins Fehlertal) ist somit für jeden Trainingspunkt die Differenz zwischen wahrer Klasse und aktueller Wahrscheinlichkeit:

$$r_{i,m} = -\frac{\partial \mathcal{L}\bigl(y_i, F_{m-1}(x_i)\bigr)}{\partial F_{m-1}(x_i)} = y_i - \hat{p}_{i,m-1}$$

In Runde $m$ wird ein kleiner Regressionsbaum $h_m(x)$ auf genau diese **Pseudo-Residuen** $(x_i, r_{i,m})$ trainiert und mit Lernrate $\eta$ addiert: $F_m(x) = F_{m-1}(x) + \eta \, h_m(x)$. (`XGBoost` [@chen2016xgboost] nutzt zusätzlich die zweite Ableitung $\hat{p}_i(1 - \hat{p}_i)$, berechnet pro Blatt also einen präzisen *Newton-Schritt*.)
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung III: Alle sieben Verfahren im Vergleich
## Entscheidungsgrenzen, Tabellen-Vorteil & Feature Importance
:::

### Alle sieben Klassifikationsalgorithmen im direkten visuellen & interaktiven Vergleich

Nachdem wir nun alle sieben Klassifikationsverfahren einzeln kennengelernt haben, legen wir sie direkt nebeneinander auf dieselben Daten. Jeder Algorithmus bringt eine eigene eingebaute Grundannahme darüber mit, **welche Form eine Trennlinie haben darf** (in der Fachliteratur *induktive Annahme* oder *Inductive Bias* genannt [@domingos2012]): Die Logistische Regression erlaubt nur eine Gerade, Naive Bayes schätzt Spalten-Glockenkurven, k-NN richtet sich lokal nach den nächsten Nachbarn, die SVM mit RBF-Kernel formt glatte Bögen, und Entscheidungsbäume zerlegen die Fläche in rechtwinklige Stufen (Abbildung 12). Achten Sie in Teilbild 5 unten Mitte besonders auf den unbegrenzten Einzelbaum: Er umzäunt jeden einzelnen verrauschten Trainingspunkt mit schmalen Rechteck-Streifen (Train 100,0 %), fällt auf neuen Testpunkten (83,0 %) aber sogar hinter die einfache Gerade zurück.

:::slides-and-book{minutes="3" subtitle="Trennlinien im Vergleich" title="Sechs Klassifikationsalgorithmen auf denselben Daten: Train- vs. Test-Genauigkeit"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/05-entscheidungsgrenzen-vergleich.png" alt="Sechsteiliges Raster auf denselben verrauschten Halbmond-Daten mit blauen und orangen Trainingspunkten sowie weißer bzw. roter Trennlinie: 1. Logistische Regression mit starrer Schräggerade (Train 88,0 %, Test 84,8 %); 2. Gaussian Naive Bayes mit leicht gekrümmter Grenze (Train 88,0 %, Test 83,9 %); 3. k-NN mit k=7 und lokaler Nachbarschaftskontur (Train 89,4 %, Test 86,6 %); 4. SVM mit RBF-Kernel und glatter S-förmiger Trennlinie (Train 88,5 %, Test 88,4 %); 5. Unbegrenzter Einzelbaum mit scharfkantigen roten Rausch-Streifen (Train 100,0 %, Test 83,0 %, Overfit!); 6. Random Forest aus 100 Bäumen mit geglätteter Stufenkontur (Train 97,1 %, Test 85,7 %)" />
<span class="ml-caption">Abbildung 12: Gleiche Daten, sechs verschiedene Arten, Klassen durch Trennlinien abzugrenzen. Der unbegrenzte Einzelbaum (unten Mitte) erreicht 100,0 % im Training, schneidet im Test (83,0 %) aber am schwächsten ab [@domingos2012; @james2023islp].</span>
</div>

> Wer jeden (möglicherweise verrauschten) Trainingspunkt richtig klassifizieren will (Trainings-Accuracy nahe 100 %), lernt Zufälle auswendig und trifft im realen Einsatz auf neuen Fällen schlechtere Entscheidungen!
<!-- notes -->
Die Konsequenz für die Praxis klar aussprechen: Wenn ein Ausreißer-Patient im Training zufällig mit Kopfschmerzen stationär aufgenommen wurde, baut der unbegrenzte Baum um genau dessen Blutwerte eine eigene Mini-Insel und weist künftig ähnliche, ambulant behandelbare Patientinnen und Patienten fälschlich ein!
:::

Im ersten interaktiven Labor dieser Vorlesung erkunden Sie alle **sieben Klassifikationsalgorithmen** (inklusive **Gradient Boosting**) live auf zwei Datensätzen: den **verrauschten Halbmonden** sowie einem **2D-Ausschnitt des Krankenhaus-Datensatzes** (*Thrombozyten vs. Leukozyten*, 195 geschichtete Patienten [@sadikin2020ehr]). Bei Random Forest und Gradient Boosting läßt sich die Zahl der Bäume bis auf die Einzelbaum-Baseline $B = 1$ bzw. $M = 1$ herunterregeln:

:::marimo{title="Labor 1: Entscheidungsgrenzen von sieben Klassifikatoren" source="/notebooks/marimo/05_klassifikation_entscheidungsgrenzen.py" description="Vergleichen Sie Logistische Regression, Naive Bayes, k-NN, SVM (RBF), Entscheidungsbaum, Random Forest und Gradient Boosting auf Halbmonden sowie Krankenhaus-Blutwerten (inkl. Einzelbaum-Baseline B = 1)."}
:::

Der folgende Python-Ausschnitt zeigt, wie einheitlich sich alle sieben Klassifikationsalgorithmen in `scikit-learn` definieren lassen; Verfahren mit Abstands- oder Gewichtsberechnung erhalten einen vorgeschalteten `StandardScaler()`:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# Distanz- und Gewichtsmodelle erhalten StandardScaler; Bäume bleiben unskaliert
classifiers = {
    "Logistische Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "Gaussian Naive Bayes": GaussianNB(),
    "k-NN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "SVM (RBF-Kernel)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0)),
    "Entscheidungsbaum": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_depth=5, random_state=42),
}
```

Alle sieben Modelle werden anschließend mit denselben Befehlen `clf.fit(X_train, y_train)` trainiert und auf `X_test` ausgewertet.

:::slides-only{minutes="3.5" subtitle="Live-Experiment · Labor 1"}
### Live-Demo: Entscheidungsgrenzen von sieben Klassifikatoren
<iframe src="/marimo/05_klassifikation_entscheidungsgrenzen/index.html?embed=slide" title="Interaktiver Vergleich der Entscheidungsgrenzen von sieben Klassifikationsverfahren auf Halbmonden und Krankenhaus-Blutwerten" class="ml-demo-iframe"></iframe>

> **Was Sie hier sehen:** Die Logistische Regression zieht nur eine Gerade, ein tiefer Einzelbaum lernt Zufallspunkte als kleine Inseln auswendig (**Overfitting**), während **Ensembles** und **SVM** das Grundmuster treffen.
<!-- notes -->
Im Hörsaal kurz durchklicken: 1. Logistische Regression (starre Gerade schneidet durch beide Bögen) → 2. SVM mit RBF-Kernel (geschwungene Kurve trennt beide Halbmonde glatt) → 3. Entscheidungsbaum Tiefe 4 vs. Tiefe 12 (rote Mini-Inseln um einzelne Rauschpunkte) → 4. Random Forest B = 1 vs. B = 35 (Ausreißer-Inseln verschwinden) → 5. Oben links auf „Krankenhaus 2D“ umschalten.
:::

### Warum Baum-Ensembles auf tabellarischen Daten führen & was Feature Importance zeigt

Halten wir zum Abschluß der Theorie zwei praktisch zentrale Erkenntnisse getrennt fest:

1. **Warum schlagen Baum-Ensembles auf tabellarischen Daten bis heute tiefe neuronale Netze?**
   **Léo Grinsztajn, Edouard Oyallon und Gaël Varoquaux** verglichen **2022** auf der NeurIPS-Konferenz moderne Deep-Learning-Architekturen gegen `RandomForest`, `XGBoost` und `HistGradientBoosting` auf 45 realen Tabellendatensätzen mit umfangreichem Hyperparameter-Tuning für alle Verfahren [@grinsztajn2022tabular]. Die Baum-Ensembles lagen klar vorn, und die Autoren wiesen experimentell **drei Ursachen** nach:
   - *Scharfe Schwellenwerte statt glatter Übergänge:* Neuronale Netze bevorzugen mathematisch glatte, weiche Kurven. Tabellarische Daten aus Wirtschaft, Recht und Medizin enthalten aber oft abrupte Stufen (Steuergrenzen, Tarifstufen, klinische Labor-Grenzwerte), die ein Wenn-Dann-Schnitt exakt trifft.
   - *Unempfindlichkeit gegenüber nutzlosen Zusatzspalten:* Enthält eine Tabelle neben 8 wichtigen Spalten noch 20 irrelevante Spalten, mischt ein neuronales Netz anfangs alle Spalten in seinen Gewichten und verliert spürbar an Testgüte. Ein Baum prüft an jedem Knoten den Reinheitsgewinn: Bringt eine Spalte keinen Gewinn, wird sie **nicht abgefragt**.
   - *Jede Spalte hat ihre eigene Bedeutung:* Dreht man die Pixel eines Fotos leicht, zeigt es dasselbe Objekt; mischt man in einer Tabelle dagegen *Alter in Jahren* und *Hämoglobin in g/dl* zu einer gedrehten Linearkombination, geht die direkte fachliche Bedeutung der einzelnen Spaltenachsen verloren.

:::slides-only{minutes="2.5" subtitle="Forschungsbefund"}
### Warum Baum-Ensembles auf tabellarischen Daten tiefe Netze schlagen
<div class="ml-cols">
<div class="ml-card">
<strong>NeurIPS-Benchmark über 45 Datensätze [@grinsztajn2022tabular]</strong>
<ul>
<li>Auf strukturierten Tabellen (~1.000 bis 100.000 Zeilen) übertreffen <strong>XGBoost, LightGBM &amp; Random Forest</strong> selbst intensiv getunte tiefe neuronale Netze.</li>
<li>Zudem trainieren Baum-Ensembles auf normaler CPU-Hardware oft in Sekunden statt Stunden.</li>
</ul>
</div>
<div class="ml-card">
<strong>Die 3 strukturellen Gründe</strong>
<ol>
<li><strong>Abrupte Schwellenwerte:</strong> Bäume treffen harte Stufenregeln exakt; Netze glätten sie künstlich ab.</li>
<li><strong>Schutz vor irrelevanten Spalten:</strong> Nutzlose Spalten liefern keinen Reinheitsgewinn und werden ignoriert.</li>
<li><strong>Klare Spalten-Bedeutung:</strong> Jede Tabellenspalte (<em>Alter</em>, <em>Einkommen</em>, <em>Laborwert</em>) wirkt entlang ihrer eigenen Achse.</li>
</ol>
</div>
</div>

> **Orientierung für die Praxis:** Bei **Bildern, Audio & Text** gewinnt Deep Learning (ab VL 07); bei **tabellarischen Daten** sind **Random Forest & Gradient Boosting** Ihre stärkste Standardwahl!
<!-- notes -->
Diese eigene Folie nimmt den Druck, für jede Excel- oder Datenbank-Tabelle sofort ein tiefes neuronales Netz bauen zu wollen: Das passende Werkzeug hängt immer von der Datenstruktur ab!
:::

2. **Wie verrät ein Ensemble aus 200 Bäumen, welche Spalten wichtig waren (*Feature Importance*)?**
   Einen einzelnen kleinen Entscheidungsbaum mit Tiefe 3 kann man ausdrucken und Ast für Ast lesen; bei 200 Bäumen im Random Forest oder Gradient Boosting ist das unmöglich. Als kompakte Zusammenfassung berechnet `model.feature_importances_` deshalb die **Merkmalswichtigkeit (*Feature Importance*)**: Für jede Spalte wird über alle Knoten aller 200 Bäume aufsummiert, **um wie viel diese Spalte die Gini-Unreinheit insgesamt verringert hat**, umgerechnet in Prozent (Summe = 100 %).
   - *Wozu das nützlich ist:* Sie erkennen sofort auf einen Blick, ob das Modell fachlich plausible Haupttreiber nutzt (oder versehentlich eine laufende Kundennummer / ein Datenleck ausnutzt).
   - *Zwei Grenzen, die Sie kennen müssen:* Erstens gibt die Feature Importance **kein Vorzeichen** an (sie zeigt z. B. 21,6 % Bedeutung für *Thrombozyten*, sagt allein aber noch nicht, ob *hohe* oder *niedrige* Werte das Risiko steigern). Zweitens bevorzugt diese Gini-Summierung Spalten mit sehr vielen verschiedenen Zahlenwerten gegenüber einfachen 0/1-Spalten und teilt bei zwei stark korrelierten Spalten (etwa *Hämoglobin* und *Hämatokrit*) die Prozentpunkte auf beide auf. Genauere, vorzeichentreue Erklärverfahren (**Permutation Importance** und **SHAP**) lernen Sie in [Vorlesung 09 (Explainable AI)](/09-explainable-ai-fairness/) kennen.

:::slides-only{minutes="2.5" subtitle="Modell-Erklärbarkeit"}
### Feature Importance: Welche Merkmale treiben ein Baum-Ensemble?
<div class="ml-cols">
<div class="ml-card">
<strong>Wie <code>feature_importances_</code> gerechnet wird</strong>
<ul>
<li>200 Bäume lassen sich nicht mehr einzeln auf Papier ablesen.</li>
<li>Das Modell addiert für jede Spalte über alle Splits aller Bäume auf, <strong>wie stark diese Spalte die Unreinheit gesenkt hat</strong> (normiert auf 100 %).</li>
<li>Liefert sofort eine Rangliste der wichtigsten Einflußgrößen.</li>
</ul>
</div>
<div class="ml-card">
<strong>Zwei wichtige Grenzen bei der Deutung</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Plausibilitäts-Check:</strong> Stehen fachlich sinnvolle Merkmale oben (oder eine verdächtige ID-Spalte)?</li>
<li class="ml-pm-minus"><strong>Kein Vorzeichen:</strong> Zeigt <em>wie stark</em> eine Spalte wirkt, aber nicht in welche Richtung.</li>
<li class="ml-pm-minus"><strong>Korrelations-Effekt:</strong> Hängen zwei Spalten eng zusammen, teilen sie ihre Prozente untereinander auf (→ <em>SHAP</em> in VL 09).</li>
</ul>
</div>
</div>

> **Praxis-Tipp:** Prüfen Sie nach jedem Ensemble-Training zuerst das Balkendiagramm der **Feature Importance** gemeinsam mit Fachleuten auf inhaltliche Plausibilität!
<!-- notes -->
Die Trennung auf eine eigene Folie zahlt sich gleich in der Case Study direkt aus: Wenn wir gleich das echte Feature-Importance-Diagramm der Notaufnahme sehen, wissen die Studierenden schon, warum die sechs korrelierten Spalten des roten Blutbilds ihre Prozente untereinander aufteilen!
:::

---

## Case Study

*Stufe 2: Durchgängige Praxis-Fallstudie auf einem Krankenhaus-Datensatz*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: Krankenhaus-Einweisung
## Ambulant oder stationär auf 4.412 Patientenakten
:::

### Ausgangslage: Ersteinschätzung anhand eines Blutbilds

Versetzen wir uns in die Aufnahme eines Krankenhauses: Täglich werden zahlreiche Patientinnen und Patienten untersucht, denen routinemäßig ein kleines Blutbild abgenommen wird. Stationäre Betten sind knapp; gleichzeitig darf kein ernsthaft kranker Mensch unbehandelt nach Hause geschickt werden. Bereits ein erster Blick auf die Blutplättchen (*Thrombozyten*) in Abbildung 13 zeigt das typische nicht-lineare Risiko in den Rohdaten. Unsere Fragestellung lautet: **Wie genau läßt sich allein aus acht Standard-Blutwerten, dem Alter und dem Geschlecht vorhersagen, ob eine stationäre Aufnahme (`in` = 1) entschieden wurde oder eine ambulante Behandlung (`out` = 0) ausreichte?**

Wir nutzen dafür den unter **CC BY 4.0** veröffentlichten, anonymisierten Krankenhaus-Datensatz (*EHR Dataset for Patient Treatment Classification*) von **Mujiono Sadikin (2020)** [@sadikin2020ehr] (`datasets/krankenhaus.csv`) mit **4.412 Patientenakten** ohne fehlende Einträge:
- **Rotes Blutbild & Sauerstofftransport (6 Spalten):** `HAEMATOCRIT` (Zellanteil am Blutvolumen in %), `HAEMOGLOBINS` (roter Blutfarbstoff in g/dl), `ERYTHROCYTE` (rote Blutkörperchen in Mio./µl) sowie die drei eng verwandten Kennwerte `MCV` (mittleres Zellvolumen), `MCH` (Hämoglobin je Zelle) und `MCHC` (Hämoglobinkonzentration). *Wichtiger EDA-Befund:* Diese sechs Werte beschreiben dasselbe Transportsystem und korrelieren biologisch stark miteinander.
- **Immunabwehr & Blutgerinnung (2 Spalten):** `LEUCOCYTE` (weiße Blutkörperchen in Tsd./µl, steigen typischerweise bei Entzündungen und Infektionen) sowie `THROMBOCYTE` (Blutplättchen in Tsd./µl für die Blutstillung; hier sind sowohl stark erniedrigte als auch stark erhöhte Werte klinische Warnsignale).
- **Personenmerkmale & Zielklasse:** `AGE` (Alter von 1 bis 99 Jahren), `SEX` (`F` / `M`) sowie die dokumentierte Entscheidung `SOURCE` mit **2.628 ambulanten Fällen (`out` = 0, 59,6 %)** und **1.784 stationären Aufnahmen (`in` = 1, 40,4 %)**.

:::slides-only{minutes="2" subtitle="Praxis-Fallstudie · Datensatz"}
### Case Study Notaufnahme: 4.412 Patientenakten & 8 Blutwerte
<div class="ml-cols">
<div class="ml-card">
<strong>Datensatz (<code>krankenhaus.csv</code>, n = 4.412) [@sadikin2020ehr]</strong>
<ul>
<li><strong>Zielklasse <code>SOURCE</code>:</strong> 59,6 % ambulant (2.628 Fälle) vs. 40,4 % stationär (1.784 Fälle); 0 fehlende Einträge.</li>
<li><strong>Personenmerkmale:</strong> <code>AGE</code> (1–99 Jahre) &amp; <code>SEX</code> (<code>F</code> / <code>M</code>).</li>
<li><strong>Mehrheits-Baseline:</strong> Immer „ambulant“ trifft bereits <strong>59,6 %</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>8 Laborwerte des kleinen Blutbilds</strong>
<ul>
<li><strong>Rotes Blutbild (6 stark korrelierte Spalten):</strong> <code>HAEMATOCRIT</code>, <code>HAEMOGLOBINS</code>, <code>ERYTHROCYTE</code>, <code>MCV</code>, <code>MCH</code>, <code>MCHC</code>.</li>
<li><strong>Immunabwehr:</strong> <code>LEUCOCYTE</code> (weiße Blutkörperchen).</li>
<li><strong>Blutgerinnung:</strong> <code>THROMBOCYTE</code> (Blutplättchen – beidseitige Risikoschwelle!).</li>
</ul>
</div>
</div>

> **Aufgabe:** Aus 8 Blutwerten, Alter und Geschlecht von 4.412 Patienten vorhersagen, ob eine stationäre Aufnahme nötig ist (40,4 %) oder eine ambulante Behandlung ausreicht (59,6 %).
<!-- notes -->
Kurz die drei wichtigsten Blutgruppen für alle Nicht-Mediziner einordnen: Rotes Blutbild = Sauerstofftransport, Leukozyten = Immunabwehr bei Entzündungen, Thrombozyten = Blutplättchen für die Gerinnung.
:::

:::slides-and-book{minutes="2.5" subtitle="Nicht-lineares Risiko in den Rohdaten" title="Thrombozyten-U-Kurve: Warum eine Gerade hier scheitert"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/05-thrombozyten-u-kurve.png" alt="Balkendiagramm der stationären Einweisungsquote nach sieben Thrombozyten-Intervallen auf 4.412 Patientenakten: Bei unter 100 Tsd./µl liegt die Quote bei 86,6 %, fällt im Normalbereich 200 bis 349 Tsd./µl auf 30,6 % ab und steigt ab 600 Tsd./µl wieder auf 50,0 % an (U-Form); eine gestrichelte Linie zeigt die Gesamtquote von 40,4 % und eine rot gestrichelte Kurve zeigt schematisch, warum die Logistische Regression den rechten Anstieg ab 600 Tsd./µl verfehlt" />
<span class="ml-caption">Abbildung 13: Stationäre Aufnahmequote nach Thrombozyten-Intervallen auf <code>krankenhaus.csv</code> (n = 4.412, CC BY 4.0) [@sadikin2020ehr].</span>
</div>

> **Befund aus den Rohdaten:** Im Normalbereich (200–349 Tsd./µl) liegt die Einweisungsquote bei **30,6 %**; sowohl niedrige (&lt; 100: **86,6 %**) als auch stark erhöhte Werte (≥ 600: **50,0 %**) lassen das Risiko steigen – eine einzelne Gerade kann diese U-Form nicht abbilden!
<!-- notes -->
Direkt an die Schwäche der Logistischen Regression aus Detaillierung I anknüpfen: Die rote gestrichelte Kurve fällt stur weiter ab und verfehlt den erneuten Risikoanstieg ab 600 Tsd./µl komplett. Entscheidungsbäume und Ensembles setzen dagegen problemlos je einen Schnitt links und rechts des Normalbereichs!
:::

### Drei notwendige Vorbereitungsschritte vor dem Training

Bevor der erste Klassifikator trainiert werden kann, führen wir drei gezielte Umwandlungen durch, von denen jede einen konkreten technischen Grund hat:
1. **Textspalten in Zahlenwerte übersetzen (`SEX` und `SOURCE`):** Mathematische Algorithmen berechnen Produkte $w_j x_j$, Abstände oder Größenvergleiche $x_j \le s$ und können mit Textzeichenketten wie `"F"`, `"M"`, `"in"` oder `"out"` nicht direkt rechnen. Wir bilden sie daher eindeutig auf 0 und 1 ab (`.map({"F": 1, "M": 0})` bzw. `.map({"in": 1, "out": 0})`).
2. **Stratifiziert in 70 % Training (3.088 Akten) und 30 % Test (1.324 Akten) teilen (`stratify=y`):** Bei 4.412 Zeilen liefert ein 70/30-Split mit 1.324 Testpersonen (darunter 535 tatsächlich stationäre Fälle) eine statistisch belastbare Prüfmenge, und `stratify=y` garantiert in beiden Teilen exakt denselben Anteil von 40,4 % stationären Fällen.
3. **Standardisierung (`StandardScaler`) fest in die Modell-Pipeline einbauen:** In den Rohdaten liegt `THROMBOCYTE` im Mittel bei rund 258 (typisch 200–400), `ERYTHROCYTE` dagegen nur bei rund 4,5 (Faktor ~57×). Ohne Skalierung beherrscht allein die Thrombozyten-Spalte jede Abstandsberechnung (weshalb eine unskalierte `SVC` fast 60 % aller stationären Patienten übersieht!) und die Optimierung der `LogisticRegression` bricht mit einer `ConvergenceWarning` ab. Die Kapselung in `make_pipeline(StandardScaler(), ...)` behebt beides und berechnet Mittelwert sowie Streuung streng nur auf `X_tr`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# 1. Textspalten in 0/1-Zahlen übersetzen und 2. stratifiziert 70/30 aufteilen
df = pd.read_csv("datasets/krankenhaus.csv")
df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
y = df["SOURCE"].map({"in": 1, "out": 0})
X = df.drop(columns=["SOURCE"])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# 3. Baseline, skalierte Logistische Regression und Baum-Ensembles trainieren
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, random_state=42).fit(X_tr, y_tr)
print("Baseline:", round(accuracy_score(y_te, base.predict(X_te)), 3), "| LogReg:", round(accuracy_score(y_te, logreg.predict(X_te)), 3))
print("RF Test-Acc:", round(accuracy_score(y_te, rf.predict(X_te)), 3), "| RF AUC:", round(roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]), 3))
```

*(Für das externe Paket `xgboost` lautet der Aufruf analog `xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05).fit(X_tr, y_tr)` [@chen2016xgboost].)*

:::slides-only{minutes="2.5" subtitle="Datenvorbereitung"}
### Drei notwendige Vorbereitungsschritte auf `krankenhaus.csv`
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.55rem;">
<div class="ml-card">
<strong>1. Text → Zahlen</strong>
<ul>
<li>Gleichungen &amp; Abstände rechnen nicht mit Text (<code>"F"</code>, <code>"in"</code>).</li>
<li>Eindeutige Abbildung über <code>.map(...)</code> auf 0 und 1.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Stratifizierter 70/30-Split</strong>
<ul>
<li>3.088 Trainings- &amp; 1.324 Testakten (535 stationäre Testfälle).</li>
<li><code>stratify=y</code> sichert exakt 40,4 % stationäre Fälle in beiden Teilen.</li>
</ul>
</div>
<div class="ml-card">
<strong>3. <code>StandardScaler</code> in Pipeline</strong>
<ul>
<li><code>THROMBOCYTE</code> (~258) ist ~57× größer als <code>ERYTHROCYTE</code> (~4,5).</li>
<li>Unskalierte <code>SVC</code> übersieht <strong>fast 60 %</strong> der Kranken; Bäume brauchen keine Skalierung.</li>
</ul>
</div>
</div>

> **Merksatz:** Verbinden Sie `StandardScaler()` und Klassifikator immer fest mit `make_pipeline(...)`, damit Skalierung nur auf den Trainingsdaten gelernt und beim Testen automatisch identisch angewandt wird.
<!-- notes -->
Kurz betonen: Keiner dieser drei Schritte ist „Kosmetik“. Ohne Schritt 1 wirft Python sofort einen ValueError, ohne Schritt 2 schwankt die Testquote zufällig, und ohne Schritt 3 versagen Logistische Regression und SVM technisch an den unterschiedlichen Einheiten!
:::

### Alle Klassifikationsalgorithmen im direkten Vergleich

Vergleichen wir nun alle sieben besprochenen Algorithmen (in insgesamt zehn Varianten inklusive Baseline und Baumtiefen-Kontrast) auf denselben **3.088 Trainingsakten** und **1.324 ungesehenen Testpatienten**. Neben der Gesamt-Trefferquote (*Test-Accuracy*) betrachten wir zwei weitere praxiswichtige Spalten, die wir nächste Woche in [Vorlesung 06](/06-modell-evaluation/) systematisch ausbauen:
- **Recall stationär (Trefferquote auf den Kranken / Sensitivität):** Beantwortet die klinisch entscheidende Frage: *„Von allen 535 Testpersonen, die in Wahrheit stationär ins Krankenhaus aufgenommen werden mußten ($y = 1$), welchen Prozentsatz hat das Modell bei der Standardvorhersage `.predict()` (Schwelle 0,50) tatsächlich erkannt?“*
- **ROC-AUC (Trennqualität der Wahrscheinlichkeiten von 0,50 bis 1,00):** Mißt unabhängig vom gewählten Schwellenwert, wie sauber das Modell stationären Fällen höhere Wahrscheinlichkeiten gibt als ambulanten Fällen (0,50 = blinder Münzwurf, 1,00 = perfekte Risikosortierung).

| Klassifikationsalgorithmus | Train-Accuracy | Test-Accuracy | Recall stationär<br />(erkannte Klinikfälle) | ROC-AUC | Fachliche Einordnung des Ergebnisses |
|---|---:|---:|---:|---:|---|
| **0. Mehrheits-Baseline (`DummyClassifier`)** | 59,6&nbsp;% | **59,6&nbsp;%** | 0,0&nbsp;% | 0,500 | Sagt immer „ambulant“: fast 60 % Treffer, erkennt aber **keinen einzigen** stationären Fall! |
| **1. Einzelbaum (unbegrenzt)** | **100,0&nbsp;%** | **66,1&nbsp;%** | 58,7&nbsp;% | 0,649 | **Auswendiglernen (Overfitting):** Trifft im Training 100 %, fällt auf neuen Fällen stark ab. |
| **2. Gaussian Naive Bayes** | 69,8&nbsp;% | **68,7&nbsp;%** | 50,3&nbsp;% | 0,743 | Zählt die 6 korrelierten Spalten des roten Blutbilds mehrfach und büßt dadurch Genauigkeit ein [@hand2001naivebayes]. |
| **3. Logistische Regression (skaliert)** | 72,1&nbsp;% | **71,7&nbsp;%** | 51,0&nbsp;% | 0,761 | Stabil ohne Overfitting, kann mit einer Geraden aber keine beidseitigen Blutwert-Schwellen erfassen. |
| **4. k-NN (k = 11, skaliert)** | 76,9&nbsp;% | **73,6&nbsp;%** | 58,7&nbsp;% | 0,784 | Lokaler Nachbarschaftsvergleich übertrifft die Gerade um +1,9 Prozentpunkte. |
| **5. Einzelbaum (`max_depth=5`)** | 75,6&nbsp;% | **73,9&nbsp;%** | 59,8&nbsp;% | 0,775 | **Begrenzung der Baumtiefe:** Höchstens 5 Fragen zwingen zu allgemeingültigen Gruppen (+7,8 Prozentpunkte). |
| **6. SVM (RBF-Kernel, skaliert)** | 78,4&nbsp;% | **74,9&nbsp;%** | 56,4&nbsp;% | 0,800 | Geschwungene Trennlinie erreicht hohe Sortiergüte (AUC 0,800), erkennt bei 0,50 aber weniger Kranke. |
| **7. `HistGradientBoosting` (`max_depth=5`)** | 85,6&nbsp;% | **75,2&nbsp;%** | 62,6&nbsp;% | 0,805 | Teilt Zahlenwerte vorab in 255 Intervalle (Histogramme) ein: trainiert sehr schnell bei hoher Güte [@ke2017lightgbm]. |
| **8. Gradient Boosting (`max_depth=3`)** | 79,6&nbsp;% | **75,8&nbsp;%** | 61,7&nbsp;% | **0,815** | Beste Risiko-Sortierung aller Verfahren (AUC 0,815) bei kleiner Lücke zwischen Training und Test [@friedman2001gbm]. |
| **9. Random Forest (200 Bäume)** | 100,0&nbsp;% | **76,0&nbsp;%** | **64,7&nbsp;%** | 0,808 | Höchste Test-Accuracy (76,0 %) und höchster Recall bei Schwelle 0,50 (+9,9 Prozentpunkte ggü. Einzelbaum) [@breiman2001randomforest]. |

Was wäre auf Basis dieser Zahlen nun das **ideale Vorgehen, wenn eine Klinik sowohl eine hohe Gesamt-Genauigkeit (*Accuracy*) als auch einen hohen Recall auf den stationären Fällen erreichen will**? Die Antwort besteht aus drei klaren Stufen:
1. **Stärkstes Basismodell nach ROC-AUC wählen:** Zuerst nimmt man eines der beiden führenden Baum-Ensembles (**Gradient Boosting** mit AUC = 0,815 oder **Random Forest** mit AUC = 0,808), weil deren geschätzte Wahrscheinlichkeiten $\hat{p}$ kranke und gesunde Fälle über das gesamte Spektrum hinweg am zuverlässigsten sortieren.
2. **Schwellenwert gezielt für höheren Recall absenken ([Vorlesung 06](/06-modell-evaluation/)):** Auf denselben zehn Blutwerten überlappen sich ambulante und stationäre Patienten biologisch. Bei einem festen Datensatz stehen Gesamt-Accuracy und Recall daher ab einem gewissen Punkt in einem **unvermeidbaren Zielkonflikt (*Trade-off*)**: Senkt man die Entscheidungsschwelle unseres Random Forest von 0,50 auf **$\tau = 0{,}30$**, steigt der **Recall von 64,7 % auf 82,6 %** (die Zahl der übersehenen Notfälle halbiert sich von 189 auf 93), während die Gesamt-Accuracy durch zusätzliche Vorsichts-Untersuchungen auf **66,4 %** nachgibt (beim Gradient Boosting liefert $\tau = 0{,}30$ **80,7 % Recall** bei **72,5 % Accuracy**; eine bloße Klassen-Umgewichtung per `class_weight="balanced"` im Random Forest hebt den Recall dagegen nur moderat auf 68,6 % bei 76,1 % Accuracy).
3. **Bessere klinische Merkmale erheben, um beides zugleich über 90 % zu heben:** Kein noch raffinierterer Algorithmus der Welt kann aus einem kleinen Blutbild allein einen Knochenbruch, Atemnot oder ein auffälliges EKG erraten. Will man *gleichzeitig* über 90 % Accuracy und über 90 % Recall erzielen, liegt der größte Hebel nicht im Modellwechsel, sondern in zusätzlichen Eingabemerkmalen (Aufnahmegrund, Blutdruck, Sauerstoffsättigung, CRP-Entzündungswert).

:::slides-only{minutes="3.5" subtitle="Ergebnisse auf 1.324 Testpatienten"}
### Alle Klassifikationsalgorithmen im direkten Vergleich

| Algorithmus (3.088 Train → 1.324 Test) | Train-Acc | Test-Acc | Recall stat. | ROC-AUC | Einordnung |
|---|---:|---:|---:|---:|---|
| **Mehrheits-Baseline** | 59,6&nbsp;% | 59,6&nbsp;% | 0,0&nbsp;% | 0,50 | Mindestlatte („alle ambulant“) |
| **Einzelbaum (unbegrenzt)** | **100,0&nbsp;%** | **66,1&nbsp;%** | 58,7&nbsp;% | 0,65 | **Starkes Overfitting!** |
| **Logistische Regression** | 72,1&nbsp;% | 71,7&nbsp;% | 51,0&nbsp;% | 0,76 | Gerade (Naive Bayes: 68,7&nbsp;%) |
| **k-NN (k = 11, skaliert)** | 76,9&nbsp;% | 73,6&nbsp;% | 58,7&nbsp;% | 0,78 | Lokaler Nachbarschaftsvergleich |
| **Einzelbaum (`max_depth=5`)** | 75,6&nbsp;% | **73,9&nbsp;%** | 59,8&nbsp;% | 0,78 | +7,8&nbsp;%-Pkt. durch Tiefengrenze |
| **SVM (RBF-Kernel)** | 78,4&nbsp;% | 74,9&nbsp;% | 56,4&nbsp;% | 0,80 | Glatte nicht-lineare Grenze |
| **Gradient Boosting (`depth=3`)** | 79,6&nbsp;% | **75,8&nbsp;%** | 61,7&nbsp;% | **0,82** | Höchster AUC (HistGB: 75,2&nbsp;%) |
| **Random Forest (200 Bäume)** | 100,0&nbsp;% | **76,0&nbsp;%** | **64,7&nbsp;%** | 0,81 | **Beste Test-Acc &amp; Recall!** |

> Ein ungebremster Einzelbaum fällt durch Overfitting auf 66,1 % zurück; eine Begrenzung auf 5 Fragen (73,9 %) und vor allem **Random Forest (76,0 %)** sowie **Gradient Boosting (75,8 %)** liefern auf neuen Patienten die genauesten Vorhersagen.
<!-- notes -->
Die drei Baum-Zeilen miteinander verbinden: Einzelbaum ohne Grenze = 66,1 % → Einzelbaum auf 5 Fragen begrenzt = 73,9 % → 200 Bäume im Random Forest = 76,0 %! Und auf die Frage „Wie kriegen wir den Recall von 64,7 % deutlich nach oben?“ hinweisen: Ensemble behalten + Entscheidungsschwelle von 0,50 auf 0,30 senken → 82,6 % Recall, übersehene Fälle halbiert (VL 06)!
:::

### Wichtigste Laborwerte, interaktiver Ensemble-Explorer und Übergang zu Vorlesung 06

Abbildung 14 faßt das Modell-Ranking aller zehn Varianten (links) und die **Feature Importance** unseres Random Forest (rechts) visuell zusammen. Mit klarem Abstand wichtigstes Merkmal im Modell sind die **Thrombozyten (21,6 %)**, gefolgt von **Leukozyten (12,3 %)**, **Hämatokrit (11,7 %)**, **Erythrozyten (10,2 %)** und dem **Alter (9,8 %)**, während das **Geschlecht (1,8 %)** kaum Einfluß auf die Einweisung hat.

Ein Blick in die Rohdaten bestätigt exakt unsere Beobachtung aus der Logistischen Regression, warum nicht-lineare Baum-Ensembles hier überlegen sind. Bei niedrigen Thrombozyten (< 150 Tsd./µl) müssen **78,2 %** der Patienten stationär aufgenommen werden; im mittleren Normalbereich (200–349 Tsd./µl) fällt die stationäre Quote auf **30,6 %**, steigt bei stark erhöhten Werten (> 450 Tsd./µl: **38,9 %**, ab 600 Tsd./µl sogar **50,0 %**) aber wieder spürbar an (vgl. Abbildung 13). Ebenso sehen wir den Korrelations-Effekt der Feature Importance bestätigt: Die sechs biologisch eng gekoppelten Spalten des roten Blutbilds teilen ihren großen gemeinsamen Beitrag von rund 55 % auf sechs Einzelbalken zwischen 7,7 % und 11,7 % auf.

:::slides-and-book{minutes="3.5" subtitle="Modell-Ranking & wichtigste Merkmale" title="Vergleich der Test-Genauigkeit & wichtigste Blutwerte im Random Forest"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/05-krankenhaus-case-study.png" alt="Zweiteiliges Balkendiagramm auf dem Krankenhaus-Datensatz: Links das horizontale Ranking der Test-Genauigkeit aller zehn Modellvarianten von der Mehrheits-Baseline bei 59,6 % über den unbegrenzten Einzelbaum (66,1 %, rot), Naive Bayes (68,7 %), Logistische Regression (71,7 %), k-NN mit k=11 (73,6 %), Einzelbaum Tiefe 5 (73,9 %), SVM (74,9 %), HistGradientBoosting (75,2 %) und Gradient Boosting (75,8 %) bis zum Random Forest mit 76,0 %; rechts die Feature Importance des Random Forest mit Thrombozyten an der Spitze (21,6 %), gefolgt von Leukozyten (12,3 %), Hämatokrit (11,7 %), Erythrozyten (10,2 %), Alter (9,8 %) bis Geschlecht (1,8 %)" />
<span class="ml-caption">Abbildung 14: Links der Test-Vergleich aller zehn Modellvarianten auf 1.324 Patienten; rechts der relative Entscheidungsbeitrag (<em>Feature Importance</em>) der zehn Merkmale im Random Forest [@sadikin2020ehr; @breiman2001randomforest].</span>
</div>

> Wichtigste Merkmale im Random Forest sind **Blutplättchen (Thrombozyten, 21,6 %)**, **weiße Blutkörperchen (Leukozyten, 12,3 %)** und **Hämatokrit (11,7 %)**, während das **Geschlecht (1,8 %)** für die Einweisungsentscheidung kaum eine Rolle spielt.
<!-- notes -->
Rechts das Balkendiagramm konkret ablesen: Thrombozyten stehen mit 21,6 % klar an der Spitze (weil zu wenig wie zu viel Blutplättchen kritisch sind), danach folgen Entzündungsabwehr (Leukozyten 12,3 %) und die sechs eng verwandten Werte des roten Blutbilds.
:::

Im zweiten interaktiven Labor können Sie direkt auf allen **4.412 Patientenakten** testen, wie sich beim Einzelbaum ab Tiefe 5 die Overfitting-Schere öffnet (**Modus A**) und wie Random Forest sowie Gradient Boosting ab einem einzigen Baum ($B = 1$) mit wachsender Baumzahl stabil zulegen (**Modus B**):

:::marimo{title="Labor 2: Baumtiefe & Ensemble-Effekt auf 4.412 Patienten" source="/notebooks/marimo/05_baumtiefe_und_ensembles.py" description="Modus A: Steuern Sie die Baumtiefe max_depth (1 bis 20) für Einzelbaum vs. Random Forest auf krankenhaus.csv. Modus B: Vergleichen Sie Random Forest und Gradient Boosting ab der Einzelbaum-Baseline B = 1 bis B = 200."}
:::

Damit schließt unsere Case Study mit einer wichtigen Warnung für den verantwortungsvollen KI-Einsatz: Obwohl Random Forest und Gradient Boosting die Mehrheits-Baseline um über 16 Prozentpunkte schlagen, übersieht selbst der Random Forest bei `rf.predict()` (Standardgrenze 0,50) noch **35,3 % der stationär behandlungsbedürftigen Patienten** (189 von 535 Fällen im Testset). Einen akut kranken Menschen nach Hause zu schicken wiegt medizinisch jedoch viel schwerer als eine vorsorgliche Zweituntersuchung. Wie wir diese beiden Fehlerarten in einer **Konfusionsmatrix** sauber trennen und über den **Schwellenwert $\tau$** gezielt steuern, klären wir nächste Woche in [Vorlesung 06](/06-modell-evaluation/).

:::slides-only{minutes="2.5" subtitle="Kritische Einordnung & Brücke zu VL 06"}
### Warum 76 % Genauigkeit allein in der Klinik noch nicht ausreichen
<div class="ml-cols">
<div class="ml-card">
<strong>1. Fehlende Informationen im Datensatz</strong>
<ul>
<li>Ein kleines Blutbild zeigt keinen Knochenbruch, keine Atemnot und kein auffälliges EKG.</li>
<li>Für gleichzeitig &gt; 90 % Accuracy <em>und</em> Recall bräuchte man vor allem <strong>zusätzliche klinische Merkmale</strong> (Vitaldaten, Diagnosegrund), nicht bloß komplexere Algorithmen.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Ungleiche Fehlerkosten bei Schwelle 0,50</strong>
<ul>
<li>Mit <code>rf.predict()</code> (Schwelle 0,50) erkennt der Random Forest 64,7 % der stationären Fälle, <strong>übersieht aber 35,3 % (189 kranke Patienten!)</strong>.</li>
<li>Einen Notfall heimschicken ist viel schlimmer als ein Zusatz-Check → <strong>Schwellenwert auf τ = 0,30 senken (82,6 % Recall) in Vorlesung 06!</strong></li>
</ul>
</div>
</div>

> **Überleitung zu Vorlesung 06:** Unsere Baum-Ensembles liefern starke Wahrscheinlichkeiten (ROC-AUC = 0,815); nächste Woche lernen Sie, wie man daraus unter realen **Fehlerkosten** sichere Entscheidungen ableitet!
<!-- notes -->
Direkter Brückenschlag zu Woche 6: Heute ging es darum, wie Modelle aus Tabellendaten möglichst gute Wahrscheinlichkeiten lernen. Nächste Woche geht es darum, wie man Modelle verläßlich prüft, Datenlecks verhindert und den Schwellenwert nach realen Fehlerkosten einstellt!
:::

*Zum eigenständigen Nachprogrammieren der vollständigen Krankenhaus-Fallstudie stehen Ihnen die Begleit-Notebooks unter [`05_krankenhaus_klassifikation.ipynb`](/notebooks/exercises/05_krankenhaus_klassifikation.ipynb) (Übung) sowie [`05_krankenhaus_klassifikation_loesung.ipynb`](/notebooks/solutions/05_krankenhaus_klassifikation_loesung.ipynb) (Lösung) zur Verfügung.*

---

## Zusammenfassung

*Stufe 2: Entscheidungs-Kompaß für die Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Zusammenfassung & Ausblick
## Entscheidungs-Kompaß, TabPFN & Vorschau auf Vorlesung 06
:::

### Entscheidungs-Kompaß für die Praxis: Welcher Klassifikator wann?

Für eigene Klassifikationsprojekte auf tabellarischen Daten hat sich in Wissenschaft und Praxis dieser gestufte **Entscheidungs-Kompaß** bewährt:

| Ihre Projektsituation | Empfohlene erste Wahl | Pflicht-Vorbereitung & wichtigster Fallstrick |
|---|---|---|
| **0. Vor jedem Modellbau (immer!)** | `DummyClassifier(strategy="most_frequent")` auf stratifiziertem Split (`stratify=y`) | Liefert die Mindestlatte der häufigsten Klasse (z. B. 59,6 %), die strenger ist als 50 % Münzwurf. |
| **1. Schnelle Referenz & direkt lesbare Wirkrichtungen** | **Logistische Regression** (`LogisticRegression`) [@cox1958logistic] | `StandardScaler()` in `Pipeline` zwingend; übersieht ohne Zusatzmerkmale beidseitige Risikoschwellen. |
| **2. Einfaches Regelwerk zum Ausdrucken und Diskutieren** | **Flacher Entscheidungsbaum** (`max_depth=3..5`) [@breiman1984cart] | Keine Skalierung nötig; **niemals** unbegrenzt (`max_depth=None`) nutzen, sonst sofortiges Auswendiglernen! |
| **3. Robuster Standard auf tabellarischen Daten (wenig Tuning)** | **Random Forest** (`n_estimators >= 200`) [@breiman2001randomforest] | Keine Skalierung nötig, parallelisierbar; Feature Importance bei korrelierten Spalten umsichtig lesen. |
| **4. Höchste Genauigkeit auf mittleren bis großen Tabellen** | **Gradient Boosting** (`HistGradientBoosting`, `LightGBM`, `XGBoost`) [@chen2016xgboost; @ke2017lightgbm] | Kleine Lernrate (0,03–0,10), flache Bäume (`max_depth=3..6`) und *Early Stopping* kombinieren. |
| **5. Sehr wenig Daten / Wortzähl-Texte vs. glatte Geometrie** | **Naive Bayes** (Text/wenig Daten) [@maron1961indexing; @hand2001naivebayes] bzw. **SVM mit RBF-Kernel** ($n < 30.000$) [@boser1992optimalmargin; @cortes1995svm] | Naive Bayes meidet man bei stark korrelierten Meßspalten; SVM verlangt `StandardScaler` sowie Tuning von `C` und `gamma`. |

:::slides-only{minutes="3" subtitle="Zusammenfassung · Für die Praxis"}
### Entscheidungs-Kompaß: Welcher Klassifikator für Ihre Tabelle?

| Situation / Ziel | Erste Wahl | Worauf Sie achten müssen |
|---|---|---|
| **0. Pflichtstart immer** | `DummyClassifier` (`stratify=y`) | Häufigste Klasse als Mindestlatte (strenger als 50 %!) |
| **1. Schnelle Referenz** | **Logistische Regression** [@cox1958logistic] | `StandardScaler` Pflicht; erkennt keine U-Schwellen |
| **2. Regeln auf Papier** | **Flacher Baum** (`max_depth=3..5`) | Ungebremst sofortiges Auswendiglernen (100 % Train) |
| **3. Robuster Allrounder** | **Random Forest** (200+ Bäume) [@breiman2001randomforest] | Keine Skalierung; gleichgewichtete Abstimmung senkt Varianz |
| **4. Höchste Genauigkeit** | **Gradient Boosting** (`HistGB` / `XGBoost`) | Kleine Lernrate $\eta$ + flache Tiefe + *Early Stopping* |

> **Bewährter Praxis-Ablauf auf tabellarischen Daten:** `DummyClassifier` $\rightarrow$ Logistische Regression (skaliert) $\rightarrow$ Random Forest / `HistGradientBoosting`!
<!-- notes -->
Mit dieser kompakten Tabelle haben die Studierenden einen klaren Fahrplan für ihre eigene Projektarbeit: Zuerst Baseline, dann lineare Referenz, dann Baum-Ensemble!
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus & Vorschau auf Vorlesung 06*

Zwei aktuelle Entwicklungen führen direkt über unsere heutigen Baum-Ensembles hinaus:
- **Tabular Foundation Models (`TabPFN`, Noah Hollmann, Frank Hutter et al., *Nature* 2025 [@hollmann2025tabpfn]):** Herkömmliche neuronale Netze starten auf jeder neuen kleinen Tabelle bei null und verlieren dort oft an Rauschen oder irrelevanten Spalten [@grinsztajn2022tabular]. Ein Forschungsteam um die Universität Freiburg ging deshalb einen neuen Weg: Es trainierte einen **Transformer** (die Architektur hinter modernen Sprachmodellen, [Vorlesung 10](/10-sequenzen-transformer-llm/)) einmalig vorab auf **Millionen künstlich erzeugter Tabellendatensätze** mit verschiedensten Schwellenwerten, Ausreißern und fehlenden Einträgen. Übergibt man diesem vortrainierten Modell (`TabPFN v2`) eine neue Tabelle mit bis zu 10.000 Zeilen, liefert es **in rund einer Sekunde ohne klassisches Nachtrainieren** Vorhersagen, die auf kleinen Tabellen oft sogar aufwendig getunte `XGBoost`-Ensembles übertreffen. Auf sehr großen Tabellen mit hunderttausenden Zeilen oder strengen Echtzeit-Vorgaben bleiben `LightGBM` und `XGBoost` dagegen weiterhin führend.
- **Automatisierte Modellkombination (*AutoML*, z. B. `AutoGluon` [@erickson2020autogluon] und `FLAML` [@wang2021flaml]):** In Produktivsystemen kombiniert man heute häufig automatisch ein `LightGBM`-, ein `XGBoost`-, ein `RandomForest`- und ein lineares Modell in einer übergeordneten Abstimmung (*Stacking* nach **David H. Wolpert, 1992** [@wolpert1992stacked]).
- **Vorschau auf [Vorlesung 06 (Modell-Evaluation, Generalisierung & Fallstricke in der Praxis)](/06-modell-evaluation/):** Nächste Woche lösen wir genau das Dilemma aus unserer Notaufnahme-Studie auf. Sie lernen, Fehlerarten in der **Konfusionsmatrix** (*Precision, Recall, Spezifität, F1, ROC-AUC*) sauber zu trennen und den **Entscheidungsschwellenwert $\tau$** gezielt nach realen **Fehlerkosten** einzustellen. Zudem sichern Sie Modelle per **k-Fold Cross-Validation** gegen **Data Leakage** ab und berechnen mit dem **Satz von Bayes** (*Prävalenz-Falle*), warum selbst ein Test mit „99 % Genauigkeit“ bei seltenen Ereignissen überwiegend Fehlalarme liefern kann.

:::slides-only{minutes="3" subtitle="Forschung & Vorschau VL 06"}
### Ausblick: Tabular Foundation Models (`TabPFN`) & Vorlesung 06
<div class="ml-cols">
<div class="ml-card">
<strong>Aktuelle Forschung: TabPFN (<em>Nature</em>, 2025) [@hollmann2025tabpfn]</strong>
<ul>
<li>Einmalig auf <strong>Millionen künstlicher Tabellen</strong> vortrainierter Transformer (Universität Freiburg / Prior Labs).</li>
<li>Liefert auf kleinen Tabellen (≤ 10.000 Zeilen) <strong>in ~1 Sekunde</strong> Vorhersagen und übertrifft dort oft sogar getuntes <code>XGBoost</code>.</li>
<li>Ab &gt; 100.000 Zeilen bleiben <strong>LightGBM &amp; XGBoost</strong> der Standard (oft kombiniert per <code>AutoGluon</code> / <code>FLAML</code> [@erickson2020autogluon; @wang2021flaml]).</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche in Vorlesung 06</strong>
<ul>
<li><strong>Warum 99 % Accuracy täuschen können:</strong> Konfusionsmatrix, <strong>Precision vs. Recall</strong>, F1 &amp; ROC-AUC.</li>
<li><strong>Schwellenwert &amp; Fehlerkosten:</strong> Wie senken wir die 35,3 % übersehenen Klinikfälle gezielt ab?</li>
<li><strong>k-Fold Cross-Validation, Data Leakage</strong> &amp; der <strong>Satz von Bayes</strong>!</li>
</ul>
</div>
</div>

> **Fazit zu Vorlesung 05:** Auf tabellarischen Daten bilden **Logistische Regression** (als schnelle Referenz) sowie **Random Forest** und **Gradient Boosting** Ihr stärkstes Modell-Fundament; in **Vorlesung 06** lernen Sie, diese Modelle fehlerfrei zu bewerten!
<!-- notes -->
Runder Abschluß: Von Fix/Hodges (1951), Cox (1958) und Boser/Guyon/Vapnik (1992) über Breiman (1984/2001) und XGBoost/LightGBM bis zum Freiburger Nature-Paper TabPFN (2025). Nächste Woche schließen wir Teil II mit der Evaluation ab!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

**Stufe 1: Verständnisfragen (ohne Code beantwortbar)**

1. Ein Teammitglied trainiert auf einem Datensatz zur Kreditkartenbetrugserkennung (in dem 99,2 % aller Zahlungen regulär sind) ein Modell und freut sich über **99,0 % Test-Accuracy**. Warum sollten Sie sofort nachhaken, und welchen Vergleichswert prüfen Sie als erstes?
2. Warum benötigt eine `LogisticRegression` oder `SVC(kernel="rbf")` vor dem Training zwingend einen `StandardScaler()`, während ein `DecisionTreeClassifier` oder `RandomForestClassifier` exakt dieselben Entscheidungen trifft, egal ob eine Spalte *Monatsgehalt in Euro* oder *Monatsgehalt in Tausend Euro* heißt?
3. Erklären Sie den Unterschied zwischen **Random Forest (Bagging)** und **Gradient Boosting**: Warum nutzt der Random Forest typischerweise *tiefe* Einzelbäume in gleichgewichteter Abstimmung, Gradient Boosting dagegen *flache* Bäume (`max_depth=3..5`) mit einer kleinen Lernrate $\eta$?

**Stufe 2: Anwendungs- und Interpretationsaufgaben**

4. Im Krankenhaus-Vergleich erzielte ein unbegrenzter Entscheidungsbaum 100,0 % Trainings-Genauigkeit und 66,1 % Test-Genauigkeit; ein Random Forest aus 200 ebenso tiefen Bäumen hatte ebenfalls 100,0 % Trainings-Genauigkeit, erreichte im Test aber **76,0 %**. Warum bricht der Random Forest auf neuen Fällen nicht wie der Einzelbaum ein, und welche Rolle spielt dabei die zufällige Spaltenauswahl $m \approx \sqrt{p}$ pro Knoten?
5. Öffnen Sie **Labor 1** (`notebooks/marimo/05_klassifikation_entscheidungsgrenzen.py`), schalten Sie auf **„2. Krankenhaus 2D (Thrombozyten/Leuko.)“** um und vergleichen Sie **Logistische Regression**, **Entscheidungsbaum (Tiefe 12)** und **Random Forest** (B = 1 gegen B = 35). Warum kann die gerade Linie der Logistischen Regression die stationären Fälle bei sehr niedrigen Thrombozyten *und* stark erhöhten Werten nicht gleichzeitig sauber abtrennen?

**Stufe 3: Vertiefungs-Challenge (Transfer auf Mammographie-Daten)**

6. Öffnen Sie [`05_krankenhaus_klassifikation.ipynb`](/notebooks/exercises/05_krankenhaus_klassifikation.ipynb) (oder laden Sie ergänzend den klassischen *UCI Mammographic Masses*-Datensatz zur Brustkrebs-Abklärung von **Matthias Elter et al., 2007** [@elter2007mammographic] mit den Merkmalen BI-RADS, Alter, Form, Rand und Dichte). Vergleichen Sie `HistGradientBoostingClassifier` direkt auf Daten **mit fehlenden Werten (`NaN`)** gegen eine `Pipeline` aus `SimpleImputer(strategy="median")`, `StandardScaler()` und `LogisticRegression()`. Welches Verfahren erzielt den höheren ROC-AUC, und welche Merkmale sind am wichtigsten?

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
- **Zu 1:** Ein simpler `DummyClassifier(strategy="most_frequent")`, der jede Zahlung ungeprüft als regulär (0) einstuft, erreicht bereits **99,2 % Accuracy**, erkennt aber 0 % aller Betrugsfälle! Mit 99,0 % liegt das Modell des Teammitglieds sogar *unter* dieser Mehrheits-Baseline.
- **Zu 2:** Regularisierte lineare Modelle und RBF-Kernel-Abstände hängen direkt von der Zahlengröße der Achsen ab (1.000 € Differenz überdeckt 1 Jahr Altersunterschied). Ein Entscheidungsbaum prüft dagegen nur die Reihenfolge innerhalb einer einzelnen Spalte: Die Gruppe *Gehalt > 3.500 €* enthält exakt dieselben Personen wie *Gehalt_in_Tsd > 3,5* (Gini-Unreinheit und Baumstruktur bleiben identisch).
- **Zu 3:** Beim **Random Forest** wird parallel und gleichgewichtet gemittelt: Das Mitteln unabhängiger Bäume verringert Zufallsschwankungen (**Varianz**), kann aber keine zu grobe Grundform korrigieren; daher darf jeder Einzelbaum tief wachsen. Beim **Gradient Boosting** werden Bäume **nacheinander aufaddiert**, um Restfehler Schritt für Schritt abzubauen; wären die Bäume tief und $\eta$ groß, würde schon der erste Baum die Zufälle im Training auswendig lernen.
- **Zu 4:** Im Einzelbaum bestimmt ein einziger zufälliger Ausreißer-Ast die Vorhersage. Im Random Forest erhält jeder Baum andere Bootstrap-Zeilen *und* pro Knoten nur $\sqrt{p} \approx 3$ zufällige Spalten: Dadurch liegen die Zufallsfehler der 200 Bäume an verschiedenen Stellen und gleichen sich in der Abstimmung weitgehend aus, während das echte klinische Signal stabil bleibt.
- **Zu 5:** Sowohl sehr niedrige Thrombozyten (links) als auch hohe Leukozyten/Thrombozyten (oben/rechts) sprechen für eine stationäre Aufnahme, während unauffällige Fälle dazwischen liegen. Eine Gerade teilt die Fläche nur einmal gerade durch; der tiefe Einzelbaum (Tiefe 12) bzw. ein einzelner Zufallsbaum (B = 1) zerfällt in viele kleine Rausch-Rechtecke (*Overfitting*), während der Random Forest mit B = 35 Bäumen den Risikobereich ruhig umrandet.
- **Zu 6:** `HistGradientBoostingClassifier` lernt an jedem Knoten automatisch mit, welchem Ast fehlende Werte (`NaN`) zugeordnet werden sollten, und übertrifft auf gemischten medizinischen Tabellen mit fehlenden Einträgen eine median-imputierte Logistische Regression im ROC-AUC typischerweise um 3 bis 5 Prozentpunkte (auf unseren 10-%-NaN-Krankenhausdaten 0,795 gegenüber 0,760).
:::

---

## Literatur und weitere Links

*Stufe 2/3: Primärquellen, Standardwerke & interaktive Ressourcen*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **G. James, D. Witten, T. Hastie, R. Tibshirani & J. Taylor (2023), *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Kapitel 4 (*Classification*) & Kapitel 8 (*Tree-Based Methods*) [@james2023islp]:** Kostenlos als PDF auf [statlearning.com](https://www.statlearning.com/) verfügbar; erklärt Logistische Regression, Naive Bayes, Entscheidungsbäume, Bagging, Random Forests und Boosting anschaulich und mit direkt ausführbarem Python-Code.
- **L. Breiman (2001), *Random Forests* [@breiman2001randomforest] & T. Chen, C. Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* [@chen2016xgboost]:** Zwei der einflußreichsten Originalarbeiten des maschinellen Lernens; Breimans Artikel liest sich gut zugänglich und zeigt klar, wie Varianz und Unabhängigkeit zwischen Bäumen zusammenspielen.
- **L. Grinsztajn, E. Oyallon & G. Varoquaux (2022), *Why do tree-based models still outperform deep learning on tabular data?* [@grinsztajn2022tabular]:** Empfehlenswerte Lektüre für alle, die die drei strukturellen Gründe für die Stärke baumbasierter Ensembles auf tabellarischen Daten im Original nachlesen möchten (frei auf arXiv zugänglich).
- **N. Hollmann, S. Müller, L. Purucker, F. Hutter et al. (2025), *Accurate predictions on small data with a tabular foundation model (TabPFN)* [@hollmann2025tabpfn]:** Zeigt anschaulich, wie vortrainierte Transformer-Modelle nun auch für kleinere tabellarische Datensätze nutzbar werden.

### Weitere geprüfte Links

- **R2D3: Visuelle, scrollbare Einführung in Entscheidungsbäume (auf Deutsch):** [https://r2d3.us/visuelle-einfuehrung-ins-maschinelle-lernen-teil-1/](https://r2d3.us/visuelle-einfuehrung-ins-maschinelle-lernen-teil-1/)
- **MLU-Explain (Amazon Machine Learning University): Interaktive Artikel zu Logistic Regression, Decision Trees & Random Forest:** [https://mlu-explain.github.io/](https://mlu-explain.github.io/)
- **Offizielle `scikit-learn`-Dokumentation zu Ensembles & `HistGradientBoostingClassifier`:** [https://scikit-learn.org/stable/modules/ensemble.html](https://scikit-learn.org/stable/modules/ensemble.html)
- **Originaldatensatz der Case Study (*EHR Dataset for Patient Treatment Classification*, CC BY 4.0):** [https://doi.org/10.17632/7kv3rctx7m.1](https://doi.org/10.17632/7kv3rctx7m.1)
