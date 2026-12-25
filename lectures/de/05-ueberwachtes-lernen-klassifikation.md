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

In [Vorlesung 04](/04-ueberwachtes-lernen-regression/) haben wir gelernt, wie ein überwachtes Modell aus historischen Beispielen $(X, y)$ eine Vorhersageformel für **stetige Zahlenwerte** ($y \in \mathbb{R}$) berechnet, etwa einen Immobilienpreis in Dollar oder eine Fahrzeit in Minuten, bei denen die genaue Größe der Abweichung zählt. Doch viele wichtige Entscheidungen im Alltag, in der Medizin, in der Psychologie und in der Wirtschaft verlangen am Ende keine beliebige Kommazahl, sondern ein **klares Urteil zwischen diskreten, das heißt endlich vielen (abzählbaren) Kategorien** ($y \in \{0, 1, \dots, K-1\}$):

- **Notaufnahme und klinische Ersteinschätzung:** Muß eine Patientin anhand ihrer Blutwerte und ihres Alters **stationär aufgenommen** werden (`1`), oder genügt eine **ambulante Behandlung** (`0`) [@sadikin2020ehr]? Genau diesen medizinischen Anwendungsfall werden wir heute in unserer Case Study auf 4.412 Patientenakten Schritt für Schritt modellieren.
- **Zahlungsverkehr und Betrugserkennung:** Wenn Sie im Ausland mit Ihrer Karte bezahlen, entscheidet ein Modell in wenigen Dutzend Millisekunden zwischen *regulärer Zahlung* (`0`) und *Kreditkartenbetrug: Karte sperren* (`1`).
- **Kommunikation und Studium:** Ihr E-Mail-Postfach trennt laufend *wichtige Nachrichten* von *Spam und Phishing*; Hochschulen und Beratungsstellen nutzen Frühwarnmodelle auf Studienverlaufsdaten, um *abbruchgefährdete Studierende* rechtzeitig zu unterstützen.
- **Kreditvergabe, Personal und Kundenbindung:** Ob ein Kreditantrag bewilligt wird, ob ein Abonnent im nächsten Monat kündigt (*Churn Prediction*) oder in welche Risikostufe ein Versicherungsfall fällt: Überall dort liegt ein **Klassifikationsproblem (*Classification*)** vor [@james2023islp].

:::slides-only{minutes="3" subtitle="Motivation & Alltagsrelevanz"}
### Von Zahlen zu Entscheidungen: Wo Klassifikation Ihren Alltag steuert
- **Rückblick VL 04 (Regression):** Vorhersage einer **stetigen Zahl** $y \in \mathbb{R}$ (Mietpreis, Lieferzeit), bei der die **Größe des Abstands zählt** (`10 €` Fehler ist viel besser als `500 €` Fehler).
- **Heute in VL 05 (Klassifikation):** Einteilung in **diskrete (endlich viele) Kategorien** $y \in \{0, 1, \dots\}$ samt Wahrscheinlichkeit:
  - **Klinik & Medizin:** Stationäre Aufnahme (`1`) oder ambulante Behandlung (`0`) aus Laborwerten [@sadikin2020ehr]?
  - **Finanzen & Sicherheit:** Echte Kartenzahlung oder Betrugsversuch in Millisekunden erkennen.
  - **Alltag & Hochschule:** Spam- und Phishing-Filter; Frühwarnsysteme gegen Studienabbruch.
  - **Wirtschaft:** Kreditwürdigkeit, Kundenabwanderung (*Churn*) oder Qualitätsprüfung in der Produktion.

> Während Regression fragt *„Wie viel?"*, beantwortet Klassifikation die Frage *„Welche Kategorie, und mit welcher Wahrscheinlichkeit?"*
<!-- notes -->
Mit einer Alltagssituation einsteigen: Jede und jeder im Hörsaal hat heute morgen schon mehrere Klassifikatoren ausgelöst (Spam-Filter im Postfach, Entsperrung am Smartphone, Betrugsprüfung beim kontaktlosen Bezahlen). Wichtig beim Kontrast zu VL 04: Bei Regression zählte der numerische Abstand in Euro oder Minuten; bei Klassifikation gibt es kein „halb schwanger" oder „fast zwischen Katze und Hund", sondern diskrete Klassen und Wahrscheinlichkeiten!
:::

Zugleich räumt dieses fünfte Kapitel mit einem verbreiteten Irrtum auf. Wer heute Berichte über Künstliche Intelligenz liest, gewinnt leicht den Eindruck, tiefe neuronale Netze hätten alle älteren Verfahren abgelöst. Für Bilder, Audio und Sprache trifft das tatsächlich zu (**Part III & IV** ab [Vorlesung 07](/07-neuronale-netze/)). Sobald Daten jedoch als **strukturierte Tabelle mit Zeilen und fachlich benannten Spalten** (*tabellarische Daten*) vorliegen, zeigt die Forschung ein anderes Bild: Dort sind **baumbasierte Ensemble-Verfahren**, insbesondere **Random Forests** [@breiman2001randomforest] und **Gradient Boosting** (`XGBoost`, `LightGBM`, `HistGradientBoosting`) [@chen2016xgboost; @ke2017lightgbm], bis heute der praktische Standard und übertreffen tiefe neuronale Netze auf typischen Tabellengrößen regelmäßig in Genauigkeit, Trainingsgeschwindigkeit und Robustheit [@grinsztajn2022tabular].

Wie sich die Verfahren der letzten drei Wochen und unsere heutigen Klassifikatoren in eine gemeinsame Übersicht einfügen, zeigt das Auswahlschema nach **Stefan Gröner und Stephanie Heinecke (2019)** [@groener2019kollege]:

:::slides-and-book{minutes="3" subtitle="Methoden-Landkarte"}
#### Welcher Algorithmus wofür? Einordnung in den Gesamtkurs
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/diagrams/05-algorithmen-kompass.drawio.svg" class="ml-book-tall" alt="Entscheidungsdiagramm zur Algorithmenauswahl nach Gröner und Heinecke: Ohne gelabelte Daten führen die Pfade zu Clustering und Dimensionsreduktion; mit gelabelten Daten verzweigt der Pfad je nach numerischer Vorhersage zur Regression oder bei Kategorien zur Klassifikation mit Logistischer Regression, Entscheidungsbaum, Naive Bayes, k-NN, Stützvektormaschine und Entscheidungsbaum-Ensembles" style="max-height:192px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Eigene Darstellung</strong> nach S. Gröner &amp; S. Heinecke, <em>Kollege KI</em> (2019) [@groener2019kollege].</span>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Unser Weg durch die Landkarte</strong>
<ul>
<li><strong>Ohne Labels y (VL 03):</strong> Clustering &amp; PCA; <strong>Zahl y (VL 04):</strong> Regression.</li>
<li><strong>Kategorie y (heute, VL 05):</strong> Der gesamte Zweig <strong>Klassifikation</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Zwei Pole bei tabellarischen Daten</strong>
<ul>
<li><strong>Einfach &amp; lesbar:</strong> Logistische Regression, flacher Entscheidungsbaum.</li>
<li><strong>Höchste Genauigkeit:</strong> Baum-Ensembles (<em>Random Forest</em>, <em>Boosting</em>) [@grinsztajn2022tabular].</li>
</ul>
</div>
</div>
</div>

> **Roter Faden:** Von der **Logistischen Regression** über den visuellen Vergleich der wichtigsten Klassifikationsalgorithmen bis zu **Random Forest & Gradient Boosting**.
<!-- notes -->
Links das bekannte Übersichtsdiagramm aus den Originalfolien zeigen: Die Studierenden sehen auf einen Blick, wie VL 03 (grauer Kasten oben links), VL 04 (Regression oben rechts) und VL 05 (Klassifikation unten) zusammengehören.
:::

Nach diesem fünften Kapitel können Sie:
1. Erklären, wie die **Sigmoid-Funktion** unsere lineare Gleichung $w^\top x + b$ aus Vorlesung 4 in eine Wahrscheinlichkeit zwischen `0` und `1` übersetzt (**Logistische Regression**), warum dort **Kreuzentropie (*Log-Loss*)** statt MSE minimiert wird und woran rein lineare Trennlinien scheitern.
2. **Sieben zentrale Klassifikationsalgorithmen** (**Logistische Regression**, **Naive Bayes**, **k-NN**, **Support Vector Machine**, **Entscheidungsbaum**, **Random Forest** und **Gradient Boosting**) anhand ihrer **Trennlinien und Entscheidungsbereiche im Diagramm**, ihrer Skalierungsanforderungen sowie ihrer Stärken und Schwächen vergleichen.
3. Nachvollziehen, nach welchem Prinzip ein **Entscheidungsbaum (*Decision Tree*)** Schritt für Schritt die beste Ja/Nein-Frage für eine Einteilung auswählt und warum zu viele Einteilungen nicht gut sind („Auswendiglernen" / *Overfitting*).
4. Die beiden großen Prinzipien des **Ensemble-Lernens** voneinander abgrenzen: **Bagging $\rightarrow$ Random Forest** (parallele, gleichgewichtete Zufallsbäume senken die Streuung / Varianz) gegen **Boosting $\rightarrow$ Gradient Boosting / XGBoost / LightGBM** (sequentielle Bäume lernen gezielt die Restfehler der Vorgänger).
5. Auf einem veröffentlichten anonymisierten Krankenhaus-Datensatz (`krankenhaus.csv`, 4.412 Patientenakten) eine vollständige Klassifikations-Pipeline inklusive **stratifiziertem Split**, **Mehrheitsklassen-Baseline** und **Merkmalswichtigkeit (*Feature Importance*)** umsetzen und kritisch beurteilen, warum die bloße Gesamt-Trefferquote (*Accuracy*) bei medizinischen Entscheidungen täuschen kann.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## Wahrscheinlichkeiten, Entscheidungsgrenzen & Vergleichsmaßstab (Baseline)
:::

### Klassen, Wahrscheinlichkeiten, Datenaufteilung und die Mehrheitsklassen-Baseline

In der Klassifikation nimmt die Zielvariable $y$ endlich viele diskrete Werte an. Bei genau zwei Ausprägungen sprechen wir von **binärer Klassifikation** ($y \in \{0, 1\}$, etwa `0 = ambulant`, `1 = stationär`), bei drei oder mehr Kategorien von **Mehrklassen-Klassifikation** (*Multiclass Classification*, etwa zehn Handschriftziffern `0` bis `9` oder drei Pflanzenarten).

Ein zentraler Grundgedanke gleich zu Beginn: **Moderne Klassifikatoren geben intern nicht sofort eine nackte Klassenzahl `0` oder `1` aus, sondern schätzen zuerst eine Wahrscheinlichkeit** $\hat{p}_i = P(y_i = 1 \mid x_i)$ zwischen `0` (`0 %`) und `1` (`100 %`). Erst im zweiten Schritt ordnet ein **Entscheidungsschwellenwert $\tau$ (*Decision Threshold*, Standard $\tau = 0{,}50$)** den Fall einer konkreten Klasse zu (`Klasse 1`, falls $\hat{p}_i \ge \tau$, sonst `Klasse 0`). Dieser Zwischenschritt ist in der Praxis enorm hilfreich: Eine Notaufnahme bewertet eine geschätzte Einweisungswahrscheinlichkeit von `0,96` anders als einen Grenzfall mit `0,51`, und in [Vorlesung 06](/06-modell-evaluation/) werden wir diesen Schwellenwert $\tau$ gezielt anpassen, sobald ein übersehener Krankheitsfall schwerer wiegt als eine vorsorgliche Nachuntersuchung.

Vor jedem Training gelten zwei methodische Grundlagen für die Datenaufteilung und den Vergleichsmaßstab:

1. **Stratifizierter Train/Test-Split (`stratify=y`) und die Wahl des Teilungsverhältnisses:**
   Beim Aufteilen in Trainings- und Testmenge sorgt der Parameter `stratify=y` dafür, daß das Verhältnis der Klassen in beiden Teilen gleich bleibt (z. B. jeweils `40,4 %` stationäre Fälle in Training und Test). Zwei häufige Praxisfragen gehören direkt dazu:
   - *Wann wählt man `70 : 30` (bzw. `60 : 20 : 20`), wann `80 : 20` oder `95 : 5`?* Das hängt vor allem von der **Gesamtzahl der Datenzeilen** ab: Bei kleineren bis mittleren Tabellen (`500` bis `10.000` Zeilen, wie unseren `4.412` Patientenakten) nutzt man **`70 : 30` oder `80 : 20`** (bzw. **`60 : 20 : 20`**, wenn zusätzlich eine eigene Validierungsmenge für das Einstellen von Hyperparametern gebraucht wird), damit im Testset genügend Fälle jeder Klasse für eine verläßliche Bewertung liegen. Hat ein Konzern oder ein Deep-Learning-Projekt dagegen **`1.000.000` Zeilen**, genügen oft **`95 : 5` oder `98 : 2`**, weil selbst `2 %` bereits `20.000` Testfälle umfassen.
   - *Was tut man, wenn man den wahren Klassenanteil in der Realität gar nicht genau kennt?* In der Regel ist der vorliegende Datensatz Ihre beste Schätzung der Realität; `stratify=y` stellt dann sicher, daß Trainings- und Testmenge fair vergleichbar aus derselben Verteilung stammen. Wurde der Datensatz jedoch **bewußt künstlich zusammengestellt** (z. B. je `500` Betrugsfälle und `500` normale Zahlungen für das Training, obwohl Betrug im echten Alltag nur `0,2 %` aller Zahlungen ausmacht), darf das Testset **nicht** künstlich bei `50 : 50` bleiben, sondern muß die echte Alltagsquote widerspiegeln (oder die geschätzten Wahrscheinlichkeiten müssen nachträglich auf die reale Grundquote umgerechnet werden, siehe **Vorlesung 6**).

2. **Münzwurf (`50 %`) vs. Mehrheitsklassen-Baseline (`DummyClassifier`):**
   Wie gut ist pures Raten bei zwei Klassen? Wer **völlig ohne Blick in die Daten eine faire Münze wirft**, liegt bei zwei Kategorien tatsächlich im Schnitt zu **`50,0 %`** richtig. Sobald die beiden Klassen in den Daten aber **ungleich häufig** vorkommen, gibt es eine noch simplere Strategie, die jedes echte Machine-Learning-Modell schlagen muß: die **Mehrheitsklassen-Baseline (*Majority-Class Baseline*)**. Sind in unserem Krankenhaus-Datensatz `59,6 %` aller Patienten ambulant (`0`) und `40,4 %` stationär (`1`), erreicht ein Programm, das ohne einen Blick auf die Blutwerte immer nur die häufigste Trainingsklasse vorhersagt (*„alle ambulant"*), bereits **`59,6 %` Trefferquote (*Accuracy*)** (und bei `99 %` legitimen Kartenzahlungen sogar `99,0 %`!). Deshalb ist nicht `50 %`, sondern immer der **Anteil der häufigsten Klasse** die wahre Mindestlatte [@james2023islp].

:::slides-only{minutes="3" subtitle="Grundbegriffe & methodische Grundlagen"}
### Was ein Klassifikator schätzt (und die Mindestlatte)
<div class="ml-cols">
<div class="ml-card">
<strong>Wahrscheinlichkeit statt bloßer Klassenzuweisung</strong>
<ul>
<li><strong>Binär:</strong> <code>y ∈ {0, 1}</code> (z. B. <em>ambulant / stationär</em>); <strong>Mehrklassen:</strong> <code>y ∈ {0, …, K−1}</code>.</li>
<li>Modelle schätzen zuerst eine Wahrscheinlichkeit <strong>p = P(y = 1 | x) ∈ [0, 1]</strong>.</li>
<li>Erst ein Schwellenwert (Standard <code>0,50</code>) ordnet daraus <strong>Klasse 0 oder Klasse 1 zu (Klassifikation)</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Aufteilung &amp; Vergleichsmaßstab</strong>
<ul>
<li><strong>Stratifizierter Split (<code>stratify=y</code>):</strong> Gleiche Klassenanteile in Train &amp; Test (bei ~4.000 Zeilen typisch <code>70:30</code> oder <code>80:20</code>).</li>
<li><strong>Münzwurf vs. Mehrheits-Baseline:</strong> Blindes Münzwerfen trifft <code>50 %</code>; sind aber <code>59,6 %</code> ambulant, schafft stures <em>„immer Klasse 0"</em> (<code>DummyClassifier</code>) schon <strong>59,6 % Genauigkeit</strong>!</li>
</ul>
</div>
</div>

> **Merksatz:** Beurteilen Sie die Genauigkeit (*Accuracy*) eines Klassifikators immer im Vergleich zur Häufigkeit der größten Klasse (Mehrheits-Baseline)!
<!-- notes -->
Den Unterschied zwischen 50 % Münzwurf und 59,6 % Mehrheits-Baseline klar betonen: Bei exakt 50:50 verteilten Klassen fallen beide zusammen. Sobald eine Klasse häufiger ist (z. B. 60:40 im Krankenhaus oder 99:1 bei Kreditkartenbetrug), wäre ein Modell mit 58 % bzw. 98 % Accuracy sogar schlechter als der DummyClassifier, der immer nur die häufigste Klasse nennt!
:::

### Zwei Grundideen: Geometrische Trennlinien vs. Wenn-Dann-Regeln

Wie trennt ein Computer nun Klassen anhand von Merkmalen? Stellen Sie sich ein zweidimensionales Koordinatensystem vor: Jedes gemessene Merkmal bildet eine Achse, etwa waagerecht die Blutplättchen (*Thrombozyten*) und senkrecht die weißen Blutkörperchen (*Leukozyten*). Jeder Patient ist ein Punkt in diesem Diagramm, blau für ambulant (`0`) und orange für stationär (`1`). Alle Verfahren dieser Vorlesung folgen einer von zwei Grundideen:

- **Familie A: Geometrische Gleichungen und Abstände (*Logistische Regression, SVM, k-NN*):** Diese Verfahren rechnen direkt mit Koordinaten und Abständen im Diagramm. Eine mathematische Gleichung wie $w_1 x_1 + w_2 x_2 + b = 0$ definiert dabei eine **durchgehende Gerade**, kompliziertere Abstandsfunktionen (wie bei SVM oder k-NN) eine **geschwungene Kurve**, die den Raum in einen „ambulanten" und einen „stationären" Bereich teilt (**Entscheidungsgrenze**, engl. *Decision Boundary*). Weil eine Spalte mit großen Zahlen (z. B. Einkommen in Euro) jede Abstandsmessung dominieren würde, benötigen diese Verfahren zwingend eine **Standardisierung (`StandardScaler`)** aus Vorlesung 3 und 4.
- **Familie B: Wenn-Dann-Entscheidungsbäume (*Decision Tree, Random Forest, Gradient Boosting*):** Ein Entscheidungsbaum rechnet keine schrägen Linien über mehrere Spalten gleichzeitig aus. Stattdessen stellt er nacheinander einfache Schwellenfragen an jeweils **eine einzelne Spalte**: *„Liegen die Thrombozyten unter 145? Falls nein: Liegen die Leukozyten über 12,5?"* Weil jede Frage nur eine Achse bei einem festen Zahlenwert teilt, entsteht im Diagramm ein **senkrechter oder waagerechter Schnitt**, der die Fläche Schritt für Schritt in **rechteckige Bereiche (Boxen)** zerlegt. Da sich die Antwort auf `Alter > 50 Jahre?` nicht ändert, wenn man das Alter in Monaten angibt, benötigen Bäume **keinerlei Skalierung** [@breiman1984cart; @james2023islp]. Stellt ein einzelner Baum jedoch viel zu viele Fragen hintereinander, umzäunt er einzelne Zufallspunkte mit winzigen Mini-Rechtecken (**Auswendiglernen / *Overfitting***); erst die Kombination vieler Bäume (**Ensemble**) löst dieses Problem.

:::slides-only{minutes="3" subtitle="Mentales Modell"}
### Zwei Grundideen: Geometrie vs. Wenn-Dann-Regeln
<div class="ml-cols">
<div class="ml-card">
<strong>Familie A: Geometrie &amp; Abstände</strong><br />
<em>Logistische Regression, SVM, k-NN</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Jedes Merkmal ist eine Koordinatenachse → Gleichungen oder Abstände trennen die Punktwolken durch eine <strong>Gerade oder Kurve</strong>.</li>
<li class="ml-pm-plus">Sehr gut für fließende Übergänge zwischen Gruppen.</li>
<li class="ml-pm-minus"><strong>Skalierungspflicht:</strong> Ohne <code>StandardScaler</code> verzerren große Maßeinheiten den Abstand!</li>
</ul>
</div>
<div class="ml-card">
<strong>Familie B: Wenn-Dann-Entscheidungsbäume</strong><br />
<em>Entscheidungsbaum, Random Forest, Gradient Boosting</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Jede Frage prüft eine Schwelle in <strong>einer Spalte</strong> (z. B. <code>Leukozyten &gt; 12?</code>) → waagerechte &amp; senkrechte Schnitte formen <strong>Rechteck-Bereiche</strong>.</li>
<li class="ml-pm-plus"><strong>Keine Skalierung nötig;</strong> ideal für gemischte Tabellenspalten.</li>
<li class="ml-pm-minus">Ein tiefer Einzelbaum lernt leicht Zufälle auswendig (<strong>Overfitting</strong>) → erst viele kombinierte Bäume (<strong>Ensemble</strong>) lösen das!</li>
</ul>
</div>
</div>

> **Kurzüberblick:** Geometrische Modelle trennen Klassen durch Linien oder Kurven (**Skalierung nötig**); Entscheidungsbäume teilen Daten durch Wenn-Dann-Fragen in Rechteck-Bereiche (**keine Skalierung nötig**).
<!-- notes -->
Diese beiden Bilder an der Tafel oder mit den Händen kurz in die Luft zeichnen: Links eine schräge Linie/Kurve quer durch die Punktwolke, rechts waagerechte und senkrechte Schnitte wie beim Aufteilen eines Grundstücks in rechteckige Parzellen!
:::

---

## Detaillierung

*Stufe 2: Intuition, Mechanik, systematische Schwächen & Python-Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung I: Logistische Regression
## Aus unserer Geraden (VL 04) wird der erste Klassifikator
:::

### Logistische Regression: Sigmoid-Funktion und Kreuzentropie (Log-Loss)

Knüpfen wir direkt dort an, wo **Vorlesung 4** aufgehört hat! Dort berechnete die multiple lineare Regression aus den Merkmalen $x = (x_1, \dots, x_p)$ zunächst eine gewichtete Summe:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b = w^\top x + b$$

Warum können wir diese Gerade nicht einfach unverändert auf `0/1`-Klassen (`0 = ambulant`, `1 = stationär`) anwenden? Abbildung 2 weiter unten zeigt das Problem sofort: Eine Gerade liefert für kleine $x$-Werte Ergebnisse unter `0` (z. B. `-0,25`, eine sinnlose „negative Wahrscheinlichkeit") und für große $x$-Werte Zahlen über `1` (`+1,30`). Außerdem ziehen extrem eindeutige Fälle weit rechts am Rand die gesamte Gerade flacher und verschieben den kritischen Übergangspunkt bei `0,5`!

Die Lösung formulierte der britische Statistiker **David R. Cox im Jahr 1958** [@cox1958logistic]: Wir berechnen im ersten Schritt exakt denselben linearen Zahlenwert $z = w^\top x + b \in (-\infty, +\infty)$ wie in Vorlesung 4, übersetzen ihn im zweiten Schritt aber über eine S-förmige Kurve in eine gültige Wahrscheinlichkeit zwischen `0` und `1`, die **Sigmoid-Funktion (*Sigmoid Function*, auch *logistische Funktion*)**:

$$\hat{p} = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Trotz ihres Namens ist die **Logistische Regression (*Logistic Regression*)** also **kein Regressionsverfahren für beliebige Zahlen, sondern ein Klassifikator**! Drei einfache Beispielwerte machen das Verhalten der Sigmoid-Kurve in Abbildung 1 sofort greifbar:
- **Großer positiver Wert ($z = +5$):** Wegen $e^{-5} \approx 0{,}0067$ ergibt sich $\sigma(+5) = \frac{1}{1 + 0{,}0067} \approx 0{,}993$, also **99,3 % Wahrscheinlichkeit für Klasse 1**.
- **Großer negativer Wert ($z = -5$):** Wegen $e^{-(-5)} = e^{5} \approx 148{,}4$ folgt $\sigma(-5) = \frac{1}{1 + 148{,}4} \approx 0{,}007$, also nur **0,7 % Wahrscheinlichkeit für Klasse 1** (fast sicher Klasse 0).
- **Genau in der Mitte ($z = 0$):** Wegen $e^{0} = 1$ gilt $\sigma(0) = \frac{1}{1 + 1} = 0{,}50$ (**50 : 50 unentschieden**). Bei der Standardschwelle `0,50` liegt die **Entscheidungsgrenze** somit genau dort, wo $w^\top x + b = 0$ gilt, also geometrisch auf einer **Geraden** (bei 2 Merkmalen) bzw. einer flachen **Trennebene** (bei $p$ Merkmalen) [@james2023islp].

:::slides-and-book{minutes="3" subtitle="Nahtlose Brücke aus VL 04"}
#### Funktionsweise der Logistischen Regression in drei Schritten

![Dreistufiges Architekturdiagramm der Logistischen Regression: Schritt 1 berechnet aus den Eingabemerkmalen die bekannte lineare Summe z = w1 x1 + ... + wp xp + b mit Wertebereich von minus unendlich bis plus unendlich; Schritt 2 schickt z durch die S-förmige Sigmoid-Kurve sigma(z) = 1 / (1 + exp(-z)) mit Wert 0,5 bei z = 0; Schritt 3 gibt die Wahrscheinlichkeit p = P(y = 1 | x) zwischen 0 und 1 aus und teilt ab p >= 0,5 der Klasse 1, darunter der Klasse 0 zu, während unten der Log-Loss per Gradient Descent die Gewichte anpaßt](/diagrams/05-sigmoid-logistische-regression.drawio.svg)

*Abbildung 1: Schritt 1 übernimmt unverändert die lineare Formel aus Vorlesung 4; Schritt 2 übersetzt den Zahlenwert $z$ über die S-förmige Sigmoid-Kurve in eine Wahrscheinlichkeit zwischen `0` und `1`, aus der Schritt 3 ab der Schwelle `0,5` die Klasse bestimmt [@cox1958logistic].*

> **Kernprinzip:** Die Logistische Regression berechnet zuerst wie in Vorlesung 4 einen Zahlenwert $z = w^\top x + b$ und übersetzt ihn mit der S-förmigen Sigmoid-Kurve in eine Wahrscheinlichkeit zwischen `0` und `1`.
<!-- notes -->
Die drei Kästen ruhig von links nach rechts erklären: 1. Links wird für jeden Patienten ein Punktwert z berechnet (positiv spricht für stationär, negativ für ambulant). 2. In der Mitte staucht die S-Kurve diesen Punktwert sanft zwischen 0 und 1, wobei z = 0 genau 50 % entspricht. 3. Rechts fällt ab 50 % die Entscheidung für Klasse 1, darunter für Klasse 0.
:::

:::slides-and-book{minutes="2.5" subtitle="Sigmoid statt Gerade"}
#### Warum eine Gerade für Klassen nicht funktioniert: Gerade vs. Sigmoid-Kurve
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-gerade-vs-sigmoid.png" class="ml-book-tall" alt="Vergleich einer rot gestrichelten linearen Regressionsgeraden mit der grünen S-förmigen Sigmoid-Kurve auf 0/1-Klassendaten: Die Gerade schießt links in den unmöglichen Bereich unter 0 (p < 0) und rechts über 1 (p > 1) hinaus, während die Sigmoid-Kurve glatt zwischen 0 und 1 bleibt und bei p = 0,50 die Grenze zwischen Klasse 0 und Klasse 1 bildet" style="max-height:208px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 2:</strong> Lineare Gerade (rot gestrichelt) vs. Sigmoid-Kurve (grün) auf 0/1-Klassen [@cox1958logistic].</span>
</div>
<div class="ml-card">
<strong>Was die Grafik Schritt für Schritt zeigt</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Rote Gerade versagt:</strong> Liefert unmögliche Werte unter <code>0 %</code> (<code>p &lt; 0</code>) und über <code>100 %</code> (<code>p &gt; 1</code>).</li>
<li class="ml-pm-plus"><strong>Grüne Sigmoid-Kurve σ(z):</strong> Hält jede Vorhersage garantiert zwischen <code>0</code> und <code>1</code> [@cox1958logistic].</li>
<li class="ml-pm-plus"><strong>Schwelle <code>p = 0,50</code> (bei <code>z = 0</code>):</strong> Links davon Vorhersage <em>Klasse 0</em>, rechts <em>Klasse 1</em>.</li>
</ul>
</div>
</div>

> Eine Gerade schießt unter `0` und über `1` hinaus; erst die S-förmige **Sigmoid-Kurve** macht aus dem linearen Punktwert $z = w^\top x + b$ eine gültige Wahrscheinlichkeit zwischen `0 %` und `100 %`.
<!-- notes -->
Links im Plot die beiden rot hinterlegten Verbotszonen zeigen: Eine Wahrscheinlichkeit von minus 25 % oder plus 125 % ergibt keinen Sinn. Die grüne Sigmoid-Kurve legt sich dagegen flach an 0 % und 100 % an und hat ihren steilsten Übergang genau bei 50 % (z = 0).
:::

Mit welcher Verlustfunktion lernt die Logistische Regression nun ihre Gewichte $w$ und $b$ per **Gradient Descent**? Würde man die Sigmoid-Wahrscheinlichkeit einfach in den quadratischen Fehler **MSE** aus Vorlesung 4 einsetzen, wäre die Fehlerkurve an den flachen Enden der S-Kurve fast waagerecht: Das Modell läge komplett falsch, bekäme dort aber kaum noch Steigung für die Korrektur.

Deshalb nutzt man in der Klassifikation den **Kreuzentropie-Verlust (*Binary Cross-Entropy* oder *Log-Loss*)**, der auf Claude Shannons Informationstheorie (1948) [@shannon1948entropy] zurückgeht. Für einen Datenpunkt mit wahrer Klasse $y_i \in \{0, 1\}$ und vom Modell geschätzter Wahrscheinlichkeit $\hat{p}_i$ lautet er:

$$\mathcal{L}_{\text{Log}}(y_i, \hat{p}_i) = -\Bigl[\, y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \,\Bigr]$$

Weil $y_i$ nur `1` oder `0` sein kann, bleibt für jeden Fall nur eine der beiden Hälften übrig (Abbildung 3):
- **Wahre Klasse ist `1` ($y_i = 1$):** Der Verlust lautet $-\ln(\hat{p}_i)$. Schätzt das Modell passend $\hat{p}_i = 0{,}95$, ist der Fehlerwert $-\ln(0{,}95) \approx 0{,}05$ fast null. Ist es unentschieden ($\hat{p}_i = 0{,}50$), liegt der Fehler moderat bei `0,69`. Schätzt es bei einem kranken Patienten jedoch fälschlich nur **$\hat{p}_i = 0{,}08$ (`8 %` Risiko für Klasse 1)**, steigt der Strafwert steil auf $-\ln(0{,}08) \approx 2{,}53$ (und nahe $\hat{p}_i \to 0$ gegen unendlich!).
- **Wahre Klasse ist `0` ($y_i = 0$):** Der Verlust lautet $-\ln(1 - \hat{p}_i)$ und bestraft umgekehrt einen Fehlalarm mit fälschlich hoher Wahrscheinlichkeit nahe `1,0` besonders stark.

Über alle Trainingspunkte gemittelt bildet der Log-Loss wieder ein **einziges glattes Fehlertal ohne Nebenmulden**, in dem Gradient Descent zuverlässig die optimalen Gewichte findet [@james2023islp].

:::slides-and-book{minutes="2.5" subtitle="Verlustfunktion der Klassifikation"}
#### Wie der Log-Loss falsche Wahrscheinlichkeiten bestraft
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-logloss-kurve.png" class="ml-book-tall" alt="Fehlerkurve der Kreuzentropie (Log-Loss) für einen wahren Krankheitsfall y = 1 über der geschätzten Wahrscheinlichkeit p von 0 bis 1 mit drei markierten Beispielpunkten: Punkt 1 weit daneben bei p = 0,08 mit sehr hohem Fehler 2,53; Punkt 2 unsicher 50:50 bei p = 0,50 mit mittlerem Fehler 0,69; Punkt 3 fast richtig bei p = 0,95 mit Fehler fast null bei 0,05" style="max-height:208px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 3:</strong> Kreuzentropie (Log-Loss) für einen echten Fall der Klasse 1 (<em>krank</em>) [@shannon1948entropy].</span>
</div>
<div class="ml-card">
<strong>Beispiel: Patient gehört in Wahrheit zu Klasse 1</strong>
<ol>
<li><strong>Weit daneben (<code>p = 0,08</code>, rot):</strong> Nur 8 % geschätzt trotz Krankheit → <strong>hoher Strafwert (<code>2,53</code>)</strong>!</li>
<li><strong>Unsicher (<code>p = 0,50</code>, gelb):</strong> Modell schätzt 50:50 → <strong>mittlerer Fehler (<code>0,69</code>)</strong>.</li>
<li><strong>Fast richtig (<code>p = 0,95</code>, grün):</strong> Modell schätzt 95 % → <strong>Fehler fast null (<code>0,05</code>)</strong>.</li>
</ol>
</div>
</div>

> Je weiter die geschätzte Wahrscheinlichkeit von der wahren Klasse abweicht, desto steiler wächst der **Log-Loss** und zwingt Gradient Descent zu einer kräftigen Gewichtskorrektur.
<!-- notes -->
Die drei Punkte auf der grünen Kurve von rechts nach links durchgehen: Der Patient gehört in Wahrheit ins Krankenhaus (Klasse 1). Schätzt das Modell 95 %, ist der Fehler fast 0. Sagt es vorsichtig 50:50, ist der Fehler 0,69. Sagt es aber fälschlich nur 8 % voraus, schießt der Fehler steil nach oben auf 2,53!
:::

Fassen wir die **Stärken und Schwächen** der Logistischen Regression präzise zusammen:
- **Gut interpretierbare Wahrscheinlichkeiten (*Kalibrierung*):** Die Ausgabe von `predict_proba()` entspricht realistischen Häufigkeiten: Wenn das Modell für eine Gruppe von Patienten `0,80` ausgibt, müssen in der Realität tatsächlich rund `80 %` dieser vergleichbaren Fälle stationär aufgenommen werden.
- **Direkt ablesbare Wirkrichtung der Gewichte $w_j$:** Auf standardisierten Merkmalen zeigt das Vorzeichen jedes Gewichts sofort die Richtung an: Ein **positives Gewicht ($w_j > 0$)** erhöht den Score $z$ und damit die Wahrscheinlichkeit für Klasse `1`, ein **negatives Gewicht ($w_j < 0$)** senkt sie.
- **Die systematische Grenze (nur eine einzige gerade Trennlinie):** Weil die Grenze $w^\top x + b = 0$ immer eine Gerade (bzw. flache Ebene) ist, kann sie pro Merkmal nur Aussagen der Form *„je höher, desto wahrscheinlicher"* oder *„je niedriger, desto wahrscheinlicher"* abbilden. Viele Größen in Medizin und Alltag besitzen aber **beidseitige Gefahrenschwellen (*nicht-monotone Bereiche*)**: Denken Sie an Körpertemperatur (`34 °C` Unterkühlung = Notfall, `36,8 °C` = gesund, `40,5 °C` hohes Fieber = Notfall) oder an **Thrombozyten** im Blut (Normalbereich ca. `150–400 Tsd./µl`; sowohl extrem niedrige als auch stark erhöhte Werte sprechen für eine stationäre Aufnahme!). Eine einzelne Gerade kann niemals gleichzeitig links *und* rechts „Klasse 1" und in der Mitte „Klasse 0" abtrennen.

:::slides-only{minutes="3" subtitle="Einordnung"}
### Stärken und Schwächen der Logistischen Regression
<div class="ml-cols">
<div class="ml-card">
<strong>Stärken der Logistischen Regression [@cox1958logistic]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Schnelle Referenz:</strong> Trainiert in Millisekunden und findet garantiert das eindeutige Fehlerminimum.</li>
<li class="ml-pm-plus"><strong>Realistische Wahrscheinlichkeiten:</strong> <code>p = 0,80</code> bedeutet, daß in rund 80 % vergleichbarer Fälle tatsächlich Klasse 1 eintritt.</li>
<li class="ml-pm-plus"><strong>Ablesbare Wirkrichtung:</strong> Ein positives Gewicht <code>w<sub>j</sub> &gt; 0</code> erhöht die Wahrscheinlichkeit für Klasse 1, <code>w<sub>j</sub> &lt; 0</code> senkt sie.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen der geraden Trennlinie</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Beidseitige Risikoschwellen:</strong> Bei Körpertemperatur oder Blutplättchen sind <em>zu niedrige</em> <strong>und</strong> <em>zu hohe</em> Werte kritisch, „gesund" liegt in der Mitte; eine Gerade kann aber nur eine Seite abtrennen!</li>
<li class="ml-pm-minus"><strong>Kombinierte Bedingungen:</strong> Zusammenhänge wie <em>„nur gefährlich, wenn Fieber hoch UND Leukozyten niedrig"</em> erkennt eine einfache Gerade nicht automatisch.</li>
</ul>
</div>
</div>

> **Praxisregel:** Nutzen Sie die **Logistische Regression** (mit `StandardScaler`) in jedem Klassifikationsprojekt als **schnelles, transparentes erstes Vergleichsmodell** direkt nach der Mehrheits-Baseline!
<!-- notes -->
Das Temperatur- und Blutplättchen-Beispiel macht sofort klar, warum wir gleich nicht-lineare Klassifikatoren und Entscheidungsbäume brauchen: Überall dort, wo „gesund" oder „optimal" ein Korridor in der Mitte ist, stößt eine einzelne Gerade an ihre geometrische Grenze.
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung II: Modelle im Vergleich
## Sieben Klassifikationsverfahren an zwei Anwendungsfällen
:::

### Interaktives Experiment & Vergleich der sieben Klassifikationsalgorithmen

Wie gelingt es nun anderen Verfahren, gebogene oder mehrteilige Entscheidungsbereiche zu lernen? Im folgenden interaktiven Experiment vergleichen Sie **sieben Klassifikationsalgorithmen** live auf zwei umschaltbaren Datensätzen:
1. **Verrauschte Halbmonde (*Two Moons*):** Zwei ineinandergreifende gebogene Punktwolken mit künstlichem Meßrauschen, an denen man die typische Form der Trennlinie jedes Algorithmus sofort erkennt.
2. **Vorschau auf die Case Study (Krankenhaus-Daten 2D, *Thrombozyten vs. Leukozyten*):** Eine geschichtete Auswahl von 195 Patienten aus dem Krankenhaus-Datensatz [@sadikin2020ehr] der anschließenden Case Study (mit demselben Anteil ambulanter und stationärer Fälle wie im Gesamtdatensatz), an der Sie bereits vorab sehen, wie stark sich echte Laborwerte überlappen.

Ebenfalls als **Vorschau auf die Case Study** zeigt der zweite Reiter die Kennzahlen aller **4.412 Patienten**: Dort verfolgen Sie live, wie ein einzelner Entscheidungsbaum ab Tiefe `5` in das Auswendiglernen kippt, während **Random Forest** und **Gradient Boosting** stabil bleiben:

:::marimo{title="Entscheidungsgrenzen (7 Klassifikatoren) & Ensemble-Explorer" source="/notebooks/marimo/05_klassifikation_grenzen_baeume.py" description="Tab 1: Vergleichen Sie Logistische Regression, Naive Bayes, k-NN, SVM (RBF), Entscheidungsbaum, Random Forest und Gradient Boosting auf Halbmonden sowie Krankenhaus-Blutwerten. Tab 2: Steuern Sie Baumtiefe max_depth und Anzahl Bäume B auf 4.412 Patienten."}
:::

Der folgende Python-Ausschnitt zeigt, wie einheitlich sich alle sieben Klassifikationsalgorithmen in `scikit-learn` definieren lassen; Verfahren mit Abstands- oder Gewichtsberechnung erhalten wieder einen vorgeschalteten `StandardScaler()`:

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

:::slides-only{minutes="4" subtitle="Live-Experiment"}
### Live-Demo: Sieben Klassifikatoren & Ensemble-Effekt im Vergleich
<iframe src="/marimo/05_klassifikation_grenzen_baeume/index.html?embed=slide" title="Interaktiver Vergleich von sieben Klassifikationsverfahren auf Halbmonden und Krankenhaus-Blutwerten sowie Baumtiefen- und Ensemble-Simulator" class="ml-demo-iframe"></iframe>

> **Was Sie hier sehen:** Die Logistische Regression zieht nur eine Gerade (zu einfach bei Bögen), ein tiefer Einzelbaum lernt Zufallspunkte als kleine Inseln auswendig (**Overfitting**), während **Ensembles** und **SVM** das Grundmuster treffen.
<!-- notes -->
Im Hörsaal in Tab 1 kurz durchklicken: 1. Logistische Regression (starre Gerade schneidet durch beide Bögen) → 2. SVM mit RBF-Kernel (geschwungene Kurve trennt beide Halbmonde glatt!) → 3. Entscheidungsbaum Tiefe 4 vs. Tiefe 12 (rote Mini-Inseln um einzelne Rauschpunkte!) → 4. Random Forest (die Ausreißer-Inseln verschwinden!) → 5. Oben links auf „Krankenhaus 2D" umschalten.
:::

Jeder Algorithmus bringt eine eigene eingebaute Grundannahme darüber mit, **welche Form eine Trennlinie haben darf** (in der Fachliteratur oft *induktive Annahme* oder *Inductive Bias* genannt [@domingos2012]): Die Logistische Regression erlaubt nur eine Gerade, k-NN richtet sich lokal nach den nächsten Nachbarn, die SVM mit RBF-Kernel formt glatte Bögen, und Entscheidungsbäume zerlegen die Fläche in rechtwinklige Stufen (Abbildung 4). Achten Sie in Teilbild 5 unten Mitte besonders auf den unbegrenzten Einzelbaum: Er umzäunt jeden einzelnen verrauschten Trainingspunkt mit schmalen Rechteck-Streifen (`Train 100,0 %`), fällt auf neuen Testpunkten (`83,0 %`) aber sogar hinter die einfache Gerade zurück!

:::slides-and-book{minutes="3" subtitle="Trennlinien im Vergleich"}
#### Sechs Klassifikationsalgorithmen auf denselben Daten: Train- vs. Test-Genauigkeit

![Sechsteiliges Raster auf denselben verrauschten Halbmond-Daten mit blauen und orangen Trainingspunkten sowie weißer bzw. roter Trennlinie: 1. Logistische Regression mit starrer Schräggerade (Train 88,0 %, Test 84,8 %); 2. Gaussian Naive Bayes mit leicht gekrümmter Grenze (Train 88,0 %, Test 83,9 %); 3. k-NN mit k=7 und lokaler Nachbarschaftskontur (Train 89,4 %, Test 86,6 %); 4. SVM mit RBF-Kernel und glatter S-förmiger Trennlinie (Train 88,5 %, Test 88,4 %); 5. Unbegrenzter Einzelbaum mit scharfkantigen roten Rausch-Streifen (Train 100,0 %, Test 83,0 %, Overfit!); 6. Random Forest aus 100 Bäumen mit geglätteter Stufenkontur (Train 97,1 %, Test 85,7 %)](/figures/05-entscheidungsgrenzen-vergleich.png)

*Abbildung 4: Gleiche Daten, sechs verschiedene Arten, Klassen durch Trennlinien abzugrenzen. Der unbegrenzte Einzelbaum (unten Mitte) erreicht `100,0 %` im Training, schneidet im Test (`83,0 %`) aber am schwächsten ab [@domingos2012; @schmidhuber2009compression].*

> Wer jeden (möglicherweise verrauschten) Trainingspunkt richtig klassifizieren will (Trainings-Accuracy nahe `100 %`), lernt Zufälle auswendig und trifft im realen Einsatz auf neuen Fällen schlechtere Entscheidungen!
<!-- notes -->
Die Konsequenz für die Praxis klar aussprechen: Wenn ein Ausreißer-Patient im Training zufällig mit Kopfschmerzen stationär aufgenommen wurde, baut der unbegrenzte Baum um genau dessen Blutwerte eine eigene Mini-Insel und weist künftig ähnliche, eigentlich gesunde Menschen fälschlich ein!
:::

### Drei klassische Verfahren im Vergleich: Naive Bayes, k-NN und Support Vector Machine (SVM)

Bevor wir Entscheidungsbäume und Ensembles im Detail aufbauen, ordnen wir die drei klassischen nicht-baumbasierten Alternativen verständlich ein:

1. **Naive Bayes (`GaussianNB` und `MultinomialNB`, untersucht unter anderem von David J. Hand und Keming Yu, 2001 [@hand2001naivebayes]):**
   Statt eine Trennlinie durch den Raum zu legen, betrachtet Naive Bayes die Trainingsdaten **für jede Klasse getrennt Spalte für Spalte** und wendet darauf den **Satz von Bayes** an *(den wir in [Vorlesung 06](/06-modell-evaluation/) ausführlich herleiten)*:
   - *Wie funktioniert das konkret?* Das Modell prüft für jede einzelne Spalte: *„Wie wahrscheinlich ist dieser Meßwert bei einem stationären Patienten, und wie wahrscheinlich ist er bei einem ambulanten Patienten?"* Bei **stetigen Zahlenwerten** (wie Blutwerten oder Alter) schätzt **`GaussianNB`** dafür pro Spalte und Klasse einfach Mittelwert und Streuung einer Gaußschen Glockenkurve. Bei **Textdokumenten** (wie E-Mails im Spam-Filter) zählt **`MultinomialNB`** stattdessen, wie häufig bestimmte Wörter (*„Gewinn"*, *„Passwort"*, *„Vorlesung"*) in Spam-Mails gegenüber normalen Mails vorkommen.
   - *Warum heißt das Verfahren „naiv"?* Um aus allen Einzelspalten ein Gesamturteil zu berechnen, multipliziert der Algorithmus die Einzelhinweise aller Spalten einfach miteinander. Er tut rechnerisch also so, **als wären sämtliche Spalten voneinander unabhängig**. Bei Wortzählungen im Spam-Filter funktioniert diese Vereinfachung erstaunlich gut und blitzschnell; enthalten Daten jedoch **mehrere eng zusammenhängende Spalten** (wie *Hämatokrit*, *Hämoglobin* und *Erythrozyten* im Blutbild), zählt Naive Bayes ein und denselben Hinweis mehrfach und schätzt deutlich ungenauer.

2. **k-Nächste-Nachbarn-Klassifikator (*k-Nearest Neighbors*, k-NN, entwickelt von Evelyn Fix & Joseph Hodges 1951 sowie Thomas M. Cover & Peter E. Hart, 1967 [@cover1967knn]):**
   Genau wie bei der k-NN-Regression aus Vorlesung 4 merkt sich das Modell schlicht alle gelabelten Trainingspunkte. Für einen neuen Patienten mißt es im **standardisierten** Merkmalsraum den Abstand zu allen Trainingsfällen, greift die $k$ ähnlichsten Nachbarn heraus (z. B. $k = 7$) und läßt diese per **Mehrheitswahl** abstimmen (`5` stationär, `2` ambulant $\Rightarrow p = 5/7 \approx 0{,}71$).
   - *Stärken & Schwächen:* Sehr leicht verständlich und flexibel für krumme Grenzen, aber zwingend auf `StandardScaler` angewiesen, langsam bei großen Datenmengen und empfindlich gegenüber unwichtigen Zusatzspalten, die den Abstand verwässern.

3. **Support Vector Machine (*Stützvektormaschine*, SVM, Grundidee der Trennebene mit maximalem Abstand von Vladimir Vapnik & Alexey Chervonenkis, 1974 [@vapnik1974pattern]; heutige fehlertolerante Standardform mit Kerneln von Corinna Cortes & Vladimir Vapnik, 1995 [@cortes1995svm]):**
   Stellen Sie sich vor, Sie sollen auf einem Blatt Papier eine Gerade zwischen blauen und orangen Punkten ziehen, und es gibt viele mögliche Linien, die beide Gruppen trennen. Welche ist die sicherste? Die SVM legt bildlich gesprochen eine **möglichst breite freie Straße** zwischen beide Punktwolken! Die **Mittellinie dieser Straße** ist die Entscheidungsgrenze, die Straßenbreite heißt **Sicherheitsabstand (*Margin*)**, und die wenigen grenznahen Punkte beider Klassen, die direkt am linken und rechten „Bordstein" stehen und die Lage der Straße festlegen, heißen **Stützvektoren (*Support Vectors*)**. Lassen sich die Gruppen (wie unsere Halbmonde in Abbildung 4) nicht durch eine gerade Straße trennen, rechnet der **Kernel-Trick** (meist `kernel="rbf"`) die Abstände so um, daß im Diagramm eine glatte, geschwungene Trennlinie mit maximalem Sicherheitsabstand entsteht.
   - *Stärken & Schwächen:* Liefert auf sauber skalierten kleinen bis mittelgroßen Datensätzen (bis ca. `20.000–50.000` Zeilen) sehr präzise, glatte Grenzen, verlangt aber zwingend `StandardScaler`, ein sorgfältiges Einstellen der Hyperparameter `C` (Fehlertoleranz am Straßenrand) und `gamma` (Krümmungsstärke) und wird bei hunderttausenden Zeilen sehr rechenintensiv.

:::slides-only{minutes="3" subtitle="Klassifikations-Kompaß"}
### Drei klassische Verfahren im Vergleich: Naive Bayes, k-NN & SVM
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.55rem;">
<div class="ml-card">
<strong>1. Naive Bayes [@hand2001naivebayes]</strong><br />
<em>Wertet jede Spalte einzeln per Satz von Bayes aus (Glockenkurve oder Wortzählung).</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Blitzschnell, keine Skalierung, stark bei wenig Daten &amp; Text/Spam.</li>
<li class="ml-pm-minus">Rechnet Spalten als unabhängig → zählt korrelierte Blutwerte doppelt!</li>
</ul>
</div>
<div class="ml-card">
<strong>2. k-NN-Klassifikator [@cover1967knn]</strong><br />
<em>Mehrheitsabstimmung der k ähnlichsten Trainingspunkte.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Ohne feste Kurvenform, paßt sich lokalen Gruppen flexibel an.</li>
<li class="ml-pm-minus">Skalierungspflicht; langsam bei vielen Zeilen &amp; empfindlich bei vielen Spalten.</li>
</ul>
</div>
<div class="ml-card">
<strong>3. SVM (RBF-Kernel) [@vapnik1974pattern; @cortes1995svm]</strong><br />
<em>Legt die „breiteste freie Straße" (Margin) zwischen beide Klassen.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Sehr präzise, glatte Kurvengrenzen bei mittleren Datenmengen.</li>
<li class="ml-pm-minus">Skalierung + Tuning (<code>C</code>, <code>γ</code>) Pflicht; langsam ab &gt; 50.000 Zeilen.</li>
</ul>
</div>
</div>

> **Zwischenbilanz:** Auf gemischten Tabellen (Zahlen + Kategorien + Ausreißer + unwichtige Spalten) verlangen alle drei Verfahren sorgfältige Vorarbeit; genau dort spielen nun **Entscheidungsbäume & Ensembles** ihre Stärken aus!
<!-- notes -->
Die drei Bilder im Kopf verankern: Naive Bayes = jede Spalte einzeln wie beim Spam-Wörterzählen; k-NN = Befragung der 7 nächsten Nachbarn; SVM = die breiteste Straße zwischen beide Gruppen legen!
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung III: Bäume & Ensembles
## Vom einzelnen Entscheidungsbaum zu Random Forest & Gradient Boosting
:::

### Entscheidungsbäume (CART): Wenn-Dann-Fragen, Reinheit und Overfitting

Wie gelingt es einem Algorithmus, ganz ohne Skalierung sowohl beidseitige Blutwert-Schwellen als auch kombinierte Bedingungen wie *„Kein Eigenheim UND Einkommen > 5.000 €"* selbständig zu entdecken? Das **CART-Verfahren (*Classification and Regression Trees*)**, 1984 von **Leo Breiman, Jerome Friedman, Richard Olshen und Charles Stone** vorgestellt [@breiman1984cart] (parallel zu **J. Ross Quinlans ID3-Verfahren** von 1986 [@quinlan1986id3]), baut von oben nach unten einen Baum aus einfachen *Ja/Nein*-Fragen auf (Abbildung 5):
1. **Wurzelknoten (*Root Node*):** Ganz oben starten alle Trainingsfälle gemeinsam in einer gemischten Ausgangsgruppe.
2. **Innere Entscheidungsknoten (*Splits*):** Auf jeder Stufe prüft der Computer jede Spalte und jeden möglichen Schwellenwert (z. B. `Alter > 50 Jahre?`) und teilt die Gruppe in einen linken (*Ja*) und einen rechten (*Nein*) Teilast auf.
3. **Blattknoten (*Leaf Nodes*):** Wo die Aufteilung endet, gibt das Endblatt den Klassenanteil der dort gelandeten Trainingsfälle als Wahrscheinlichkeit sowie die häufigere Klasse als Entscheidung aus.

:::slides-and-book{minutes="3" subtitle="Baum-Grundprinzip"}
#### Entscheidungsbaum auf einen Blick: Schrittweise Aufteilung durch Ja/Nein-Fragen
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/diagrams/05-entscheidungsbaum-kredit.drawio.svg" class="ml-book-tall" alt="Vektordiagramm eines Entscheidungsbaums zur Kreditvergabe: Wurzelknoten fragt Alter über 50 Jahre; bei Ja folgt Hochschulabschluß (Ja führt zu Kredit Ja, Nein zu Kein Kredit); bei Nein folgt Eigenheim vorhanden (Ja führt direkt zu Kredit Ja, Nein prüft Einkommen über 5.000 Euro im Monat mit Kredit Ja bei Ja und Kein Kredit bei Nein)" style="max-height:208px;width:auto;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 5:</strong> Eigene Darstellung nach S. Gröner &amp; S. Heinecke, <em>Kollege KI</em> (2019) [@groener2019kollege].</span>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Stärken eines Entscheidungsbaums [@breiman1984cart]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Leicht nachvollziehbar:</strong> Jeder Pfad von oben nach unten ist eine klare <em>Wenn-Dann</em>-Regel.</li>
<li class="ml-pm-plus"><strong>Keine Skalierung nötig:</strong> Ob Einkommen in Euro oder Tausend Euro steht, ändert keine Frage!</li>
<li class="ml-pm-plus"><strong>Kombinationen automatisch:</strong> Untere Fragen gelten gezielt im Kontext der oberen Fragen.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schwächen eines einzelnen Baums</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Instabil:</strong> Kleine Änderungen der Trainingsdaten können schon die oberste Frage kippen (<em>hohe Varianz</em>).</li>
<li class="ml-pm-minus"><strong>Starkes Overfitting</strong> ohne Begrenzung der Baumtiefe!</li>
</ul>
</div>
</div>
</div>

> Ein Entscheidungsbaum teilt Daten schrittweise durch einfache Wenn-Dann-Fragen in möglichst einheitliche Gruppen auf, neigt ohne Tiefenbegrenzung aber stark zum Auswendiglernen (**Overfitting**).
<!-- notes -->
Am neu gezeichneten Baum links zeigen: Rechts führt „Alter ≤ 50 → Eigenheim: Nein → Einkommen > 5.000 €: Ja" zu „Kredit: Ja". Der Baum entdeckt solche mehrstufigen Kombinationen vollautomatisch aus den Trainingsdaten!
:::

Nach welchem mathematischen Maßstab entscheidet der Computer aber, welche Frage an einem Knoten „die beste" ist? Das Ziel jeder Frage ist es, eine gemischte Gruppe in zwei Untergruppen zu teilen, die in sich jeweils möglichst **einheitlich („rein")** sind, also überwiegend nur noch *eine* Klasse enthalten. Dafür mißt der Algorithmus die **Unreinheit (*Impurity*)** eines Knotens mit einer von zwei eng verwandten Kennzahlen (Abbildung 6):

1. **Gini-Unreinheit (*Gini Impurity*, Standard in `scikit-learn` / CART [@breiman1984cart]):**
   Stellen Sie sich einen Baumknoten als Schachtel mit **10 Patientenakten** vor. Sie ziehen blind eine Akte heraus und raten deren Klasse zufällig nach dem Mischungsverhältnis in dieser Schachtel. Wie oft liegen Sie dabei im Schnitt falsch?
   - Liegen **10 stationäre und 0 ambulante** Akten in der Schachtel (`100 %` eine Klasse, Anteile $p_1 = 1{,}0$ und $p_0 = 0{,}0$), raten Sie immer stationär und liegen **nie falsch**: Die **Gini-Unreinheit ist `0,00` (perfekt rein)**.
   - Liegen **5 stationäre und 5 ambulante** Akten bunt gemischt in der Schachtel (`50 : 50`, Anteile $p_1 = 0{,}5$ und $p_0 = 0{,}5$), liegen Sie in der **Hälfte aller Fälle falsch**: Die **Gini-Unreinheit erreicht ihren Höchstwert `0,50` (maximale Durchmischung)**.
   - Allgemein berechnet die Formel für $K$ Klassen mit den Anteilen $p_1, \dots, p_K$ genau diese Fehlgriff-Wahrscheinlichkeit:
     $$G = 1 - \sum_{k=1}^{K} p_k^2 \quad \text{(bei 2 Klassen mit } p = p_1\text{: } G(p) = 1 - p^2 - (1-p)^2 = 2p(1 - p)\text{)}$$
     Setzen wir unsere Beispiele ein, folgt sofort $G(1{,}0) = 2 \cdot 1 \cdot 0 = 0{,}00$ und $G(0{,}5) = 2 \cdot 0{,}5 \cdot 0{,}5 = 0{,}50$.

2. **Entropie und Informationsgewinn (*Entropy & Information Gain*, genutzt in ID3/C4.5 [@quinlan1986id3; @shannon1948entropy]):**
   Die **Entropie** mißt nach Claude Shannon den **Grad der Ungewißheit (oder Überraschung)** in einem Knoten: Besteht ein Knoten zu `100 %` aus einer einzigen Klasse, herrscht null Ungewißheit (**Entropie $H = 0$**); stehen die Klassen `50 : 50`, ist der Ausgang völlig offen und die Ungewißheit am größten (**Entropie $H = 1{,}0$** bei zwei Klassen):
   $$H = -\sum_{k=1}^{K} p_k \log_2(p_k)$$
   Der **Informationsgewinn (*Information Gain*)** einer Frage ist dann schlicht die Differenz: *Ungewißheit vor der Frage minus durchschnittliche Ungewißheit nach der Frage*, also um wie viel klarer die Einteilung durch diese Frage geworden ist. In der Praxis liefern Gini-Unreinheit und Entropie in über 95 % aller Fälle nahezu dieselben Baumstrukturen [@james2023islp].

Warum mittelt der Baum die beiden neuen Teilgruppen nach einer Frage nicht einfach 50:50, sondern berechnet ihre **nach Gruppengröße gewichtete durchschnittliche Unreinheit**? Ein kurzes Zahlenbeispiel zeigt sofort den Grund: Angenommen, Sie haben `100` gemischte Patienten (`50` stationär, `50` ambulant, $G_{\text{vorher}} = 0{,}50$). Eine spitzfindige Frage wie `Alter > 97 Jahre?` trennt links **`2` Patienten** ab, die beide stationär sind ($G_{\text{links}} = 0{,}00$, perfekt rein!), läßt aber rechts **`98` Patienten** fast unverändert bunt gemischt zurück ($G_{\text{rechts}} \approx 0{,}50$). Ohne Gewichtung sähe `(0,00 + 0,50) / 2 = 0,25` nach einem tollen Fortschritt aus, obwohl für 98 von 100 Menschen gar nichts geklärt wurde! Gewichtet man dagegen fair mit den Gruppenanteilen $\frac{2}{100} \cdot 0{,}00 + \frac{98}{100} \cdot 0{,}50 = 0{,}49$, erkennt der Computer sofort, daß diese Frage insgesamt kaum hilft, und wählt stattdessen eine Frage, die **große und zugleich deutlich reinere Teilgruppen** schafft!

:::slides-and-book{minutes="2.5" subtitle="Auswahlkriterium im Baum"}
#### Wie wählt ein Entscheidungsbaum die beste Frage aus? (Reinheit / Gini)
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-baum-gini-reinheit.png" class="ml-book-tall" alt="Bogenkurve der Gini-Unreinheit G(p) = 2p(1-p) und halbierten Entropie H(p)/2 über dem Klassenanteil p von 0 % bis 100 % mit drei visuellen Punkte-Gruppen: links bei 0 % sechs blaue Punkte mit Gini = 0,00 (rein), oben in der Mitte bei 50:50 drei blaue und drei orange Punkte mit größter Unordnung Gini = 0,50, rechts bei 100 % sechs orange Punkte mit Gini = 0,00 (rein)" style="max-height:208px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 6:</strong> Unreinheit eines Baumknotens von 0 % bis 100 % [@breiman1984cart; @quinlan1986id3].</span>
</div>
<div class="ml-card">
<strong>Prinzip der besten Ja/Nein-Frage</strong>
<ul>
<li><strong>Ziel:</strong> Jede Frage soll eine gemischte Gruppe in zwei möglichst <strong>einheitliche („reine") Teilgruppen</strong> spalten.</li>
<li><strong>Gini = <code>0,00</code> (links &amp; rechts):</strong> Nur eine einzige Klasse in der Gruppe → perfekt einheitlich.</li>
<li><strong>Gini = <code>0,50</code> (Mitte, <code>50:50</code>):</strong> Größte Durchmischung → der Baum wählt die Frage, die den gewichteten Gini-Wert am stärksten Richtung <code>0</code> senkt!</li>
</ul>
</div>
</div>

> Ein Entscheidungsbaum probiert an jedem Knoten alle möglichen Schwellenfragen durch und wählt diejenige, nach der die beiden Teilgruppen am wenigsten gemischt sind (**Gini möglichst nahe `0`**).
<!-- notes -->
Die drei Punkte-Boxen in der Grafik zeigen: Oben bei 50:50 liegen blaue und orange Fälle bunt gemischt (Gini = 0,50, maximale Unordnung). Der Baum sucht nun genau diejenige Frage (z. B. Thrombozyten < 140?), die die Daten möglichst weit nach links unten (fast nur blau, Gini nahe 0) und rechts unten (fast nur orange, Gini nahe 0) auseinandersortiert!
:::

Was passiert jedoch, wenn man einen einzelnen Baum ohne Stoppregel immer weiter teilen läßt (`max_depth=None`)? Abbildung 7 zeigt das Ergebnis auf unserem **Krankenhaus-Datensatz**: Mit jeder zusätzlichen Frageschicht schnürt der Baum kleinere Sonderblätter für einzelne Trainingspersonen, bis seine Trainings-Genauigkeit bei **`100,0 %`** landet, während die Test-Genauigkeit auf neuen Patienten ab **Tiefe `5` (`73,9 %`)** kontinuierlich bis auf **`66,1 %`** fällt! Ein einzelner Entscheidungsbaum braucht daher immer eine **Begrenzung der Komplexität**, vor allem über die maximale Fragetiefe `max_depth` oder eine Mindestgröße je Blatt `min_samples_leaf`.

:::slides-and-book{minutes="2.5" subtitle="Grenze des Einzelbaums"}
#### Warum zu viele Fragen einem einzelnen Baum schaden (Overfitting)
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-baum-tiefe-overfitting.png" class="ml-book-tall" alt="Verlauf von Trainings- und Test-Genauigkeit eines einzelnen Entscheidungsbaums über die Fragetiefe max_depth von 1 bis 20 mit drei Zonen: Zu flach (1 bis 2), Gute Balance mit bestem Testergebnis bei 5 Fragen hintereinander (73,9 %), und Zu tief (ab 7 Fragen) mit Auswendiglernen, wo die rote Trainingskurve auf 100,0 % steigt und die blaue Testkurve auf 66,1 % sinkt" style="max-height:208px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 7:</strong> Trainings- vs. Test-Genauigkeit eines einzelnen Baums über <code>max_depth</code> [@sadikin2020ehr].</span>
</div>
<div class="ml-card">
<strong>Drei Zonen der Baumtiefe (<code>max_depth</code>)</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Zu flach (<code>1–2</code> Fragen):</strong> Zu grobe Einteilung, wichtige Muster fehlen (<em>Underfitting</em>).</li>
<li class="ml-pm-plus"><strong>Gute Balance (<code>~5</code> Fragen):</strong> Bestes Ergebnis auf neuen Fällen (<strong><code>73,9 %</code> Test-Genauigkeit</strong>).</li>
<li class="ml-pm-minus"><strong>Zu tief (<code>&gt; 6</code> Fragen):</strong> Blätter enthalten Einzelpersonen → <strong><code>100 %</code> Train</strong>, aber Absturz auf <strong><code>66,1 %</code> Test</strong>!</li>
</ul>
</div>
</div>

> Ein einzelner Entscheidungsbaum muß in seiner Fragetiefe begrenzt werden (`max_depth`), sonst lernt er Zufälle auswendig; noch besser kombiniert man viele Bäume zum **Ensemble**!
<!-- notes -->
Die Schere im Plot wirkt sofort selbsterklärend: Bis zu 5 Fragen lernen beide Kurven gemeinsam echte Muster. Ab Frage 6 klettert nur noch die rote Trainingskurve bis auf 100 %, während die blaue Testkurve auf neuen Patienten wieder nach unten kippt. Und genau diese Schwäche eines einzelnen Baums motiviert jetzt im nächsten Abschnitt das Ensemble-Lernen!
:::

:::vertiefung{title="Vertiefung 1: Gini-Unreinheit & Informationsgewinn konkret an 10 Patienten nachgerechnet"}
Rechnen wir einen kompletten Baum-Split an **$n = 10$ Patienten** von Hand durch, davon **6 ambulant (`0`)** und **4 stationär (`1`)**, also $p_0 = 0{,}6$ und $p_1 = 0{,}4$:

- **Ausgangs-Unreinheit im Elternknoten:**
  $$G_{\text{Eltern}} = 1 - (0{,}6^2 + 0{,}4^2) = 1 - (0{,}36 + 0{,}16) = \mathbf{0{,}480}$$
  $$H_{\text{Eltern}} = -\bigl(0{,}6 \log_2 0{,}6 + 0{,}4 \log_2 0{,}4\bigr) \approx \mathbf{0{,}971}$$

Der Computer vergleicht zwei mögliche Trennfragen:
1. **Frage A (`Thrombozyten < 140?`):** Links (*Ja*, $n_L = 4$) landen **3 stationäre** und **1 ambulanter** Fall ($p_1 = 0{,}75 \Rightarrow G_L = 1 - (0{,}75^2 + 0{,}25^2) = 0{,}375$). Rechts (*Nein*, $n_R = 6$) landen **1 stationärer** und **5 ambulante** Fälle ($p_1 = 1/6 \Rightarrow G_R = 1 - ((1/6)^2 + (5/6)^2) \approx 0{,}278$).
   - Gewichtete Unreinheit nach Frage A: $G_{\text{nach A}} = \frac{4}{10} \cdot 0{,}375 + \frac{6}{10} \cdot 0{,}278 = 0{,}150 + 0{,}167 = \mathbf{0{,}317}$.
   - **Reinheitsgewinn durch Frage A:** $\Delta G_A = 0{,}480 - 0{,}317 = \mathbf{+0{,}163}$ (Informationsgewinn $\Delta H_A \approx +0{,}256$).
2. **Frage B (`Geschlecht = weiblich?`):** Links ($n_L = 5$) wie rechts ($n_R = 5$) landen je 2 stationäre und 3 ambulante Fälle ($G_L = G_R = 0{,}480$).
   - Gewichtete Unreinheit nach Frage B: $G_{\text{nach B}} = 0{,}480 \Rightarrow \Delta G_B = \mathbf{0{,}000}$ (keinerlei Verbesserung!).

Der Algorithmus wählt eindeutig **Frage A**. *(Die Rechenregeln für Logarithmen und Wahrscheinlichkeiten finden Sie bei Bedarf in **Anhang B**.)*
:::

### Ensemble Learning: Viele Bäume kombinieren mit Bagging und Boosting

Ein einzelner Entscheidungsbaum steckt in einer Zwickmühle: Begrenzen wir ihn auf sehr wenige Fragen (`max_depth=2`), bleibt er stabil, übersieht aber feinere Zusammenhänge (**Underfitting**); lassen wir ihn tief wachsen, reagiert er extrem empfindlich auf zufällige Ausreißer im Trainingsdatensatz (**hohe Varianz / Overfitting**).

Das **Ensemble-Lernen (*Ensemble Learning*)** löst diesen Zielkonflikt, indem es nicht *einen* Baum allein entscheiden läßt, sondern **viele Bäume rechnerisch kombiniert**. Dafür gibt es zwei grundverschiedene Baupläne (Abbildung 8): **Bagging (parallel)** und **Boosting (sequentiell)**.

:::slides-and-book{minutes="3" subtitle="Zwei Ensemble-Strategien"}
#### Ensemble Learning: Bagging (parallel) vs. Boosting (sequentiell)

![Zweigeteiltes Architekturdiagramm: Links zeigt Bagging (Random Forest), wie aus den Trainingsdaten parallel viele unabhängige tiefe Bäume auf Zufallsstichproben mit Zufalls-Spalten trainiert werden und per gleichgewichteter Mehrheitsabstimmung ein gemeinsames Urteil bilden, was Zufallsschwankungen verringert; rechts zeigt Boosting (Gradient Boosting / XGBoost), wie flache Bäume nacheinander trainiert werden, wobei Baum 2 gezielt den Fehler r1 von Baum 1 lernt und alle Korrekturen gedämpft mit Lernrate eta aufaddiert werden](/diagrams/05-bagging-vs-boosting.drawio.svg)

*Abbildung 8: Die beiden zentralen Ensemble-Strategien im Vergleich: **Bagging** trainiert unabhängige Bäume parallel und mittelt ihre Vorhersagen [@breiman1996bagging; @breiman2001randomforest]; **Boosting** baut flache Korrekturbäume Schritt für Schritt hintereinander auf [@friedman2001gbm; @chen2016xgboost].*

> **Grundunterschied:** **Bagging (Random Forest)** trainiert viele Bäume unabhängig parallel und mittelt ihre Vorhersagen gleichgewichtet (verringert Zufallsschwankungen). **Boosting** trainiert flache Bäume nacheinander, wobei jeder neue Baum gezielt die Fehler der bisherigen Bäume korrigiert.
<!-- notes -->
Die beiden Seiten klar gegenüberstellen: Links arbeiten 200 Bäume unabhängig nebeneinander (läßt sich auf vielen Prozessorkernen gleichzeitig berechnen) und jede Stimme zählt gleich viel. Rechts baut Baum 2 direkt auf den Fehlern von Baum 1 auf; deshalb müssen die Bäume beim Boosting zwingend nacheinander trainiert werden!
:::

Betrachten wir beide zentralen Ensemble-Verfahren mit ihren jeweiligen Funktionsmechanismen im Detail:

#### 1. Bagging und Random Forest (Leo Breiman, 1996 & 2001)

Damit eine Abstimmung über 200 Entscheidungsbäume überhaupt einen Mehrwert bringt, dürfen die 200 Bäume **nicht alle identisch aussehen** (denn 200 Kopien desselben Baums machen auch 200 Mal denselben Fehler!). **Leo Breiman** kombinierte deshalb zwei gezielte Zufallsmechanismen zum **Random Forest (*Zufallswald*)** [@breiman1996bagging; @breiman2001randomforest] (Abbildung 8, links):
1. **Zufällige Datenzeilen pro Baum (*Bootstrap-Stichprobe / Bagging*, 1996):** Hat die Trainingstabelle $n$ Zeilen, zieht jeder Baum vor seinem Training $n$ Zeilen **zufällig mit Zurücklegen**. Dadurch erhält jeder Baum eine etwas andere Trainingsmischung (rund `63,2 %` der Originalzeilen, manche doppelt).
2. **Zufällige Merkmalsspalten pro Knoten (*Feature Subsampling*, 2001):** Würde man nur die Zeilen variieren, gäbe es ein Problem: Existiert eine besonders starke Spalte (wie die *Thrombozyten* in unserer Klinik-Tabelle), würde trotzdem fast jeder Baum ganz oben zuerst nach den Thrombozyten fragen, und alle Bäume würden sich stark ähneln. Deshalb bekommt ein Random Forest **an jedem einzelnen Knoten nur eine kleine, neu ausgeloste Teilmenge von $m \approx \sqrt{p}$ Spalten zur Auswahl** (bei $p = 10$ Spalten also nur `3` zufällige Spalten pro Frage!). Fehlt darunter die Thrombozyten-Spalte, muß der Baum eigenständige Muster in *Leukozyten*, *Hämatokrit* oder *Alter* nutzen.

Am Schluß geben alle $B$ Bäume (z. B. `200` Bäume) **gleichgewichtet** ihre Stimme ab. Weil die einzelnen Bäume ihre Ausreißer-Fehler nun an völlig verschiedenen Stellen machen, gleichen sich diese Zufallsfehler im Durchschnitt gegenseitig aus (**starke Reduktion der Varianz**): Mehr Bäume im Random Forest führen **nicht** zu neuem Overfitting, sondern stabilisieren die Vorhersage!

:::slides-only{minutes="3" subtitle="Ensemble-Methode 1 · Vielfalt gegen Overfitting"}
### Random Forest: Doppelte Zufälligkeit
<div class="ml-cols-wide">
<div class="ml-img-card">
<img src="/diagrams/05-random-forest-prinzip.drawio.svg" alt="Schaubild zum Random Forest: Aus der Original-Tabelle mit 10 Spalten erhalten Baum 1, Baum 2 bis Baum 200 jeweils eigene Zufalls-Zeilen (Bootstrap) und an jedem Knoten nur 3 zufällig ausgeloste Spalten (Wurzel aus 10); am Ende werden alle 200 Einzelurteile gleichgewichtet zu p = 0,74 für Klasse 1 gemittelt" style="max-height:218px;width:auto;" />
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Warum müssen die Bäume verschieden sein?</strong>
<ul>
<li>200 identische Bäume würden 200× denselben Fehler machen.</li>
<li><strong>Zufall 1 (Zeilen) [@breiman1996bagging]:</strong> Jeder Baum trainiert auf einer eigenen Zufallsauswahl mit Zurücklegen (<em>Bootstrap</em>).</li>
<li><strong>Zufall 2 (Spalten) [@breiman2001randomforest]:</strong> Pro Knoten stehen nur <code>√p</code> zufällige Spalten zur Wahl → verhindert, daß eine dominante Spalte alle Bäume gleichschaltet!</li>
</ul>
</div>
<div class="ml-card">
<strong>Gleichgewichtete Abstimmung</strong>
<p>Alle <code>B</code> Bäume zählen gleich viel; zufällige Einzelfehler mitteln sich heraus.</p>
</div>
</div>
</div>

> **Großer Praxisvorteil:** Ein `RandomForestClassifier(n_estimators=200)` liefert oft schon **ohne aufwendiges Einstellen von Hyperparametern** sehr starke Ergebnisse und läßt sich komplett parallel berechnen!
<!-- notes -->
Links im Schaubild konkret zeigen: Baum 1 darf am Knoten nur aus {Thrombozyten, Alter, MCV} wählen, Baum 2 nur aus {Leukozyten, Hämatokrit, Geschlecht}. So entdeckt jeder Baum andere Teilaspekte, und am Ende stimmen 148 Bäume für „Stationär" und 52 für „Ambulant" → Wahrscheinlichkeit p = 148/200 = 0,74!
:::

#### 2. Gradient Boosting: XGBoost, LightGBM und `HistGradientBoosting`

Das **Gradient Boosting**, 2001 von **Jerome H. Friedman** eingeführt [@friedman2001gbm], erreicht seine Genauigkeit auf dem umgekehrten Weg (Abbildung 8, rechts): Statt vieler tiefer Einzelbäume verwendet es **sehr flache, vorsichtige Bäume** (typischerweise `max_depth = 3` bis `5`), die **nacheinander** jeweils die verbleibenden Fehler ihrer Vorgänger korrigieren:
- **Schritt 0 (Startwert $F_0$):** Das Modell beginnt für alle Fälle mit einer ganz groben Grundschätzung, etwa der allgemeinen Klinikquote `p₀ = 0,40`. Für einen tatsächlich kranken Patienten ($y = 1{,}00$) bleibt damit ein **Restfehler (*Pseudo-Residuum*)** von $1{,}00 - 0{,}40 = +0{,}60$ offen.
- **Schritt 1 (Flacher Baum 1):** Der erste kleine Baum lernt überhaupt nicht mehr die Originalklasse $y$, sondern **versucht gezielt diesen Restfehler vorherzusagen**. Um nicht über das Ziel hinauszuschießen, addiert das Modell den Korrekturvorschlag des Baums nur gedämpft mit einer kleinen **Lernrate $\eta$** (z. B. `0,05`, *Shrinkage*), wodurch die Schätzung für unseren Patienten etwa von `0,40` auf `0,65` steigt (neuer, kleinerer Restfehler: `+0,35`).
- **Schritte 2 bis $M$:** Jeder weitere flache Baum kümmert sich gezielt um die Fälle, bei denen die bisherige Summe $F_m(x) = F_0 + \eta h_1(x) + \dots + \eta h_m(x)$ noch falsch liegt.

Drei eng verwandte Implementierungen prägen heute die Praxis auf tabellarischen Daten:
- **`XGBoost` (Tianqi Chen & Carlos Guestrin, 2016 [@chen2016xgboost]):** Ergänzte Gradient Boosting um eingebaute Gewichts-Regularisierung (analog zu Ridge und Lasso aus Vorlesung 4!) sowie einen automatisch mitgelernten Abzweig für fehlende Werte (`NaN`).
- **`LightGBM` (Guolin Ke et al., 2017 [@ke2017lightgbm]) & `HistGradientBoostingClassifier` (direkt in `scikit-learn` enthalten):** Ein klassischer Baum muß bei `100.000` Patienten tausende exakte Kommawerte pro Spalte als mögliche Trennschwelle durchprobieren. **Histogramm-Boosting** faßt jede Zahlenspalte vor dem Training in höchstens **`255` feste Werte-Intervalle (Histogramm-Körbe)** zusammen und prüft Schnitte nur noch an diesen `255` Intervallgrenzen. Dadurch läuft das Training **10- bis 20-mal schneller**, braucht viel weniger Speicher und verarbeitet fehlende Werte (`NaN`) sowie kategoriale Spalten direkt ohne Vorab-Umwandlung!

Wichtiger Unterschied zum Random Forest: Weil Boosting Fehler aktiv nachkorrigiert, können **zu viele Bäume bei zu großer Lernrate $\eta$** am Ende doch Zufallsrauschen auswendig lernen. Deshalb kombiniert man beim Boosting stets eine kleine Lernrate (`learning_rate = 0.05`), flache Bäume (`max_depth = 3..6`) und **Early Stopping** (automatischer Trainingsstopp, sobald sich die Güte auf Validierungsdaten nicht mehr verbessert).

:::slides-only{minutes="3" subtitle="Ensemble-Methode 2"}
### Gradient Boosting: Schrittweise Fehlerkorrektur
<div class="ml-cols-wide">
<div class="ml-img-card">
<img src="/diagrams/05-gradient-boosting-prinzip.drawio.svg" alt="Schaubild zum Gradient Boosting an einem kranken Patienten mit wahrem Ziel y = 1,00: Schritt 0 startet bei Grundquote p0 = 0,40 (Fehler +0,60 fehlt); Flacher Baum 1 korrigiert gedämpft mit Lernrate eta um +0,25 auf p1 = 0,65 (Restfehler +0,35); Flache Bäume 2 bis M korrigieren weiter auf pm = 0,88 (Treffer Klasse 1)" style="max-height:216px;width:auto;" />
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Prinzip [@friedman2001gbm]</strong>
<ul>
<li>Flache Bäume (Tiefe <code>3–5</code>) lernen <strong>nacheinander die Restfehler</strong> <code>y − p</code> ihrer Vorgänger.</li>
<li><strong>Lernrate η (<code>~0,05</code>):</strong> Jeder Baum korrigiert nur einen kleinen, vorsichtigen Schritt; <em>Early Stopping</em> stoppt vor Overfitting.</li>
</ul>
</div>
<div class="ml-card">
<strong>Praxis-Bibliotheken</strong>
<ul>
<li><strong>XGBoost [@chen2016xgboost]:</strong> Mit Regularisierung &amp; <code>NaN</code>-Pfaden.</li>
<li><strong>LightGBM [@ke2017lightgbm] &amp; <code>HistGradientBoosting</code>:</strong> Faßt Zahlen vorab in <strong>255 Werte-Intervalle</strong> zusammen → 10–20× schneller direkt in <code>scikit-learn</code>!</li>
</ul>
</div>
</div>
</div>

> **Random Forest vs. Gradient Boosting:** **Random Forest** ist der wartungsarme Allrounder ohne viel Tuning; **Gradient Boosting** erreicht mit abgestimmter Lernrate $\eta$ und geringer Tiefe auf tabellarischen Daten meist die höchste Genauigkeit!
<!-- notes -->
Links das Zahlenbeispiel durchgehen: Der Patient gehört in Wahrheit ins Krankenhaus (Ziel 1,00). Startwert ist 0,40 (Fehler +0,60). Baum 1 schiebt vorsichtig um +0,25 auf 0,65; die nächsten flachen Bäume schieben den Rest auf 0,88. Statt eines einzigen riesigen Sprungs führen viele kleine Korrekturschritte sicher ans Ziel!
:::

:::vertiefung{title="Vertiefung 2: Warum heißt es Gradient Boosting? Pseudo-Residuen als Gradient Descent im Funktionenraum"}
Der Name **Gradient Boosting** schlägt eine direkte mathematische Brücke zu unserem **Gradientenabstieg** aus **Vorlesung 4** [@friedman2001gbm]: Statt einzelner Gewichte $w_j$ aktualisiert Gradient Boosting direkt den **Vorhersage-Score $F(x_i)$ an jedem Trainingspunkt $x_i$**! Setzt man $\hat{p}_i = \sigma(F_i) = \frac{1}{1 + e^{-F_i}}$ in den Log-Loss ein, lautet der Verlust:

$$\mathcal{L}\bigl(y_i, F_i\bigr) = -y_i \ln \sigma(F_i) - (1 - y_i) \ln\bigl(1 - \sigma(F_i)\bigr) = \ln(1 + e^{F_i}) - y_i F_i$$

Leitet man diesen Verlust nach dem aktuellen Score $F_i$ ab (Kettenregel, vgl. **Anhang B**), kürzt sich fast alles heraus:

$$\frac{\partial \mathcal{L}(y_i, F_i)}{\partial F_i} = \frac{e^{F_i}}{1 + e^{F_i}} - y_i = \sigma(F_i) - y_i = \hat{p}_i - y_i$$

Die **negative Ableitung** (also exakt die Abstiegsrichtung ins Fehlertal!) ist somit für jeden Trainingspunkt einfach die Differenz zwischen wahrer Klasse und aktueller Wahrscheinlichkeit:

$$r_{i,m} = -\frac{\partial \mathcal{L}\bigl(y_i, F_{m-1}(x_i)\bigr)}{\partial F_{m-1}(x_i)} = y_i - \hat{p}_{i,m-1}$$

In Runde $m$ wird ein kleiner Regressionsbaum $h_m(x)$ auf genau diese **Pseudo-Residuen** $(x_i, r_{i,m})$ trainiert und mit Lernrate $\eta$ addiert: $F_m(x) = F_{m-1}(x) + \eta \, h_m(x)$. (`XGBoost` [@chen2016xgboost] nutzt zusätzlich die zweite Ableitung $\hat{p}_i(1 - \hat{p}_i)$, berechnet pro Blatt also einen präzisen *Newton-Schritt*.)
:::

### Warum Baum-Ensembles auf tabellarischen Daten führen & was Feature Importance zeigt

Halten wir zum Abschluß der Theorie zwei praktisch enorm wichtige Erkenntnisse getrennt und klar fest:

1. **Warum schlagen Baum-Ensembles auf tabellarischen Daten bis heute tiefe neuronale Netze?**
   **Léo Grinsztajn, Edouard Oyallon und Gaël Varoquaux** verglichen **2022** auf der NeurIPS-Konferenz moderne Deep-Learning-Architekturen gegen `RandomForest`, `XGBoost` und `HistGradientBoosting` auf 45 realen Tabellendatensätzen mit umfangreichem Hyperparameter-Tuning für alle Verfahren [@grinsztajn2022tabular]. Die Baum-Ensembles lagen klar vorn, und die Autoren wiesen experimentell **drei Ursachen** nach:
   - *Scharfe Schwellenwerte statt glatter Übergänge:* Neuronale Netze bevorzugen mathematisch glatte, weiche Kurven. Tabellarische Daten aus Wirtschaft, Recht und Medizin enthalten aber oft abrupte Stufen (Steuergrenzen, Tarifstufen, klinische Labor-Grenzwerte), die ein Wenn-Dann-Schnitt exakt trifft.
   - *Unempfindlichkeit gegenüber nutzlosen Zusatzspalten:* Enthält eine Tabelle neben 8 wichtigen Spalten noch 20 irrelevante Spalten, mischt ein neuronales Netz anfangs alle Spalten in seinen Gewichten und verliert spürbar an Testgüte. Ein Baum prüft an jedem Knoten den Reinheitsgewinn: Bringt eine Spalte keinen Gewinn, wird sie schlicht **nicht abgefragt**.
   - *Jede Spalte hat ihre eigene Bedeutung:* Dreht man die Pixel eines Fotos leicht, zeigt es dasselbe Objekt; mischt man in einer Tabelle dagegen *Alter in Jahren* und *Hämoglobin in g/dl* zu einer gedrehten Linearkombination, geht die direkte fachliche Bedeutung der einzelnen Spaltenachsen verloren.

:::slides-only{minutes="2.5" subtitle="Forschungsbefund"}
### Warum Baum-Ensembles auf tabellarischen Daten tiefe Netze schlagen
<div class="ml-cols">
<div class="ml-card">
<strong>NeurIPS-Benchmark über 45 Datensätze [@grinsztajn2022tabular]</strong>
<ul>
<li>Auf strukturierten Tabellen (~<code>1.000</code> bis <code>100.000</code> Zeilen) übertreffen <strong>XGBoost, LightGBM &amp; Random Forest</strong> selbst intensiv getunte tiefe neuronale Netze.</li>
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
   Einen einzelnen kleinen Entscheidungsbaum mit Tiefe 3 kann man ausdrucken und Ast für Ast lesen; bei `200` Bäumen im Random Forest oder Gradient Boosting ist das unmöglich. Als kompakte Zusammenfassung berechnet `model.feature_importances_` deshalb die **Merkmalswichtigkeit (*Feature Importance*)**: Für jede Spalte wird über alle Knoten aller 200 Bäume aufsummiert, **um wie viel diese Spalte die Gini-Unreinheit insgesamt verringert hat**, umgerechnet in Prozent (`Summe = 100 %`).
   - *Wozu das nützlich ist:* Sie erkennen sofort auf einen Blick, ob das Modell fachlich plausible Haupttreiber nutzt (oder versehentlich eine laufende Kundennummer / ein Datenleck ausnutzt!).
   - *Zwei Grenzen, die Sie kennen müssen:* Erstens gibt die Feature Importance **kein Vorzeichen** an (sie zeigt z. B. `21,6 %` Bedeutung für *Thrombozyten*, sagt allein aber noch nicht, ob *hohe* oder *niedrige* Werte das Risiko steigern). Zweitens bevorzugt diese Gini-Summierung Spalten mit sehr vielen verschiedenen Zahlenwerten gegenüber einfachen `0/1`-Spalten und teilt bei zwei stark korrelierten Spalten (etwa *Hämoglobin* und *Hämatokrit*) die Prozentpunkte auf beide auf. Genauere, vorzeichentreue Erklärverfahren (**Permutation Importance** und **SHAP**) lernen Sie in [Vorlesung 09 (Explainable AI)](/09-explainable-ai-fairness/) kennen.

:::slides-only{minutes="2.5" subtitle="Modell-Erklärbarkeit"}
### Feature Importance: Welche Merkmale treiben ein Baum-Ensemble?
<div class="ml-cols">
<div class="ml-card">
<strong>Wie <code>feature_importances_</code> gerechnet wird</strong>
<ul>
<li>200 Bäume lassen sich nicht mehr einzeln auf Papier ablesen.</li>
<li>Das Modell addiert für jede Spalte über alle Splits aller Bäume auf, <strong>wie stark diese Spalte die Unreinheit gesenkt hat</strong> (normiert auf <code>100 %</code>).</li>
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
Die Trennung auf eine eigene Folie zahlt sich gleich in der Case Study direkt aus: Wenn wir in fünf Minuten das echte Feature-Importance-Diagramm der Notaufnahme sehen, wissen die Studierenden schon, warum die sechs korrelierten Spalten des roten Blutbilds ihre Prozente untereinander aufteilen!
:::

---

## Case Study

*Stufe 2: Durchgängige Praxis-Fallstudie auf einem Krankenhaus-Datensatz*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: Krankenhaus-Einweisung
## Ambulant oder stationär auf 4.412 Patientenakten
:::

### Ausgangslage: Ersteinschätzung anhand eines Blutbilds

Versetzen wir uns in die Aufnahme eines Krankenhauses: Täglich werden zahlreiche Patientinnen und Patienten untersucht, denen routinemäßig ein kleines Blutbild abgenommen wird. Stationäre Betten sind knapp; gleichzeitig darf kein ernsthaft kranker Mensch unbehandelt nach Hause geschickt werden. Bereits ein erster Blick auf die Blutplättchen (Thrombozyten) in Abbildung 9 zeigt das typische nicht-lineare Risiko in den Rohdaten. Unsere Fragestellung lautet: **Wie genau läßt sich allein aus acht Standard-Blutwerten, dem Alter und dem Geschlecht vorhersagen, ob eine stationäre Aufnahme (`in = 1`) entschieden wurde oder eine ambulante Behandlung (`out = 0`) ausreichte?**

Wir nutzen dafür den unter **CC BY 4.0** veröffentlichten, anonymisierten Krankenhaus-Datensatz (*EHR Dataset for Patient Treatment Classification*) von **Mujiono Sadikin (2020)** [@sadikin2020ehr] (`datasets/krankenhaus.csv`) mit **4.412 Patientenakten** ohne fehlende Einträge:
- **Rotes Blutbild & Sauerstofftransport (6 Spalten):** `HAEMATOCRIT` (Zellanteil am Blutvolumen in %), `HAEMOGLOBINS` (roter Blutfarbstoff in g/dl), `ERYTHROCYTE` (rote Blutkörperchen in Mio./µl) sowie die drei eng verwandten Kennwerte `MCV` (mittleres Zellvolumen), `MCH` (Hämoglobin je Zelle) und `MCHC` (Hämoglobinkonzentration). *Wichtiger EDA-Befund:* Diese sechs Werte beschreiben dasselbe Transportsystem und korrelieren biologisch stark miteinander.
- **Immunabwehr & Blutgerinnung (2 Spalten):** `LEUCOCYTE` (weiße Blutkörperchen in Tsd./µl, steigen typischerweise bei Entzündungen und Infektionen) sowie `THROMBOCYTE` (Blutplättchen in Tsd./µl für die Blutstillung; hier sind sowohl stark erniedrigte als auch stark erhöhte Werte klinische Warnsignale).
- **Personenmerkmale & Zielklasse:** `AGE` (Alter von `1` bis `99` Jahren), `SEX` (`F` / `M`) sowie die dokumentierte Entscheidung `SOURCE` mit **`2.628` ambulanten Fällen (`out = 0`, `59,6 %`)** und **`1.784` stationären Aufnahmen (`in = 1`, `40,4 %`)**.

:::slides-and-book{minutes="3" subtitle="Praxis-Fallstudie"}
#### Case Study Notaufnahme: Ambulant oder stationär behandeln?
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/05-thrombozyten-u-kurve.png" class="ml-book-tall" alt="Balkendiagramm der stationären Einweisungsquote nach sieben Thrombozyten-Intervallen auf 4.412 Patientenakten: Bei unter 100 Tsd./µl liegt die Quote bei 86,6 %, fällt im Normalbereich 200 bis 349 Tsd./µl auf 30,6 % ab und steigt ab 600 Tsd./µl wieder auf 50,0 % an (U-Form); eine gestrichelte Linie zeigt die Gesamtquote von 40,4 % und eine rot gestrichelte Kurve zeigt schematisch, warum die Logistische Regression diese U-Form verfehlt" style="max-height:214px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 9:</strong> Eigene Darstellung auf Basis von <code>krankenhaus.csv</code> (n = 4.412, CC BY 4.0) [@sadikin2020ehr].</span>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Datensatz (<code>krankenhaus.csv</code>, n = 4.412)</strong>
<ul>
<li><strong>Ziel y:</strong> <code>59,6 %</code> ambulant (<code>2.628</code>) vs. <code>40,4 %</code> stationär (<code>1.784</code>).</li>
<li><strong>Person:</strong> Alter (<code>1–99</code> Jahre) &amp; Geschlecht (<code>F / M</code>).</li>
</ul>
</div>
<div class="ml-card">
<strong>8 Laborwerte des kleinen Blutbilds</strong>
<ul>
<li><strong>Rotes Blutbild (6 korrelierte Spalten):</strong> Hämatokrit, Hämoglobin, Erythrozyten, MCV, MCH, MCHC.</li>
<li><strong>Abwehr &amp; Gerinnung:</strong> Leukozyten &amp; <strong>Thrombozyten</strong> (Blutplättchen).</li>
</ul>
</div>
</div>
</div>

> **Aufgabe:** Aus 8 Blutwerten, Alter und Geschlecht von 4.412 Patienten vorhersagen, ob eine stationäre Aufnahme nötig ist (`40,4 %`) oder eine ambulante Behandlung ausreicht (`59,6 %`).
<!-- notes -->
Kurz die drei wichtigsten Blutgruppen für alle Nicht-Mediziner einordnen: Rotes Blutbild = Sauerstofftransport, Leukozyten = Immunabwehr bei Entzündungen, Thrombozyten = Blutplättchen für die Gerinnung.
:::

### Drei notwendige Vorbereitungsschritte vor dem Training

Bevor der erste Klassifikator trainiert werden kann, führen wir drei gezielte Umwandlungen durch, von denen jede einen konkreten technischen Grund hat:
1. **Textspalten in Zahlenwerte übersetzen (`SEX` und `SOURCE`):** Mathematische Algorithmen berechnen Produkte $w_j x_j$, Abstände oder Größenvergleiche $x_j \le s$ und können mit Textzeichenketten wie `"F"`, `"M"`, `"in"` oder `"out"` nicht direkt rechnen. Wir bilden sie daher eindeutig auf `0` und `1` ab (`.map({"F": 1, "M": 0})` bzw. `.map({"in": 1, "out": 0})`).
2. **Stratifiziert in `70 %` Training (`3.088` Akten) und `30 %` Test (`1.324` Akten) teilen (`stratify=y`):** Bei 4.412 Zeilen liefert ein 70/30-Split mit 1.324 Testpersonen (darunter `535` tatsächlich stationäre Fälle) eine statistisch belastbare Prüfmenge, und `stratify=y` garantiert in beiden Teilen exakt denselben Anteil von `40,4 %` stationären Fällen.
3. **Standardisierung (`StandardScaler`) fest in die Modell-Pipeline einbauen:** In den Rohdaten liegen `THROMBOCYTE` bei Werten um `250` bis `400`, `ERYTHROCYTE` dagegen nur um `4,6`. Ohne Skalierung beherrscht allein die Thrombozyten-Spalte jede Abstandsberechnung (weshalb eine unskalierte `SVC` fast `60 %` aller stationären Patienten übersieht!) und die Optimierung der `LogisticRegression` bricht mit einer `ConvergenceWarning` ab. Die Kapselung in `make_pipeline(StandardScaler(), ...)` behebt beides und berechnet Mittelwert sowie Streuung streng nur auf `X_tr`:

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

*(Für das externe Paket `xgboost` lautet der Aufruf völlig analog `xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05).fit(X_tr, y_tr)` [@chen2016xgboost].)*

:::slides-only{minutes="3" subtitle="Datenvorbereitung"}
### Drei notwendige Vorbereitungsschritte auf `krankenhaus.csv`
<div class="ml-cols">
<div class="ml-card">
<strong>1. Zahlen-Codierung &amp; 70/30-Split</strong>
<ul>
<li><strong>Warum Zahlen?</strong> Gleichungen &amp; Abstände können nicht mit Texten (<code>"F"</code>, <code>"in"</code>) rechnen → Abbildung auf <code>0</code> und <code>1</code>.</li>
<li><strong>Warum <code>stratify=y</code>?</strong> Sichert in <strong>3.088 Trainings-</strong> und <strong>1.324 Testakten</strong> exakt denselben Anteil von <code>40,4 %</code> stationären Fällen.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Warum <code>StandardScaler</code> in die Pipeline muß</strong>
<ul>
<li><code>THROMBOCYTE</code> (~<code>300</code>) hat 65× größere Zahlen als <code>ERYTHROCYTE</code> (~<code>4,6</code>).</li>
<li><strong>Ohne Skalierung:</strong> <code>LogisticRegression</code> konvergiert nicht sauber; unskalierte <code>SVC</code> übersieht <strong>fast 60 %</strong> der stationären Fälle!</li>
<li><strong>Bäume &amp; Ensembles:</strong> Benötigen keine Skalierung.</li>
</ul>
</div>
</div>

> **Merksatz:** Verbinden Sie `StandardScaler()` und Klassifikator immer fest mit `make_pipeline(...)`, damit Skalierung nur auf den Trainingsdaten gelernt und beim Testen automatisch identisch angewandt wird.
<!-- notes -->
Kurz betonen: Keiner dieser drei Schritte ist „Kosmetik". Ohne Schritt 1 wirft Python sofort einen ValueError, ohne Schritt 2 schwankt die Testquote zufällig, und ohne Schritt 3 versagen Logistische Regression und SVM technisch an den unterschiedlichen Einheiten!
:::

### Alle Klassifikationsalgorithmen im direkten Vergleich

Vergleichen wir nun alle besprochenen Algorithmen auf denselben **3.088 Trainingsakten** und **1.324 ungesehenen Testpatienten**. Neben der Gesamt-Trefferquote (*Test-Accuracy*) betrachten wir zwei weitere praxiswichtige Spalten, die wir nächste Woche in **Vorlesung 6** systematisch ausbauen:
- **`Recall stationär` (Trefferquote auf den Kranken / Sensitivität):** Beantwortet die klinisch entscheidende Frage: *„Von allen `535` Testpersonen, die in Wahrheit stationär ins Krankenhaus aufgenommen werden mußten (`y = 1`), welchen Prozentsatz hat das Modell bei der Standardschwelle `0,50` tatsächlich erkannt?"*
- **`ROC-AUC` (Trennqualität der Wahrscheinlichkeiten von `0,50` bis `1,00`):** Mißt unabhängig vom gewählten Schwellenwert, wie sauber das Modell stationären Fällen höhere Wahrscheinlichkeiten gibt als ambulanten Fällen (`0,50` = blinder Münzwurf, `1,00` = perfekte Risikosortierung).

| Klassifikationsalgorithmus | Train-Accuracy | Test-Accuracy | Recall stationär<br />(erkannte Klinikfälle) | ROC-AUC | Fachliche Einordnung des Ergebnisses |
|---|---:|---:|---:|---:|---|
| **0. Mehrheits-Baseline (`Dummy`)** | `59,6 %` | **`59,6 %`** | `0,0 %` | `0,500` | Sagt immer „ambulant": fast `60 %` Treffer, erkennt aber **keinen einzigen** stationären Fall! |
| **1. Einzelbaum (unbegrenzt)** | **`100,0 %`** | **`66,1 %`** | `58,7 %` | `0,649` | **Auswendiglernen (Overfitting):** Trifft im Training 100 %, fällt auf neuen Fällen stark ab. |
| **2. Gaussian Naive Bayes** | `69,8 %` | **`68,7 %`** | `50,3 %` | `0,743` | Zählt die 6 korrelierten Spalten des roten Blutbilds mehrfach und büßt dadurch Genauigkeit ein [@hand2001naivebayes]. |
| **3. Logistische Regression (skaliert)** | `72,1 %` | **`71,7 %`** | `51,0 %` | `0,761` | Stabil ohne Overfitting, kann mit einer Geraden aber keine beidseitigen Blutwert-Schwellen erfassen. |
| **4. k-NN (`k = 11`, skaliert)** | `76,9 %` | **`73,6 %`** | `58,7 %` | `0,784` | Lokaler Nachbarschaftsvergleich übertrifft die Gerade um knapp `+2 Prozentpunkte`. |
| **5. Einzelbaum (`max_depth = 5`)** | `75,6 %` | **`73,9 %`** | `59,8 %` | `0,775` | **Begrenzung der Baumtiefe:** Höchstens 5 Fragen zwingen zu allgemeingültigen Gruppen (`+7,8 %-Punkte`!). |
| **6. SVM (RBF-Kernel, skaliert)** | `78,4 %` | **`74,9 %`** | `56,4 %` | `0,800` | Geschwungene Trennlinie erreicht hohe Sortiergüte (`AUC 0,800`), erkennt bei `0,50` aber weniger Kranke. |
| **7. HistGradientBoosting (`depth=5`)** | `85,6 %` | **`75,2 %`** | `62,6 %` | `0,805` | Teilt Zahlenwerte vorab in 255 Intervalle (Histogramme) ein: trainiert extrem schnell bei hoher Güte [@ke2017lightgbm]. |
| **8. Gradient Boosting (`depth=3`)** | `79,6 %` | **`75,8 %`** | `61,7 %` | **`0,815`** | Beste Risiko-Sortierung aller Verfahren (`AUC 0,815`) bei kleiner Lücke zwischen Training und Test [@friedman2001gbm]. |
| **9. Random Forest (`200 Bäume`)** | `100,0 %` | **`76,0 %`** | **`64,7 %`** | `0,808` | Höchste Test-Accuracy (`76,0 %`) und höchster Recall bei Schwelle `0,50` (`+9,9 %-Punkte` ggü. Einzelbaum!) [@breiman2001randomforest]. |

Was wäre auf Basis dieser Zahlen nun das **ideale Vorgehen, wenn eine Klinik sowohl eine hohe Gesamt-Genauigkeit (*Accuracy*) als auch einen hohen Recall auf den stationären Fällen erreichen will**? Die Antwort besteht aus drei klaren Stufen:
1. **Stärkstes Basismodell nach `ROC-AUC` wählen:** Zuerst nimmt man eines der beiden führenden Baum-Ensembles (**Gradient Boosting** mit `AUC = 0,815` oder **Random Forest** mit `AUC = 0,808`), weil deren geschätzte Wahrscheinlichkeiten $\hat{p}$ kranke und gesunde Fälle über das gesamte Spektrum hinweg am zuverlässigsten trennen.
2. **Schwellenwert gezielt für höheren Recall absenken (Vorlesung 6):** Auf denselben zehn Blutwerten überlappen sich ambulante und stationäre Patienten biologisch. Bei einem festen Datensatz stehen Gesamt-Accuracy und Recall daher ab einem gewissen Punkt in einem **unvermeidbaren Zielkonflikt (*Trade-off*)**: Senkt man die Schwelle von `0,50` beispielsweise auf `0,30` (oder gewichtet übersehene stationäre Fälle beim Training höher über `class_weight="balanced"`), steigt der **Recall auf über `85 %`**, während die Gesamt-Accuracy durch zusätzliche Vorsichts-Untersuchungen leicht auf rund `72 %` nachgibt.
3. **Bessere klinische Merkmale erheben, um beides zugleich über `90 %` zu heben:** Kein noch raffinierterer Algorithmus der Welt kann aus einem kleinen Blutbild allein einen Knochenbruch, Atemnot oder ein auffälliges EKG erraten! Will man *gleichzeitig* über `90 %` Accuracy und über `90 %` Recall erzielen, liegt der größte Hebel nicht im Modellwechsel, sondern in zusätzlichen Eingabemerkmalen (Aufnahmegrund, Blutdruck, Sauerstoffsättigung, CRP-Entzündungswert).

:::slides-only{minutes="3.5" subtitle="Ergebnisse auf 1.324 Testpatienten"}
### Alle Klassifikationsalgorithmen im direkten Vergleich

| Algorithmus (`3.088` Train → `1.324` Test) | Train-Acc | Test-Acc | Recall stationär | ROC-AUC | Einordnung |
|---|---:|---:|---:|---:|---|
| **Mehrheits-Baseline** | `59,6 %` | `59,6 %` | `0,0 %` | `0,50` | Mindestlatte („alle ambulant") |
| **Einzelbaum (unbegrenzt)** | **`100,0 %`** | **`66,1 %`** | `58,7 %` | `0,65` | **Starkes Overfitting!** |
| **Logistische Regression** | `72,1 %` | `71,7 %` | `51,0 %` | `0,76` | Gerade (`Naive Bayes: 68,7 %`) |
| **Einzelbaum (`max_depth=5`)** | `75,6 %` | **`73,9 %`** | `59,8 %` | `0,78` | `+7,8 %-Pkt.` durch Tiefengrenze |
| **SVM (RBF-Kernel)** | `78,4 %` | `74,9 %` | `56,4 %` | `0,80` | Glatte nicht-lineare Grenze |
| **Gradient Boosting (`depth=3`)** | `79,6 %` | **`75,8 %`** | `61,7 %` | **`0,82`** | Höchster AUC (`HistGB: 75,2 %`) |
| **Random Forest (200 Bäume)** | `100,0 %` | **`76,0 %`** | **`64,7 %`** | `0,81` | **Beste Test-Acc &amp; Recall!** |

> Ein ungebremster Einzelbaum fällt durch Overfitting auf `66,1 %` zurück; eine Begrenzung auf 5 Fragen (`73,9 %`) und vor allem **Random Forest (`76,0 %`)** sowie **Gradient Boosting (`75,8 %`)** liefern auf neuen Patienten die genauesten Vorhersagen.
<!-- notes -->
Die drei Baum-Zeilen miteinander verbinden: Einzelbaum ohne Grenze = 66,1 % → Einzelbaum auf 5 Fragen begrenzt = 73,9 % (weil jedes Blatt größere Gruppen zusammenfaßt statt Einzelpersonen auswendig zu lernen) → 200 Bäume im Random Forest = 76,0 %! Und auf die Frage „Wie kriegen wir den Recall von 64,7 % auf >85 %?" hinweisen: Ensemble behalten + Entscheidungsschwelle von 0,50 z. B. auf 0,30 senken (VL 06)!
:::

### Wichtigste Laborwerte und der kritische Übergang zu Vorlesung 06

Abbildung 10 faßt das Modell-Ranking (links) und die **Feature Importance** unseres Random Forest (rechts) visuell zusammen. Mit klarem Abstand wichtigstes Merkmal im Modell sind die **Thrombozyten (`21,6 %`)**, gefolgt von **Leukozyten (`12,3 %`)**, **Hämatokrit (`11,7 %`)**, **Erythrozyten (`10,2 %`)** und dem **Alter (`9,8 %`)**, während das **Geschlecht (`1,8 %`)** kaum Einfluß auf die Einweisung hat.

Ein Blick in die Rohdaten bestätigt exakt unsere Beobachtung aus der Logistischen Regression, warum nicht-lineare Baum-Ensembles hier deutlich überlegen sind. Bei niedrigen Thrombozyten (`< 150 Tsd./µl`) müssen **`78,2 %`** der Patienten stationär aufgenommen werden; im mittleren Normalbereich (`200–350 Tsd./µl`) fällt die stationäre Quote auf **`30,6 %`**, steigt bei stark erhöhten Werten (`> 450 Tsd./µl`: **`38,9 %`**, ab `600 Tsd./µl` sogar **`50,0 %`**) aber wieder spürbar an (vgl. Abbildung 9). Ebenso sehen wir den Korrelations-Effekt der Feature Importance bestätigt: Die sechs biologisch eng gekoppelten Spalten des roten Blutbilds teilen ihren großen gemeinsamen Beitrag von rund `55 %` auf sechs Einzelbalken zwischen `7,7 %` und `11,7 %` auf.

:::slides-and-book{minutes="3.5" subtitle="Modell-Ranking & wichtigste Merkmale"}
#### Vergleich der Test-Genauigkeit & wichtigste Blutwerte im Random Forest

![Zweiteiliges Balkendiagramm auf dem Krankenhaus-Datensatz: Links das horizontale Ranking der Test-Genauigkeit von der Mehrheits-Baseline bei 59,6 % über den unbegrenzten Einzelbaum (66,1 %, rot), Naive Bayes (68,7 %), Logistische Regression (71,7 %), Einzelbaum Tiefe 5 (73,9 %), SVM (74,9 %), HistGradientBoosting (75,2 %) und Gradient Boosting (75,8 %) bis zum Random Forest mit 76,0 %; rechts die Feature Importance des Random Forest mit Thrombozyten an der Spitze (21,6 %), gefolgt von Leukozyten (12,3 %), Hämatokrit (11,7 %), Erythrozyten (10,2 %), Alter (9,8 %) bis Geschlecht (1,8 %)](/figures/05-krankenhaus-case-study.png)

*Abbildung 10: Links der Test-Vergleich auf 1.324 Patienten; rechts der relative Entscheidungsbeitrag (*Feature Importance*) der zehn Merkmale im Random Forest [@sadikin2020ehr; @breiman2001randomforest].*

> Wichtigste Merkmale im Random Forest sind **Blutplättchen (Thrombozyten, `21,6 %`)**, **weiße Blutkörperchen (Leukozyten, `12,3 %`)** und **Hämatokrit (`11,7 %`)**, während das **Geschlecht (`1,8 %`)** für die Einweisungsentscheidung kaum eine Rolle spielt.
<!-- notes -->
Rechts das Balkendiagramm konkret ablesen: Thrombozyten stehen mit 21,6 % klar an der Spitze (weil zu wenig wie zu viel Blutplättchen kritisch sind), danach folgen Entzündungsabwehr (Leukozyten 12,3 %) und die sechs eng verwandten Werte des roten Blutbilds.
:::

Damit schließt unsere Case Study mit einer wichtigen Warnung für den verantwortungsvollen KI-Einsatz: Obwohl Random Forest und Gradient Boosting die Mehrheits-Baseline um über `16 Prozentpunkte` schlagen, übersieht selbst der Random Forest bei der Standardschwelle `0,50` noch **`35,3 %` der stationär behandlungsbedürftigen Patienten** (`189` von `535` Fällen im Testset!). Einen akut kranken Menschen nach Hause zu schicken wiegt medizinisch jedoch viel schwerer als eine vorsorgliche Zweituntersuchung. Wie wir diese beiden Fehlerarten in einer **Konfusionsmatrix** sauber trennen und über den **Schwellenwert** gezielt steuern, klären wir nächste Woche in [Vorlesung 06](/06-modell-evaluation/)!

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
<li>Bei <code>p ≥ 0,50</code> erkennt der Random Forest <code>64,7 %</code> der stationären Fälle, <strong>übersieht aber 35,3 % (189 kranke Patienten!)</strong>.</li>
<li>Einen Notfall heimschicken ist viel schlimmer als ein Zusatz-Check → <strong>Schwellenwert senken in Vorlesung 06!</strong></li>
</ul>
</div>
</div>

> **Überleitung zu Vorlesung 06:** Unsere Baum-Ensembles liefern starke Wahrscheinlichkeiten (`ROC-AUC = 0,815`); nächste Woche lernen Sie, wie man daraus unter realen **Fehlerkosten** sichere Entscheidungen ableitet!
<!-- notes -->
Direkter Brückenschlag zu Woche 6: Heute ging es darum, wie Modelle aus Tabellendaten möglichst gute Wahrscheinlichkeiten lernen. Nächste Woche geht es darum, wie man Modelle verläßlich prüft, Datenlecks verhindert und den Schwellenwert nach realen Fehlerkosten einstellt!
:::

*Die 2D-Entscheidungsgrenzen auf den Krankenhaus-Blutwerten sowie die vollständigen Baumtiefen- und Ensemble-Kurven auf allen 4.412 Patienten können Sie direkt im interaktiven Explorer oben (Abschnitt „Modelle im Vergleich“) erkunden. Zum eigenständigen Nachprogrammieren stehen Ihnen zudem die Begleit-Notebooks unter [`05_krankenhaus_klassifikation.ipynb`](/notebooks/exercises/05_krankenhaus_klassifikation.ipynb) (Übung) sowie [`05_krankenhaus_klassifikation_loesung.ipynb`](/notebooks/solutions/05_krankenhaus_klassifikation_loesung.ipynb) (Lösung) zur Verfügung.*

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
| **0. Vor jedem Modellbau (immer!)** | `DummyClassifier(strategy="most_frequent")` auf stratifiziertem Split (`stratify=y`) | Liefert die Mindestlatte der häufigsten Klasse (z. B. `59,6 %`), die strenger ist als `50 %` Münzwurf. |
| **1. Schnelle Referenz & direkt lesbare Wirkrichtungen** | **Logistische Regression** (`LogisticRegression`) [@cox1958logistic] | `StandardScaler()` in `Pipeline` zwingend; übersieht ohne Zusatzmerkmale beidseitige Risikoschwellen. |
| **2. Einfaches Regelwerk zum Ausdrucken und Diskutieren** | **Flacher Entscheidungsbaum** (`max_depth = 3..5`) [@breiman1984cart] | Keine Skalierung nötig; **niemals** unbegrenzt (`max_depth=None`) nutzen, sonst sofortiges Auswendiglernen! |
| **3. Robuster Standard auf tabellarischen Daten (wenig Tuning)** | **Random Forest** (`n_estimators >= 200`) [@breiman2001randomforest] | Keine Skalierung nötig, parallelisierbar; Feature Importance bei korrelierten Spalten umsichtig lesen. |
| **4. Höchste Genauigkeit auf mittleren bis großen Tabellen** | **Gradient Boosting** (`HistGradientBoosting`, `LightGBM`, `XGBoost`) [@chen2016xgboost; @ke2017lightgbm] | Kleine Lernrate (`0,03–0,10`), flache Bäume (`max_depth = 3..6`) und *Early Stopping* kombinieren. |
| **5. Sehr wenig Daten / Wortzähl-Texte vs. glatte Geometrie** | **Naive Bayes** (Text/wenig Daten) [@hand2001naivebayes] bzw. **SVM mit RBF-Kernel** ($n < 30.000$) [@cortes1995svm] | Naive Bayes meidet man bei stark korrelierten Meßspalten; SVM verlangt `StandardScaler` sowie Tuning von `C` und `gamma`. |

:::slides-only{minutes="3" subtitle="Zusammenfassung · Für die Praxis"}
### Entscheidungs-Kompaß: Welcher Klassifikator für Ihre Tabelle?

| Situation / Ziel | Erste Wahl | Worauf Sie achten müssen |
|---|---|---|
| **0. Pflichtstart immer** | `DummyClassifier` (`stratify=y`) | Häufigste Klasse als Mindestlatte (strenger als 50 %!) |
| **1. Schnelle Referenz** | **Logistische Regression** [@cox1958logistic] | `StandardScaler` Pflicht; erkennt keine U-Schwellen |
| **2. Regeln auf Papier** | **Flacher Baum** (`max_depth=3..5`) | Ungebremst sofortiges Auswendiglernen (`100 %` Train) |
| **3. Robuster Allrounder** | **Random Forest** (`200+` Bäume) [@breiman2001randomforest] | Keine Skalierung; gleichgewichtete Abstimmung senkt Varianz |
| **4. Höchste Genauigkeit** | **Gradient Boosting** (`HistGB` / `XGBoost`) | Kleine Lernrate $\eta$ + flache Tiefe + *Early Stopping* |

> **Bewährter Praxis-Ablauf auf tabellarischen Daten:** `DummyClassifier` $\rightarrow$ `Logistische Regression` (skaliert) $\rightarrow$ `Random Forest` / `HistGradientBoosting`!
<!-- notes -->
Mit dieser kompakten Tabelle haben die Studierenden einen klaren Fahrplan für ihre eigene Projektarbeit: Zuerst Baseline, dann lineare Referenz, dann Baum-Ensemble!
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus & Vorschau auf Vorlesung 06*

Zwei aktuelle Entwicklungen führen direkt über unsere heutigen Baum-Ensembles hinaus:
- **Tabular Foundation Models (`TabPFN`, Noah Hollmann, Frank Hutter et al., *Nature* 2025 [@hollmann2025tabpfn]):** Herkömmliche neuronale Netze starten auf jeder neuen kleinen Tabelle bei null und verlieren dort oft an Rauschen oder irrelevanten Spalten [@grinsztajn2022tabular]. Ein Forschungsteam um die Universität Freiburg ging deshalb einen neuen Weg: Es trainierte einen **Transformer** (die Architektur hinter modernen Sprachmodellen, [Vorlesung 10](/10-sequenzen-transformer-llm/)) einmalig vorab auf **Millionen künstlich erzeugter Tabellendatensätze** mit verschiedensten Schwellenwerten, Ausreißern und fehlenden Einträgen. Übergibt man diesem vortrainierten Modell (`TabPFN v2`) eine neue Tabelle mit bis zu `10.000` Zeilen, liefert es **in rund einer Sekunde ohne klassisches Nachtrainieren** Vorhersagen, die auf kleinen Tabellen oft sogar aufwendig getunte `XGBoost`-Ensembles übertreffen. Auf sehr großen Tabellen mit hunderttausenden Zeilen oder strengen Echtzeit-Vorgaben bleiben `LightGBM` und `XGBoost` dagegen weiterhin führend.
- **Automatisierte Modellkombination (*AutoML*, z. B. `AutoGluon` / `FLAML`):** In Produktivsystemen kombiniert man heute häufig automatisch ein `LightGBM`-, ein `XGBoost`-, ein `RandomForest`- und ein lineares Modell in einer übergeordneten Abstimmung (*Stacking*).
- **Vorschau auf [Vorlesung 06 (Modell-Evaluation, Generalisierung & Fallstricke in der Praxis)](/06-modell-evaluation/):** Nächste Woche lösen wir genau das Dilemma aus unserer Notaufnahme-Studie auf. Sie lernen, Fehlerarten in der **Konfusionsmatrix** (*Precision, Recall, Spezifität, F1, ROC-AUC*) sauber zu trennen und den **Entscheidungsschwellenwert $\tau$** gezielt nach realen **Fehlerkosten** einzustellen. Zudem sichern Sie Modelle per **k-Fold Cross-Validation** gegen **Data Leakage** ab und berechnen mit dem **Satz von Bayes** (*Prävalenz-Falle*), warum selbst ein Test mit „99 % Genauigkeit" bei seltenen Ereignissen überwiegend Fehlalarme liefern kann.

:::slides-only{minutes="3" subtitle="Forschung & Vorschau VL 06"}
### Ausblick: Tabular Foundation Models (`TabPFN`) & Vorlesung 06
<div class="ml-cols">
<div class="ml-card">
<strong>Aktuelle Forschung: TabPFN (<em>Nature</em>, 2025) [@hollmann2025tabpfn]</strong>
<ul>
<li>Einmalig auf <strong>Millionen künstlicher Tabellen</strong> vortrainierter Transformer (Universität Freiburg / Prior Labs).</li>
<li>Liefert auf kleinen Tabellen (<code>≤ 10.000</code> Zeilen) <strong>in ~1 Sekunde</strong> Vorhersagen und übertrifft dort oft sogar getuntes <code>XGBoost</code>.</li>
<li>Ab &gt; <code>100.000</code> Zeilen bleiben <strong>LightGBM &amp; XGBoost</strong> der Standard.</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche in Vorlesung 06</strong>
<ul>
<li><strong>Warum 99 % Accuracy täuschen können:</strong> Konfusionsmatrix, <strong>Precision vs. Recall</strong>, F1 &amp; ROC-AUC.</li>
<li><strong>Schwellenwert &amp; Fehlerkosten:</strong> Wie senken wir die 35 % übersehenen Klinikfälle gezielt ab?</li>
<li><strong>k-Fold Cross-Validation, Data Leakage</strong> &amp; der <strong>Satz von Bayes</strong>!</li>
</ul>
</div>
</div>

> **Fazit zu Vorlesung 05:** Auf tabellarischen Daten bilden **Logistische Regression** (als schnelle Referenz) sowie **Random Forest** und **Gradient Boosting** Ihr stärkstes Modell-Fundament; in **Vorlesung 06** lernen Sie, diese Modelle fehlerfrei zu bewerten!
<!-- notes -->
Runder Abschluß: Von Cox (1958) und Vapnik/Chervonenkis (1974) über Breiman (1984/2001) und XGBoost/LightGBM bis zum Freiburger Nature-Paper TabPFN (2025). Nächste Woche schließen wir Part II mit der Evaluation ab!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

**Stufe 1: Verständnisfragen (ohne Code beantwortbar)**

1. Ein Teammitglied trainiert auf einem Datensatz zur Kreditkartenbetrugserkennung (in dem `99,2 %` aller Zahlungen regulär sind) ein Modell und freut sich über **`99,0 %` Test-Accuracy**. Warum sollten Sie sofort nachhaken, und welchen Vergleichswert prüfen Sie als erstes?
2. Warum benötigt eine `LogisticRegression` oder `SVC(kernel="rbf")` vor dem Training zwingend einen `StandardScaler()`, während ein `DecisionTreeClassifier` oder `RandomForestClassifier` exakt dieselben Entscheidungen trifft, egal ob eine Spalte *Monatsgehalt in Euro* oder *Monatsgehalt in Tausend Euro* heißt?
3. Erklären Sie den Unterschied zwischen **Random Forest (Bagging)** und **Gradient Boosting**: Warum nutzt der Random Forest typischerweise *tiefe* Einzelbäume in gleichgewichteter Abstimmung, Gradient Boosting dagegen *flache* Bäume (`max_depth = 3..5`) mit einer kleinen Lernrate $\eta$?

**Stufe 2: Anwendungs- und Interpretationsaufgaben**

4. Im Krankenhaus-Vergleich erzielte ein unbegrenzter Entscheidungsbaum `100,0 %` Trainings-Genauigkeit und `66,1 %` Test-Genauigkeit; ein Random Forest aus 200 ebenso tiefen Bäumen hatte ebenfalls `100,0 %` Trainings-Genauigkeit, erreichte im Test aber **`76,0 %`**. Warum bricht der Random Forest auf neuen Fällen nicht wie der Einzelbaum ein, und welche Rolle spielt dabei die zufällige Spaltenauswahl $m \approx \sqrt{p}$ pro Knoten?
5. Öffnen Sie das interaktive Experiment (oder `notebooks/marimo/05_klassifikation_grenzen_baeume.py`), schalten Sie auf **„2. Krankenhaus 2D (Thrombozyten/Leuko.)"** um und vergleichen Sie **Logistische Regression**, **Entscheidungsbaum (Tiefe 12)** und **Random Forest**. Warum kann die gerade Linie der Logistischen Regression die stationären Fälle bei sehr niedrigen Thrombozyten *und* stark erhöhten Werten nicht gleichzeitig sauber abtrennen?

**Stufe 3: Vertiefungs-Challenge (Transfer auf Mammographie-Daten)**

6. Öffnen Sie [`05_krankenhaus_klassifikation.ipynb`](/notebooks/exercises/05_krankenhaus_klassifikation.ipynb) (oder laden Sie ergänzend den klassischen *UCI Mammographic Masses*-Datensatz zur Brustkrebs-Abklärung aus `BI-RADS`, `Alter`, `Form`, `Rand` und `Dichte`). Vergleichen Sie `HistGradientBoostingClassifier` direkt auf Daten **mit fehlenden Werten (`NaN`)** gegen eine `Pipeline` aus `SimpleImputer(strategy="median")`, `StandardScaler()` und `LogisticRegression()`. Welches Verfahren erzielt den höheren `ROC-AUC`, und welche Merkmale sind am wichtigsten?

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
- **Zu 1:** Ein simpler `DummyClassifier(strategy="most_frequent")`, der jede Zahlung ungeprüft als regulär (`0`) einstuft, erreicht bereits **`99,2 %` Accuracy**, erkennt aber `0 %` aller Betrugsfälle! Mit `99,0 %` liegt das Modell des Teammitglieds sogar *unter* dieser Mehrheits-Baseline.
- **Zu 2:** Regularisierte lineare Modelle und RBF-Kernel-Abstände hängen direkt von der Zahlengröße der Achsen ab (`1.000 €` Differenz überdeckt `1` Jahr Altersunterschied). Ein Entscheidungsbaum prüft dagegen nur die Reihenfolge innerhalb einer einzelnen Spalte: Die Gruppe `Gehalt > 3.500 €` enthält exakt dieselben Personen wie `Gehalt_in_Tsd > 3,5` (Gini-Unreinheit und Baumstruktur bleiben identisch).
- **Zu 3:** Beim **Random Forest** wird parallel und gleichgewichtet gemittelt: Das Mitteln unabhängiger Bäume verringert Zufallsschwankungen (**Varianz**), kann aber keine zu grobe Grundform korrigieren; daher darf jeder Einzelbaum tief wachsen. Beim **Gradient Boosting** werden Bäume **nacheinander aufaddiert**, um Restfehler Schritt für Schritt abzubauen; wären die Bäume tief und $\eta$ groß, würde schon der erste Baum die Zufälle im Training auswendig lernen.
- **Zu 4:** Im Einzelbaum bestimmt ein einziger zufälliger Ausreißer-Ast die Vorhersage. Im Random Forest erhält jeder Baum andere Bootstrap-Zeilen *und* pro Knoten nur $\sqrt{p} \approx 3$ zufällige Spalten: Dadurch liegen die Zufallsfehler der 200 Bäume an verschiedenen Stellen und gleichen sich in der Abstimmung weitgehend aus, während das echte klinische Signal stabil bleibt.
- **Zu 5:** Sowohl sehr niedrige Thrombozyten (links) als auch hohe Leukozyten/Thrombozyten (oben/rechts) sprechen für eine stationäre Aufnahme, während unauffällige Fälle dazwischen liegen. Eine Gerade teilt die Fläche nur einmal gerade durch; der tiefe Einzelbaum (Tiefe 12) zerfällt in viele kleine Rausch-Rechtecke (`Overfitting`), während der Random Forest den Risikobereich ruhig umrandet.
- **Zu 6:** `HistGradientBoostingClassifier` lernt an jedem Knoten automatisch mit, welchem Ast fehlende Werte (`NaN`) zugeordnet werden sollten, und übertrifft auf gemischten medizinischen Tabellen mit fehlenden Einträgen eine einfach median-imputierte Logistische Regression im `ROC-AUC` typischerweise um `3` bis `5` Prozentpunkte.
:::

---

## Literatur und weitere Links

*Stufe 2/3: Verifizierte Primärquellen, Standardwerke & interaktive Ressourcen*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **G. James, D. Witten, T. Hastie, R. Tibshirani & J. Taylor (2023), *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Kapitel 4 (*Classification*) & Kapitel 8 (*Tree-Based Methods*) [@james2023islp]:** Kostenlos als PDF auf `statlearning.com` verfügbar; erklärt Logistische Regression, Naive Bayes, Entscheidungsbäume, Bagging, Random Forests und Boosting anschaulich und mit direkt ausführbarem Python-Code.
- **L. Breiman (2001), *Random Forests* [@breiman2001randomforest] & T. Chen, C. Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* [@chen2016xgboost]:** Zwei der einflußreichsten Originalarbeiten des maschinellen Lernens; Breimans Artikel liest sich gut zugänglich und zeigt klar, wie Varianz und Unabhängigkeit zwischen Bäumen zusammenspielen.
- **L. Grinsztajn, E. Oyallon & G. Varoquaux (2022), *Why do tree-based models still outperform deep learning on tabular data?* [@grinsztajn2022tabular]:** Empfehlenswerte Lektüre für alle, die die drei strukturellen Gründe für die Stärke baumbasierter Ensembles auf tabellarischen Daten im Original nachlesen möchten (frei auf arXiv zugänglich).
- **N. Hollmann, S. Müller, L. Purucker, F. Hutter et al. (2025), *Accurate predictions on small data with a tabular foundation model (TabPFN)* [@hollmann2025tabpfn]:** Zeigt anschaulich, wie vortrainierte Transformer-Modelle nun auch für kleinere tabellarische Datensätze nutzbar werden.

### Weitere geprüfte Links

- **R2D3: Visuelle, scrollbare Einführung in Entscheidungsbäume (auf Deutsch):** [http://www.r2d3.us/visuelle-einfuehrung-ins-maschinelle-lernen-teil-1/](http://www.r2d3.us/visuelle-einfuehrung-ins-maschinelle-lernen-teil-1/)
- **MLU-Explain (Amazon Machine Learning University): Interaktive Artikel zu Logistic Regression, Decision Trees & Random Forest:** [https://mlu-explain.github.io/](https://mlu-explain.github.io/)
- **Offizielle `scikit-learn`-Dokumentation zu Ensembles & `HistGradientBoostingClassifier`:** [https://scikit-learn.org/stable/modules/ensemble.html](https://scikit-learn.org/stable/modules/ensemble.html)
- **Originaldatensatz der Case Study (*EHR Dataset for Patient Treatment Classification*, CC BY 4.0):** [https://doi.org/10.17632/7kv3rctx7m.1](https://doi.org/10.17632/7kv3rctx7m.1)
