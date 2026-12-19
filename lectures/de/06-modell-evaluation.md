---
id: "06"
order: 6
act: 2
title: "Modell-Evaluation & Fallstricke"
subtitle: "Generalisierung, Konfusionsmatrix, Data Leakage & Satz von Bayes"
leitfrage: "Woher wissen wir, ob ein Modell wirklich gut ist oder uns täuscht? Welche systematischen Schwächen gibt es, und was kann man dagegen tun?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Stellen Sie sich vor, ein Software-Anbieter präsentiert einer Bank ein neues KI-System zur Betrugserkennung auf Kreditkartenzahlungen oder einer Klinik einen neuen Schnelltest für eine seltene Stoffwechselerkrankung. Das Verkaufsargument klingt unwiderlegbar: **„Unser Modell erreicht im Test 99,0 % Genauigkeit (*Accuracy*)!"** Sollten Sie das System kaufen?

Rechnen wir zehn Sekunden im Kopf nach: Wenn im Alltag nur `1 %` aller Kartenzahlungen betrügerisch sind (bzw. nur `1 %` aller Getesteten die seltene Krankheit trägt) und `99 %` völlig unauffällig sind, dann erreicht ein winziges Programm aus einer einzigen Codezeile (`gib immer „unauffällig" zurück`) ebenfalls exakt **`99,0 %` Genauigkeit**, ohne jemals einen einzigen Betrugsfall oder eine einzige kranke Person zu erkennen! Noch tückischer wird es im umgekehrten Fall: Selbst wenn der Test tatsächlich `99 %` aller Kranken erkennt und bei `95 %` aller Gesunden Entwarnung gibt, sind bei einer seltenen `1-%`-Erkrankung am Ende **fünf von sechs positiven Alarmen reine Fehlalarme** (**Prävalenz-Falle / *Base-Rate Fallacy*** [@eddy1982clinical], [@gigerenzer1995frequencies]).

Genau an einer solchen Schwelle hatten wir **Vorlesung 5** beendet: Auf unserem Krankenhaus-Datensatz (`krankenhaus.csv`, 4.412 Patienten [@sadikin2020ehr]) schlug der **Random Forest** mit **`76,0 %` Test-Genauigkeit** alle einfachen Verfahren deutlich. Doch bei der voreingestellten Standardschwelle `0,50` übersah selbst dieses beste Modell **`35,3 %` aller stationär behandlungsbedürftigen Patienten** (`189` von `535` echten Notfällen im Testset!). Wer Modelle nur nach einer einzigen Prozentzahl beurteilt oder ein Trainingsprotokoll ungeprüft übernimmt, tappt in der Praxis fast unweigerlich in kostspielige oder gefährliche Fehlentscheidungen [@domingos2012], [@kapoor2023leakage].

- **Medizin & Psychologie:** Ein übersehener Tumor (*False Negative*) hat völlig andere menschliche Folgen als eine vorsorgliche Zweituntersuchung (*False Positive*); zudem hängt die Aussagekraft jedes positiven Befunds drastisch von der Grundhäufigkeit (*Prävalenz*) ab [@eddy1982clinical].
- **Wirtschaft, Marketing & Finanzen:** Im Direktmarketing kostet ein vergeblicher Telefonanruf wenige Euro, während ein gewonnener Festgeldvertrag ein Vielfaches einbringt [@moro2014bank]. Umgekehrt vernichtet ein einziger unentdeckter Kreditausfall die Zinsmarge Dutzender guter Verträge.
- **Wissenschaft & KI-Projekte:** Eine vielbeachtete Untersuchung von **Sayash Kapoor und Arvind Narayanan (2023)** deckte in Hunderten veröffentlichter wissenschaftlicher ML-Studien aus 17 Fachdisziplinen versteckte **Datenlecks (*Data Leakage*)** auf, durch die Modelle im Labor glänzten und auf echten neuen Daten versagten [@kapoor2023leakage].

:::slides-only{minutes="3" subtitle="Motivation & Alltagsrelevanz"}
### Wenn „99 % Genauigkeit" wertlos ist: Warum Evaluation Sie vor Täuschung schützt
- **Das 99-%-Rätsel:** Sind nur `1 %` aller Kartenzahlungen Betrug, schafft ein Einzeiler (*„immer regulär"*) sofort **99,0 % Genauigkeit**, erkennt aber **0 % aller Betrugsfälle**!
- **Offene Rechnung aus VL 05 (`krankenhaus.csv`):** Unser bester Random Forest erreichte `76,0 %` Test-Accuracy, **übersah bei Schwelle `0,50` aber 189 von 535 stationären Notfällen (`35,3 %`)** [@sadikin2020ehr].
- **Wissenschaft & Praxis:** Hunderte publizierter KI-Studien stellten sich nachträglich als **Data Leakage** (unbemerkter Blick in die Lösung) heraus [@kapoor2023leakage].
- **Warum das jede Disziplin betrifft:** Egal ob Sie Modelle selbst bauen, in Fachabteilungen einkaufen oder in Studien begutachten: **Evaluation ist Ihr Schutzschild gegen Selbstbetrug.**

> Ein Modell zu trainieren dauert heute in Python drei Zeilen Code; verläßlich zu prüfen, ob es im echten Alltag trägt oder nur täuscht, ist die eigentliche Kernkompetenz im Machine Learning!
<!-- notes -->
Mit der Einkaufsfrage in den Hörsaal starten: „Wer von Ihnen würde einen Betrugsfilter mit 99 % Genauigkeit kaufen?" Kurz warten, dann auflösen: Ohne Vergleichsmaßstab (Baseline), ohne Blick auf die einzelnen Fehlerarten und ohne Prüfung auf Datenlecks ist jede einzelne Genauigkeitszahl wertlos!
:::

Um systematisch zu verstehen, *wo* ein Modell uns täuschen kann, brauchen wir zuerst ein glasklares Bild davon, **welche Schritte ein überwachtes Modell vom Rohdatensatz über das Training und die Prüfung bis in den Live-Betrieb durchläuft** (Abbildung 1). Während in der **Trainingsschleife (Schritt 2)** die Modellgewichte $(w, b)$ nach jedem Fehlervergleich verändert werden, wird das Modell für die **Abschlußprüfung (Schritt 3)** und den **Live-Betrieb (Schritt 4)** fest eingefroren:

:::slides-and-book{minutes="3" subtitle="Gesamtablauf im Überblick"}
#### Vom Rohdatensatz zum Live-Betrieb: Training, eingefrorene Prüfung & Produktion

![Vierteiliges Ablaufdiagramm des überwachten Lernens: 1. Datenaufteilung zerlegt die Gesamttabelle (X, y) in Trainingsdaten (60 bis 70 % für Gewichte), Validierung bzw. k-Fold CV (für Hyperparameter) und den versiegelten Testtresor (20 bis 30 %); 2. Training mit offenen Gewichten durchläuft Vorwärtsrechnung, Fehlermessung gegen y_train und Parameter-Update über Batches und Epochen; 3. Prüfung mit fest eingefrorenen Gewichten berechnet Konfusionsmatrix, ROC-AUC, PR-AUC sowie kostenoptimale Schwellenwerte auf X_test; 4. Live-Betrieb in der Cloud beantwortet Echtzeit-Anfragen per API und überwacht das System auf Data und Concept Drift für gezieltes Retraining](/diagrams/06-training-vs-evaluation-ablauf.drawio.svg)

*Abbildung 1: Die vier Phasen eines überwachten ML-Systems. Entscheidend ist die scharfe Grenze zwischen **Schritt 2 (Gewichte offen, Lernen erlaubt)** und **Schritt 3 (Gewichte eingefroren, ehrliche Prüfung auf ungesehenen Testdaten)** [@james2023islp], [@ng2018yearning].*

> **Grundregel:** Solange noch irgendein Parameter, eine Skalierung oder ein Hyperparameter angepaßt wird, befinden Sie sich im **Training (Schritt 2)**; der **Testtresor (Schritt 3)** wird erst ein einziges Mal mit vollständig eingefrorenem Modell geöffnet!
<!-- notes -->
Diese Grafik verankert das Fundament aus Vorlesung 04 und 05: Links die strikte Dreiteilung der Daten, in der Mitte die Trainingsschleife (Vorhersage -> Fehler messen -> Gewichte anpassen), rechts daneben das eingefrorene Modell auf dem Testtresor und schließlich rechts außen der Live-Betrieb in der Cloud, in dem es gar kein bekanntes y mehr gibt!
:::

Nach diesem sechsten Kapitel (dem Abschluß von **Part II: Klassisches Machine Learning**) können Sie:
1. Anhand der **Fehler-Landkarte des ML-Lebenszyklus** erklären, in welcher Projektphase welche systematischen Fehler entstehen, und den **Bias-Varianz-Kompromiß** sowie die **3-stufige Baseline-Hierarchie** sicher anwenden.
2. Daten sauber per **Train/Validation/Test**, **stratifizierter k-Fold Cross-Validation** [@kohavi1995cv] und **zeitlichem Split** prüfen, Hyperparameter effizient mit **Random Search** [@bergstra2012randomsearch] abstimmen und die drei Hauptformen von **Data Leakage** [@kaufman2012leakage], [@kapoor2023leakage] durch Pipelines verhindern.
3. Aus der **Konfusionsmatrix** die Kennzahlen **Precision**, **Recall (Sensitivität)**, **Spezifität** und **F1-Score** ableiten, erklären, warum die **Precision-Recall-Kurve** bei seltenen Zielklassen ehrlicher informiert als die **ROC-Kurve** [@fawcett2006roc], [@saito2015pr], und den **Entscheidungsschwellenwert** nach asymmetrischen Fehlerkosten einstellen.
4. Mit dem **Satz von Bayes** [@bayes1763essay] und **natürlichen Häufigkeiten** [@gigerenzer1995frequencies] die **Prävalenz-Falle (*Base-Rate Fallacy*)** auflösen und den Effekt eines zweiten Bestätigungstests berechnen.
5. Auf dem realen **Direktmarketing-Datensatz einer portugiesischen Bank** (41.188 Telefonkontakte [@moro2014bank], [@moro2014bankdataset]) ein verstecktes Target Leakage (`duration`) sowie einen Finanzkrisen-Drift entlarven und den Kampagnengewinn in Euro über den Schwellenwert optimieren.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## Fehler-Landkarte, Bias-Varianz-Kompromiß & Baseline-Hierarchie
:::

### Die Fehler-Landkarte: Wo schleichen sich Täuschungen entlang des Lebenszyklus ein?

Wenn ein Machine-Learning-System in der Realität scheitert, liegt die Ursache fast nie daran, daß `scikit-learn` eine Summe falsch ausgerechnet hätte. Vielmehr schleichen sich **systematische Verzerrungen und methodische Fehler** genau an den Übergängen unseres Lebenszyklus ein [@suresh2021harm], [@kapoor2023leakage]. Legen wir eine diagnostische Lupe direkt über die Phasen aus Abbildung 1, erhalten wir die **Fehler-Landkarte** dieser Vorlesung (Abbildung 2):

1. **Beim Datensammeln (Phase 1):** Fehlen ganze Bevölkerungsgruppen oder überleben nur erfolgreiche Fälle in der Datenbank (*Selection* und *Survivorship Bias* aus **Vorlesung 2**), lernt das Modell auf einem Zerrbild der Wirklichkeit. Ist die gesuchte Zielklasse extrem selten (z. B. `1 %` Betrug), legt das bereits den Grundstein für das Accuracy-Paradoxon und die Prävalenz-Falle.
2. **Beim Aufbereiten & Aufteilen (Phase 2):** Hier lauert mit **Data Leakage** die gefährlichste technische Falle der Praxis [@kaufman2012leakage]: Fließt Wissen aus den Testdaten oder gar aus der Zukunft (wie die Gesprächsdauer `duration` *nach* einem Werbeanruf) in das Training ein, erzielt das Modell traumhafte Laborwerte und bricht am ersten Tag im Live-Betrieb ein.
3. **Beim Trainieren & Tunen (Phase 3):** Ein zu starres Modell übersieht das Grundmuster (**Underfitting**), ein ungebremstes Modell lernt zufälliges Rauschen auswendig (**Overfitting**). Und wer dutzende Male an Hyperparametern dreht und jedes Mal auf denselben Testdatensatz schaut, paßt sein Modell schleichend an genau diesen Testbogen an (*Testset-Overfitting*).
4. **Beim Evaluieren & Entscheiden (Phase 4):** Falsche Metriken (*Accuracy* bei unbalancierten Klassen), das blinde Festhalten an der Standardschwelle `0,50` trotz völlig ungleicher Fehlerkosten sowie die Vernachlässigung der Grundhäufigkeit (**Satz von Bayes**) führen trotz sauber trainierter Modelle zu teuren Fehlentscheidungen.
5. **Im Live-Betrieb (Phase 5):** Selbst ein ehrlich geprüftes Modell altert, sobald sich draußen in der Welt die Eingangsdaten (**Data Drift**) oder das Verhalten der Menschen (**Concept Drift**, etwa nach einem Zinssturz in einer Finanzkrise) verändern [@sculley2015debt].

:::slides-and-book{minutes="3" subtitle="Wegweiser durch Vorlesung 06"}
#### Fehler-Landkarte im ML-Lebenszyklus: Systematische Fallen & Gegenmaßnahmen

![Fünfspaltige Fehler-Landkarte entlang des ML-Lebenszyklus mit roten Fehlerboxen in der Mitte und grünen Gegenmaßnahmen unten: 1. Datensammeln (Selection/Survivorship Bias, seltene Zielklasse -> EDA und Grundquote prüfen); 2. Aufbereiten und Split (Data Leakage durch Skalieren vor dem Split, Zukunftsspalten wie duration oder Zufalls-Split bei Zeitreihen -> erst teilen, dann Pipeline und zeitlicher Split); 3. Training und Tuning (Underfitting, Overfitting, Tuning auf X_test -> stratifizierte k-Fold CV und versiegeltes X_test); 4. Evaluation und Urteil (Accuracy-Paradoxon, starre Schwelle 0,50, Prävalenz-Falle -> Baseline, Konfusionsmatrix, PR-Kurve, Kosten-Schwelle und Häufigkeitsbaum); 5. Live-Betrieb (Data Drift, Concept Drift, Feedback-Schleifen -> MLOps-Monitoring, Retraining und A/B-Tests)](/diagrams/06-fehlerquellen-lebenszyklus.drawio.svg)

*Abbildung 2: Systematische Fehlerquellen von der Datenerhebung bis zum Live-Betrieb und ihre jeweiligen Gegenmaßnahmen (eigene Darstellung in Anlehnung an Suresh & Guttag, 2021 [@suresh2021harm], sowie Kapoor & Narayanan, 2023 [@kapoor2023leakage]).*

> **Leitidee:** Jede Phase des Lebenszyklus hat ihre eigene typische Täuschung, und für jede dieser Täuschungen gibt es eine konkrete handwerkliche Schutzmaßnahme!
<!-- notes -->
Diese Übersicht dient als Landkarte für die gesamte heutige Sitzung: Phase 1 kennen die Studierenden aus Vorlesung 02; heute meistern wir systematisch Phase 2 (Data Leakage), Phase 3 (Bias-Varianz & Cross-Validation), Phase 4 (Konfusionsmatrix, Kosten-Schwellenwert & Bayes) und im Ausblick sowie in der Case Study Phase 5 (Drift im Live-Betrieb)!
:::

### Generalisierung und der Bias-Varianz-Kompromiß

Knüpfen wir an unsere **Kernthese des gesamten Kurses** aus Vorlesung 1 an: *Machine Learning bedeutet, Muster in Daten so zu komprimieren, daß sie auf unbekannte Fälle generalisieren [@schmidhuber2009compression], [@domingos2012].* Die bekannte **Prüfungsvorbereitungs-Analogie** bringt die beiden entgegengesetzten Irrwege sofort auf den Punkt:
- **Underfitting (*Unteranpassung / hoher Bias*):** Sie lesen vor der Klausur nur das Inhaltsverzeichnis. Ihr mentales Modell ist viel zu grob: Sie scheitern schon an den Übungsaufgaben zu Hause (**hoher Trainingsfehler**) und erst recht in der echten Klausur (**hoher Testfehler**). Beispiele aus Vorlesung 4 und 5: eine starre Gerade auf einer Wellenlinie oder auf U-förmigen Blutwert-Risiken.
- **Overfitting (*Überanpassung / hohe Varianz*):** Sie fotografieren drei alte Klausuren ab und lernen jede einzelne Lösung samt Druckfehlern Wort für Wort auswendig, ohne die Regeln dahinter zu verstehen. Zu Hause auf den Altklausuren erzielen Sie **`100 %` (`Trainingsfehler ≈ 0`)**; sobald in der echten Prüfung neue Zahlen stehen, stürzen Sie ab (**hoher Testfehler**). Warum heißt das *hohe Varianz*? Weil ein zweiter Studierender, der zufällig drei *andere* Altklausuren auswendig lernt, völlig andere Zufallsregeln abspeichert: Das Modell schwankt extrem von Stichprobe zu Stichprobe [@james2023islp].

Trägt man die Modellkomplexität von links (sehr einfach) nach rechts (sehr komplex) auf, sinkt der **Trainingsfehler** monoton immer weiter ab. Der entscheidende **Validierungs- und Testfehler** bildet dagegen eine charakteristische **U-Kurve** (Abbildung 3), deren Talsohle das bestmögliche Generalisierungs-Modell markiert:

:::slides-and-book{minutes="3" subtitle="Kernprinzip der Generalisierung"}
#### Der Bias-Varianz-Kompromiß: Trainingsfehler vs. U-Kurve auf neuen Daten

![Kurvendiagramm des Bias-Varianz-Kompromisses über der Modellkomplexität von sehr einfach links bis sehr komplex rechts: Oben verläuft waagerecht gestrichelt die simpelste Baseline; die blaue Kurve des Trainingsfehlers fällt stetig gegen null ab; die rote Kurve des Validierungs- und Testfehlers bildet eine U-Kurve mit hohem Fehler links im gelben Bereich 1. Underfitting (Hoher Bias: zu starr), ihrem Minimum in der grünen Mitte 2. Bestes Modell (Generalisierung) und starkem Wiederanstieg rechts im roten Bereich 3. Overfitting (Hohe Varianz: Rauschen), wo eine große Lücke zum niedrigen Trainingsfehler klafft](/figures/06-bias-varianz-kurve.png)

*Abbildung 3: Mit wachsender Modellkomplexität sinkt der Trainingsfehler (blau) immer weiter, während der Fehler auf ungesehenen Daten (rot) ab dem Optimum wieder ansteigt (**Overfitting**) [@james2023islp], [@domingos2012].*

> Ein niedriger Trainingsfehler beweist überhaupt nichts über Generalisierung: Erst der Scheitelpunkt der **U-Kurve auf ungesehenen Daten** trennt echte Muster-Kompression von bloßem Auswendiglernen!
<!-- notes -->
Drei Diagnose-Blicke einüben, die in jedem Praxisprojekt sofort helfen: 1. Train schlecht UND Test schlecht -> Underfitting (komplexeres Modell oder bessere Merkmale nötig). 2. Train sehr gut, Test viel schlechter (große Lücke rechts!) -> Overfitting (Regularisierung, Tiefengrenze, Ensemble oder mehr Trainingsdaten nötig). 3. Noch schlechter als die gestrichelte Baseline -> Bug oder unbrauchbare Merkmale!
:::

### Die 3-stufige Baseline-Hierarchie: Woran erkennen wir, ob ein Modell „gut" ist?

Auf Abbildung 3 verläuft oben eine gestrichelte horizontale Linie: die **Baseline**. Ob `76 %` Genauigkeit in der Notaufnahme oder `63.000 $` RMSE bei Immobilienpreisen gut oder schlecht sind, läßt sich niemals an der nackten Zahl allein ablesen, sondern immer erst an einer **dreistufigen Vergleichsleiter** [@ng2018yearning]:
1. **Stufe 1: Triviale Null-Regel (`DummyRegressor` / `DummyClassifier`):** Was erreicht ein System völlig ohne Merkmalswissen allein durch Vorhersage des Trainings-Mittelwerts (Regression, VL 04) bzw. der häufigsten Klasse (Klassifikation, VL 05)? Schlägt Ihr Modell nicht einmal diese Latte, steckt ein Programmierfehler im Code oder die Merkmale tragen kein Signal.
2. **Stufe 2: Einfaches, transparentes Referenzmodell + Heuristik:** Was leistet die bisherige Faustregel der Fachabteilung (z. B. *„Rufe Kunden an, die schon letztes Jahr gekauft haben"*) oder eine sauber skalierte Lineare bzw. Logistische Regression? Ein komplexes Ensemble oder tiefes Netz rechtfertigt seinen Mehraufwand nur, wenn es diese einfache Referenz spürbar schlägt.
3. **Stufe 3: Menschliche Leistung (*Human-Level Baseline*) bzw. theoretisches Datenlimit (*Bayes Error*):** Wie treffsicher urteilt eine erfahrene Ärztin anhand *genau derselben* zehn Laborwerte [@ng2018yearning]? Erinnern wir uns an den Schluß von Vorlesung 5: Liegen gesunde und kranke Patienten in denselben Blutwerten biologisch übereinander, kann *kein* Algorithmus der Welt auf diesen zehn Spalten `99 %` erreichen; die Decke läßt sich dann nur durch bessere Eingabedaten anheben.

:::slides-only{minutes="2.5" subtitle="Vergleichsmaßstab"}
### Die 3-stufige Baseline-Hierarchie: Wann ist ein Modell wirklich gut?
<div class="ml-cols">
<div class="ml-card">
<strong>Die 3 Vergleichsstufen vor jedem Jubel</strong>
<ol>
<li><strong>Triviale Null-Regel (<code>Dummy</code>):</strong> Mittelwert bzw. häufigste Klasse (z. B. <code>59,6 %</code> Klinik, <code>88,7 %</code> Bank).</li>
<li><strong>Einfache Referenz:</strong> Bisherige Fach-Faustregel oder skalierte <strong>Lineare / Logistische Regression</strong>.</li>
<li><strong>Mensch / Datenlimit:</strong> Fachperson auf <em>denselben</em> Merkmalen [@ng2018yearning].</li>
</ol>
</div>
<div class="ml-card">
<strong>Schnelldiagnose für Ihr Projekt</strong>
<ul>
<li><strong>Modell ≤ Stufe 1:</strong> Code-Fehler oder Merkmale ohne Vorhersagekraft.</li>
<li><strong>Komplexes Modell ≈ Stufe 2:</strong> Einfaches, erklärbares Modell bevorzugen!</li>
<li><strong>Modell ≈ Stufe 3, aber zu schwach:</strong> Nicht weiter tunen, sondern <strong>bessere Merkmale</strong> erheben (VL 05).</li>
</ul>
</div>
</div>

> **Merksatz:** Nennen Sie in Berichten, Abschlußarbeiten und Präsentationen **niemals** eine Modellmetrik ohne die zugehörige **Baseline** direkt daneben!
<!-- notes -->
Diese 3er-Leiter (aus Folie 52 der alten Vorlesung 06 weiterentwickelt mit Andrew Ngs Machine Learning Yearning) spart in der Praxis Monate: Wer nahe am menschlichen Limit auf denselben 10 Spalten feststeckt, verschwendet mit Hyperparameter-Tuning nur Rechenzeit und braucht statt dessen neue Datenquellen!
:::

---

## Detaillierung

*Stufe 2: Intuition, Mechanik, systematische Schwächen & Python-Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung I: Sauber prüfen & Data Leakage verhindern
## Kreuzvalidierung, Hyperparameter-Suche & die Nr.-1-Praxisfalle
:::

### Train / Validation / Test, Kreuzvalidierung und zeitliche Splits

Warum genügt der einfache `70/30`-Split aus Vorlesung 4 und 5 nicht mehr, sobald wir **verschiedene Algorithmen vergleichen und Hyperparameter einstellen** (etwa Baumtiefe `max_depth`, Anzahl Nachbarn `k` oder Lernrate $\eta$)?

Angenommen, Sie probieren `50` verschiedene Hyperparameter-Kombinationen aus und prüfen jede davon auf `X_test`. Selbst wenn einige Kombinationen nur durch pures Zufallsglück auf genau diesen Testpersonen `1,2 Prozentpunkte` besser abschneiden, wählen Sie am Ende den glücklichsten Zufallssieger aus. Ihr gemeldeter Testwert ist dann **systematisch zu optimistisch**: Sie haben Ihr Modell über die Hintertür der Modellauswahl an `X_test` angepaßt!

Deshalb trennt man Modellauswahl und Endprüfung strikt voneinander [@james2023islp], [@kohavi1995cv]:
- **Bei sehr großen Datensätzen ($n > 50.000$):** Eine feste Dreiteilung in **Training** (z. B. `70 %`), **Validierung** (`15 %`, für Modellwahl und Hyperparameter) und **Testtresor** (`15 %`, einmalige Endprüfung).
- **Der Goldstandard bei kleinen bis mittleren Tabellen ($n \le 50.000$): $k$-fache Kreuzvalidierung (*$k$-Fold Cross-Validation*, Abbildung 4 oben):** Man legt zunächst `20–30 %` als unberührten **Testtresor** beiseite. Die verbleibenden Trainingsdaten teilt man in $k$ gleich große Scheiben (*Falten / Folds*, standardmäßig $k = 5$ oder $k = 10$ [@kohavi1995cv]). Nun wird fünfmal hintereinander trainiert: Jedes Mal dient eine andere Scheibe als Validierungsmenge und die übrigen vier als Trainingsmenge. Bei Klassifikation nutzt man grundsätzlich **`StratifiedKFold`**, damit jede Scheibe denselben Klassenanteil behält [@kohavi1995cv]. Am Ende mittelt man alle fünf Ergebnisse (inklusive Standardabweichung, z. B. `ROC-AUC = 0,795 ± 0,011` für unseren Klinik-Random-Forest): So wurde jede Trainingszeile genau einmal fair geprüft, ohne eine einzige Zeile aus dem Testtresor anzurühren!
- **Pflicht-Ausnahme bei Zeitstempeln oder Gruppen (Abbildung 4 unten):** Haben Zeilen eine **zeitliche Reihenfolge** (Aktien, Wetter, Verkäufe von 2008 bis 2010), darf **niemals** zufällig gemischt werden, weil sonst Ereignisse vom Mittwoch genutzt werden, um den Dienstag vorherzusagen! Hier liegen Trainingsdaten streng in der Vergangenheit und Validierungs-/Testdaten in der Zukunft (`TimeSeriesSplit`). Stammen mehrere Zeilen von **derselben Person** (z. B. zehn Laborbesuche desselben Patienten), hält `GroupKFold` alle Zeilen einer Person zusammen in derselben Scheibe, damit das Modell nicht bloß den Patienten wiedererkennt.

:::slides-and-book{minutes="3" subtitle="Robuste Datenaufteilung"}
#### Stratifizierte 5-Fold Cross-Validation & Zeitlicher Split bei Zeitreihen

![Zweiteiliges Schema zur Datenaufteilung: Oben Teil A zeigt die stratifizierte 5-Fold Cross-Validation auf den 70 % Trainingsdaten mit fünf Läufen, in denen das grüne Validierungs-Fünftel schrittweise von links nach rechts durchwandert und die vier blauen Fünftel trainieren, während rechts die 30 % unberührten Testdaten als gesperrter Testtresor nur einmal ganz am Schluß geöffnet werden; unten Teil B zeigt den zeitlichen Split bei Zeitstempeln, bei dem die Vergangenheit (z. B. Mai 2008 bis Juli 2009) das Training bildet und ausschließlich auf die Zukunft (2009 bis November 2010) getestet wird](/diagrams/06-cv-und-splits.drawio.svg)

*Abbildung 4: Oben rotiert die **5-Fold Cross-Validation** fünfmal durch die Trainingsdaten, während der Testtresor rechts versiegelt bleibt [@kohavi1995cv]; unten erzwingt eine Zeitachse die strikte Trennung in Vergangenheit und Zukunft.*

> **Merksatz:** Nutzen Sie **stratifizierte 5-Fold Cross-Validation** für Modellwahl und Hyperparameter, **zeitliche Splits** bei Zeitstempeln und öffnen Sie den **Testtresor** erst ganz am Schluß für das fertige Siegermodell!
<!-- notes -->
Warum ist 5-Fold CV besser als ein einzelnes kleines Validierungsset? Weil bei 3.000 Trainingszeilen ein einzelnes 15-%-Validierungsset nur 450 Zeilen hätte und stark vom Zufall des Schnitts abhinge. Über 5 rotierende Läufe dient jede der 3.000 Trainingszeilen genau einmal als Prüfung, und wir sehen sofort an der Streuung (± 0,011), wie stabil der Algorithmus arbeitet!
:::

#### Hyperparameter effizient abstimmen: Warum Random Search besser sucht als Grid Search

Wie findet man mit Kreuzvalidierung nun gute Hyperparameter? Zwei Verfahren stehen in `scikit-learn` bereit:
- **Rastersuche (`GridSearchCV`):** Sie legen für drei Hyperparameter je `5` feste Stufen fest; der Computer probiert starr alle $5 \times 5 \times 5 = 125$ Gitterpunkte durch (bei 5-Fold CV also `625` Modelltrainings!).
- **Zufallssuche (`RandomizedSearchCV`):** **James Bergstra und Yoshua Bengio (2012)** zeigten in einer berühmt gewordenen Arbeit, warum zufälliges Ziehen aus Wertebereichen dem starren Gitter fast immer überlegen ist [@bergstra2012randomsearch]: In der Praxis hängt die Modellgüte meist stark von *einem* wichtigen Hyperparameter ab (z. B. der Lernrate $\eta$) und kaum von einem zweiten. Ein `5 × 5`-Gitter mit `25` Versuchen testet trotz `25` Läufen nur **`5` verschiedene Lernraten** (weil es jede Lernrate fünfmal mit unwichtigen Nebenparametern wiederholt), während `RandomizedSearchCV` mit denselben `25` Versuchen **`25` verschiedene Lernraten** erkundet! *(Noch gezielter arbeiten heute Verfahren der **Bayes'schen Optimierung** wie `Optuna`, die aus bisherigen Versuchen lernen, wo vielversprechende Regionen liegen.)*

:::slides-only{minutes="2.5" subtitle="Hyperparameter-Optimierung"}
### Hyperparameter-Suche: Warum Random Search das starre Gitter schlägt
<div class="ml-cols">
<div class="ml-card">
<strong>1. Starres Gitter (<code>GridSearchCV</code>)</strong>
<ul>
<li>Testet alle Kombinationen fester Stufen (z. B. <code>5 × 5 × 5 = 125</code> Modelle × 5 Folds = <code>625</code> Trainingsläufe).</li>
<li><strong>Schwäche:</strong> Verschwendet viel Rechenzeit auf unwichtige Nebenparameter und prüft den wichtigsten Parameter nur auf wenigen Stufen!</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Zufallssuche (<code>RandomizedSearchCV</code>) [@bergstra2012randomsearch]</strong>
<ul>
<li>Zieht eine feste Anzahl Kandidaten (z. B. <code>25</code> Kombinationen) zufällig aus Wertebereichen.</li>
<li><strong>Vorteil:</strong> Prüft in 25 Läufen <strong>25 verschiedene Werte</strong> des wichtigsten Parameters statt nur 5 → findet gute Einstellungen deutlich schneller!</li>
</ul>
</div>
</div>

> **Praxisregel:** Starten Sie mit guten Standardwerten, suchen Sie bei Bedarf mit **`RandomizedSearchCV(..., cv=5)`** auf den Trainingsdaten nach Verbesserungen und bewerten Sie erst das fertige `best_estimator_`-Modell einmalig auf `X_test`!
<!-- notes -->
Anschaulicher Vergleich von Bergstra & Bengio (2012): Bei einem 3x3-Schachbrett prüft man in 9 Versuchen nur 3 verschiedene X-Positionen. Setzt man 9 Punkte zufällig, prüft man 9 verschiedene X-Positionen! Und falls nur X wirklich zählt, hat man eine dreimal feinere Auflösung bei exakt denselben Rechenkosten.
:::

### Data Leakage: Die gefährlichste Praxisfalle und wie man sie verhindert

Unter **Data Leakage (*Datenleck*)** versteht man jedes unbeabsichtigte Einfließen von Informationen in das Modelltraining, die zum echten Vorhersagezeitpunkt im Alltag noch gar nicht vorliegen dürften [@kaufman2012leakage], [@kapoor2023leakage]. Das Heimtückische an Data Leakage ist: **Es erzeugt keine Fehlermeldung in Python, sondern scheinbar brillante Ergebnisse!** In der Praxis begegnen Ihnen vor allem drei Formen:

1. **Vorverarbeitungs-Leck (*Preprocessing Leakage*):** Sie berechnen Mittelwert und Standardabweichung (`StandardScaler`), Ersatzwerte für Lücken (`SimpleImputer`), eine Merkmalsauswahl oder künstliche Minderheits-Punkte (`SMOTE`) **auf der gesamten Tabelle `X`, bevor `train_test_split` aufgerufen wird**. Damit steckt Wissen über die Verteilung und Ausreißer der Testmenge bereits in der Skalierung (und bei Kreuzvalidierung leckt die Validierungsscheibe in die vier Trainingsscheiben). Auf hochdimensionalen Tabellen mit wenigen Zeilen (z. B. Genexpressions- oder Fragebogendaten) kann allein eine Merkmalsauswahl *vor* dem Split aus reinem Zufallsrauschen über `90 %` scheinbare Test-Accuracy zaubern [@james2023islp], [@kapoor2023leakage]!
2. **Zielvariablen-Leck aus der Zukunft (*Target Leakage*):** Eine Eingabespalte verrät indirekt schon das Ergebnis, weil sie erst *nach* oder *während* des Zielereignisses entsteht [@kaufman2012leakage]. Klassische Beispiele:
   - In unserem Bank-Direktmarketing-Datensatz steht die Spalte **`duration`** (Dauer des Telefonats in Sekunden [@moro2014bank]): Bevor die Bank zum Hörer greift, um zu entscheiden, *wen* sie anrufen soll, ist die Gesprächsdauer selbstverständlich unbekannt! Wer nach fünf Sekunden auflegt (`duration = 5`), kauft kein Festgeld; wer zehn Minuten Konditionen bespricht (`duration = 600`), schließt häufig ab.
   - In medizinischen Tabellen verrät mitunter eine Spalte `Antibiotikum_verabreicht` oder eine interne `Stations_ID` bereits die spätere Diagnose [@kapoor2023leakage].
3. **Zeitliches, Gruppen- oder Duplikat-Leck (*Temporal / Group / Duplicate Leakage*):** Doppelte Zeilen vor dem Split landen gleichzeitig in Training und Test; mehrere Aufnahmen desselben Patienten werden zufällig auf Training und Test verteilt; oder zukünftige Wirtschaftsdaten (wie der Zins im Jahr 2010) stehen beim Zufalls-Split schon im Training für das Jahr 2008 bereit.

:::slides-only{minutes="3.5" subtitle="Systematische Schwäche Nr. 1"}
### Data Leakage: Die drei gefährlichsten Datenlecks in der Praxis
<div class="ml-cols">
<div class="ml-card">
<strong>1. Vorverarbeitungs-Leck (Preprocessing)</strong>
<ul>
<li><code>StandardScaler</code>, Imputation oder Spaltenauswahl auf dem <strong>gesamten Datensatz vor dem Split</strong> berechnet.</li>
<li>Test- und Validierungsscheiben fließen unsichtbar in das Training ein [@kapoor2023leakage].</li>
</ul>
<strong style="display:block;margin-top:0.45rem;">2. Zukunftsspalten (Target Leakage) [@kaufman2012leakage]</strong>
<ul>
<li>Merkmal entsteht erst <em>nach</em> der Entscheidung (z. B. Anrufdauer <code>duration</code> beim Telefonmarketing oder Therapie-Code vor Diagnose).</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Zeit-, Gruppen- &amp; Duplikat-Leck</strong>
<ul>
<li><strong>Duplikate / gleicher Patient</strong> gleichzeitig in Train &amp; Test → Modell erkennt Personen statt Krankheitsmuster!</li>
<li><strong>Zufalls-Split auf Zeitreihen:</strong> Zukunftsdaten verraten dem Training schon den morgigen Marktzustand.</li>
</ul>
<strong style="display:block;margin-top:0.45rem;color:#e0a952;">Alarmsignal in jedem Projekt</strong>
<ul>
<li>Ungewöhnlich hohe Genauigkeit (<code>AUC &gt; 0,95</code>) oder eine einzelne verdächtig dominante Spalte in der Feature Importance!</li>
</ul>
</div>
</div>

> **Merksatz:** Data Leakage wirft keinen Python-Fehler, sondern belohnt Sie im Labor mit Traumwerten, die am ersten Tag im Live-Betrieb zusammenbrechen!
<!-- notes -->
Die goldene Detektivfrage gegen Target Leakage mitgeben: Bei JEDER einzelnen Spalte der Tabelle den Finger drauflegen und fragen: „Steht dieser exakte Zahlenwert in der Datenbank wirklich schon eine Sekunde BEVOR mein Modell im Alltag seine Vorhersage abgeben muß?" Falls nein -> Spalte sofort entfernen!
:::

Der folgende kompakte Python-Ausschnitt zeigt, wie `make_pipeline` Vorverarbeitung, Modell und Kreuzvalidierung so verkapselt, daß `StandardScaler` und `SimpleImputer` in jedem einzelnen der fünf CV-Durchläufe **ausschließlich auf den jeweiligen vier Trainingsfalten** berechnet werden:

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# 1. ZUERST Testtresor abspalten; 2. Vorverarbeitung IN die Pipeline legen
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                     RandomForestClassifier(n_estimators=200, random_state=42))
params = {"randomforestclassifier__max_depth": [4, 6, 8, 12, None],
          "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10]}

# 3. Random Search mit stratifizierter 5-Fold CV NUR auf X_tr; erst danach 1x X_te prüfen
cv5 = StratifiedKFold(5, shuffle=True, random_state=42)
search = RandomizedSearchCV(pipe, params, n_iter=8, cv=cv5, scoring="roc_auc", random_state=42).fit(X_tr, y_tr)
print("CV-AUC:", round(search.best_score_, 3), "| Test:", round(roc_auc_score(y_te, search.predict_proba(X_te)[:, 1]), 3))
```

Durch diese Kapselung (vgl. **Anhang A** zu Pipelines in `scikit-learn`) ist Vorverarbeitungs-Leakage technisch ausgeschlossen: Selbst innerhalb der acht getesteten Hyperparameter-Kandidaten berechnet `RandomizedSearchCV` den Median und die Skalierung in jedem der $8 \times 5 = 40$ Faltendurchläufe frisch auf den jeweiligen Trainingszeilen, während `X_te` bis zur letzten Zeile unberührt bleibt.

:::slides-only{minutes="3" subtitle="Gegenmaßnahmen in Python"}
### Lecksichere Architektur: Erst teilen, Zukunft prüfen, alles in `Pipeline`
<div class="ml-cols">
<div class="ml-card">
<strong>Die 4 Sicherheitsregeln gegen Data Leakage</strong>
<ol>
<li><strong>Zeitpunkt-Check je Spalte:</strong> Ist der Wert <em>vor</em> der Entscheidung bekannt? (Sonst löschen!)</li>
<li><strong>Erst teilen, dann rechnen:</strong> <code>train_test_split</code> (bzw. Zeit-/Gruppen-Split) steht <strong>vor</strong> jeder Statistik.</li>
<li><strong>Alles in <code>Pipeline</code>:</strong> Imputation, Skalierung &amp; One-Hot-Encoding gehören in <code>make_pipeline(...)</code>.</li>
<li><strong>CV statt Test-Blick:</strong> <code>RandomizedSearchCV</code> arbeitet nur auf <code>X_tr</code>.</li>
</ol>
</div>
<div class="ml-card">
<strong>Kompaktes Muster in <code>scikit-learn</code></strong>
<pre style="font-size:0.70rem;line-height:1.34;margin-top:0.35rem;"><code>&#35; 1. Testtresor sofort versiegeln
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42)
&#35; 2. Lecksichere Pipeline + 5-Fold CV auf X_tr
pipe = make_pipeline(
    SimpleImputer(), StandardScaler(), clf)
search = RandomizedSearchCV(
    pipe, params, n_iter=10, cv=5, scoring="roc_auc"
).fit(X_tr, y_tr)
&#35; 3. Einmalige Endprüfung auf dem Testtresor
auc = roc_auc_score(y_te, search.predict_proba(X_te)[:, 1])</code></pre>
</div>
</div>

> **Merksatz:** Wenn jede Datentransformation innerhalb einer `scikit-learn`-`Pipeline` liegt und der Split der allererste Schritt ist, hat Vorverarbeitungs-Leakage keine Chance!
<!-- notes -->
Auf das Code-Muster rechts hinweisen: Genau diese 8 Zeilen sind die universelle Schablone für jedes saubere Projekt im Semesterprojekt (Anhang D) und im Berufsleben!
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung II: Konfusionsmatrix, Fehlerkosten & Kurven
## Warum Accuracy täuscht und wie der Schwellenwert Entscheidungen steuert
:::

### Konfusionsmatrix und die vier Grundmetriken der Klassifikation

Warum verbirgt eine einzelne Zahl wie `76,0 %` Accuracy in der Notaufnahme oder `90,2 %` Accuracy im Direktmarketing das eigentliche Geschehen? Weil sie **zwei völlig unterschiedliche Arten von Fehlern** blind in denselben Topf wirft!

Sobald wir Vorhersage (`0` oder `1`) und Realität (`0` oder `1`) in einer Vierfeldertafel gegenüberstellen, erhalten wir die **Konfusionsmatrix (*Confusion Matrix*)**. Das wohl einprägsamste Bild der Statistikgeschichte stammt von **Paul D. Ellis (2010)** [@ellis2010effectsize] und illustriert die vier Felder am Beispiel einer Schwangerschaftsdiagnose (Abbildung 5):
- **True Positive ($\text{TP}$, richtig positiv):** Realität `1`, Vorhersage `1` (schwangere Frau erhält Befund *„schwanger"*; stationärer Notfall wird aufgenommen).
- **True Negative ($\text{TN}$, richtig negativ):** Realität `0`, Vorhersage `0` (nicht schwangere Person erhält Befund *„nicht schwanger"*; ambulanter Fall geht heim).
- **False Positive ($\text{FP}$, falsch positiv / *Fehler 1. Art / Fehlalarm*):** Realität `0`, Vorhersage `1` (Arzt sagt einem Mann: *„Sie sind schwanger!"*; gesunder Patient erhält einen vorsorglichen Zusatzcheck; Bank ruft einen Kunden an, der kein Festgeld möchte).
- **False Negative ($\text{FN}$, falsch negativ / *Fehler 2. Art / übersehener Fall*):** Realität `1`, Vorhersage `0` (Ärztin sagt einer hochschwangeren Frau: *„Sie sind nicht schwanger!"*; akut kranker Notfall wird nach Hause geschickt; Betrugszahlung rutscht unbemerkt durch).

:::slides-and-book{minutes="2.5" subtitle="Vierfeldertafel der Entscheidungen"}
#### Zwei grundverschiedene Fehlerarten: False Positive vs. False Negative

<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/06-orig-schwangerschaft-konfusionsmatrix.jpeg" class="ml-book-tall" alt="Klassische viergeteilte Illustration der Konfusionsmatrix am Beispiel einer Schwangerschaftsuntersuchung nach Paul D. Ellis: Links oben True Negative (Arzt sagt männlichem Patienten: You're not pregnant), rechts oben False Positive / Type 1 Error (Arzt sagt männlichem Patienten: You're pregnant), links unten False Negative / Type 2 Error (Ärztin sagt hochschwangerer Patientin: You're not pregnant), rechts unten True Positive (Ärztin sagt hochschwangerer Patientin: You're pregnant)" style="max-height:208px;width:auto;background:#ffffff;padding:4px;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Quelle:</strong> Fehler 1. und 2. Art nach P. D. Ellis, <em>Effect Size FAQs / The Essential Guide to Effect Sizes</em> (2010) [@ellis2010effectsize].</span>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Die vier Ausgänge jeder binären Entscheidung</strong>
<ul>
<li><strong>TP &amp; TN (blau umrandet):</strong> Richtige Treffer auf Klasse <code>1</code> und Klasse <code>0</code>.</li>
<li><strong>False Positive (FP, Typ-I-Fehler):</strong> <em>Fehlalarm</em> (gesunde Person wird nachuntersucht; vergeblicher Werbeanruf).</li>
<li><strong>False Negative (FN, Typ-II-Fehler):</strong> <em>Übersehener Ernstfall</em> (kranker Notfall wird heimgeschickt; unentdeckter Betrug).</li>
</ul>
</div>
<div class="ml-card">
<strong>Warum Accuracy das verdeckt</strong>
<ul>
<li><code>Accuracy = (TP + TN) / Gesamt</code> behandelt <code>1 FP</code> und <code>1 FN</code> als <strong>exakt gleich schlimm</strong>!</li>
</ul>
</div>
</div>
</div>

> **Kernfrage vor jeder Modellbewertung:** Welcher der beiden Fehler ist in Ihrem Anwendungsfall teurer oder gefährlicher: ein **Fehlalarm (FP)** oder ein **übersehener Fall (FN)**?
<!-- notes -->
Das Original-Meme aus den Vorlesungsfolien wirkt im Hörsaal sofort als Eselsbrücke fürs ganze Semester: Niemand vergißt danach mehr den Unterschied zwischen False Positive (Fehlalarm beim Mann) und False Negative (übersehene Hochschwangere)!
:::

Aus den vier Zahlen $\text{TP}$, $\text{FP}$, $\text{FN}$ und $\text{TN}$ leiten sich vier gezielte Kennzahlen ab, die jeweils eine klar abgegrenzte Fachfrage beantworten [@fawcett2006roc], [@james2023islp]. Rechnen wir jede davon direkt an unserem **Klinik-Random-Forest aus Vorlesung 5** bei Standardschwelle `0,50` nach (`1.324` Testpatienten: `535` wirklich stationär `1`, `789` wirklich ambulant `0`; Modell liefert $\text{TP} = 346$, $\text{FN} = 189$, $\text{FP} = 129$, $\text{TN} = 660$):

1. **Recall (*Trefferquote / Sensitivität / True Positive Rate, TPR*):** *„Von allen tatsächlich positiven Fällen ($\text{TP} + \text{FN}$), wie viele haben wir gefunden?"*
   $$\text{Recall (Sensitivität)} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{346}{346 + 189} = \frac{346}{535} = \mathbf{64{,}7\,\%}$$
   Wichtigste Kennzahl überall dort, wo **übersehene Fälle ($\text{FN}$) gefährlich oder sehr teuer sind** (Krebsvorsorge, Notaufnahme-Triage, Sicherheitstechnik).
2. **Precision (*Präzision / Relevanz / Positive Predictive Value, PPV*):** *„Von allen Fällen, bei denen unser Modell Alarm geschlagen hat ($\text{TP} + \text{FP}$), wie viele stimmten wirklich?"*
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{346}{346 + 129} = \frac{346}{475} = \mathbf{72{,}8\,\%}$$
   Wichtigste Kennzahl überall dort, wo **Fehlalarme ($\text{FP}$) ärgerlich oder kostspielig sind** (Spam-Filter darf keine echte Bewerbungs-E-Mail löschen; automatische Kontosperrung im Urlaub).
3. **Spezifität (*Specificity / True Negative Rate, TNR*):** *„Von allen tatsächlich negativen Fällen ($\text{TN} + \text{FP}$), wie viele haben wir korrekt in Ruhe gelassen?"*
   $$\text{Spezifität} = \frac{\text{TN}}{\text{TN} + \text{FP}} = \frac{660}{660 + 129} = \frac{660}{789} = \mathbf{83{,}7\,\%}$$
   Ihr Gegenstück `1 - Spezifität` ist die **Falsch-Positiv-Rate ($\text{FPR} = \text{FP}/(\text{TN}+\text{FP}) = 16{,}3\,\%$)**, also der Anteil gesunder Personen, die einen Fehlalarm erhalten.
4. **F1-Score (*Harmonisches Mittel aus Precision und Recall*):** Würde man einfach den normalen Durchschnitt aus `100 %` Recall (*„schlage einfach bei jedem Menschen Alarm!"*) und `2 %` Precision bilden, ergäbe das stolze `51 %`. Das **harmonische Mittel** bestraft einseitige Extreme dagegen streng und wird nur dann hoch, wenn *beide* Werte solide sind:
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = 2 \cdot \frac{0{,}728 \cdot 0{,}647}{0{,}728 + 0{,}647} = \mathbf{0{,}685}$$

*(Beachten Sie in `scikit-learn`: `confusion_matrix(y_true, y_pred)` ordnet Zeile `0` der Klasse `0` (`[TN, FP]`) und Zeile `1` der Klasse `1` (`[FN, TP]`) zu; über `.ravel()` entpacken Sie daher immer in der Reihenfolge `tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()`!)*

:::slides-only{minutes="3.5" subtitle="Die vier Klassifikations-Kennzahlen"}
### Precision, Recall, Spezifität & F1-Score am Notaufnahme-Beispiel
<div class="ml-cols">
<div class="ml-card">
<strong>1. Recall (Sensitivität): Keine Kranken übersehen!</strong>
<ul>
<li><code>Recall = TP / (TP + FN)</code> = <code>346 / 535</code> = <strong>64,7 %</strong>.</li>
<li>Fragt: <em>„Wie viel Prozent aller wirklich Kranken finden wir?"</em> (Zentral bei Triage, Krebs-Screening, Betrug).</li>
</ul>
<strong style="display:block;margin-top:0.45rem;">2. Precision: Keine falschen Alarme!</strong>
<ul>
<li><code>Precision = TP / (TP + FP)</code> = <code>346 / 475</code> = <strong>72,8 %</strong>.</li>
<li>Fragt: <em>„Wenn das Modell Alarm schlägt, wie oft stimmt er?"</em> (Zentral bei Spam-Filter, Kontosperrung).</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Spezifität: Gesunde korrekt entlasten</strong>
<ul>
<li><code>Spezifität = TN / (TN + FP)</code> = <code>660 / 789</code> = <strong>83,7 %</strong>.</li>
<li>Gegenstück: Falsch-Positiv-Rate <code>FPR = 1 − Spezifität = 16,3 %</code>.</li>
</ul>
<strong style="display:block;margin-top:0.45rem;">4. F1-Score: Kompromiß in einer Zahl</strong>
<ul>
<li>Harmonisches Mittel <code>2 · (Prec · Rec) / (Prec + Rec)</code> = <strong>0,685</strong>.</li>
<li>Wird nur hoch, wenn <strong>Precision und Recall gleichzeitig</strong> stimmen!</li>
</ul>
</div>
</div>

> **Einfache Eselsbrücke:** **Recall** schaut auf alle *wirklich Positiven* (Schutz vor Übersehen `FN`); **Precision** schaut auf alle *positiven Alarme* (Schutz vor Fehlalarm `FP`).
<!-- notes -->
Die Nenner klar kontrastieren: Bei Recall und Precision steht derselbe Zähler TP = 346 oben! Nur der Nenner wechselt: Teilen wir durch alle 535 tatsächlich stationären Patienten -> Recall (64,7 %). Teilen wir durch alle 475 vom Modell eingewiesenen Patienten -> Precision (72,8 %).
:::

### Schwellenwert-Steuerung unter asymmetrischen Fehlerkosten: Das Klinik-Dilemma lösen

Jetzt können wir unser offenes Problem aus **Vorlesung 5** ohne Nachtrainieren eines einzigen Baumes lösen! Unser Random Forest gibt für jeden Patienten zuerst eine Wahrscheinlichkeit $\hat{p} = P(y = 1 \mid x)$ zwischen `0` und `1` aus. Die voreingestellte Schwelle `t = 0,50` von `.predict(X_te)` unterstellt stillschweigend, daß ein Fehlalarm ($\text{FP}$, Kosten $C_{\text{FP}}$) und ein übersehener Notfall ($\text{FN}$, Kosten $C_{\text{FN}}$) **gleich schlimm** sind.

In der Entscheidungstheorie gilt jedoch eine wunderbar einfache Formel für den **kostenoptimalen Schwellenwert $t^*$** (sofern die geschätzten Wahrscheinlichkeiten gut kalibriert sind):
$$t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
- Sind beide Fehler gleich teuer ($C_{\text{FP}} = C_{\text{FN}}$), ergibt sich $t^* = \frac{1}{1+1} = 0{,}50$.
- Wiegt in der Notaufnahme das Übersehen eines stationär behandlungsbedürftigen Menschen beispielsweise **viermal schwerer** als eine vorsorgliche ärztliche Zweituntersuchung ($C_{\text{FN}} = 4 \cdot C_{\text{FP}}$), sinkt die optimale Schwelle auf $t^* = \frac{1}{1 + 4} = 0{,}20$ bis **`0,30`**!

Abbildung 6 zeigt diesen Hebel live auf unseren `1.324` Klinik-Testfällen: Senken wir die Schwelle lediglich von `0,50` auf **`t = 0,30`**, klettert der **Recall von `64,7 %` auf `82,6 %`**, und die Zahl übersehener Notfälle **halbiert sich von `189` auf `93`**! Der Preis dafür ist transparent und beherrschbar: Die Precision sinkt von `72,8 %` auf `55,7 %`, weil mehr Grenzfälle vorsorglich untersucht werden:

:::slides-and-book{minutes="3.5" subtitle="Versprechen aus VL 05 eingelöst"}
#### Notaufnahme-Triage: Konfusionsmatrix & Rettung übersehener Notfälle über Schwelle t

![Zweigeteilte Grafik auf den 1.324 Klinik-Testpatienten: Links die 2x2-Konfusionsmatrix des Random Forest bei Standardschwelle 0,50 mit TN = 660, FP = 129, rot hervorgehobenem FN = 189 übersehenen Notfällen (35,3 % verpaßt) und TP = 346 (Recall 64,7 %); rechts die Schwellenwert-Kurven von t = 0,10 bis 0,85, auf denen das Absenken der Schwelle von 0,50 auf die Klinik-Schwelle t = 0,30 den Recall von 64,7 % auf 82,6 % anhebt und die übersehenen Notfälle von 189 auf 93 halbiert, während Precision und Gesamt-Accuracy nachgeben](/figures/06-krankenhaus-konfusionsmatrix-schwelle.png)

*Abbildung 6: Links die Fehlerbilanz unseres Random Forest aus Vorlesung 5 bei `t = 0,50`; rechts der Verlauf von Recall, Precision und Accuracy bei Veränderung der Entscheidungsschwelle $t$ [@sadikin2020ehr], [@fawcett2006roc].*

> Statt ein neues Modell zu suchen, senken wir auf denselben Wahrscheinlichkeiten die Schwelle von `0,50` auf **`t = 0,30`**: Sofort steigt der Klinik-Recall von **`64,7 %` auf `82,6 %`**, und fast hundert zusätzliche Akutfälle werden rechtzeitig erkannt!
<!-- notes -->
Wichtige Praxisbotschaft: Das Modell selbst (die 200 Bäume im Random Forest) hat sich um kein einziges Bit verändert! Nur die Entscheidungsregel am Ausgang (`predict_proba >= 0.30` statt `0.50`) wurde an die medizinische Verantwortung angepaßt. Wichtig: Auch den Schwellenwert t wählt man in Projekten auf Validierungsdaten (CV) und prüft ihn danach auf X_test!
:::

### ROC-Kurve vs. Precision-Recall-Kurve: Wann täuscht `ROC-AUC`?

Wenn jedes $t$ ein anderes Paar aus Trefferquote und Fehlalarmen erzeugt, wie vergleicht man dann zwei Modelle **unabhängig von einem einzelnen Schwellenwert** über alle möglichen Schwellen $t \in [0, 1]$ hinweg? Dafür gibt es zwei Standardkurven (Abbildung 7):

1. **Die ROC-Kurve (*Receiver Operating Characteristic*, Fläche darunter: `ROC-AUC` [@fawcett2006roc]):** Trägt den **Recall ($\text{TPR}$)** auf der Y-Achse gegen die **Falsch-Positiv-Rate ($\text{FPR} = \text{FP} / (\text{FP} + \text{TN})$)** auf der X-Achse auf. Ein Zufallsmodell liegt auf der Diagonalen (`ROC-AUC = 0,500`), ein perfekter Sortierer erreicht `1,000`. Anschaulich ist der `ROC-AUC` exakt die Wahrscheinlichkeit, daß das Modell einem zufällig gezogenen positiven Fall einen höheren Score $\hat{p}$ gibt als einem zufällig gezogenen negativen Fall [@fawcett2006roc].
2. **Die systematische Schwäche der ROC-Kurve bei seltenen Zielklassen (Takaya Saito & Marc Rehmsmeier, 2015 [@saito2015pr]):** Schauen Sie genau auf den Nenner der X-Achse: $\text{FPR} = \text{FP} / (\text{FP} + \mathbf{\text{TN}})$. Auf unserem Bank-Direktmarketing-Datensatz wollen `10.965` der `12.357` Testkunden *kein* Festgeld (`88,7 %` Negative). Erzeugt das Modell bei Schwelle `t = 0,10` stolze **`1.754` Fehlalarme** gegenüber `940` echten Käufern, sieht die Falsch-Positiv-Rate auf der ROC-Kurve mit $1.754 / 10.965 = \mathbf{16{,}0\,\%}$ trotzdem harmlos klein aus, weil die riesige Masse der `9.211` True Negatives den Nenner aufbläht (`ROC-AUC = 0,812`, Abbildung 7 links)!
3. **Die ehrliche Alternative bei Klassenungleichgewicht: Die Precision-Recall-Kurve (`PR-AUC` / *Average Precision* [@saito2015pr]):** Sie ersetzt die X-Achse durch den **Recall** und die Y-Achse durch die **Precision ($\text{TP} / (\text{TP} + \text{FP})$)**, in der $\text{TN}$ überhaupt nicht vorkommt! Ihre Zufalls-Basislinie liegt nicht bei `0,50`, sondern exakt auf der **Grundquote der positiven Klasse** (hier `11,3 %` = `0,113`). Sofort zeigt Abbildung 7 rechts unverblümt (`PR-AUC = 0,488`), daß bei `67,5 %` Recall nur rund jeder dritte Anruf (`34,9 %` Precision) ein Treffer ist:

:::slides-and-book{minutes="3" subtitle="Kurven über alle Schwellenwerte"}
#### ROC-Kurve vs. Precision-Recall-Kurve bei unbalancierten Daten (11,3 % Käufer)

![Gegenüberstellung zweier Kurven desselben sauberen Bank-Marketing-Modells auf 12.357 Testkunden: Links die ROC-Kurve mit scheinbar hohem ROC-AUC = 0,812, auf der bei Schwelle t = 0,10 die Falsch-Positiv-Rate mit 16,0 % klein wirkt, obwohl dahinter 1.754 Fehlalarme stecken; rechts die Precision-Recall-Kurve mit PR-AUC = 0,488 gegenüber der Zufalls-Grundquote von 11,3 %, die am selben Punkt t = 0,10 ehrlich zeigt, daß bei 67,5 % Recall die Precision auf 34,9 % sinkt](/figures/06-roc-vs-pr-kurve.png)

*Abbildung 7: Dasselbe Modell, zwei Perspektiven: Bei starkem Übergewicht der negativen Klasse (`88,7 %`) zeichnet die **ROC-Kurve** links ein rosiges Bild, während die **Precision-Recall-Kurve** rechts die tatsächliche Trefferdichte unter den Alarmen offenlegt [@fawcett2006roc], [@saito2015pr].*

> **Faustregel nach Saito & Rehmsmeier (2015):** Nutzen Sie **`ROC-AUC`** bei annähernd ausgewogenen Klassen (wie `60:40` in der Klinik), wechseln Sie bei seltenen Zielklassen (`< 15–20 %`, Betrug, Marketing, seltene Diagnosen) aber zwingend auf die **Precision-Recall-Kurve (`PR-AUC`)**!
<!-- notes -->
Beide Punkte mit dem gelben Kreis verbinden: Es ist exakt dasselbe Modell am exakt selben Schwellenwert t = 0,10! Links jubelt man über 0,812 ROC-AUC und nur 16 % FPR; rechts sieht das Callcenter die echte Arbeitslast: Um zwei Drittel aller Käufer zu erwischen (67,5 % Recall), ist nur jeder dritte Anruf ein Treffer (34,9 % Precision)!
:::

:::slides-only{minutes="3" subtitle="Orientierung für Projekte"}
### Kompakter Metrik-Wegweiser: Welche Kennzahl für welche Frage?

| Ihre Situation & Fehlerstruktur | Falsche Metrik | Richtige Leitmetrik |
|---|---|---|
| **Ausgewogene Klassen (`~50:50`), gleiche Fehlerkosten** | Nur Trainings-Accuracy | **Test-Accuracy** &amp; **`ROC-AUC`** [@fawcett2006roc] |
| **Seltene Zielklasse (`< 15 %`, Betrug, Marketing, Seltene Krankheit)** | Accuracy (`99 %` durch Nichtstun!) &amp; alleiniger `ROC-AUC` | **`PR-AUC`** (*Average Precision*) &amp; **F1-Score** [@saito2015pr] |
| **Übersehen (`FN`) ist gefährlich / extrem teuer** *(Notaufnahme, Screening, Bauteilriß)* | Standardschwelle `0,50` | **Hoher Recall** (z. B. `≥ 85 %`) durch **niedrigere Schwelle `t`** |
| **Fehlalarm (`FP`) ist teuer / unzumutbar** *(Spam-Löschung, automatische Kontosperre)* | Nur Recall maximieren | **Hohe Precision** durch **höhere Schwelle `t`** |
| **Konkrete Euro-Beträge für `FP` und `FN` bekannt** | Abstrakte Statistikmaße | **Direkte Kosten-/Gewinnfunktion in €** über `t` optimieren! |

> **Merksatz:** Wählen Sie Ihr Basismodell über **`ROC-AUC` bzw. `PR-AUC`** aus und legen Sie anschließend den **Schwellenwert `t`** nach den realen Fehlerkosten Ihres Einsatzgebiets fest!
<!-- notes -->
Diese Tabelle direkt als Spickzettel für das eigene Semesterprojekt empfehlen: In Schritt 1 des Projekts (Problem Framing) muß genau diese Zeile festgelegt werden, noch bevor die erste Zeile Modellcode entsteht!
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung III: Satz von Bayes & Prävalenz-Falle
## Warum ein „99 %-Test" zu 83 % Fehlalarme liefern kann
:::

### Bayes'sches Denken, natürliche Häufigkeiten und die Prävalenz-Falle

Kehren wir nun zu unserem zweiten Eingangs-Rätsel zurück, an dem selbst erfahrene Fachleute regelmäßig scheitern. Berühmt wurde das Phänomen durch eine klassische medizinische Untersuchung von **David M. Eddy (1982)** zur Brustkrebs-Diagnostik [@eddy1982clinical]: Bei einer Grundquote von `1 %` in der untersuchten Gruppe, rund `80 %` Sensitivität und `90 %` Spezifität lag die wahre Erkrankungswahrscheinlichkeit nach einem positiven Befund unter **`8 %` (`7,7 %`)**; dennoch schätzten **95 von 100 befragten Ärzten** sie fälschlich auf rund **`75 %`**, weil sie Sensitivität und Vorhersagewert verwechselten!

Prüfen wir denselben Effekt an einem noch großzügigeren, glatten Screening-Beispiel aus unserem Eingangs-Hook:
- In einer beschwerdefreien Bevölkerungsgruppe hat **`1 %`** der untersuchten Personen tatsächlich die Erkrankung (**Grundquote / *Prävalenz*** = `1 %`, also `99 %` gesund).
- Ist eine Person krank, schlägt der Test sogar zu **`99 %`** positiv an (**Sensitivität / Recall** = `99 %`).
- Ist eine Person gesund, gibt der Test zu **`95 %`** korrekt Entwarnung (**Spezifität** = `95 %`, das heißt in `5 %` der Fälle entsteht ein Fehlalarm).
- **Frage:** *Eine Person aus dieser Gruppe erhält ein positives Testergebnis. Mit welcher Wahrscheinlichkeit hat sie die Krankheit wirklich?*

Auch bei diesen glatten `99 % / 95 %`-Zahlen tippen fast alle Befragten spontan auf über **`80 %` bis `95 %`**. Das wahre Ergebnis lautet jedoch: **nur `16,7 %` (exakt ein Sechstel; fünf von sechs positiven Befunden sind Fehlalarme!)**.

Warum irrt die menschliche Intuition hier so gewaltig, und wie lösen Sie jedes solche Problem in dreißig Sekunden im Kopf ohne Taschenrechner? Der Psychologe **Gerd Gigerenzer und Ulrich Hoffrage (1995)** wiesen nach, daß unser Gehirn bedingte Prozentzahlen schlecht verrechnet, bei **natürlichen Häufigkeiten (*Natural Frequencies*)** an `1.000` konkreten Personen aber sofort fehlerfrei urteilt [@gigerenzer1995frequencies] (Abbildung 8):
1. Stellen Sie sich **`1.000` untersuchte Personen** im Wartezimmer vor.
2. Wegen der Grundquote von `1 %` sind darunter **`10` Personen wirklich krank** und **`990` Personen wirklich gesund**.
3. Von den `10` Kranken erkennt der Test (`99 %` Sensitivität) fast alle: **`9,9 ≈ 10` echte Treffer ($\text{TP}$)**.
4. Von den `990` Gesunden erhalten `95 %` korrekt Entwarnung (`940,5`), aber `5 %` erhalten einen Fehlalarm: $0{,}05 \times 990 = \mathbf{49{,}5 \approx 50}$ **Fehlalarme ($\text{FP}$)**!
5. Insgesamt piept das Testgerät also bei $9{,}9 + 49{,}5 = \mathbf{59{,}4 \approx 60}$ Personen. Darunter befinden sich aber nur `9,9` tatsächlich Kranke:
   $$\text{Wahre Trefferquote (Precision / PPV)} = \frac{9{,}9}{9{,}9 + 49{,}5} = \frac{9{,}9}{59{,}4} = \mathbf{16{,}7\,\%}$$

:::slides-only{minutes="3" subtitle="Systematische Denk- & Praxis-Falle"}
### Das Screening-Rätsel (nach Eddy, 1982): Warum „99 % Sensitivität" täuschen
<div class="ml-cols">
<div class="ml-card">
<strong>Die Ausgangslage (Screening / Betrugsfilter)</strong>
<ul>
<li><strong>Grundquote (Prävalenz):</strong> Nur <code>1 %</code> aller Fälle sind wirklich positiv (<code>99 %</code> sind gesund / regulär).</li>
<li><strong>Sensitivität (Recall):</strong> <code>99 %</code> aller Kranken werden erkannt.</li>
<li><strong>Spezifität:</strong> <code>95 %</code> aller Gesunden erhalten Entwarnung (also <code>5 %</code> Fehlalarmrate).</li>
<li><strong>Der Test schlägt Alarm (+):</strong> Wie wahrscheinlich ist die Person wirklich krank?</li>
</ul>
</div>
<div class="ml-card">
<strong>Menschliche Schätzung vs. Realität</strong>
<ul>
<li><strong>Historischer Befund (Eddy, 1982 [@eddy1982clinical]):</strong> Bei <code>1 %</code> Prävalenz (<code>~80 %</code> Sens. / <code>~90 %</code> Spez.) tippten <strong>95 von 100 Ärzten auf ~75 %</strong> (wahrer Wert: nur <strong>7,7 %</strong>!).</li>
<li><strong>Selbst bei unserem <code>99 % / 95 %</code>-Test [@bayes1763essay]:</strong> Wahrer Wert nur <strong>16,7 %</strong> (5 von 6 Alarmen sind falsch!).</li>
<li><strong>Prävalenz-Falle (<em>Base-Rate Fallacy</em>):</strong> Die <code>5 %</code> Fehlalarme treffen auf die <strong>99-mal größere Gruppe der Gesunden</strong>!</li>
</ul>
</div>
</div>

> **Merksatz:** Ein noch so empfindlicher Klassifikator erzeugt bei seltenen Ereignissen überwiegend Fehlalarme, solange seine Spezifität nicht extrem nahe an `100 %` liegt oder eine zweite Prüfstufe folgt!
<!-- notes -->
Im Hörsaal zuerst kurz per Handzeichen abstimmen lassen: „Wer tippt auf über 90 %? Wer auf 50 bis 90 %? Wer auf unter 25 %?" Fast immer tippt die große Mehrheit auf > 80 %. Dieser Aha-Moment bleibt dauerhaft hängen!
:::

Wie rettet man ein solches System nun in der Medizin, bei Dopingkontrollen oder in der Betrugsabwehr? Durch **zweistufiges Prüfen (*Bayes'sches Updating*)** (Abbildung 8 rechts): Schickt man ausschließlich die `~60` positiv getesteten Personen zu einem **unabhängigen zweiten Bestätigungstest** mit denselben Kennwerten (`99 %` Sensitivität, `95 %` Spezifität), starten diese `60` Personen nicht mehr mit `1 %` Grundquote, sondern bereits mit **`16,7 %` Vorwahrscheinlichkeit**! Der zweite Test erkennt erneut fast alle `10` Kranken (`9,8`), halbiert und siebt von den `49,5` Fehlalarmen aber `95 %` aus (nur noch $0{,}05 \times 49{,}5 = \mathbf{2{,}5}$ doppelte Fehlalarme): Damit springt die Zuverlässigkeit von `16,7 %` auf $9{,}80 / (9{,}80 + 2{,}48) = \mathbf{79{,}8\,\%}$! *(Genau deshalb folgt auf einen schnellen Antigen- oder Mammographie-Suchtest ein unabhängiger PCR- bzw. Biopsie-Bestätigungstest und auf einen KI-Kreditkartenalarm eine Push-Bestätigung auf Ihrem Smartphone!)*

:::slides-and-book{minutes="3.5" subtitle="Auflösung nach Gigerenzer & Hoffrage (1995)"}
#### Die Prävalenz-Falle im 1.000-Personen-Häufigkeitsbaum & Rettung durch den 2. Test

![Häufigkeitsbaum für 1.000 untersuchte Personen bei 1 % Prävalenz: Links 10 wirklich Kranke, von denen bei 99 % Sensitivität rund 10 positiv erkannt werden (TP, genau 9,9); rechts 990 wirklich Gesunde, von denen bei 95 % Spezifität zwar rund 940 negativ bleiben (TN), aber 5 % gleich rund 50 Fehlalarme auslösen (FP, genau 49,5). Unten laufen beide zusammen zu rund 60 positiven Alarmen (10 Kranke + 50 Gesunde), woraus sich nur 16,7 % wahre Trefferquote ergibt; der grüne Kasten rechts zeigt, wie ein unabhängiger zweiter Bestätigungstest auf diesen 60 Personen 95 % der 50 Fehlalarme herausfiltert und die Trefferquote auf 79,8 % hebt](/diagrams/06-bayes-haeufigkeitsbaum.drawio.svg)

*Abbildung 8: Natürliche Häufigkeiten machen den Satz von Bayes ohne Bruchformel sofort durchschaubar: `5 %` Fehlalarme aus `990` Gesunden (`~50`) übertönen die `10` echten Treffer um das Fünffache; erst ein unabhängiger zweiter Test hebt die Trefferquote auf `79,8 %` [@gigerenzer1995frequencies], [@bayes1763essay].*

> **Rechentrick für Alltag & Klausur:** Rechnen Sie bedingte Wahrscheinlichkeiten nie direkt in Prozenten, sondern übersetzen Sie sie sofort in einen **Baum aus `1.000` oder `10.000` konkreten Fällen**!
<!-- notes -->
Schritt für Schritt am Baum entlanggehen: Oben 1.000 Menschen -> links 10 Kranke, rechts 990 Gesunde. Selbst 95 % Spezifität lassen rechts 50 Gesunde durchrutschen, und 10 geteilt durch (10 + 50) sieht jeder sofort als 1/6 = 16,7 %! Rechts den Praxis-Kniff zeigen: Zweistufiges Screening (Schnelltest -> Bestätigungstest; KI-Vorfilter -> SMS-Freigabe).
:::

:::vertiefung{title="Vertiefung: Formales Bayes-Theorem, mehrstufiges Updating & die Brücke zu Naive Bayes"}
Der Häufigkeitsbaum aus Abbildung 8 ist mathematisch exakt äquivalent zum berühmten **Satz von Bayes** (posthum 1763 veröffentlicht von **Thomas Bayes** und **Richard Price** [@bayes1763essay]). Bezeichnet $K$ das Ereignis *„Person ist krank"* und $+$ das Ereignis *„Test ist positiv"*, gilt für die gesuchte **A-posteriori-Wahrscheinlichkeit** $P(K \mid +)$:

$$P(K \mid +) = \frac{P(+ \mid K) \cdot P(K)}{P(+)} = \frac{P(+ \mid K) \cdot P(K)}{P(+ \mid K)\cdot P(K) + P(+ \mid \neg K)\cdot P(\neg K)}$$

Setzen wir unsere drei Größen **A-priori-Grundquote (*Prior*)** $P(K) = 0{,}01$ ($P(\neg K) = 0{,}99$), **Sensitivität (*Likelihood*)** $P(+ \mid K) = 0{,}99$ und **Falsch-Positiv-Rate** $P(+ \mid \neg K) = 1 - 0{,}95 = 0{,}05$ ein, erhalten wir bis auf den gemeinsamen Faktor `1.000` exakt dieselben Zahlen wie im Baum:

$$P(K \mid +) = \frac{0{,}99 \cdot 0{,}01}{0{,}99 \cdot 0{,}01 + 0{,}05 \cdot 0{,}99} = \frac{0{,}0099}{0{,}0099 + 0{,}0495} = \frac{0{,}0099}{0{,}0594} = \frac{1}{6} \approx \mathbf{0{,}1667\;(16{,}7\,\%)}$$

Besonders elegant wird das **Bayes'sche Lernen aus fortlaufender Evidenz**: Nach dem ersten positiven Test wird der bisherige *Posterior* $P_1(K) = \frac{1}{6}$ einfach zum neuen *Prior* für einen **bedingt unabhängigen** zweiten Test $+_2$ (unabhängige Fehlerquellen gegeben den wahren Status $K$ bzw. $\neg K$: denselben fehlerhaften Sensor zweimal auf dieselbe Blutprobe zu halten wäre *nicht* unabhängig, ein anderes Meßverfahren dagegen schon!):

$$P(K \mid +_1, +_2) = \frac{0{,}99 \cdot \frac{1}{6}}{0{,}99 \cdot \frac{1}{6} + 0{,}05 \cdot \frac{5}{6}} = \frac{0{,}99}{0{,}99 + 0{,}25} = \frac{0{,}99}{1{,}24} \approx \mathbf{0{,}7984\;(79{,}8\,\%)}$$

Genau dieses schrittweise Multiplizieren von Prior und Einzel-Evidenzen steckt auch hinter dem **Naive-Bayes-Klassifikator** aus **Vorlesung 5** [@hand2001naivebayes]: Dort startet das Modell mit der Klassenhäufigkeit $P(y = 1)$ im Trainingsdatensatz und aktualisiert diese Vorwahrscheinlichkeit Merkmal für Merkmal mit $P(x_1 \mid y=1) \cdot P(x_2 \mid y=1) \cdots P(x_p \mid y=1)$ unter der vereinfachenden („naiven") Annahme, daß die einzelnen Merkmale wie unabhängige Einzeltests wirken. *(Weitere Grundlagen der Wahrscheinlichkeitsrechnung finden Sie in **Anhang B**.)*
:::

### Interaktives Experiment: Schwellenwert-, Kosten- und Bayes-Simulator

Im folgenden interaktiven Experiment können Sie beide Kernwerkzeuge dieser Vorlesung selbst ausprobieren. Im ersten Reiter verschieben Sie live den **Entscheidungsschwellenwert $t$** und das **Kostenverhältnis** auf den echten Testvorhersagen unseres **Klinik-Random-Forest (`1.324` Patienten)** sowie unseres **sauberen Bank-Direktmarketing-Modells (`12.357` Kunden)** und sehen sofort, wie sich Konfusionsmatrix und Nutzenkurve bewegen. Im zweiten Reiter verstellen Sie **Prävalenz, Sensitivität und Spezifität** an `10.000` Personen:

:::marimo{title="Schwellenwert-, Fehlerkosten- & Bayes-Simulator" source="/notebooks/marimo/06_evaluation_schwelle_bayes.py" description="Tab 1: Verschieben Sie den Schwellenwert t und das Fehlerkosten-Verhältnis live auf den echten Testvorhersagen aus Notaufnahme (1.324 Patienten) und Bank-Direktmarketing (12.357 Kunden). Tab 2: Erkunden Sie die Prävalenz-Falle und den Effekt eines zweiten Bestätigungstests an 10.000 Personen."}
:::

:::slides-only{minutes="4" subtitle="Live-Experiment"}
### Live-Demo: Schwellenwert, Fehlerkosten & Satz von Bayes interaktiv
<iframe src="/marimo/06_evaluation_schwelle_bayes/index.html?embed=slide" title="Interaktiver Simulator für Konfusionsmatrix, Schwellenwert-Steuerung und Fehlerkosten sowie den Satz von Bayes in natürlichen Häufigkeiten" class="ml-demo-iframe"></iframe>

> **Zum Mitdenken:** Senken Sie in Tab 1 auf dem Klinik-Datensatz `t` von `0,50` auf `0,30` (übersehene Notfälle halbieren sich!) und schalten Sie dann auf Bank-Direktmarketing (`t* ≈ 0,12` verdoppelt den Gewinn!). In Tab 2 zeigt eine Senkung der Prävalenz auf `0,2 %`, wie selbst bei `99 %` Spezifität die Fehlalarme überwiegen!
<!-- notes -->
Im Hörsaal zwei kurze Klickfolgen vorführen: 1. Tab 1 auf Notaufnahme lassen und t von 0,50 nach links auf 0,30 ziehen -> FN im roten Feld fällt von 189 auf 93! Dann oben links auf „2. Bank-Direktmarketing" wechseln -> Gewinn klettert von +22.984 € bei t=0,50 auf über +54.000 € bei t=0,12! 2. Kurz Tab 2 anklicken und die Spezifität von 95 % auf 99,5 % schieben, um zu zeigen, wie extrem präzise ein einstufiger Massentest bei 1 % Prävalenz sein müßte.
:::

---

## Case Study

*Stufe 2: Vollständiger Praxis-Detektivfall mit offenem UCI-Datensatz*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: Direktmarketing einer Bank
## 41.188 Anrufe zwischen Accuracy-Paradoxon, Data Leakage, Finanzkrise & Euro-Gewinn
:::

### Ausgangslage und der 88,7-%-Baseline-Schock

In unserer Case Study untersuchen wir einen der bekanntesten realen Wirtschaftsdatensätze des Machine Learning: die **Direktmarketing-Kampagnen einer portugiesischen Bank** von **Sérgio Moro, Paulo Cortez und Paulo Rita (2014)** (`datasets/bank_marketing.csv`, `41.188` Telefonkontakte zwischen **Mai 2008 und November 2010**, frei lizenziert unter **CC BY 4.0** [@moro2014bank], [@moro2014bankdataset]).

Das Geschäftsziel klingt einfach: Bevor das Callcenter zum Telefon greift, soll ein Klassifikationsmodell aus `20` Merkmalen (Alter, Beruf, Familienstand, Bildung, Kreditstatus, bisherige Kontakte sowie gesamtwirtschaftliche Zins- und Beschäftigungsindikatoren wie dem 3-Monats-Euribor `euribor3m`) vorhersagen, ob eine Kundin oder ein Kunde ein **Festgeldkonto abschließt (`y = yes`, Klasse `1`)** oder ablehnt (`y = no`, Klasse `0`).

Ein erster Blick auf die Zielvariable offenbart sofort das **Accuracy-Paradoxon**:
- Von `41.188` angerufenen Kunden schlossen **`36.548` (`88,73 %`) kein Festgeld** ab; lediglich **`4.640` (`11,27 %`)** sagten zu.
- Ein trivialer `DummyClassifier(strategy="most_frequent")`, der dem Callcenter rät, **überhaupt niemanden anzurufen**, erreicht auf Anhieb **`88,73 %` Test-Accuracy**, erwirtschaftet aber **`0 €` Kampagnengewinn** (`Recall = 0,0 %`)! Jedes Modell mit `89 %` oder `90 %` Accuracy muß sich also nicht an `50 %`, sondern an dieser `88,73-%`-Mauer und vor allem an seinem realen Euro-Ertrag messen lassen.

:::slides-only{minutes="3" subtitle="Praxis-Datensatz (Moro, Cortez & Rita, 2014)"}
### Case Study Direktmarketing: 41.188 Bankanrufe & der Baseline-Schock
<div class="ml-cols">
<div class="ml-card">
<strong>Der UCI Bank-Marketing-Datensatz [@moro2014bank], [@moro2014bankdataset]</strong>
<ul>
<li><strong>Umfang:</strong> <code>41.188</code> echte Telefonkontakte einer portugiesischen Bank (CC BY 4.0), chronologisch geordnet von <strong>Mai 2008 bis November 2010</strong>.</li>
<li><strong>Merkmale:</strong> Kundendaten (Alter, Beruf, Bildung, Kredite), Vor-Kampagnen &amp; Makroökonomie (<code>euribor3m</code>, Beschäftigung).</li>
<li><strong>Ziel <code>y</code>:</strong> Zeichnet der Kunde ein Festgeld (<code>yes = 1</code>) oder nicht (<code>no = 0</code>)?</li>
</ul>
</div>
<div class="ml-card">
<strong>Falle 1: Das Accuracy-Paradoxon</strong>
<ul>
<li><strong>88,73 %</strong> lehnen ab (<code>36.548</code>), nur <strong>11,27 %</strong> schließen ab (<code>4.640</code>).</li>
<li>Ein <code>DummyClassifier</code> (*„niemanden anrufen"*) erzielt sofort <strong>88,73 % Accuracy</strong> bei <strong>0 % Recall</strong> und <strong>0 € Gewinn</strong>!</li>
<li><strong>Auftrag:</strong> Versteckte Datenlecks aufspüren, Zeitverlauf prüfen und den <strong>Euro-Gewinn</strong> optimieren.</li>
</ul>
</div>
</div>

> **Ausgangspunkt:** Auf diesem einzigen realen Datensatz treffen alle vier Hauptthemen aus Vorlesung 06 aufeinander: **Klassenungleichgewicht, Target Leakage, zeitlicher Drift und asymmetrische Kosten**!
<!-- notes -->
Kurz die Brücke zu Ihrem ursprünglichen Direktmarketing-Übungsnotebook schlagen: Viele Studierende freuten sich dort über 91 bis 92 % Accuracy. Wenn Nichtstun schon 88,73 % liefert, sehen 90 % plötzlich ganz anders aus!
:::

### Detektivarbeit: Das `duration`-Datenleck und der Zinssturz der Finanzkrise

Trainiert man ein `HistGradientBoostingClassifier`-Ensemble unbedacht auf allen `20` Spalten des Originaldatensatzes, geschieht etwas Verblüffendes (Abbildung 9, linkes Balkenpaar): Das Modell erreicht einen sensationellen **`ROC-AUC` von `0,950`** (`PR-AUC = 0,675`, `91,85 %` Accuracy), und in der Feature Importance thront eine einzige Spalte weit vor allen anderen: **`duration`**!

Was mißt `duration`? Die **Gesprächsdauer des getätigten Anrufs in Sekunden** [@moro2014bank]! Genau hier schlägt **Target Leakage** zu [@kaufman2012leakage]:
- Wenn ein Kunde nach `10` Sekunden dankend ablehnt, ist `duration = 10` und `y = no`. Läßt er sich `12` Minuten lang Vertragsdetails vorlesen (`duration = 720`), unterschreibt er sehr oft (`y = yes`).
- Zum echten Einsatzzeitpunkt, **bevor** das Callcenter entscheidet, wen es morgen früh anruft, existiert `duration` aber noch gar nicht! Sobald wir diese illegitime Zukunftsspalte pflichtgemäß entfernen (`df.drop(columns=["y", "duration"])`), fällt das Luftschloß zusammen und zeigt die **ehrliche Vorhersagegüte vor dem Telefonat** (Abbildung 9, Mitte): **`ROC-AUC = 0,812`** und **`PR-AUC = 0,488`** (bei Schwelle `0,50` werden nur noch `24,2 %` der Käufer erkannt).

Doch es steckt noch eine zweite reale Überraschung in den Daten (Abbildung 9, rechts): Die `41.188` Zeilen stammen aus den Jahren **Mai 2008 bis November 2010**, also mitten aus dem Ausbruch der globalen Finanzkrise! Prüfen wir statt eines zufälligen `70/30`-Splits einen **strengen zeitlichen Split** (erste `70 %` der Zeilen bis Sommer 2009 als Training, letzte `30 %` bis Ende 2010 als Zukunftstest), bricht der **`ROC-AUC` von `0,812` auf `0,565`** ein (und der Recall bei Schwelle `0,50` fällt auf `0,0 %`!). Warum? Im Trainingszeitraum lag der 3-Monats-Euribor im Schnitt bei **`4,69 %`** und nur **`5,57 %`** der Angerufenen zeichneten Festgeld; nach den dramatischen Zinssenkungen der Europäischen Zentralbank lag der Euribor im Testzeitraum bei **`1,14 %`** (**Data Drift** in den Eingaben), zugleich veränderte sich das Kundenverhalten und **`24,55 %`** schlossen ab (**kombinierter Data- und Concept-Drift**)! Ohne laufendes **Drift-Monitoring und Retraining** auf aktuellen Quartalsdaten versagt selbst ein sauber gebautes Modell in einer sich wandelnden Wirtschaft:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

# 1. Zukunftsspalte 'duration' zwingend vor dem Modellbau entfernen!
bm = pd.read_csv("datasets/bank_marketing.csv", sep=";")
y, X_clean = (bm["y"] == "yes").astype(int).to_numpy(), bm.drop(columns=["y", "duration"])
cat_c = X_clean.select_dtypes(include=["object", "string"]).columns.tolist()
num_c = X_clean.select_dtypes(exclude=["object", "string"]).columns.tolist()
prep = ColumnTransformer([("num", StandardScaler(), num_c),
                          ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_c)])
pipe = make_pipeline(prep, HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=200, random_state=42))

# 2. Zufalls-Split (gleiche Marktphase) vs. Zeitlicher Split (Finanzkrise 2008->2010)
X_tr, X_te, y_tr, y_te = train_test_split(X_clean, y, test_size=0.30, random_state=42, stratify=y)
s = int(len(bm) * 0.70)
print("Zufalls-Split PR-AUC:", round(average_precision_score(y_te, pipe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]), 3),
      "| Zeit-Split PR-AUC:", round(average_precision_score(y[s:], pipe.fit(X_clean.iloc[:s], y[:s]).predict_proba(X_clean.iloc[s:])[:, 1]), 3))
```

Bereits dieser Zehnzeiler macht beide Effekte quantitativ sichtbar: Ohne `duration` liegt der ehrliche `PR-AUC` innerhalb derselben Marktphase bei `0,488` (mehr als viermal höher als die Zufalls-Grundquote `0,113`), während der unkompensierte Zinsschock über die Jahresgrenze 2009 hinweg sofort ein Nachtrainieren erzwingt.

:::slides-and-book{minutes="3.5" subtitle="Falle 2 & 3 auf Echtdaten entlarvt"}
#### Direktmarketing-Detektivfall: Target Leakage (`duration`) & Finanzkrisen-Drift

![Gruppiertes Balkendiagramm von ROC-AUC (blau) und PR-AUC (grün) über drei Szenarien auf dem Bank-Marketing-Datensatz: 1. Mit Spalte duration (Target Leakage, rote Warnbox Labor-Täuschung): ROC-AUC = 0,950, PR-AUC = 0,675; 2. Ohne duration auf sauberem Zufalls-Split (grüne Box Ehrliche Modellgüte vor dem Telefonat): ROC-AUC = 0,812, PR-AUC = 0,488; 3. Ohne duration auf zeitlichem Split 2008/09 auf 2010 (gelbe Box Euribor fällt von 4,69 % auf 1,14 %, Retraining nötig): ROC-AUC = 0,565, PR-AUC = 0,294](/figures/06-bank-leakage-und-drift.png)

*Abbildung 9: Drei Auswertungen desselben Datensatzes: Die Spalte `duration` täuscht mit `ROC-AUC = 0,950` ein Wunder vor (links); ohne `duration` erreicht das Modell solide `0,812` / `PR-AUC = 0,488` (Mitte), bricht aber ohne Retraining nach dem Zinssturz der Finanzkrise auf `0,565` ein (rechts) [@moro2014bank], [@kapoor2023leakage].*

> **Zwei Lektionen auf einen Blick:** Entfernen Sie `duration` (**Target Leakage**, erst nach dem Gespräch bekannt!), und überwachen Sie Makro-Merkmale wie den Zins im Live-Betrieb auf **Drift**, damit rechtzeitig neu trainiert wird!
<!-- notes -->
Die drei Balkenpaare erzählen eine komplette reale Projektgeschichte: Team A läßt `duration` drin, feiert 0,950 AUC, geht live, dort steht `duration = 0`, Totalausfall! Team B entfernt `duration` ehrlich (Mitte, 0,812 AUC), läßt das Modell aus dem Hochzinsjahr 2008 aber 18 Monate lang ohne Retraining durch die Finanzkrise weiterlaufen -> Absturz auf 0,565 (rechts)!
:::

### Vom Wahrscheinlichkeits-Score zum Euro-Gewinn: Den optimalen Schwellenwert bestimmen

Betrachten wir nun unser sauberes Modell innerhalb einer aktuellen Marktphase (`12.357` Testkunden, darunter `1.392` tatsächliche Festgeld-Interessenten) aus Sicht der Kampagnenleitung. Welche **konkrete Anrufentscheidung** holt den höchsten wirtschaftlichen Nutzen heraus?

Kalkulieren wir mit realistischen Callcenter-Zahlen:
- Jeder geführte Telefonanruf kostet die Bank **`8 €`** (Personalzeit, Telefonie, Nachbearbeitung).
- Jeder erfolgreich abgeschlossene Festgeldvertrag erwirtschaftet **`80 €`** Deckungsbeitrag (abzüglich der `8 €` Anrufkosten bringt ein **True Positive** also netto **`+72 €`**, während ein vergeblicher Anruf / **False Positive** **`-8 €`** kostet; wer nicht angerufen wird, verursacht `0 €` direkte Anrufkosten).

Nach unserer Kostenformel kostet ein Fehlalarm $C_{\text{FP}} = 8\,\text{EUR}$, während ein übersehener Käufer ($\text{FN}$) den **entgangenen Nettogewinn** $C_{\text{FN}} = 80\,\text{EUR} - 8\,\text{EUR} = 72\,\text{EUR}$ kostet; ein Anruf lohnt sich daher bereits ab einer geschätzten Abschlußwahrscheinlichkeit von:
$$t_{\text{theor}}^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{8\,\text{EUR}}{8\,\text{EUR} + 72\,\text{EUR}} = \frac{8\,\text{EUR}}{80\,\text{EUR}} = \mathbf{0{,}10\;(10\,\%)}$$
weil schon ab `10 %` Erfolgschance der erwartete Ertrag ($0{,}10 \times 80\,\text{EUR} = 8\,\text{EUR}$) die Anrufkosten deckt! Abbildung 10 zeigt die tatsächliche Gewinnkurve über alle Schwellenwerte auf unseren `12.357` Testkunden: Während die voreingestellte Standardschwelle `t = 0,50` nur `497` „todsichere" Kunden anruft und über **`31.000 €` Gewinn auf der Straße liegenläßt** (`+22.984 €`), erreicht die Kurve genau im Bereich um `t = 0,10` (`+53.648 €`) bis **`t* = 0,125`** ihr empirisches Maximum von **`+54.384 €`** bei lediglich `2.292` gezielten Anrufen *(in Produktivprojekten setzt man $t^*$ direkt über die Kostenformel `0,10` oder bestimmt das empirische Optimum per Cross-Validation auf `X_tr`, bevor der Testtresor geöffnet wird)*!

:::slides-and-book{minutes="3.5" subtitle="Geschäftsentscheidung unter Fehlerkosten"}
#### Gewinnkurve auf 12.357 Bankkunden: Warum Standardschwelle 0,50 über 31.000 € verschenkt

![Gewinnkurve in Tausend Euro über dem Entscheidungsschwellenwert t von 0,00 bis 0,80 auf 12.357 Testkunden bei 8 Euro Kosten je Anruf und 80 Euro Ertrag je Abschluß: Waagerecht bei 0 Euro liegt der Mehrheits-Dummy (0 Anrufe, 88,7 % Accuracy); links bei t = 0,00 (alle 12.357 blind anrufen) bleiben nur +12.504 Euro; die grüne Kurve steigt steil auf ihr Maximum beim Kostenoptimum t* = 0,12 mit +54.384 Euro Gewinn bei 2.292 gezielten Anrufen und fällt rechts zur Standardschwelle t = 0,50 auf nur +22.984 Euro ab](/figures/06-bank-gewinnkurve.png)

*Abbildung 10: Ökonomische Bewertung desselben Modells auf `12.357` Testkunden (`8 €` Anrufkosten, `80 €` Ertrag je Abschluß): Das Kostenoptimum nahe $8/80 = 0{,}10$ (`t* = 0,125`) mehr als verdoppelt den Gewinn gegenüber der Standardschwelle `0,50` und vervierfacht ihn gegenüber blindem Anrufen aller Kunden [@moro2014bank].*

> **Ökonomisches Fazit:** Bei `8 €` Anrufkosten gegen `80 €` Ertrag liegt die optimale Schwelle nicht bei `0,50`, sondern nahe **`8 / 80 = 0,10` (`t* = 0,12`)**: Mit nur **`18,5 %` der Anrufe** erzielt die Bank **`+54.384 €` Gewinn** statt `+12.504 €` bei einer Gießkannen-Kampagne!
<!-- notes -->
Diese Kurve verbindet Statistik und Betriebswirtschaft in einem einzigen Bild: Wer nach höchster Accuracy sucht, landet rechts bei t = 0,50 (90,17 % Accuracy, aber nur +22.984 € Gewinn!). Wer den Schwellenwert nach dem Kosten-Nutzen-Verhältnis 8 € / 80 € auf ~0,12 setzt, akzeptiert bewußt etwas niedrigere Gesamt-Accuracy (84,9 %), holt aber +54.384 € Gewinn bei 81 % weniger Telefonaten als beim blinden Anrufen!
:::

Stellen wir alle vier Handlungsstrategien auf den `12.357` Testkunden abschließend in einer gemeinsamen Entscheidungsbilanz gegenüber:

| Kampagnen-Strategie (`12.357` Kunden, davon `1.392` Interessenten) | Getätigte Anrufe | Gewonnene Verträge (`TP`) | Recall | Precision | Test-Accuracy | Netto-Gewinn (`8 €` / `80 €`) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Niemanden anrufen (`Dummy`, `t > 1`)** | `0` | `0` | `0,0 %` | `0,0 %` | `88,74 %` | **`0 €`** |
| **2. Alle blind anrufen (`t = 0,00`)** | `12.357` (`100 %`) | `1.392` | `100,0 %` | `11,3 %` | `11,26 %` | **`+12.504 €`** |
| **3. Modell mit Standardschwelle (`t = 0,50`)** | `497` (`4,0 %`) | `337` | `24,2 %` | `67,8 %` | **`90,17 %`** | **`+22.984 €`** |
| **4. Modell mit Kosten-Schwelle (`t* = 0,125`)** | **`2.292` (`18,5 %`)** | **`909`** | **`65,3 %`** | **`39,7 %`** | `84,90 %` | **`+54.384 €`** |

Beachten Sie die letzte Zeile genau: Strategie 4 hat mit **`84,90 %` eine niedrigere Accuracy als das Nichtstun (`88,74 %`)**, erwirtschaftet für das Unternehmen aber **`+54.384 €` Höchstgewinn** und erspart `81,5 %` aller vergeblichen Telefonate! Einen klareren Beweis dafür, warum *Accuracy* niemals blind als Geschäftsziel dienen darf, gibt es kaum.

:::slides-only{minutes="3" subtitle="Gesamtbilanz der Case Study"}
### Vier Strategien im Direktmarketing-Bilanzvergleich (`12.357` Kunden)

| Strategie (`8 €` Kosten / `80 €` Ertrag) | Anrufe | Verträge (`TP`) | Recall | Precision | Accuracy | Kampagnen-Gewinn |
|---|---:|---:|---:|---:|---:|---:|
| **1. Niemanden anrufen (`Dummy`)** | `0` | `0` | `0,0 %` | `0,0 %` | `88,7 %` | `0 €` |
| **2. Alle blind anrufen (`t = 0,00`)** | `12.357` | `1.392` | `100,0 %` | `11,3 %` | `11,3 %` | `+12.504 €` |
| **3. Modell Standardschwelle (`t = 0,50`)** | `497` | `337` | `24,2 %` | `67,8 %` | **`90,2 %`** | `+22.984 €` |
| **4. Modell Kostenoptimum (`t* = 0,125`)** | **`2.292`** | **`909`** | **`65,3 %`** | **`39,7 %`** | `84,9 %` | **`+54.384 €`** |

> **Pointe der Tabelle:** Die wirtschaftlich beste Strategie (`+54.384 €`) hat mit **`84,9 %` eine niedrigere Accuracy als das Nichtstun (`88,7 %`)**! Gute Modelle liefern kalibrierte Wahrscheinlichkeiten; gute Fachleute setzen daraus die richtige Kostenschwelle.
<!-- notes -->
Auf diese Schlußpointe den Finger legen: Hätte die Bankleitung dem Data-Science-Team befohlen „Maximiert die Test-Accuracy!", hätte das Team Strategie 3 geliefert (90,2 % Accuracy) und über 31.000 Euro Gewinn verschenkt!
:::

*Zum eigenständigen Nachprogrammieren stehen Ihnen die geprüften Begleit-Notebooks unter `notebooks/exercises/06_direktmarketing_evaluation.ipynb` (Übung) sowie `notebooks/solutions/06_direktmarketing_evaluation_loesung.ipynb` (vollständige Musterlösung) zur Verfügung.*

---

## Zusammenfassung und Ausblick

*Stufe 2/3: Praxis-Checkliste, Selbsttest & MLOps in der Cloud*

:::slides-only{layout="section" minutes="0.5"}
# Zusammenfassung & Ausblick
## Praxis-Checkliste, MLOps in der Cloud & Brücke zu Part III (Deep Learning)
:::

### Praxis-Checkliste: Sieben Pflichtfragen vor jedem Modell-Go-Live

Bevor Sie ein eigenes Modell im Semesterprojekt (**Anhang D**), in einer wissenschaftlichen Arbeit oder im Unternehmen freigeben, haken Sie diese **sieben Prüfsteine** der Reihe nach ab:

1. **Ist die Baseline geschlagen?** Liegt das Modell auf der fachlich relevanten Metrik klar über dem `Dummy`-Modell *und* über einer einfachen Linearen/Logistischen Referenz [@ng2018yearning]?
2. **Stimmt die Split-Strategie zur Datenstruktur?** Wurde bei Zeitstempeln chronologisch geteilt, bei mehreren Zeilen pro Person nach Gruppen getrennt (`GroupKFold`) und sonst stratifiziert (`StratifiedKFold`) [@kohavi1995cv]?
3. **Ist jede Spalte frei von Zukunftswissen (*Target Leakage*)?** Stand jeder einzelne Merkmalswert in genau dieser Form schon *vor* dem Vorhersagezeitpunkt fest [@kaufman2012leakage], [@kapoor2023leakage]?
4. **Steckt die gesamte Vorverarbeitung in einer `Pipeline`?** Werden Imputation, Skalierung, Codierung und Merkmalsauswahl ausschließlich auf den jeweiligen Trainingsfalten gelernt?
5. **Blieb der Testtresor während des Tunings verschlossen?** Wurden Modellwahl und Hyperparameter (`RandomizedSearchCV` [@bergstra2012randomsearch]) allein per Kreuzvalidierung auf `X_train` entschieden?
6. **Paßt die Leitmetrik zur Klassenverteilung?** Wurden bei seltenen Zielklassen (`< 15–20 %`) Konfusionsmatrix und **`PR-AUC`** statt bloßer Accuracy und `ROC-AUC` ausgewertet [@saito2015pr]?
7. **Sind Schwellenwert $t$ und Grundquote (Bayes) berücksichtigt?** Wurde $t$ an die asymmetrischen Kosten von Fehlalarmen ($\text{FP}$) und Übersehen ($\text{FN}$) angepaßt und die wahre Trefferquote an der realen Alltags-Prävalenz gespiegelt [@gigerenzer1995frequencies]?

:::slides-only{minutes="3" subtitle="Für Ihre eigene Projektarbeit"}
### Praxis-Checkliste: 7 Pflichtfragen vor jedem Modell-Go-Live
<div class="ml-cols">
<div class="ml-card">
<strong>Daten &amp; Leckschutz (Phasen 1–3)</strong>
<ol>
<li><strong>Baseline dokumentiert?</strong> Schlägt das Modell <code>Dummy</code> &amp; einfache Referenz klar?</li>
<li><strong>Richtiger Split?</strong> Zeitlich bei Zeitachsen, nach Gruppen bei Mehrfachmessungen, sonst stratifiziert.</li>
<li><strong>Kein Zukunftswissen?</strong> Jede Spalte <em>vor</em> der Entscheidung bekannt (kein <code>duration</code>-Leck)?</li>
<li><strong>Alles in <code>Pipeline</code> &amp; CV?</strong> Skalierung nur auf Trainingsfalten; <code>X_test</code> bis zum Schluß versiegelt!</li>
</ol>
</div>
<div class="ml-card">
<strong>Urteil &amp; Einsatz (Phasen 4–5)</strong>
<ol start="5">
<li><strong>Ehrliche Kurve gewählt?</strong> Bei seltenen Klassen <strong><code>PR-AUC</code></strong> statt bloßer Accuracy / <code>ROC-AUC</code> [@saito2015pr].</li>
<li><strong>Schwelle <code>t</code> nach Kosten gesetzt?</strong> Nicht blind bei <code>0,50</code> stehenbleiben!</li>
<li><strong>Prävalenz &amp; Drift bedacht?</strong> Natürliche Häufigkeiten (Bayes) geprüft &amp; Retraining-Plan für den Live-Betrieb definiert.</li>
</ol>
</div>
</div>

> **Merksatz:** Ein mittelmäßiger Algorithmus mit sauberer Evaluation liefert in der Praxis verläßlicheren Nutzen als der modernste Algorithmus mit einem versteckten Datenleck!
<!-- notes -->
Diese Checkliste können die Studierenden eins zu eins als Abnahme-Liste für ihr eigenes Semesterprojekt verwenden.
:::

### Selbsttest und Übungen

**Stufe 1: Verständnisfragen (ohne Code beantwortbar)**

1. Ein Start-up wirbt für ein KI-Modell zur Vorhersage von Maschinenausfällen (Ausfallquote im Werk: `0,5 %` pro Tag) mit **`99,3 %` Test-Accuracy**. Warum reicht diese Angabe nicht aus, wie hoch liegt bereits die triviale Mehrheits-Baseline, und welche beiden Kennzahlen verlangen Sie statt dessen?
2. Erklären Sie an je einem konkreten Satz, warum sowohl (a) der Aufruf `X_scaled = StandardScaler().fit_transform(X)` *vor* `train_test_split` als auch (b) die Spalte `duration` im Bank-Marketing-Datensatz Beispiele für **Data Leakage** sind, obwohl beide Fehler technisch an völlig verschiedenen Stellen entstehen.
3. Bei einer seltenen Krankheit (Prävalenz `0,5 %`, also `5` Kranke unter `1.000` Personen) hat ein Schnelltest **`100 %` Sensitivität** und **`96 %` Spezifität**. Berechnen Sie mit einem kurzen Häufigkeitsbaum an `1.000` Personen im Kopf, wie hoch die Wahrscheinlichkeit ist, bei einem positiven Testergebnis tatsächlich krank zu sein!

**Stufe 2: Anwendungs- und Interpretationsaufgaben**

4. In der Notaufnahme-Studie lieferte unser Random Forest bei Schwelle `0,50` die Werte $\text{TP} = 346$, $\text{FN} = 189$, $\text{FP} = 129$, $\text{TN} = 660$, bei Schwelle `0,30` dagegen $\text{TP} = 442$, $\text{FN} = 93$, $\text{FP} = 352$, $\text{TN} = 437$. Berechnen Sie für `t = 0,30` Recall, Precision und Spezifität und begründen Sie, unter welchem Kostenverhältnis $C_{\text{FN}} / C_{\text{FP}}$ der Wechsel auf `t = 0,30` insgesamt vorteilhaft ist.
5. Öffnen Sie den interaktiven Simulator (oder `notebooks/marimo/06_evaluation_schwelle_bayes.py`), wählen Sie im ersten Reiter **„2. Bank-Direktmarketing"** und stellen Sie den Ertrag je Festgeldabschluß einmal auf **`24 €` (`3×` Anrufkosten)** und einmal auf **`120 €` (`15×` Anrufkosten)**. Wie verschiebt sich der gewinnoptimale Schwellenwert $t^*$, und warum stimmt die Richtung mit der Formel $t^* \approx \text{Kosten} / \text{Ertrag}$ überein?

**Stufe 3: Vertiefungs-Challenge (Zeitlicher Drift & Retraining im Notebook)**

6. Öffnen Sie `notebooks/exercises/06_direktmarketing_evaluation.ipynb`: Wir hatten gesehen, daß ein auf den ersten `70 %` der Zeilen (`s = int(len(df) * 0.70)`, `2008–Sommer 2009`, Hochzinsphase) trainiertes Modell auf den letzten `30 %` (`Sommer 2009–2010`, Niedrigzinsphase) auf `ROC-AUC = 0,565` (`PR-AUC = 0,294`) einbricht. Testen Sie zwei Gegenmaßnahmen: (a) Entfernen Sie die fünf stark driftenden Makro-Spalten (`euribor3m`, `emp.var.rate`, `nr.employed`, `cons.price.idx`, `cons.conf.idx`), auf denen sich die Baum-Splits an alte Zinsniveaus geklammert haben, und (b) simulieren Sie ein **Retraining**, bei dem die ersten `15 %` des Zukunftsfensters (`s2 = s + int(0.15 * (len(df) - s))`) mit ins Training aufgenommen werden. Wie stark erholen sich `ROC-AUC` und `PR-AUC` auf den verbleibenden `10.504` Zukunftskontakten?

:::vertiefung{title="Lösungshinweise zum Selbsttest"}
- **Zu 1:** Die triviale Mehrheits-Baseline (*„nie Wartungsalarm auslösen"*) erreicht bereits **`99,5 %` Accuracy**! Mit `99,3 %` liegt das Start-up-Modell sogar *darunter*. Verlangen Sie die **Konfusionsmatrix** (bzw. **Recall** und **Precision**) sowie den **`PR-AUC`** gegenüber der Grundquote `0,005`.
- **Zu 2:** (a) **Preprocessing-Leakage:** Mittelwert und Standardabweichung von `X` enthalten bereits Informationen aus `X_test` (bzw. aus den Validierungsfalten). (b) **Target Leakage:** `duration` mißt die Länge des Telefonats, steht also vor dem Wählen der Nummer noch gar nicht zur Verfügung und verrät indirekt schon den Gesprächsausgang.
- **Zu 3:** Unter `1.000` Personen sind **`5` krank** und **`995` gesund**. Alle `5` Kranken testen positiv (`TP = 5`). Von den `995` Gesunden erhalten `4 %` (`100 % - 96 %`) einen Fehlalarm: $0{,}04 \times 995 = \mathbf{39{,}8 \approx 40}$ Fehlalarme (`FP`). Von rund `45` positiven Tests sind also nur `5` echt krank: $5 / 44{,}8 \approx \mathbf{11{,}2\,\%}$!
- **Zu 4:** Bei `t = 0,30` gilt: $\text{Recall} = 442 / (442 + 93) = \mathbf{82{,}6\,\%}$, $\text{Precision} = 442 / (442 + 352) = \mathbf{55{,}7\,\%}$, $\text{Spezifität} = 437 / (437 + 352) = \mathbf{55{,}4\,\%}$. Gegenüber `t = 0,50` werden $189 - 93 = \mathbf{96}$ zusätzliche Notfälle gerettet, wofür $352 - 129 = \mathbf{223}$ zusätzliche Vorsichts-Untersuchungen anfallen (`2,32` Zusatzchecks pro gerettetem Notfall). Sobald ein übersehener Notfall mehr als **`2,32-mal`** so schwer wiegt wie ein Zusatzcheck ($C_{\text{FN}} > 2{,}32 \cdot C_{\text{FP}}$), senkt `t = 0,30` die Gesamtschadenssumme!
- **Zu 5:** Bei `24 €` Ertrag (`8 €` Kosten) lohnt sich ein Anruf erst ab rund $8/24 \approx \mathbf{0{,}33}$ Abschlußchance ($t^*$ wandert deutlich nach rechts, viel weniger Anrufe). Bei `120 €` Ertrag genügt schon $8/120 \approx \mathbf{0{,}07}$ Erfolgschance ($t^*$ wandert nach links auf ca. `0,07–0,08`, mehr Kunden werden kontaktiert).
- **Zu 6:** Im zeitlichen Split klammerten sich die Bäume an Regeln wie `euribor3m < 4,1 %`, die 2008 selten waren, ab Sommer 2009 (`euribor3m ≈ 1,1 %`) aber plötzlich auf *alle* Kunden zutrafen! Schon das Weglassen der fünf Makro-Spalten hebt den `ROC-AUC` auf dem 70/30-Zeitsplit von `0,565` auf **`0,643`** (`PR-AUC`: `0,294 → 0,350`). Nimmt man per **Retraining** die ersten `15 %` der neuen Zinsphase (`s2 = 30.684`) ins Training auf, klettert der `ROC-AUC` auf den verbleibenden `10.504` Zukunftskontakten auf **`0,702`** und der **`PR-AUC` von `0,294` auf `0,484`** (bei fünfstufigem rollierendem Retraining über das gesamte Zukunftsfenster sogar auf **`ROC-AUC = 0,745`**; vollständiger Code in `notebooks/solutions/06_direktmarketing_evaluation_loesung.ipynb`).
:::

### Ausblick: Vom Notebook in die Cloud (MLOps, Drift-Monitoring & Part III)

Was passiert nun in Phase 5 unserer Fehler-Landkarte, nachdem ein Modell alle sieben Qualitätsprüfungen bestanden hat und wie unsere **Instagram- oder YouTube-Systeme aus Vorlesung 1** rund um die Uhr Millionen Anfragen in der Cloud (Amazon Web Services, Google Cloud oder Microsoft Azure) beantworten soll?

**D. Sculley und Kollegen (Google Research, 2015)** zeigten in ihrem Klassiker *Hidden Technical Debt in Machine Learning Systems*, daß der eigentliche ML-Modellcode in einem realen Produktivsystem nur ein **winziges Kästchen von kaum `5 %` des Gesamtsystems** ausmacht [@sculley2015debt]. Die übrigen `95 %`, heute unter dem Begriff **MLOps (*Machine Learning Operations*)** zusammengefaßt, kümmern sich um zuverlässigen Betrieb, Versionierung und Überwachung (Abbildung 11):
- **Entkoppelte Echtzeit-Inferenz & Skalierung:** Das fertig trainierte und versionierte Modell (z. B. ein `XGBoost`-Betrugsmodell zusammen mit einem unüberwachten Anomaliedetektor aus Vorlesung 3 in einem Cloud-Speicher wie *Amazon S3*) wird hinter einer geschützten Schnittstelle (*API Gateway* + *Serverless Function / Container*) bereitgestellt. Beim Bezahlen an der Kasse schickt das Kartenterminal die Merkmalszeile per API, erhält in wenigen Millisekunden den Risiko-Score $\hat{p}$ zurück, während das rechenintensive Training getrennt davon nur bei Bedarf auf großen Cloud-Rechnern läuft.
- **Protokollierung, Drift-Monitoring & kontrolliertes Retraining:** Weil im Live-Betrieb die wahren Labels $y$ oft erst Wochen später eintreffen (etwa wenn ein Kunde eine Kreditkartenabrechnung reklamiert), protokolliert ein Datenstrom (*Kinesis / Event-Log*) sämtliche Eingaben und Modell-Scores in Echtzeit. Weicht die Verteilung der aktuellen Eingangsdaten (**Data Drift**, z. B. plötzlicher Zinsrutsch beim `euribor3m`) oder die Trefferquote (**Concept Drift**) von der Trainingsbasis ab, schlägt das Monitoring-Dashboard Alarm, stößt ein **Retraining** auf frischen Daten an und rollt die neue Modellversion erst nach einem bestandenen **A/B-Test** (z. B. zunächst auf `5 %` des Datenverkehrs) vollständig aus.
- **Wahrscheinlichkeits-Kalibrierung & Conformal Prediction:** In der aktuellen Forschung ergänzt man Klassifikatoren zunehmend um Verfahren wie **Conformal Prediction**, die zu jeder Vorhersage mathematisch garantierte Unsicherheitsmengen liefern, so daß ein System im Zweifel ehrlich melden kann: *„Fall unsicher: bitte an einen Menschen übergeben!"*

:::slides-and-book{minutes="3" subtitle="Phase 5: Modelle im echten Cloud-Betrieb"}
#### Vom Notebook in die Cloud: Echtzeit-Inferenz, Protokollierung & Drift-Monitoring (MLOps)

<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/06-orig-aws-referenzarchitektur.png" class="ml-book-tall" alt="Cloud-Referenzarchitektur am Beispiel Amazon Web Services: Anfragen laufen über Amazon API Gateway und AWS Lambda parallel an zwei Amazon-SageMaker-Modelle (Random Cut Forest für Anomalieerkennung und XGBoost für Betrugserkennung), gespeist aus einem Amazon-S3-Bucket für Modelle und Trainingsdaten; sämtliche Vorhersagen fließen unten über Amazon Kinesis Data Firehose in einen Ergebnis-S3-Bucket und ein Amazon-QuickSight-Monitoring-Dashboard" style="max-height:198px;width:auto;background:#ffffff;padding:5px;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Quelle:</strong> Cloud-Referenzarchitektur für Echtzeit-Betrugserkennung (AWS Architecture / SageMaker; Prinzip bei Google Cloud &amp; Azure identisch).</span>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Warum das Notebook erst 5 % ist [@sculley2015debt]</strong>
<ul>
<li><strong>Oben rechts (S3 + SageMaker):</strong> Versionierte Daten &amp; Modelle (Unüberwacht VL 03 + <code>XGBoost</code> VL 05 kombiniert!).</li>
<li><strong>Links (API Gateway + Lambda):</strong> Geprüfte Echtzeit-Anfragen in Millisekunden ohne Dauer-Trainingsserver.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schutz vor Alterung (Unten: Kinesis → Dashboard)</strong>
<ul>
<li>Protokolliert alle Live-Inputs &amp; Scores → erkennt <strong>Data &amp; Concept Drift</strong> frühzeitig → löst <strong>Retraining &amp; A/B-Test</strong> aus!</li>
</ul>
</div>
</div>
</div>

> **MLOps-Grundsatz:** Ein produktives Modell ist kein fertiges Denkmal, sondern ein **lebender Regelkreis** aus API-Inferenz, laufender Drift-Überwachung und kontrolliertem Retraining!
<!-- notes -->
Schöner Rückbezug auf Vorlesung 01, 03 und 05 anhand Ihrer Original-AWS-Grafik: In echten Zahlungssystemen laufen sogar ein unüberwachter Anomaliedetektor (oben, für völlig neue Betrugsmuster!) und ein überwachtes XGBoost-Modell (Mitte, für bekannte Betrugsmuster!) Hand in Hand, während unten über Kinesis und QuickSight genau der Drift überwacht wird, der unser Bankmodell 2009 zu Fall brachte!
:::

Damit haben wir **Part II (Klassisches Machine Learning)** vollständig abgeschlossen! Auf strukturierten Tabellen beherrschen Sie nun den gesamten Bogen von der Regression (VL 04) über Klassifikations- und Baum-Ensembles (VL 05) bis zur wasserdichten Evaluation unter realen Fehlerkosten (VL 06). Ab nächster Woche öffnen wir **Part III (Deep Learning & Verantwortung)**: In **Vorlesung 07 (Neuronale Netze & Deep Learning Grundlagen mit PyTorch)** bauen wir aus den bekannten Bausteinen *gewichtete Summe + Sigmoid/ReLU + Kreuzentropie + Gradient Descent* mehrschichtige **Neuronale Netze**, mit denen Maschinen erstmals Bilder, Audio und Sprache erschließen!

:::slides-only{minutes="3" subtitle="Abschluß Part II & Vorschau Part III"}
### Meilenstein erreicht: Part II abgeschlossen & Ausblick auf Vorlesung 07
<div class="ml-cols">
<div class="ml-card">
<strong>Ihr Werkzeugkasten aus Part I &amp; II (VL 01–06)</strong>
<ul>
<li><strong>Part I (VL 01–03):</strong> EDA, Skalierung, K-Means, Isolation Forest &amp; Embeddings.</li>
<li><strong>VL 04–05:</strong> Lineare/Logistische Regression, Verlustfunktionen, Gradient Descent, Bäume, <strong>Random Forest &amp; Boosting</strong>.</li>
<li><strong>VL 06 (heute):</strong> Kreuzvalidierung, Leckschutz-Pipelines, Konfusionsmatrix, <strong>PR-Kurve, Kosten-Schwelle &amp; Bayes</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche: Start Part III (Deep Learning)</strong>
<ul>
<li><strong>Wo klassische Modelle scheitern:</strong> Rohe Pixel von Bildern, Audiosignale und natürliche Sprache.</li>
<li><strong>Vorlesung 07 (PyTorch):</strong> Vom einzelnen künstlichen Neuron (= Logistische Regression aus VL 05!) zum tiefen <strong>Multi-Layer Perceptron</strong> mit Aktivierungsfunktionen, Backpropagation &amp; Dropout!</li>
</ul>
</div>
</div>

> **Fazit zu Part II:** Sie kennen nun sowohl die stärksten Verfahren für tabellarische Daten als auch das methodische Rüstzeug, um echte Generalisierung von teuren Täuschungen zu unterscheiden!
<!-- notes -->
Motivierender Übergang in die zweite Semesterhälfte: Wer Vorlesung 04 (Gradient Descent), Vorlesung 05 (Logistische Regression & Log-Loss) und Vorlesung 06 (Overfitting & Validierungskurven) verstanden hat, hat bereits 80 % der Mathematik eines Neuronalen Netzes in der Tasche!
:::

---

## Literatur und weitere Links

*Stufe 2/3: Verifizierte Primärquellen, Standardwerke & interaktive Ressourcen*

<!-- bibliography -->

### Kommentierte Leseempfehlungen für Studierende

- **A. Ng (2018), *Machine Learning Yearning* [@ng2018yearning] & G. James u. a. (2023), *An Introduction to Statistical Learning (ISLP)*, Kapitel 5 (*Resampling Methods*) [@james2023islp]:** Beide Werke sind kostenlos online lesbar; Andrew Ng erklärt auf jeweils ein bis zwei knappen Seiten pro Kapitel, wie man Baselines, Train/Dev/Test-Splits und Fehleranalysen in echten Projekten aufsetzt, während ISLP die Kreuzvalidierung mit Python-Code vertieft.
- **S. Kapoor & A. Narayanan (2023), *Leakage and the reproducibility crisis in machine-learning-based science* [@kapoor2023leakage]:** Sehr gut lesbarer Open-Access-Übersichtsartikel aus *Patterns*, der acht wiederkehrende Data-Leakage-Muster in wissenschaftlichen Studien systematisiert und eine Checkliste für eigene Arbeiten mitliefert.
- **T. Fawcett (2006), *An introduction to ROC analysis* [@fawcett2006roc] & T. Saito, M. Rehmsmeier (2015), *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* [@saito2015pr]:** Das ideale Duo, um Konfusionsmatrizen, Schwellenwerte sowie den Unterschied zwischen ROC- und PR-Kurven von Grund auf zu durchdringen (Saito & Rehmsmeier ist frei bei *PLOS ONE* verfügbar).
- **G. Gigerenzer & U. Hoffrage (1995), *How to Improve Bayesian Reasoning Without Instruction: Frequency Formats* [@gigerenzer1995frequencies]:** Ein Klassiker der Kognitionspsychologie, der anschaulich zeigt, wie natürliche Häufigkeiten Ärzten, Juristen und Studierenden helfen, die Prävalenz-Falle ohne Auswendiglernen von Formeln zu vermeiden.

### Weitere geprüfte Links

- **MLU-Explain (Amazon Machine Learning University): Interaktive visuelle Artikel zu *Precision & Recall*, *ROC & AUC* sowie *Bias-Variance Tradeoff*:** [https://mlu-explain.github.io/](https://mlu-explain.github.io/)
- **3Blue1Brown (Grant Sanderson): *Bayes theorem, the geometry of changing beliefs* (visuelle Herleitung auf YouTube):** [https://www.youtube.com/watch?v=HZGCoVF3YvM](https://www.youtube.com/watch?v=HZGCoVF3YvM)
- **Google Research: *Deep Learning Tuning Playbook* (praxiserprobter Leitfaden zur systematischen Hyperparameter-Suche):** [https://github.com/google-research/tuning_playbook](https://github.com/google-research/tuning_playbook)
- **Originaldatensatz der Case Study (*UCI Bank Marketing Dataset*, Moro, Cortez & Rita 2014, CC BY 4.0):** [https://doi.org/10.24432/C5K306](https://doi.org/10.24432/C5K306)
