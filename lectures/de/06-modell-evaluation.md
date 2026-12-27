---
id: "06"
order: 6
act: 2
title: "Modell-Evaluation & typische Fehlerquellen"
subtitle: "Generalisierung, Konfusionsmatrix, Data Leakage & Satz von Bayes"
leitfrage: "Woher wissen wir, ob ein Modell verläßlich generalisiert oder uns täuscht? Welche systematischen Schwächen gibt es, und was kann man dagegen tun?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Stellen Sie sich vor, ein Software-Anbieter präsentiert einer Bank ein neues KI-System zur Betrugserkennung auf Kreditkartenzahlungen oder einer Klinik einen neuen Schnelltest für eine seltene Stoffwechselerkrankung. Das Verkaufsargument lautet: **„Unser Modell erreicht im Test 99,0 % Genauigkeit (*Accuracy*)!“** Sollten Sie das System einsetzen?

Rechnen wir kurz nach: Wenn im Alltag nur 1 % aller Kartenzahlungen betrügerisch sind (bzw. nur 1 % aller Getesteten die seltene Krankheit trägt) und 99 % unauffällig sind, dann erreicht ein Programm aus einer einzigen Codezeile (`gib immer „unauffällig“ zurück`) ebenfalls exakt **99,0 % Genauigkeit**, ohne jemals einen einzigen Betrugsfall oder eine einzige kranke Person zu erkennen. Selbst im umgekehrten Fall gilt: Wenn ein Test tatsächlich 99 % aller Kranken erkennt und bei 95 % aller Gesunden Entwarnung gibt, sind bei einer seltenen 1-%-Erkrankung am Ende **fünf von sechs positiven Alarmen Fehlalarme** (**Prävalenz-Falle / *Base-Rate Fallacy*** [@eddy1982clinical; @gigerenzer1995frequencies]).

Genau an einer solchen Frage hatten wir [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) beendet: Auf unserem Krankenhaus-Datensatz (`krankenhaus.csv`, 4.412 Patienten [@sadikin2020ehr]) übertraf der **Random Forest** mit **76,0 % Test-Genauigkeit** alle einfachen Verfahren deutlich. Doch bei der voreingestellten Standardschwelle 0,50 übersah selbst dieses Modell **35,3 % aller stationär behandlungsbedürftigen Patienten** (189 von 535 stationären Fällen in der Testmenge). Wer Modelle nur nach einer einzelnen Prozentzahl beurteilt oder ein Trainingsprotokoll ungeprüft übernimmt, riskiert in der Praxis teure oder folgenreiche Fehlentscheidungen [@domingos2012; @kapoor2023leakage].

- **Medizin & Psychologie:** Ein übersehener Befund (*False Negative*) hat ganz andere Folgen als eine vorsorgliche Zweituntersuchung (*False Positive*); zudem hängt die Zuverlässigkeit jedes positiven Testergebnisses stark von der Grundhäufigkeit (*Prävalenz*) ab, wie wir heute auch am Beispiel von **Corona-Schnelltests** sehen werden [@eddy1982clinical; @pei2020antigentest].
- **Wirtschaft, Marketing & Finanzen:** Im Direktmarketing kostet ein vergeblicher Telefonanruf wenige Euro, während ein gewonnener Festgeldvertrag ein Vielfaches einbringt [@moro2014bank]. Umgekehrt wiegt ein unentdeckter Kreditausfall schwerer als mehrere abgelehnte Grenzfälle.
- **Wissenschaft & KI-Projekte:** Eine systematische Übersichtsarbeit von **Sayash Kapoor und Arvind Narayanan** wies in Hunderten veröffentlichter wissenschaftlicher ML-Studien aus 17 Fachdisziplinen unbeabsichtigte **Datenlecks (*Data Leakage*)** nach, durch die Modelle auf den Testdaten scheinbar sehr gut abschnitten, auf echten neuen Daten aber versagten [@kapoor2023leakage].

:::slides-only{minutes="2.5" subtitle="Motivation & Alltagsrelevanz"}
### Wenn „99 % Genauigkeit“ nicht weiterhilft: Warum Evaluation entscheidend ist
- **Beispiel Betrugserkennung (1 % Betrugsfälle):** Ein Programm, das jede Zahlung als korrekt einstuft, erreicht sofort **99,0 % Genauigkeit (*Accuracy*)**, erkennt aber **keinen einzigen Betrugsfall**.
- **Offene Frage aus VL 05 (`krankenhaus.csv`):** Unser Random Forest erreichte 76,0 % Test-Accuracy, **übersah bei Schwelle 0,50 aber 189 von 535 stationären Fällen (35,3 %)** [@sadikin2020ehr].
- **Wissenschaft & Praxis:** In Hunderten publizierter ML-Studien führten unbemerkte **Datenlecks (*Data Leakage*)** zu künstlich überhöhten Kennzahlen [@kapoor2023leakage].
- **Relevanz für alle Fachrichtungen:** Egal ob Sie Modelle selbst entwickeln, in Fachabteilungen bewerten oder in Studien prüfen: **Saubere Evaluation schützt vor Fehlschlüssen.**

> Ein Modell zu trainieren erfordert in Python oft nur wenige Zeilen Code; verläßlich zu prüfen, ob es auf neuen Daten trägt, ist die zentrale methodische Aufgabe im Machine Learning.
<!-- notes -->
Mit der einfachen Einstiegsfrage beginnen: „Würden Sie einen Betrugsfilter mit 99 % Genauigkeit kaufen?“ Kurz wirken lassen und auflösen: Ohne Vergleichsmaßstab (Baseline), ohne Trennung der Fehlerarten und ohne Prüfung auf Datenlecks sagt eine einzelne Prozentzahl fast nichts aus.
:::

Um systematisch einzuordnen, *wo* typische Fehler entstehen, knüpfen wir direkt an unseren durchgängigen **5-Phasen-Ablauf des überwachten Machine Learning** aus [Vorlesung 04](/04-ueberwachtes-lernen-regression/) und [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) an (Abbildung 1):
1. **Daten & EDA (Phase 1):** Rohdaten $(X, y)$ sichten, Verteilungen, Ausreißer, fehlende Werte und Grundhäufigkeiten prüfen sowie Aufgabe und Baseline festlegen ([Vorlesung 02](/02-grundlagen-data-science/)).
2. **Aufbereiten & Split (Phase 2):** Datensatz in Trainings-, Validierungs- (bzw. $k$-Fold-CV) und zurückgehaltene Testdaten (`X_test`, 20–30 %) teilen und jede Vorverarbeitung in einer `Pipeline` ausschließlich auf Trainingsdaten lernen.
3. **Training & Tuning (Phase 3):** Offene Modellgewichte $(w, b, \text{Splits})$ iterativ über Vorwärtsrechnung, Verlustfunktion und Parameter-Update anpassen sowie Hyperparameter ($\eta$, Baumtiefe, $\alpha$) auf Validierungsdaten abstimmen (VL 04 & VL 05).
4. **Prüfung & Urteil (Phase 4 – Kern dieser Vorlesung):** Gewichte fest einfrieren, das fertige Modell ein einziges Mal auf `X_test` auswerten, Metriken gegen die Baseline prüfen und den Schwellenwert $\tau$ an reale Fehlerkosten anpassen.
5. **Live-Betrieb (Phase 5):** Echtzeit-Vorhersagen per API auf neuen Daten ohne bekanntes $y$, laufendes Monitoring auf Daten- und Verhaltensverschiebungen sowie kontrolliertes Retraining per A/B-Test.

:::slides-and-book{minutes="2.5" subtitle="Gesamtablauf im Überblick" title="Der 5-Phasen-Ablauf im überwachten Machine Learning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/04-ml-lebenszyklus-5-phasen.drawio.svg" alt="Fünfphasiges Ablaufdiagramm des überwachten Machine Learning: 1. Daten und EDA mit Rohdaten, Prüfung und Zielgröße (VL 02); 2. Aufbereiten und Split in Trainings-, Validierungs- und zurückgehaltene Testdaten samt Pipeline; 3. Training und Tuning mit offenen Gewichten durch Vorwärtsrechnung, Fehlerfunktion und Parameter-Update (Kern von VL 04 und VL 05); 4. Prüfung und Urteil mit fest eingefrorenen Gewichten auf X_test, Metriken und Schwellenwert (Kern von VL 06); 5. Live-Betrieb mit API-Inferenz, Monitoring und kontrolliertem Retraining" />
<span class="ml-caption"><strong>Abbildung 1:</strong> Einheitlicher 5-Phasen-Ablauf über Teil II (VL 04–06), eigene Darstellung nach CRISP-DM (Chapman et al. [@chapman2000crispdm]) und Amershi et al. [@amershi2019se4ml]. Entscheidend für Vorlesung 06 ist die strenge Grenze zwischen <strong>Phase 3 (Gewichte offen)</strong> und <strong>Phase 4 (Gewichte eingefroren, einmalige Prüfung auf <code>X_test</code>)</strong> [@james2023islp; @ng2018yearning].</span>
</div>

> **Grundregel:** Solange noch ein Modellgewicht, eine Skalierung oder ein Hyperparameter angepaßt wird, befinden Sie sich in **Phase 3 (Training & Tuning)**; die **zurückgehaltenen Testdaten (`X_test`)** werden erst in **Phase 4** mit fest eingefrorenem Modell ein einziges Mal ausgewertet!
<!-- notes -->
Denselben 5-Phasen-Ablauf wie in VL 04 und VL 05 aufgreifen: Phase 1 (EDA) kam aus VL 02, Phase 2 & 3 (Split & Training) aus VL 04–05; heute stehen die strenge Grenze vor Phase 4 (eingefrorene Prüfung, Metriken, Schwellenwert, Bayes), die systematischen Fehlerquellen entlang aller 5 Phasen und im Ausblick Phase 5 (MLOps) im Fokus.
:::

Nach diesem sechsten Kapitel (dem Abschluß von **Teil II: Klassisches Machine Learning**) können Sie:
1. Anhand der **Fehler-Landkarte des ML-Lebenszyklus** einordnen, in welcher der fünf Projektphasen welche systematischen Fehlerquellen auftreten, den Unterschied zwischen **Bias und Varianz** am Zielscheiben-Modell sowie an der U-Kurve erklären und die **3-stufige Baseline-Hierarchie** anwenden.
2. Daten sauber per **Train/Validation/Test**, **stratifizierter k-Fold Cross-Validation** [@kohavi1995cv] und **zeitlichem Split** aufteilen, Hyperparameter effizient mit **Random Search** [@bergstra2012randomsearch] abstimmen und die drei Hauptformen von **Data Leakage** [@kaufman2012leakage; @kapoor2023leakage] durch `Pipeline`-Kapselung verhindern.
3. Aus der **Konfusionsmatrix** die Kennzahlen **Precision**, **Recall (Sensitivität)**, **Spezifität** und **F1-Score** berechnen, begründen, warum die **Precision-Recall-Kurve** bei seltenen Zielklassen aussagekräftiger ist als die **ROC-Kurve** [@fawcett2006roc; @saito2015pr], warum künstliches Resampling Wahrscheinlichkeiten verzerrt [@vandengoorbergh2022imbalance] und wie der **Entscheidungsschwellenwert** in Python gezielt nach Fehlerkosten eingestellt wird.
4. Den **Satz von Bayes** [@bayes1763essay] über das **Mengendiagramm**, den **3-Schritt-Rechenweg** und **natürliche Häufigkeiten** [@gigerenzer1995frequencies] auf medizinische Tests sowie **Corona-Schnelltests** [@pei2020antigentest] anwenden und den Effekt eines zweiten Bestätigungstests berechnen.
5. Auf dem realen **Direktmarketing-Datensatz einer portugiesischen Bank** (41.188 Telefonkontakte [@moro2014bank; @moro2014bankdataset]) ein Target Leakage (`duration`) sowie einen Finanzkrisen-Drift [@gama2014drift] aufdecken und den Kampagnengewinn in Euro über den Schwellenwert optimieren.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## Fehler-Landkarte, Bias-Varianz-Kompromiß & Baseline-Hierarchie
:::

### Die Fehler-Landkarte: Wo entstehen systematische Fehler entlang des Lebenszyklus?

Wenn ein Machine-Learning-System in der Praxis scheitert, liegt die Ursache fast nie daran, daß ein Algorithmus aus `scikit-learn` intern falsch gerechnet hätte. Vielmehr entstehen **systematische Verzerrungen und methodische Fehler** in jeder der fünf Phasen des Lebenszyklus [@suresh2021harm; @kapoor2023leakage] (Abbildung 2):

1. **In Phase 1 (Daten & EDA):** Fehlen relevante Gruppen oder sind nur erfolgreiche Fälle in der Datenbank erhalten (**Selection** und **Survivorship Bias** aus [Vorlesung 02](/02-grundlagen-data-science/)) oder stammen die Erhebungen aus einer nicht repräsentativen Teilgruppe (**Stichproben-Bias** [@suresh2021harm]), lernt das Modell ein verzerrtes Abbild der Realität. Ist die gesuchte Zielklasse zudem sehr selten (z. B. 1 % Betrug oder Krankheit), bereitet das bereits spätere Bewertungs- und Fehlalarm-Fallen vor. *Gegenmaßnahme:* Gründliche EDA, Prüfung der Datenherkunft und Erfassung der echten Grundquote (Prävalenz) vor dem Modellbau.
2. **In Phase 2 (Aufbereiten & Split):** Hier entsteht **Data Leakage (*Datenleck*)** [@kaufman2012leakage; @kapoor2023leakage] in drei Formen: Skalierung oder Imputation **vor** dem Train/Test-Split (*Preprocessing Leakage*), **Zukunftsspalten** im Input (wie die Gesprächsdauer `duration` *nach* einem Werbeanruf, *Target Leakage*) sowie **Zeit-, Gruppen- oder Duplikat-Split-Fehler** (zufälliges Mischen von Zeitreihen oder identischen Personen über Training und Test). *Gegenmaßnahme:* Zuerst teilen, jede Transformation in einer `Pipeline` kapseln, nur vorab bekannte Merkmale zulassen und bei Bedarf zeitlich oder nach Gruppen trennen.
3. **In Phase 3 (Training & Tuning):** Ein zu einfaches Modell übersieht das Grundmuster (**Underfitting / hoher Bias**); ein zu komplexes Modell ohne Begrenzung seiner Freiheitsgrade (etwa ein unbegrenzt tiefer Entscheidungsbaum) lernt zufälliges Rauschen auswendig (**Overfitting / hohe Varianz**). Und wer Hyperparameter wiederholt direkt auf `X_test` optimiert, paßt das Modell unbemerkt an genau diese Testmenge an [@james2023islp]. *Gegenmaßnahme:* Modellkomplexität per Regularisierung und Ensembles steuern (VL 04–05), Hyperparameter ausschließlich per stratifizierter k-Fold Cross-Validation [@kohavi1995cv] und Random Search [@bergstra2012randomsearch] auf `X_train` abstimmen und `X_test` bis zur Endprüfung sperren.
4. **In Phase 4 (Prüfung & Urteil):** Hier drohen vier klassische Fehlurteile:
   - das **Accuracy-Paradoxon**: Bei stark ungleichen Klassen (z. B. 99 % reguläre Zahlungen, 1 % Betrug) erzielt die sture Vorhersage *„immer regulär“* 99 % Genauigkeit, ohne einen einzigen gesuchten Fall zu erkennen;
   - das ungeprüfte Festhalten an der **Standardschwelle $\tau = 0{,}50$**, obwohl ein übersehener Notfall viel schwerer wiegt als ein Fehlalarm, sowie **verzerrte Wahrscheinlichkeiten durch künstliches Resampling** (`SMOTE` / `class_weight="balanced"` [@vandengoorbergh2022imbalance]);
   - **Fehlalarme bei seltenen Ereignissen (*Prävalenz-Falle / Satz von Bayes*):** Selbst eine kleine Fehlalarmquote von 5 % erzeugt unter 990 Gesunden rund 50 Fehlalarme gegenüber nur 10 echten Treffern unter 10 Kranken [@eddy1982clinical; @gigerenzer1995frequencies].
   - *Gegenmaßnahme:* Vergleich gegen Baselines, Konfusionsmatrix, PR-Kurve [@saito2015pr], kalibrierte Kosten-Schwelle $\tau^*$ und Häufigkeitsbaum.
5. **In Phase 5 (Live-Betrieb):** Selbst ein sauber geprüftes Modell verliert im Betrieb an Güte, sobald sich die Verteilung der Eingangsdaten (**Data Drift**, etwa neue Kundengruppen oder geänderte Sensoren) oder der Zusammenhang zwischen Merkmalen und Zielgröße (**Concept Drift**, etwa nach einem Zinsrutsch in einer Finanzkrise [@gama2014drift]) verschiebt. Hinzu kommen **Feedback-Schleifen (*Feedback Loops*)** [@sculley2015debt; @suresh2021harm]: Sperrt ein Betrugs- oder Kreditmodell bestimmte Anträge automatisch, erfährt das System nie, ob diese abgelehnten Fälle tatsächlich unauffällig gewesen wären, und verstärkt seine eigenen Blindstellen im nächsten Training (vertieft in [Vorlesung 09](/09-explainable-ai-fairness/)). *Gegenmaßnahme:* MLOps-Monitoring, Drift-Alarme, regelmäßiges Retraining und kontrollierte A/B-Tests.

:::slides-and-book{minutes="2" subtitle="Wegweiser durch Vorlesung 06" title="Fehler-Landkarte im ML-Lebenszyklus: Systematische Fehlerquellen & Gegenmaßnahmen"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/06-fehlerquellen-lebenszyklus.drawio.svg" alt="Fünfspaltige Fehler-Landkarte entlang des ML-Lebenszyklus mit roten Fehlerboxen in der Mitte und grünen Gegenmaßnahmen unten: 1. Daten und EDA (Selection/Survivorship Bias, unrepräsentative Daten, seltene Zielklasse -> EDA, Herkunft und Grundquote prüfen); 2. Aufbereiten und Split (Data Leakage durch Skalieren vor dem Split, Zukunftsspalten wie duration oder Zeit-, Gruppen- und Duplikat-Split-Fehler -> erst teilen, dann Pipeline und zeitlicher oder Gruppen-Split); 3. Training und Tuning (Underfitting, Overfitting, Tuning auf X_test -> Regularisierung/Ensembles, stratifizierte k-Fold CV und Random Search auf Train, X_test sperren); 4. Prüfung und Urteil (Accuracy-Paradoxon, starre Schwelle τ = 0,50 und Resampling-Verzerrung, Fehlalarme bei seltener Klasse nach Bayes -> Baseline, Konfusionsmatrix, PR-Kurve, Kosten-Schwelle und Häufigkeitsbaum); 5. Live-Betrieb (Data Drift, Concept Drift, Feedback-Schleifen -> MLOps-Monitoring, Drift-Alarme, Retraining und kontrollierte A/B-Tests)" />
<span class="ml-caption"><strong>Abbildung 2:</strong> Systematische Fehlerquellen von der Datenerhebung bis zum Live-Betrieb und ihre jeweiligen Gegenmaßnahmen, eigene Darstellung nach Suresh &amp; Guttag [@suresh2021harm] sowie Kapoor &amp; Narayanan [@kapoor2023leakage].</span>
</div>

> **Leitidee:** Jede der fünf Phasen im ML-Lebenszyklus birgt eigene systematische Fehlerquellen, denen jeweils eine klare methodische Gegenmaßnahme gegenübersteht.
<!-- notes -->
Diese Übersicht strukturiert die gesamte Vorlesung exakt entlang unserer 5 Phasen aus Abbildung 1: Phase 1 kennen wir aus VL 02; heute vertiefen wir Phase 2 (Data Leakage), Phase 3 (Bias-Varianz, CV & Random Search), Phase 4 (Konfusionsmatrix, Schwellenwert, Kalibrierung & Bayes) sowie in der Case Study und im Ausblick Phase 5 (Drift, Feedback-Schleifen & MLOps).
:::

Die folgende Übersicht faßt alle fünf Phasen aus Abbildung 2 mit einer knappen Erklärung jeder Fehlerquelle und der zugehörigen Gegenmaßnahme zum Nachschlagen zusammen:

:::slides-and-book{minutes="2" subtitle="Alle 5 Phasen im Überblick" title="Fehlerquellen entlang des ML-Lebenszyklus: Erklärung & Maßnahmen"}
| Phase | Typische Fehlerquellen &amp; kurze Erklärung | Methodische Maßnahme |
|---|---|---|
| **1. Daten &amp; EDA** | **Selection / Survivorship Bias** (VL 02), unrepräsentative Stichproben [@suresh2021harm] und **extrem seltene Zielklassen** verzerren das Lernproblem von Beginn an. | Gründliche EDA, Datenherkunft und echte Grundquote (Prävalenz) vorab prüfen. |
| **2. Aufbereiten &amp; Split** | **Data Leakage** [@kaufman2012leakage; @kapoor2023leakage]: Skalieren vor dem Split, Zukunftsspalten (`duration`) oder Zufalls-Split bei Zeitreihen, Gruppen bzw. Duplikaten. | Erst teilen, dann `Pipeline`; Zukunftsspalten streichen; `TimeSeriesSplit` / `GroupKFold`. |
| **3. Training &amp; Tuning** | **Underfitting** (hoher Bias), **Overfitting** (hohe Varianz) sowie wiederholtes **Hyperparameter-Tuning auf `X_test`** [@james2023islp]. | Regularisierung &amp; Ensembles (VL 04–05); stratifizierte k-Fold CV &amp; Random Search nur auf `X_train`. |
| **4. Prüfung &amp; Urteil** | **Accuracy-Paradoxon**, feste Schwelle τ&nbsp;=&nbsp;0,50, **Resampling-Kalibrierungsfehler** [@vandengoorbergh2022imbalance] und **Prävalenz-Falle** (Bayes [@eddy1982clinical]). | Baseline, Konfusionsmatrix, PR-Kurve [@saito2015pr], Kosten-Schwelle τ* &amp; Häufigkeitsbaum [@gigerenzer1995frequencies]. |
| **5. Live-Betrieb** | **Data Drift** (neue Eingaben), **Concept Drift** (neues Verhalten [@gama2014drift]) und **Feedback-Schleifen** (Modell blendet eigene Ablehnungen aus, VL 09 [@sculley2015debt]). | MLOps-Monitoring, Drift-Alarme, regelmäßiges Retraining &amp; kontrollierte A/B-Tests. |

> **Prüfregel:** Kein ML-Projekt scheitert allein am Algorithmus – prüfen Sie jede der fünf Phasen gezielt auf diese typischen Fallstricke.
<!-- notes -->
Die Tabelle ergänzt die visuelle Landkarte der vorherigen Folie um je einen prägnanten Erklärungssatz: Besonders kurz die Feedback-Schleifen in Phase 5 ansprechen (wenn ein Modell Anträge blockiert, fehlen später die Gegenbeispiele im Trainingsdatensatz – das greifen wir in VL 09 unter Fairness & Bias wieder auf).
:::

### Generalisierung: Das Zielscheiben-Modell und die Bias-Varianz-Kurve

Knüpfen wir an unsere **Kernthese des Kurses** aus [Vorlesung 01](/01-einfuehrung-und-uebersicht/) an: *Machine Learning bedeutet, Muster in Daten so zu komprimieren, daß sie auf unbekannte Fälle generalisieren [@schmidhuber2009compression; @domingos2012].* Wenn ein Modell auf neuen Daten danebenliegt, setzt sich sein Gesamtfehler (neben unvermeidbarem Zufallsrauschen) aus zwei grundverschiedenen Anteilen zusammen. Das bekannte **Zielscheiben-Modell** nach **Scott Fortmann-Roe** [@fortmannroe2012biasvariance] macht diese beiden Fehlerarten sofort sichtbar (Abbildung 3):

- **Bias (*systematische Verzerrung*):** Wie weit liegt das Modell *im Durchschnitt* neben dem wahren Muster im Zentrum der Zielscheibe? Ein **hoher Bias** entsteht, wenn das Modell zu einfach und zu unflexibel gebaut ist (**Underfitting**, z. B. eine Gerade auf einer Kurve): Selbst wenn wir es zehnmal auf frischen Stichproben neu trainieren, treffen alle Schüsse eng gebündelt denselben falschen Fleck abseits der Mitte (Abbildung 3, unten links).
- **Varianz (*Stichproben-Empfindlichkeit / Streuung*):** Wie stark springen die Vorhersagen hin und her, wenn man das Modell auf einer leicht veränderten Trainingsstichprobe neu trainiert? Eine **hohe Varianz** entsteht, wenn ein Modell zu komplex gewählt wird (**Overfitting**, z. B. ein sehr tiefer Einzelbaum ohne Tiefenbegrenzung): Es paßt sich jedem zufälligen Ausreißer seiner jeweiligen Trainingsdaten an, so daß die Treffer weit über die gesamte Scheibe verstreut liegen (Abbildung 3, oben rechts) [@fortmannroe2012biasvariance; @james2023islp].

:::slides-and-book{minutes="2.5" subtitle="Zwei Arten von Modellfehlern" title="Bias vs. Varianz anschaulich: Das Zielscheiben-Modell"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/06-bias-varianz-zielscheibe.drawio.svg" alt="Vierfeldertafel mit vier Zielscheiben zum Unterschied zwischen Bias und Varianz: 1. Oben links Niedriger Bias und Niedrige Varianz (Zielzustand / gute Generalisierung: alle Treffer eng im roten Zentrum, z. B. Random Forest oder Ridge); 2. Oben rechts Niedriger Bias und Hohe Varianz (Overfitting / zu komplexes Modell: Treffer liegen im Mittel ums Zentrum, streuen aber weit über alle Ringe); 3. Unten links Hoher Bias und Niedrige Varianz (Underfitting / zu starres Modell: Treffer liegen eng zusammen, aber systematisch rechts oben neben dem Zentrum); 4. Unten rechts Hoher Bias und Hohe Varianz (ungünstigster Fall: systematisch verschoben und stark verstreut)" />
<span class="ml-caption"><strong>Abbildung 3:</strong> Das Zielscheiben-Modell nach Scott Fortmann-Roe [@fortmannroe2012biasvariance] trennt systematische Abweichung (<strong>Bias</strong>, Zeilen) von Stichproben-Streuung (<strong>Varianz</strong>, Spalten): Jeder Punkt steht für ein Modell auf einer neuen Trainingsstichprobe [@james2023islp].</span>
</div>

> **Kurzformel:** **Hoher Bias (Underfitting)** zielt stabil am wahren Muster vorbei; **hohe Varianz (Overfitting)** reagiert überempfindlich auf Zufälle der jeweiligen Trainingsstichprobe!
<!-- notes -->
Anschaulicher Rückbezug auf Vorlesung 05: Warum hat unser Random Forest aus 200 tiefen Bäumen gewonnen? Ein einzelner tiefer Baum sitzt oben rechts (niedriger Bias, aber hohe Varianz). Indem der Random Forest über 200 verschiedene Zufallsbäume mittelt, zieht er die weit verstreuten Schüsse von oben rechts nach oben links ins Zentrum!
:::

Auch unsere **Prüfungsvorbereitungs-Analogie** ordnet sich hier nahtlos ein: Wer vor der Klausur nur das Inhaltsverzeichnis überfliegt (**Underfitting / hoher Bias**), macht schon bei den Übungsaufgaben zu Hause und erst recht in der Prüfung viele Fehler. Wer dagegen drei alte Klausuren samt Tippfehlern auswendig lernt (**Overfitting / hohe Varianz**), erzielt zu Hause 100 %, scheitert aber an neuen Prüfungsfragen. Trägt man die Modellkomplexität auf der X-Achse auf, sinkt der **Trainingsfehler** immer weiter, während der Fehler auf ungesehenen Daten eine **U-Kurve** bildet (Abbildung 4):

:::slides-and-book{minutes="2.5" subtitle="Verlauf über die Modellkomplexität" title="Der Bias-Varianz-Kompromiß: Trainingsfehler vs. U-Kurve auf neuen Daten"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/06-bias-varianz-kurve.png" alt="Kurvendiagramm des Bias-Varianz-Kompromisses über der Modellkomplexität von sehr einfach links bis sehr komplex rechts: Oben verläuft waagerecht gestrichelt die Baseline; die blaue Kurve des Trainingsfehlers fällt stetig gegen null ab; die rote Kurve des Validierungs- und Testfehlers bildet eine U-Kurve mit hohem Fehler links im gelben Bereich 1. Underfitting (Hoher Bias: zu starr), ihrem Minimum in der grünen Mitte 2. Bestes Modell (Generalisierung) und starkem Wiederanstieg rechts im roten Bereich 3. Overfitting (Hohe Varianz: Rauschen), wo eine große Lücke zum niedrigen Trainingsfehler klafft" />
<span class="ml-caption"><strong>Abbildung 4:</strong> Mit steigender Modellkomplexität sinkt der Trainingsfehler (blau) stetig, während der Fehler auf ungesehenen Daten (rot) nach dem Optimum wieder ansteigt (<strong>Overfitting</strong>) [@james2023islp; @domingos2012].</span>
</div>

> Ein niedriger Trainingsfehler allein belegt keine Generalisierung: Entscheidend ist das Minimum der **U-Kurve auf ungesehenen Daten**!
<!-- notes -->
Anhand der Kurve drei typische Projektdiagnosen ablesen: 1. Trainings- und Testfehler beide hoch -> Underfitting (links). 2. Trainingsfehler winzig, Testfehler hoch (große Lücke rechts) -> Overfitting (Regularisierung, Tiefenbegrenzung, Ensemble oder mehr Daten nutzen). 3. Fehler noch über der gestrichelten Baseline -> Programmierfehler oder Merkmale ohne Informationsgehalt.
:::

### Die 3-stufige Baseline-Hierarchie: Woran messen wir echte Modellgüte?

In Abbildung 4 markiert die gestrichelte Linie oben die **Baseline**. Ob 76 % Genauigkeit in der Notaufnahme oder 63.000 \$ RMSE bei Immobilienpreisen gut sind, zeigt erst der Vergleich mit drei klaren Referenzstufen [@ng2018yearning]:
1. **Stufe 1: Triviale Null-Regel (`DummyRegressor` / `DummyClassifier`):** Was erreicht man ganz ohne Merkmalswissen allein durch Vorhersage des Trainings-Mittelwerts (Regression, VL 04) bzw. der häufigsten Klasse (Klassifikation, VL 05)? Übertrifft ein Modell diese Stufe nicht, liegt ein Fehler vor oder die Spalten enthalten kein nutzbares Signal.
2. **Stufe 2: Einfaches Referenzmodell oder Fach-Faustregel:** Was leistet die bisherige Entscheidungsregel der Fachabteilung oder eine sauber skalierte Lineare bzw. Logistische Regression? Ein komplexeres Verfahren lohnt sich nur, wenn es diese einfache Referenz merklich übertrifft.
3. **Stufe 3: Menschliche Leistung (*Human-Level Baseline*) bzw. theoretische Datengrenze:** Wie genau entscheidet eine erfahrene Fachperson anhand *genau derselben* Tabellenspalten [@ng2018yearning]? Überlappen sich gesunde und kranke Personen in denselben zehn Blutwerten biologisch, stößt dort jeder Algorithmus an eine natürliche Obergrenze; weitere Fortschritte erfordern dann zusätzliche Eingabemerkmale.

:::slides-only{minutes="2.5" subtitle="Vergleichsmaßstab"}
### Drei Vergleichsstufen zur Einordnung der Modellgüte
<div class="ml-cols">
<div class="ml-card">
<strong>Die drei Referenzstufen</strong>
<ol>
<li><strong>Einfachste Null-Regel (<code>Dummy</code>):</strong> Mittelwert bzw. häufigste Klasse (z. B. 59,6 % Klinik, 88,7 % Bank).</li>
<li><strong>Einfaches Referenzmodell:</strong> Bisherige Fachregel oder skalierte <strong>Lineare / Logistische Regression</strong>.</li>
<li><strong>Mensch / Datengrenze:</strong> Fachperson auf <em>denselben</em> Eingabemerkmalen [@ng2018yearning].</li>
</ol>
</div>
<div class="ml-card">
<strong>Praktische Konsequenz</strong>
<ul>
<li><strong>Modell ≤ Stufe 1:</strong> Code-Fehler oder Merkmale ohne Vorhersagekraft.</li>
<li><strong>Komplexes Modell ≈ Stufe 2:</strong> Einfaches, leicht erklärbares Modell vorziehen.</li>
<li><strong>Modell ≈ Stufe 3, aber noch zu ungenau:</strong> Statt weiterem Parameter-Tuning <strong>bessere Merkmale</strong> erheben.</li>
</ul>
</div>
</div>

> **Merksatz:** Geben Sie in Berichten und Präsentationen zu jeder Modellmetrik immer die zugehörige **Baseline** als Vergleichswert an.
<!-- notes -->
Diese drei Stufen geben jedem Projekt eine klare Orientierung: Wer bereits dicht an der Datengrenze (Stufe 3) liegt, gewinnt durch wochenlanges Hyperparameter-Tuning kaum noch etwas hinzu, sondern braucht reichhaltigere Eingangsdaten.
:::

---

## Detaillierung

*Stufe 2: Intuition, Mechanik, systematische Schwächen & Python-Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung I: Saubere Datenaufteilung & Vermeidung von Data Leakage
## Kreuzvalidierung, Hyperparameter-Suche & lecksichere Pipelines
:::

### Train / Validation / Test, Kreuzvalidierung und zeitliche Splits

Warum reicht ein einfacher 70/30-Split nicht mehr aus, sobald wir **mehrere Algorithmen vergleichen und Hyperparameter abstimmen** (etwa Baumtiefe `max_depth`, Nachbarzahl $k$ oder Lernrate $\eta$)?

Wer 50 verschiedene Einstellungen ausprobiert und jede davon direkt auf `X_test` bewertet, wählt am Ende diejenige Einstellung aus, die auf genau dieser Testmenge zufällig am günstigsten lag. Die gemeldete Testgüte fällt dadurch systematisch zu hoch aus, weil `X_test` bereits zur Auswahlentscheidung benutzt wurde.

Deshalb trennt man **Modellauswahl** und **einmalige Endprüfung** strikt voneinander [@james2023islp; @kohavi1995cv]:
- **Bei sehr großen Datensätzen ($n > 50.000$):** Eine feste Dreiteilung in **Training** (z. B. 70 %), **Validierung** (15 %, für Modellwahl und Hyperparameter) und **zurückgehaltene Testdaten** (15 %, einmalige Abschlußprüfung).
- **Standard bei kleinen bis mittleren Tabellen ($n \le 50.000$): $k$-fache Kreuzvalidierung (*$k$-Fold Cross-Validation*, Abbildung 5 oben):** Zunächst werden 20–30 % als unabhängige Testmenge (`X_test`, `y_test`) zurückgehalten. Die Trainingsmenge (`X_train`, `y_train`) wird in $k$ gleich große Teilmengen (*Falten / Folds*, meist $k = 5$ oder $k = 10$ [@kohavi1995cv]) zerlegt. In fünf Durchläufen dient abwechselnd jeweils ein Fünftel als Validierungsmenge und die übrigen vier Fünftel als Trainingsdaten; bei Klassifikation sichert **`StratifiedKFold`** in jeder Falte denselben Klassenanteil [@kohavi1995cv]. Der Mittelwert über alle fünf Läufe (z. B. ROC-AUC = 0,795 ± 0,011 für unseren Klinik-Random-Forest) entscheidet über Modell und Hyperparameter, ohne eine einzige Zeile von `X_test` zu berühren.
- **Ausnahme bei Zeitstempeln oder Gruppen (Abbildung 5 unten):** Besitzen Daten eine **zeitliche Ordnung** (Finanzmärkte, Wetter, Kampagnen von 2008 bis 2010), darf nicht zufällig gemischt werden: Trainingsdaten müssen zeitlich vor den Validierungs- und Testdaten liegen (`TimeSeriesSplit`). Stammen mehrere Zeilen von **derselben Person** (z. B. mehrere Klinikbesuche), hält `GroupKFold` alle Einträge einer Person in derselben Falte zusammen.

:::slides-and-book{minutes="3" subtitle="Robuste Datenaufteilung" title="Stratifizierte 5-Fold Cross-Validation & Zeitlicher Split bei Zeitreihen"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/06-cv-und-splits.drawio.svg" alt="Zweiteiliges Schema zur Datenaufteilung: Oben Teil A zeigt die stratifizierte 5-Fold Cross-Validation auf den 70 % Trainingsdaten mit fünf Läufen, in denen das grüne Validierungs-Fünftel schrittweise von links nach rechts durchwandert und die vier blauen Fünftel trainieren, während rechts die zurückgehaltenen Testdaten während aller fünf Läufe unberührt bleiben und nur einmal am Schluß ausgewertet werden; unten Teil B zeigt den zeitlichen Split bei Zeitstempeln, bei dem die Vergangenheit (z. B. Mai 2008 bis Juli 2009) das Training bildet und ausschließlich auf die Zukunft (2009 bis November 2010) getestet wird" />
<span class="ml-caption"><strong>Abbildung 5:</strong> Oben rotiert die <strong>5-Fold Cross-Validation</strong> fünfmal durch <code>X_train</code>, während <code>X_test</code> rechts unberührt bleibt [@kohavi1995cv]; unten trennt ein zeitlicher Split Vergangenheit und Zukunft.</span>
</div>

> **Merksatz:** Stimmen Sie Modelle und Hyperparameter per **stratifizierter 5-Fold Cross-Validation** auf `X_train` ab (bzw. per **zeitlichem Split** bei Zeitreihen) und werten Sie `X_test` erst ein einziges Mal ganz am Schluß aus!
<!-- notes -->
Der Vorteil gegenüber einem einzelnen kleinen Validierungsset liegt auf der Hand: Bei 5-Fold CV wird jede Trainingszeile genau einmal zur Validierung genutzt, und die Streuung zwischen den 5 Läufen zeigt sofort, wie stabil das Verfahren arbeitet.
:::

#### Hyperparameter effizient abstimmen: Warum Random Search besser sucht als Grid Search

Für die automatisierte Hyperparameter-Suche mittels Kreuzvalidierung bietet `scikit-learn` zwei Grundstrategien:
- **Rastersuche (`GridSearchCV`):** Prüft alle Kombinationen vorgegebener fester Stufen (bei drei Parametern mit je 5 Stufen bereits $5 \times 5 \times 5 = 125$ Kombinationen, mit 5-Fold CV also 625 Modelltrainings).
- **Zufallssuche (`RandomizedSearchCV`):** **James Bergstra und Yoshua Bengio** zeigten, warum eine zufällige Stichprobe aus Wertebereichen dem festen Gitter meist deutlich überlegen ist [@bergstra2012randomsearch]: Häufig bestimmt ein einziger Hyperparameter (etwa die Lernrate $\eta$) den Großteil der Leistung, während ein zweiter kaum Einfluß hat. Ein 5 × 5-Gitter mit 25 Läufen prüft trotz 25 Versuchen nur **5 verschiedene Lernraten**, während `RandomizedSearchCV` mit denselben 25 Versuchen **25 verschiedene Lernraten** abdeckt. *(Aufwendigere Projekte nutzen ergänzend **Bayes'sche Optimierung** wie `Optuna` [@akiba2019optuna], die neue Kandidaten gezielt dort vorschlägt, wo bisherige Läufe erfolgreich waren.)*

:::slides-only{minutes="2.5" subtitle="Hyperparameter-Optimierung"}
### Hyperparameter-Suche: Warum Random Search das feste Gitter schlägt
<div class="ml-cols">
<div class="ml-card">
<strong>1. Festes Gitter (<code>GridSearchCV</code>)</strong>
<ul>
<li>Prüft jede Kombination fester Stufen (z. B. 5 × 5 × 5 = 125 Modelle × 5 Folds = 625 Trainingsläufe).</li>
<li><strong>Nachteil:</strong> Verwendet viel Rechenzeit auf unwichtige Nebenparameter und testet den wichtigsten Parameter nur auf wenigen Stufen.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Zufallssuche (<code>RandomizedSearchCV</code>) [@bergstra2012randomsearch]</strong>
<ul>
<li>Zieht eine vorgegebene Zahl von Kandidaten (z. B. 25 Kombinationen) zufällig aus Wertebereichen.</li>
<li><strong>Vorteil:</strong> Prüft in 25 Läufen <strong>25 verschiedene Werte</strong> des wichtigsten Parameters statt nur 5 und findet gute Einstellungen deutlich effizienter.</li>
</ul>
</div>
</div>

> **Praxisregel:** Starten Sie mit bewährten Standardwerten, optimieren Sie bei Bedarf mit **`RandomizedSearchCV(..., cv=5)`** auf `X_train` (oder `Optuna` [@akiba2019optuna]) und prüfen Sie erst das fertige `best_estimator_`-Modell einmalig auf `X_test`.
<!-- notes -->
Anschauliches Bild nach Bergstra & Bengio (2012): Auf einem 3×3-Gitter testen 9 Punkte nur 3 verschiedene Werte auf der horizontalen Achse; 9 zufällig verteilte Punkte testen dagegen 9 verschiedene horizontale Werte bei exakt gleichem Rechenaufwand.
:::

### Data Leakage: Die drei häufigsten Datenlecks und warum man `Pipeline` statt Handarbeit nutzt

Unter **Data Leakage (*Datenleck*)** versteht man jedes unbeabsichtigte Einfließen von Informationen in das Training, die zum realen Vorhersagezeitpunkt noch gar nicht verfügbar sind [@kaufman2012leakage; @kapoor2023leakage]. Besonders tückisch ist dabei: **Data Leakage erzeugt keine Fehlermeldung im Code, sondern künstlich überhöhte Genauigkeitswerte auf Trainings- und Testdaten.** Drei Hauptformen treten regelmäßig auf:

1. **Vorverarbeitungs-Leck (*Preprocessing Leakage*):** Mittelwert und Streuung (`StandardScaler`), Lücken-Ersatzwerte (`SimpleImputer`), Merkmalsauswahl oder künstliche Minderheits-Beispiele (`SMOTE`) werden **auf der gesamten Tabelle `X` vor `train_test_split` berechnet**. Dadurch fließen Verteilung und Ausreißer von `X_test` in das Training ein [@james2023islp; @kapoor2023leakage].
   - *Warum genügt es nicht, `X_train` einmal von Hand zu skalieren, statt eine `Pipeline` zu bauen?* Auf einem einzelnen Train/Test-Split funktioniert `scaler.fit_transform(X_train)` gefolgt von `scaler.transform(X_test)` tatsächlich fehlerfrei. Sobald Sie aber **5-Fold Cross-Validation** (`cross_val_score` oder `RandomizedSearchCV`) aufrufen, teilt Python `X_train` intern fünfmal neu in je vier Trainingsfalten und eine Validierungsfalte auf! Haben Sie ganz `X_train` vorher von Hand skaliert, steckt die jeweilige Validierungsfalte bereits im Mittelwert der Trainingsfalten. Nur eine **`scikit-learn`-`Pipeline`** führt `fit` automatisch **getrennt innerhalb jeder einzelnen Falte** nur auf den vier aktiven Trainingsfalten aus (vgl. [Anhang A](/anhang-a-python-marimo/))!
2. **Zielvariablen-Leck aus der Zukunft (*Target Leakage*):** Eine Spalte enthält Informationen, die erst *während* oder *nach* dem vorherzusagenden Ereignis entstehen [@kaufman2012leakage]. In unserem Bank-Direktmarketing-Datensatz ist das die Spalte **`duration`** (Dauer des geführten Telefonats in Sekunden [@moro2014bank]): Bevor das Callcenter entscheidet, wen es anruft, steht die Gesprächsdauer noch gar nicht fest; lange Telefonate spiegeln bereits das Verkaufsgespräch wider.
3. **Zeitliches, Gruppen- oder Duplikat-Leck (*Temporal / Group / Duplicate Leakage*):** Doppelte Zeilen oder mehrere Messungen derselben Person landen gleichzeitig in `X_train` und `X_test`, oder zukünftige Marktdaten (etwa das Zinsniveau von 2010) stehen durch einen Zufalls-Split schon beim Training für das Jahr 2008 bereit.

:::slides-only{minutes="3" subtitle="Typische Fehlerquelle in Phase 2"}
### Data Leakage: Drei häufige Datenlecks
<div class="ml-cols-compact">
<div class="ml-card">
<strong>1. Vorverarbeitungs-Leck (Preprocessing)</strong>
<p><code>StandardScaler</code>, Imputation oder Spaltenauswahl auf dem <strong>gesamten Datensatz vor dem Split</strong> (oder vor der Kreuzvalidierung) berechnet [@kapoor2023leakage].</p>
<strong style="display:block;margin-top:0.45rem;">2. Zukunftsspalten (Target Leakage) [@kaufman2012leakage]</strong>
<p>Merkmal entsteht erst <em>nach</em> der Entscheidung (z. B. Gesprächsdauer <code>duration</code> beim Telefonmarketing oder Therapie-Code vor Diagnose).</p>
</div>
<div class="ml-card">
<strong>3. Zeit-, Gruppen- &amp; Duplikat-Leck</strong>
<ul>
<li><strong>Duplikate / gleiche Person</strong> gleichzeitig in <code>X_train</code> &amp; <code>X_test</code> → Modell erkennt Personen statt allgemeiner Muster.</li>
<li><strong>Zufalls-Split auf Zeitreihen:</strong> Zukunftsdaten fließen in das Training vergangener Zeiträume ein.</li>
</ul>
<strong style="display:block;margin-top:0.45rem;color:#e0a952;">Typisches Warnsignal</strong>
<p>Unerwartet hohe Kennzahlen (ROC-AUC &gt; 0,95) oder eine einzelne auffällig dominante Spalte in der Feature Importance.</p>
</div>
</div>

> **Merksatz:** Data Leakage löst keine Fehlermeldung aus, sondern führt auf Trainings- und Testdaten zu scheinbar sehr hohen Kennzahlen, die im realen Einsatz sofort einbrechen.
<!-- notes -->
Praktische Prüfregel gegen Target Leakage für jede einzelne Tabellenspalte: „Liegt genau dieser Zahlenwert in der Datenbank bereits vor, BEVOR das Modell im Alltag seine Entscheidung treffen muß?“ Wenn nein, muß die Spalte vor dem Training entfernt werden.
:::

Der folgende Python-Ausschnitt zeigt das saubere Standardmuster mit durchgehender Benennung `X_train`, `X_test`, `y_train`, `y_test`, bei dem `make_pipeline` Imputation und Skalierung in jedem Faltendurchlauf frisch auf den jeweiligen Trainingsfalten lernt:

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# 1. ZUERST unabhängige Testmenge abspalten; 2. Vorverarbeitung IN die Pipeline kapseln
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                     RandomForestClassifier(n_estimators=200, random_state=42))
params = {"randomforestclassifier__max_depth": [4, 6, 8, 12, None],
          "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10]}

# 3. Random Search mit 5-Fold CV NUR auf X_train; erst danach einmalig X_test auswerten
cv5 = StratifiedKFold(5, shuffle=True, random_state=42)
search = RandomizedSearchCV(pipe, params, n_iter=8, cv=cv5, scoring="roc_auc", random_state=42).fit(X_train, y_train)
print("CV-AUC:", round(search.best_score_, 3), "| Test-AUC:", round(roc_auc_score(y_test, search.predict_proba(X_test)[:, 1]), 3))
```

Damit werden Median und Skalierung in allen $8 \times 5 = 40$ Faltendurchläufen isoliert innerhalb der jeweiligen Trainingsfalten berechnet, während `X_test` erst in der letzten Zeile ein einziges Mal ausgewertet wird.

:::slides-only{minutes="3" subtitle="Gegenmaßnahmen in Python"}
### Lecksichere Architektur: Warum `Pipeline` statt Handarbeit?
<div class="ml-cols">
<div class="ml-card">
<strong>Vier Regeln gegen Data Leakage</strong>
<ol>
<li><strong>Zeitpunkt-Prüfung:</strong> Steht jede Spalte <em>vor</em> der Vorhersage fest? (Sonst entfernen!)</li>
<li><strong>Erst teilen:</strong> <code>train_test_split</code> in <code>X_train</code> und <code>X_test</code> steht am Anfang.</li>
<li><strong>Warum <code>Pipeline</code>?</strong> Bei 5-Fold CV wird <code>X_train</code> intern 5× geteilt: Nur <code>Pipeline</code> skaliert jede Trainingsfalte isoliert!</li>
<li><strong>Endprüfung:</strong> <code>X_test</code> erst am Schluß einmalig auswerten.</li>
</ol>
</div>
<div class="ml-card">
<strong>Standardmuster in <code>scikit-learn</code></strong>

```python
# 1. Testmenge zuerst abspalten
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42)
# 2. Pipeline + 5-Fold CV nur auf X_train
pipe = make_pipeline(
    SimpleImputer(), StandardScaler(), clf)
search = RandomizedSearchCV(
    pipe, params, n_iter=10, cv=5, scoring="roc_auc"
).fit(X_train, y_train)
# 3. Einmalige Endprüfung auf X_test
p_test = search.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, p_test)
```

</div>
</div>

> **Merksatz:** Kapseln Sie jede Datentransformation in `make_pipeline(...)`, damit Skalierung und Imputation auch innerhalb jeder Kreuzvalidierungs-Falte strikt getrennt bleiben.
<!-- notes -->
Den häufigen Denkfehler von Hand-Skalierung kurz betonen: Wer `X_train_scaled = scaler.fit_transform(X_train)` schreibt und danach `cross_val_score(clf, X_train_scaled, y_train, cv=5)` aufruft, hat bereits alle 5 Validierungsfalten in den Mittelwert einfließen lassen! In der Pipeline rechts passiert das nicht.
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung II: Konfusionsmatrix, Fehlerkosten & Kurven
## Fehlerarten trennen und Entscheidungen über den Schwellenwert steuern
:::

### Konfusionsmatrix und die vier Grundmetriken der Klassifikation

Warum reicht eine einzelne Zahl wie 76,0 % Accuracy in der Notaufnahme oder 90,2 % Accuracy im Direktmarketing für eine fundierte Beurteilung nicht aus? Weil sie **zwei grundverschiedene Fehlerarten** ohne Unterscheidung zusammenzählt.

Stellt man Vorhersage (0 oder 1) und tatsächliche Klasse (0 oder 1) in einer Vierfeldertafel gegenüber, erhält man die **Konfusionsmatrix (*Confusion Matrix*)**. Eine anschauliche Gegenüberstellung der vier Felder stammt von **Paul D. Ellis** [@ellis2010effectsize] am Beispiel einer Schwangerschaftsuntersuchung (Abbildung 6):
- **True Positive (TP, richtig positiv):** Realität 1, Vorhersage 1 (tatsächlich positiver Fall wird korrekt erkannt).
- **True Negative (TN, richtig negativ):** Realität 0, Vorhersage 0 (tatsächlich negativer Fall wird korrekt abgewiesen).
- **False Positive (FP, falsch positiv / *Fehler 1. Art / Fehlalarm*):** Realität 0, Vorhersage 1 (Arzt sagt einem Mann: *„Sie sind schwanger!“*; gesunde Person erhält einen Zusatzcheck; vergeblicher Werbeanruf).
- **False Negative (FN, falsch negativ / *Fehler 2. Art / übersehener Fall*):** Realität 1, Vorhersage 0 (Ärztin sagt einer hochschwangeren Frau: *„Sie sind nicht schwanger!“*; stationärer Notfall wird nach Hause geschickt; unentdeckter Betrug).

:::slides-and-book{minutes="2.5" subtitle="Vierfeldertafel der Entscheidungen" title="False Positive (FP) vs. False Negative (FN)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/06-orig-schwangerschaft-konfusionsmatrix.jpeg" class="ml-book-tall" alt="Viergeteilte Illustration der Konfusionsmatrix am Beispiel einer Schwangerschaftsuntersuchung nach Paul D. Ellis: Links oben True Negative (Arzt sagt männlichem Patienten: You're not pregnant), rechts oben False Positive / Type 1 Error (Arzt sagt männlichem Patienten: You're pregnant), links unten False Negative / Type 2 Error (Ärztin sagt hochschwangerer Patientin: You're not pregnant), rechts unten True Positive (Ärztin sagt hochschwangerer Patientin: You're pregnant)" style="max-height:272px;width:auto;background:#ffffff;padding:4px;border-radius:6px;" />
<span class="ml-caption"><strong>Abbildung 6:</strong> Fehler 1. und 2. Art in der Vierfeldertafel, nach P. D. Ellis, <em>The Essential Guide to Effect Sizes</em> (Bildzitat nach § 51 UrhG) [@ellis2010effectsize].</span>
</div>
<div class="ml-card">
<strong>Die vier Ausgänge einer binären Klassifikation</strong>
<ul>
<li><strong>TP &amp; TN (blau umrandet):</strong> Korrekte Entscheidungen auf Klasse 1 und Klasse 0.</li>
<li><strong>False Positive (FP, Typ-I-Fehler):</strong> <em>Fehlalarm</em> (vorsorgliche Nachuntersuchung; vergeblicher Anruf).</li>
<li><strong>False Negative (FN, Typ-II-Fehler):</strong> <em>Übersehener Fall</em> (kranker Notfall wird heimgeschickt; unentdeckter Betrug).</li>
<li><strong>Grenze der Accuracy:</strong> (TP + TN) / Gesamt gewichtet 1 FP und 1 FN <strong>exakt gleich</strong>.</li>
</ul>
</div>
</div>

> **Leitfrage vor jeder Bewertung:** Welcher Fehler wiegt in Ihrer Anwendung schwerer: ein **Fehlalarm (FP)** oder ein **übersehener Fall (FN)**?
<!-- notes -->
Anhand dieser Darstellung prägt sich der Unterschied dauerhaft ein: Rechts oben der Fehlalarm (False Positive / Fehler 1. Art), links unten der übersehene echte Fall (False Negative / Fehler 2. Art).
:::

Aus TP, FP, FN und TN ergeben sich vier präzise Kennzahlen [@fawcett2006roc; @james2023islp]. Berechnen wir jede direkt an unserem **Klinik-Random-Forest aus Vorlesung 05** bei Standardschwelle 0,50 (1.324 Testpatienten: 535 tatsächlich stationär, 789 tatsächlich ambulant; Modell liefert $\text{TP} = 346$, $\text{FN} = 189$, $\text{FP} = 129$, $\text{TN} = 660$):

1. **Recall (*Trefferquote / Sensitivität / True Positive Rate, TPR*):** *„Welchen Anteil aller tatsächlich positiven Fälle ($\text{TP} + \text{FN}$) erkennt das Modell?“*
   $$\text{Recall (Sensitivität)} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{346}{346 + 189} = \frac{346}{535} = \mathbf{64{,}7\,\%}$$
   Zentral überall dort, wo **übersehene Fälle (FN) schwerwiegende Folgen haben** (Medizin, Sicherheit).
2. **Precision (*Präzision / Relevanz / Positive Predictive Value, PPV*):** *„Welcher Anteil aller positiven Alarme ($\text{TP} + \text{FP}$) ist tatsächlich positiv?“*
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{346}{346 + 129} = \frac{346}{475} = \mathbf{72{,}8\,\%}$$
   Zentral überall dort, wo **Fehlalarme (FP) teuer oder unerwünscht sind** (Spam-Filter, Kontosperrung).
3. **Spezifität (*Specificity / True Negative Rate, TNR*):** *„Welchen Anteil aller tatsächlich negativen Fälle ($\text{TN} + \text{FP}$) erkennt das Modell korrekt als negativ?“*
   $$\text{Spezifität} = \frac{\text{TN}}{\text{TN} + \text{FP}} = \frac{660}{660 + 129} = \frac{660}{789} = \mathbf{83{,}7\,\%}$$
   Ihr Gegenstück $1 - \text{Spezifität}$ ist die **Falsch-Positiv-Rate ($\text{FPR} = \text{FP}/(\text{TN}+\text{FP}) = 16{,}3\,\%$)**.
4. **F1-Score (*Ausgewogener Kompromiß aus Precision und Recall*):** Das harmonische Mittel aus beiden Größen wird nur dann hoch, wenn *sowohl* Recall *als auch* Precision solide Werte erreichen:
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = 2 \cdot \frac{0{,}728 \cdot 0{,}647}{0{,}728 + 0{,}647} = \mathbf{0{,}685}$$

*(Hinweis für `scikit-learn`: Über `tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()` entpacken Sie die vier Felder immer in dieser festen Reihenfolge.)*

:::slides-only{minutes="3" subtitle="Die vier Klassifikations-Kennzahlen"}
### Precision, Recall, Spezifität & F1-Score am Notaufnahme-Beispiel
<div class="ml-cols">
<div class="ml-card">
<strong>1. Recall (Sensitivität): Positive Fälle finden</strong>
<ul>
<li>Recall = TP / (TP + FN) = 346 / 535 = <strong>64,7 %</strong>.</li>
<li>Fragt: <em>„Wie viel Prozent aller tatsächlich Kranken werden erkannt?“</em> (Wichtig bei Triage, Screening, Betrug).</li>
</ul>
<strong style="display:block;margin-top:0.45rem;">2. Precision: Fehlalarme begrenzen</strong>
<ul>
<li>Precision = TP / (TP + FP) = 346 / 475 = <strong>72,8 %</strong>.</li>
<li>Fragt: <em>„Wenn das Modell Alarm gibt, wie oft stimmt er?“</em> (Wichtig bei Spam-Filter, Kontosperrung).</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Spezifität: Negative Fälle korrekt erkennen</strong>
<ul>
<li>Spezifität = TN / (TN + FP) = 660 / 789 = <strong>83,7 %</strong>.</li>
<li>Ergänzung: Falsch-Positiv-Rate FPR = 1 − Spezifität = 16,3 %.</li>
</ul>
<strong style="display:block;margin-top:0.45rem;">4. F1-Score: Ausgewogener Kompromiß</strong>
<ul>
<li>Harmonisches Mittel 2 · (Prec · Rec) / (Prec + Rec) = <strong>0,685</strong>.</li>
<li>Erreicht nur dann hohe Werte, wenn <strong>Precision und Recall zugleich</strong> hoch sind.</li>
</ul>
</div>
</div>

> **Eselsbrücke:** **Recall** teilt durch alle *tatsächlich Positiven* (Schutz vor Übersehen FN); **Precision** teilt durch alle *positiven Vorhersagen* (Schutz vor Fehlalarm FP).
<!-- notes -->
Beide Brüche haben denselben Zähler TP = 346: Beim Recall steht unten die Gesamtzahl aller 535 tatsächlich stationären Patienten, bei der Precision steht unten die Zahl aller 475 vom Modell eingewiesenen Patienten.
:::

### Wie senkt man den Schwellenwert konkret? Das Klinik-Problem aus VL 05 lösen

Wie verändern wir nun konkret den Entscheidungsschwellenwert eines bereits trainierten Modells, um die 189 übersehenen Notfälle aus [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) deutlich zu senken?
- Der Standardbefehl `rf.predict(X_test)` nutzt intern fest die Grenze 0,50 (Gleichstände bei exakt 0,50 ordnet `scikit-learn` Klasse 0 zu).
- Statt dessen lesen wir über **`probs = rf.predict_proba(X_test)[:, 1]`** die geschätzten Wahrscheinlichkeiten für Klasse 1 (`stationär`) aus und vergleichen sie mit unserer selbst gewählten Schwelle $\tau$ (*Tau*, damit $t$ im gesamten Kurs eindeutig für den Zeit- bzw. Sequenzschritt reserviert bleibt), in Python in einer einzigen Zeile:
  `y_pred_30 = (rf.predict_proba(X_test)[:, 1] >= 0.30).astype(int)`

Welches $\tau^*$ ist optimal, wenn ein Fehlalarm die Kosten $C_{\text{FP}}$ und ein übersehener Fall die Kosten $C_{\text{FN}}$ verursacht? Für gut kalibrierte Wahrscheinlichkeiten liefert die Entscheidungstheorie den kostenoptimalen Schwellenwert [@fawcett2006roc]:
$$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
Sind beide Fehler gleich teuer ($C_{\text{FP}} = C_{\text{FN}}$), folgt $\tau^* = 0{,}50$. Wiegt ein übersehener stationärer Notfall jedoch z. B. viermal schwerer als eine vorsorgliche Nachuntersuchung ($C_{\text{FN}} = 4 \cdot C_{\text{FP}}$), sinkt die Schwelle auf 0,20 bis **0,30**. Abbildung 7 zeigt auf unseren 1.324 Klinik-Testpatienten: Durch Absenken auf **$\tau = 0{,}30$** steigt der **Recall von 64,7 % auf 82,6 %**, und die übersehenen Notfälle **halbieren sich von 189 auf 93** (während die Precision von 72,8 % auf 55,7 % nachgibt):

:::book-only
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/06-krankenhaus-konfusionsmatrix-schwelle.png" alt="Zweigeteilte Grafik auf den 1.324 Klinik-Testpatienten: Links die 2x2-Konfusionsmatrix des Random Forest bei Standardschwelle 0,50 mit TN = 660, FP = 129, rot hervorgehobenem FN = 189 übersehenen Notfällen (35,3 % verpaßt) und TP = 346 (Recall 64,7 %); rechts die Schwellenwert-Kurven von τ = 0,10 bis 0,85, auf denen das Absenken der Schwelle von 0,50 auf die Klinik-Schwelle τ = 0,30 den Recall von 64,7 % auf 82,6 % anhebt und die übersehenen Notfälle von 189 auf 93 halbiert, während Precision und Gesamt-Accuracy nachgeben" />
<span class="ml-caption"><strong>Abbildung 7:</strong> Links die Konfusionsmatrix bei <code>rf.predict(X_test)</code> (τ = 0,50); rechts die Steuerung über <code>(rf.predict_proba(X_test)[:, 1] &gt;= τ)</code>: Bei τ = 0,30 steigt der Recall auf 82,6 % [@sadikin2020ehr; @fawcett2006roc].</span>
</div>
:::

:::slides-only{minutes="3" subtitle="Lösung des Klinik-Problems aus VL 05 (189 → 93 Übersehene)"}
### Schwellenwert mit `predict_proba` senken
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/06-krankenhaus-konfusionsmatrix-schwelle.png" alt="Links Konfusionsmatrix bei Schwelle 0,50 mit 189 übersehenen Notfällen, rechts Schwellenkurve mit Halbierung auf 93 übersehene Notfälle bei τ = 0,30" style="max-height:256px;width:auto;border-radius:6px;" />
</div>
<div class="ml-card" style="padding:0.42rem 0.78rem;">
<strong>Steuerung ohne Nachtrainieren [@sadikin2020ehr; @fawcett2006roc]:</strong> <code>y_pred = (rf.predict_proba(X_test)[:, 1] &gt;= 0.30).astype(int)</code> · Kostenformel τ* = C<sub>FP</sub> / (C<sub>FP</sub> + C<sub>FN</sub>): bei FN ≈ 2,3–4× FP folgt <strong>τ ≈ 0,20–0,30</strong> → Übersehene Notfälle <strong>189 → 93</strong> (Recall 64,7 % → 82,6 %).
</div>
</div>

> Mit `predict_proba(X_test)[:, 1] >= τ` erhöhen wir den Recall gezielt auf Kosten zusätzlicher Fehlalarme.
<!-- notes -->
Betonen: Das Modell selbst wird NICHT neu trainiert! Wir fragen mit predict_proba lediglich seine geschätzte Einweisungswahrscheinlichkeit ab und stufen ab 30 % statt erst ab 50 % vorsorglich zur ärztlichen Abklärung ein.
:::

### ROC-Kurve vs. Precision-Recall-Kurve: Wie liest man beide Diagramme?

Um zwei Modelle unabhängig von einer einzelnen Schwelle über **alle möglichen Schwellenwerte $\tau$ zwischen 0 und 1** zu vergleichen, verschiebt der Computer $\tau$ schrittweise von 1,00 bis 0,00 und zeichnet für jedes $\tau$ einen Punkt in ein Diagramm (Abbildung 8):

1. **Links: Die ROC-Kurve (*Receiver Operating Characteristic*, Fläche darunter: ROC-AUC [@fawcett2006roc]):**
   - **Y-Achse:** **Recall ($\text{TPR} = \text{TP} / (\text{TP} + \text{FN})$)**, also *wie viel Prozent aller tatsächlichen Käufer* erkannt werden.
   - **X-Achse:** **Falsch-Positiv-Rate ($\text{FPR} = \text{FP} / (\text{FP} + \text{TN})$)**, also *wie viel Prozent aller Nicht-Käufer* fälschlich angerufen werden. Je weiter die Kurve links oben über der gestrichelten Zufallsdiagonalen (0,500) wölbt, desto besser sortiert das Modell (1,000 = ideal).
   - **Warum wirkt die ROC-Kurve bei seltenen Zielklassen zu optimistisch?** Auf unserem Bank-Datensatz gibt es 10.965 Nicht-Käufer (88,7 % Negative). Ruft das Modell bei $\tau = 0{,}10$ neben 940 Käufern auch **1.754 Nicht-Käufer vergeblich an (FP)**, teilt die ROC-X-Achse diese 1.754 Fehlalarme durch alle 10.965 Nicht-Käufer: $\text{FPR} = 1.754 / 10.965 = \mathbf{16{,}0\,\%}$. Wegen des großen Nenners aus Nicht-Käufern bleibt der Punkt weit links, und ROC-AUC = 0,812 sieht sehr hoch aus [@saito2015pr].
2. **Rechts: Die Precision-Recall-Kurve (PR-AUC / *Average Precision* [@saito2015pr]):**
   - **X-Achse:** **Recall** (67,5 % gefundene Käufer bei $\tau = 0{,}10$).
   - **Y-Achse:** **Precision ($\text{TP} / (\text{TP} + \text{FP})$)**, also *wie viel Prozent der getätigten Anrufe tatsächlich zu einem Abschluß führen*. Hier kommen die tausenden korrekt ignorierten Nicht-Käufer (TN) gar nicht vor! Sofort sieht man am exakt selben Punkt $\tau = 0{,}10$, daß unter den 940 + 1.754 = 2.694 Anrufen nur **34,9 % Treffer** sind (PR-AUC = 0,488 gegenüber der Zufalls-Grundquote von 11,3 %):

:::book-only
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/06-roc-vs-pr-kurve.png" alt="Gegenüberstellung zweier Kurven desselben sauberen Bank-Marketing-Modells auf 12.357 Testkunden: Links die ROC-Kurve mit scheinbar hohem ROC-AUC = 0,812, auf der bei Schwelle τ = 0,10 die Falsch-Positiv-Rate mit 16,0 % klein wirkt, obwohl dahinter 1.754 Fehlalarme stecken; rechts die Precision-Recall-Kurve mit PR-AUC = 0,488 gegenüber der Zufalls-Grundquote von 11,3 %, die am selben Punkt τ = 0,10 direkt zeigt, daß bei 67,5 % Recall die Precision auf 34,9 % sinkt" />
<span class="ml-caption"><strong>Abbildung 8:</strong> Jeder Kurvenpunkt entspricht einem Schwellenwert τ: Links teilt die <strong>ROC-X-Achse</strong> die 1.754 Fehlalarme durch alle 10.965 Nicht-Käufer (16,0 % wirkt klein); rechts teilt die <strong>PR-Y-Achse</strong> die 940 Treffer direkt durch alle 2.694 Anrufe (34,9 % echte Trefferdichte) [@fawcett2006roc; @saito2015pr].</span>
</div>
:::

:::slides-only{minutes="2" subtitle="Modellvergleich über alle Schwellenwerte (1/2)"}
### Die ROC-Kurve: Aufbau & warum sie bei seltenen Klassen täuscht
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/06-roc-kurve-einzeln.png" alt="ROC-Kurve des Bank-Marketing-Modells mit ROC-AUC = 0,812 und Markierung bei τ = 0,10 (Recall 67,5 %, FPR 16,0 % entspricht 1.754 Fehlalarmen)" style="max-height:248px;width:auto;border-radius:6px;" />
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wie liest man die ROC-Kurve [@fawcett2006roc]?</strong>
<ol>
<li><strong>Entstehung:</strong> Man verschiebt die Schwelle τ von 1,00 bis 0,00; jedes τ ergibt einen Kurvenpunkt.</li>
<li><strong>Achsen &amp; Fläche (ROC-AUC):</strong> <strong>Y = Recall</strong> (% erkannter Käufer) gegen <strong>X = Falsch-Positiv-Rate</strong> FP / (FP + TN) (0,50 = Zufall, 1,00 = ideal).</li>
<li><strong>Schwäche bei seltenen Klassen (τ = 0,10) [@saito2015pr]:</strong> 1.754 Fehlalarme geteilt durch <strong>alle 10.965 Nicht-Käufer</strong> ergibt nur 16,0 %; die vielen TN lassen ROC-AUC = 0,812 sehr hoch wirken!</li>
</ol>
</div>
</div>
</div>

> **Merksatz zur ROC-Kurve:** Bei ausgewogenen Klassen (~50:50) ist **ROC-AUC** ein gutes Gesamtmaß; bei einem großen Überschuß an Negativen (TN) verdeckt die X-Achse jedoch tausende Fehlalarme.
<!-- notes -->
Schritt für Schritt am gelben Punkt τ = 0,10 zeigen: Das Modell ruft 1.754 Menschen vergeblich an (FP). Weil im Nenner der ROC-X-Achse aber alle 10.965 Nicht-Käufer der Datenbank stehen (1.754 / 10.965 = 16,0 %), bleibt der Punkt weit links und die Kurve sieht scheinbar hervorragend aus.
:::

:::slides-only{minutes="2" subtitle="Modellvergleich über alle Schwellenwerte (2/2)"}
### Die Precision-Recall-Kurve: Reale Trefferquote bei seltenen Klassen
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/06-pr-kurve-einzeln.png" alt="Precision-Recall-Kurve desselben Bank-Marketing-Modells mit PR-AUC = 0,488 gegenüber 11,3 % Zufalls-Grundquote und Markierung bei τ = 0,10 (Recall 67,5 %, Precision 34,9 % aus 940 Treffern bei 2.694 Anrufen)" style="max-height:248px;width:auto;border-radius:6px;" />
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Was macht die PR-Kurve anders [@saito2015pr]?</strong>
<ol>
<li><strong>Andere Y-Achse:</strong> Zeigt über alle Schwellen τ den <strong>Recall (X)</strong> direkt gegen die <strong>Precision (Y)</strong> TP / (TP + FP).</li>
<li><strong>Kein TN-Polster:</strong> Die 9.211 gar nicht erst angerufenen Nicht-Käufer (TN) fallen aus der Formel weg (Zufallslinie = <strong>Grundquote 11,3 %</strong>).</li>
<li><strong>Gleicher Punkt τ = 0,10 direkt gelesen:</strong> Unter 940 + 1.754 = 2.694 Anrufen sind nur <strong>34,9 % Abschlüsse</strong> (fast zwei Drittel Fehlalarme, PR-AUC = 0,488).</li>
</ol>
</div>
</div>
</div>

> **Leseregel nach Saito & Rehmsmeier [@saito2015pr]:** Sobald die gesuchte Zielklasse selten ist (< 15–20 %), nutzen Sie die **Precision-Recall-Kurve (PR-AUC)**, weil sie direkt zeigt, wie viele Alarme echte Treffer sind!
<!-- notes -->
Der direkte Vergleich mit der vorherigen Folie bringt den Aha-Moment: Es ist exakt dasselbe Modell und exakt derselbe gelbe Punkt τ = 0,10! Aber hier fragt die Y-Achse aus Sicht des Callcenters: „Wie viel Prozent unserer 2.694 Anrufe führen tatsächlich zum Abschluß?“ Antwort: 34,9 %.
:::

Und wie geht man vor, wenn für Fehlalarme und echte Treffer **konkrete Euro-Beträge** vorliegen? Dann braucht man keinen abstrakten Kompromiß wie den F1-Score zu schätzen, sondern rechnet für jeden Kandidaten-Schwellenwert $\tau$ (z. B. in 0,01-Schritten auf Validierungsdaten) aus den Feldern $\text{TP}(\tau)$ und $\text{FP}(\tau)$ direkt den wirtschaftlichen Gesamtwert aus:
$$\text{Gesamtgewinn}(\tau) = \text{TP}(\tau) \cdot \text{Netto-Ertrag je Treffer} - \text{FP}(\tau) \cdot \text{Kosten je Fehlalarm}$$
*(bzw. minimiert die Gesamtkosten $\text{FN}(\tau) \cdot C_{\text{FN}} + \text{FP}(\tau) \cdot C_{\text{FP}}$)* und wählt genau dasjenige $\tau^*$, bei dem der Euro-Gewinn am höchsten bzw. der Gesamtschaden am kleinsten ist!

:::slides-only{minutes="3" subtitle="Orientierung für Projekte"}
### Metrik-Wegweiser & Optimierung mit Euro-Beträgen

| Projektsituation | Ungeeignet | Richtige Vorgehensweise |
|---|---|---|
| **Ausgewogene Klassen (~50:50)** | Nur Train-Acc | **Test-Accuracy** &amp; **ROC-AUC** [@fawcett2006roc] |
| **Seltene Zielklasse (< 15&nbsp;%)** | Accuracy / nur ROC-AUC | **PR-AUC** (*Average Precision*) &amp; **F1-Score** [@saito2015pr] |
| **Übersehen (FN) kritisch** *(Triage)* | Schwelle 0,50 | **Mindest-Recall** vorgeben → Schwelle τ via `predict_proba` senken |
| **Fehlalarm (FP) kritisch** *(Spam)* | Nur Recall | **Hohe Precision** erzwingen → Schwelle τ anheben |
| **Fehlerkosten &amp; Nutzen bezifferbar** *(z. B. Kampagne, Kredit)* | Abstrakte Maße | Für jedes τ: **Gewinn(τ) = TP(τ)·Netto-Ertrag − FP(τ)·FP-Kosten** berechnen &amp; Maximum τ* wählen! |

> **Merksatz:** Wählen Sie das beste Wahrscheinlichkeitsmodell über **ROC-AUC bzw. PR-AUC** und bestimmen Sie danach den **Schwellenwert $\tau^*$** über Ihre fachliche Kosten- oder Gewinnformel.
<!-- notes -->
Auf die unterste Zeile besonders hinweisen: Sobald die Fachabteilung sagen kann, was ein Fehlalarm (FP) kostet und was ein Treffer (TP) bringt, übersetzt diese einfache Summenformel jede Konfusionsmatrix direkt in Euro, genau wie wir es gleich in der Direktmarketing-Case-Study tun!
:::

### Machine Learning auf unbalancierten Daten: Resampling vs. Kalibrierung & Kosten-Schwelle $\tau^*$

Sobald eine Zielklasse selten vorkommt (z. B. 11,3 % Festgeldabschlüsse, 1 % Kreditkartenbetrug oder 0,5 % Maschinenausfälle), begegnen Ihnen in älteren Tutorials drei Reflexe, um die Trainingsdaten künstlich auf 50 : 50 auszubalancieren:
1. **Klassengewichtung im Verlust (`class_weight="balanced"` in `scikit-learn`, `scale_pos_weight = N_neg / N_pos` in `XGBoost` [@chen2016xgboost] / `LightGBM`):** Jeder Fehler auf einem seltenen positiven Fall erhält im Training automatisch ein höheres Gewicht.
2. **Oversampling / SMOTE (*Synthetic Minority Over-sampling Technique*, Chawla et al. [@chawla2002smote]) & Undersampling:** Die Minderheitsklasse wird dupliziert bzw. durch synthetische Zwischenpunkte zwischen Nachbarn aufgefüllt, oder die Mehrheitsklasse wird zufällig ausgedünnt. **Eiserne Anti-Leakage-Regel:** Wenn Sie überhaupt Resampling testen, darf es **ausschließlich innerhalb der Trainingsfalten einer Pipeline** (z. B. `imblearn.pipeline.Pipeline`) laufen, **niemals** vor `train_test_split` oder vor Cross-Validation, da sonst nahe Kopien derselben Fälle zugleich in Training und Test auftauchen!
3. **Der entscheidende Befund aus der Forschung (van den Goorbergh et al., *JAMIA* [@vandengoorbergh2022imbalance]):** Eine umfassende Simulations- und Praxisstudie zeigt, daß künstliches Ausbalancieren (Oversampling, Undersampling, SMOTE oder `class_weight="balanced"`) die reine Trennschärfe (ROC-AUC) moderner Modelle **kaum verbessert**, aber systematisch die **Wahrscheinlichkeitskalibrierung zerstört**!

Ein direkter Test auf unserem eigenen Bank-Marketing-Datensatz (12.357 Testkunden, wahre Abschlußquote **11,3 %**) belegt genau diesen Effekt:
- **`HistGradientBoosting` auf Originalverteilung:** ROC-AUC = 0,812, PR-AUC = 0,488, Kalibrierungsfehler (*Brier Score* [@brier1950verification]) **0,075**, mittlere vorhergesagte Abschlußwahrscheinlichkeit **11,2 %** (fast exakt die reale Grundquote!).
- **`HistGradientBoosting` mit `class_weight="balanced"`:** ROC-AUC = 0,814, PR-AUC = 0,490 (praktisch unverändert), aber der Brier Score **verdoppelt sich auf 0,152** und die mittlere geschätzte Wahrscheinlichkeit schießt künstlich auf **37,7 %** hoch! Bei `LogisticRegression` bleibt der ROC-AUC exakt gleich (0,803), PR-AUC fällt leicht (0,468 → 0,462), während die mittlere Schätzung auf **39,1 %** verzerrt wird.

Damit wird unsere Kostenformel $\tau^* = C_{\text{FP}} / (C_{\text{FP}} + C_{\text{FN}})$ auf unkalibrierten, künstlich balancierten Modellen sofort unbrauchbar! **Die bewährte Reihenfolge für unbalancierte Daten lautet deshalb:** Trainieren Sie das Modell zuerst auf den **unveränderten realen Klassenanteilen**, bewerten Sie die Trennqualität über **PR-AUC** und steuern Sie die Entscheidung über den **kostenoptimalen Schwellenwert $\tau^*$** (nur wenn ein Verfahren bei extremer Seltenheit $< 0{,}1\,\%$ sonst gar keine Struktur lernt, lohnt ein Test mit `class_weight` bzw. SMOTE **streng in der Pipeline**, gefolgt von einer **Rekalibrierung** per `CalibratedClassifierCV`).

:::slides-only{minutes="3" subtitle="Praxisfalle Klassen-Ungleichgewicht"}
### Unbalancierte Daten: Warum Schwellenwert $\tau^*$ meist SMOTE schlägt
<div class="ml-cols">
<div class="ml-card">
<strong>Verbreitete Trainings-Eingriffe &amp; Risiko</strong>
<ul>
<li><strong>Klassengewichte:</strong> <code>class_weight="balanced"</code> / <code>scale_pos_weight</code> gewichten seltene Fälle höher.</li>
<li><strong>SMOTE [@chawla2002smote] / Resampling:</strong> Synthetische Minderheitsfälle sind <strong>nur in der Trainings-Pipeline</strong> erlaubt (niemals vor Split/CV!).</li>
<li><strong>Befund (van den Goorbergh et al. [@vandengoorbergh2022imbalance]):</strong> Trennschärfe (AUC) steigt kaum, aber <strong>Wahrscheinlichkeiten werden stark verzerrt</strong>!</li>
</ul>
</div>
<div class="ml-card">
<strong>Messung auf unseren Bankdaten (wahr: 11,3 %)</strong>
<ul>
<li><strong>Original-HGB:</strong> PR-AUC = 0,488, mittlere Schätzung <strong>11,2 %</strong> (kalibriert; Brier = 0,075 [@brier1950verification]).</li>
<li><strong>Mit <code>class_weight="balanced"</code>:</strong> PR-AUC = 0,490, aber Schätzung springt auf <strong>37,7 %</strong> (Brier = 0,152)!</li>
<li><strong>Standardweg:</strong> Originaldaten behalten → per <strong>PR-AUC</strong> vergleichen → Entscheidung über <strong>τ*</strong> steuern.</li>
</ul>
</div>
</div>

> **Faustregel:** Künstliches Balancieren verzerrt Wahrscheinlichkeiten [@vandengoorbergh2022imbalance]; erst Originalverteilung + PR-AUC + Kosten-Schwelle $\tau^*$ nutzen!
<!-- notes -->
Ein häufiger Irrtum in der Praxis lautet: „Bei 10 % Minderheitsklasse muß man sofort SMOTE anwenden.“ Unser eigenes Experiment auf den 41.188 Bankanrufen bestätigt van den Goorbergh et al. (2022) direkt: PR-AUC bleibt praktisch identisch (0,488 vs. 0,490), aber die Wahrscheinlichkeiten werden um mehr als Faktor 3 aufgebläht (37,7 % statt 11,3 %), wodurch jede Euro-Kostenformel für τ* versagt!
:::

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung III: Satz von Bayes & Prävalenz-Falle
## Mengendiagramm, Corona-Schnelltest & natürliche Häufigkeiten
:::

### Satz von Bayes: Mengendiagramm, 3-Schritt-Rechenweg und Corona-Schnelltests

Betrachten wir nun die **Prävalenz-Falle (*Base-Rate Fallacy*)**, die **Thomas Bayes** [@bayes1763essay] mathematisch begründete und **David M. Eddy** [@eddy1982clinical] in der Medizin berühmt machte: In Eddys Untersuchung zur Brustkrebs-Diagnostik (1 % Grundquote / Prävalenz, rund 80 % Sensitivität und 90 % Spezifität; exakt 79,2 % Sensitivität und 90,4 % Spezifität → 7,7 %) lag die tatsächliche Erkrankungswahrscheinlichkeit bei einem positiven Befund nur bei **7,7 %**; dennoch schätzten **95 von 100 befragten Ärzten** sie auf rund **75 %**, weil sie $P(\text{Test}+ \mid \text{Krank})$ (Sensitivität) mit der umgekehrten Frage $P(\text{Krank} \mid \text{Test}+)$ verwechselten! Selbst bei unserem noch genaueren Eingangs-Beispiel (1 % Prävalenz, 99 % Sensitivität, 95 % Spezifität) beträgt die wahre Trefferquote nur **16,7 %**.

:::slides-only{minutes="2.5" subtitle="Grundproblem bedingter Wahrscheinlichkeiten"}
### Das Screening-Problem (nach Eddy): Zwei Richtungen nicht verwechseln
<div class="ml-cols">
<div class="ml-card">
<strong>Bekannte Testeigenschaften (Herstellerangaben)</strong>
<ul>
<li><strong>Grundquote (Prävalenz) Pr(Krank):</strong> Anteil tatsächlich Erkrankter in der Gruppe (z. B. 1 %).</li>
<li><strong>Sensitivität Pr(Test + | Krank):</strong> Anteil erkannter Fälle unter den Kranken (z. B. 99 %).</li>
<li><strong>Spezifität Pr(Test − | Gesund):</strong> Anteil korrekter Entwarnungen unter Gesunden (z. B. 95 % → 5 % Fehlalarmrate).</li>
</ul>
</div>
<div class="ml-card">
<strong>Gesuchte Größe im Alltag: Pr(Krank | Test +)</strong>
<ul>
<li><strong>Befund von Eddy [@eddy1982clinical]:</strong> Bei 1 % Prävalenz (exakt 79,2 % Sens. und 90,4 % Spez. → 7,7 %) schätzten <strong>95 von 100 Ärzten ~75 %</strong>; der wahre Wert betrug nur <strong>7,7 %</strong>.</li>
<li><strong>Auch bei 99 % / 95 % [@bayes1763essay]:</strong> Wahrer Wert nur <strong>16,7 %</strong> (5 von 6 Alarmen sind Fehlalarme).</li>
<li><strong>Ursache:</strong> Die 5 % Fehlalarme treffen auf die <strong>99-mal größere Gruppe der Gesunden</strong>!</li>
</ul>
</div>
</div>

> **Kernunterscheidung:** $P(\text{Test}+ \mid \text{Krank})$ (*Sensitivität*) und $P(\text{Krank} \mid \text{Test}+)$ (*Zuverlässigkeit eines positiven Befunds*) sind zwei grundverschiedene Wahrscheinlichkeiten!
<!-- notes -->
Genau diese Verwechslung der Bedingungsrichtung ist der Kern der Prävalenz-Falle: „Fast jeder Kranke hat einen positiven Test“ bedeutet bei seltenen Krankheiten eben NICHT „Fast jeder positive Test stammt von einem Kranken“!
:::

Warum das passiert und wie man $P(\text{Krank} \mid \text{Test}+)$ sowie die Fehlalarmquote $P(\text{Gesund} \mid \text{Test}+)$ Schritt für Schritt ausrechnet, zeigt Abbildung 9 links als **Mengendiagramm** und rechts als **zweipfadiges 3-Schritt-Flußdiagramm** am Beispiel eines **Corona-Antigen-Schnelltests** mit den Mindestkriterien des Paul-Ehrlich-Instituts und RKI (**80 % Sensitivität**, **97 % Spezifität**, also 3 % Fehlalarmrate unter Nicht-Infizierten [@pei2020antigentest]):

1. **Schritt 1 (Multiplizieren auf beiden Pfaden):** Im **Sommer bei niedriger Inzidenz (0,5 % Prävalenz**, $P(\text{Krank}) = 0{,}005$, $P(\text{Gesund}) = 0{,}995$) liefern die Kranken $0{,}005 \cdot 0{,}80 = 0{,}0040$ echte Treffer (0,40 % aller Menschen), die 99,5 % Gesunden dagegen $0{,}995 \cdot 0{,}03 = 0{,}02985$ Fehlalarme (2,99 % aller Menschen, rotes Feld im Mengendiagramm!).
2. **Schritt 2 (Addieren):** Zusammen erhalten $P(\text{Test}+) = 0{,}0040 + 0{,}02985 = 0{,}03385$ (3,39 %) aller Getesteten einen positiven Streifen (gestrichelter Rahmen im Mengendiagramm).
3. **Schritt 3 (Teilen durch $P(\text{Test}+)$):** Der Anteil tatsächlich Infizierter an allen positiven Schnelltests beträgt im Sommer nur $0{,}0040 / 0{,}03385 = \mathbf{11{,}8\,\%}$, während **88,2 %** ($0{,}02985 / 0{,}03385$) Fehlalarme sind (weshalb im Sommer zwingend ein PCR-Bestätigungstest folgte!).
- **Kontrast in einer Winterwelle oder bei klaren Symptomen (15 % Prävalenz, $P(\text{Krank}) = 0{,}15$):** Exakt derselbe Schnelltest liefert nun $0{,}15 \cdot 0{,}80 = 0{,}1200$ echte Treffer gegen nur $0{,}85 \cdot 0{,}03 = 0{,}0255$ Fehlalarme $\Rightarrow 0{,}1200 / 0{,}1455 = \mathbf{82{,}5\,\%}$ **echte Trefferquote** (nur 17,5 % Fehlalarme)!

:::slides-and-book{minutes="3.5" subtitle="Flächenbild & 3-Schritt-Flußdiagramm" title="Satz von Bayes im Mengendiagramm & 3-Schritt-Flußdiagramm (Corona-Schnelltest)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/06-bayes-mengendiagramm-rechenweg.drawio.svg" alt="Zweigeteiltes Schaubild zum Satz von Bayes: Links das Mengendiagramm aller untersuchten Menschen (100 %), darin links die kleine grüne Teilmenge Krank Pr(Krank) und darübergelegt der gestrichelte Rahmen aller positiven Tests Pr(Test +), der sich in das kleine dunkelgrüne Feld Echte Treffer (TP) und das viel größere rote Feld Fehlalarme bei Gesunden (FP) teilt; rechts das zweipfadige 3-Schritt-Flußdiagramm am Corona-Schnelltest (80 % Sensitivität, 97 % Spezifität, Sommer-Prävalenz 0,5 %): Vom linken Pfad Pr(Krank) = 0,005 und rechten Pfad Pr(Gesund) = 0,995 führt 1. Multiplizieren zu 0,0040 echten Treffern und 0,02985 Fehlalarmen, 2. Addieren bündelt beide zu Pr(Test +) = 0,03385, und 3. Teilen liefert unten nebeneinander Pr(Krank | Test +) = nur 11,8 % sowie Fehlalarm Pr(Gesund | Test +) = 88,2 % (darunter der Kontrast zur Winterwelle mit 15 % Prävalenz und 82,5 % Trefferquote)" />
<span class="ml-caption"><strong>Abbildung 9:</strong> Links macht das <strong>Mengendiagramm</strong> sichtbar, warum bei kleiner Grundquote Pr(Krank) das rote Fehlalarm-Feld innerhalb der gestrichelten Test-+-Box überwiegt; rechts berechnet das <strong>zweipfadige 3-Schritt-Flußdiagramm</strong> für denselben Corona-Schnelltest (80 % / 97 % [@pei2020antigentest]) im Sommer 11,8 % Trefferquote (88,2 % Fehlalarm) gegenüber 82,5 % in einer Winterwelle [@bayes1763essay].</span>
</div>

> **Praxiseinsicht am Corona-Schnelltest:** Die Zuverlässigkeit eines positiven Tests ist keine feste Gerätekonstante, sondern steigt und fällt drastisch mit der aktuellen **Grundhäufigkeit (Prävalenz)**!
<!-- notes -->
Diese Folie verbindet Mengendiagramm, 3-Schritt-Schema und die Corona-Werte (80 % / 97 %) in einem Gesamtbild. Links zeigen die Flächengrößen sofort, warum das rote FP-Rechteck dominiert. Rechts beweist der Vergleich Sommer (0,5 % -> 11,8 %) gegen Winter (15 % -> 82,5 %), warum derselbe Test im Sommer per PCR bestätigt werden mußte.
:::

Noch schneller gelingt dieselbe Rechnung ganz ohne Dezimalbrüche über **natürliche Häufigkeiten (*Natural Frequencies*)** an 1.000 Personen nach **Gerd Gigerenzer und Ulrich Hoffrage** [@gigerenzer1995frequencies] (Abbildung 10). Gleichzeitig zeigt Abbildung 10 rechts die praktische Lösung bei niedriger Grundquote. Schickt man die ~60 positiv Getesteten aus unserem 1-%-Screening (99 % Sensitivität / 95 % Spezifität) zu einem **bedingt unabhängigen zweiten Bestätigungstest**, starten diese Personen bereits mit **16,7 % neuer Grundquote**. Der zweite Test siebt 95 % der 50 Fehlalarme aus (nur noch ~2,5 Fehlalarme auf ~10 Kranke) und hebt die Trefferquote auf **79,8 %** (bzw. mit einem hochspezifischen PCR-Test auf über 98 %):

:::slides-and-book{minutes="3" subtitle="Natürliche Häufigkeiten & Zweittest" title="Der 1.000-Personen-Häufigkeitsbaum & Rettung durch den 2. Bestätigungstest"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/06-bayes-haeufigkeitsbaum.drawio.svg" alt="Häufigkeitsbaum für 1.000 untersuchte Personen bei 1 % Prävalenz: Links 10 tatsächlich Kranke, von denen bei 99 % Sensitivität rund 10 positiv erkannt werden (TP, genau 9,9); rechts 990 tatsächlich Gesunde, von denen bei 95 % Spezifität zwar rund 940 negativ bleiben (TN), aber 5 % gleich rund 50 Fehlalarme auslösen (FP, genau 49,5). Unten laufen beide zusammen zu rund 60 positiven Alarmen (10 Kranke + 50 Gesunde), woraus sich nur 16,7 % wahre Trefferquote ergibt; der grüne Kasten rechts zeigt, wie ein unabhängiger zweiter Bestätigungstest auf diesen 60 Personen 95 % der 50 Fehlalarme herausfiltert und die Trefferquote auf 79,8 % hebt" />
<span class="ml-caption"><strong>Abbildung 10:</strong> Dieselbe Bayes-Rechnung in natürlichen Häufigkeiten an 1.000 Personen (9,9 / 59,4 = 16,7 %) sowie die Wirkung eines unabhängigen zweiten Bestätigungstests (79,8 %) [@gigerenzer1995frequencies; @bayes1763essay].</span>
</div>

> **Kopfrechen-Regel:** Übersetzen Sie Prozentangaben sofort in 1.000 oder 10.000 konkrete Fälle, und sichern Sie Alarme bei seltenen Ereignissen immer durch eine **zweite unabhängige Prüfstufe** ab!
<!-- notes -->
Beide Werkzeuge zusammen ergeben volle Sicherheit: Das Mengendiagramm + 3-Schritt-Schema für Wahrscheinlichkeiten Pr(...) und der 1.000-Personen-Baum fürs fehlerfreie Kopfrechnen in 20 Sekunden! Rechts die Systemarchitektur-Konsequenz: Schnelltest -> PCR, Mammographie -> Biopsie, KI-Betrugsscore -> Push-Freigabe in der Banking-App.
:::

:::vertiefung{title="Vertiefung: Formales Bayes-Theorem, mehrstufiges Updating & die Brücke zu Naive Bayes"}
Der 3-Schritt-Rechenweg (Abbildung 9) und der Häufigkeitsbaum (Abbildung 10) entsprechen exakt dem **Satz von Bayes** [@bayes1763essay]. Bezeichnet $K$ das Ereignis *„Person ist krank“* und $+$ das Ereignis *„Test ist positiv“*, gilt für die **A-posteriori-Wahrscheinlichkeit** $P(K \mid +)$:

$$P(K \mid +) = \frac{P(+ \mid K) \cdot P(K)}{P(+)} = \frac{P(+ \mid K) \cdot P(K)}{P(+ \mid K)\cdot P(K) + P(+ \mid \neg K)\cdot P(\neg K)}$$

Für unser Screening-Beispiel mit **A-priori-Grundquote (*Prior*)** $P(K) = 0{,}01$ ($P(\neg K) = 0{,}99$), **Sensitivität** $P(+ \mid K) = 0{,}99$ und **Falsch-Positiv-Rate** $P(+ \mid \neg K) = 1 - 0{,}95 = 0{,}05$ ergibt sich:

$$P(K \mid +) = \frac{0{,}99 \cdot 0{,}01}{0{,}99 \cdot 0{,}01 + 0{,}05 \cdot 0{,}99} = \frac{0{,}0099}{0{,}0099 + 0{,}0495} = \frac{0{,}0099}{0{,}0594} = \frac{1}{6} \approx \mathbf{0{,}1667\;(16{,}7\,\%)}$$

Beim **fortlaufenden Bayes'schen Updating** wird dieser *Posterior* $P_1(K) = \frac{1}{6}$ zum neuen *Prior* für einen **bedingt unabhängigen** zweiten Test $+_2$ (unabhängige Fehlerquellen gegeben den wahren Status $K$ bzw. $\neg K$: denselben fehlerhaften Sensor zweimal auf dieselbe Probe anzuwenden wäre *nicht* unabhängig, ein zweites Meßverfahren dagegen schon):

$$P(K \mid +_1, +_2) = \frac{0{,}99 \cdot \frac{1}{6}}{0{,}99 \cdot \frac{1}{6} + 0{,}05 \cdot \frac{5}{6}} = \frac{0{,}99}{0{,}99 + 0{,}25} = \frac{0{,}99}{1{,}24} \approx \mathbf{0{,}7984\;(79{,}8\,\%)}$$

Dasselbe Prinzip nutzt auch der **Naive-Bayes-Klassifikator** aus [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) [@hand2001naivebayes]: Er startet mit der Klassenhäufigkeit $P(y = 1)$ im Trainingsdatensatz und multipliziert schrittweise die Einzel-Evidenzen $P(x_1 \mid y=1) \cdots P(x_p \mid y=1)$ auf. *(Grundlagen der Wahrscheinlichkeitsrechnung finden Sie in [Anhang B](/anhang-b-mathematik/).)*
:::

#### Interaktives Labor 1: Satz von Bayes & Corona-Schnelltest

Im ersten Labor erproben Sie die **Prävalenz-Falle** direkt über natürliche Häufigkeiten an 10.000 Personen: Schalten Sie zwischen der seltenen Diagnose (1,0 %) und dem **Corona-Schnelltest im Sommer (0,5 %) vs. Winter (15,0 %)** um oder ziehen Sie Sensitivität und Spezifität in feinen 0,1-%-Schritten bis 99,9 %:

:::marimo{title="Labor 1: Satz von Bayes & Corona-Schnelltest" source="/notebooks/marimo/06_bayes_schnelltest.py" description="Vergleichen Sie an 10.000 Personen medizinisches Screening (1 % Prävalenz) und Corona-Schnelltests bei Sommer- (0,5 %) vs. Winter-Inzidenz (15 %), und prüfen Sie den Anstieg der Trefferquote nach einem 2. Bestätigungstest."}
:::

:::slides-only{minutes="2.5" subtitle="Live-Experiment · Satz von Bayes"}
### Live-Demo (Labor 1): Satz von Bayes & Corona-Schnelltest
<iframe src="/marimo/06_bayes_schnelltest/index.html?embed=slide" title="Interaktiver Simulator für den Satz von Bayes und Corona-Schnelltests an 10.000 Personen" class="ml-demo-iframe"></iframe>

> **Zum Ausprobieren:** Per Schnellwahl zwischen *Corona-Schnelltest Sommer* (0,5 % → 11,8 % Trefferquote) und *Winter* (15,0 % → 82,5 %) wechseln, danach die Spezifität auf 99,9 % ziehen und beobachten, wie stark die Fehlalarme einbrechen!
<!-- notes -->
Im Dropdown direkt Sommer (0,5 % -> 11,8 %) gegen Winter (15 % -> 82,5 %) umschalten und danach zeigen, warum für seltene Ereignisse vor allem eine extrem hohe Spezifität (z. B. 99,9 % bei PCR) oder ein 2. Bestätigungstest den Durchbruch bringt.
:::

---

## Case Study

*Stufe 2: Vollständiger Praxis-Detektivfall mit offenem UCI-Datensatz*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: Direktmarketing einer Bank
## 41.188 Anrufe zwischen Accuracy-Paradoxon, Data Leakage, Finanzkrise & Euro-Gewinn
:::

### Ausgangslage und die 88,7-%-Mehrheits-Baseline

In unserer Case Study analysieren wir einen realen Datensatz aus der Unternehmenspraxis: die **Direktmarketing-Kampagnen einer portugiesischen Bank** von **Sérgio Moro, Paulo Cortez und Paulo Rita** (`datasets/bank_marketing.csv`, 41.188 Telefonkontakte zwischen **Mai 2008 und November 2010**, Lizenz **CC BY 4.0** [@moro2014bank; @moro2014bankdataset]).

Vor jedem Anruf soll ein Klassifikationsmodell aus 20 Merkmalen (Alter, Beruf, Familienstand, Bildung, Kreditstatus, Vor-Kontakte sowie gesamtwirtschaftliche Zins- und Beschäftigungsindikatoren wie dem 3-Monats-Euribor `euribor3m`) vorhersagen, ob eine Person ein **Festgeldkonto abschließt (`y = yes`, Klasse 1)** oder ablehnt (`y = no`, Klasse 0).

Die Verteilung der Zielvariable zeigt unmittelbar das **Accuracy-Paradoxon**:
- Von 41.188 kontaktierten Personen lehnten **36.548 (88,73 %)** ab; nur **4.640 (11,27 %)** schlossen einen Vertrag ab.
- Ein `DummyClassifier(strategy="most_frequent")`, der empfiehlt, **niemanden anzurufen**, erreicht sofort **88,73 % Test-Accuracy**, erzielt aber **0 € Kampagnengewinn** (Recall = 0,0 %). Jedes sinnvolle Modell muß sich daher an seiner PR-AUC und seinem realen Euro-Ertrag messen lassen.

:::slides-only{minutes="2.5" subtitle="Praxis-Datensatz (Moro, Cortez & Rita)"}
### Case Study Direktmarketing: 41.188 Bankanrufe & die 88,7-%-Baseline
<div class="ml-cols">
<div class="ml-card">
<strong>Der UCI Bank-Marketing-Datensatz [@moro2014bank; @moro2014bankdataset]</strong>
<ul>
<li><strong>Umfang:</strong> 41.188 Telefonkontakte einer portugiesischen Bank (CC BY 4.0), chronologisch geordnet von <strong>Mai 2008 bis November 2010</strong>.</li>
<li><strong>Merkmale:</strong> Stammdaten (Alter, Beruf, Bildung, Kredite), Vor-Kontakte &amp; Makrodaten (<code>euribor3m</code>, Beschäftigung).</li>
<li><strong>Ziel <code>y</code>:</strong> Festgeldabschluß (<code>yes</code> = 1) oder Ablehnung (<code>no</code> = 0).</li>
</ul>
</div>
<div class="ml-card">
<strong>Ausgangspunkt: Das Accuracy-Paradoxon</strong>
<ul>
<li><strong>88,73 %</strong> lehnen ab (36.548), nur <strong>11,27 %</strong> schließen ab (4.640).</li>
<li>Ein <code>DummyClassifier</code> (<em>„niemanden anrufen“</em>) erreicht sofort <strong>88,73 % Accuracy</strong> bei <strong>0 % Recall</strong> und <strong>0 € Gewinn</strong>.</li>
<li><strong>Auftrag:</strong> Datenlecks prüfen, Zeitverlauf analysieren und den <strong>Euro-Gewinn</strong> optimieren.</li>
</ul>
</div>
</div>

> **Besonderheit der Fallstudie:** An einem einzigen Datensatz lassen sich **Klassenungleichgewicht, Target Leakage, zeitlicher Drift und asymmetrische Kosten** gemeinsam untersuchen.
<!-- notes -->
Rückbezug auf frühere Übungsabgaben zu diesem Datensatz: Wer ohne Baseline auf 90 % Accuracy schaut, hält das Modell für sehr stark, obwohl Nichtstun bereits 88,73 % liefert!
:::

### Fehleranalyse: Das `duration`-Datenleck und der Zinsrutsch der Finanzkrise

Trainiert man ein `HistGradientBoostingClassifier`-Ensemble ungeprüft auf allen 20 Spalten des Datensatzes, erreicht es scheinbar einen sehr hohen **ROC-AUC von 0,950** (PR-AUC = 0,675, 91,85 % Accuracy, Abbildung 11 links), wobei die Spalte **`duration`** die Feature Importance klar dominiert.

Hier liegt ein klassisches **Target Leakage** vor [@moro2014bank; @kaufman2012leakage]: `duration` speichert die **Gesprächsdauer des Telefonats in Sekunden**. Legt jemand nach 10 Sekunden auf, ist `y = no`; dauert das Beratungsgespräch 12 Minuten, folgt häufig ein Abschluß. Bevor das Callcenter morgen früh eine Nummer wählt, ist `duration` jedoch unbekannt! Entfernen wir diese Zukunftsspalte (`df.drop(columns=["y", "duration"])`), sinken die Kennzahlen auf die tatsächliche Vorhersagegüte vor dem Telefonat (Abbildung 11 Mitte): **ROC-AUC = 0,812** und **PR-AUC = 0,488** (bei Schwelle 0,50 beträgt der Recall 24,2 %).

Zugleich zeigt der Datensatz den Einfluß der globalen Finanzkrise **2008 bis 2010** (Abbildung 11 rechts): Ersetzen wir den zufälligen 70/30-Split durch einen **zeitlichen Split** (erste 70 % der Zeilen bis Sommer 2009 als Training, letzte 30 % bis Ende 2010 als Zukunftstest), fällt der **ROC-AUC von 0,812 auf 0,565** (Recall bei 0,50: 0,0 %). Im Trainingszeitraum lag der 3-Monats-Euribor im Mittel bei **4,69 %** bei **5,57 %** Abschlußquote; nach den Zinssenkungen der Zentralbank lag er im Testzeitraum bei **1,14 %** (**Data Drift**), während die Abschlußquote auf **24,55 %** stieg (**kombinierter Data- und Concept-Drift** [@gama2014drift]):

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

# 1. Zukunftsspalte 'duration' vor dem Modellbau entfernen
bm = pd.read_csv("datasets/bank_marketing.csv", sep=";")
y, X_clean = (bm["y"] == "yes").astype(int).to_numpy(), bm.drop(columns=["y", "duration"])
cat_c = X_clean.select_dtypes(include=["object", "string"]).columns.tolist()
num_c = X_clean.select_dtypes(exclude=["object", "string"]).columns.tolist()
prep = ColumnTransformer([("num", StandardScaler(), num_c),
                          ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_c)])
pipe = make_pipeline(prep, HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=200, random_state=42))

# 2. Zufalls-Split (gleiche Marktphase) vs. Zeitlicher Split (Finanzkrise 2008->2010)
X_train, X_test, y_train, y_test = train_test_split(X_clean, y, test_size=0.30, random_state=42, stratify=y)
s = int(len(bm) * 0.70)
print("Zufalls-Split PR-AUC:", round(average_precision_score(y_test, pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]), 3),
      "| Zeit-Split PR-AUC:", round(average_precision_score(y[s:], pipe.fit(X_clean.iloc[:s], y[:s]).predict_proba(X_clean.iloc[s:])[:, 1]), 3))
```

Ohne `duration` erreicht der PR-AUC innerhalb derselben Marktphase 0,488 (mehr als das Vierfache der Grundquote 0,113), während der Zinsumbruch über 2009 hinweg ein regelmäßiges Nachtrainieren auf aktuellen Daten erforderlich macht.

:::slides-and-book{minutes="3.5" subtitle="Target Leakage & Drift auf Echtdaten" title="Direktmarketing-Analyse: Target Leakage (duration) & Finanzkrisen-Drift"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/06-bank-leakage-und-drift.png" alt="Gruppiertes Balkendiagramm von ROC-AUC (blau) und PR-AUC (grün) über drei Szenarien auf dem Bank-Marketing-Datensatz: 1. Mit Spalte duration (Target Leakage, rote Warnbox Scheingenauigkeit): ROC-AUC = 0,950, PR-AUC = 0,675; 2. Ohne duration auf sauberem Zufalls-Split (grüne Box Reale Modellgüte vor dem Telefonat): ROC-AUC = 0,812, PR-AUC = 0,488; 3. Ohne duration auf zeitlichem Split 2008/09 auf 2010 (gelbe Box Euribor fällt von 4,69 % auf 1,14 %, Retraining nötig): ROC-AUC = 0,565, PR-AUC = 0,294" />
<span class="ml-caption"><strong>Abbildung 11:</strong> Drei Auswertungen desselben Datensatzes: Mit <code>duration</code> entsteht eine unbrauchbare Scheingenauigkeit (ROC-AUC = 0,950, links); ohne <code>duration</code> erreicht das Modell 0,812 / PR-AUC = 0,488 (Mitte), verliert aber ohne Retraining nach dem Zinsrutsch der Finanzkrise stark an Trennschärfe (0,565, rechts) [@moro2014bank; @kapoor2023leakage; @gama2014drift].</span>
</div>

> **Zwei Befunde:** `duration` muß als **Target Leakage** entfernt werden, und gesamtwirtschaftliche Merkmale wie der Zins erfordern im Betrieb eine laufende **Drift-Überwachung mit Retraining**.
<!-- notes -->
Alle drei Balkenpaare zeigen reale Projekterfahrungen: Links ein Modell, das vor dem Anruf gar nicht einsetzbar ist, weil `duration` noch fehlt; in der Mitte die reale Vorhersagekraft innerhalb stabiler Rahmenbedingungen; rechts der Leistungsabfall, wenn ein 2008 trainiertes Zinsmodell unverändert im Niedrigzinsjahr 2010 weiterläuft.
:::

### Vom Wahrscheinlichkeits-Score zum Euro-Gewinn: Den optimalen Schwellenwert bestimmen

Bewerten wir unser lecksicheres Modell nun innerhalb einer aktuellen Marktphase (12.357 Testkunden, darunter 1.392 tatsächliche Interessenten) kaufmännisch:
- Jeder Telefonanruf verursacht **8 €** Kosten ($C_{\text{FP}} = 8\,\text{EUR}$ bei vergeblichem Anruf).
- Jeder abgeschlossene Festgeldvertrag bringt **80 €** Brutto-Deckungsbeitrag, also nach Abzug der 8 € Anrufkosten **+72 € Netto-Ertrag** je True Positive (genau diese 72 € entgehen der Bank bei einem verpaßten Käufer: $C_{\text{FN}} = 72\,\text{EUR}$).

Setzen wir diese Beträge in unsere Schwellenwert-Formel ein, lohnt sich ein Anruf bereits ab einer geschätzten Abschlußwahrscheinlichkeit von:
$$\tau_{\text{theor}}^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{8\,\text{EUR}}{8\,\text{EUR} + 72\,\text{EUR}} = \frac{8\,\text{EUR}}{80\,\text{EUR}} = \mathbf{0{,}10\;(10\,\%)}$$
Ab 10 % Erfolgschance deckt der erwartete Ertrag ($0{,}10 \times 80\,\text{EUR} = 8\,\text{EUR}$) bereits die Anrufkosten. Werten wir $\text{Gewinn}(\tau) = \text{TP}(\tau)\cdot 72\,\text{EUR} - \text{FP}(\tau)\cdot 8\,\text{EUR}$ über alle Schwellenwerte aus (Abbildung 12), erzielt die Standardschwelle $\tau = 0{,}50$ nur +22.984 €. Im Bereich um $\tau = 0{,}10$ (+53.648 €) bis **$\tau^* = 0{,}125$** erreicht die Kampagne dagegen mit **+54.384 €** bei 2.292 gezielten Anrufen den höchsten Gewinn. *(In Produktivprojekten legt man $\tau^*$ lecksicher über die Kostenformel oder per 5-Fold Cross-Validation auf `X_train` fest, bevor `X_test` ausgewertet wird; im Begleit-Notebook liefert `cross_val_predict` exakt $\tau^* = 0{,}100$ und erzielt auf `X_test` mit +53.648 € nahezu dasselbe Ergebnis wie das Test-Maximum.)*

:::slides-and-book{minutes="3.5" subtitle="Geschäftsentscheidung unter Fehlerkosten" title="Gewinnkurve auf 12.357 Bankkunden: Kostenoptimum nahe 0,125 statt Standardschwelle 0,50"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/06-bank-gewinnkurve.png" alt="Gewinnkurve in Tausend Euro über dem Entscheidungsschwellenwert τ von 0,00 bis 0,80 auf 12.357 Testkunden bei 8 Euro Kosten je Anruf und 80 Euro Ertrag je Abschluß: Waagerecht bei 0 Euro liegt der Mehrheits-Dummy (0 Anrufe, 88,7 % Accuracy); links bei τ = 0,00 (alle 12.357 blind anrufen) bleiben nur +12.504 Euro; die grüne Kurve steigt steil auf ihr Maximum beim Kostenoptimum τ* = 0,125 mit +54.384 Euro Gewinn bei 2.292 gezielten Anrufen und fällt rechts zur Standardschwelle τ = 0,50 auf nur +22.984 Euro ab" />
<span class="ml-caption"><strong>Abbildung 12:</strong> Wirtschaftliche Auswertung auf 12.357 Testkunden (8 € Anrufkosten, 80 € Ertrag je Abschluß): Ein Schwellenwert nahe 8 / 80 = 0,10 (τ* = 0,125) mehr als verdoppelt den Gewinn gegenüber der Standardschwelle 0,50 [@moro2014bank].</span>
</div>

> **Ökonomisches Fazit:** Bei 8 € Anrufkosten und 80 € Ertrag liegt die optimale Schwelle nahe **8 / 80 = 0,10 ($\tau^* = 0{,}125$)**: Mit nur **18,5 % der Anrufe** erzielt die Kampagne **+54.384 € Gewinn** gegenüber +22.984 € bei $\tau = 0{,}50$ und +12.504 € bei ungezielten Anrufen.
<!-- notes -->
Die Kurve zeigt direkt, wie Gewinn(τ) = TP(τ) · 72 € − FP(τ) · 8 € arbeitet: Rechts bei τ = 0,50 ist die Accuracy am höchsten (90,17 %), aber es werden viel zu wenige Interessenten angerufen; links bei τ = 0,125 erreicht der Euro-Gewinn sein Maximum.
:::

Die folgende Tabelle vergleicht alle vier Strategien auf den **12.357 Testkunden** (darunter 1.392 tatsächliche Interessenten; Kalkulation: 8 € Kosten je Anruf, 80 € Ertrag je Abschluß):

:::slides-and-book{minutes="3" subtitle="Gesamtbilanz der Case Study" title="Vier Strategien im Direktmarketing-Bilanzvergleich (12.357 Kunden)"}
| Strategie | Anrufe | Verträge (TP) | Recall | Precision | Accuracy | Gewinn |
|---|---:|---:|---:|---:|---:|---:|
| **1. Niemanden anrufen** (`Dummy`, τ&nbsp;>&nbsp;1) | 0 | 0 | 0,0&nbsp;% | 0,0&nbsp;% | 88,7&nbsp;% | **0&nbsp;€** |
| **2. Alle anrufen** (τ&nbsp;=&nbsp;0,00) | 12.357 | 1.392 | 100,0&nbsp;% | 11,3&nbsp;% | 11,3&nbsp;% | **+12.504&nbsp;€** |
| **3. Standardschwelle** (τ&nbsp;=&nbsp;0,50) | 497 | 337 | 24,2&nbsp;% | 67,8&nbsp;% | **90,2&nbsp;%** | **+22.984&nbsp;€** |
| **4. Kostenoptimum** (τ*&nbsp;=&nbsp;0,125) | **2.292** | **909** | **65,3&nbsp;%** | **39,7&nbsp;%** | 84,9&nbsp;% | **+54.384&nbsp;€** |

> **Kernaussage der Tabelle:** Die wirtschaftlich beste Strategie (+54.384 €) hat mit **84,9 % eine niedrigere Accuracy als das Nichtstun (88,7 %)** und spart 81,5 % der Telefonate gegenüber ungezieltem Anrufen ein. Modelle schätzen Wahrscheinlichkeiten; erst der kostenbasierte Schwellenwert macht daraus eine gute Entscheidung.
<!-- notes -->
Wichtiger Praxisschluß: Würde man ein Team ausschließlich auf maximale Accuracy verpflichten, käme Strategie 3 heraus (90,2 % Accuracy, aber über 31.000 € weniger Ertrag als Strategie 4).
:::

*Zum eigenständigen Nachprogrammieren stehen Ihnen die geprüften Begleit-Notebooks unter [`06_direktmarketing_evaluation.ipynb`](/notebooks/exercises/06_direktmarketing_evaluation.ipynb) (Übung) sowie [`06_direktmarketing_evaluation_loesung.ipynb`](/notebooks/solutions/06_direktmarketing_evaluation_loesung.ipynb) (vollständige Musterlösung) zur Verfügung.*

#### Interaktives Labor 2: Konfusionsmatrix, Schwellenwert & Gewinnkurve

Im zweiten Labor steuern Sie den **Entscheidungsschwellenwert $\tau$ von 0,00 bis 1,00** direkt auf den Echtdaten beider Fallstudien: Auf der **Notaufnahme (1.324 Patienten)** sehen Sie rechts die echten **Recall-, Precision- und Accuracy-Kurven** samt einstellbarem klinischem Mindest-Recall; schalten Sie auf **Bank-Direktmarketing (12.357 Kunden)** um, erscheint rechts die betriebswirtschaftliche **Gewinnkurve in Euro**:

:::marimo{title="Labor 2: Konfusionsmatrix, Schwellenwert & Gewinnkurve" source="/notebooks/marimo/06_schwellenwert_gewinnkurve.py" description="Steuern Sie den Schwellenwert τ ∈ [0,00, 1,00] auf den Echtdaten der Notaufnahme (1.324 Patienten: Recall, Precision & übersehene Notfälle) sowie des Bank-Direktmarketings (12.357 Kunden: Euro-Gewinnkurve)."}
:::

:::slides-only{minutes="3" subtitle="Live-Experiment · Schwellenwert & Gewinnkurve"}
### Live-Demo (Labor 2): Konfusionsmatrix, Schwellenwert & Gewinnkurve
<iframe src="/marimo/06_schwellenwert_gewinnkurve/index.html?embed=slide" title="Interaktiver Simulator für Konfusionsmatrix, klinische Recall-Steuerung und Euro-Gewinnkurve" class="ml-demo-iframe"></iframe>

> **Zum Ausprobieren:** Auf *Notaufnahme* die Schwelle von 0,50 auf 0,30 senken (189 → 93 übersehene Notfälle) und danach auf *Bank-Direktmarketing* wechseln: die Euro-Gewinnkurve erreicht ihr Maximum bei $\tau^* \approx 0{,}12\text{–}0{,}13$ (auch Randwerte $\tau = 0{,}00$ und $\tau = 1{,}00$ testen!).
<!-- notes -->
Kurz beide Datensätze demonstrieren: Bei Notaufnahme sieht man rechts Recall, Precision und Accuracy in Prozent und das Halbieren der FN bei τ = 0,30; beim Wechsel auf Bank-Direktmarketing schaltet das rechte Diagramm auf die Gewinnkurve in Euro um!
:::

---

## Zusammenfassung

*Stufe 2: Praxis-Checkliste vor jedem Modell-Einsatz*

:::slides-only{layout="section" minutes="0.5"}
# Zusammenfassung & Ausblick
## Praxis-Checkliste, Cloud-Betrieb (MLOps) & Ausblick auf Teil III
:::

### Praxis-Checkliste: Sieben Prüfsteine vor jedem Modell-Einsatz

Bevor Sie ein Modell im Semesterprojekt ([Anhang D](/anhang-d-projektarbeit/)), in einer Abschlußarbeit oder in der Praxis freigeben, prüfen Sie diese **sieben Punkte**:

1. **Wurde die Baseline übertroffen?** Liegt das Modell auf der fachlich passenden Leitmetrik klar über dem `Dummy`-Modell *und* über einer einfachen Linearen/Logistischen Referenz [@ng2018yearning]?
2. **Paßt die Aufteilung zur Datenstruktur?** Wurde bei Zeitstempeln chronologisch geteilt, bei mehreren Zeilen pro Person nach Gruppen getrennt (`GroupKFold`) und sonst stratifiziert (`StratifiedKFold`) [@kohavi1995cv]?
3. **Ist jede Spalte frei von Zukunftswissen (*Target Leakage*)?** Stand jeder Merkmalswert bereits *vor* dem Vorhersagezeitpunkt fest [@kaufman2012leakage; @kapoor2023leakage]?
4. **Liegt die Vorverarbeitung in einer `Pipeline`?** Warum nicht von Hand? Weil bei einer 5-Fold Cross-Validation `X_train` intern fünfmal neu geteilt wird und nur eine `Pipeline` sicherstellt, daß Skalierung und Imputation in jedem Lauf ausschließlich auf den jeweiligen vier Trainingsfalten berechnet werden!
5. **Blieben die zurückgehaltenen Testdaten während des Tunings unberührt?** Wurden Modellwahl und Hyperparameter (`RandomizedSearchCV` [@bergstra2012randomsearch]) allein per Kreuzvalidierung auf `X_train` entschieden?
6. **Stimmt die Metrik zur Klassenverteilung?** Wurden bei seltenen Zielklassen (< 15–20 %) Konfusionsmatrix und **PR-AUC** statt bloßer Accuracy und ROC-AUC herangezogen [@saito2015pr], und blieben die Wahrscheinlichkeiten unbalanciert/kalibriert [@vandengoorbergh2022imbalance]?
7. **Sind Schwellenwert $\tau$, Grundhäufigkeit (Bayes) und Drift berücksichtigt?** Wurde $\tau$ an die realen Fehlerkosten angepaßt (`predict_proba >= τ`), die Trefferquote an der tatsächlichen Prävalenz geprüft [@gigerenzer1995frequencies] und Monitoring gegen Drift eingeplant [@gama2014drift]?

:::slides-only{minutes="2.5" subtitle="Zusammenfassung · Für Ihre Projektarbeit"}
### Praxis-Checkliste: 7 Prüfsteine vor jedem Modell-Einsatz
<div class="ml-cols">
<div class="ml-card">
<strong>Daten &amp; Leckschutz (Phasen 1–3)</strong>
<ol>
<li><strong>Wurde die Baseline übertroffen?</strong> Klarer Vorsprung vor <code>Dummy</code> &amp; einfacher Referenz.</li>
<li><strong>Passender Split?</strong> Zeitlich bei Zeitreihen, nach Gruppen bei Mehrfachmessungen, sonst stratifiziert.</li>
<li><strong>Kein Zukunftswissen?</strong> Jede Spalte <em>vor</em> der Entscheidung bekannt (kein <code>duration</code>-Leck).</li>
<li><strong>Vorverarbeitung in <code>Pipeline</code>?</strong> Verhindert Falt-Lecks innerhalb der 5-Fold CV; <code>X_test</code> bleibt bis zuletzt unberührt.</li>
</ol>
</div>
<div class="ml-card">
<strong>Urteil &amp; Betrieb (Phasen 4–5)</strong>
<ol start="5">
<li><strong>Passende Kurve gewählt?</strong> Bei seltenen Klassen <strong>PR-AUC</strong> statt bloßer Accuracy / ROC-AUC [@saito2015pr].</li>
<li><strong>Schwelle τ nach Kosten gesetzt?</strong> Über <code>predict_proba &gt;= τ</code> statt fester Grenze 0,50 (ohne Kalibrierung zu zerstören [@vandengoorbergh2022imbalance]).</li>
<li><strong>Prävalenz &amp; Drift geprüft?</strong> Grundhäufigkeit (Bayes) beachtet &amp; Überwachung für den Live-Betrieb eingeplant.</li>
</ol>
</div>
</div>

> **Merksatz:** Ein solides Standardmodell mit fehlerfreier Evaluation liefert in der Praxis verläßlichere Ergebnisse als ein komplexes Modell mit einem unbemerkten Datenleck.
<!-- notes -->
Diese sieben Fragen eignen sich direkt als Checkliste für die Abgabe des eigenen Semesterprojekts (Anhang D).
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus: MLOps in der Cloud & Start in Teil III*

Was ist nötig, damit ein fertig evaluiertes Modell wie unsere **Systembeispiele aus [Vorlesung 01](/01-einfuehrung-und-uebersicht/)** zuverlässig im laufenden Cloud-Betrieb (Amazon Web Services, Google Cloud oder Microsoft Azure) arbeitet?

**D. Sculley et al.** zeigten bei Google Research in *Hidden Technical Debt in Machine Learning Systems*, daß der eigentliche ML-Modellcode in einem produktiven Gesamtsystem oft nur rund **5 %** des Aufwands ausmacht [@sculley2015debt]. Die übrigen Bausteine werden unter **MLOps (*Machine Learning Operations*)** zusammengefaßt. Abbildung 13 zeigt eine reale Cloud-Referenzarchitektur zur Betrugserkennung [@aws2020frauddetection] mit drei farbig eingerahmten Funktionsbereichen:

1. **Bereich 1: Echtzeit-Schnittstelle & Steuerung (*Amazon API Gateway + AWS Lambda*):** Prüft Berechtigungen und Authentifizierung eingehender Anfragen (z. B. einer Kartenzahlung an der Kasse), ruft über eine leichtgewichtige Funktion die Modelle auf und gibt das Ergebnis in wenigen Millisekunden zurück, ohne daß rund um die Uhr teure Trainingsrechner laufen müssen.
2. **Bereich 2: Modell-Inferenz & Modell-/Datenspeicher (*Amazon SageMaker + Amazon S3*):** Im Objektspeicher (*S3*) liegen historische Trainingsdaten sowie **versionierte Modellstände (*Model Registry*)**. Bemerkenswert für unseren Kurs: In dieser Referenzarchitektur arbeiten ein **unüberwachter Anomaliedetektor** (*Random Cut Forest* nach Guha et al. [@guha2016rcf] für neuartige Ausreißer, vgl. [Vorlesung 03](/03-unueberwachtes-lernen/)) und ein **überwachtes Baum-Ensemble** (*XGBoost* [@chen2016xgboost] für bekannte Betrugsmuster, [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/)) parallel zusammen!
3. **Bereich 3: Laufende Protokollierung & Drift-Monitoring (*Amazon Kinesis Data Firehose + S3 Results + Amazon QuickSight*):** Jeder einzelne Modellaufruf samt Eingabemerkmalen und Risiko-Score wird über einen Datenstrom (*Kinesis*) dauerhaft protokolliert und im Dashboard (*QuickSight*) überwacht. Verschieben sich die Eingangsverteilungen (**Data Drift**, wie beim `euribor3m` 2009) oder läßt die Trefferquote nach (**Concept Drift** [@gama2014drift]), wird ein **automatisiertes Retraining** auf aktuellen Daten angestoßen. Zudem muß das Monitoring **Feedback-Schleifen** [@sculley2015debt; @suresh2021harm] im Blick behalten: Sperrt das System bestimmte Zahlungstypen automatisch, erfährt es nur über gezielte Stichproben oder Kundenrückmeldungen, ob es fälschlich legitime Kunden blockiert (vertieft in [Vorlesung 09](/09-explainable-ai-fairness/)).
4. **Kontrolliertes Ausrollen per A/B-Test & weitere MLOps-Bausteine:** Ein neu trainiertes Modell ersetzt das bisherige System im Live-Betrieb fast nie schlagartig zu 100 %. Statt dessen führt man einen **Online-A/B-Test** durch: Das bisherige Modell (*Variante A*) bedient weiterhin z. B. 90 % der Anfragen, während das neue Modell (*Variante B*) parallel 10 % zufällig ausgewählte Echtzeit-Anfragen übernimmt. Erst wenn Variante B über einen definierten Prüfzeitraum auf den realen Geschäfts- und Fehlermetriken (etwa tatsächliche Betrugsausfälle und Antwortlatenz) statistisch belastbar besser abschneidet, wird der gesamte Datenverkehr umgestellt (ergänzt um einen *Feature Store* für konsistente Merkmale zwischen Training und Live-API sowie automatische *Rollback*-Mechanismen bei Fehlern).

:::slides-and-book{minutes="3" subtitle="Phase 5: Produktiver Cloud-Betrieb" title="Vom Notebook in die Cloud: Echtzeit-Inferenz & Drift-Monitoring (MLOps)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/06-aws-referenzarchitektur-annotiert.png" alt="Cloud-Referenzarchitektur zur Betrugserkennung auf Amazon Web Services mit drei farbig eingerahmten Funktionsbereichen: Bereich 1 Echtzeit-Schnittstelle und Steuerung (Amazon API Gateway und AWS Lambda), Bereich 2 Modell-Inferenz und Modell-/Datenspeicher (Amazon SageMaker mit Random Cut Forest zur Anomalieerkennung und XGBoost zur Betrugserkennung sowie Amazon S3 für Modelle und Trainingsdaten), Bereich 3 Laufende Protokollierung und Drift-Monitoring (Amazon Kinesis Data Firehose, Ergebnis-S3-Bucket und Amazon QuickSight)" style="background:#ffffff;padding:4px;border-radius:6px;" />
<span class="ml-caption"><strong>Abbildung 13:</strong> Cloud-Referenzarchitektur zur Betrugserkennung (<em>Fraud Detection Using Machine Learning</em>, Amazon Web Services [@aws2020frauddetection]; Bildzitat nach § 51 UrhG; Google Cloud &amp; Azure analog) mit Random Cut Forest [@guha2016rcf], XGBoost [@chen2016xgboost] und Drift-Monitoring [@sculley2015debt].</span>
</div>

> **MLOps-Grundprinzip:** Produktive Systeme brauchen **(1) Echtzeit-API**, **(2) versionierte Modelle** (*Model Registry* für schnelles *Rollback*) sowie **(3) Drift-Monitoring, Retraining und Live-A/B-Tests** (z. B. erst auf 10 % des Verkehrs) [@sculley2015debt; @gama2014drift].
<!-- notes -->
Die drei farbig markierten Bereiche im Vollbild der Reihe nach durchgehen: 1. Blau = Türsteher und Steuerung (API Gateway + Lambda in Millisekunden); 2. Grün = die beiden parallel laufenden Modelle (unüberwachter Random Cut Forest aus VL 03 + überwachtes XGBoost aus VL 05) samt versioniertem S3-Speicher; 3. Orange = das Gedächtnis im Betrieb (Kinesis + S3 + QuickSight), das jeden Aufruf protokolliert, Data/Concept Drift sichtbar macht und vor dem Rollout per 10-%-A/B-Test absichert.
:::

Damit ist **Teil II (Klassisches Machine Learning)** abgeschlossen: Für strukturierte Tabellendaten kennen Sie nun den gesamten Weg von der Regression ([Vorlesung 04](/04-ueberwachtes-lernen-regression/)) über Klassifikations- und Baum-Ensembles ([Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/)) bis zur methodisch sauberen Evaluation unter realen Fehlerkosten (VL 06). In der nächsten Woche beginnt **Teil III (Deep Learning & Verantwortung)**: In [Vorlesung 07 (Neuronale Netze & Deep Learning Grundlagen)](/07-neuronale-netze/) untersuchen wir, wie aus einfachen künstlichen Neuronen, Aktivierungsfunktionen, mehrschichtigen Netzen und Backpropagation leistungsfähige Modelle entstehen, die auch unstrukturierte Daten wie Bilder, Audio und Text verarbeiten können.

:::slides-only{minutes="2.5" subtitle="Ausblick & Start in Teil III"}
### Ausblick: Von Teil II zu Vorlesung 07 (Neuronale Netze)
<div class="ml-cols">
<div class="ml-card">
<strong>Rückblick auf Teil I &amp; II (Vorlesungen 01–06)</strong>
<ul>
<li><strong>Teil I (VL 01–03):</strong> Explorative Datenanalyse, Skalierung, K-Means, Isolation Forest &amp; Embeddings.</li>
<li><strong>VL 04–05:</strong> Lineare &amp; Logistische Regression, Verlustfunktionen, Gradient Descent, Entscheidungsbäume, <strong>Random Forest &amp; Boosting</strong>.</li>
<li><strong>VL 06:</strong> Kreuzvalidierung, Leckschutz-Pipelines, Konfusionsmatrix, <strong>PR-Kurve, Kostenschwelle τ* &amp; Satz von Bayes</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Vorschau auf Vorlesung 07 (Start Teil III)</strong>
<ul>
<li><strong>Grenze klassischer Tabellenmodelle:</strong> Unstrukturierte Daten wie Bilder, Audiosignale und Texte.</li>
<li><strong>Neuronale Netze &amp; Deep Learning Grundlagen:</strong> Aufbau künstlicher Neuronen (direkt aufbauend auf der Logistischen Regression aus VL 05), mehrschichtige Netze, Aktivierungsfunktionen, Forward Pass, Backpropagation &amp; Schutz vor Overfitting.</li>
</ul>
</div>
</div>

> **Fazit zu Teil II:** Auf tabellarischen Daten verfügen Sie nun sowohl über die wichtigsten Modellfamilien als auch über die Prüfmethoden, um deren Zuverlässigkeit und wirtschaftlichen Nutzen realistisch zu bewerten.
<!-- notes -->
Ruhiger Brückenschlag in die nächste Woche: Das einzelne künstliche Neuron in Vorlesung 07 ist mathematisch exakt unsere Logistische Regression aus Vorlesung 05 (gewichtete Summe + Bias + Aktivierungsfunktion), und trainiert wird es mit Gradient Descent aus Vorlesung 04 und überwacht mit den Validierungskurven aus Vorlesung 06!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

**Stufe 1: Verständnisfragen (ohne Code beantwortbar)**

1. Ein Anbieter bewirbt ein Modell zur Vorhersage von Maschinenausfällen (reale Ausfallquote: 0,5 % pro Tag) mit **99,3 % Test-Accuracy**. Warum genügt diese Zahl nicht, wie hoch liegt bereits die Mehrheits-Baseline, und welche beiden Kennzahlen verlangen Sie statt dessen?
2. Erklären Sie, warum eine manuelle Skalierung `X_train_scaled = StandardScaler().fit_transform(X_train)` noch *vor* `cross_val_score(clf, X_train_scaled, y_train, cv=5)` zu **Data Leakage** führt und wie `make_pipeline(StandardScaler(), clf)` dieses Problem behebt.
3. Ein Corona-Antigen-Schnelltest habe **80 % Sensitivität** und **97 % Spezifität**. Berechnen Sie an 10.000 Personen, wie hoch der Anteil tatsächlich Infizierter unter allen positiven Schnelltests ist, wenn die aktuelle Grundhäufigkeit (a) im Sommer bei **0,5 %** (50 Infizierte) bzw. (b) im Winter bei **15 %** (1.500 Infizierte) liegt!

**Stufe 2: Anwendungs- und Interpretationsaufgaben**

4. In der Notaufnahme-Studie lieferte unser Random Forest bei $\tau = 0{,}50$ die Werte $\text{TP} = 346$, $\text{FN} = 189$, $\text{FP} = 129$, $\text{TN} = 660$, bei $\tau = 0{,}30$ dagegen $\text{TP} = 442$, $\text{FN} = 93$, $\text{FP} = 352$, $\text{TN} = 437$. Wie lautet die Python-Zeile für $\tau = 0{,}30$, wie hoch sind Recall, Precision und Spezifität, und ab welchem Schadensverhältnis $C_{\text{FN}} / C_{\text{FP}}$ lohnt sich $\tau = 0{,}30$?
5. Öffnen Sie **Labor 2** (`notebooks/marimo/06_schwellenwert_gewinnkurve.py`), schalten Sie auf **„2. Bank-Direktmarketing“** um und vergleichen Sie einen Ertrag von **24 € (3× Anrufkosten)** mit **120 € (15× Anrufkosten)**. Wie verschiebt sich der gewinnmaximale Schwellenwert $\tau^*$, und warum deckt sich das mit $\tau^* \approx \text{Kosten} / \text{Ertrag}$?

**Stufe 3: Vertiefungs-Challenge (Zeitlicher Drift & Retraining im Notebook)**

6. Öffnen Sie [`06_direktmarketing_evaluation.ipynb`](/notebooks/exercises/06_direktmarketing_evaluation.ipynb): Auf dem zeitlichen 70/30-Split (`s = int(len(df) * 0.70)`, Hochzinsphase → Niedrigzinsphase) fiel der ROC-AUC auf 0,565 (PR-AUC = 0,294). Prüfen Sie zwei Gegenmaßnahmen: (a) Entfernen Sie die fünf stark driftenden Makro-Spalten (`euribor3m`, `emp.var.rate`, `nr.employed`, `cons.price.idx`, `cons.conf.idx`), und (b) simulieren Sie ein **Retraining**, das die ersten 15 % des Zukunftsfensters (`s2 = s + int(0.15 * (len(df) - s))`) mit ins Training aufnimmt. Wie verändern sich ROC-AUC und PR-AUC auf den verbleibenden 10.504 Zukunftskontakten?

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
- **Zu 1:** Die Mehrheits-Baseline (*„nie Wartungsalarm geben“*) erreicht bereits **99,5 % Accuracy**; mit 99,3 % liegt das Modell darunter. Aussagekräftig sind die **Konfusionsmatrix** (**Recall** und **Precision**) sowie der **PR-AUC** im Vergleich zur Grundquote 0,005.
- **Zu 2:** Bei manueller Skalierung von ganz `X_train` fließen alle fünf Teilfalten in Mittelwert und Standardabweichung ein; in jedem der fünf CV-Läufe steckt somit Information der jeweiligen Validierungsfalte im Skalierer. In `make_pipeline(StandardScaler(), clf)` ruft `cross_val_score` das `fit` des Skalierers dagegen in jedem Lauf frisch nur auf den vier aktiven Trainingsfalten auf.
- **Zu 3:** **(a) Sommer (0,5 % von 10.000):** 50 Infizierte $\rightarrow 0{,}80 \cdot 50 = \mathbf{40}$ echte Treffer (TP); 9.950 Nicht-Infizierte $\rightarrow 0{,}03 \cdot 9.950 = \mathbf{298{,}5}$ Fehlalarme (FP). Trefferquote: $40 / (40 + 298{,}5) \approx \mathbf{11{,}8\,\%}$. **(b) Winter (15 % von 10.000):** 1.500 Infizierte $\rightarrow \mathbf{1.200}$ echte Treffer (TP); 8.500 Nicht-Infizierte $\rightarrow 0{,}03 \cdot 8.500 = \mathbf{255}$ Fehlalarme (FP). Trefferquote: $1.200 / (1.200 + 255) \approx \mathbf{82{,}5\,\%}$.
- **Zu 4:** Codezeile: `y_pred = (rf.predict_proba(X_test)[:, 1] >= 0.30).astype(int)`. Kennzahlen: $\text{Recall} = 442 / 535 = \mathbf{82{,}6\,\%}$, $\text{Precision} = 442 / 794 = \mathbf{55{,}7\,\%}$, $\text{Spezifität} = 437 / 789 = \mathbf{55{,}4\,\%}$. Für $189 - 93 = \mathbf{96}$ zusätzlich erkannte Notfälle fallen $352 - 129 = \mathbf{223}$ zusätzliche Untersuchungen an (2,32 je gerettetem Notfall); $\tau = 0{,}30$ lohnt sich also ab $C_{\text{FN}} > 2{,}32 \cdot C_{\text{FP}}$.
- **Zu 5:** Bei 24 € Ertrag (8 € Kosten) liegt die Schwelle bei rund $8/24 \approx \mathbf{0{,}33}$ ($\tau^*$ wandert nach rechts, weniger Anrufe). Bei 120 € Ertrag genügt schon rund $8/120 \approx \mathbf{0{,}07}$ Erfolgschance ($\tau^*$ wandert nach links, deutlich mehr Kunden werden angerufen).
- **Zu 6:** Durch Weglassen der fünf Makro-Spalten steigt der ROC-AUC auf dem 70/30-Zeitsplit von 0,565 auf **0,643** (PR-AUC: 0,294 → 0,350). Durch **Retraining** mit den ersten 15 % der neuen Zinsphase (`s2 = 30684`) steigt der ROC-AUC auf den restlichen 10.504 Zukunftskontakten auf **0,702** und der **PR-AUC von 0,294 auf 0,484** (bei fünfstufigem rollierendem Retraining über das gesamte 30-%-Zukunftsfenster auf **ROC-AUC = 0,749** / **PR-AUC = 0,485**; vollständiger Code in [`06_direktmarketing_evaluation_loesung.ipynb`](/notebooks/solutions/06_direktmarketing_evaluation_loesung.ipynb)).
:::

---

## Literatur und weitere Links

*Stufe 2/3: Primärquellen, Standardwerke & interaktive Ressourcen*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **A. Ng, *Machine Learning Yearning* [@ng2018yearning] & G. James et al., *An Introduction to Statistical Learning (ISLP)*, Kapitel 5 (*Resampling Methods*) [@james2023islp]:** Beide Werke erklären kompakt und praxisnah, wie man Baselines, Train/Validation/Test-Splits und Kreuzvalidierung in Projekten aufsetzt (ISLP ist kostenlos als PDF mit Python-Code verfügbar).
- **S. Kapoor & A. Narayanan, *Leakage and the reproducibility crisis in machine-learning-based science* [@kapoor2023leakage]:** Gut lesbarer Open-Access-Übersichtsartikel aus *Patterns*, der wiederkehrende Data-Leakage-Muster in wissenschaftlichen Studien systematisiert und eine Prüfcheckliste bereitstellt.
- **T. Fawcett, *An introduction to ROC analysis* [@fawcett2006roc], T. Saito & M. Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* [@saito2015pr] sowie R. van den Goorbergh et al., *The harm of class imbalance corrections for risk prediction models* [@vandengoorbergh2022imbalance]:** Grundlegende Arbeiten zu Konfusionsmatrizen, Schwellenwerten, PR-Kurven sowie zur Frage, warum künstliches Balancieren (SMOTE/Oversampling) die Wahrscheinlichkeitskalibrierung schädigt.
- **G. Gigerenzer & U. Hoffrage, *How to Improve Bayesian Reasoning Without Instruction: Frequency Formats* [@gigerenzer1995frequencies]:** Zeigt anschaulich, wie natürliche Häufigkeiten helfen, bedingte Wahrscheinlichkeiten und medizinische Testergebnisse fehlerfrei einzuordnen.
- **J. Gama et al., *A Survey on Concept Drift Adaptation* [@gama2014drift] & D. Sculley et al., *Hidden Technical Debt in Machine Learning Systems* [@sculley2015debt]:** Standardwerke zur Erkennung von Data/Concept Drift und zur technischen Architektur produktiver ML-Systeme.

### Weitere geprüfte Links

- **MLU-Explain (Amazon Machine Learning University): Interaktive visuelle Artikel zu *Precision & Recall*, *ROC & AUC* sowie *Bias-Variance Tradeoff*:** [https://mlu-explain.github.io/](https://mlu-explain.github.io/)
- **3Blue1Brown (Grant Sanderson): *Bayes theorem, the geometry of changing beliefs* (visuelle Herleitung über Flächen und Mengendiagramme):** [https://www.youtube.com/watch?v=HZGCoVF3YvM](https://www.youtube.com/watch?v=HZGCoVF3YvM)
- **AWS-Referenzarchitektur zur Betrugserkennung mit Machine Learning:** [https://aws.amazon.com/de/solutions/implementations/fraud-detection-using-machine-learning/](https://aws.amazon.com/de/solutions/implementations/fraud-detection-using-machine-learning/)
- **Originaldatensatz der Case Study (*UCI Bank Marketing Dataset*, Moro, Cortez & Rita 2014, CC BY 4.0):** [https://doi.org/10.24432/C5K306](https://doi.org/10.24432/C5K306)
