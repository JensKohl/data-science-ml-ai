---
id: "02"
order: 2
act: 1
title: "Grundlagen Data Science"
subtitle: "Workflow, Visualisierung & Explorative Datenanalyse"
leitfrage: "Wie entdecken Menschen systematisch Muster und Hypothesen in Daten, und wie lassen sich diese verifizieren?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

In **Vorlesung 1** haben Sie gesehen, wie moderne Machine-Learning-Systeme Milliarden Beiträge in Millisekunden sortieren und warum Daten eine der vier Grundvoraussetzungen moderner KI bilden. Bevor jedoch ein einziger Lernalgorithmus trainiert wird, steht eine mindestens ebenso anspruchsvolle menschliche Aufgabe: **aus rohen, oft unvollständigen oder fehlerhaften Daten systematisch Muster zu entdecken, tragfähige Hypothesen zu formulieren und diese kritisch zu verifizieren.** Genau das ist der Kern von **Data Science**.

Der Stanford-Statistiker **David Donoho** hat diese Disziplin in seinem vielzitierten Grundlagenartikel *50 Years of Data Science* prägnant auf den Punkt gebracht: *„The would-be notion takes data science as the science of learning from data, with all that this entails.“* (D. Donoho, 2017, Abschnitt 3 [@donoho2017fifty]). Zu „allem, was dazugehört“ zählen weit mehr als Algorithmen: präzise Fragestellungen, Datenbeschaffung, Datenbereinigung, kritische Visualisierung, statistische Einordnung und ehrliche Kommunikation. Auch das Standardlehrbuch **An Introduction to Statistical Learning (ISLP)** von Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani und Jonathan Taylor unterscheidet dabei zwei komplementäre Ziele [@james2023islp]: das **Verstehen von Zusammenhängen (*Inference*)**, bei dem Menschen Ursachen und Strukturen aufdecken wollen, und das **Vorhersagen neuer Fälle (*Prediction*)**, das den Schwerpunkt der späteren Machine-Learning-Wochen bildet.

Im Alltag und im Studium begegnet Ihnen diese Kompetenz überall: wenn Sie eine psychologische Umfrage auswerten, Umsatzzahlen eines Unternehmens prüfen, wissenschaftliche Studien auf versteckte Störfaktoren hinterfragen oder erkennen, ob eine Grafik in den Abendnachrichten einen echten Trend zeigt oder den Maßstab verzerrt. Ohne saubere Data Science gilt für jedes spätere ML-Modell unerbittlich das Prinzip *Garbage in, garbage out*.

:::slides-only{minutes="3" subtitle="Motivation & Einordnung"}
### Warum Data Science vor Machine Learning kommt
- **Kernfrage heute:** Wie entdecken *Menschen* systematisch Muster in Daten und prüfen ihre eigenen Annahmen?
- **Definition (Donoho, 2017):** *„The would-be notion takes data science as the science of learning from data, with all that this entails.“* [@donoho2017fifty]
- **Zwei Ziele (ISLP, 2023):** Zusammenhänge *verstehen* (*Inference*) und neue Fälle *vorhersagen* (*Prediction*) [@james2023islp].
- **Brücke aus VL 1:** Kein ML-Modell rettet fehlerhafte, verzerrte oder mißverstandene Rohdaten (*Garbage in, garbage out*).

> **Leitidee:** Data Science übersetzt vage Vermutungen in prüfbare Hypothesen und belastbare Evidenz.
<!-- notes -->
Direkt an Vorlesung 1 anknüpfen: In VL 1 haben wir das große Ganze gesehen; heute gehen wir bewußt an den Anfang jeder Pipeline. Betonen, daß Data Science nicht bloß „bunte Diagramme“ meint, sondern strukturiertes, kritisches Lernen aus Daten (Donoho 2017).
:::

Nach diesem zweiten Kapitel können Sie:
1. Data Science fachlich einordnen und den **5-Schritte-Data-Science-Workflow** mit der iterativen **Build-Measure-Learn-Logik** anwenden.
2. Datentypen und zentrale **Datenqualitätskriterien** benennen sowie typische Rohdatenfehler in Python bereinigen.
3. Irreführende Grafiken, **Scheinkorrelationen**, **Survivorship Bias** und **Simpson's Paradox** sicher entlarven.
4. Kennzahlen der **deskriptiven Statistik** (Mean, Median, Quantile, Standardabweichung, Schiefe) korrekt interpretieren und anhand von **Anscombe's Quartet** begründen, warum Kennzahlen ohne Grafik täuschen können.
5. Am Beispiel von **90.000 Spotify-Songs** den gesamten Weg von der Fragestellung über die Explorative Datenanalyse (EDA) bis zur verifizierten oder widerlegten Hypothese nachvollziehen.

---

## Kurze Einführung

*Stufe 1: Einstieg*

### Was macht Data Science interdisziplinär?

Data Science ist kein reines Informatik- und kein reines Statistikfach. Bereits 2010 faßte **Drew Conway** diese Erkenntnis in seinem berühmten *Data Science Venn Diagram* zusammen: Echte Data Science entsteht erst im Schnittpunkt dreier Kompetenzen, nämlich **Programmier- und Werkzeugkenntnissen (*Hacking Skills*)**, **Mathematik- und Statistikverständnis (*Math & Statistics Knowledge*)** sowie **inhaltlichem Fachwissen (*Substantive Expertise*)**.

**Hintergrund und Erklärung der Grafik:** Drew Conway entwarf dieses Diagramm ursprünglich als Blog-Skizze für die frühe Data-Science-Community in New York, und es wurde innerhalb weniger Jahre zu einer der meistzitierten Darstellungen des Fachgebiets. Bemerkenswert sind vor allem die drei Überlappungszonen zwischen jeweils nur *zwei* Kreisen: Wer Statistik und Fachwissen beherrscht, betreibt klassische empirische Forschung (*Traditional Research*). Wer Programmieren und Statistik kombiniert, entwickelt Algorithmen des maschinellen Lernens (*Machine Learning*). Besonders aufschlußreich ist der dritte Schnittbereich aus Programmieren und Fachwissen **ohne** statistisches Verständnis, den Conway bewußt als **„Danger Zone!“** beschriftet hat: Hier lassen sich zwar schnell beeindruckende Skripte und Dashboards bauen, doch ohne statistisches Urteilsvermögen entstehen leicht Scheinkorrelationen und gefährliche Fehlschlüsse.

:::slides-and-book{minutes="3" subtitle="Begriffsklärung"}
### Was ist Data Science? (Drew Conway, 2010)
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-drew-conway.png" alt="Drew Conway Data Science Venn Diagram von 2010 mit den drei Kreisen Hacking Skills, Math and Statistics Knowledge und Substantive Expertise" style="background:#ffffff;padding:8px;" />
<span><strong>Drew Conway (2010):</strong> Data Science als Schnittmenge aus Werkzeugen, Statistik und Fachwissen.</span>
</div>
<div class="ml-card">
<strong>Was die Überlappungen bedeuten:</strong>
<ul>
<li><strong>Statistik + Fachwissen:</strong> Klassische empirische Forschung.</li>
<li><strong>Code + Statistik:</strong> Machine Learning (Algorithmen).</li>
<li><strong>Code + Fachwissen ohne Statistik:</strong> <em>Danger Zone!</em> Schnelle Ergebnisse, aber hohes Risiko für Fehlschlüsse.</li>
<li><strong>Alle drei zusammen:</strong> Belastbare, verläßliche Data Science [@donoho2017fifty].</li>
</ul>
</div>
</div>

> **Interdisziplinäre Botschaft:** Ohne Domänenwissen (Wirtschaft, Psychologie, Medizin, Recht) bleiben selbst perfekte Skripte blind.
<!-- notes -->
Die „Danger Zone!“ kurz im Hörsaal erklären: Gerade heute, wo LLMs jedem in Sekunden Python-Code schreiben, ist statistisches und fachliches Urteilsvermögen wichtiger denn je.
:::

### Der 5-Schritte-Workflow und iteratives Hypothesentesten

Damit eine Datenanalyse nicht im planlosen Durchprobieren von Tabellen und Diagrammen versandet, folgen Data Scientists einem klaren **5-Schritte-Workflow** (wie er unter anderem im bekannten Harvard-Kurs *CS109 Data Science* gelehrt wird):

1. **Frage und Hypothese formulieren (*Ask an interesting question*):** Welches konkrete Problem soll gelöst werden, und welche überprüfbare Vermutung stellen wir auf?
2. **Daten beschaffen (*Get the Data*):** Welche Daten existieren bereits, wie wurden sie erhoben, wer fehlt möglicherweise in der Stichprobe, und welche Datenschutzregeln gelten?
3. **Daten erkunden und bereinigen (*Explore the Data*):** Erstes Prüfen von Datentypen, fehlenden Werten, Ausreißern und Verteilungen über deskriptive Statistik und Grafiken (**Explorative Datenanalyse, EDA**).
4. **Daten modellieren (*Model the Data*):** Statistische Modelle oder Machine-Learning-Verfahren trainieren und sauber bewerten (Schwerpunkt der Wochen 3 bis 13).
5. **Ergebnisse kommunizieren und visualisieren (*Communicate / Visualize*):** Erkenntnisse, Grenzen und Unsicherheiten so darstellen, daß fundierte Entscheidungen möglich werden [@spiegelhalter2019art].

:::slides-and-book{minutes="3" subtitle="Systematisches Vorgehen"}
### Der 5-Schritte-Data-Science-Workflow

![Der 5-Schritte-Data-Science-Workflow nach Harvard CS109 mit iterativer Build-Measure-Learn-Rückkopplungsschleife](/diagrams/02-data-science-workflow.drawio.svg)

*Abbildung 1: Generischer 5-Schritte-Workflow (nach Harvard CS109) kombiniert mit iterativer Rückkopplungsschleife.*

> **Kein starrer Einbahnstraßen-Prozeß:** Unerwartete Muster in Schritt 3 führen fast immer zu besseren Fragen in Schritt 1 oder neuen Daten in Schritt 2.
<!-- notes -->
Betonen, daß Schritt 3 (Explore & Clean) in realen Projekten oft 60 bis 80 % der Zeit beansprucht. Die gestrichelte Rückkopplung unten zeigt die Verbindung zum iterativen Lernen (Build-Measure-Learn).
:::

**Warum Hypothesen vor dem Coden? (Build–Measure–Learn & MVP):** In der Praxis wie in der Wissenschaft droht ein klassischer Fehler: Teams sammeln monatelang Daten oder bauen komplexe Dashboards, ohne vorab festzulegen, was ein Ergebnis überhaupt belegen oder widerlegen soll. Genau dagegen hilft die Verbindung aus wissenschaftlicher Methode und der aus der Produktentwicklung bekannten **Build–Measure–Learn-Schleife** (nach Eric Ries, *The Lean Startup*): Sie formulieren zuerst eine **falsifizierbare Hypothese** (etwa: *„Songs mit hohem Instrumentalanteil erreichen im Schnitt eine deutlich niedrigere Popularität als Songs mit Gesang“*), bauen mit minimalem Aufwand einen ersten prüfbaren Ausschnitt (ein **Minimum Viable Product, MVP** bzw. eine erste einfache Auswertung), messen das Ergebnis an realen Daten und entscheiden dann fundiert, ob die Hypothese hält, verfeinert oder verworfen wird.

:::slides-only{minutes="3" subtitle="Hypothesen in der Praxis"}
### Hypothesen statt Blindflug: Build–Measure–Learn
- **Schlechte Frage:** *„Schauen wir mal, was in den Spotify-Daten steckt.“* (Gefahr: zufällige Muster überinterpretieren!)
- **Gute Hypothese:** Konkret, meßbar und **widerlegbar** (*falsifizierbar*), z. B. *„Zwischen Instrumentalness und Popularität besteht ein starker Zusammenhang.“*
- **Build–Measure–Learn (MVP):** Mit minimalem Aufwand (erste Grafik, einfache Kennzahl) früh an echten Daten prüfen, statt wochenlang im Blindflug zu bauen.
- **Ergebnis:** Eine widerlegte Hypothese ist **kein** Fehlschlag, sondern wertvoller Erkenntnisgewinn!

> **Praxisregel:** Legen Sie *vor* der Analyse fest, welches Datenmuster Ihre eigene Vermutung widerlegen würde.
<!-- notes -->
Kurz die Online-Shop-Übung aus den alten Folien mündlich einstreuen: „Welche Kundenhypothese hätten Sie, und mit welchem minimalen Test prüfen Sie sie in einer Woche?“
:::

### Datentypen und Kriterien guter Datenqualität

Bevor Sie Daten analysieren, müssen Sie wissen, **in welcher Struktur** sie vorliegen. Neben klassischen **tabellarischen Daten** (Zeilen = Beobachtungen, Spalten = Merkmale wie Alter, Preis oder Kategorie) verarbeitet moderne Data Science drei weitere Haupttypen: **Texte** (strukturiert wie HTML/JSON oder unstrukturiert wie Kundenrezensionen, intern als Zeichencodes wie UTF-8 gespeichert), **Bilder und Videos** (Raster aus Millionen Bildpunkten/Pixeln mit Farbwerten) sowie **Audio** (Schallwellen, digitalisiert über Abtastrate/*Sample Rate* und *Bitrate*).

Unabhängig vom Format entscheidet die **Datenqualität** darüber, ob eine Analyse tragfähig ist. Fünf Kriterien sollten Sie bei jedem Datensatz sofort prüfen:
1. **Fehlerfreiheit:** Stimmen die Werte mit der Realität überein (kein Alter von `-5` Jahren, kein Monatseinkommen von `3,3 Billionen Euro`)?
2. **Vollständigkeit:** Fehlen Einträge (`NaN` / `NULL`), und fehlen sie zufällig oder systematisch bei bestimmten Gruppen?
3. **Einheitliche Darstellung:** Sind Einheiten, Datumsformate und Schreibweisen konsistent (`EUR` vs. `USD`, `m`/`M`/`männlich`)?
4. **Eindeutige Auslegbarkeit:** Ist klar dokumentiert, was jede Spalte bedeutet (z. B. Brutto vs. Netto, Millisekunden vs. Sekunden)?
5. **Aktualität:** Beschreiben die Daten noch die heutige Realität oder ein längst verändertes Verhalten?

:::slides-only{minutes="3" subtitle="Rohstoff Daten"}
### Datentypen & fünf Kriterien guter Datenqualität
<div class="ml-cols">
<div class="ml-card">
<strong>Vier zentrale Datentypen</strong>
<ul>
<li><strong>Tabellarisch:</strong> Zeilen (Fälle) × Spalten (Zahlen &amp; Kategorien), z. B. CSV, SQL.</li>
<li><strong>Text:</strong> Rezensionen, Verträge, HTML (intern UTF-8-Zeichen).</li>
<li><strong>Bild &amp; Video:</strong> Pixelraster (z. B. 3000 × 3000 Pixel × 3 Farbkanäle).</li>
<li><strong>Audio:</strong> Sprache &amp; Musik (Abtastrate &amp; Bitrate).</li>
</ul>
</div>
<div class="ml-card">
<strong>Fünf Qualitätskriterien (Checkliste)</strong>
<ul>
<li><strong>Fehlerfreiheit:</strong> Realistische, plausible Werte.</li>
<li><strong>Vollständigkeit:</strong> Fehlende Werte (<code>NaN</code>) erkannt?</li>
<li><strong>Einheitlichkeit:</strong> Gleiche Einheiten &amp; Schreibweisen.</li>
<li><strong>Eindeutigkeit:</strong> Klare Spaltendefinitionen.</li>
<li><strong>Aktualität:</strong> Paßt der Zeitraum zur Fragestellung?</li>
</ul>
</div>
</div>

> **Erfahrungswert:** Datenqualität entsteht nicht im Modell, sondern bei der sorgfältigen Prüfung und Bereinigung der Rohdaten.
<!-- notes -->
Die fünf Qualitätskriterien lassen sich direkt auf das eigene Studium übertragen (z. B. Umfragedaten in Psychologie oder Unternehmensdaten in BWL).
:::

---

## Detaillierung

*Stufe 2: Anwendung und Vertiefung*

### Gute vs. schlechte Visualisierungen: Wie Grafiken aufklären oder täuschen

Visualisierungen sind das schärfste Werkzeug der Data Science, weil das menschliche Sehsystem Muster, Brüche und Ausreißer in Sekundenbruchteilen erkennt. Gleichzeitig haben **William S. Cleveland und Robert McGill** bereits 1984 experimentell nachgewiesen, daß Menschen **Positionen und Längen entlang einer gemeinsamen Skala** (wie in Balken- oder Streudiagrammen) weitaus präziser vergleichen können als **Winkel oder Flächen** (wie in Kreisdiagrammen) [@cleveland1984graphical]. Werden Maßstäbe oder Proportionen verletzt, täuscht eine Grafik selbst aufmerksame Leserinnen und Leser.

#### Zwei reale Negativbeispiele aus Medien und Presse

**1. Das verdrehte Kreisdiagramm (Irland, Debatte zum Flughafen Shannon):**
*Hintergrund:* Im Vorfeld des Irakkriegs 2003 druckte eine irische Tageszeitung eine Leserumfrage zu der Frage, ob US-Truppen auf dem Weg in den Irak am Flughafen Shannon zwischenlanden dürften.
*Was im Bild zu sehen ist:* Die Beschriftung nennt **33 % „YES“** und **67 % „NO“**. Zeichnerisch wurden die Flächen jedoch schlicht vertauscht: Das blaue „YES 33 %“-Segment füllt rund **zwei Drittel** des Kreises aus, während das rote „NO 67 %“-Segment nur rund **ein Drittel** einnimmt. Wer das Bild nur flüchtig überfliegt, nimmt visuell genau das Gegenteil der tatsächlichen Mehrheit wahr.

**2. Verzerrte Balkenhöhen in den Fernsehnachrichten (ARD *Bericht aus Berlin*, Sonntagsfrage):**
*Hintergrund:* Bei einer politischen Sonntagsfrage zur Bundestagswahl (Quelle: infratest dimap, ausgestrahlt im ARD-*Bericht aus Berlin*) sollten aktuelle Umfragewerte der Parteien verglichen werden.
*Was im Bild zu sehen ist:* Die nachträglich eingezeichnete rote Hilfslinie entlarvt den gravierenden Maßstabsfehler sofort: Der blaue Balken für **17 % (AfD)** ist sichtbar **niedriger** als der rote Balken für **15 % (SPD)** und auf derselben Höhe wie **11 % (Grüne)**! Ob aus handwerklichem Versehen in der Grafikredaktion oder Zeitdruck entstanden: Sobald Balkenlängen nicht mehr proportional zu den Zahlen sind, verliert das Diagramm seine gesamte Glaubwürdigkeit.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Negativbeispiele"}
### Wenn Grafiken täuschen: Zwei reale Medienbeispiele
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-bad-pie.jpeg" alt="Zeitungs-Kreisdiagramm zur Umfrage am Flughafen Shannon, bei dem YES 33 Prozent zwei Drittel der Fläche und NO 67 Prozent nur ein Drittel einnimmt" />
<span><strong>Vertauschte Flächen:</strong> „YES 33 %“ füllt zwei Drittel des Kreises, „NO 67 %“ nur ein Drittel!</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-bad-ard.jpeg" alt="ARD Bericht aus Berlin Sonntagsfrage mit fehlerhaften Balkenhöhen: 17 Prozent ist kürzer gezeichnet als 15 Prozent und gleich hoch wie 11 Prozent" />
<span><strong>Kaputter Maßstab (ARD / infratest dimap):</strong> Der Balken für 17 % ist kürzer als 15 % und gleich hoch wie 11 %.</span>
</div>
</div>

> **Goldene Regel:** Balkenlängen und Flächen müssen exakt proportional zu den Zahlen sein; Balkenachsen beginnen immer bei 0 [@cleveland1984graphical].
<!-- notes -->
Zuerst kurz das Publikum suchen lassen, was an beiden Grafiken nicht stimmt! Bei Grafik 2 ist die rote Hilfslinie der Aha-Moment: 17 % ist kürzer als 15 %. Auf Cleveland & McGill (1984) verweisen: Balken sind eigentlich ideal, wenn man sie nicht manipuliert.
:::

#### Korrelation ist keine Kausalität (Scheinkorrelation & Störvariablen)

Selbst wenn eine Grafik technisch sauber skaliert ist, kann sie zu völlig falschen Schlüssen verleiten, sobald ein gemeinsamer Verlauf als Ursache-Wirkungs-Beziehung gedeutet wird.

**Hintergrund und Erklärung der Grafik:** Die folgende Statista-Auswertung (2020) stellt für Spanien im Jahr 2018 zwei reale monatliche Zeitreihen übereinander: links die Zahl der **Ertrinkungstodesfälle** (violett, Skala 0 bis 120), rechts den **Speiseeiskonsum in Kilogramm** (orange-rot, Skala 0 bis 30 Millionen kg). Beide Kurven steigen im Frühjahr steil an, erreichen im Juni und Juli ihren Höhepunkt und fallen zum Winter hin wieder ab. Ein naiver Betrachter könnte schlußfolgern, daß Eisessen zum Ertrinken führt (oder umgekehrt). Tatsächlich existiert eine verdeckte dritte Variable, eine sogenannte **Störvariable (Confounder)**: die **sommerliche Außentemperatur**. Im Sommer essen Menschen mehr Eis **und** gehen häufiger schwimmen. Erst fachliches Domänenwissen oder kontrollierte Experimente klären, ob hinter einer Korrelation wirklich Kausalität steckt.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Kausalitätsfalle"}
### Korrelation ist keine Kausalität (Confounder)
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-icecream-drowning.jpeg" alt="Statista-Liniendiagramm 2020 zu Ertrinkungstodesfällen und Speiseeiskonsum pro Monat in Spanien 2018 mit fast identischem Sommer-Gipfel" />
<span><strong>Spanien 2018 (Statista 2020):</strong> Speiseeiskonsum und Ertrinkungstodesfälle verlaufen fast deckungsgleich.</span>
</div>
<div class="ml-card">
<strong>Warum der Schluß falsch wäre:</strong>
<ul>
<li><strong>Beobachtung:</strong> Starke positive Korrelation zwischen Eisverbrauch und Ertrinken über die Monate.</li>
<li><strong>Versteckte Ursache (Confounder):</strong> Sommerliche <em>Temperatur</em> erhöht gleichzeitig Baden <strong>und</strong> Eiskonsum.</li>
<li><strong>Zweiter Trick im Bild:</strong> Zwei getrennte Y-Achsen lassen sich beliebig so skalieren, daß zwei Kurven optisch perfekt übereinanderliegen!</li>
</ul>
</div>
</div>

> **Merksatz:** Ein gemeinsamer Trend beweist niemals eine Ursache; suchen Sie immer zuerst nach verdeckten Störvariablen (Confoundern).
<!-- notes -->
Auch die Doppel-Y-Achse kurz ansprechen: Mit zwei unabhängigen Y-Achsen kann man fast beliebige Zeitreihen optisch „zusammenkleben“.
:::

#### Zwei historische Meisterwerke guter Visualisierung

Wie kraftvoll eine ehrliche, klug gestaltete Grafik sein kann, belegen zwei Klassiker aus dem 19. Jahrhundert, die bis heute als Maßstab der Datenvisualisierung gelten:

**1. John Snows Cholera-Karte (London, 1855):**
*Hintergrund:* Im Spätsommer 1854 brach im Londoner Stadtteil Soho eine verheerende Cholera-Epidemie aus, die binnen weniger Tage hunderte Menschen tötete. Damals glaubte die herrschende Medizin an die sogenannte *Miasma-Theorie*, wonach „schlechte Luft“ die Krankheit übertrage. Der Arzt **John Snow** vermutete stattdessen verunreinigtes Trinkwasser als Ursache und sammelte systematisch die Wohnadressen der Verstorbenen.
*Was im Bild zu sehen ist:* In seiner 1855 veröffentlichten Karte (*On the Mode of Communication of Cholera*) zeichnete Snow jeden einzelnen Cholera-Todesfall als kleinen schwarzen Punkt bzw. Strich direkt an der zugehörigen Hausadresse ein und markierte alle öffentlichen Wasserpumpen mit einem `X`. Auf einen einzigen Blick springt ins Auge, daß sich die Todesfälle dicht um eine einzige Pumpe in der **Broad Street** ballen, während etwa Arbeiter einer nahen Brauerei (die Bier statt Pumpenwasser tranken) weitgehend verschont blieben. Nach der Demontage des Pumpenschwengels verebbte der Ausbruch: Eine einfache räumliche Datenvisualisierung half, eine falsche Lehrmeinung zu widerlegen und Menschenleben zu retten.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Klassiker I"}
### Wie eine Grafik eine Epidemie stoppte: John Snow (1855)
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-john-snow.png" alt="Historische Londoner Cholera-Karte von John Snow aus dem Jahr 1855 mit Todesfällen als schwarzen Punkten und Wasserpumpen als X rund um die Broad Street" />
<span><strong>John Snow (1855):</strong> Cholera-Todesfälle (Punkte) und Wasserpumpen (<code>X</code>) in London-Soho.</span>
</div>
<div class="ml-card">
<strong>Warum diese Karte Geschichte schrieb:</strong>
<ul>
<li><strong>Ausgangslage:</strong> 1854 glaubte man an „schlechte Luft“ (Miasma) als Cholera-Ursache.</li>
<li><strong>Visuelle Evidenz:</strong> Die Todesfälle ballen sich dramatisch um genau eine Pumpe in der <strong>Broad Street</strong>.</li>
<li><strong>Wirkung:</strong> Stützte die Trinkwasser-Hypothese und begründete moderne Epidemiologie und räumliche Data Science.</li>
</ul>
</div>
</div>

> **Kraft guter Visualisierung:** Eine durchdachte Darstellung macht Hypothesen sichtbar, die in langen Adresslisten verborgen bleiben.
<!-- notes -->
Der Kontrast zur Miasma-Theorie macht den Wert von Data Science emotional greifbar: Noch bevor Bakterien mikroskopisch als Cholera-Erreger identifiziert waren, lieferte die Karte den entscheidenden Hinweis.
:::

**2. Charles Joseph Minards Karte von Napoleons Rußlandfeldzug (1869):**
*Hintergrund:* Der französische Bauingenieur **Charles Joseph Minard** veröffentlichte 1869 im Alter von 88 Jahren eine Grafik über den katastrophalen Rußlandfeldzug Napoleons in den Jahren 1812 bis 1813 (*Carte figurative des pertes successives en hommes de l'Armée Française dans la campagne de Russie*). Der Visualisierungs-Pionier Edward Tufte bezeichnete sie später als möglicherweise beste statistische Grafik, die je gezeichnet wurde.
*Was im Bild zu sehen ist:* Minard verdichtet **sechs verschiedene Daten-Dimensionen** in einer einzigen, sofort lesbaren zweidimensionalen Darstellung: (1) die **Truppenstärke** über die Breite des Bandes (links beim Überschreiten des Njemen noch 422.000 Soldaten, am Ende nur noch 10.000), (2) die **Marschrichtung** über die Farbe (hellbeige für den Hinmarsch nach Moskau rechts, schwarz für den Rückzug), (3–4) die **geografische Position** (Längen- und Breitengrad samt Flüssen wie der Beresina), sowie im unteren Teil (5) das **Datum** und (6) die gnadenlos fallende **Temperatur** (bis hinab zu $-30^\circ\text{R}$, etwa $-37{,}5^\circ\text{C}$), jeweils per senkrechter Linie direkt mit den Verlusten auf dem Rückzug verknüpft. Ohne ein einziges Wort Pathos erzählt diese Grafik die gesamte Tragödie eines Feldzugs allein durch präzise Daten.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Klassiker II"}
### Sechs Dimensionen in einem Bild: Minards Karte (1869)

![Charles Joseph Minards historische Grafik von 1869 zu Napoleons Rußlandfeldzug 1812 mit Truppenstärke als Bandbreite, Hin- und Rückmarsch in Beige und Schwarz sowie Temperaturverlauf unten](/figures/02-orig-minard.png)

*Abbildung 2: Charles Joseph Minard (1869): Truppenstärke (Bandbreite: 422.000 → 10.000), Hin-/Rückmarsch (Beige/Schwarz), Geografie, Flüsse, Datum und Temperaturkurve in einer einzigen Grafik (Gemeinfrei).*

> **Maßstab für Klarheit:** Gute Visualisierung vereinfacht nicht durch Weglassen wichtiger Realität, sondern durch intelligente visuelle Kodierung.
<!-- notes -->
Die 6 Dimensionen kurz am Bild abfahren: links dickes beiges Band (422.000 Mann), rechts Moskau (100.000), schwarzes Rückzugsband schrumpft bei jedem Kälteeinbruch unten (senkrechte Verbindungslinien zur Temperaturkurve) auf 10.000 zusammen.
:::

### Deskriptive Statistik und warum Kennzahlen allein täuschen

Um tausende oder Millionen Datenzeilen schnell zu überblicken, komprimiert die **deskriptive Statistik** jede numerische Spalte in wenige **Lage- und Streuungsmaße**:

| Kategorie | Kennzahl | Was sie mißt | Empfindlich gegen Ausreißer? |
|---|---|---|---|
| **Lage** | **Mittelwert (Mean)** $\bar{x}$ | Arithmetischer Durchschnitt aller Werte | **Ja, stark!** |
| **Lage** | **Median (50 %-Quantil)** | Wert genau in der Mitte der sortierten Daten | **Nein (robust)** |
| **Lage** | **Modus (Mode)** | Am häufigsten vorkommender Wert | Nein |
| **Lage** | **$p$-Quantile (Q25, Q75)** | Schwellenwerte, unter denen $p\,\%$ der Daten liegen | Nein (robust) |
| **Streuung** | **Spannweite (Range)** | $\max(x) - \min(x)$ | **Ja, extrem!** |
| **Streuung** | **Varianz ($s^2$) & Standardabweichung ($s$)** | Typische quadratische bzw. direkte Abweichung vom Mittelwert | **Ja, stark!** |
| **Streuung** | **Interquartilsabstand (IQR)** | $\text{Q75} - \text{Q25}$ (Breite der mittleren 50 %) | **Nein (robust)** |
| **Form** | **Schiefe (Skewness)** | Asymmetrie der Verteilung (z. B. Einkommen: rechtsschief, Mean > Median) | Ja |

:::slides-only{minutes="4" subtitle="Deskriptive Statistik"}
### Daten komprimieren: Lage- und Streuungsmaße
- **Mittelwert (Mean) vs. Median:** Bei symmetrischen Daten liegen beide nah beieinander; bei schiefen Verteilungen (Einkommen, Immobilienpreise) oder Ausreißern **lügt der Mittelwert**; der Median bleibt stabil.
- **Standardabweichung ($s$) vs. IQR ($\text{Q75}-\text{Q25}$):** Messen, wie breit die Daten streuen; auch hier ist der IQR deutlich robuster gegenüber Extremwerten.
- **Schiefe (Skewness):** Gilt $\text{Mean} > \text{Median}$, zieht ein langer rechter Ausläufer (wenige sehr hohe Werte) den Durchschnitt nach oben (*rechtsschief*).
- **Erster Befehl in Python:** `df.describe(include="all")` liefert alle Grundkennzahlen in einer Zeile.

> **Faustregel:** Geben Sie bei schiefen Daten niemals nur den Mittelwert an, sondern immer Median und Streuung (IQR) dazu [@spiegelhalter2019art].
<!-- notes -->
Das klassische Hörsaal-Beispiel nennen: Betritt ein Milliardär diesen Raum, steigt das Durchschnittseinkommen im Raum auf dutzende Millionen Euro, obwohl sich am Einkommen niemandes etwas geändert hat. Der Median zuckt dabei nicht einmal!
:::

#### Anscombe's Quartet (1973): Der Beweis, warum Sie immer plotten müssen

Können wir uns nach `df.describe()` und einer Korrelationszahl einfach zurücklehnen? Nein! Der Statistiker **Francis J. Anscombe** konstruierte 1973 vier kleine Datensätze mit je elf Wertepaaren, die bis auf mehrere Nachkommastellen **identische statistische Kennzahlen** besitzen [@anscombe1973graphs]: alle vier haben $\bar{x} = 9{,}0$, $\bar{y} = 7{,}50$, eine Standardabweichung von $s_x \approx 3{,}32$ bzw. $s_y \approx 2{,}03$, eine Korrelation von **$r = 0{,}816$** und exakt dieselbe lineare Regressionsgerade $y = 3{,}0 + 0{,}5x$. Erst das Streudiagramm enthüllt, daß nur Datensatz I wirklich linear ist, während Datensatz II eine gekrümmte Parabel bildet, Datensatz III durch einen einzelnen Ausreißer verzerrt wird und Datensatz IV ohne einen einzigen extremen Hebelpunkt bei $x=19$ überhaupt keinen Zusammenhang besitzt!

:::slides-and-book{minutes="3" subtitle="Explorative Datenanalyse"}
### Anscombe's Quartet (1973): Identische Zahlen, vier verschiedene Welten

![Anscombe's Quartet von 1973: Vier völlig unterschiedliche Streudiagramme mit identischem Mittelwert, identischer Standardabweichung und identischer Korrelation r = 0,816](/diagrams/02-anscombe-quartet.drawio.svg)

*Abbildung 3: Anscombe's Quartet (eigene Darstellung mit den exakten Originaldaten aus F. J. Anscombe, 1973 [@anscombe1973graphs]).*

> **Konsequenz für Ihre Praxis:** Verlassen Sie sich niemals blind auf Zusammenfassungs-Kennzahlen; visualisieren Sie Ihre Daten immer zuerst [@anscombe1973graphs]!
<!-- notes -->
Kurz die vier Teilbilder durchgehen: Nur links (I) paßt zur blauen Geraden. II ist nichtlinear, III hat einen Ausreißer, IV ist komplett künstlich durch einen Punkt rechts erzeugt, und alle vier hätten in einer reinen Zahlentabelle exakt identisch ausgesehen!
:::

### Interaktives Experiment: Ausreißer, Mean vs. Median & Anscombe

In diesem interaktiven Experiment testen Sie selbst, wie empfindlich klassische Kennzahlen auf einen einzelnen Datenfehler reagieren: 29 Personen verdienen regulär zwischen 2.150 € und 4.890 €, während Sie das Einkommen der 30. Person per Schieberegler bis auf 250.000 € hochziehen (ähnlich einem Tippfehler mit einer Null zu viel). Beobachten Sie live, wie Mittelwert und Standardabweichung davonschießen, während Median und IQR stabil bleiben; im zweiten Tab können Sie zusätzlich alle vier Datensätze von **Anscombe's Quartet** interaktiv vergleichen.

:::marimo{title="Ausreißer: Mean vs. Median & Anscombe's Quartet" source="/notebooks/marimo/02_eda_ausreisser_korrelation.py" description="Ziehen Sie einen einzelnen Ausreißer nach rechts und vergleichen Sie Mittelwert/Std mit Median/IQR; im zweiten Tab erkunden Sie Anscombe's Quartet."}
:::

:::slides-only{minutes="4" subtitle="Live-Experiment"}
### Live-Demo: Was ein einziger Ausreißer mit dem Mittelwert macht
<iframe src="/marimo/02_eda_ausreisser_korrelation/index.html?embed=slide" title="Live-Demo Ausreißer Mean vs Median und Anscombe Quartet" class="ml-demo-iframe"></iframe>

> **Lerneffekt:** Schon ein einziger Tippfehler in einer Tabelle ruiniert Mittelwert, Standardabweichung und lineare Modelle, falls er in der EDA unentdeckt bleibt.
<!-- notes -->
Im Hörsaal zuerst auf „10× Tippfehler (45.000 €)“ und dann auf „Extrem (200.000 €)“ klicken: Der Median bleibt bei ~3.480 €, während der Mean auf über 10.000 € schießt! Danach kurz Tab 2 (Anscombe I bis IV) durchklicken.
:::

### Explorative Datenanalyse (EDA) und Plot-Auswahl-Kompaß

In der **Explorativen Datenanalyse (EDA)** untersuchen wir Daten systematisch in zwei Stufen: Zuerst **univariat** (jede Spalte einzeln: Verteilung, Lücken, Extremwerte) und anschließend **multivariat** (Zusammenhänge zwischen zwei oder mehr Merkmalen). Die Wahl des passenden Diagrammtyps richtet sich dabei direkt nach den Datentypen Ihrer Variablen:

:::slides-and-book{minutes="3" subtitle="Plot-Auswahl"}
### Plot-Auswahl-Kompaß: Welches Diagramm für welche Frage?

![Plot-Auswahl-Kompaß für numerische, kategorische, zeitliche und multivariate Daten in der Explorativen Datenanalyse](/diagrams/02-plot-auswahl.drawio.svg)

*Abbildung 4: Entscheidungsübersicht für die wichtigsten Diagrammtypen in Matplotlib und Seaborn.*

> **Praxis-Tip:** Nutzen Sie im Alltag `sns.histplot`, `sns.boxplot` und `sns.scatterplot` als schnelle Standardwerkzeuge und vermeiden Sie 3D-Tortendiagramme.
<!-- notes -->
Die sechs Kacheln kurz als Spickzettel für das gesamte Semester vorstellen. Im Notebook können Studierende für sehr schnelle erste Sichten ergänzend interaktive Tools wie PyGWalker nutzen.
:::

### Data Cleaning und Feature Engineering in der Praxis

Reale Rohdaten sehen fast nie so sauber aus wie Lehrbuchtabellen. Ein typischer Kredit-Datensatz aus der Praxis enthält häufig genau jene Fehler, die Sie vor jeder Analyse und jedem Modelltraining systematisch aufspüren müssen:
- **Falsches Trennzeichen beim Einlesen:** Europäische CSV-Dateien trennen Spalten oft mit Semikolon (`;`) statt Komma (`,`), so daß `pd.read_csv(pfad)` zunächst alle Daten in eine einzige Spalte quetscht (Lösung: `sep=";"`).
- **Text in Zahlenspalten:** Einzelne fehlerhafte Einträge wie `"Siebzig"` oder `"Zu viel"` zwingen Python dazu, eine gesamte Zahlenspalte als Text (`object`) einzulesen (Lösung: gezielt prüfen mit `pd.to_numeric(..., errors="coerce")`, Ursache klären und korrigieren oder entfernen).
- **Fehlende Werte (*Missing Values*) & Imputation:** Je nach Ursache löschen (`dropna`), durch robuste Werte wie den **Median** ersetzen (*Imputation*) oder fehlende Angaben als eigene Kategorie (`"unbekannt"`) sichtbar behalten.
- **Duplikate & offensichtliche Ausreißer:** Doppelte Zeilen entfernen (`drop_duplicates()`) und unplausible Extremwerte (etwa ein Tippfehler-Einkommen von `3,365 Billionen Euro` statt `3.365 Euro`) prüfen, bevor sie jede Statistik verzerren.
- **Feature Engineering (neue Merkmale erzeugen):** Oft wird ein Muster erst sichtbar, wenn Sie vorhandene Spalten klug umformen, etwa eine Songdauer von Millisekunden in Minuten umrechnen, aus einer feinen Darlehenshöhe sinnvolle **Darlehensklassen** bilden oder aus `sibsp` + `parch` im Titanic-Datensatz die **Familiengröße** berechnen.

:::slides-only{minutes="3" subtitle="Praxis · Datenaufbereitung"}
### Data Cleaning & Feature Engineering: Die 5 häufigsten Stolpersteine
- **Einlesefehler:** Falsches Trennzeichen (`;` statt `,`) oder fehlerhafte Spaltenköpfe → `pd.read_csv(..., sep=";")`.
- **Versteckte Textwerte:** Ein einzelnes `"Siebzig"` macht eine ganze Zahlenspalte zu Text → `pd.to_numeric(..., errors="coerce")`.
- **Fehlende Werte & Duplikate:** Bewußt entscheiden zwischen Löschen (`dropna`), robuster **Imputation** (z. B. Median) oder eigener Kategorie.
- **Ausreißer prüfen:** Echter Extremfall (behalten/robust modellieren) vs. offensichtlicher Meß-/Tippfehler (korrigieren/entfernen).
- **Feature Engineering:** Fachlich sinnvolle neue Spalten bauen (z. B. Dauer in Minuten, Alters- oder Darlehensklassen).

> **Wichtige Warnung (Ausblick VL 6):** Wenn Sie fehlende Werte später für ML imputieren, berechnen Sie Median/Mittelwert **nur** auf den Trainingsdaten (sonst *Data Leakage*)!
<!-- notes -->
Die realen Beispiele aus dem Loan-Notebook („Siebzig“, „Zu viel“, Einkommen 3.365.000.000.000) kommen bei Studierenden extrem gut an, weil genau solche Fehler im echten Leben passieren.
:::

### Drei typische systematische Fallstricke in der Datenanalyse

Über fehlerhafte Grafiken und Scheinkorrelationen hinaus gibt es zwei besonders tückische strukturelle Fallen, die selbst erfahrene Teams täuschen:

1. **Survivorship Bias (Überlebensverzerrung: Was in den Daten *fehlt*):**
   Im Zweiten Weltkrieg untersuchte die US-Luftwaffe die Einschußlöcher zurückgekehrter Bomber, um die am häufigsten getroffenen Stellen (Flügel und Rumpf) stärker zu panzern. Der Statistiker **Abraham Wald (1943)** erkannte den fatalen Denkfehler: Die Stichprobe enthielt **nur Flugzeuge, die es lebend zurückgeschafft hatten**! Dort, wo kaum Treffer gezählt wurden (Motoren und Cockpit), überlebten die Maschinen einen Treffer schlicht nicht und fehlten deshalb im Datensatz. Genau derselbe *Survivorship Bias* verzerrt heute zahllose Analysen: Wer nur erfolgreiche Startups untersucht, übersieht hunderte gescheiterte mit derselben Strategie; wer in einer psychologischen Längsschnittstudie nur Teilnehmende auswertet, die bis zum Schluß durchhielten (*Dropout*), verzerrt den Therapieerfolg dramatisch.
2. **Simpson's Paradox (Trendumkehr durch Aggregation):**
   1973 geriet die University of California, Berkeley in den Verdacht systematischer Diskriminierung, weil insgesamt **44 % der männlichen**, aber nur **35 % der weiblichen** Bewerberinnen zu den Graduiertenprogrammen zugelassen wurden. **Peter J. Bickel, Eugene A. Hammel und J. William O'Connell** untersuchten die Daten 1975 in *Science* nach einzelnen Fachbereichen getrennt und fanden ein verblüffendes Ergebnis [@bickel1975sex]: Innerhalb der einzelnen Fachbereiche wurden Frauen **nicht** benachteiligt, sondern im gewichteten Durchschnitt sogar leicht häufiger zugelassen! Der scheinbare Gesamteffekt entstand allein dadurch, daß sich Frauen überproportional häufig auf besonders stark umkämpfte Fachbereiche mit sehr niedrigen Zulassungsquoten (für alle Geschlechter) beworben hatten. Sobald man eine verdeckte Gruppierungsvariable ignoriert, kann eine aggregierte Tabelle das genaue Gegenteil der Teilgruppen zeigen.

:::slides-only{minutes="4" subtitle="Systematische Schwächen"}
### Zwei unterschätzte Daten-Fallen: Survivorship Bias & Simpson's Paradox
<div class="ml-cols">
<div class="ml-card">
<strong>1. Survivorship Bias (Abraham Wald, 1943)</strong>
<ul>
<li><strong>Bomber-Beispiel:</strong> Nur <em>zurückgekehrte</em> Flugzeuge landen im Datensatz; fehlende Treffer an Motoren zeigen die tödlichsten Stellen!</li>
<li><strong>Heute:</strong> Nur überlebende Startups, aktive Fonds oder Studien-Absolventen auswerten.</li>
<li><strong>Gegenmaßnahme:</strong> Immer fragen: <em>Wer oder was fehlt in meinen Daten?</em></li>
</ul>
</div>
<div class="ml-card">
<strong>2. Simpson's Paradox (UC Berkeley, 1975)</strong>
<ul>
<li><strong>Gesamtzahlen:</strong> 44 % Zulassung Männer vs. 35 % Frauen [@bickel1975sex].</li>
<li><strong>Nach Fachbereich:</strong> Kein Nachteil für Frauen, im Schnitt sogar leichte Tendenz zugunsten von Frauen!</li>
<li><strong>Ursache:</strong> Bewerbung auf unterschiedlich kompetitive Fachbereiche (Confounder).</li>
<li><strong>Gegenmaßnahme:</strong> Immer nach relevanten Untergruppen aufschlüsseln!</li>
</ul>
</div>
</div>

> **Zentrale Erkenntnis:** Die gefährlichsten Fehler einer Datenanalyse stehen selten als Fehlermeldung in Python, sondern stecken in fehlenden Daten und falschen Aggregationen.
<!-- notes -->
Beide Geschichten dauern zusammen 3 Minuten und bleiben Studierenden jahrelang im Gedächtnis! Bei Simpson's Paradox kurz die Brücke zu Vorlesung 9 (Fairness & Bias) schlagen.
:::

:::vertiefung{title="Vertiefung 1: Datenmanagement at Scale (Relationale DB, Data Warehouse, NoSQL & ETL)"}
In kleinen Übungsprojekten liegen Daten als einzelne `.csv`-Datei vor. In Unternehmen und Forschungsverbünden stammen Daten aus dutzenden operativen Quellen (Webshops, Sensoren, CRM-Systeme, Apps) und werden über **ETL-Pipelines** (*Extract, Transform, Load*) zusammengeführt:

1. **Relationale Datenbanken (SQL, z. B. PostgreSQL):** Speichern streng strukturierte Tabellen mit festen Beziehungen über Primär- und Fremdschlüssel (z. B. `Studierende` ↔ `Vorlesungen`). Ideal für konsistente Transaktionen (Bankbuchungen, Bestellungen).
2. **Data Warehouses & Star Schema (z. B. BigQuery, Snowflake, Redshift):** Optimiert für analytische Großabfragen über Jahre hinweg. Im sogenannten **Star Schema** steht in der Mitte eine sehr große **Faktentabelle** (z. B. jede einzelne Verkaufstransaktion mit Betrag und Menge), umgeben von kleineren **Dimensionstabellen** (Zeit, Produkt, Filiale, Kunde).
3. **Nicht-relationale Datenbanken (NoSQL):** Verzichten auf starre Tabellen für extreme Skalierung oder flexible Strukturen; etwa *Key-Value-Stores* (Redis für schnelle Caches), *Dokumentendatenbanken* (MongoDB für JSON-Daten), *Wide-Column-Stores* (Cassandra) oder *Graphdatenbanken* (Neo4j für soziale Netzwerke).
4. **ETL / ELT-Prozeß:** Rohdaten werden zunächst unverändert aufgenommen (*Ingest / Raw Storage*), anschließend bereinigt, angereichert und zusammengeführt (*Transform / Enrich*) und schließlich für Analyse und ML bereitgestellt (*Prepared Storage*).
:::

:::vertiefung{title="Vertiefung 2: Wichtige statistische Verteilungen & was ein p-Wert wirklich bedeutet"}
Viele statistische Verfahren und ML-Verlustfunktionen bauen auf wenigen Grundverteilungen auf (ausführliche Formeln finden Sie in [Anhang B: Mathematik](/anhang-b-mathematik/)):
- **Normalverteilung (Gauß-Glockenkurve):** Entsteht häufig, wenn sich viele kleine, unabhängige Einflüsse addieren (z. B. Körpergröße, Meßfehler). Symmetrisch um den Mittelwert $\mu$; rund 68 % aller Werte liegen innerhalb von $\mu \pm 1\sigma$, rund 95 % innerhalb von $\mu \pm 2\sigma$.
- **Poisson-Verteilung:** Modelliert die Anzahl seltener, unabhängiger Ereignisse in einem festen Zeit- oder Raumintervall (z. B. Anrufe pro Minute in einer Hotline, Serverausfälle pro Woche).
- **Exponentialverteilung:** Beschreibt die Wartezeit bis zum nächsten Ereignis (z. B. Zeit bis zum nächsten Maschinenausfall).
- **Gesetz der großen Zahlen:** Je größer eine zufällige Stichprobe $n$, desto verläßlicher nähert sich der empirische Stichprobenmittelwert dem wahren Erwartungswert an. Kleine Stichproben (z. B. $n = 10$ Münzwürfe) schwanken stark!

**Kurze Einordnung zum $p$-Wert beim Hypothesentesten:** Wenn Sie zwei Gruppen vergleichen (z. B. Klickrate Version A vs. B), prüft ein statistischer Test die **Nullhypothese** $H_0$ („Es gibt in Wahrheit keinen Unterschied“). Der **$p$-Wert** gibt an, *wie wahrscheinlich ein mindestens so extremes Datenmuster wäre, falls $H_0$ wahr ist*. Ein kleiner $p$-Wert (z. B. $p < 0{,}05$) spricht gegen Zufall; er ist jedoch **kein** Beweis für praktische Bedeutsamkeit (bei $n = 100.000$ wird selbst ein winziger, irrelevanter Unterschied „statistisch signifikant“) und ersetzt keine Prüfung auf Confounder [@spiegelhalter2019art].
:::

---

## Case Study: 90.000 Songs auf Spotify

*Stufe 2: Anwendung in der Praxis*

:::slides-only{layout="section" minutes="1"}
# Case Study
## Explorative Datenanalyse von 90.000 Spotify-Songs
:::

Wenden wir nun alle fünf Schritte unseres Data-Science-Workflows auf einen echten, interdisziplinär leicht zugänglichen Datensatz an: rund **90.000 Songs aus Spotify** (öffentlicher Kaggle-Datensatz `spotify-tracks-dataset`) mit Metadaten wie Künstler, Album, Genre und **Popularität** (`0` bis `100`) sowie automatisch berechneten Audio-Merkmalen wie `danceability` (Tanzbarkeit), `energy`, `loudness`, `tempo` (BPM), `duration_ms` (Länge in Millisekunden) und `instrumentalness` (Anteil ohne Gesang).

### Schritt 1 & 2: Fragestellungen, 4 Hypothesen und Datenbeschaffung

Statt ziellos Grafiken zu erzeugen, formulieren wir vorab **vier konkrete, widerlegbare Hypothesen**:
- **Hypothese 1:** Unter den 10 beliebtesten Liedern ist das Genre *Pop* am häufigsten vertreten.
- **Hypothese 2:** Es gibt einen deutlichen linearen Zusammenhang zwischen Popularität, Songlänge (`duration_ms`) und Tempo (`tempo`).
- **Hypothese 3:** Einzelne Audio-Merkmale (wie `danceability` oder `energy`) korrelieren sehr stark mit der Popularität.
- **Hypothese 4:** Rein instrumentale Stücke (`instrumentalness`) zeigen eine starke statistische Abhängigkeit von der Popularität.

:::slides-only{minutes="3" subtitle="Case Study Spotify · Schritt 1 & 2"}
### Fragestellung, 4 Hypothesen & Datenstruktur (Spotify)
- **Datensatz:** ~90.000 Spotify-Songs mit 20 Spalten (u. a. `artists`, `track_genre`, `popularity` 0–100, `danceability`, `energy`, `tempo`, `duration_ms`, `instrumentalness`).
- **Hypothese 1:** In den Top-10-Songs dominiert das Genre *Pop*.
- **Hypothese 2:** Popularität hängt deutlich mit Songlänge und Tempo zusammen.
- **Hypothese 3:** Bestimmte Audio-Features bestimmen die Popularität sehr stark.
- **Hypothese 4:** Zwischen `instrumentalness` und `popularity` besteht ein starker Zusammenhang.

> **Wichtig:** Jede dieser vier Hypothesen läßt sich klar durch Zahlen und Grafiken bestätigen oder widerlegen!
<!-- notes -->
Kurz im Hörsaal abstimmen lassen, welche der 4 Hypothesen die Studierenden vorab für wahr halten; besonders bei Hypothese 1 und 3 sind die meisten später überrascht!
:::

### Schritt 3: Deskriptive Analyse, Data Cleaning und Feature Engineering

Der folgende kompakte Python-Ausschnitt zeigt den typischen Einstieg mit `pandas`: Einlesen, Prüfen der Kennzahlen (`describe`), Bereinigen überflüssiger Indexspalten und Duplikate sowie ein erstes **Feature Engineering** (Umrechnung der Songdauer in besser lesbare Minuten):

```python
import pandas as pd

# 1. Rohdaten einlesen & ersten Überblick verschaffen
df = pd.read_csv("spotify_tracks.csv")
print(df.shape)
print(df.describe(include="all"))

# 2. Data Cleaning: technische Indexspalte & echte Duplikate entfernen
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.dropna(subset=["artists", "track_name"])
df = df.drop_duplicates(subset=["track_id"])

# 3. Feature Engineering: Millisekunden -> lesbare Minuten
df["duration_min"] = df["duration_ms"] / 60_000

# 4. Korrelation aller numerischen Merkmale mit der Popularität prüfen
corr_pop = df.corr(numeric_only=True)["popularity"].drop("popularity")
print(corr_pop.sort_values())
```

Schon beim ersten `df.describe()` fallen drei reale Datenprobleme auf, die ohne EDA übersehen würden: (1) Eine technische Spalte `Unnamed: 0` ist nur ein gespeicherter Zeilenindex ohne Informationswert; (2) dieselbe `track_id` taucht mehrfach unter verschiedenen Genres auf (Duplikate würden Mittelwerte und Top-10-Listen verzerren!); (3) zahlreiche Songs haben `popularity == 0`, was nicht zwingend „schlecht“, sondern oft schlicht „neu oder kaum gestreamt“ bedeutet.

:::slides-only{minutes="3" subtitle="Case Study Spotify · Schritt 3"}
### Deskriptive Analyse, Cleaning & Feature Engineering
- **Erster Check (`df.describe()`):** Zeigt sofort Skalen, fehlende Werte (`artists`, `track_name`) und Schiefe (viele Songs mit `popularity = 0`).
- **Data Cleaning:** Unnötige Indexspalte `Unnamed: 0` löschen; doppelte `track_id`-Einträge (gleicher Song in mehreren Genres) bereinigen!
- **Feature Engineering:** `duration_ms` in lesbare `duration_min` umrechnen; bei Bedarf Popularitätsklassen (*Nische*, *Mittel*, *Hit*) bilden.
- **Visuelle Exploration:** Histogramme für Verteilungen, Korrelations-Heatmap für Zusammenhänge (mit Matplotlib, Seaborn oder PyGWalker).

> **Praxis-Aha:** Ohne das Bereinigen doppelter `track_id`-Zeilen taucht derselbe Hit gleich dreimal in den Top 10 auf!
<!-- notes -->
Die Duplikat-Falle bei Spotify betonen: Viele Kaggle-Datensätze enthalten denselben Song unter „pop“, „dance“ und „edm“. Wer nicht nach `track_id` dedupliziert, verfälscht jede Auswertung.
:::

### Schritt 4 & 5: Ergebnisse der 4 Hypothesen und kritische Einordnung

Wertet man die bereinigten Daten über Balkendiagramme, eine Korrelations-Heatmap und den linearen Korrelationskoeffizienten nach Pearson aus, ergibt sich ein überraschend nüchternes und lehrreiches Bild:

| Hypothese | Empirischer Befund im Spotify-Datensatz | Urteil |
|---|---|---|
| **H1:** *Pop* dominiert die Top 10 | Pop ist zwar stark vertreten, teilt sich die Spitze jedoch mit *Dance*, *Latin* und *Hip-Hop* (und hängt zudem von Mehrfach-Genre-Zuordnungen ab). | **Teilweise bestätigt** |
| **H2:** Popularität hängt mit Länge & Tempo zusammen | Die linearen Korrelationen zwischen `popularity`, `duration_ms` und `tempo` liegen alle nahe $0$ ($|r| < 0{,}05$). | **Widerlegt** |
| **H3:** Einzelne Audio-Features erklären Popularität stark | Selbst die stärksten einzelnen Merkmale (`loudness`, `danceability`, `instrumentalness`) erreichen nur schwache Einzelkorrelationen ($|r| \approx 0{,}05\text{ bis }0{,}10$). | **Widerlegt** |
| **H4:** Starker Zusammenhang `instrumentalness` ↔ `popularity` | Die Korrelation beträgt lediglich $r \approx -0{,}095$ (sehr schwache negative Tendenz: rein instrumentale Stücke sind im Schnitt leicht seltener ganz oben, aber längst keine klare Regel). | **Widerlegt** |

**Warum dieses „negative“ Ergebnis für Data Science und ML extrem wertvoll ist:** Genau hier zeigt sich der Sinn systematischer Hypothesenprüfung! Ein rein einzelnes Audio-Merkmal wie Tempo oder Lautstärke reicht nicht aus, um einen Hit vorherzusagen. Hit-Erfolg hängt von **nichtlinearen Kombinationen** vieler Merkmale und vor allem von **externen Faktoren** ab, die in dieser Tabelle gar nicht enthalten sind (Marketingbudget, Bekanntheit der Künstlerin, virale TikTok-Trends, Playlist-Platzierung). Ein gutes Data-Science-Projekt verschweigt dieses Ergebnis nicht, sondern kommuniziert klar: *Mit diesen Audio-Features allein läßt sich Popularität nur sehr schwach vorhersagen; für bessere Prognosen brauchen wir zusätzliche Datenquellen (zurück zu Schritt 2!).*

:::slides-only{minutes="4" subtitle="Case Study Spotify · Schritt 4 & 5"}
### Ergebnisse der 4 Spotify-Hypothesen
- **H1 (Pop in Top 10):** *Teilweise bestätigt*: stark vertreten, aber geteilt mit Dance/Latin/Hip-Hop.
- **H2 (Länge & Tempo):** *Widerlegt*: Korrelationen nahe $0$ ($|r| < 0{,}05$).
- **H3 (Starke Einzel-Features):** *Widerlegt*: kein einzelnes Audio-Feature erklärt Hits stark ($|r| \le 0{,}10$).
- **H4 (Instrumentalness):** *Widerlegt*: nur sehr schwache negative Korrelation ($r \approx -0{,}095$).
- **Schlußfolgerung:** Audio-Merkmale allein genügen nicht; zentrale Treiber (Marketing, Bekanntheit, Trends) fehlen im Datensatz → **zurück zu Schritt 2!**

> **Kernlektion:** Eine widerlegte Hypothese schützt vor sinnlosen ML-Modellen und zeigt präzise, welche Daten noch fehlen.
<!-- notes -->
Diesen Punkt feiern! Viele Studierende denken, ein gutes Projekt müsse „starke Korrelationen“ finden. In Wahrheit ist das ehrliche Widerlegen einer falschen Vermutung eine der wichtigsten Fähigkeiten in Wissenschaft und Wirtschaft.
:::

*(Hinweis für das Selbststudium: Ein zweites, durchgängiges Referenz-Fallbeispiel auf dem **Titanic-Datensatz**, das den gesamten Bogen von multivariater Data-Science-Exploration über Feature Engineering bis zu den Machine-Learning-Modellen aus Akt II schlägt, stellen wir gesondert im Anhang bereit.)*

---

## Zusammenfassung und Ausblick

*Stufe 1 bis 3: Transfer, Selbsttest und Perspektive*

### Praxis-Checkliste: 5 Fragen für jede Datenanalyse

1. **Ist meine Frage falsifizierbar?** Weiß ich vorab, welches Ergebnis meine Hypothese widerlegen würde?
2. **Wer oder was fehlt in den Daten?** Habe ich auf *Survivorship Bias*, Auswahlfehler und Duplikate geprüft?
3. **Habe ich die Daten geplottet?** Verlasse ich mich nicht blind auf `mean`, `std` und `corr` (*Anscombe's Quartet*)?
4. **Sind meine Achsen und Maßstäbe ehrlich?** Beginnen Balken bei 0, und vermeide ich manipulierte Doppel-Y-Achsen?
5. **Habe ich nach Untergruppen geprüft?** Könnte ein *Confounder* (Eiscreme/Ertrinken) oder *Simpson's Paradox* (UC Berkeley) den Gesamttrend verzerren?

### Selbsttest und Übungen

Prüfen Sie Ihr Verständnis entlang der drei Schwierigkeitsstufen:

- **Stufe 1 (Verständnis):**
  1. Erklären Sie in eigenen Worten, was Drew Conway in seinem Data-Science-Venn-Diagramm als **„Danger Zone!“** bezeichnet und warum diese Gefahr durch moderne KI-Codegeneratoren sogar noch relevanter geworden ist.
  2. Warum ist der **Median** bei Einkommens- oder Immobilienpreisdaten meist aussagekräftiger als der **Mittelwert (Mean)**?
  3. Nennen Sie ein eigenes Beispiel aus Ihrem Studienfach für **Korrelation ≠ Kausalität** und benennen Sie die zugehörige Störvariable (*Confounder*).
- **Stufe 2 (Anwendung):**
  4. Öffnen Sie das interaktive Marimo-Experiment (`02_eda_ausreisser_korrelation.py`) im Abschnitt *Detaillierung*. Stellen Sie den Ausreißer auf `45.000 €` (10× Tippfehler) ein: Um wie viel Euro steigt der Mittelwert, und um wie viel Euro verändert sich der Median?
  5. Welche Diagrammart wählen Sie nach dem Plot-Auswahl-Kompaß für folgende Fragen: (a) Verteilung der Prüfungsnoten eines Kurses, (b) Zusammenhang zwischen Werbebudget und Umsatz, (c) Vergleich der Schlafdauer zwischen drei Studiengängen?
- **Stufe 3 (Vertiefung & kritische Analyse):**
  6. Ein Online-Shop stellt fest, daß Kundinnen und Kunden, die den kostenpflichtigen Premium-Versand nutzen, im Schnitt doppelt so viel ausgeben wie Standard-Kunden. Die Geschäftsführung schlägt vor, allen Nutzenden den Premium-Versand gratis freizuschalten, um den Umsatz zu verdoppeln. Welche **zwei** systematischen Denkfehler (aus dieser Vorlesung) könnten dieser Annahme zugrunde liegen, und wie würden Sie die Hypothese stattdessen verläßlich prüfen?

:::vertiefung{title="Lösungshinweise zum Selbsttest"}
1. **Danger Zone (Drew Conway):** Sie liegt im Schnittbereich aus Programmierkenntnissen und Domänenwissen *ohne* statistisches Verständnis. Da LLMs heute in Sekunden lauffähigen Code erzeugen, ist die Hürde für „technisch funktionierende, aber statistisch falsche“ Analysen (Scheinkorrelationen, p-Hacking, übersehene Biases) niedriger als je zuvor.
2. **Median vs. Mean:** Einkommen und Immobilienpreise sind stark *rechtsschief* (wenige extrem hohe Werte ziehen den Mittelwert nach oben). Der Median markiert exakt die Mitte (50 % verdienen weniger, 50 % mehr) und bleibt gegen einzelne Extremwerte robust.
3. **Korrelation ≠ Kausalität (Beispiele):** In der Psychologie korrelieren oft Bildschirmzeit und schlechtere Noten, wobei familiäre Rahmenbedingungen oder Schlafmangel als Confounder wirken können; in der BWL korrelieren hohe Werbeausgaben im Dezember mit hohen Umsätzen, wobei das Weihnachtsgeschäft der gemeinsame Auslöser ist.
4. **Marimo-Experiment:** Bei einem einzelnen 10×-Tippfehler (`45.000 €`) springt der Mittelwert von rund `3.520 €` auf etwa `4.880 €` (+1.360 €!), während der Median stabil bei rund `3.480 €` bleibt.
5. **Plot-Auswahl:** (a) Histogramm oder Boxplot (1 numerische Variable), (b) Streudiagramm / Scatterplot (2 numerische Variablen), (c) gruppierter Boxplot oder Violinplot (Kategorie × numerische Variable).
6. **Online-Shop-Szenario:** Erstens liegt wahrscheinlich **umgekehrte Kausalität / Selbstselektion** vor (wer ohnehin viel bestellt, bucht den Premium-Versand; der Versand *verursacht* nicht den hohen Warenkorb). Zweitens kann ein **Confounder** (z. B. Haushaltseinkommen oder Bestandskunden-Status) beide Größen treiben. *Verläßliche Prüfung:* Ein kontrolliertes **randomisiertes A/B-Experiment**, bei dem eine zufällig ausgewählte Testgruppe den Gratis-Premium-Versand erhält und gegen eine Kontrollgruppe verglichen wird.
:::

### Ausblick (über Vorlesungsniveau hinaus)

Zwei Forschungs- und Praxisbereiche knüpfen unmittelbar an diese Vorlesung an. Erstens liefert die **Kausale Inferenz (*Causal Inference*)** das methodische Werkzeug, um von bloßen Korrelationen zu echten Ursache-Wirkungs-Aussagen zu gelangen: über randomisierte kontrollierte Experimente (**A/B-Tests**), natürliche Experimente sowie grafische **Kausalgraphen (Directed Acyclic Graphs, DAGs)**, mit denen Confounder systematisch kontrolliert werden. Zweitens wandelt sich das moderne Data Engineering rasant: Statt schwerfälliger Großcluster verarbeiten spaltenorientierte Werkzeuge wie **DuckDB** oder **Polars** heute Millionen Zeilen auf einem einzigen Laptop in Sekundenbruchteilen, während Unternehmen strukturierte Tabellen und unstrukturierte Rohdaten zunehmend in **Lakehouse-Architekturen** vereinen.

In **Vorlesung 3 (Unüberwachtes Lernen: Muster, Anomalien & Embeddings)** vollziehen wir den ersten großen Schritt von der menschlichen Datenanalyse zum maschinellen Lernen: Alles, was Sie heute noch mühsam von Hand in Plots gesucht haben (Gruppen, Ausreißer und Ähnlichkeiten), übernimmt nächste Woche erstmals der **Algorithmus selbständig** und ganz ohne vorgegebene Zielwerte.

:::slides-only{minutes="3" subtitle="Ausblick & Vorschau auf Vorlesung 3"}
### Ausblick & Nächste Woche (Vorlesung 3)
<div class="ml-cols">
<div class="ml-card">
<strong>Über Vorlesungsniveau hinaus</strong>
<ul>
<li><strong>Kausale Inferenz:</strong> Randomisierte A/B-Tests &amp; Kausalgraphen (DAGs) trennen echte Ursachen von Confoundern.</li>
<li><strong>Moderne Data-Tools:</strong> DuckDB, Polars &amp; Lakehouse-Architekturen beschleunigen Analysen drastisch.</li>
<li><strong>Referenz-Anhang:</strong> Durchgängiges Titanic-Fallbeispiel &amp; Python-Einstieg in <em>Anhang A</em>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche: Unüberwachtes Lernen</strong>
<ul>
<li><strong>Vom Menschen zur Maschine:</strong> Algorithmen finden erstmals selbständig Muster, ganz ohne Labels $y$.</li>
<li><strong>Anomalieerkennung:</strong> Isolation Forest spürt Ausreißer automatisch auf.</li>
<li><strong>Clustering:</strong> K-Means gruppiert ähnliche Fälle (z. B. Kundensegmente).</li>
<li><strong>Embeddings:</strong> Wie Spotify 100 Mio. Songs als Vektoren im Raum vergleichbar macht!</li>
</ul>
</div>
</div>

> **Nächste Woche (Vorlesung 3):** Was wir heute noch von Hand in Plots gesucht haben, entdeckt erstmals die Maschine selbständig.
<!-- notes -->
Den Bogen sauber spannen: In VL 2 war der Mensch der Mustererkenner; ab VL 3 (Unsupervised Learning) übernimmt die Maschine erstmals Muster, Ausreißer und Ähnlichkeiten, am direkten Übergang zu Spotify-Embeddings!
:::

---

## Literatur und weitere Links

### Verifizierte Quellen (IEEE)

<!-- bibliography -->

**Leseempfehlungen zur Einordnung:**
- **Grundlagen & Leitbild:** *Donoho (2017)* [@donoho2017fifty] liefert den klarsten historischen und methodischen Gesamtüberblick, was Data Science als Wissenschaft ausmacht; *Spiegelhalter (2019)* [@spiegelhalter2019art] erklärt statistisches Denken, Unsicherheit und Hypothesenprüfung ohne unnötigen Formelballast für alle Fachrichtungen.
- **Lehrbuch-Anker für den gesamten Kurs:** *James, Witten, Hastie, Tibshirani & Taylor (2023, ISLP)* [@james2023islp] ist als kostenloses PDF auf `statlearning.com` verfügbar und begleitet Sie mit Python-Beispielen durch den gesamten Kurs.
- **Visualisierung & Kausalitäts-Klassiker:** *Anscombe (1973)* [@anscombe1973graphs] (nur fünf Seiten lang, Pflichtlektüre zur Bedeutung von Grafiken!), *Cleveland & McGill (1984)* [@cleveland1984graphical] (warum Balken Kreisen überlegen sind) und *Bickel, Hammel & O'Connell (1975)* [@bickel1975sex] (das klassische *Science*-Paper zu Simpson's Paradox in Berkeley).

### Weitere Links

- [An Introduction to Statistical Learning (ISLP, kostenloses E-Book & Python-Labs)](https://www.statlearning.com/): Offizielle Buchseite von James, Witten, Hastie, Tibshirani & Taylor.
- [From Data to Viz](https://www.data-to-viz.com/): Interaktiver Entscheidungsbaum zur Auswahl des passenden Diagrammtyps inkl. Warnungen vor typischen Grafik-Fehlern.
- [Spurious Correlations (Tyler Vigen)](https://www.tylervigen.com/spurious-correlations): Anschauliche Sammlung absurder Scheinkorrelationen zum Trainieren des kritischen Blicks.
- [Seaborn Plot-Galerie](https://seaborn.pydata.org/examples/index.html): Kopierbare Python-Beispiele für Histogramme, Boxplots, Violinplots, Scatterplots und Heatmaps.
- [Anhang A: Python, Notebooks & Marimo](/anhang-a-python-marimo/): Kompakter Einstieg für alle, die `pandas` und Notebooks Schritt für Schritt üben möchten.
