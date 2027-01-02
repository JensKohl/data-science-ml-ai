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

In [Vorlesung 01](/01-einfuehrung-und-uebersicht/) haben Sie gesehen, wie moderne Machine-Learning-Systeme Milliarden Beiträge in Millisekunden sortieren und warum Daten eine der vier Grundvoraussetzungen moderner KI bilden. Bevor jedoch ein einziger Lernalgorithmus trainiert wird, steht eine mindestens ebenso anspruchsvolle menschliche Aufgabe: **aus rohen, oft unvollständigen oder fehlerhaften Daten systematisch Muster zu entdecken, tragfähige Hypothesen zu formulieren und diese kritisch zu verifizieren.** Genau das ist der Kern von **Data Science**.

In der Fachliteratur gibt es mehrere einflußreiche Definitionen dieses jungen Feldes:
- **David Donoho (Stanford, 2017)** beschreibt Data Science in seinem vielzitierten Grundlagenartikel *50 Years of Data Science* als eigenständige Wissenschaft des Lernens aus Daten (*„The would-be notion takes data science as the science of learning from data, with all that this entails.“*, D. Donoho, 2017, Abschnitt 3 [@donoho2017fifty]). Er gliedert das Feld in sechs Arbeitsbereiche: Datenaufbereitung und Erkundung, Datenrepräsentation und Transformation, Rechnen mit Daten, Datenmodellierung, Datenvisualisierung und Präsentation sowie die Reflexion der eigenen Methodik.
- **John W. Tukey (1977)** prägte bereits Jahrzehnte zuvor den Begriff der *Explorativen Datenanalyse (EDA)* als systematische wissenschaftliche Detektivarbeit am Rohmaterial (*„Exploratory data analysis is detective work“*, J. W. Tukey, *Exploratory Data Analysis*, 1977, Kap. 1, S. 1 [@tukey1977eda]).
- **Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani und Jonathan Taylor (*An Introduction to Statistical Learning*, ISLP, 2023)** definieren das zugehörige methodische Fundament gleich im ersten Satz ihres Lehrbuchs (*„Statistical learning refers to a vast set of tools for understanding data.“*, Kap. 1, S. 1 [@james2023islp]) und unterscheiden zwei komplementäre Ziele: das **Verstehen von Zusammenhängen (*Inference*)**, bei dem Menschen Ursachen und Strukturen aufdecken, und das **Vorhersagen neuer Fälle (*Prediction*)**, das den Schwerpunkt der späteren Machine-Learning-Wochen bildet.

Im Alltag und im Studium begegnet Ihnen diese Kompetenz überall: wenn Sie eine psychologische Umfrage auswerten, Umsatzzahlen eines Unternehmens prüfen, wissenschaftliche Studien auf versteckte Störfaktoren hinterfragen oder erkennen, ob eine Grafik in den Abendnachrichten einen echten Trend zeigt oder den Maßstab verzerrt. Ohne saubere Data Science gilt für jedes spätere ML-Modell das Prinzip *Garbage in, garbage out*.

:::slides-only{minutes="3" subtitle="Motivation & Einordnung"}
### Warum Data Science vor Machine Learning kommt
- **Was ist Data Science?**
  - **D. Donoho (2017, Abschn. 3):** *„The would-be notion takes data science as the science of learning from data, with all that this entails.“* [@donoho2017fifty]
  - **J. W. Tukey (1977, Kap. 1, S. 1):** *„Exploratory data analysis is detective work“* (numerische, zählende und grafische Detektivarbeit) [@tukey1977eda]
  - **G. James et al. (2023, ISLP, Kap. 1, S. 1):** *„Statistical learning refers to a vast set of tools for understanding data.“* (Ziele: *Inference* & *Prediction*) [@james2023islp]
- **Brücke aus VL 1:** Kein ML-Modell rettet fehlerhafte, verzerrte oder mißverstandene Rohdaten (*Garbage in, garbage out*).

> **Leitidee:** Data Science übersetzt vage Vermutungen in prüfbare Hypothesen und belastbare Evidenz.
<!-- notes -->
Direkt an Vorlesung 1 anknüpfen: In VL 1 haben wir das große Ganze gesehen; heute gehen wir bewußt an den Anfang jeder Pipeline. Die drei Originalzitate mit exakten Quellen zeigen, wie sich Data Science über Jahrzehnte geformt hat.
:::

Nach diesem zweiten Kapitel können Sie:
1. Data Science fachlich einordnen und den **5-Schritte-Data-Science-Workflow** (Harvard CS109 nach Blitzstein & Pfister sowie Protopapas, Rader & Tanner) mit der iterativen **Build–Measure–Learn-Schleife** (nach Eric Ries) anwenden.
2. Datentypen und zentrale **Datenqualitätskriterien** (Auswahl aus den 15 Dimensionen nach Wang & Strong / DGIQ) benennen sowie typische Rohdatenfehler in Python bereinigen.
3. Irreführende Grafiken, **Scheinkorrelationen**, **Confounder**, **Survivorship Bias** und **Simpson's Paradox** sicher entlarven.
4. Kennzahlen der **deskriptiven Statistik** korrekt interpretieren und anhand von **Anscombe's Quartet** begründen, warum Visualisierung unverzichtbar ist.
5. Am Beispiel von **90.000 Spotify-Songs** eine Hypothese Schritt für Schritt mit Grafik und statistischem Test verifizieren oder widerlegen.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## Data Science, 5-Schritte-Workflow, Hypothesen & Datenqualität
:::

### Was macht Data Science interdisziplinär?

Data Science ist kein reines Informatik- und kein reines Statistikfach. Bereits 2010 faßte **Drew Conway** (*„The Data Science Venn Diagram“* [@conway2010venn]) diese Erkenntnis prägnant zusammen (Abbildung 1): Echte Data Science entsteht erst im Schnittpunkt dreier Kompetenzen, nämlich **Programmier- und Werkzeugkenntnissen (*Hacking Skills*)**, **Mathematik- und Statistikverständnis (*Math & Statistics Knowledge*)** sowie **inhaltlichem Fachwissen (*Substantive Expertise*)**.

**Hintergrund und Erklärung der Grafik:** Drew Conway entwarf dieses Diagramm ursprünglich als Blog-Skizze für die frühe Data-Science-Community in New York, und es wurde innerhalb weniger Jahre zu einer der meistzitierten Darstellungen des Fachgebiets. Bemerkenswert sind vor allem die drei Überlappungszonen zwischen jeweils nur *zwei* Kreisen: Wer Statistik und Fachwissen beherrscht, betreibt klassische empirische Forschung (*Traditional Research*). Wer Programmieren und Statistik kombiniert, entwickelt Algorithmen des maschinellen Lernens (*Machine Learning*). Besonders aufschlußreich ist der dritte Schnittbereich aus Programmieren und Fachwissen **ohne** statistisches Verständnis, den Conway bewußt als **„Danger Zone!“** beschriftet hat: Hier lassen sich zwar schnell Skripte und Dashboards bauen, doch ohne statistisches Urteilsvermögen entstehen leicht Scheinkorrelationen und Fehlschlüsse.

**Moderne Entwicklung:** Große Sprachmodelle (LLMs) beherrschen heute routinemäßigen Data-Science-Code erstaunlich gut und vereinfachen den technischen Workflow enorm. Gerade deshalb werden fundiertes Domänenwissen und statistisches Urteilsvermögen noch wertvoller.

:::slides-and-book{minutes="3" subtitle="Begriffsklärung" title="Was ist Data Science? (Drew Conway, 2010)"}
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-drew-conway.png" alt="Drew Conway Data Science Venn Diagram von 2010 mit den drei Kreisen Hacking Skills, Math and Statistics Knowledge und Substantive Expertise" style="background:#ffffff;padding:8px;" />
<span><strong>Abbildung 1:</strong> Data Science Venn Diagram nach Drew Conway [@conway2010venn] (Bildzitat nach § 51 UrhG).</span>
</div>
<div class="ml-card">
<strong>Was die Überlappungen bedeuten:</strong>
<ul>
<li><strong>Statistik + Fachwissen:</strong> Klassische empirische Forschung.</li>
<li><strong>Code + Statistik:</strong> Machine Learning (Algorithmen).</li>
<li><strong>Code + Fachwissen ohne Statistik:</strong> <em>Danger Zone!</em> Schnelle Ergebnisse, aber hohes Risiko für Fehlschlüsse [@conway2010venn].</li>
</ul>
</div>
</div>

> **Kernaussage:** Data Science funktioniert am besten, wenn Domänenwissen, mathematische Kenntnisse und Data-Science-Fähigkeiten zusammenwirken; moderne LLMs vereinfachen den Code-Workflow deutlich.
<!-- notes -->
Die „Danger Zone!“ kurz erklären und direkt die Brücke zu heute schlagen: Weil LLMs heute sehr gut Pandas- und Plot-Code schreiben, sinkt die technische Einstiegshürde, während kritisches Denken, Fachwissen und Statistik entscheidend bleiben.
:::

### Der 5-Schritte-Workflow (Harvard CS109)

Damit eine Datenanalyse nicht im planlosen Durchprobieren von Tabellen und Diagrammen versandet, empfiehlt sich ein strukturiertes Vorgehen wie der **5-Schritte-Workflow**, der ursprünglich 2013 von **Joe Blitzstein und Hanspeter Pfister** im Harvard-Kurs *CS109 Data Science* begründet [@blitzstein2013cs109] und später von **Pavlos Protopapas, Kevin Rader und Chris Tanner** weitergeführt wurde [@protopapas2019cs109] (Abbildung 2):

1. **Frage und Hypothese formulieren (*Ask an interesting question*):** Welches konkrete Problem soll gelöst werden, und welche überprüfbare Vermutung stellen wir auf?
2. **Daten beschaffen (*Get the Data*):** Welche Daten existieren bereits, wie wurden sie erhoben, wer fehlt möglicherweise in der Stichprobe, und welche Datenschutzregeln gelten?
3. **Daten erkunden und bereinigen (*Explore the Data*):** Erstes Prüfen von Datentypen, fehlenden Werten, Ausreißern und Verteilungen über deskriptive Statistik und Grafiken (**Explorative Datenanalyse, EDA**).
4. **Daten modellieren (*Model the Data*):** Statistische Modelle oder Machine-Learning-Verfahren trainieren und sauber bewerten (Schwerpunkt der Wochen 3 bis 13).
5. **Ergebnisse kommunizieren und visualisieren (*Communicate / Visualize the Results*):** Erkenntnisse, Grenzen und Unsicherheiten so darstellen, daß fundierte Entscheidungen möglich werden [@spiegelhalter2019art].

:::slides-and-book{minutes="3" subtitle="Übersicht" title="Generische Vorgehensweise Data Science"}
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-cs109-workflow.png" alt="Originalgrafik Generische Vorgehensweise Data Science mit den fünf Stufen Ask an interesting question, Get the Data, Explore the Data, Model the Data und Communicate/Visualize the Results" style="max-height:215px;background:#ffffff;padding:8px;" />
<span><strong>Abbildung 2:</strong> 5-Schritte-Data-Science-Workflow aus Harvard <em>CS109</em> nach Blitzstein &amp; Pfister [@blitzstein2013cs109] sowie Protopapas, Rader &amp; Tanner [@protopapas2019cs109] (Bildzitat nach § 51 UrhG).</span>
</div>
<div class="ml-card">
<strong>Die fünf Schritte im Überblick:</strong>
<ol style="list-style:decimal;padding-left:1.3rem;margin-top:0.35rem;">
<li><strong>Frage stellen:</strong> Konkretes Problem &amp; prüfbare Hypothese festlegen.</li>
<li><strong>Daten beschaffen:</strong> Quellen, Datenschutz &amp; Stichprobenqualität prüfen.</li>
<li><strong>Daten erkunden (EDA):</strong> Bereinigen, Kennzahlen &amp; Plots erstellen.</li>
<li><strong>Modellieren:</strong> Statistische Modelle oder ML-Verfahren trainieren (VL 3–13).</li>
<li><strong>Kommunizieren:</strong> Ergebnisse, Unsicherheiten &amp; Grenzen verständlich zeigen [@spiegelhalter2019art].</li>
</ol>
</div>
</div>

> Die fünf Schritte laufen selten streng linear ab; fehlen Daten oder zeigt die EDA neue Muster, springt man gezielt zu Schritt 1 zurück.
<!-- notes -->
Die Originalgrafik aus der Vorlesung (Harvard CS109, begründet von Blitzstein & Pfister 2013, weitergeführt von Protopapas, Rader & Tanner 2019) von oben nach unten durchgehen und mündlich betonen, daß man in der Praxis oft iterativ zwischen den Schritten springt.
:::

### Hypothesen formulieren und der Build–Measure–Learn-Zyklus

In der Praxis wie in der Wissenschaft droht ein häufiger Fehler: Teams sammeln monatelang Daten oder bauen komplexe Dashboards, ohne vorab festzulegen, was ein Ergebnis überhaupt belegen oder widerlegen soll. Eine gute Datenanalyse beginnt deshalb mit einer **konkreten, meßbaren und widerlegbaren (falsifizierbaren) Hypothese**. Statt vage zu fragen *„Was steckt in unseren Kunden- oder Studiendaten?“*, formulieren Sie präzise: *„Wenn wir im Online-Shop den Bestellprozeß von fünf auf zwei Schritte verkürzen, sinkt die Abbruchrate um mindestens 10 %“* oder *„Studierende mit regelmäßigem Schlafrhythmus erzielen im Schnitt höhere Prüfungspunkte als Kommilitoninnen mit stark schwankendem Schlaf“*.

:::slides-only{minutes="3" subtitle="Wissenschaftliche Methode"}
### Hypothesen formulieren statt blind suchen
- **Vage Frage:** *„Schauen wir mal, was in den Umsatz- oder Umfragedaten auffällt.“* (Hohe Gefahr, Zufallsmuster überzuinterpretieren!)
- **Präzise, widerlegbare Hypothese (Beispiele):**
  - *E-Commerce:* „Ein kürzerer Checkout (2 statt 5 Schritte) senkt die Abbruchrate um mindestens 10 %.“
  - *Psychologie / Bildung:* „Studierende mit konstantem Schlafrhythmus erreichen im Schnitt bessere Klausurnoten.“
- **Warum vorab festlegen?** Nur wer *vor* der Auswertung definiert, was die eigene Annahme widerlegt, schützt sich vor Wunschdenken.

> **Praxisregel:** Eine widerlegte Hypothese ist kein Fehlschlag, sondern ein wertvolles, kostensparendes Ergebnis.
<!-- notes -->
Beispiele bewußt allgemein (E-Commerce & Psychologie/Studium) halten, bevor wir später in die Spotify-Case-Study einsteigen.
:::

Genau diese Denkweise verbindet **Eric Ries** in *The Lean Startup* [@ries2011lean] im sogenannten **Build–Measure–Learn-Feedback-Zyklus** mit datengetriebener Produktentwicklung (Abbildung 3). **Hintergrund und Erklärung der Grafik:** Statt ein fertiges Produkt oder ein komplexes KI-System monatelang im stillen Kämmerlein zu entwickeln, übersetzen Sie eine konkrete **Idee / Hypothese** zunächst in ein minimales, gerade eben testbares Produkt (**Minimum Viable Product, MVP**). Im Schritt **Measure** erfassen Sie reale Nutzungsdaten, idealerweise in einem kontrollierten A/B-Test. Auf dieser Grundlage entscheiden Sie im Schritt **Learn** datenbasiert, ob Sie die Idee weiterverfolgen (*Persevere*) oder die Richtung ändern (*Pivot*); das übergeordnete Ziel ist es, die **Gesamtdurchlaufzeit durch den Zyklus zu minimieren**.

:::slides-only{minutes="1.5" subtitle="Iteratives Lernen aus Daten"}
### Der Build–Measure–Learn-Zyklus (Eric Ries)

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/02-orig-build-measure-learn.png" alt="Build-Measure-Learn Feedback Loop nach Eric Ries The Lean Startup mit den Stationen Ideas, Build, Product, Measure, Data, Learn" style="background:#ffffff;padding:8px;" />
<span class="ml-caption">Abbildung 3: Build–Measure–Learn-Feedback-Zyklus nach Eric Ries [@ries2011lean] (Bildzitat nach § 51 UrhG).</span>
</div>

> **Grundprinzip:** Ideen schnell als minimales Produkt (MVP) testen, reale Wirkung messen und die Gesamtdurchlaufzeit durch den Zyklus minimieren [@ries2011lean].
<!-- notes -->
Auf dieser ersten Folie den Kreiszyklus nach Eric Ries (2011) groß und in Ruhe im Uhrzeigersinn durchgehen (Ideas → Build → Product → Measure → Data → Learn), bevor die nächste Folie das konkrete Online-Shop-MVP-Beispiel danebenstellt.
:::

:::slides-and-book{minutes="2" subtitle="Iteratives Lernen · Anwendung" title="Build–Measure–Learn: Anwendung auf Data Science"}
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-build-measure-learn.png" alt="Originalgrafik Build-Measure-Learn Feedback Loop nach Eric Ries The Lean Startup mit den Stationen Ideas, Build, Product, Measure, Data, Learn" style="background:#ffffff;padding:6px;" />
<span><strong>Abbildung 3:</strong> Build–Measure–Learn-Feedback-Zyklus nach Eric Ries [@ries2011lean] (Bildzitat nach § 51 UrhG).</span>
</div>
<div class="ml-card">
<strong>Anwendung auf eine Data-Science-Frage:</strong>
<ul>
<li><strong>Idee / Hypothese:</strong> „Eine neue Produkt-Empfehlungsbox auf der Startseite erhöht die Klickrate um 5 %.“</li>
<li><strong>Build (MVP):</strong> Einfache erste Regel (z. B. Top-Seller nach Kategorie) statt monatelangem Deep-Learning-Projekt.</li>
<li><strong>Measure (Daten):</strong> A/B-Test an 10 % der Besucher sauber messen &amp; Daten bereinigen.</li>
<li><strong>Learn:</strong> Hypothese bestätigt (ausbauen) oder widerlegt (<em>Pivot</em>)?</li>
</ul>
</div>
</div>

> **Verbindung zum 5-Schritte-Workflow:** Data Science liefert im Schritt *Measure → Data → Learn* die objektive Grundlage für jede Produkt- oder Forschungsentscheidung.
<!-- notes -->
Jetzt das konkrete Online-Shop-MVP-Beispiel Station für Station durch den Zyklus links führen und zeigen, wo Data Science objektiv über Ausbauen oder Pivot entscheidet.
:::

### Datentypen und Kriterien guter Datenqualität

Bevor Sie Daten analysieren, müssen Sie wissen, **in welcher Struktur** sie vorliegen:
- **Tabellarische Daten:** Organisiert wie eine strukturierte Tabelle (z. B. CSV, Excel, SQL-Datenbank), in der jede **Zeile** genau eine Beobachtung (eine Person, eine Transaktion, einen Song) und jede **Spalte** ein konkretes Merkmal (*Feature*, numerisch oder kategorisch) darstellt.
- **Texte:** Strukturierte Texte (HTML, XML, JSON) oder unstrukturierte Fließtexte (Kundenrezensionen, Arztbriefe, Verträge), intern als Zeichencodes (z. B. UTF-8) gespeichert.
- **Bilder und Videos:** Ein digitales Bild ist mathematisch ein zweidimensionales Raster aus Millionen **Bildpunkten (Pixeln)**, wobei jeder Pixel drei Zahlen für die Farbkanäle **Rot, Grün und Blau (RGB)** trägt (eine Kamera mit 9 Millionen Pixeln entspricht z. B. $3000 \times 3000$ Punkten × 3 Farbwerte). Ein **Video** ist schlicht eine schnelle zeitliche Abfolge einzelner Bilder (z. B. 30 bis 60 Bilder pro Sekunde) plus Tonspur.
- **Audio:** Digitalisierte Schallwellen, deren Dateigröße und Detailgrad von der **Abtastrate (*Sample Rate*)** und der **Bitrate** abhängen.

Unabhängig vom Datentyp entscheidet die **Datenqualität** darüber, ob eine Analyse verläßlich ist. Das grundlegende wissenschaftliche Rahmenwerk dafür stammt aus dem **MIT Total Data Quality Management Program** von **Richard Y. Wang und Diane M. Strong** [@wang1996dataquality] sowie der darauf aufbauenden deutschsprachigen Systematik der **Deutschen Gesellschaft für Informations- und Datenqualität (DGIQ)** [@rohweder2015dgiq]. Beide Modelle unterscheiden insgesamt **15 Datenqualitätsdimensionen in vier Kategorien** (*inhärent*, *darstellungsbezogen*, *systemunterstützt* und *zweckabhängig/kontextuell*). Die folgende **Auswahl der sechs praxiswichtigsten Kriterien** deckt die häufigsten Fehlerquellen in Data-Science-Projekten ab:
- **Fehlerfreiheit (*Free of Error*, inhärent):** Daten sind fehlerfrei, wenn sie mit der Realität übereinstimmen.
- **Eindeutige Auslegbarkeit (*Interpretability*, darstellungsbezogen):** Daten sind eindeutig auslegbar, wenn sie in gleicher, fachlich korrekter Art und Weise begriffen werden (z. B. ist eindeutig geklärt, ob ein Umsatzwert Brutto oder Netto in Euro oder US-Dollar angibt).
- **Einheitliche Darstellung (*Consistent Representation*, darstellungsbezogen):** Informationen werden fortlaufend auf dieselbe Art und Weise abgebildet (z. B. einheitliches Datumsformat und einheitliche Währung).
- **Vollständigkeit (*Completeness*, kontextuell):** Daten fehlen nicht und stehen zu den festgelegten Zeitpunkten in den jeweiligen Prozeßschritten zur Verfügung.
- **Aktualität (*Timeliness*) & Relevanz (*Relevancy*, kontextuell):** Daten bilden die tatsächliche Eigenschaft des beschriebenen Objekts zeitnah ab und liefern die für den Anwender notwendigen Informationen.

Die **übrigen neun Dimensionen** des vollständigen 15-Dimensionen-Modells ergänzen diese Kernsicht um *Objektivität*, *Glaubwürdigkeit* und *hohes Ansehen (Reputation)* (inhärent), *Verständlichkeit* und *Übersichtlichkeit* (darstellungsbezogen), *Zugänglichkeit* sowie *Bearbeitbarkeit / Zugriffssicherheit* (systemunterstützt) und *angemessenen Umfang* sowie *Wertschöpfung* (kontextuell) [@wang1996dataquality; @rohweder2015dgiq].

:::slides-only{minutes="3" subtitle="Rohstoff Daten"}
### Datentypen & Kriterien guter Datenqualität
<div class="ml-cols">
<div class="ml-card">
<strong>Vier zentrale Datentypen</strong>
<ul>
<li><strong>Tabellarisch:</strong> Strukturierte Tabelle: Zeilen = einzelne Fälle (Beobachtungen), Spalten = Merkmale (Zahlen oder Kategorien).</li>
<li><strong>Text:</strong> Rezensionen, Verträge, HTML/JSON (intern als UTF-8-Zeichencodes).</li>
<li><strong>Bild &amp; Video:</strong> Bild = Pixelraster (Höhe × Breite × 3 RGB-Farbwerte); Video = rasche Folge von Einzelbildern + Ton.</li>
<li><strong>Audio:</strong> Digitalisierte Schallwellen (Abtastrate &amp; Bitrate).</li>
</ul>
</div>
<div class="ml-card">
<strong>Datenqualität (Auswahl: 6 von 15 Dimensionen)</strong>
<ul>
<li><strong>Fehlerfreiheit:</strong> Stimmen mit der Realität überein.</li>
<li><strong>Eindeutige Auslegbarkeit:</strong> Werden in gleicher, fachlich korrekter Art und Weise begriffen.</li>
<li><strong>Einheitliche Darstellung:</strong> Fortlaufend auf dieselbe Art abgebildet.</li>
<li><strong>Vollständigkeit:</strong> Fehlen nicht &amp; stehen rechtzeitig bereit.</li>
<li><strong>Aktualität &amp; Relevanz:</strong> Zeitnah &amp; für die Aufgabe nötig.</li>
</ul>
<div style="margin-top:0.35rem;font-size:0.73rem;color:#9fb2c2;"><strong>Quelle:</strong> R. Y. Wang &amp; D. M. Strong [@wang1996dataquality]; DGIQ [@rohweder2015dgiq] (insg. 15 Dimensionen).</div>
</div>
</div>

> **Praxisrealität:** Datenbeschaffung, Qualitätsprüfung und Bereinigung machen oft 70–80 % der Zeit eines Data-Science- oder KI-Projekts aus.
<!-- notes -->
Die Originaldefinitionen nach Wang & Strong (1996) und DGIQ (Rohweder et al., 2015) sauber hervorheben und betonen, daß dies ein Auszug der 6 praxiswichtigsten von insgesamt 15 Dimensionen ist. Besonders wichtig: der Unterschied zwischen Fehlerfreiheit (stimmt der Wert?) und Eindeutiger Auslegbarkeit (verstehen alle Teams dasselbe unter einer Spalte?).
:::

:::vertiefung{title="Vertiefung 1: Datenmanagement at Scale (Relationale DB, Data Warehouse, NoSQL & ETL)"}
In kleinen Übungsprojekten liegen Daten als einzelne `.csv`-Datei vor. In Unternehmen und Forschungsverbünden stammen Daten aus dutzenden operativen Quellen (Webshops, Sensoren, CRM-Systeme, Apps) und werden über **ETL-Pipelines** (*Extract, Transform, Load*) in analytische Speicher überführt (Abbildung 4):

![Datenmanagement at Scale: Von SQL, App-Logs und NoSQL über eine ETL-Pipeline ins Data Warehouse mit Star Schema (Faktentabelle und Dimensionstabellen) zu EDA und ML](/diagrams/02-etl-star-schema.drawio.svg)

*Abbildung 4: Zusammenspiel von operativen Quellen, ETL-Pipeline und Data Warehouse im Star Schema (eigene Darstellung).*

1. **Relationale Datenbanken (SQL, z. B. PostgreSQL):** Speichern streng strukturierte Tabellen mit festen Beziehungen über Primär- und Fremdschlüssel (z. B. `Studierende` ↔ `Vorlesungen`). Ideal für konsistente Transaktionen (Bankbuchungen, Bestellungen).
2. **Data Warehouses & Star Schema (z. B. BigQuery, Snowflake, Redshift):** Optimiert für analytische Großabfragen über Jahre hinweg. Im **Star Schema** steht in der Mitte eine sehr große **Faktentabelle** (z. B. jede einzelne Verkaufstransaktion mit Betrag und Menge), umgeben von kleineren **Dimensionstabellen** (Zeit, Produkt, Filiale, Kunde).
3. **Nicht-relationale Datenbanken (NoSQL):** Verzichten auf starre Tabellen für extreme Skalierung oder flexible Strukturen, etwa *Key-Value-Stores* (Redis für schnelle Caches), *Dokumentendatenbanken* (MongoDB für JSON-Daten), *Wide-Column-Stores* (Cassandra) oder *Graphdatenbanken* (Neo4j für soziale Netzwerke).
:::

---

## Detaillierung

*Stufe 2: Anwendung und Vertiefung*

:::slides-only{layout="section" minutes="0.5"}
# Visualisierung & Kausalität
## Wie Grafiken aufklären, täuschen oder Confounder verbergen
:::

### Gute vs. schlechte Visualisierungen: Wie Grafiken aufklären oder täuschen

Visualisierungen sind das schärfste Werkzeug der Data Science, weil das menschliche Sehsystem Muster, Brüche und Ausreißer in Sekundenbruchteilen erkennt. Gleichzeitig haben **William S. Cleveland und Robert McGill** bereits 1984 experimentell nachgewiesen, daß Menschen **Positionen und Längen entlang einer gemeinsamen Skala** (wie in Balken- oder Streudiagrammen) weitaus präziser vergleichen können als **Winkel oder Flächen** (wie in Kreisdiagrammen) [@cleveland1984graphical]. Wie leicht sich Menschen dennoch durch abgeschnittene Achsen, verzerrte Flächen oder selektive Ausschnitte täuschen lassen, beschrieb bereits **Darrell Huff** 1954 in seinem Klassiker *How to Lie with Statistics* [@huff1954lie]. So spottete Huff in Kapitel 6 (*„The One-Dimensional Picture“*) über Piktogramme mit aufgeblasenen Kühen oder Geldsäcken: Verdoppelt sich ein Wert und zeichnet man das Symbol doppelt so hoch **und** doppelt so breit, vervierfacht sich seine sichtbare Fläche (und wirkt räumlich sogar achtmal so groß), so daß ein bescheidener Zuwachs optisch wie eine gewaltige Explosion erscheint.

#### Drei reale Negativbeispiele aus Medien und Presse

**1. Das verdrehte Kreisdiagramm (Umfrage zum Flughafen Shannon, 2003, Abbildung 5a):**
*Hintergrund & Quelle:* Vor dem Irakkrieg 2003 druckte eine irische Tageszeitung eine Leserumfrage zu der Frage, ob US-Truppen auf dem Weg in den Irak am irischen Flughafen Shannon zwischenlanden dürften (dokumentiert unter anderem in Datenvisualisierungs-Sammlungen und auf *reddit.com/r/CrappyDesign*).
*Was im Bild zu sehen ist:* Die Beschriftung nennt **33 % „YES“** und **67 % „NO“**. Zeichnerisch wurden die Segmente jedoch schlicht vertauscht: Die blaue „YES 33 %“-Fläche nimmt rund **zwei Drittel** des Kreises ein, die rote „NO 67 %“-Fläche nur rund **ein Drittel**. Wer das Diagramm nur flüchtig betrachtet, nimmt visuell das genaue Gegenteil der tatsächlichen Mehrheit wahr.

**2. Das 128-Prozent-Kreisdiagramm (CBS News / CBSN Poll, April 2016, Abbildung 5b):**
*Hintergrund & Quelle:* In einer Fernsehsendung von **CBS News (CBSN)** im April 2016 wurde eine Umfrage zur Frage gezeigt, wie viele US-Amerikaner bereits Marihuana probiert haben (Quelle im Sendebild: *CBS News Poll, MOE +/- 4 %*; dokumentiert auf *reddit.com/r/NotMyJob*).
*Was im Bild zu sehen ist:* Drei verschiedene Zeitpunkte (**51 % Today**, **43 % Last Year**, **34 % 1997**) wurden in ein einziges Kreisdiagramm gepreßt; zusammen ergeben sie **128 %**! Ein Kreisdiagramm darf jedoch ausschließlich Teile eines gemeinsamen Ganzen (Summe exakt 100 %) darstellen; für zeitliche Entwicklungen gehört hier zwingend ein Balken- oder Liniendiagramm hin.

**3. Verzerrte Balkenhöhen in den Fernsehnachrichten (ARD *Bericht aus Berlin*, 8. September 2024, Abbildung 5c):**
*Hintergrund & Quelle:* In der ARD-Sendung *Bericht aus Berlin* vom **8. September 2024** zeigte eine Sonntagsfrage von **infratest dimap** die aktuellen Umfragewerte der Parteien (dokumentiert unter anderem in *Die Welt* und *t-online*; die ARD entschuldigte sich am 9. September 2024 offiziell für den Grafikfehler).
*Was im Bild zu sehen ist:* Die nachträglich eingezeichnete rote Hilfslinie entlarvt den Maßstabsfehler sofort: Der blaue Balken für **17 % (AfD)** ist sichtbar **niedriger** als der rote Balken für **15 % (SPD)** und exakt gleich hoch wie **11 % (Grüne)**. Sobald Balkenlängen nicht mehr proportional zu den Zahlen sind, verliert eine Grafik ihre Glaubwürdigkeit.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Negativbeispiele" title="Wenn Grafiken täuschen: Drei reale Medienbeispiele"}
<div class="ml-cols-3">
<div class="ml-img-card">
<img src="/figures/02-orig-bad-pie.jpeg" alt="Irisches Zeitungs-Kreisdiagramm zur Umfrage am Flughafen Shannon 2003, bei dem YES 33 Prozent zwei Drittel der Fläche einnimmt" />
<span><strong>Abbildung 5a (Vertauschte Flächen):</strong> 33 % füllt zwei Drittel, 67 % nur ein Drittel. <strong>Quelle:</strong> Irische Tageszeitung, Umfrage Flughafen Shannon (2003; § 51 UrhG).</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-bad-cbs.jpeg" alt="CBS News Poll Kreisdiagramm zu Marihuana-Konsum mit drei Segmenten 51 Prozent, 43 Prozent und 34 Prozent, die zusammen 128 Prozent ergeben" />
<span><strong>Abbildung 5b (Summe 128 %):</strong> Drei Zeitpunkte (51 % + 43 % + 34 %) falsch als Kreis! <strong>Quelle:</strong> CBS News / CBSN Poll (April 2016, MOE ±4 %; § 51 UrhG).</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-bad-ard.jpeg" alt="ARD Bericht aus Berlin Sonntagsfrage von infratest dimap vom 8. September 2024 mit fehlerhaften Balkenhöhen: 17 Prozent ist kürzer als 15 Prozent" />
<span><strong>Abbildung 5c (Kaputter Maßstab):</strong> 17 % kürzer als 15 % und gleich hoch wie 11 %. <strong>Quelle:</strong> ARD <em>Bericht aus Berlin</em> (08.09.2024; infratest dimap; § 51 UrhG).</span>
</div>
</div>

> **Goldene Regel:** Balkenlängen und Flächen müssen exakt proportional zu den Zahlen sein; Balken beginnen bei 0, Kreise ergeben stets 100 % [@cleveland1984graphical; @huff1954lie].
<!-- notes -->
Alle drei realen Mediengrafiken mit ihren exakten Quellen kurz im Hörsaal entlarven lassen und auf den Buchklassiker Darrell Huff („How to Lie with Statistics“, 1954) verweisen.
:::

#### Scheinkorrelation vs. Confounder: Warum Korrelation keine Kausalität beweist

Selbst wenn eine Grafik technisch sauber skaliert ist, lauert die klassische Kausalitätsfalle. Dabei sollten Sie zwei verschiedene Mechanismen sauber auseinanderhalten:

1. **Reine Scheinkorrelation (*Spurious Correlation*, Abbildung 6a):** Wenn Sie tausende unabhängige Zeitreihen miteinander vergleichen, finden sich rein durch Zufall Paare mit extrem hohem Korrelationskoeffizienten. Ein berühmtes Beispiel aus **Tyler Vigens** Sammlung (*Spurious Correlations*, auf Basis realer USDA- und CDC-Daten 2000–2009 [@vigen2015spurious]): *„Per capita cheese consumption“* (US-Käsekonsum pro Kopf) und *„Number of people who died by becoming tangled in their bedsheets“* (Todesfälle durch Verheddern in Bettlaken) verlaufen fast deckungsgleich (Korrelationskoeffizient $r = 0{,}947$), obwohl jedem sofort klar ist, daß beide Phänomene keinerlei ursächliche Verbindung besitzen.
2. **Verdeckte Störvariable (*Confounder*, Abbildung 6b):** Ein **Confounder** ist eine versteckte **dritte Variable**, die zwei beobachtete Größen gleichzeitig antreibt und so eine scheinbare direkte Verbindung zwischen ihnen erzeugt. In der Statista-Grafik *„Drowning Deaths and Ice Cream Consumption by Month in Spain (2018)“* (Statista, 2020) verlaufen **Speiseeiskonsum** und **Ertrinkungstodesfälle** Monat für Monat fast parallel. Hier gibt es tatsächlich einen gemeinsamen Hintergrund: Die **sommerliche Außentemperatur** (der Confounder) läßt Menschen sowohl mehr Eis essen als auch häufiger baden gehen.

Wie vorschnell Menschen dennoch von einer Korrelation auf eine direkte Ursache schließen, illustriert ein besonders treffendes Beispiel aus **Darrell Huffs** Kapitel 8 (*„Post Hoc Rides Again“* [@huff1954lie]): Eine Erhebung zeigte, daß rauchende Studierende im Schnitt schlechtere Noten erhielten als Nichtraucher, woraus Kritiker prompt schlossen, Rauchen schädige unmittelbar die Intelligenz. Huff hielt gleich zwei naheliegende Alternativen dagegen: Zum einen könnte **umgekehrte Kausalität** vorliegen (Studierende mit schwachen Noten greifen aus Streß häufiger zur Zigarette), zum anderen ein **versteckter Confounder** (eine besonders gesellige Persönlichkeit verbringt mehr Zeit auf Partys, raucht dort häufiger und lernt zugleich weniger). Zwei parallel verlaufende Trends beweisen für sich allein weder Richtung noch Ursache.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Korrelation ≠ Kausalität" title="Scheinkorrelation vs. Confounder"}
<div class="ml-cols">
<div class="ml-img-card">
<img src="/diagrams/02-scheinkorrelation-vigen.drawio.svg" alt="Plot einer reinen Scheinkorrelation nach Tyler Vigen: US-Käsekonsum pro Kopf gegen Todesfälle durch Verheddern in Bettlaken mit Korrelationskoeffizient r = 0,947" style="max-height:220px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 6a (Reine Scheinkorrelation, <em>r</em> = 0,947):</strong> „Per capita cheese consumption“ vs. „Deaths by becoming tangled in bedsheets“ nach T. Vigen [@vigen2015spurious] (Rohdaten: USDA &amp; CDC, 2000–2009).</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-icecream-drowning.jpeg" alt="Statista-Liniendiagramm 2020 zu Ertrinkungstodesfällen und Speiseeiskonsum pro Monat in Spanien 2018" style="max-height:220px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Abbildung 6b (Confounder: Sommer-Temperatur):</strong> „Drowning Deaths and Ice Cream Consumption by Month in Spain (2018)“. <strong>Quelle:</strong> Statista (2020; § 51 UrhG); Konzept Confounder [@spiegelhalter2019art].</span>
</div>
</div>

> **Merksatz:** Ein gemeinsamer Verlauf beweist niemals Kausalität; prüfen Sie immer auf Zufall (Scheinkorrelation), umgekehrte Kausalität oder eine versteckte dritte Störvariable (Confounder) [@huff1954lie].
<!-- notes -->
Links ein echter Plot, bei dem sofort klar ist, daß beide Kurven gar nichts miteinander zu tun haben (Käse vs. Bettlaken, r = 0,947, nach Tyler Vigen / USDA & CDC); rechts die Originalgrafik von Statista (2020) für Spanien 2018, bei der eine reale dritte Variable (Confounder = Sommer-Temperatur) beide Kurven zugleich antreibt. Gerne mündlich Huffs Raucher-und-Studiennoten-Beispiel ergänzen!
:::

#### Zwei historische Meisterwerke guter Visualisierung

Wie kraftvoll eine redliche, klug gestaltete Grafik sein kann, belegen zwei Klassiker aus dem 19. Jahrhundert, die bis heute als Maßstab der Datenvisualisierung gelten:

**1. John Snows Cholera-Karte (London, 1855, Abbildung 7):**
*Hintergrund:* Im Spätsommer 1854 brach im Londoner Stadtteil Soho eine verheerende Cholera-Epidemie aus, die binnen weniger Tage hunderte Menschen tötete. Damals glaubte die herrschende Medizin an die sogenannte *Miasma-Theorie*, wonach „schlechte Luft“ die Krankheit übertrage. Der Arzt **John Snow** vermutete stattdessen verunreinigtes Trinkwasser als Ursache und sammelte systematisch die Wohnadressen der Verstorbenen.
*Was im Bild zu sehen ist:* In seiner 1855 veröffentlichten Karte (*On the Mode of Communication of Cholera* [@snow1855cholera]) trug Snow die Todesfälle als gestapelte schwarze Balken direkt an den Hausadressen ein; in der heute besonders bekannten und hier gezeigten Umzeichnung des Geographen **Edmund W. Gilbert** [@gilbert1958pioneer] (Abbildung 7) steht jeder einzelne schwarze Punkt für einen Cholera-Todesfall und jedes `X` für eine öffentliche Wasserpumpe. Auf einen Blick springt ins Auge, daß sich die Todesfälle dicht um eine einzige Pumpe in der **Broad Street** ballen, während Arbeiter einer nahen Brauerei (die Bier statt Pumpenwasser tranken) weitgehend verschont blieben. Zwar war der Ausbruch bei der Demontage des Pumpenschwengels am 8. September 1854 bereits am Abklingen, doch Snows räumliche Analyse widerlegte die Miasma-Theorie eindrucksvoll und begründete die moderne Epidemiologie.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Klassiker I" title="Wie eine Grafik eine Epidemie aufklärte"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/02-orig-john-snow.png" alt="Londoner Cholera-Karte von Soho nach John Snow (1855) in der Umzeichnung von E. W. Gilbert (1958) mit Todesfällen als schwarzen Punkten und Wasserpumpen als X rund um die Broad Street" style="max-height:220px;width:auto;background:#ffffff;padding:4px;" />
<span style="font-size:0.73rem;line-height:1.22;"><strong>Abbildung 7:</strong> Cholera-Karte von Soho (Umzeichnung von E. W. Gilbert [@gilbert1958pioneer] nach John Snow [@snow1855cholera]; Gemeinfrei).</span>
</div>
<div class="ml-card" style="padding:0.62rem 0.85rem;font-size:0.84rem;line-height:1.34;">
<strong>Hintergrund &amp; Erklärung:</strong>
<ul style="margin-top:0.3rem;">
<li style="font-size:0.83rem;line-height:1.32;margin-bottom:0.28rem;"><strong>Problem (1854):</strong> Die herrschende Medizin glaubte an „schlechte Luft“ (Miasma) als Cholera-Ursache.</li>
<li style="font-size:0.83rem;line-height:1.32;margin-bottom:0.28rem;"><strong>Was man sieht:</strong> Jeder Punkt = ein Todesfall, jedes <code>X</code> = eine Wasserpumpe (1855 gestapelte Balken); massive Ballung um die <strong>Broad Street Pump</strong>.</li>
<li style="font-size:0.83rem;line-height:1.32;margin-bottom:0;"><strong>Ergebnis:</strong> Auch wenn der Ausbruch bereits abklang, stützte die Karte die Trinkwasser-Hypothese und begründete die moderne Epidemiologie.</li>
</ul>
</div>
</div>

> **Kernaussage:** Die richtige Darstellung macht verborgene Ursachen auf einen Blick sichtbar.
<!-- notes -->
Die Karte jetzt groß über der Erklärungs-Textbox zeigen. Historische Genauigkeit kurz betonen: Das gezeigte Bild ist die berühmte Umzeichnung von E. W. Gilbert (1958) nach Snows Original von 1855 (das kleine Balkenstapel nutzte). Der Kontrast zur Miasma-Theorie macht den Wert von Data Science greifbar.
:::

**2. Charles Joseph Minards Karte von Napoleons Rußlandfeldzug (1869, Abbildung 8):**
*Hintergrund:* Der französische Bauingenieur **Charles Joseph Minard** veröffentlichte 1869 im Alter von 88 Jahren eine Grafik über den katastrophalen Rußlandfeldzug Napoleons in den Jahren 1812 bis 1813 (*Carte figurative des pertes successives en hommes de l'Armée Française dans la campagne de Russie* [@minard1869carte]). Der Visualisierungs-Pionier **Edward R. Tufte** bezeichnete sie später als möglicherweise beste statistische Grafik, die je gezeichnet wurde [@tufte1983visual].
*Was im Bild zu sehen ist:* Minard verdichtet in Abbildung 8 **sechs verschiedene Daten-Dimensionen** in einer einzigen, sofort lesbaren zweidimensionalen Darstellung: die **Truppenstärke** über die Breite des Bandes vom Überschreiten des Njemen mit 422.000 Soldaten bis zu nur noch 10.000 Soldaten am Ende. Die **Farbe** zeigt die Marschrichtung mit hellbeige für den Hinmarsch nach Moskau und schwarz für den Rückzug. Zudem werden die **geografische Position** (Längen- und Breitengrad samt Flüssen wie der Beresina) sowie im unteren Teil das **Datum** und die fallende **Temperatur** (bis hinab zu $-30^\circ\text{R}$, etwa $-37{,}5^\circ\text{C}$) mitsamt den Verlusten auf dem Rückzug gezeigt.

:::slides-and-book{minutes="3" subtitle="Visualisierung · Klassiker II" title="Sechs Dimensionen in einem Bild: Minards Karte (1869)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/02-orig-minard.png" alt="Charles Joseph Minards historische Grafik von 1869 zu Napoleons Rußlandfeldzug 1812 mit Truppenstärke als Bandbreite, Hin- und Rückmarsch in Beige und Schwarz sowie Temperaturverlauf unten" style="background:#ffffff;padding:4px;" />
<span class="ml-caption">Abbildung 8: Charles Joseph Minard [@minard1869carte]: Truppenstärke (Bandbreite: 422.000 → 10.000), Hin-/Rückmarsch (Beige/Schwarz), Geografie, Flüsse, Datum und Temperaturkurve in einer Grafik (Gemeinfrei).</span>
</div>

> **Maßstab für Klarheit:** Gute Visualisierung vereinfacht nicht durch Weglassen wichtiger Realität, sondern durch intelligente visuelle Kodierung [@tufte1983visual].
<!-- notes -->
Die 6 Dimensionen kurz am Bild abfahren: links dickes beiges Band (422.000 Mann), rechts Moskau (100.000), schwarzes Rückzugsband schrumpft bei jedem Kälteeinbruch unten auf 10.000 zusammen.
:::

:::slides-only{layout="section" minutes="0.5"}
# Deskriptive Statistik & EDA
## Kennzahlen, Anscombe's Quartet & der Plot-Auswahl-Kompaß
:::

### Deskriptive Statistik und warum Kennzahlen allein täuschen

Um tausende oder Millionen Datenzeilen schnell zu überblicken, komprimiert die **deskriptive Statistik** jede numerische Spalte in wenige **Lage- und Streuungsmaße**. Die folgende annotierte Altersverteilung verknüpft jede dieser Standard-Kennzahlen direkt mit ihrer Position in der Verteilung (Abbildung 9):

![Annotierte rechtsschiefe Altersverteilung mit eingezeichnetem Min, Q25, Modus, Median, Mean, Q75, Max, IQR und Spannweite](/diagrams/02-deskriptive-statistik-annotiert.drawio.svg)

*Abbildung 9: Lage- und Streuungsmaße direkt an einer rechtsschiefen Verteilung (Mittelwert = 29,7, Median = 28,0, Modus ≈ 24, IQR = 18, Spannweite = 79,7; eigene Darstellung).*

| Kategorie | Kennzahl | Standard-Erklärung (Was sie mißt) | Empfindlich gegen Ausreißer? |
|---|---|---|---|
| **Lage** | **Mittelwert (Mean)** $\bar{x}$ | Arithmetischer Durchschnitt aller Werte | **Ja, stark!** |
| **Lage** | **Median (50 %-Quantil)** | Wert genau in der Mitte der sortierten Daten | **Nein (robust)** |
| **Lage** | **Modus (Mode)** | Am häufigsten vorkommender Wert | Nein |
| **Lage** | **$p$-Quantile (Q25, Q75)** | Schwellenwerte, unter denen $p\,\%$ der Daten liegen | Nein (robust) |
| **Streuung** | **Spannweite (Range)** | $\max(x) - \min(x)$ | **Ja, extrem!** |
| **Streuung** | **Varianz ($s^2$) & Standardabweichung ($s$)** | Typische quadratische bzw. direkte Abweichung vom Mittelwert | **Ja, stark!** |
| **Streuung** | **Interquartilsabstand (IQR)** | $\text{Q75} - \text{Q25}$ (Breite der mittleren 50 %) | **Nein (robust)** |
| **Form** | **Schiefe (Skewness)** | Asymmetrie der Verteilung (rechtsschief: Mean > Median) | Ja |

:::slides-only{minutes="4" subtitle="Deskriptive Statistik"}
### Daten komprimieren: Lage- und Streuungsmaße
<div class="ml-cols">
<div class="ml-img-card">
<img src="/diagrams/02-deskriptive-statistik-annotiert.drawio.svg" alt="Annotierte rechtsschiefe Altersverteilung mit eingezeichnetem Min, Q25, Modus, Median, Mean, Q75, Max, IQR und Spannweite" style="max-height:255px;width:auto;object-fit:contain;" />
<span><strong>Abbildung 9:</strong> Min, Q25, Modus, Median, Mean, Q75, Max, IQR &amp; Spannweite direkt im Plot.</span>
</div>
<div class="ml-card" style="font-size:0.82rem;line-height:1.35;">
<strong>Standard-Definitionen (im Plot links):</strong>
<ul style="margin:0.3rem 0;padding-left:1.1rem;">
<li><strong>Mittelwert (Mean = 29,7):</strong> Arithmetischer Durchschnitt (Summe ÷ Anzahl); empfindlich gegen Ausreißer.</li>
<li><strong>Median (28,0):</strong> Mitte der sortierten Daten (50 % darunter/darüber); robust gegen Ausreißer.</li>
<li><strong>Modus (~24):</strong> Häufigster Wert (höchster Gipfel der Kurve).</li>
<li><strong>IQR (Q75 − Q25 = 18):</strong> Breite der mittleren 50 %; robust (vs. <strong>Spannweite</strong> Max − Min = 79,7).</li>
</ul>
<div style="margin-top:0.32rem;padding:0.32rem 0.55rem;border-radius:6px;background:rgba(74,158,194,0.16);border:1px solid rgba(74,158,194,0.45);font-size:0.77rem;">
<strong>Python-Kurzweg:</strong> <code>df.describe(include="all")</code> liefert alle Kennzahlen auf einen Schlag.
</div>
</div>
</div>

> **Faustregel:** Geben Sie bei schiefen Daten niemals nur den Mittelwert an, sondern immer Median und Streuung (IQR) dazu [@spiegelhalter2019art].
<!-- notes -->
Alle Kriterien aus der Tabelle direkt an der Kurve links zeigen: Min/Max bilden die Spannweite, das grüne Band ist der IQR (mittlere 50 %), und weil der Ausläufer nach rechts lang ist, liegt Mean (gestrichelt) rechts vom Median.
:::

#### Anscombe's Quartet (1973): Der Beweis, warum Sie immer plotten müssen

Können wir uns nach `df.describe()` und einem Korrelationskoeffizienten einfach zurücklehnen? Nein! Der Statistiker **Francis J. Anscombe** konstruierte 1973 vier kleine Datensätze mit je elf Wertepaaren, die bis auf mehrere Nachkommastellen **identische statistische Kennzahlen** besitzen [@anscombe1973graphs]: alle vier haben $\bar{x} = 9{,}0$, $\bar{y} = 7{,}50$, eine Standardabweichung von $s_x \approx 3{,}32$ bzw. $s_y \approx 2{,}03$, einen Korrelationskoeffizienten von **$r = 0{,}816$** und exakt dieselbe lineare Regressionsgerade $y = 3{,}0 + 0{,}5x$. Erst das Streudiagramm (Abbildung 10) enthüllt, daß nur Datensatz I tatsächlich linear ist, während Datensatz II eine gekrümmte Parabel bildet, Datensatz III durch einen einzelnen Ausreißer verzerrt wird und Datensatz IV ohne einen einzigen extremen Hebelpunkt bei $x=19$ überhaupt keinen Zusammenhang besitzt.

:::slides-and-book{minutes="3" subtitle="Explorative Datenanalyse" title="Anscombe's Quartet (1973): Identische Zahlen, vier verschiedene Welten"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/02-anscombe-quartet.drawio.svg" alt="Anscombe's Quartet von 1973: Vier völlig unterschiedliche Streudiagramme mit identischem Mittelwert, identischer Standardabweichung und identischer Korrelation r = 0,816" />
<span class="ml-caption">Abbildung 10: Anscombe's Quartet (eigene Darstellung mit den Originaldaten aus F. J. Anscombe [@anscombe1973graphs]).</span>
</div>

> **Konsequenz für Ihre Praxis:** Visualisieren zeigt oft einfacher und schneller, was sich hinter den Daten verbirgt [@anscombe1973graphs].
<!-- notes -->
Kurz die vier Teilbilder durchgehen: Nur links (I) paßt zur Geraden. II ist nichtlinear, III hat einen Ausreißer, IV hängt komplett an einem einzigen Hebelpunkt rechts.
:::

### Interaktives Experiment: Ausreißer, Mean vs. Median & Anscombe

In diesem interaktiven Experiment testen Sie selbst zwei Kernprinzipien der Explorativen Datenanalyse: Im ersten Tab verdienen 29 Personen regulär zwischen 2.150 € und 4.890 €, während Sie das Einkommen der 30. Person per Schieberegler von 0 € bis auf 250.000 € verstellen und live beobachten, wie stark Mittelwert und Standardabweichung reagieren, während Median und IQR stabil bleiben. Im zweiten Tab wählen Sie einen der vier Datensätze aus **Anscombe's Quartet** und verschieben den orange markierten Punkt live per Schieberegler, um direkt zu sehen, wie stark ein einzelner Punkt die Regressionsgerade und den Korrelationskoeffizienten $r$ verändert.

:::marimo{title="Ausreißer: Mean vs. Median & Anscombe interaktiv" source="/notebooks/marimo/02_eda_ausreisser_korrelation.py" description="Tab 1: Verstellen Sie das 30. Gehalt von 0 € bis 250.000 € und vergleichen Sie Mean vs. Median. Tab 2: Verschieben Sie live Punkte in Anscombe's Quartet und beobachten Sie r in Echtzeit."}
:::

:::slides-only{minutes="4" subtitle="Live-Experiment"}
### Live-Demo: Ausreißer & Anscombe interaktiv erleben
<iframe src="/marimo/02_eda_ausreisser_korrelation/index.html?embed=slide" title="Live-Demo Ausreißer Mean vs Median und Anscombe interaktiv" class="ml-demo-iframe"></iframe>

> **Lerneffekt:** Schon ein einzelner Tippfehler oder Hebelpunkt kann Mittelwert, Standardabweichung und Korrelation stark verzerren.
<!-- notes -->
Tab 1: Auf „10× Fehler (45k €)“ klicken (Median bleibt stabil, Mean explodiert) und kurz auch „0 €“ zeigen. Danach Tab 2 („Anscombe interaktiv“) öffnen, Datensatz III wählen und den orangenen Ausreißer mit dem Schieberegler nach unten ziehen → r springt live von 0,816 auf 1,000!
:::

### Explorative Datenanalyse (EDA) und die wichtigsten Plot-Typen

In der **Explorativen Datenanalyse (EDA)** untersuchen wir Daten systematisch in zwei Stufen: Zuerst **univariat** (jede Spalte einzeln: Verteilung, Lücken, Extremwerte) und anschließend **multivariat** (Zusammenhänge zwischen zwei oder mehr Merkmalen). Die Wahl des passenden Diagrammtyps richtet sich dabei direkt nach den Datentypen Ihrer Variablen (Abbildung 11); die folgenden Beispielgrafiken zeigen Schritt für Schritt, wie Sie **Histogramm und Boxplot** (Abbildung 12) sowie **Streudiagramm und Korrelations-Heatmap** (Abbildung 13) in der Praxis lesen:

:::slides-and-book{minutes="3" subtitle="Plot-Auswahl" title="Plot-Auswahl-Kompaß: Welches Diagramm für welche Frage?"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/02-plot-auswahl.drawio.svg" alt="Plot-Auswahl-Kompaß für numerische, kategorische, zeitliche und multivariate Daten in der Explorativen Datenanalyse" />
<span class="ml-caption">Abbildung 11: Entscheidungsübersicht für die wichtigsten Diagrammtypen in Matplotlib und Seaborn (eigene Darstellung).</span>
</div>

> **Merksatz:** Die Wahl des Diagramms folgt immer dem Datentyp und der Fragestellung, nicht dem persönlichen Geschmack.
<!-- notes -->
Die sechs Kacheln als Überblick vorstellen und auf den nächsten beiden Folien die vier wichtigsten Plot-Typen jeweils mit Beispielbild und Leseanleitung konkret zeigen.
:::

:::slides-and-book{minutes="3" subtitle="Plot-Typen im Detail I" title="Beispiel-Plots I: Histogramm & Boxplot richtig lesen"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/02-plot-beispiele-1.drawio.svg" alt="Beispielgrafiken für Histogramm links und gruppierten Boxplot rechts mit Erklärung, wofür sie verwendet werden und was man darin erkennt" />
<span class="ml-caption">Abbildung 12: Histogramm (links) für einzelne Verteilungen und gruppierter Boxplot (rechts) für faire Gruppenvergleiche (eigene Darstellung).</span>
</div>

> **Praxis-Nutzen:** Ein Histogramm enthüllt Form und Gipfel; ein Boxplot komprimiert Median, IQR und Ausreißer ideal für den Vergleich mehrerer Gruppen.
<!-- notes -->
Anhand beider Beispiel-Plots konkret zeigen, wie man die Box (Q25 bis Q75), die weiße Median-Linie und die einzelnen Ausreißer-Punkte liest.
:::

:::slides-and-book{minutes="3" subtitle="Plot-Typen im Detail II" title="Beispiel-Plots II: Streudiagramm & Korrelations-Heatmap"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/02-plot-beispiele-2.drawio.svg" alt="Beispielgrafiken für ein Streudiagramm links und eine Korrelations-Heatmap rechts mit Erklärung, wofür sie verwendet werden und was man darin erkennt" />
<span class="ml-caption">Abbildung 13: Streudiagramm (links) für Beziehungen zwischen zwei Zahlen und Korrelations-Heatmap (rechts) für viele Merkmale gleichzeitig (eigene Darstellung).</span>
</div>

> **Wichtige Ergänzung:** Die Heatmap zeigt nur *lineare* Zusammenhänge; für gekrümmte Muster oder Ausreißer prüfen Sie wichtige Paare immer zusätzlich im Streudiagramm!
<!-- notes -->
Hier schließt sich der Kreis zu Anscombe's Quartet: Die Heatmap ist ideal für den schnellen Überblick über 15 Spalten, aber verdächtige Paare werden immer im Scatterplot gegengeprüft.
:::

#### Weitere wichtige Plot-Typen im Buch: Balkendiagramm, Liniendiagramm & Violinplot

Um alle sechs Kategorien unseres Plot-Auswahl-Kompasses vollständig abzudecken, zeigt Abbildung 14 auch **Balkendiagramm** (für kategorische Häufigkeiten), **Liniendiagramm** (für zeitliche Trends und Saisonalität) sowie den **Violinplot** (der einen Boxplot um die volle Dichtekurve erweitert und dadurch etwa Doppelgipfel sichtbar macht, die ein normaler Boxplot verbirgt):

![Beispielgrafiken für Balkendiagramm, Liniendiagramm und Violinplot mit Erklärung, wofür sie verwendet werden und was man darin erkennt](/diagrams/02-plot-beispiele-3.drawio.svg)

*Abbildung 14: Balkendiagramm (links), Liniendiagramm (Mitte) und Violinplot (rechts) vervollständigen alle sechs Kategorien des Plot-Auswahl-Kompasses (eigene Darstellung).*

:::slides-only{layout="section" minutes="0.5"}
# Data Cleaning & Biases
## Rohdaten bereinigen und systematische Daten-Fallen entlarven
:::

### Data Cleaning und Feature Engineering in der Praxis

Reale Rohdaten sehen fast nie so sauber aus wie Lehrbuchtabellen. Ein typischer Kredit-Datensatz aus der Praxis enthält häufig genau jene Fehler, die Sie vor jeder Analyse und jedem Modelltraining systematisch aufspüren müssen:
- **Falsches Trennzeichen beim Einlesen:** Europäische CSV-Dateien trennen Spalten oft mit Semikolon (`;`) statt Komma (`,`), so daß `pd.read_csv(pfad)` zunächst alle Daten in eine einzige Spalte quetscht (Lösung: `sep=";"`).
- **Text in Zahlenspalten:** Einzelne fehlerhafte Einträge wie `"Siebzig"` oder `"Zu viel"` zwingen Python dazu, eine gesamte Zahlenspalte als Text (`object`) einzulesen (Lösung: gezielt prüfen mit `pd.to_numeric(..., errors="coerce")`, Ursache klären und korrigieren oder entfernen).
- **Fehlende Werte (*Missing Values*) & Imputation:** Je nach Ursache löschen (`dropna`), durch robuste Werte wie den **Median** ersetzen (*Imputation*) oder fehlende Angaben als eigene Kategorie (`"unbekannt"`) sichtbar behalten.
- **Duplikate & offensichtliche Ausreißer:** Doppelte Zeilen entfernen (`drop_duplicates()`) und unplausible Extremwerte (etwa ein Tippfehler-Einkommen von 3,365 Billionen Euro statt 3.365 Euro) prüfen, bevor sie jede Statistik verzerren.
- **Feature Engineering (neue Merkmale erzeugen):** Oft wird ein Muster erst sichtbar, wenn Sie vorhandene Spalten klug umformen, etwa eine Songdauer von Millisekunden in Minuten umrechnen, aus einer feinen Darlehenshöhe sinnvolle **Darlehensklassen** bilden oder aus Geschwister- und Elternanzahl im Titanic-Datensatz die **Familiengröße** berechnen.

:::slides-only{minutes="3" subtitle="Praxis · Datenaufbereitung"}
### Data Cleaning & Feature Engineering
- **Einlesefehler:** Falsches Trennzeichen (Semikolon statt Komma) oder fehlende Spaltenköpfe beim Import korrigieren.
- **Versteckte Textwerte:** Einzelne Einträge wie „Siebzig“ oder „Zu viel“ verwandeln eine ganze Zahlenspalte in Text.
- **Fehlende Werte & Duplikate:** Bewußt entscheiden zwischen Löschen, robuster **Imputation** (z. B. Median) oder eigener Kategorie.
- **Ausreißer prüfen:** Echter Extremfall (behalten) vs. offensichtlicher Meß- oder Tippfehler (korrigieren/entfernen).
- **Feature Engineering:** Fachlich sinnvolle neue Merkmale bauen (z. B. Dauer in Minuten, Alters- oder Darlehensklassen).

> **Wichtige Warnung (Ausblick VL 6):** Bei ML-Modellen Imputationswerte (Median/Mean) immer **nur** auf den Trainingsdaten berechnen (sonst *Data Leakage*).
<!-- notes -->
Die realen Beispiele aus dem Loan-Notebook („Siebzig“, „Zu viel“, Einkommen 3.365.000.000.000) kommen bei Studierenden sehr gut an, weil genau solche Fehler im echten Leben passieren.
:::

### Systematische Daten- und Analyse-Fallen (Bias-Landschaft & Kern-Auswahl)

Über fehlerhafte Grafiken und Scheinkorrelationen hinaus existiert in Statistik, Psychologie und Data Science eine ganze **Landschaft systematischer Verzerrungen (*Biases*)**, die an jeder Station des Workflows (Erhebung, Messung, Analyse und menschliche Interpretation) auftreten können. Abbildung 15 faßt diese Taxonomie auf Basis der systematischen Arbeit von **Harini Suresh und John V. Guttag** [@suresh2021harm] sowie des **Oxford Catalogue of Bias** [@cebm2017catalogofbias] zusammen, bevor wir sechs für diesen Kurs besonders lehrreiche Daten-Fallen im Detail betrachten (Abbildung 16):

:::slides-and-book{minutes="2" subtitle="Systematische Schwächen · Gesamtüberblick" title="Die gesamte Bias-Landschaft im Data-Science-Workflow"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/02-bias-landschaft.drawio.svg" alt="Gesamtübersicht über 20 statistische und kognitive Biases in vier Phasen des Data-Science-Workflows: Erhebung, Messung, Analyse und Interpretation" />
<span class="ml-caption">Abbildung 15: Breite Landkarte typischer Biases entlang des Data-Science-Workflows (eigene Synthese nach H. Suresh &amp; J. V. Guttag [@suresh2021harm] und dem Oxford Catalogue of Bias [@cebm2017catalogofbias]; grün markiert: unsere 6 Detailbeispiele).</span>
</div>

> **Einordnung:** Es gibt dutzende dokumentierte Biases [@suresh2021harm]; entscheidend ist, in *jeder* Projektphase bewußt nach blinden Flecken zu suchen.
<!-- notes -->
Bewußt zuerst die Breite der Bias-Landschaft mit klarer Primärquelle zeigen (Suresh & Guttag, EAAMO 2021 & Oxford Catalogue of Bias), damit klar ist, daß die nächsten 6 eine didaktische Auswahl für die Praxis sind (weitere wie Base-Rate Fallacy und Proxy-/Automation-Bias vertiefen wir in VL 6 und VL 9).
:::

:::slides-and-book{minutes="3" subtitle="Systematische Schwächen · Detailauswahl" title="Sechs besonders praxisrelevante Daten-Fallen im Detail"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/02-bias-uebersicht.drawio.svg" alt="Graphische Übersicht über sechs ausgewählte Daten- und Analyse-Fallen: Survivorship Bias, Selection Bias, Measurement Bias, Confounding, Simpson's Paradox und Confirmation Bias bzw. p-Hacking" />
<span class="ml-caption">Abbildung 16: Sechs zentrale Daten- und Analyse-Fallen im Detail (Auswahl für diesen Kurs; Basis: Suresh &amp; Guttag [@suresh2021harm], Wald [@wald1980survivorship] und Bickel et al. [@bickel1975sex]).</span>
</div>

> **Zentrale Erkenntnis:** Die gefährlichsten Fehler einer Datenanalyse werfen keine Python-Fehlermeldung, sondern stecken in fehlenden Daten, Stichprobenfehlern und falschen Aggregationen.
<!-- notes -->
Kurz die beiden berühmtesten Geschichten (Survivorship Bias: Wald 1943 Bomber-Einschußlöcher; Simpson's Paradox: UC Berkeley 1975) herausgreifen und die vier weiteren Biases knapp einordnen.
:::

Zwei dieser sechs Fallen sind besonders einprägsam und begegnen Ihnen in Wirtschaft, Psychologie und Medizin immer wieder:
- **Survivorship Bias (Abraham Wald, 1943):** Im Zweiten Weltkrieg untersuchte die US-Luftwaffe die Einschußlöcher zurückgekehrter Bomber, um die am häufigsten getroffenen Stellen (Flügel und Rumpf) stärker zu panzern. Der Statistiker **Abraham Wald** erkannte den Denkfehler [@wald1980survivorship]: Die Stichprobe enthielt **nur Flugzeuge, die es lebend zurückgeschafft hatten**. Dort, wo kaum Treffer gezählt wurden (Motoren und Cockpit), überlebten die Maschinen einen Treffer schlicht nicht und fehlten deshalb im Datensatz. Derselbe Effekt verzerrt Analysen erfolgreicher Startups, aktiver Investmentfonds oder klinischer Studien mit hohen Abbruchquoten (*Dropout*).
- **Simpson's Paradox (Simpson 1951 / UC Berkeley 1975):** Bereits 1951 beschrieb **Edward H. Simpson** das statistische Phänomen, daß sich ein Zusammenhang nach Aggregation über Untergruppen vollständig umkehren kann [@simpson1951paradox]. Berühmt wurde der Fall der University of California, Berkeley: 1973 geriet die Universität in den Verdacht systematischer Diskriminierung, weil insgesamt **44 % der männlichen**, aber nur **35 % der weiblichen** Bewerberinnen zugelassen wurden. **Peter J. Bickel, Eugene A. Hammel und J. William O'Connell** zeigten 1975 in *Science* nach Aufschlüsselung auf einzelne Fachbereiche das Gegenteil [@bickel1975sex]: Innerhalb der Fachbereiche wurden Frauen nicht benachteiligt, sondern im gewichteten Mittel sogar leicht häufiger zugelassen. Der scheinbare Gesamteffekt entstand allein dadurch, daß sich Frauen überproportional auf besonders umkämpfte Fachbereiche mit niedrigen Zulassungsquoten (für alle Geschlechter) beworben hatten.

:::vertiefung{title="Vertiefung 2: Wichtige statistische Verteilungen & was ein p-Wert aussagt"}
Viele statistische Verfahren und ML-Verlustfunktionen bauen auf wenigen Grundverteilungen auf (Abbildung 17; ausführliche Formeln finden Sie in [Anhang B: Mathematik](/anhang-b-mathematik/)):

![Visueller Vergleich von Normalverteilung, diskreter Poisson-Verteilung und rechtsschiefer Exponentialverteilung](/diagrams/02-verteilungen.drawio.svg)

*Abbildung 17: Normal-, Poisson- und Exponentialverteilung im direkten visuellen Vergleich (eigene Darstellung).*

- **Normalverteilung (Gauß-Glockenkurve):** Entsteht häufig, wenn sich viele kleine, unabhängige Einflüsse addieren (z. B. Körpergröße, Meßfehler). Symmetrisch um den Mittelwert $\mu$; rund 68 % aller Werte liegen innerhalb von $\mu \pm 1\sigma$, rund 95 % innerhalb von $\mu \pm 2\sigma$.
- **Poisson-Verteilung:** Modelliert die Anzahl seltener, unabhängiger Ereignisse in einem festen Zeit- oder Raumintervall (z. B. Anrufe pro Minute in einer Hotline, Serverausfälle pro Woche).
- **Exponentialverteilung:** Beschreibt die Wartezeit bis zum nächsten Ereignis (z. B. Zeit bis zum nächsten Maschinenausfall).
- **Gesetz der großen Zahlen:** Je größer eine zufällige Stichprobe $n$, desto verläßlicher nähert sich der empirische Stichprobenmittelwert dem wahren Erwartungswert an.

**Kurze Einordnung zum $p$-Wert beim Hypothesentesten:** Wenn Sie eine Hypothese prüfen (z. B. ob ein Zusammenhang von Null verschieden ist), testet ein statistischer Test die **Nullhypothese** $H_0$ („In Wahrheit besteht kein Effekt“). Der **$p$-Wert** gibt an, *wie wahrscheinlich ein mindestens so extremes Datenmuster wäre, falls $H_0$ wahr ist*. Ein kleiner $p$-Wert (z. B. $p < 0{,}05$) spricht gegen reinen Zufall; er ist jedoch **kein** Maß für praktische Wichtigkeit. Bei sehr großen Stichproben (wie unseren 90.000 Spotify-Songs!) wird selbst ein winziger, praktisch irrelevanter Zusammenhang hochsignifikant ($p < 0{,}001$) [@spiegelhalter2019art]. Deshalb prüfen Sie immer **beides**: statistische Signifikanz **und** praktische Effektstärke!
:::

---

## Case Study: 90.000 Songs auf Spotify

*Stufe 2: Anwendung in der Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Case Study
## Explorative Datenanalyse von 90.000 Spotify-Songs
:::

Wenden wir nun alle fünf Schritte unseres Data-Science-Workflows auf einen echten, interdisziplinär leicht zugänglichen Datensatz an: den öffentlichen Datensatz `spotify-tracks-dataset` von Maharshi Pandya [@pandya2022spotify] (**114.000 Rohzeilen** und 21 Rohspalten inkl. `Unnamed: 0`; nach Bereinigung von Genre-Duplikaten **89.741 eindeutige Songs** mit 20 Merkmalen) mit Metadaten wie Künstler, Album, Genre und **Popularität** (0 bis 100) sowie Audio-Merkmalen wie `danceability`, `energy`, `loudness`, `tempo` (BPM), `duration_ms` und `instrumentalness`.

### Schritt 1 & 2: Datensatz-Ausschnitt und 4 prüfbare Hypothesen

Ein erster Blick auf die ersten Zeilen (`df.head()`) macht sofort greifbar, womit wir arbeiten:

| Unnamed: 0 | track_id | artists | track_name | popularity | duration_ms | danceability | energy | track_genre |
|---|---|---|---|---|---|---|---|---|
| 0 | `5SuOikwi...` | Gen Hoshino | Comedy | 73 | 230.666 | 0,676 | 0,461 | acoustic |
| 1 | `4qPNDBW1...` | Ben Woodward | Ghost (Acoustic) | 55 | 149.610 | 0,420 | 0,166 | acoustic |
| 2 | `1iJBSr7s...` | Ingrid Michaelson;ZAYN | To Begin Again | 57 | 210.826 | 0,438 | 0,359 | acoustic |
| 3 | `6lfxq3CG...` | Kina Grannis | Can't Help Falling In Love | 71 | 201.933 | 0,266 | 0,060 | acoustic |

Vor der Auswertung formulieren wir **vier konkrete, widerlegbare Hypothesen**:
- **Hypothese 1:** Unter den beliebtesten Liedern (Popularität > 95) ist das Genre *Pop* am häufigsten vertreten.
- **Hypothese 2:** Es gibt einen deutlichen linearen Zusammenhang zwischen Popularität, Songlänge (`duration_ms`) und Tempo (`tempo`).
- **Hypothese 3:** Einzelne Audio-Merkmale (wie `danceability` oder `energy`) korrelieren sehr stark mit der Popularität.
- **Hypothese 4:** Zwischen `instrumentalness` (Anteil ohne Gesang) und `popularity` besteht ein starker statistischer Zusammenhang.

:::slides-only{minutes="3" subtitle="Case Study Spotify · Schritt 1 & 2"}
### Datensatz-Ausschnitt & 4 prüfbare Hypothesen (Spotify)

| artists | track_name | popularity | duration_ms | danceability | track_genre |
|---|---|---|---|---|---|
| Gen Hoshino | Comedy | 73 | 230.666 | 0,676 | acoustic |
| Ben Woodward | Ghost (Acoustic) | 55 | 149.610 | 0,420 | acoustic |
| Ingrid Michaelson;ZAYN | To Begin Again | 57 | 210.826 | 0,438 | acoustic |

- **H1:** In den Top-Songs (Popularität > 95) dominiert *Pop*.
- **H2:** Popularität hängt deutlich mit Songlänge und Tempo zusammen.
- **H3:** Einzelne Audio-Features erklären Popularität sehr stark.
- **H4:** Zwischen `instrumentalness` und `popularity` besteht ein starker Zusammenhang.

> **Datenumfang:** 114.000 Rohzeilen (20 Merkmale + `Unnamed: 0`) → nach Bereinigung von Genre-Duplikaten **89.741** eindeutige Songs [@pandya2022spotify].
<!-- notes -->
An der kleinen Ausschnitt-Tabelle sofort zeigen, was auffällt: `duration_ms` ist in Millisekunden (230.666 ms ≈ 3,8 Min.), mehrere Künstler sind durch Semikolon getrennt (`Ingrid Michaelson;ZAYN`).
:::

### Schritt 3: Deskriptive Analyse (`df.describe()`), Data Cleaning & Feature Engineering

Der folgende kompakte Python-Ausschnitt zeigt den Einstieg mit `pandas` samt anschließendem Original-Output von `df_spotify.describe(include="all")` (Abbildung 18):

```python
import pandas as pd

# 1. Rohdaten einlesen & statistischen Überblick erzeugen
df = pd.read_csv("spotify_tracks.csv")
print(df.describe(include="all"))

# 2. Data Cleaning: technische Indexspalte, fehlende Werte & Duplikate bereinigen
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.dropna(subset=["artists", "track_name"])
df = df.drop_duplicates(subset=["track_id"])

# 3. Feature Engineering: Millisekunden -> lesbare Minuten
df["duration_min"] = df["duration_ms"] / 60_000
```

:::slides-and-book{minutes="3" subtitle="Case Study Spotify · Schritt 3" title="Deskriptive Analyse: Was df.describe() sofort aufdeckt"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/02-orig-spotify-describe.png" alt="Originalausgabe von df_spotify.describe(include='all') aus dem Spotify-Notebook mit 114.000 Zeilen, fehlendem Wert bei artists, Unnamed: 0, popularity min=0 und duration_ms max=5,237 Millionen" style="background:#ffffff;padding:4px;" />
<span class="ml-caption">Abbildung 18: Reale Ausgabe von <code>df_spotify.describe(include="all")</code> aus dem Spotify-Notebook [@pandya2022spotify].</span>
</div>

> **Vier sofortige Funde:** (1) Überflüssige Spalte `Unnamed: 0`; (2) `artists` hat 113.999 statt 114.000 Zeilen (fehlender Wert); (3) `track_name` zählt nur 73.608 eindeutige Titel (Duplikat-Signal; Prüfung via `track_id` ergibt 24.259 Genre-Duplikate); (4) `duration_ms` reicht von 0 ms bis 5,24 Mio. ms (87 Minuten!).
<!-- notes -->
Die vier echten Datenprobleme direkt in der Tabelle zeigen! Ohne diesen einen Befehl `describe()` hätten wir Duplikate, fehlende Werte und 0-Sekunden-Songs unbemerkt ins Modell geschickt.
:::

### Schritt 4: Eine Hypothese detailliert prüfen (Plot + statistischer Test)

Wie prüft und widerlegt man eine Hypothese sauber? Gehen wir **Hypothese 3 & 4** (*„Starker Zusammenhang zwischen einzelnen Audio-Merkmalen, insbesondere `instrumentalness`, und `popularity`“*) exemplarisch Schritt für Schritt durch:

1. **Hypothesen formal aufstellen:**
   - Nullhypothese $H_0$: Zwischen `instrumentalness` und `popularity` besteht kein linearer Zusammenhang (Korrelationskoeffizient $\rho = 0$).
   - Alternativhypothese $H_1$: Es besteht ein substantieller linearer Zusammenhang. Für unsere praktische Frage legen wir vorab eine Mindest-Effektstärke von $|r| \ge 0{,}30$ als „deutlich“ fest.
2. **Visuell untersuchen (Plot):** Abbildung 19 aus dem Spotify-Notebook zeigt die zehn am stärksten mit `popularity` korrelierten numerischen Merkmale (fünf positive links, fünf negative rechts). Kein einziges Merkmal erreicht auch nur $|r| = 0{,}10$!
3. **Statistisch testen:** Für `instrumentalness` ergibt sich ein Korrelationskoeffizient von **$r = -0{,}0951$**. Das Bestimmtheitsmaß beträgt lediglich $r^2 \approx 0{,}009$; `instrumentalness` erklärt also weniger als **1 %** der Streuung in der Popularität. Ein klassischer Signifikanztest für den Korrelationskoeffizienten ($t = r \sqrt{\frac{n-2}{1-r^2}}$ bei $n = 89.741$) liefert dennoch $t \approx -28{,}6$ und $p < 0{,}0001$.
4. **Entscheidender Lerneffekt:** Der winzige $p$-Wert zeigt zwar wegen der riesigen Stichprobe ($n = 89.741$), daß die sehr schwache negative Tendenz kein bloßer Zufall ist; **praktisch ist die Effektstärke ($r = -0{,}0951$, $r^2 < 1\,\%$) jedoch winzig.** Unsere Ausgangshypothese eines *starken* Zusammenhangs (H4) ist damit klar **widerlegt**!

:::slides-and-book{minutes="4" subtitle="Case Study Spotify · Schritt 4 (Hypothesenprüfung)" title="Hypothesenprüfung im Detail: Plot + statistischer Test (H3 & H4)"}
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-spotify-h3.png" alt="Balkendiagramm der 10 am stärksten mit Popularität korrelierten Audio-Merkmale im Spotify-Datensatz: loudness +0,05 bis instrumentalness -0,095" style="background:#ffffff;padding:4px;" />
<span><strong>Abbildung 19 (Realer Notebook-Plot, H3 &amp; H4):</strong> Alle 10 stärksten Einzelkorrelationen liegen unter |<em>r</em>| = 0,10 [@pandya2022spotify].</span>
</div>
<div class="ml-card">
<strong>Geprüfte Hypothese (H4):</strong> <em>Rein instrumentale Songs (<code>instrumentalness</code>) hängen stark mit der Popularität zusammen.</em>
<ul>
<li><strong>1. Test-Ansatz:</strong> <em>H</em><sub>0</sub>: <em>ρ</em> = 0 vs. praxisrelevanter Effekt (|<em>r</em>| ≥ 0,30).</li>
<li><strong>2. Messung:</strong> Korrelationskoeffizient <em>r</em> = −0,0951 (<em>r</em><sup>2</sup> &lt; 1 % erklärte Varianz).</li>
<li><strong>3. Stat. Test (<em>n</em> = 89.741):</strong> <em>t</em> ≈ −28,6, <em>p</em> &lt; 0,0001 (signifikant wegen riesigem <em>n</em>).</li>
<li><strong>4. Urteil:</strong> Praktischer Effekt minimal → H4 <strong>widerlegt</strong>!</li>
</ul>
</div>
</div>

> **Wichtige Statistik-Lektion:** Bei großen Datensätzen wird fast jeder winzige Effekt „statistisch signifikant“ (*p* < 0,05); entscheidend ist immer die **Effektstärke**!
<!-- notes -->
Diese Folie zeigt Studierenden exemplarisch, wie man eine Hypothese sauber definiert, plottet, testet und zwischen statistischer Signifikanz (p-Wert) und praktischer Relevanz (Effektstärke r / r²) unterscheidet.
:::

### Schritt 5: Ergebnisse aller 4 Hypothesen und welche Faktoren zusammenwirken

Auch die beiden weiteren realen Plots aus dem Spotify-Notebook bestätigen dieses Bild unmittelbar (Abbildung 20a und 20b):

<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-spotify-h1.png" alt="Balkendiagramm der Genre-Verteilung für Spotify-Songs mit Popularität über 95: Pop, Latino und Latin liegen mit je 4 Songs gleichauf an der Spitze" />
<span><strong>Abbildung 20a (Hypothese 1, Popularität &gt; 95):</strong> <em>Pop</em> liegt mit 4 Songs gleichauf mit <em>Latino</em> und <em>Latin</em> (je 4), gefolgt von <em>Reggae</em>, <em>Dance</em> und <em>Reggaeton</em> (je 3) [@pandya2022spotify].</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-spotify-h2.png" alt="Korrelations-Heatmap zwischen popularity, duration_ms und tempo im Spotify-Datensatz mit Werten von -0,01 und +0,01" />
<span><strong>Abbildung 20b (Hypothese 2, Heatmap):</strong> Korrelationskoeffizient zwischen <code>popularity</code> und <code>duration_ms</code> liegt bei −0,01, zu <code>tempo</code> bei +0,01 (kein linearer Zusammenhang) [@pandya2022spotify].</span>
</div>
</div>

| Hypothese | Empirischer Befund im Spotify-Datensatz | Urteil |
|---|---|---|
| **H1:** *Pop* dominiert die Top-Songs (> 95) | *Pop* (4) teilt sich die Spitze gleichauf mit *Latino* (4) und *Latin* (4), gefolgt von *Reggae*, *Dance* und *Reggaeton* (je 3). | **Teilweise bestätigt** |
| **H2:** Popularität hängt mit Länge & Tempo zusammen | Korrelationskoeffizient zu `duration_ms`: $-0{,}01$; zu `tempo`: $+0{,}01$ (nahe Null). | **Widerlegt** |
| **H3:** Einzelne Audio-Features erklären Popularität stark | Selbst die stärksten Einzelmerkmale (`loudness` $+0{,}05$, `explicit` $+0{,}04$) bleiben minimal. | **Widerlegt** |
| **H4:** Starker Zusammenhang `instrumentalness` ↔ `popularity` | Korrelationskoeffizient $r = -0{,}0951$ ($r^2 < 1\,\%$); trotz kleinem $p$-Wert praktisch sehr schwach. | **Widerlegt** |

**Erklären die Attribute im Datensatz also gar nicht, was populär ist?**
Einzeln und linear betrachtet tatsächlich fast gar nicht (alle Korrelationskoeffizienten liegen unter $0{,}10$, also jeweils unter **1 %** erklärter Varianz $r^2$). Selbst wenn Sie alle rund 15 Audio-Attribute gemeinsam in eine einfache lineare Regression ([Vorlesung 04](/04-ueberwachtes-lernen-regression/)) stecken, bewegt sich die Erklärungskraft (als grobe Größenordnung zur Illustration) typischerweise nur bei etwa **5 bis 10 %**, weil ein rein lineares Modell Wechselwirkungen zwischen Merkmalen übersieht (Abbildung 21).

In der Praxis wirken die Attribute im Datensatz erst als **nichtlineare Kombinationen (Kontextmuster)** zusammen:
- **Muster A (Mainstream-Zusammenspiel):** Erst wenn **fünf Attribute gleichzeitig** ineinander greifen (z. B. `track_genre` in Pop/Dance/Latin + `danceability` > 0,65 + `loudness` > −6 dB + `instrumentalness` < 0,05 + Dauer ca. 2,5 bis 3,5 Minuten), steigt die Popularitäts-Wahrscheinlichkeit merklich über den Durchschnitt.
- **Muster B (Gegensätzliche Wirkung je nach Genre):** Niedrige `energy` kombiniert mit hoher `acousticness` charakterisiert erfolgreiche Tracks im Genre *Acoustic* oder *Folk*, drückt aber im Genre *EDM* oder *Club* die Popularität deutlich nach unten. In einer globalen linearen Korrelation über alle 90.000 Songs heben sich diese gegensätzlichen Effekte rechnerisch fast auf Null auf!

Genau deshalb benötigen wir nach der Explorativen Datenanalyse **nichtlineare Machine-Learning-Modelle** wie Entscheidungsbäume und Ensembles ([Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/)) oder neuronale Netze ([Vorlesung 07](/07-neuronale-netze/)), die solche mehrstufigen Merkmalskombinationen systematisch aus den Daten lernen.

:::slides-only{minutes="2" subtitle="Case Study Spotify · Schritt 5 (Übersicht)"}
### Überblick aller 4 Hypothesen: Was sagen die Einzelmerkmale?
- **H1 (Pop in Top-Songs > 95):** *Teilweise bestätigt* (Pop, Latino & Latin liegen mit je 4 Songs gleichauf).
- **H2 (Länge & Tempo):** *Widerlegt* (Korrelationskoeffizient −0,01 bzw. +0,01).
- **H3 & H4 (Audio-Features / Instrumentalness):** *Widerlegt* (alle Einzel-Korrelationskoeffizienten |*r*| < 0,10, also *r*<sup>2</sup> < 1 %).
- **Zwischenfazit:** Ein einzelnes Audio-Attribut allein erklärt Popularität linear fast gar nicht.

> **Nächste Frage:** Wie verändert sich das Bild, wenn wir mehrere Attribute nichtlinear kombinieren?
<!-- notes -->
Die vier Hypothesen knapp zusammenfassen und direkt auf die nächste Folie überleiten, die genau zeigt, wie viele Attribute gemeinsam und über welche nichtlinearen Muster Popularität erklären.
:::

:::slides-and-book{minutes="3" subtitle="Case Study Spotify · Muster & Kombinationen" title="Wie viele Attribute zusammen Popularität erklären (Muster im Detail)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/02-spotify-kombination.drawio.svg" alt="Vergleich der Erklärungskraft bei Spotify: 1 einzelnes Attribut linear unter 1 Prozent, alle ~15 Attribute linear etwa 5 bis 10 Prozent, nichtlineare Kombinationen Audio mal Genre deutlich höher, rechts zwei konkrete Muster A und B" />
<span class="ml-caption">Abbildung 21: Warum Einzelkorrelationen scheitern und erst nichtlineare Kombinationen aus Audio-Features und Genre aussagekräftige Muster im Spotify-Datensatz liefern (eigene Darstellung).</span>
</div>

> **Brücke zu Teil II & III:** Wo einfache lineare Statistik an ihre Grenzen stößt, lernen Entscheidungsbäume (VL 5) und neuronale Netze (VL 7) gezielt solche mehrdimensionalen Kombinationen.
<!-- notes -->
Links die drei Stufen durchgehen (1 Merkmal < 1 %, ~15 Merkmale linear ~5–10 %, nichtlineare Kombinationen deutlich höher). Rechts an Muster A (5 Attribute als Zahnräder) und Muster B (niedrige Energy + hohe Acousticness wirkt in Acoustic positiv, in EDM negativ → hebt sich linear auf!) greifbar machen, warum wir später Bäume und Deep Learning brauchen.
:::

#### Vertiefende Detailanalyse im Buch: Vorzeichen-Aufhebung und Modellstufen im Vergleich

Abbildung 22 zerlegt diesen zentralen Befund noch einmal anschaulich in zwei Perspektiven: **Links** sehen Sie visuell, warum der globale lineare Korrelationskoeffizient über alle 89.741 Songs nahe Null liegt. Im Genre *Acoustic / Folk* geht eine niedrige `energy` mit höherer Popularität einher (fallender grüner Trend), während im Genre *EDM / Dance* genau umgekehrt eine hohe `energy` die Popularität steigert (steigender petrolfarbener Trend). Legt eine globale lineare Statistik eine einzige Gerade durch beide Gruppen zusammen (gestrichelte Linie), **heben sich die gegenläufigen Effekte nahezu vollständig auf** ($r \approx 0{,}00$); ein Muster, das eng mit *Simpson's Paradox* verwandt ist! **Rechts** zeigt die Stufenleiter, wie sich die erklärte Varianz ($R^2$) schrittweise verändert, je mehr Attribute und Wechselwirkungen ein Modell berücksichtigen darf:

![Detailanalyse Spotify: Links Vorzeichen-Aufhebung zwischen Acoustic/Folk (negativer Trend) und EDM/Dance (positiver Trend) bei Energy gegen Popularität mit globaler Gerade nahe Null; rechts vierstufiger Zuwachs der erklärten Varianz R² von 1 Attribut über 5 und 15 lineare Attribute bis zu nichtlinearen Audio-mal-Genre-Interaktionen](/diagrams/02-spotify-muster-analyse.drawio.svg)

*Abbildung 22: Vertiefende Detailanalyse der Spotify-Merkmalskombinationen: Vorzeichen-Aufhebung über Genres (links) und stufenweiser Zuwachs der erklärten Varianz $R^2$ (rechts; eigene Darstellung).*

Die vier Analysestufen lassen sich systematisch gegenüberstellen:

| Analysestufe | Eingesetzte Attribute | Modelltyp & Kurs-Kapitel | Erklärungskraft ($R^2$, grobe Größenordnung zur Illustration) | Was das Modell erfaßt (und was nicht) |
|---|---|---|---|---|
| **Stufe 1** | 1 einzelnes Audio-Merkmal (z. B. `instrumentalness`) | Einfache lineare Korrelation (VL 2) | **< 1 %** ($r^2 \le 0{,}009$, gemessen) | Nur ein isolierter globaler Trend; blind für alle anderen Eigenschaften. |
| **Stufe 2** | Top-5 Audio-Merkmale (ohne `track_genre`) | Multiple lineare Regression (VL 4) | **~3 %** *(zur Illustration)* | Summiert einzelne lineare Effekte, übersieht aber jede Wechselwirkung. |
| **Stufe 3** | Alle ~15 Audio-Attribute gemeinsam | Multiple lineare Regression (VL 4) | **~5–10 %** *(zur Illustration)* | Kombiniert alle numerischen Spalten additiv, scheitert aber an gegensätzlichen Genre-Trends (links). |
| **Stufe 4** | Audio-Attribute **×** `track_genre` (Wechselwirkungen) | Entscheidungsbäume / Ensembles (VL 5) & Neuronale Netze (VL 7) | **Deutlich höher** *(zur Illustration)* | Lernt kontextabhängige Wenn-Dann-Kombinationen (z. B. *Muster A* & *Muster B*); ein unvorhersagbarer Rest (Zufall / Musikgeschmack) bleibt dennoch bestehen. |

*Hinweis: Die Angaben in den Stufen 2 bis 4 dienen als grobe Größenordnung zur Illustration; die gemessenen Einzelkorrelationen in Stufe 1 stammen direkt aus der Spotify-Auswertung oben.*

> **Begleitendes `uv`- & Colab-Notebook (Hands-on EDA):** Reproduzieren Sie die gesamte Data-Cleaning-, Korrelations- und Hypothesenprüfung der Spotify-Case-Study selbständig im Übungs-Notebook ([`02_spotify_eda.ipynb`](/notebooks/exercises/02_spotify_eda.ipynb) · [In Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/02_spotify_eda.ipynb)) und vergleichen Sie Ihre Ergebnisse mit der Musterlösung ([`02_spotify_eda_loesung.ipynb`](/notebooks/solutions/02_spotify_eda_loesung.ipynb) · [Lösung in Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/02_spotify_eda_loesung.ipynb)). Lokal genügt im Projektverzeichnis `uv sync && uv run jupyter lab`.

*(Hinweis für das Selbststudium: Ein zweites, durchgängiges Referenz-Fallbeispiel auf dem **Titanic-Datensatz**, das den gesamten Bogen von multivariater Data-Science-Exploration über Feature Engineering bis zu den Machine-Learning-Modellen aus Teil II schlägt, finden Sie direkt in [Anhang E1: Fallbeispiel Titanic End-to-End](/anhang-e1-titanic-end-to-end/).)*

---

## Zusammenfassung

*Stufe 1 bis 2: Kernaussagen für die Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Zusammenfassung & Ausblick
## Praxis-Checkliste, Kausale Inferenz & Vorschau auf VL 03
:::

### Praxis-Checkliste: 5 Fragen für jede Datenanalyse

1. **Ist meine Frage falsifizierbar?** Weiß ich vorab, welches Ergebnis meine Hypothese widerlegen würde?
2. **Wer oder was fehlt in den Daten?** Habe ich auf *Survivorship Bias*, *Selection Bias* und Duplikate geprüft?
3. **Habe ich die Daten geplottet?** Verlasse ich mich nicht blind auf `mean`, `std` und Korrelationskoeffizienten (*Anscombe's Quartet*)?
4. **Sind meine Achsen und Maßstäbe konsistent?** Beginnen Balken bei 0, und ergeben Kreisdiagramme exakt 100 %?
5. **Habe ich Effektstärke und Untergruppen geprüft?** Unterscheide ich $p$-Wert von praktischer Relevanz, und habe ich auf *Confounder* und *Simpson's Paradox* geprüft?

:::slides-only{minutes="2" subtitle="Zusammenfassung · Praxis-Checkliste"}
### 5 Fragen für jede Datenanalyse
1. **Ist meine Frage falsifizierbar?** Weiß ich vorab, was meine Hypothese widerlegt?
2. **Wer oder was fehlt?** Habe ich auf *Survivorship Bias*, *Selection Bias* und Duplikate geprüft?
3. **Habe ich geplottet?** Niemals blind auf `mean`, `std` oder $r$ vertrauen (*Anscombe's Quartet*).
4. **Stimmen Achsen & Maßstäbe?** Balken starten bei 0, Kreisdiagramme ergeben exakt 100 %.
5. **Effektstärke & Untergruppen geprüft?** $p$-Wert ≠ Relevanz; stets auf *Confounder* & *Simpson's Paradox* testen.

> **Kompaß:** Gute Datenarbeit widerlegt falsche Annahmen früh, bevor sie in teure Modelle einfließen.
<!-- notes -->
Die fünf Prüffragen als kompakten Merksatz-Anker abschließen und anschließend zur Ausblicksfolie auf Vorlesung 03 überleiten.
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus & Vorschau auf die nächste Vorlesung*

Zwei Forschungs- und Praxisbereiche knüpfen unmittelbar an diese Vorlesung an. Erstens liefert die **Kausale Inferenz (*Causal Inference*)** das methodische Werkzeug, um von bloßen Korrelationen zu echten Ursache-Wirkungs-Aussagen zu gelangen: über randomisierte kontrollierte Experimente (**A/B-Tests**), natürliche Experimente sowie grafische **Kausalgraphen (Directed Acyclic Graphs, DAGs)** [@pearl2009causality], mit denen Confounder systematisch kontrolliert werden. Zweitens wandelt sich das moderne Data Engineering rasant: Statt schwerfälliger Großcluster verarbeiten spaltenorientierte Werkzeuge wie **DuckDB** oder **Polars** heute Millionen Zeilen auf einem einzigen Laptop in Sekundenbruchteilen, während Unternehmen strukturierte Tabellen und unstrukturierte Rohdaten zunehmend in **Lakehouse-Architekturen** vereinen.

In [Vorlesung 03 (Unüberwachtes Lernen: Muster, Anomalien & Embeddings)](/03-unueberwachtes-lernen/) vollziehen wir den ersten großen Schritt von der menschlichen Datenanalyse zum maschinellen Lernen: Alles, was Sie heute noch mühsam von Hand in Plots gesucht haben (Gruppen, Ausreißer und Ähnlichkeiten), übernimmt nächste Woche erstmals der **Algorithmus selbständig** und ganz ohne vorgegebene Zielwerte.

:::slides-only{minutes="3" subtitle="Ausblick & Vorschau auf Vorlesung 3"}
### Ausblick & Nächste Woche (Vorlesung 3)
<div class="ml-cols">
<div class="ml-card">
<strong>Über Vorlesungsniveau hinaus</strong>
<ul>
<li><strong>Kausale Inferenz:</strong> Randomisierte A/B-Tests &amp; Kausalgraphen (DAGs) [@pearl2009causality] trennen echte Ursachen von Confoundern.</li>
<li><strong>Moderne Data-Tools:</strong> DuckDB, Polars &amp; Lakehouse-Architekturen beschleunigen Analysen drastisch.</li>
<li><strong>Referenz-Anhänge:</strong> Python-Einstieg in <em>Anhang A</em> &amp; durchgängiges Titanic-Fallbeispiel in <em>Anhang E1</em>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche: Unüberwachtes Lernen</strong>
<ul>
<li><strong>Vom Menschen zur Maschine:</strong> Algorithmen finden erstmals selbständig Muster, ganz ohne Labels <em>y</em>.</li>
<li><strong>Anomalieerkennung:</strong> Isolation Forest spürt Ausreißer automatisch auf.</li>
<li><strong>Clustering:</strong> K-Means gruppiert ähnliche Fälle (z. B. Kundensegmente).</li>
<li><strong>Embeddings:</strong> Wie Spotify 100 Mio. Songs als Vektoren im Raum vergleichbar macht!</li>
</ul>
</div>
</div>

> **Nächste Woche (Vorlesung 3):** Was wir heute noch von Hand in Plots gesucht haben, entdeckt erstmals die Maschine selbständig.
<!-- notes -->
Den Bogen sauber spannen: In VL 2 war der Mensch der Mustererkenner; ab VL 3 (Unsupervised Learning) übernimmt die Maschine erstmals Muster, Ausreißer und Ähnlichkeiten.
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & kritische Analyse*

Prüfen Sie Ihr Verständnis entlang der drei Schwierigkeitsstufen:

**Stufe 1 (Verständnis):**

1. Erklären Sie in eigenen Worten, was Drew Conway als **„Danger Zone!“** bezeichnet [@conway2010venn] und warum diese Gefahr trotz (oder gerade wegen) moderner LLMs aktuell bleibt.
2. Worin besteht der Unterschied zwischen einer **reinen Scheinkorrelation** (Käsekonsum vs. Bettlaken) und einem **Confounder** (Eiscreme vs. Ertrinken)?
3. Warum ist der **Median** bei Einkommens- oder Immobilienpreisdaten meist aussagekräftiger als der **Mittelwert (Mean)**?

**Stufe 2 (Anwendung):**

4. Öffnen Sie das interaktive Marimo-Experiment (`02_eda_ausreisser_korrelation.py`) im Abschnitt *Detaillierung*. Stellen Sie in Tab 1 den Ausreißer auf 45.000 € (und zum Vergleich auf 0 €) ein: Wie stark verändern sich Mean vs. Median? Ziehen Sie anschließend in Tab 2 den orange markierten Punkt in Datensatz III auf die Linie der übrigen Punkte: Welchen Wert nimmt der Korrelationskoeffizient $r$ an?
5. Bearbeiten Sie das Spotify-EDA-Übungs-Notebook ([`02_spotify_eda.ipynb`](/notebooks/exercises/02_spotify_eda.ipynb)) und bestimmen Sie zudem, welche Diagrammart Sie jeweils wählen für: (a) Verteilung von Prüfungsnoten, (b) Zusammenhang zwischen Werbebudget und Umsatz, (c) Vergleich der Schlafdauer zwischen drei Studiengängen.

**Stufe 3 (Vertiefung & kritische Analyse):**

6. Ein Online-Shop stellt fest, daß Kundinnen und Kunden mit kostenpflichtigem Premium-Versand im Schnitt doppelt so viel ausgeben wie Standard-Kunden ($p < 0{,}001$ bei $n = 50.000$). Die Geschäftsführung schlägt vor, Premium-Versand für alle gratis freizuschalten, um den Umsatz zu verdoppeln. Welche **zwei** systematischen Denkfehler könnten dahinterstecken, und wie prüfen Sie die Idee mit einem **Build–Measure–Learn-MVP** sauber?

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
1. **Danger Zone (Drew Conway):** Sie liegt im Schnittbereich aus Programmierkenntnissen und Domänenwissen *ohne* statistisches Verständnis [@conway2010venn]. Da LLMs heute in Sekunden lauffähigen Code erzeugen, ist die Hürde für technisch funktionierende, aber statistisch falsche Analysen (Scheinkorrelationen, p-Hacking, übersehene Biases) niedriger als je zuvor.
2. **Scheinkorrelation vs. Confounder:** Bei einer reinen Scheinkorrelation laufen zwei völlig unabhängige Größen rein zufällig parallel. Bei einem Confounder existiert eine versteckte dritte Variable (z. B. Sommer-Temperatur), die beide Größen real beeinflußt, ohne daß sie sich gegenseitig verursachen.
3. **Median vs. Mean:** Einkommen und Immobilienpreise sind stark rechtsschief; wenige Extremwerte ziehen den Mittelwert nach oben, während der Median exakt die Mitte markiert und robust bleibt.
4. **Marimo-Experiment:** In Tab 1 springt der Mittelwert bei 45.000 € von 3.510 € auf 4.870 € (+1.360 €), während der Median bei 3.480 € stabil bleibt (bei 0 € sinkt der Mittelwert auf 3.370 €, der Median nur leicht auf 3.425 €). In Tab 2 (Anscombe III) steigt der Korrelationskoeffizient $r$ beim Herunterziehen des Ausreißers um ca. −4,0 von 0,816 auf fast 1,000!
5. **Plot-Auswahl & Notebook:** (a) Histogramm oder Boxplot, (b) Streudiagramm (Scatterplot), (c) gruppierter Boxplot oder Violinplot; die ausgeführten Kennzahlen und Plots der Spotify-EDA finden Sie in [`02_spotify_eda_loesung.ipynb`](/notebooks/solutions/02_spotify_eda_loesung.ipynb).
6. **Online-Shop-Szenario:** (1) *Selbstselektion / umgekehrte Kausalität* (Vielkäufer buchen den Premium-Versand, der Versand *verursacht* nicht den hohen Warenkorb) und (2) *Confounder* (z. B. Haushaltseinkommen). *MVP-Prüfung:* Randomisierter A/B-Test (kleine Zufallsstichprobe erhält Gratis-Premium-Versand vs. Kontrollgruppe) und Vergleich von Nettoumsatz minus Versandkosten.
:::

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen
- **Grundlagen & Leitbild:** *Donoho (2017)* [@donoho2017fifty] liefert den klarsten historischen und methodischen Gesamtüberblick, was Data Science als Wissenschaft ausmacht; *Conway (2010)* [@conway2010venn] faßt die Interdisziplinarität im Venn-Diagramm zusammen; *Tukey (1977)* [@tukey1977eda] begründete die Explorative Datenanalyse als eigenständige Disziplin; *Spiegelhalter (2019)* [@spiegelhalter2019art] erklärt statistisches Denken, Unsicherheit und Hypothesenprüfung ohne unnötigen Formelballast für alle Fachrichtungen.
- **Lehrbuch-Anker & Workflows:** *James, Witten, Hastie, Tibshirani & Taylor (2023, ISLP)* [@james2023islp] ist als kostenloses PDF auf [statlearning.com](https://www.statlearning.com/) verfügbar und deckt **Data Science, Statistik sowie klassisches Machine Learning (inkl. Clustering und Grundlagen Deep Learning)** hervorragend mit Python-Beispielen ab; für moderne Generative AI, LLMs und Agentic AI (Teil IV) nutzen wir ab Woche 10 aktuelle Primärpublikationen. Zum strukturierten Workflow und iterativen Hypothesentesten: Harvard *CS109* (*Blitzstein & Pfister* [@blitzstein2013cs109]; *Protopapas, Rader & Tanner* [@protopapas2019cs109]) sowie *Eric Ries* (*The Lean Startup* [@ries2011lean]).
- **Visualisierung, Datenqualität, Biases & Kausalitäts-Klassiker:** *Wang & Strong (1996)* [@wang1996dataquality] & *Rohweder et al. / DGIQ (2015)* [@rohweder2015dgiq] (15 Dimensionen der Datenqualität), *Anscombe (1973)* [@anscombe1973graphs] (nur fünf Seiten lang, Pflichtlektüre zur Bedeutung von Grafiken), *Cleveland & McGill (1984)* [@cleveland1984graphical] (warum Balken Kreisen überlegen sind), *Huff (1954)* [@huff1954lie] (*How to Lie with Statistics*), *Snow (1855)* [@snow1855cholera] & *Gilbert (1958)* [@gilbert1958pioneer], *Minard (1869)* [@minard1869carte] & *Tufte (1983)* [@tufte1983visual], *Wald (1943/1980)* [@wald1980survivorship] (Survivorship Bias), *Simpson (1951)* [@simpson1951paradox] & *Bickel, Hammel & O'Connell (1975)* [@bickel1975sex] (Simpson's Paradox), *Suresh & Guttag (2021)* [@suresh2021harm] & *Oxford Catalogue of Bias* [@cebm2017catalogofbias], *Vigen (2015)* [@vigen2015spurious] sowie *Pearl (2009)* [@pearl2009causality] zur kausalen Inferenz.

### Weitere Links

- [An Introduction to Statistical Learning (ISLP, kostenloses E-Book & Python-Labs)](https://www.statlearning.com/): Offizielle Buchseite von James, Witten, Hastie, Tibshirani & Taylor.
- [From Data to Viz](https://www.data-to-viz.com/): Interaktiver Entscheidungsbaum zur Auswahl des passenden Diagrammtyps inkl. Warnungen vor typischen Grafik-Fehlern.
- [Spurious Correlations (Tyler Vigen)](https://www.tylervigen.com/spurious-correlations): Anschauliche Sammlung absurder Scheinkorrelationen zum Trainieren des kritischen Blicks.
- [Seaborn Plot-Galerie](https://seaborn.pydata.org/examples/index.html): Kopierbare Python-Beispiele für Histogramme, Boxplots, Violinplots, Scatterplots und Heatmaps.
- [Anhang A: Python, Notebooks & Marimo](/anhang-a-python-marimo/): Kompakter Einstieg für alle, die `pandas` und Notebooks Schritt für Schritt üben möchten.
