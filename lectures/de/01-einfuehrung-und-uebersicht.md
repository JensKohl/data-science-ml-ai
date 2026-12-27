---
id: "01"
order: 1
act: 1
title: "Einführung & Übersicht"
subtitle: "Von Daten zu Künstlicher Intelligenz"
leitfrage: "Warum verändern Daten, ML & KI heute fast jede Disziplin, und wie kam es zu diesem Durchbruch?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Es ist 7:30 Uhr an einem normalen Vorlesungsmorgen. Sie greifen zum Smartphone, und binnen einer halben Sekunde entsperrt ein Gesichtserkennungsmodell den Bildschirm. Auf dem Weg zur Bahn sortiert Ihr Mailpostfach stillschweigend drei Phishing-Nachrichten in den Spam-Ordner, Ihre Navigations-App korrigiert die Ankunftszeit auf Grund von Verkehrsströmen tausender anderer Pendlerinnen und Pendler, Spotify stellt Ihren „Mix der Woche“ zusammen, und Instagram entscheidet aus Milliarden möglichen Beiträgen innerhalb von rund hundert Millisekunden, welche zwanzig Posts ganz oben in Ihrem Feed erscheinen. Noch bevor Sie den Hörsaal betreten, haben zahlreiche Modelle des maschinellen Lernens still für Sie sortiert, bewertet und prognostiziert.

Genau deshalb ist Machine Learning längst kein Spezialthema mehr für die Informatik. Wer Psychologie studiert, begegnet diagnostischen Prognosemodellen, automatisierter Sprachanalyse und algorithmischen Verzerrungen (Biases). Wer Wirtschaftswissenschaften studiert, trifft auf Kredit-Scoring, dynamische Preisgestaltung, Betrugserkennung und KI-gestützte Arbeitsprozesse. Wer in den Natur-, Sozial- oder Rechtswissenschaften arbeitet, muß statistische Modelle, große Sprachmodelle und gesetzliche Vorgaben wie den EU AI Act fachlich einordnen können. Wer nur an der Oberfläche bleibt, schwankt oft zwischen zwei unproduktiven Extremen: blinder Technikgläubigkeit oder pauschaler Ablehnung.

Für diesen Kurs benötigen Sie keine Mathematik- oder Programmier-Vorkenntnisse. Alle mit **„Vertiefung (optional)“** gekennzeichneten Boxen liefern zusätzliche mathematische oder technische Hintergründe und lassen sich jederzeit überspringen, ohne den roten Faden zu verlieren.

:::slides-only{minutes="4" subtitle="Motivation & Alltagsrelevanz"}
### Ihr Morgen mit Machine Learning
<p class="ml-lead">Sie nutzen täglich verschiedenste Machine-Learning-Algorithmen</p>

- **07:30 Uhr:** Gesichtserkennung entsperrt das Smartphone
- **07:35 Uhr:** Spam-Filter sortiert E-Mails, Feed-Modell rankt Instagram & YouTube
- **07:50 Uhr:** Navigations-App prognostiziert Verspätungen, Spotify wählt den nächsten Song
- **Im Studium & Beruf:** Medizin, Psychologie, Wirtschaft, Recht und Forschung nutzen ML täglich

> **Ziel dieses Kurses:** Data Science und ML intuitiv verstehen, systematische Schwächen kennenlernen und sicher anwenden können.
<!-- notes -->
Einstieg über die ersten 30 Minuten des eigenen Morgens. Kurz im Hörsaal fragen, welche KI-Systeme heute früh bereits unbewußt genutzt wurden. Betonen: keine Mathe- oder Programmier-Vorkenntnisse nötig; Vertiefungen gibt es optional im Webbook.
:::

### Die Kernthese dieses Kurses

Durch alle dreizehn Wochen dieses Webbooks zieht sich ein einziger roter Faden: **Machine Learning bedeutet, Muster in Daten so zu komprimieren, daß sie auf unbekannte Fälle generalisieren (Generalization), und jedes Verfahren ist ein anderer Kompromiß auf diesem Weg.** Diese Sichtweise schließt unmittelbar an Jürgen Schmidhubers Prinzip an, wonach Lernen, Wissenschaft und Entdeckung auf dem Streben nach immer besserer Datenkompression beruhen [@schmidhuber2009compression]. Gute Kompression trennt echte, wiederkehrende Struktur von zufälligem Rauschen. Ein Modell, das Trainingsbeispiele bloß auswendig lernt, komprimiert nichts und versagt, sobald neue Daten aus der echten Welt auftauchen.

Nach diesem ersten Kapitel können Sie:
1. Data Science, Künstliche Intelligenz, Machine Learning, Deep Learning und Generative AI sauber voneinander abgrenzen.
2. Erklären, wann klassische Programmierregeln ausreichen und wann Lernen aus Daten überlegen ist.
3. Die vier Grundvoraussetzungen moderner KI und die historische Entwicklung seit 1950 einordnen.
4. Vier typische systematische Herausforderungen von ML-Projekten benennen und erste Gegenmaßnahmen ableiten.
5. Am Beispiel von Instagram und YouTube Schritt für Schritt nachvollziehen, wie verteilte Cloud-Datensysteme und mehrstufige ML-Pipelines in der Praxis aufgebaut werden.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## Taxonomie, Regeln vs. Lernen & Live-Experiment
:::

### Begriffsabgrenzung: Data Science, KI, ML, Deep Learning & GenAI

In Medien und Unternehmenspräsentationen werden die Begriffe **Data Science**, **Künstliche Intelligenz (Artificial Intelligence, KI)**, **Machine Learning (ML)**, **Deep Learning** und **Generative AI** häufig synonym verwendet. Für ein klares technisches Urteilsvermögen lohnt sich eine saubere Trennung.

In der **Data Science** stehen zunächst *Menschen* im Mittelpunkt: Sie formulieren eine konkrete Frage, beschaffen Daten, prüfen deren Qualität, visualisieren Zusammenhänge und ziehen belastbare Schlüsse. **Künstliche Intelligenz (Artificial Intelligence, KI)** bildet den übergeordneten Sammelbegriff für Computersysteme, die Aufgaben lösen, für die üblicherweise menschliche Intelligenz nötig ist, von festen Regelwerken bis zu lernenden Verfahren. Im **Machine Learning** (dem heute dominierenden Teilbereich der KI) übergeben wir den Schritt der Mustererkennung an einen Algorithmus, der aus Beispielen eigenständig eine mathematische Beschreibung (ein Modell) lernt. **Deep Learning** ist ein besonders leistungsfähiger Teilbereich des Machine Learning, der mehrschichtige neuronale Netze einsetzt, um komplexe Signale wie Bilder, Sprache oder Audio zu verarbeiten. **Generative AI (GenAI)** und **KI-Agenten (AI Agents)** bauen wiederum auf solchen tiefen Netzen auf, um neue Texte, Bilder oder Code zu erzeugen und über Werkzeuge selbständig Aufgaben auszuführen (Abbildung 1).

:::slides-and-book{minutes="3" subtitle="Begriffsklärung"}
#### Wie Data Science, KI, ML, Deep Learning und GenAI zusammenhängen

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/01-taxonomie.drawio.svg" alt="Begriffsabgrenzung zwischen Data Science links und den ineinander verschachtelten Teilgebieten Künstliche Intelligenz, Machine Learning, Deep Learning sowie Generative AI und KI-Agenten rechts" />
<span class="ml-caption">Abbildung 1: Zusammenhang von Data Science, Künstlicher Intelligenz, Machine Learning, Deep Learning und Generative AI (eigene Darstellung).</span>
</div>

> **Roter Faden:** In Data Science entdecken *Menschen* Muster von Hand; im Machine Learning lernt die *Maschine* diese Muster selbständig aus Daten.
<!-- notes -->
Die Grafik Schritt für Schritt von außen nach innen erklären: Data Science liefert Daten, Qualitätssicherung und Fragestellungen, während KI → ML → Deep Learning → GenAI/Agenten ineinander verschachtelte Teilgebiete bilden.
:::

### Klassische Regeln vs. Lernen aus Daten

Der grundlegende Paradigmenwechsel läßt sich an einer einfachen Gegenüberstellung festmachen (Abbildung 2). In der klassischen Softwareentwicklung programmiert ein Mensch explizite Wenn-Dann-Regeln. Für eine Lohnabrechnung, einen Zinsrechner oder die Umsatzsteuer ist das ideal: Die Gesetze sind exakt bekannt, eindeutig und unveränderlich. Dieselbe Eingabe liefert immer exakt dasselbe, eindeutige Ergebnis (ein solches Programm arbeitet *deterministisch*).

Sobald Sie jedoch eine E-Mail verläßlich als Spam erkennen, auf einem Mikroskopbild Malariaparasiten identifizieren oder einen deutschen Satz natürlich ins Englische übersetzen möchten, scheitern handgeschriebene Regeln. Jeder neue Spam-Trick und jede leicht veränderte Beleuchtung bricht starre Wenn-Dann-Bedingungen. Machine Learning dreht den Spieß um: Statt Regeln zu kodieren, liefern Sie dem Computer viele Beispiele (oft samt gewünschtem Ergebnis), und der Lernalgorithmus komprimiert die zugrunde liegenden Zusammenhänge in ein statistisches Modell.

:::slides-and-book{minutes="3" subtitle="Kernprinzip"}
#### Klassische Programmierung vs. Machine Learning

![Gegenüberstellung von klassischer Programmierung links und Machine Learning rechts](/diagrams/01-regeln-vs-lernen.drawio.svg)

*Abbildung 2: Gegenüberstellung von klassischer Programmierung und Machine Learning (eigene Darstellung).*

> **Wichtige Abgrenzung:** ML liefert keine deterministische Garantie und kein menschliches Verstehen, sondern datengetriebene Musterkompression.
<!-- notes -->
Betonen, was ML NICHT ist: Wenn eine klare Formel existiert (z. B. Mehrwertsteuer), ist ML die falsche Wahl. ML lohnt sich erst, wenn Regeln zu komplex, unscharf oder veränderlich sind.
:::

Die folgende Übersicht faßt die praktischen Unterschiede zwischen beiden Ansätzen zusammen:

| Kriterium | Klassische Regeln | Machine Learning |
|---|---|---|
| **Eingabe für Entwicklung** | Daten + handgeschriebene Regeln | Daten + (meist) Zielwerte |
| **Ergebnis** | Deterministische Ausgabe (eindeutig wiederholbar) | Gelerntes, statistisches Modell |
| **Beste Einsatzgebiete** | Buchhaltung, Steuern, feste Logik | Bilder, Sprache, Feeds, Prognosen |

### Interaktives Experiment: Regeln von Hand vs. Lernen aus Daten

In diesem interaktiven Experiment erleben Sie den Unterschied zwischen handgeschriebenen Regeln und maschinellem Lernen unmittelbar an einem konkreten Beispiel: Anhand von **Lernstunden** und **Schlafstunden** von sechzig Studierenden soll vorhergesagt werden, wer eine Prüfung besteht. Versuchen Sie zuerst selbst mit den beiden Schiebereglern eine möglichst gute gerade Trennlinie von Hand einzustellen, und schalten Sie anschließend das gelernte Machine-Learning-Modell zu, um Ihre manuelle Trefferquote direkt mit der automatisch gelernten Grenze zu vergleichen.

:::marimo{title="Regeln von Hand vs. Lernen aus Daten" source="/notebooks/marimo/01_regeln_vs_ml.py" description="Stellen Sie zuerst manuell eine Trennregel für 60 Prüfungsfälle ein und vergleichen Sie Ihre Trefferquote live mit einem gelernten ML-Modell."}
:::

:::slides-only{minutes="4" subtitle="Live-Experiment"}
### Live-Demo: Manuelle Regel vs. gelerntes Modell
<iframe src="/marimo/01_regeln_vs_ml/index.html?embed=slide" title="Live-Demo Regeln von Hand vs. gelerntes Modell" class="ml-demo-iframe"></iframe>

> **Beobachtung:** Schon bei nur zwei Merkmalen findet systematische Optimierung schneller eine stabile Grenze als manuelles Ausprobieren.
<!-- notes -->
Direkt hier auf der Folie die Schieberegler bewegen! Studierende rufen Werte für Steigung und Achsenabschnitt rein, danach den Haken bei „Gelerntes ML-Modell anzeigen“ setzen und die Trefferquoten vergleichen.
:::

---

## Detaillierung

*Stufe 2: Anwendung und Hintergründe*

:::slides-only{layout="section" minutes="0.5"}
# Detaillierung
## Data Science, KI-Historie & die drei ML-Paradigmen
:::

### Data Science im Alltag: Warum der Mensch zuerst auf die Daten schaut

Bevor ein einziger Algorithmus trainiert wird, liefert oft schon eine gute Visualisierung erstaunliche Einsichten. Ein bekanntes und augenzwinkerndes Beispiel aus der Daten-Community (*r/dataisbeautiful* bzw. *r/popculturechat*) ist das sogenannte „Leo's Law“ (Abbildung 3): Trägt man das Alter des Schauspielers Leonardo DiCaprio über die Jahre gegen das Alter seiner Partnerinnen auf, springt jedem Betrachter in weniger als zwei Sekunden eine scharfe Obergrenze bei 25 Jahren ins Auge. In einer trockenen Tabelle wäre dieses Muster leicht zu übersehen.

:::slides-and-book{minutes="3" subtitle="Data Science im Alltag"}
#### Muster auf einen Blick: Was Data Science leistet

<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-xl">
<img src="/figures/01-orig-dicaprio.jpeg" alt="Infografik Leo's Law: Alter von Leonardo DiCaprio im Zeitverlauf im Vergleich zum Alter seiner Partnerinnen mit Obergrenze bei 25 Jahren" />
<span class="ml-caption">Abbildung 3: „Leo's Law“ (Quelle: r/popculturechat / u/TrustLittleBrother, nach r/dataisbeautiful; Bildzitat nach § 51 UrhG).</span>
</div>

> **Kernidee Data Science:** Eine präzise Grafik macht verborgene Strukturen in Rohdaten sofort sichtbar.
<!-- notes -->
Humorvoller Eisbrecher aus den bestehenden Folien: Zeigt ohne jede Formel, was Data Science bedeutet (der Mensch entdeckt das Muster durch geschickte Darstellung; vertiefen wir in Vorlesung 2).
:::

Dasselbe Prinzip trägt weit über Popkultur hinaus: Städteplaner und Ökonomen kartieren Immobilienpreise nach geografischer Lage und Bevölkerungsdichte (wie im berühmten *California-Housing*-Datensatz nach Pace & Barry [@pace1997california], Abbildung 4, der uns in [Vorlesung 04](/04-ueberwachtes-lernen-regression/) wieder begegnet), und Sportanalysten zerlegen mit räumlichen Zonen-Heatmaps den Spielstil legendärer Fußballer wie Diego Maradona bei der Weltmeisterschaft 1986 (Abbildung 5). Genau hier verläuft die Grenze zu Machine Learning: Solange wenige Variablen betrachtet werden, erkennt das menschliche Auge Muster brillant. Sobald jedoch tausende Merkmale, Millionen Pixel oder Milliarden Texte zusammenkommen, stößt manuelle Analyse an harte Grenzen.

:::slides-and-book{minutes="1.5" subtitle="Data Science in Wirtschaft & Planung"}
#### Data Science in der Praxis: California Housing

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/01-california-housing-karte.png" alt="Kalifornien-Karte mit 20.640 Zensus-Bezirken: Punktgröße zeigt die Bevölkerung, Farbskala viridis den Median-Hauswert in US-Dollar entlang von Längen- und Breitengrad" style="background:#ffffff;padding:6px;border-radius:8px;" />
<span class="ml-caption">Abbildung 4: California Housing – Lage, Küstennähe und Bevölkerungsdichte erklären Immobilienpreise auf einen Blick (eigene Darstellung auf Basis von Pace &amp; Barry [@pace1997california]).</span>
</div>

> **Räumliche Struktur auf einen Blick:** Küstennähe und Bevölkerungsdichte erklären einen Großteil der Preisunterschiede (in Vorlesung 04 modellieren wir diesen Datensatz mit Regression).
<!-- notes -->
Vollbild-Ansicht der Kalifornien-Karte: Küstennähe (San Francisco Bay Area, Los Angeles, San Diego) und Bevölkerungsdichte springen sofort ins Auge. Der Datensatz begleitet uns in Vorlesung 4 als Regressions-Fallstudie.
:::

:::slides-and-book{minutes="1.5" subtitle="Data Science im Sport"}
#### Data Science in der Praxis: Taktische Sportanalyse

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/01-orig-maradona.png" alt="StatsBomb Heatmap der Paßannahmen von Diego Maradona nach Spielfeldzonen bei der WM 1986 gegen England, Belgien und Deutschland" />
<span class="ml-caption">Abbildung 5: Sportanalyse – Paßannahmen von Diego Maradona bei der WM 1986 gegen England, Belgien und Deutschland (Quelle: StatsBomb; Bildzitat nach § 51 UrhG).</span>
</div>

> **Übergang zu ML:** Bei 2–3 Variablen genügt der menschliche Blick; bei Millionen Pixeln oder Milliarden Texten übernimmt Machine Learning.
<!-- notes -->
Vollbild-Ansicht der StatsBomb-Heatmap: Zeigt anschaulich, wie datengetriebene Analytik längst im Spitzensport Standard ist, und schlägt die Brücke vom menschlichen Entdecken zu Machine Learning bei hochdimensionalen Daten.
:::

### Ihr erstes gelerntes Modell in zehn Zeilen Python

Wie genau übergibt man die Mustererkennung an einen Computer? Im Machine Learning beschreiben wir jeden Fall durch seine Eingabewerte, die sogenannten **Merkmale (Features)**, sowie beim überwachten Lernen durch das bekannte Ergebnis, die **Zielvariable (Label)**. Der folgende kurze Python-Ausschnitt mit `scikit-learn` zeigt diesen Übergang: Statt eine feste Schwelle für Lern- und Schlafstunden von Hand vorzugeben, lernt ein einfaches lineares Modell die Trenngrenze direkt aus sechs Beispielen.

```python
from sklearn.linear_model import LogisticRegression
import numpy as np

# Merkmale (Features): [Lernstunden, Schlafstunden] pro Person
features = np.array([[2, 5], [3, 6], [7, 8], [8, 7], [1, 4], [9, 8]])
# Zielvariable (Label): 0 = nicht bestanden, 1 = bestanden
passed = np.array([0, 0, 1, 1, 0, 1])

# Das Modell lernt die passende Trenngrenze selbständig aus den Beispielen
model = LogisticRegression()
model.fit(features, passed)

# Vorhersage für eine neue, bisher unbekannte Person (6 Std. Lernen, 7 Std. Schlaf)
prob = model.predict_proba([[6, 7]])[0, 1]
print("Bestehenswahrscheinlichkeit:", round(float(prob), 2))  # Ausgabe: 0.73
```

Entscheidend ist die Trennung in zwei Phasen: Mit `fit` komprimiert der Algorithmus die Trainingsbeispiele in wenige interne Zahlen (Gewichte). Mit `predict_proba` wendet das fertige Modell diese komprimierte Regel auf einen **neuen, unbekannten Fall** an und schätzt hier eine Bestehenswahrscheinlichkeit von 73 %. Wie dieser Lernprozeß mathematisch funktioniert, entschlüsseln Sie in [Vorlesung 04](/04-ueberwachtes-lernen-regression/); falls Ihnen die Python-Syntax hier noch ungewohnt erscheint, finden Sie in [Anhang A: Python, Notebooks & Marimo](/anhang-a-python-marimo/) eine kompakte Einführung ohne Vorkenntnisse.

### Kurze Historie: Warum der Durchbruch erst jetzt kam

Künstliche Intelligenz wirkt in der öffentlichen Debatte oft wie eine Erfindung der letzten Jahre. Tatsächlich begann das Forschungsfeld bereits **1950** mit Alan Turings Frage, ob Maschinen denken können, und der **Dartmouth-Konferenz 1956**, auf der der Begriff *Artificial Intelligence* geprägt wurde. Danach folgten **mehrere Jahrzehnte** (von den 1960er bis in die 1990er Jahre) mit abwechselnden Wellen aus Euphorie, überzogenen Versprechungen und Ernüchterung. In zwei großen **KI-Wintern** (Mitte der 1970er sowie Ende der 1980er bis Anfang der 1990er Jahre) brachen Forschungsgelder ein, weil die theoretischen Ideen auf völlig unzureichende Hardware und winzige Datensätze trafen. Erst die Kombination aus großen digitalen Datenmengen und hochparallelen **Grafikprozessoren (GPUs)** löste ab 2011/2012 den praktischen Durchbruch aus.

:::slides-and-book{minutes="3" subtitle="Historischer Überblick"}
#### Meilensteine der Künstlichen Intelligenz (1950 bis heute)
- **1950–1990er:** Turing-Test (1950) &amp; Dartmouth-Konferenz (1956), gefolgt von Jahrzehnten mit zwei „KI-Wintern“ mangels Rechenleistung und Daten.
- **1997 (Deep Blue):** Klassische Baumsuche &amp; handcodierte Schachregeln schlagen Kasparow (*kein* modernes ML) [@campbell2002deepblue].
- **2011/2012 (GPU-CNNs &amp; AlexNet):** Tiefe Netze auf GPUs [@ciresan2012mcdnn; @krizhevsky2012alexnet] bringen den Durchbruch in der Bilderkennung.
- **2016–2017 (AlphaGo &amp; Transformer):** Deep RL meistert Go [@silver2016alphago]; die Transformer-Architektur [@vaswani2017attention] begründet moderne LLMs.
- **2021 → heute (AI for Science &amp; Agenten):** Proteinfaltung [@jumper2021alphafold], Wetterprognose [@lam2023graphcast] und Forschungsagenten [@novikov2025alphaevolve].

> **Lehre der Geschichte:** Viele Ideen existierten Jahrzehnte zuvor; erst Rechenleistung und Daten machten sie praxistauglich.
<!-- notes -->
Chronologie sauber betonen: Zwischen 1956 und 2012 lagen über fünf Jahrzehnte mit zwei ausgeprägten KI-Wintern. Deep Blue (1997) war klassische Suche mit handgeschriebener Bewertungsfunktion, kein neuronales Lernmodell.
:::

Kaum ein Kontrast macht den Unterschied zwischen klassischer KI und modernem Machine Learning greifbarer als der Vergleich zwischen **Deep Blue (1997)** und **AlphaGo (2016)**:

- **Deep Blue (Schach, 1997):** Deep Blue war kein lernendes System im modernen Sinne, sondern ein hochspezialisierter Suchcomputer [@campbell2002deepblue]. Ingenieure und Schachgroßmeister programmierten von Hand eine **Bewertungsfunktion** (Bewertungslogik), die jeder Schachstellung auf Grund fester Kriterien wie Figurenwert, Bauernstruktur, Feldbeherrschung und Königssicherheit eine Punktzahl zuwies. Auf dieser Basis durchforstete eine extrem schnelle **Baumsuche** (*Alpha-Beta-Suche* [@knuth1975alphabeta] auf Spezialhardware) hunderte Millionen möglicher Zugfolgen pro Sekunde, um den rechnerisch besten Zug zu finden. Der **Vorteil** dieses Ansatzes liegt in seiner hohen Verläßlichkeit und Nachvollziehbarkeit bei klar formalisierbaren Regeln; der entscheidende **Nachteil** ist, daß das System nicht selbständig dazulernt und sofort versagt, sobald sich eine Aufgabe nicht mehr in explizite Bewertungsregeln fassen läßt.
- **AlphaGo (Go, 2016):** Im Brettspiel Go stößt genau diese klassische Herangehensweise an eine harte Grenze. Auf einem 19×19-Brett gibt es mehr mögliche Spielstellungen als Atome im beobachtbaren Universum, und selbst Weltmeister können ihr strategisches Gespür für Einfluß und Gebiet nicht in starre Bewertungsformeln übersetzen. Das Team um David Silver kombinierte deshalb zwei tiefe neuronale Netze mit einer gezielten **Monte-Carlo-Baumsuche** (*Monte-Carlo Tree Search*, ursprünglich eingeführt von Coulom [@coulom2006mcts] und mit dem UCT-Verfahren von Kocsis & Szepesvári [@kocsis2006uct]) und **Bestärkendem Lernen (Reinforcement Learning)** [@silver2016alphago]: Ein *Policy Network* schlug vielversprechende nächste Züge vor und verengte so den riesigen Suchbaum drastisch, während ein *Value Network* ganze Brettstellungen ohne handcodierte Regeln nach Gewinnwahrscheinlichkeit bewertete. Durch Millionen Trainingspartien gegen sich selbst entwickelte AlphaGo eine eigenständige Spielstärke und spielte im legendären **Zug 37** (*Move 37*, Abbildung 6) gegen Weltmeister Lee Sedol einen Stein, den Kommentatoren live zunächst für einen groben Fehler hielten, der jedoch jahrhundertealte Go-Lehrmeinung widerlegte und die Partie entschied.

Noch bedeutsamer für Wissenschaft und Gesellschaft sind Durchbrüche jenseits von Spielen:

- **Proteinfaltung (AlphaFold):** Proteine sind die molekularen Werkzeuge fast aller Lebensprozesse, und ihre biologische Funktion hängt direkt von ihrer dreidimensionalen Faltung ab. Über fünfzig Jahre lang galt es als eines der schwersten offenen Probleme der Biologie, diese 3D-Struktur allein aus der eindimensionalen Kette von Aminosäuren vorherzusagen, da es astronomisch viele theoretische Faltungsmöglichkeiten gibt (*Levinthal-Paradoxon*) und eine experimentelle Vermessung im Labor oft Monate bis Jahre dauerte. Frühe akademische Vorarbeiten zeigten bereits den Weg über tiefe neuronale Netze: So demonstrierten **Vladimir Golkov, Daniel Cremers und Kollegen an der TU München bereits 2016**, daß *Convolutional Networks* auf evolutionären Ko-Evolutionsdaten räumliche Kontakte innerhalb gefalteter Proteine präzise vorhersagen können [@golkov2016protein]. **DeepMind** baute diese Richtung mit **AlphaFold** massiv aus [@jumper2021alphafold] und kombinierte evolutionäre Sequenzvergleiche (*Multiple Sequence Alignments*) mit einer spezialisierten **Attention-/Transformer-Architektur** (*Evoformer*) sowie geometrischen 3D-Strukturmodulen, um Proteinstrukturen nahezu auf experimentellem Laborniveau zu bestimmen. Die zugrunde liegenden Bausteine lernen Sie in diesem Kurs Schritt für Schritt in [Vorlesung 07 (Neuronale Netze)](/07-neuronale-netze/), [Vorlesung 08 (Convolutional Neural Networks)](/08-computer-vision-cnn/) und [Vorlesung 10 (Attention & Transformer)](/10-sequenzen-transformer-llm/) kennen.
- **Wettervorhersage statt klassischer Strömungsgleichungen (GraphCast):** Klassische Wettermodelle lösen auf Supercomputern stundenlang numerische Annäherungen der atmosphärischen Strömungsmechanik (der Navier-Stokes-Gleichungen). **GraphCast** trainiert stattdessen ein neuronales Netz direkt auf jahrzehntelangen globalen Wetterdaten, prognostiziert hunderte Wettervariablen für zehn Tage im Voraus in **unter einer Minute** und übertrifft dabei die genauesten klassischen operationellen Systeme bei 90 % von 1.380 Prüfgrößen [@lam2023graphcast]. Maschinelles Lernen ersetzt hier nicht die zugrunde liegende Physik, beschleunigt aber hochkomplexe numerische Simulationen in der Praxis dramatisch.
- **Algorithmische und Software-Agenten (Ausblick):** Neuere Systeme wie **AlphaEvolve** koppeln große Sprachmodelle mit automatischen Bewertungsprogrammen, um selbständig Rechenzentrums-Scheduling, Hardware-Schaltkreise und offene algorithmische Verfahren (etwa effizientere Matrixmultiplikationen oder kombinatorische Schranken) iterativ zu verbessern [@novikov2025alphaevolve]. Gerade hier entsteht eine spannende Perspektive für Informatik und Mathematik: Während die ganz großen formalen Millennium-Probleme (wie die Riemannsche Vermutung oder der allgemeine Existenz- und Glattheitsbeweis der Navier-Stokes-Gleichungen) weiterhin ungelöst sind, unterstützen solche algorithmischen Agenten Forschende zunehmend dabei, neue Konstruktionen, schnellere Algorithmen und Gegenbeispiele systematisch zu entdecken.

:::slides-and-book{minutes="1.5" subtitle="Paradigmenwechsel in der Praxis" title="AlphaGo „Move 37“ (2016)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/01-orig-alphago-move37.png" alt="Live-Übertragung des Google DeepMind AlphaGo Challenge Match 2016 bei Zug 37 mit den verblüfften Kommentatoren" />
<span class="ml-caption">Abbildung 6: AlphaGo „Move 37“ – Screenshot der Live-Übertragung (Google DeepMind Challenge Match, Partie 2, 10. März 2016; Kommentatoren: Michael Redmond &amp; Chris Garlock; Bildzitat nach § 51 UrhG); Architektur [@silver2016alphago].</span>
</div>

> **Schlüsselmoment:** Live-Kommentatoren halten Zug 37 zunächst für einen Fehler; er widerlegt jahrhundertealte Lehrmeinung und entscheidet die Partie [@silver2016alphago].
<!-- notes -->
Move 37 groß im Vollbild zeigen und die Reaktion der Kommentatoren schildern: Hier wird unmittelbar sichtbar, daß ein lernendes System Strategien jenseits menschlicher Heuristiken entdecken kann.
:::

:::slides-only{minutes="1.5" subtitle="Paradigmenwechsel in der Praxis"}
### Von Spielen zu AI for Science
- **Deep Blue (1997):** Handcodierte Bewertungslogik + Alpha-Beta-Suche [@knuth1975alphabeta; @campbell2002deepblue] (kein Lernen).
- **AlphaGo (2016):** Policy/Value-Netze + MCTS [@coulom2006mcts; @kocsis2006uct] + RL meistern Go [@silver2016alphago].
- **Proteinfaltung:** Vorarbeiten durch Golkov/Cremers (2016) [@golkov2016protein]; Durchbruch auf Laborniveau mit **AlphaFold** (2021) [@jumper2021alphafold].
- **GraphCast (2023):** 10-Tage-Wetterprognose in &lt; 1 Minute statt klassischer Supercomputer [@lam2023graphcast].

> **Nüchtern bleiben:** ML beschleunigt komplexe Simulationen und Entdeckungen aus Daten, ersetzt aber keine formalen mathematischen Beweise.
<!-- notes -->
Bei Proteinfaltung ausdrücklich erwähnen, daß bereits 2016 die Münchner Gruppe um Daniel Cremers (Golkov et al., NIPS 2016) Deep Learning auf Ko-Evolutionsdaten einsetzte und AlphaFold 2021 dies mit Transformer-Bausteinen (VL 10) auf Laborniveau brachte.
:::

### Die drei Paradigmen des Machine Learning

Alle Verfahren, die Sie in den kommenden zwölf Wochen kennenlernen, lassen sich drei Grundparadigmen zuordnen. In der Fachliteratur stehen die gesammelten Eingabedaten (die Merkmale wie Lernstunden oder Pixelwerte) kurz als **$X$** und der gesuchte Zielwert (etwa Prüfungsergebnis oder Kaufpreis) als **$y$**. Je nachdem, welche Rückmeldung vorliegt, wählen Sie einen anderen Lernansatz:

:::slides-and-book{minutes="3" subtitle="Landkarte des Kurses"}
#### Die drei Paradigmen des Machine Learning im Überblick

| Paradigma | Was liegt vor? | Typische Frage | Wochen im Kurs |
|---|---|---|---|
| **Unüberwachtes Lernen** *(Unsupervised Learning)* | Nur Eingaben $X$, keine Zielwerte | Welche Gruppen, Ausreißer oder Ähnlichkeiten stecken in den Daten? | Woche 3 |
| **Überwachtes Lernen** *(Supervised Learning)* | Eingaben $X$ + Zielwerte $y$ | Welchen Preis, welche Klasse oder Diagnose hat ein neuer Fall? | Wochen 4–8 |
| **Bestärkendes Lernen** *(Reinforcement Learning)* | Umgebung, Aktionen & zeitverzögerte Belohnung | Welche Handlungsstrategie maximiert langfristig den Erfolg? | Woche 13 |

> **Orientierung:** Generative AI (Wochen 10–12) kombiniert selbstüberwachtes Vortraining (z. B. das nächste Wort vorhersagen) mit Reinforcement Learning.
<!-- notes -->
Die Tabelle dient als mentaler Kompaß für das ganze Semester. Kurz erklären, wofür X (Eingaben) und y (gesuchter Zielwert) stehen, damit die Notation von Anfang an unverkrampft sitzt.
:::

:::slides-only{layout="section" minutes="0.5"}
# Voraussetzungen & Infrastruktur
## Algorithmen, Rechenleistung, Daten, Menschen & Cloud
:::

### Die vier Grundvoraussetzungen moderner KI

Wenn wesentliche mathematische Grundideen neuronaler Netze bereits in den 1980er und 1990er Jahren bekannt waren, warum erleben wir den praktischen Durchbruch erst heute? Weil Machine Learning im großen Maßstab nur dann funktioniert, wenn **vier Grundvoraussetzungen** gleichzeitig erfüllt sind:

:::slides-and-book{minutes="3" subtitle="Das Fundament"}
#### Vier Grundvoraussetzungen für Machine Learning
<div class="cols">
<div class="card">
<strong>1. Algorithmen</strong><br/>
Lernverfahren von linearen Modellen und Entscheidungsbäumen über Bildnetze (CNNs) bis zu Sprachmodellen (Transformern).
</div>
<div class="card">
<strong>2. Rechenleistung</strong><br/>
Exponentielles Wachstum seit Lilienfeld (1925) &amp; Bell Labs (1947) sowie hochparallele Grafikprozessoren (GPUs) und KI-Chips (TPUs).
</div>
<div class="card">
<strong>3. Daten</strong><br/>
Milliarden digitalisierter Texte, Bilder, Transaktionen und Sensordaten als Trainingsbasis.
</div>
<div class="card">
<strong>4. Menschen</strong><br/>
Domänenwissen, interdisziplinäre Teams, kritische Bewertung und verantwortungsvolle Steuerung.
</div>
</div>

> **Ohne eine der vier Säulen scheitert jedes KI-Projekt:** Die beste Architektur hilft nichts ohne saubere Daten, passende Rechenleistung und fachkundige Menschen.
<!-- notes -->
Die 4 Säulen kurz einführen und danach Rechenleistung, Daten und Menschen einzeln greifbar machen.
:::

#### Säule 1 & 2: Algorithmen treffen auf exponentielle Rechenleistung

Die Geschichte moderner Computerhardware beginnt nicht erst 1947: Bereits **1925/1926 erfand Julius Edgar Lilienfeld** das Prinzip des Feldeffekttransistors und meldete es zum Patent an, konnte es jedoch mit den damaligen Halbleitermaterialien noch nicht praktisch fertigen. Erst **1947/48** gelang in den Bell Labs (John Bardeen, Walter Brattain und William Shockley) der erste experimentell funktionsfähige Spitzentransistor (*Point-Contact Transistor*). Von diesem einzelnen Schalter bis zu heutigen Chips entfaltete sich ein Wachstum, das unsere menschliche Intuition regelmäßig überfordert (Abbildung 7): Gemäß **Moore's Law** verdoppelte sich die Anzahl der Transistoren pro Mikrochip über Jahrzehnte hinweg ungefähr alle zwei Jahre. Während ein Intel 4004 im Jahr 1971 rund 2.300 Transistoren zählte, vereint ein Laptop-Prozessor wie der Apple M4 rund 28 Milliarden Transistoren (zum Vergleich: Apple M5 ~28 Mrd., Apple M6 ~46 Mrd. Transistoren), und spezialisierte KI-Beschleuniger wie NVIDIA Blackwell packen über 200 Milliarden Transistoren auf ein Dual-Die-Modul (zwei gekoppelte Siliziumchips).

:::slides-and-book{minutes="3" subtitle="Grundvoraussetzung Rechenleistung"}
#### Von Lilienfeld (1925) & 1 Transistor (1947) zu 208 Mrd. (2024)
<div class="ml-cols-3">
<div class="ml-img-card">
<img src="/figures/01-orig-transistor-1947.jpeg" alt="Nachbau des ersten Spitzentransistors aus den Bell Labs von 1947" />
<span><strong>1925 / 1947 (Bell Labs; § 51 UrhG):</strong> Prinzip erfunden von J. E. Lilienfeld (1925); erster funktionsfähiger Nachbau in den Bell Labs (1947).</span>
</div>
<div class="ml-img-card">
<img src="/figures/01-orig-apple-m4.jpeg" alt="Mikroskopaufnahme des Apple M4 Prozessors mit CPU-, GPU- und NPU-Bereichen" />
<span><strong>2024 (Apple M4; TechInsights, § 51 UrhG):</strong> ~28 Mrd. Transistoren mit dedizierter GPU &amp; NPU.</span>
</div>
<div class="ml-img-card">
<img src="/figures/01-orig-nvidia-blackwell.jpeg" alt="NVIDIA Blackwell KI-Beschleuniger Dual-Die-Modul präsentiert von Jensen Huang" />
<span><strong>2024/25 (NVIDIA Blackwell; § 51 UrhG):</strong> ~208 Mrd. Transistoren pro Dual-Die-Modul für KI-Training.</span>
</div>
</div>

*Abbildung 7: Entwicklung der Rechenleistung vom ersten Spitzentransistor (Bell Labs) über moderne Laptop-Chips (Apple M4) bis zu KI-Beschleunigern (NVIDIA Blackwell).*

> **Warum GPUs statt CPUs?** CPUs lösen wenige komplexe Aufgaben nacheinander; GPUs berechnen tausende Matrixmultiplikationen gleichzeitig.
<!-- notes -->
Ausdrücklich Julius Edgar Lilienfeld (1925/26) als eigentlichen Erfinder des Transistor-Prinzips würdigen und 1947 (Bell Labs) als ersten funktionsfähigen Spitzentransistor einordnen. Danach den Unterschied CPU vs. GPU über das Bild „wenige komplexe Allrounder vs. tausende parallele Rechenkerne“ greifbar machen.
:::

**Warum GPUs statt normaler CPUs?** Eine klassische Hauptrecheneinheit (**CPU**, *Central Processing Unit*) besteht aus vergleichsweise wenigen, aber sehr komplexen Rechenkernen (oft 8 bis 16 im Laptop). Sie ist darauf optimiert, sehr unterschiedliche, stark verzweigte Aufgaben nacheinander extrem schnell abzuarbeiten, etwa Betriebssystem, Browser, Datenbankabfragen und Office-Programme (bildlich wie einige wenige hochspezialisierte Spitzenköche, die jedes komplizierte Rezept beherrschen). Eine **Grafikkarte (GPU**, *Graphics Processing Unit*) verfolgt das gegenteilige Konstruktionsprinzip: Sie besitzt **tausende einfachere Rechenkerne**, die gleichzeitig exakt dieselbe einfache Rechenoperation auf tausenden Zahlen parallel ausführen können (bildlich wie eine Großküche mit tausend Helfern, die gleichzeitig Kartoffeln schälen). Ursprünglich entstand diese Architektur für Millionen Pixel in 3D-Computerspielen. Mathematisch beruhen sowohl 3D-Grafikberechnungen (Koordinatentransformationen und Schattierungen) als auch das Training tiefer neuronaler Netze im Kern auf denselben massenhaft parallelen Multiplikationen und Additionen großer Zahlentabellen (**Matrixmultiplikationen**). Deshalb trainiert eine moderne GPU ein neuronales Netz oft zehn- bis hundertmal schneller als eine normale CPU.

:::slides-and-book{minutes="3" subtitle="Exponentielles Wachstum"}
#### Moore's Law: Verdopplung alle zwei Jahre

![Our World in Data Grafik zu Moore's Law: Logarithmischer Anstieg der Transistoranzahl auf Mikrochips von 1970 bis 2020](/figures/01-orig-moores-law-owid.png)

*Abbildung 8: Moore's Law (Quelle: Hannah Ritchie & Max Roser, Our World in Data, Lizenz CC-BY).*

> **Logarithmische Skala beachten:** Jeder Schritt um Faktor 10 verzehnfacht die Rechenfähigkeit und drückt den Preis je Rechenoperation dramatisch.
<!-- notes -->
Unbedingt die logarithmische Y-Achse erklären! Jeder große Schritt bedeutet Faktor 10 mehr Transistoren auf demselben Chip: sowohl ein Sprung in der Fähigkeit (Modelle, die früher Jahre brauchten, laufen in Minuten) als auch ein massiver Preisverfall je Rechenoperation.
:::

**Was die logarithmische Skala für Fähigkeit und Preis bedeutet:** Auf einer normalen (linearen) Achse wären die Chips der 1970er Jahre neben heutigen Prozessoren nicht einmal einen Pixel hoch. Auf der **logarithmischen Y-Achse** von Abbildung 8 bedeutet jeder große vertikale Schritt **Faktor 10** (von 1.000 auf 10.000, auf 100.000, auf 1 Million usw.). Praktisch hat das zwei enorme Folgen. Erstens explodiert die **Rechenfähigkeit**: Ein neuronales Netz, das 1990 auf damaligen Großrechnern Jahre gerechnet hätte, trainiert heute in Minuten, so daß völlig neue Modellklassen überhaupt erst praktisch testbar wurden. Zweitens fällt der **Preis pro Rechenoperation** über die Jahrzehnte um viele Größenordnungen: Ein heutiges Mittelklasse-Smartphone besitzt ein Vielfaches der Rechenleistung von Millionen-Dollar-Supercomputern der 1980er Jahre, bei einem winzigen Bruchteil von Anschaffungspreis, Baugröße und Stromverbrauch.

#### Säule 3: Daten und warum Menge allein nicht reicht

Parallel zur Rechenleistung wuchs durch Internet, Smartphones und Sensorik die weltweit verfügbare Datenmenge exponentiell. Bereits 2001 zeigten Michele Banko und Eric Brill in einer klassischen Studie zur Sprachverarbeitung, daß die Genauigkeit sehr unterschiedlicher Lernalgorithmen vor allem dann dramatisch stieg, wenn die Trainingsdatenmenge von einer Million auf eine Milliarde Wörter vergrößert wurde [@banko2001]. Pedro Domingos faßte diese Erfahrung 2012 in einem vielzitierten Übersichtsartikel treffend zusammen [@domingos2012]:

> „As a rule of thumb, a dumb algorithm with lots and lots of data beats a clever one with modest amounts of it.“ (P. Domingos, 2012, S. 85 [@domingos2012])

Gleichzeitig gilt die wichtige Ergänzung aus der Praxis: **Mehr Daten schlagen oft klügere Algorithmen, aber bessere, sauberere Daten schlagen bloß größere Datenmengen.** Verzerrte, veraltete oder fehlerhafte Daten produzieren lediglich schneller und verläßlicher falsche Modelle.

Ökonomisch hat diese Datenverfügbarkeit ganze Branchen umgebaut: Große digitale Plattformen für Mobilität, Unterkünfte, Handel oder Medien besitzen oft keine eigenen Fahrzeuge, Hotels oder Warenlager. Ihr zentraler Wettbewerbsvorteil besteht darin, Interaktionsdaten systematisch zu erfassen, in stabilen Datenpipelines (*Extract, Transform, Load*, kurz ETL) aufzubereiten und in bessere Empfehlungen, Preise und Dienste zu übersetzen. Da digitale Software im Gegensatz zu physischen Gütern nahezu verschwindende Grenzkosten pro zusätzlichem Nutzer aufweist, skalieren datengetriebene Plattformen extrem schnell.

:::slides-only{minutes="3" subtitle="Grundvoraussetzung Daten"}
### Daten: Warum große Plattformen heute Datenunternehmen sind
- **Empirischer Befund:** 1.000-mal mehr Daten schlagen oft komplexere Algorithmen auf kleinen Datensätzen [@banko2001].
- **Pedro Domingos (2012):** *„As a rule of thumb, a dumb algorithm with lots and lots of data beats a clever one with modest amounts of it.“* [@domingos2012]
- **Plattform-Ökonomie:** Globale Mobilitäts-, Unterkunfts- und Medienplattformen besitzen kaum Inventar, aber die Datenlogik.
- **Aber:** Quantität ersetzt keine Qualität (Datenaufbereitung vertiefen wir in Vorlesung 2).

> **Merksatz:** Daten sind der Treibstoff, aber erst Datenqualität entscheidet über verläßliche Generalisierung.
<!-- notes -->
Das verifizierte Domingos-Zitat einordnen und direkt mit Banko & Brill (2001) verbinden. Wichtig: Nicht bei „mehr Daten = immer besser“ stehen bleiben, sondern sofort die Qualitäts-Warnung setzen.
:::

#### Säule 4: Menschen und Organisation

Die häufigste Ursache gescheiterter KI-Vorhaben liegt nicht im Code, sondern in der vierten Säule: den **Menschen**. Ein Modell weiß weder, welches Problem tatsächlich gelöst werden soll, noch welche Nebenwirkungen in der realen Welt inakzeptabel sind. Erfolgreiche Projekte erfordern interdisziplinäre Teams, in denen Fachleute aus der jeweiligen Domäne (z. B. Medizin, Psychologie, Betriebswirtschaft, Recht) eng mit Data Scientists und Software-Engineers zusammenarbeiten, überholte Prozesse kritisch hinterfragen und klare Verantwortlichkeiten klären.

:::slides-only{minutes="3" subtitle="Grundvoraussetzung Menschen"}
### Menschen: Der oft unterschätzte Engpaß
- **Domänenwissen:** Algorithmen erkennen Korrelationen, verstehen aber weder Kontext noch Sinn einer Fragestellung.
- **Interdisziplinäre Teams:** Fachabteilung, Datenanalyse, Engineering, Ethik und Recht müssen gemeinsam entscheiden.
- **Kultur & Kompetenz:** Silodenken, starre Prozesse und mangelnde Datenkompetenz bremsen stärker als fehlende GPUs.
- **Verantwortung:** Am Ende verantworten immer Menschen, wofür ein Modell eingesetzt wird (Vorlesung 9).

> **Kernaussage:** KI ersetzt kein kritisches Denken, sondern macht fundiertes fachliches Urteilsvermögen wertvoller.
<!-- notes -->
Kurz den Bogen zu den verschiedenen Studiengängen im Raum schlagen: Genau deshalb sitzen hier nicht nur Informatikerinnen und Informatiker.
:::

### Warum moderne KI die Cloud braucht (und wann eigene Server gewinnen)

Für die praktischen Übungen dieses Kurses reicht Ihr normaler Laptop oder ein kostenfreies Browser-Notebook völlig aus. In der industriellen Praxis stößt ein einzelner Rechner jedoch schnell an drei Grenzen: den **Speicherbedarf** (Terabytes bis Petabytes an Trainingsdaten; ein Petabyte entspricht einer Million Gigabyte, also rund zweitausend voll belegten Laptop-Festplatten), den **extremen Rechenbedarf während des Trainings** (Hunderte bis Tausende GPUs über Tage oder Wochen) und das **stark schwankende Lastprofil**. Nach dem initialen Training wird die enorme Rechenkapazität für den laufenden Betrieb, die sogenannte **Inferenz (Inference)**, oft gar nicht mehr in demselben Umfang benötigt.

Genau hier liegt der wirtschaftliche Kern von **Cloud Computing** (über große Anbieter wie Amazon Web Services, Microsoft Azure oder Google Cloud): Statt eigene Rechenzentren für seltene Spitzenlasten zu kaufen und zu warten, mieten Teams Rechenleistung und Speicher bedarfsgerecht nach Nutzung. **Ein konkretes Kostenbeispiel macht die Größenordnung deutlich:** Ein einzelner professioneller KI-Server mit acht Hochleistungs-GPUs kostet in der Anschaffung schnell **250.000 bis 400.000 Euro** (hinzu kommen Stromversorgung, Kühlung, Rechenzentrumsfläche und Personal). Ein Forschungs- oder Startup-Team, das ein eigenes Modell für ein Projekt zwanzig Stunden lang auf genau so einem Server in der Cloud trainiert, zahlt dafür typischerweise nur **einige hundert Euro** statt einer Viertelmillion Fixkosten. Gleichzeitig bieten Cloud-Plattformen verwaltete ML-Dienste und automatisierte Modellpipelines (**AutoML**), die wiederkehrende Infrastrukturarbeit abnehmen.

**Abwägung in der Praxis:** Cloud Computing ist dennoch kein Selbstläufer. Wer streng geschützte Daten verarbeitet (etwa klinische Patientendaten unter der DSGVO), hohe laufende Datenübertragungskosten (*Egress-Kosten*) vermeiden möchte oder eine starke Abhängigkeit von einem einzelnen Cloud-Anbieter (*Vendor Lock-in*) scheut, fährt oft mit eigenen oder hybriden Servern (*On-Premise*) besser. Auch wirtschaftlich kippt die Rechnung bei dauerhafter Vollauslastung: Läuft ein GPU-Server im Großunternehmen rund um die Uhr (24/7) unter voller Last, liegen die jährlichen Cloud-Mietkosten oft in derselben Größenordnung wie der Kaufpreis, so daß sich eigene Hardware nach etwa ein bis zwei Jahren amortisiert. Wie man produktive Modelle danach dauerhaft überwacht und wartet, greifen wir in [Vorlesung 06 (Machine Learning Operations, MLOps)](/06-modell-evaluation/) und für autonome Agenten in [Vorlesung 12 (Agentic AI at Scale)](/12-agentic-ai/) wieder auf.

:::slides-only{minutes="3" subtitle="Infrastruktur in der Praxis"}
### Warum moderne KI in der Cloud läuft
- **Rechenspitzen:** Training großer Modelle braucht extrem viele GPUs, oft aber nur zeitweise.
- **Konkretes Kostenbeispiel:** Kauf eines 8-GPU-Servers ca. **250.000–400.000 €** (+ Strom/Betrieb) vs. **wenige hundert Euro** Cloud-Miete für ein 20-Stunden-Training.
- **Chancengleichheit:** Auch Startups und Hochschulen nutzen ohne Millioneninvestition moderne GPU-Cluster (AWS, Azure, Google Cloud).
- **Wann On-Premise gewinnt:** Streng regulierte Daten (DSGVO/Klinik), *Vendor Lock-in* oder 24/7-Vollauslastung (Break-even oft nach 1–2 Jahren).

> **Brücke im Kurs:** Klassischer ML-Betrieb (MLOps) folgt in VL 06; produktive Agenten-Stacks (Agentic AI at Scale) in VL 12.
<!-- notes -->
Das Kostenbeispiel (250k–400k € Kaufpreis inkl. Betrieb vs. wenige hundert € stundenweise Miete) macht sofort klar, warum Cloud-Computing für Experimente gewinnt, bei 24/7-Vollauslastung aber wieder eigene Cluster wirtschaftlich sind.
:::

### Typische systematische Herausforderungen (und erste Gegenmaßnahmen)

Bevor Sie Ihr erstes eigenes Modell trainieren, sollten Sie vier systematische Schwächen kennen, an denen ML-Vorhaben unabhängig vom Algorithmus immer wieder scheitern:

1. **Datenqualität schlägt Modellkomplexität (*Garbage in, garbage out*):** Fehlende Werte, uneinheitliche Einheiten oder verzerrte Stichproben lassen selbst das modernste Modell falsche Schlüsse ziehen. *Gegenmaßnahme:* Systematische **Explorative Datenanalyse (EDA)** und Qualitätsprüfung vor jedem Modelltraining ([Vorlesung 02](/02-grundlagen-data-science/)).
2. **Auswendiglernen statt Kompression (Überanpassung / Overfitting):** Ein sehr komplexes Modell kann Trainingsdaten perfekt reproduzieren, indem es zufälliges Rauschen mitlernt, und auf neuen Daten versagen. *Gegenmaßnahme:* Strikte Trennung von Trainings- und Testdaten sowie einfache Baselines als Vergleichsmaßstab ([Vorlesung 04](/04-ueberwachtes-lernen-regression/) und [Vorlesung 06](/06-modell-evaluation/)).
3. **Korrelation ist keine Kausalität:** Machine Learning entdeckt statistische Zusammenhänge, keine Ursache-Wirkungs-Ketten. Daß Eisverkäufe und Sonnenbrände gemeinsam steigen, bedeutet nicht, daß Eisessen Sonnenbrand verursacht. Auch Verfahren der **Erklärbaren KI (Explainable AI, XAI)** zeigen nur, welche Merkmale ein Modell nutzt, beweisen aber keine Kausalität. *Gegenmaßnahme:* Fachliches Domänenwissen und kontrollierte Experimente statt blinder Interpretation von Modellgewichten ([Vorlesung 02](/02-grundlagen-data-science/) und [Vorlesung 09](/09-explainable-ai-fairness/)).
4. **Infrastruktur-, Latenz- und Kostenrealität:** Ein Modell, das im Notebook 95 % Genauigkeit erreicht, aber drei Sekunden Antwortzeit (**Latenz, Latency**) pro Anfrage benötigt oder Millionen an Cloud-Kosten verursacht, ist für eine Echtzeit-App unbrauchbar. *Gegenmaßnahme:* Frühzeitige Last- und Kostenabschätzung sowie mehrstufige Systemarchitekturen (siehe Case Study unten sowie [Vorlesung 06](/06-modell-evaluation/) & [Vorlesung 12](/12-agentic-ai/)).

:::slides-only{minutes="4" subtitle="Kritische Einordnung"}
### Vier typische systematische Herausforderungen im ML
- **Datenqualität (*Garbage in, garbage out*):** Fehlerhafte Daten ruinieren jedes Modell → *Gegenmaßnahme:* Explorative Datenanalyse (EDA, VL 02).
- **Überanpassung (Overfitting):** Modell lernt Rauschen statt Struktur → *Gegenmaßnahme:* Evaluation auf neuen Daten (VL 06).
- **Korrelation ≠ Kausalität:** Vorhersagekraft beweist keine Ursache → *Gegenmaßnahme:* Domänenwissen & Experimente (VL 02 & 09).
- **Skalierung, Latenz & Kosten:** Notebook-Erfolg ≠ Produktionsreife → *Gegenmaßnahme:* Mehrstufige Architektur (Case Study, MLOps VL 06 & Agentic AI VL 12).

> **Grundregel:** Ein kritisches Verständnis der Grenzen eines Modells ist wertvoller als blindes Optimieren auf die nächste Nachkommastelle.
<!-- notes -->
Diese 4 Punkte spannen die Brücke zu den wichtigsten kritischen Kapiteln des Semesters (VL 2, 6, 9, 12). Wichtig bei Punkt 3: Selbst XAI zeigt nur Modell-Korrelationen, keine Kausalität; für Ursache-Wirkung braucht es Experimente und Fachwissen.
:::

:::vertiefung{title="Skalierungsgesetze (Chinchilla & Falcon) & Kompression als Lernprinzip"}
Die Beobachtung von Banko & Brill [@banko2001] und Domingos [@domingos2012], daß Datenmenge und Rechenleistung über den Erfolg entscheiden, wurde für moderne neuronale Sprachmodelle systematisch vermessen. In der vielzitierten *Chinchilla*-Studie trainierten Hoffmann et al. über 400 Sprachmodelle von 70 Millionen bis über 16 Milliarden Parametern auf 5 bis 500 Milliarden Tokens [@hoffmann2022chinchilla].

Das zentrale Ergebnis widerlegte den damals verbreiteten Trend, Modelle immer größer zu machen, ohne die Datenmenge mitwachsen zu lassen: Für ein festes Rechenbudget $C$ sollten die Anzahl der Modellparameter $N$ und die Anzahl der Trainingstokens $D$ **gleichmäßig skalieren** (verdoppelt man die Modellgröße $N$, sollte man auch die Datenmenge $D$ verdoppeln) [@hoffmann2022chinchilla]. Ein rechenoptimal trainiertes 70-Milliarden-Modell (*Chinchilla*), trainiert mit **demselben Trainingsbudget wie Gopher (280 Mrd. Parameter)**, aber auf viermal so vielen Tokens, übertraf dadurch sowohl Gopher als auch GPT-3 (175 Mrd.) und deutlich größere Modelle, bei erheblich geringeren Inferenzkosten [@hoffmann2022chinchilla].

**Datenqualität schlägt bloße Masse (Falcon & RefinedWeb):** Kurz darauf zeigten Penedo et al. und Almazrouei et al. mit der **Falcon**-Modellfamilie, daß nicht nur das Verhältnis aus Modellgröße und Token-Menge, sondern vor allem **strenge Filterung, Deduplizierung und Datenkuratierung** entscheidend sind [@penedo2023refinedweb; @almazrouei2023falcon]. Auf dem sorgfältig bereinigten Web-Korpus **RefinedWeb** (kombiniert mit einem kleinen Anteil kurierter Daten) erreichte bzw. übertraf das deutlich kleinere **Falcon-40B** (trainiert auf 1 Billion Tokens) größere Modelle wie **LLaMA-65B**, **PaLM-62B**, **Chinchilla (70B)** und **GPT-3 (175B)**, und zwar bei nur rund **75 % des Trainings-Budgets von GPT-3**, **40 % von Chinchilla** und **80 % von PaLM-62B** [@penedo2023refinedweb; @almazrouei2023falcon].

Beide Befunde bestätigen direkt unsere Kurs-Kernthese: Ein zu großes Modell auf zu wenigen oder verrauschten Daten hat zu viel freie Kapazität (schwache Kompression, hohes Overfitting-Risiko); erst das richtige Gleichgewicht aus Modellkapazität, Datenmenge und hoher Datenqualität erzwingt generalisierende Kompression. Jürgen Schmidhuber formulierte dieses Kompressionsprinzip im Original noch grundsätzlicher für Lernen, Wissenschaft und Entdeckung: „In particular, we reject the traditional Boltzmann / Shannon notion of surprise, and demonstrate that both science and art can be regarded as by-products of the desire to create / discover more data that is compressible in hitherto unknown ways“ (J. Schmidhuber, 2009, S. 4 [@schmidhuber2009compression]).
:::

---

## Case Study: Wie entsteht ein daten- und ML-intensives System? (Instagram & YouTube)

*Stufe 2: Anwendung in der Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Case Study
## Schrittweiser Aufbau eines Daten- & ML-Systems (Instagram & YouTube)
:::

### Was ist System Design, und warum gehen wir in sechs Schritten vor?

In den kommenden Wochen arbeiten wir meist mit überschaubaren, bereits vorliegenden Datensätzen. Um jedoch zu verstehen, **woher** reale Milliarden-Datensätze stammen, warum Cloud-Infrastruktur unverzichtbar ist und **wie** fast alle Themen dieses Kurses in einer einzigen Alltags-App zusammenspielen, nutzen wir die Methode des **System Design** für **datenintensive verteilte Systeme** (*Data-Intensive Distributed Systems*, vgl. Kleppmann [@kleppmann2017]).

In der Praxis großer Tech-Unternehmen hat sich für den Entwurf solcher Plattformen ein strukturiertes **Sechs-Schritte-Vorgehen** etabliert (etwa nach Alex Xu, *System Design Interview – An Insider's Guide* [@xu2020systemdesign]):

1. **Anforderungen klären (*Requirements Clarification*):** Funktionale Anforderungen (Was soll das System tun, inklusive personalisierter Empfehlungen?) und nicht-funktionale Anforderungen (Skalierbarkeit, Verfügbarkeit, Latenz, Konsistenz) sauber abgrenzen.
2. **Kapazitätsabschätzung (*Back-of-the-Envelope Estimation*):** Grobe Überschlagsrechnung zu Nutzerzahlen, Anfragen pro Sekunde (QPS), Speicherbedarf und Netzwerkbandbreite; sie zeigt sofort, ob ein einzelner Server genügt oder weltweite Rechenzentren und mehrstufige ML-Filter nötig sind.
3. **Schnittstellen definieren (*System Interface / API Design*):** Festlegen der zentralen Endpunkte (z. B. REST oder GraphQL) inklusive Ein- und Ausgabeparametern. Bei datengetriebenen Produkten legen genau diese Interaktions-APIs fest, welche Nutzungssignale (Klicks, Likes, Verweildauer) später als Trainingsdaten für ML-Modelle entstehen.
4. **Datenmodell und Speicherung (*Data Model & Storage*):** Entitäten und Zugriffsmuster definieren sowie die passende Speichertechnologie (SQL vs. NoSQL, Object Storage sowie für ML zusätzlich Feature- und Embedding-Speicher) auswählen.
5. **Grobarchitektur entwerfen (*High-Level Design*):** Ein Architekturdiagramm mit den Hauptkomponenten (Clients, Server, Bild-/Datenspeicher, Datenbanken) und dem Datenfluß zeichnen, um die Kernlogik sichtbar zu machen und Engpässe offenzulegen.
6. **Detailanalyse & Engpässe lösen (*Deep Dive & Bottlenecks*):** Kritische Systemteile vertiefen (z. B. Sharding, Replikation, Caching-Strategien, Asynchronität via Message Queues, CDN) und Architekturentscheidungen (Trade-offs) begründen [@kleppmann2017]. Bei KI-Plattformen umfaßt diese Detailanalyse zwei eng verzahnte Engpässe: **Deep Dive A** löst die Infrastruktur- und Skalierungs-Engpässe in der Cloud, **Deep Dive B** bettet die mehrstufige **ML-Schicht** unter harten Latenzgrenzen ein.

Dieser strukturierte Ablauf verhindert teure Fehlentscheidungen und schafft eine gemeinsame Sprache zwischen Fachbereich, Engineering und Data Science. Wir wenden genau diese sechs Schritte nun zuerst auf **Instagram** [@meta2023instagram] und anschließend analog auf **YouTube** [@covington2016youtube] an.

:::slides-only{minutes="3" subtitle="Case Study · Methodik"}
### Was ist System Design? Das 6-Schritte-Vorgehen
- **Wozu System Design?** Systematischer Entwurf großer Software- und Datensysteme: Architektur, Skalierung, Latenz und Kosten klären, bevor gebaut wird [@xu2020systemdesign; @kleppmann2017].
- **Die 6 Schritte des System Designs (nach A. Xu [@xu2020systemdesign]):**
  - **1.** Anforderungen klären · **2.** Kapazitätsabschätzung · **3.** Schnittstellen (API) definieren
  - **4.** Datenmodell &amp; Speicherung · **5.** Grobarchitektur · **6.** Detailanalyse &amp; Engpässe lösen
- **Wo greift ML ein?** Anforderungen &amp; Latenz (1–2), Feedback-Signale (3), Feature-/Embedding-Speicher (4) und mehrstufige ML-Pipeline als Engpaß-Lösung (6).

> **Leitprinzip:** Gute Systemarchitektur begründet jede Komponente aus konkreten Anforderungen, Lastzahlen und Trade-offs.
<!-- notes -->
Das Standardvorgehen nach Alex Xu (System Design Interview) klar von Kleppmann (Grundlagen verteilter Datensysteme) trennen. Betonen: ML ist kein nachträglich angeklebter Schritt, sondern greift in Anforderungen, APIs, Datenmodell und vor allem als eigener Engpaß-Deep-Dive in Schritt 6.
:::

### Teil A: Instagram Schritt für Schritt

#### Schritt 1: Anforderungen klären

Funktional läßt sich der Kern von Instagram in wenigen Anforderungen beschreiben: Fotos und Videos hochladen, Inhalte ansehen, liken und kommentieren, Profilen folgen sowie einen **personalisierten Feed und Explore-Bereich** ausspielen (genau hier entsteht die zentrale ML-Anforderung). Entscheidend für die Systemarchitektur sind die **nicht-funktionalen Anforderungen**: hohe Verfügbarkeit weltweit, sehr geringe Wartezeit (Latenz unter einigen hundert Millisekunden, auch für das ML-Ranking!) und hohe Verläßlichkeit, damit hochgeladene Inhalte nicht verloren gehen [@xu2020systemdesign; @kleppmann2017].

#### Schritt 2: Kapazitätsabschätzung

Eine grobe Kapazitätsabschätzung macht sofort klar, warum ein einzelner Server in Sekunden zusammenbrechen würde und warum kein einzelnes großes neuronales Netz alle Milliarden Beiträge live durchrechnen kann:
- **Schreiblast (Uploads):** Angenommen, auf einer globalen Plattform mit über einer Milliarde aktiver Nutzerinnen und Nutzer werden täglich rund **100 Millionen** Bilder mit durchschnittlich **300 KB** hochgeladen. Das ergibt bereits **30 Terabyte (TB) pro Tag** (rund **350 MB pro Sekunde** im Tagesmittel, zu Spitzenzeiten ein Vielfaches) und über **10 Petabyte pro Jahr** allein an neuen Bilddaten.
- **Leselast (Feed-Abrufe):** Inhalte werden weit häufiger betrachtet als erstellt. Bei **1 Milliarde** aktiven Nutzerinnen und Nutzern, die im Schnitt **10 Bilder pro Tag** à **300 KB** abrufen, entstehen **3 Petabyte (PB) pro Tag** bzw. rund **35 Gigabyte pro Sekunde** reine Bild-Auslieferung.

:::slides-only{minutes="3" subtitle="Case Study Instagram · Schritt 1 & 2"}
### Anforderungen & Kapazitätsabschätzung (Instagram)
- **Funktional:** Bilder/Videos hochladen, ansehen, liken, kommentieren, folgen, **personalisierter Newsfeed (ML)**
- **Nicht-funktional:** Hohe Verfügbarkeit, geringe Latenz (&lt; 200 ms inkl. ML-Ranking), kein Datenverlust [@xu2020systemdesign; @kleppmann2017]
- **Schreiblast (Uploads):** 100 Mio./Tag × 300 KB = **30 TB/Tag** (~350 MB/s, &gt; 10 PB/Jahr)
- **Leselast (Feed-Abrufe):** 1 Mrd. Nutzer × 10 Bilder/Tag × 300 KB = **3 PB/Tag** (~35 GB/s)

> **Erkenntnis:** Die Leselast übersteigt die Schreiblast um Faktor 100; deshalb müssen beide Pfade getrennt skaliert werden.
<!-- notes -->
Die Überschlagsrechnung bewußt kurz nachrechnen lassen! Betonen, daß solche Annahmen initial getroffen und laufend überprüft werden, aber sofort die Größenordnung (TB vs. PB) klar machen.
:::

:::vertiefung{title="Back-of-the-Envelope-Kapazitätsabschätzung nachgerechnet"}
Solche Überschlagsrechnungen (*Back-of-the-Envelope Estimations*) gehören zum Standard-Handwerkszeug beim Entwurf datenintensiver Systeme [@xu2020systemdesign]. Entscheidend ist sauberes Rechnen mit Zehnerpotenzen (1 Tag hat $86.400 \approx 8{,}64 \cdot 10^4$ Sekunden; $1\,\text{KB} \approx 10^3\,\text{B}$, $1\,\text{TB} = 10^{12}\,\text{B}$, $1\,\text{PB} = 10^{15}\,\text{B}$):

$$
\begin{aligned}
\text{Schreiblast (100 Mio. Uploads/Tag)} &= 10^8 \cdot 3 \cdot 10^5\,\text{B} = 3 \cdot 10^{13}\,\text{B/Tag} = 30\,\text{TB/Tag} \\
\text{Durchschnittliche Schreibrate} &= \frac{3 \cdot 10^{13}\,\text{B}}{8{,}64 \cdot 10^4\,\text{s}} \approx 347\,\text{MB/s}
\end{aligned}
$$

$$
\begin{aligned}
\text{Leselast (1 Mrd. Nutzer} \times \text{10 Bilder/Tag)} &= 10^9 \cdot 10 \cdot 3 \cdot 10^5\,\text{B} = 3 \cdot 10^{15}\,\text{B/Tag} = 3\,\text{PB/Tag} \\
\text{Durchschnittliche Leserate} &= \frac{3 \cdot 10^{15}\,\text{B}}{8{,}64 \cdot 10^4\,\text{s}} \approx 34{,}7\,\text{GB/s}
\end{aligned}
$$

Beachten Sie das Verhältnis von **1 : 100** zwischen Schreiben und Lesen. Genau dieses Mißverhältnis erzwingt architektonisch getrennte Schreib- und Lesepfade, aggressive Zwischenspeicher (*Caches*), weltweite Content Delivery Networks (CDNs) und schreiboptimierte Datenbanken mit dedizierten Lesekopien (*Read Replicas*) [@kleppmann2017].
:::

#### Schritt 3: Schnittstellen definieren

Bevor Server und Netzwerke gezeichnet werden, legt Schritt 3 die Programmierschnittstellen (**APIs**) zwischen App und Backend fest [@xu2020systemdesign]:
- **Schreib-Endpunkte (`POST`):** `UploadImage(userID, image, caption, location, tags)`, `LikeImage(userID, photoID)`, `Comment(userID, photoID, text)` und `FollowUser(userID, otherUserID)`.
- **Lese-Endpunkte (`GET`):** `ViewImage(userID, photoID)`, `GetFeed(userID)` und `GetAdverts(userID)`.
- **ML-Perspektive:** Genau diese Interaktions-APIs (Klicks, Likes, Verweildauer, „Weniger anzeigen“) liefern die Trainings- und Feedback-Signale für spätere Empfehlungsmodelle.

#### Schritt 4: Datenmodell und Speicherung

Aufbauend auf den Schnittstellen definiert Schritt 4 die zentralen Entitäten und wählt passende Speichertechnologien aus [@xu2020systemdesign; @kleppmann2017]:
- **Entitäten:** `User` (UserID, Name, Standort, LastActive), `Photos` (PhotoID, UserID, Speicherpfad, Caption, Tags), `Follower` (Graph wer wem folgt) sowie Interaktions-Logs.
- **Speicherwahl:** Große, unstrukturierte Bild- und Videodateien gehören in einen **Object Storage** (z. B. S3/GCS); Metadaten und Social Graph liegen je nach Konsistenz- und Skalierungsbedarf in **SQL- oder NoSQL-Datenbanken**.
- **ML-Speicher:** Ergänzend halten **Feature Stores** und **Embedding-Indizes** kompakte Zahlenvektoren für Beiträge und Nutzerprofile für die schnelle Ähnlichkeitssuche bereit.

:::slides-only{minutes="3" subtitle="Case Study Instagram · Schritt 3 & 4"}
### Schnittstellen (APIs), Datenmodell & Speicherung
<div class="ml-cols">
<div class="ml-card">
<strong>Schritt 3: Schnittstellen (APIs)</strong>
<ul>
<li><strong>POST (Schreiben):</strong> <code>UploadImage</code>, <code>LikeImage</code>, <code>Comment</code>, <code>FollowUser</code></li>
<li><strong>GET (Lesen):</strong> <code>ViewImage</code>, <code>GetFeed</code>, <code>GetAdverts</code></li>
<li><strong>ML-Signale:</strong> Interaktionen (Likes, Verweildauer, „Weniger anzeigen“) erzeugen Trainingslabels.</li>
</ul>
</div>
<div class="ml-card">
<strong>Schritt 4: Datenmodell &amp; Speicherung</strong>
<ul>
<li><strong>Entitäten:</strong> <code>User</code>, <code>Photos</code>, <code>Follower</code>, Interaktions-Logs</li>
<li><strong>Speicherwahl:</strong> Object Storage (Medien) + SQL/NoSQL (Metadaten &amp; Graph) [@kleppmann2017]</li>
<li><strong>ML-Speicher:</strong> Feature Store &amp; Embedding-Index für schnelle Vektorsuche.</li>
</ul>
</div>
</div>

> **Praxishinweis:** APIs und Datenmodell sind kein reines Backend-Detail: Ohne sauber geloggte Interaktionen fehlen später die ML-Trainingsdaten.
<!-- notes -->
Kurz im Hörsaal fragen: Welche weiteren Signale (z. B. Verweildauer, Gerät, Uhrzeit, „Weniger anzeigen“) sollte die API direkt mitloggen, um Feeds und Werbung per ML zu verbessern?
:::

#### Schritt 5: Grobarchitektur entwerfen

Ein erster Architekturentwurf verbindet die Nutzer-App mit einem zentralen Webserver, der Bilder in einem Bildspeicher ablegt und Metadaten in einer einzelnen Datenbank speichert (Abbildung 9). Bei geringer Last funktioniert diese Grobarchitektur problemlos. Bei globaler Nutzung erzeugt sie jedoch drei gravierende **Flaschenhälse** (in Abbildung 9 bewußt rot hervorgehoben): Ein einzelner Webserver wird zum Ausfallpunkt (*Single Point of Failure*), weltweite Bildabrufe aus einem Rechenzentrum verursachen hohe Latenz, und parallele Schreib- und Lesezugriffe blockieren sich gegenseitig in derselben Datenbank; zudem bliebe der Feed ohne ML-Schicht eine ungeordnete chronologische Liste.

:::slides-and-book{minutes="3" subtitle="Case Study Instagram · Schritt 5" title="Schritt 5: Grobarchitektur (High-Level Design) und ihre Flaschenhälse"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/01-instagram-step4-grob.drawio.svg" alt="Instagram Schritt 5: Grobarchitektur mit Smartphone-Nutzern, einem zentralen Server, einem Bildspeicher und einer Datenbank sowie drei rot markierten Flaschenhälsen" />
<span class="ml-caption">Abbildung 9: Grobarchitektur im Einzelserver-Start mit den drei zentralen Flaschenhälsen (eigene Darstellung nach Xu [@xu2020systemdesign] und Kleppmann [@kleppmann2017]).</span>
</div>

> **Warum wir weiterdenken müssen:** Die Grobarchitektur erklärt den Datenfluß, bricht aber bei 3 PB/Tag Leselast sofort zusammen.
<!-- notes -->
Die drei roten Flaschenhälse explizit benennen: (1) ein einzelner Server als Ausfallpunkt, (2) kein CDN für globale Medienauslieferung, (3) Schreib- und Lesesperren in derselben Datenbank. Erst so verstehen Studierende, warum Schritt 6 all diese Bausteine braucht!
:::

#### Schritt 6: Detailanalyse & Engpässe lösen

Im sechsten Schritt vertiefen wir gezielt die kritischen Engpässe aus der Grobarchitektur und begründen die Architekturentscheidungen (Trade-offs) [@xu2020systemdesign; @kleppmann2017]. Bei einer modernen KI-Plattform wie Instagram besteht dieser Deep Dive aus zwei eng verzahnten Ebenen:

**Deep Dive A (Infrastruktur- und Skalierungs-Engpässe lösen – Cloud-Design):** Um alle drei Infrastruktur-Flaschenhälse aufzulösen, trennt das skalierbare Cloud-Design **Schreib- und Lesepfad** konsequent voneinander und verteilt die Last weltweit (Abbildung 10) [@kleppmann2017]:
- **Load Balancer & weltweit verteilte Server:** Verteilen eingehende Anfragen gleichmäßig und skalieren bei Lastspitzen automatisch mit.
- **Warteschlange (Message Queue):** Entkoppelt den Schreibpfad. Wenn Millionen Nutzer gleichzeitig posten, werden Upload-Nachbearbeitung und Speicherung asynchron (zeitversetzt im Hintergrund) abgearbeitet, ohne die App auszubremsen.
- **Object Storage & CDN (Content Delivery Network):** Speichern die großen Mediendateien und halten beliebte Bilder geografisch nah an den Nutzenden bereit.
- **Datenbank-Sharding, Lesekopien (Read Replicas) & Cache:** Trennen schreiboptimierte Speicherung (NoSQL/Sharding) von extrem schnellen Lesezugriffen über Zwischenspeicher und Replikate.

:::slides-and-book{minutes="3" subtitle="Case Study Instagram · Schritt 6 (Deep Dive A)" title="Schritt 6 (Deep Dive A): Skalierbares Cloud-Design"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/01-instagram-step5-skalierbar.drawio.svg" alt="Instagram Schritt 6 Deep Dive A: Skalierbare Cloud-Architektur mit Load Balancer, getrennten Schreib- und Lesepfaden, Queue, CDN, NoSQL, Read Replicas und Cache" />
<span class="ml-caption">Abbildung 10: Skalierbares Cloud-Design mit sauber getrennten Schreib- und Lesepfaden (eigene Darstellung).</span>
</div>

> **Zwischenstand:** Jetzt skaliert die Infrastruktur auf Milliarden Nutzer. Aber ohne ML wäre der Feed nur eine ungeordnete chronologische Liste!
<!-- notes -->
Jeden neuen Baustein direkt als Antwort auf einen der drei Flaschenhälse aus Schritt 5 erklären. Danach die zentrale Brücke zu Deep Dive B schlagen: Infrastruktur allein entscheidet noch nicht, WELCHE 20 Posts ein Nutzer sieht.
:::

**Deep Dive B (Personalisierungs- und Latenz-Engpaß durch ML lösen – 4-Stufen-ML-Schicht):** Genau auf diesem skalierbaren Cloud-Fundament sitzt die eigentliche Intelligenz moderner Plattformen (Abbildung 11). Schon beim Hochladen prüfen Computer-Vision-Modelle jedes Bild automatisch auf Regelverstöße (Moderation) und erzeugen kompakte Zahlenvektoren (**Embeddings**), die den Bildinhalt beschreiben. Im Lesepfad sorgt anschließend eine mehrstufige Empfehlungspipeline dafür, daß aus Milliarden Beiträgen in Millisekunden ein persönlicher Feed entsteht (und parallel ein separates Werbe-Ranking passende Anzeigen auswählt).

Warum wendet Instagram dabei nicht einfach ein einziges, extrem genaues neuronales Netz auf alle Milliarden Beiträge an? Weil die Rechenzeit linear mit der Anzahl geprüfter Beiträge wächst und jede Anfrage Minuten statt Millisekunden dauern würde. Meta Engineering löst diesen Trade-off über einen **vierstufigen Trichter** [@meta2023instagram]:

:::slides-and-book{minutes="3" subtitle="Case Study Instagram · Schritt 6 (Deep Dive B)" title="Schritt 6 (Deep Dive B): Cloud-System + ML-Schicht"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/01-instagram-ml-architektur.drawio.svg" alt="Instagram Schritt 6 Deep Dive B: Verteilte Cloud-Infrastruktur kombiniert mit Metas 4-Stufen-ML-Empfehlungsarchitektur" />
<span class="ml-caption">Abbildung 11: Gesamtsystem aus Cloud-Datenpfad (Blau) und 4-Stufen-ML-Schicht (Smaragd; eigene Darstellung nach Vorotilov &amp; Shugaepov [@meta2023instagram]).</span>
</div>

> **Vorschau auf das gesamte Semester:** Bildklassifikation/Moderation (VL 08), Embeddings & Retrieval (VL 03/11), Ranking (VL 05/07) und Fairness/Safety (VL 09) greifen hier ineinander [@meta2023instagram].
<!-- notes -->
Jetzt sieht man das große Ganze: Blau ist unser skalierbares Datensystem aus Deep Dive A, Smaragdgrün zeigt genau, wo ML-Modelle im Upload- und Lesepfad greifen. Auf der nächsten Folie schlüsseln wir die konkreten ML-Anwendungen einzeln auf.
:::

Im Detail arbeiten die vier Stufen wie ein immer feinerer Filter [@meta2023instagram]:

1. **Stufe 1: Retrieval (Milliarden → Hunderte/Tausende):** Verschiedene Kandidatenquellen, insbesondere ein **Two-Tower-Neuronales-Netz** (ein Turm komprimiert Nutzerprofile in eine kompakte Zahlenliste, eine sogenannte **Einbettung / Embedding**, der andere Turm komprimiert Beiträge in einen gleichartigen Vektor), durchsuchen per näherungsweiser Schnellsuche (**Approximate Nearest Neighbors, ANN**) blitzschnell Milliarden Einträge. Dieses Embedding-Prinzip lernen Sie in [Vorlesung 03](/03-unueberwachtes-lernen/) am Beispiel von Spotify (und im Dokumenten-Retrieval in [Vorlesung 11](/11-generative-ai-praxis/)) kennen.
2. **Stufe 2: First-Stage Ranking (Tausende → Top ~100):** Ein leichtgewichtiges Two-Tower-Netz mit umfangreichem Caching filtert die Kandidaten vor. Es wird darauf trainiert, die Auswahl des langsameren Hauptmodells aus Stufe 3 nachzuahmen (**Modelldestillation / Model Distillation**).
3. **Stufe 3: Second-Stage Ranking (Top ~100 → Wert-Score):** Erst für diese kleine Restmenge läuft ein rechenintensives **Multi-Task-Multi-Label-Netz (MTML)**, das feine Interaktionsmerkmale zwischen Nutzer und Beitrag auswertet. Es schätzt mehrere Wahrscheinlichkeiten $P(\dots)$ gleichzeitig (etwa für Klick, Like oder „Weniger anzeigen“) und gewichtet sie über ein vom Produktteam festgelegtes **Expected Value Model** mit Gewichten $W$:
   $$\text{Expected Value} = W_{\text{click}} \cdot P(\text{Click}) + W_{\text{like}} \cdot P(\text{Like}) - W_{\text{see less}} \cdot P(\text{See less}) + \dots$$
4. **Stufe 4: Final Reranking (Top ~100 → fertiger Feed):** Abschließende Filter entfernen oder stufen problematische Inhalte über **Integrity-Scores** (automatisierte Risikowerte für Spam oder Regelverstöße) herab und setzen Produktregeln durch (etwa Vielfalt, damit nicht fünf Beiträge desselben Accounts direkt hintereinander erscheinen).

:::slides-only{minutes="4" subtitle="Case Study Instagram · ML im Detail"}
### Welche ML-Anwendungen arbeiten konkret bei Instagram?
- **Beim Upload (Computer Vision, VL 8):** Automatische Inhaltsmoderation (Spam, Gewalt, Urheberrecht) und Berechnung von Bild-/Text-**Embeddings** (VL 3).
- **Stufe 1 & 2 (Retrieval & Vorfilter):** Two-Tower-Netze + ANN-Schnellsuche reduzieren Milliarden Beiträge auf die **Top ~100** (destilliert + gecacht) [@meta2023instagram].
- **Stufe 3 (Haupt-Ranking, VL 5 & 7):** MTML-Netz schätzt gleichzeitig $P(\text{Click})$, $P(\text{Like})$ und $P(\text{See less})$ im *Expected Value Model* [@meta2023instagram].
- **Stufe 4 (Final Reranking & Ads, VL 9):** Safety-/Integrity-Filter, Autorenvielfalt und paralleles Werbe-Ranking liefern den fertigen Feed in &lt; 200 ms.

> **Zentraler Trade-off:** Schnelle, grobe Kompression zuerst (Retrieval), teure Präzision erst für die Top ~100 (Ranking).
<!-- notes -->
Die Formel des Expected Value Models kurz diskutieren: Hier sieht man direkt, wie technische Gewichte (W_click positiv vs. W_see_less als Abzug) gesellschaftliche und psychologische Wirkung erzeugen (Clickbait vs. Nutzerzufriedenheit)!
:::

**Kritischer Blick auf den Trade-off:** Die Formel des Expected Value Models zeigt eindrücklich, daß ML-Architekturen niemals rein „neutral“ sind. Wählt das Produktteam das Gewicht $W_{\text{click}}$ sehr hoch und das Strafgewicht $W_{\text{see less}}$ zu niedrig, belohnt das Modell reißerischen Clickbait oder polarisierende Inhalte. Technische Optimierung und menschliche Zielsetzung lassen sich nicht trennen. Genau dieses Spannungsfeld vertiefen wir in [Vorlesung 09 (XAI, Bias & EU AI Act)](/09-explainable-ai-fairness/).

### Teil B: YouTube Schritt für Schritt hergeleitet

Als zweites Fallbeispiel schauen wir uns YouTube an (Abbildung 12, auf Basis von Googles klassischer Architektur-Publikation von Paul Covington, Jay Adams und Emre Sargin [@covington2016youtube]).

#### Schritt 1: Anforderungen klären

Funktional laden Creator Videos hoch, während Nutzer Videos suchen, flüssig streamen, abonnieren und personalisierte Startseiten- sowie „Nächstes Video“-Empfehlungen erhalten. Nicht-funktional sind ruckelfreies weltweites Streaming selbst bei schwankender Mobilfunkverbindung und eine Empfehlungslatenz unter hundert Millisekunden entscheidend.

#### Schritt 2: Kapazitätsabschätzung

Der wesentliche Unterschied zu Instagram liegt in der **Dateigröße**: Statt 300 KB pro Foto umfaßt ein einziges Video oft **100 MB bis mehrere Gigabyte** (Faktor 300 bis über 3.000 größer). Bei hunderten Stunden neu hochgeladenem Videomaterial pro Minute und über einer Milliarde wiedergegebener Videostunden pro Tag entstehen im Lesepfad enorme Streaming-Bandbreiten im zweistelligen bis dreistelligen Terabit-pro-Sekunde-Bereich.

#### Schritt 3: Schnittstellen definieren

Neben `UploadVideo` und `StreamSegment` erfaßt YouTube besonders reichhaltige **Nutzungssignale** als künftige ML-Trainingsdaten: nicht nur bloße Klicks, sondern vor allem die tatsächliche **Wiedergabedauer (Watch Time)**, Suchanfragen, Kanalabonnements, Gerätetyp und Abbruchzeitpunkte.

#### Schritt 4: Datenmodell und Speicherung

Rohe und transkodierte Videosegmente liegen in hochverfügbarem **Object Storage**, Video-Metadaten, Kanal-Abos und Watch-Time-Logs in verteilten SQL-/NoSQL-Datenbanken, ergänzt um Vektor-Embeddings für den Videokorpus.

#### Schritt 5: Grobarchitektur entwerfen

Ein einfacher zentraler Server scheitert hier noch schneller als bei Fotos: Eine rohe 4K-Videodatei läßt sich auf einem Smartphone im Zug gar nicht abspielen, und ein zentrales Rechenzentrum würde unter globalen Videoströmen sofort zusammenbrechen.

#### Schritt 6: Detailanalyse & Engpässe lösen

- **Deep Dive A (Video-Infrastruktur):** Im Schreibpfad zerlegt eine asynchrone **Transkodierungs-Pipeline** (entkoppelt über Warteschlangen) jedes hochgeladene Video automatisch in kurze Zeitsegmente und mehrere Auflösungen (von 360p bis 4K), so daß der Player die Qualität live an die Internetverbindung anpaßt. Im Lesepfad liegen beliebte Videos auf weltweiten **Edge-Servern eines Video-CDN** direkt bei den Internetanbietern nahe den Nutzenden.
- **Deep Dive B (ML-Schicht nach Covington et al. [@covington2016youtube]):** Schon beim Upload prüfen ML-Modelle Urheberrechte (*Content ID*), erstellen automatische Untertitel und filtern Regelverstöße. Für personalisierte Videoempfehlungen löst Google den Latenz-Engpaß über eine **zweistufige Deep-Learning-Architektur** (Abbildung 12): *Stufe 1 (Deep Candidate Generation)* verdichtet Millionen bis Milliarden Videos anhand von Seh- und Suchhistorie auf wenige Hundert Kandidaten (hoher *Recall* in Millisekunden); *Stufe 2 (Deep Ranking)* bewertet diese Kandidaten fein und optimiert statt bloßer Klicks (Clickbait-Risiko) auf die **erwartete Wiedergabedauer (*Expected Watch Time*)** [@covington2016youtube].

:::slides-and-book{minutes="4" subtitle="Case Study YouTube · Schrittweise Herleitung" title="Case Study YouTube: Video-Infrastruktur & ML"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/01-youtube-ml-architektur.drawio.svg" alt="YouTube System-Design und zweistufige Deep-Learning-Empfehlungsarchitektur" />
<span class="ml-caption">Abbildung 12: YouTube-Gesamtsystem aus Video-Transkodierung, Edge-CDN und zweistufiger ML-Empfehlung (eigene Darstellung nach Covington, Adams &amp; Sargin [@covington2016youtube]).</span>
</div>

> **Vergleich Instagram vs. YouTube:** Videos erfordern Transkodierung & Edge-Streaming, aber das ML-Kernmuster (*Grober Filter → Präzises Ranking*) ist identisch [@covington2016youtube; @meta2023instagram].
<!-- notes -->
Die Analogie zu Instagram klar herausarbeiten: Gleiche 6 System-Design-Schritte nach Alex Xu, aber zwei spannende Unterschiede bei YouTube: (1) Faktor 100–1.000 größere Mediendateien erzwingen Transkodierung in 360p–4K; (2) das Ranking optimiert auf erwartete Wiedergabedauer (Watch Time) statt bloßer Klicks, um Clickbait zu dämpfen.
:::

---

## Zusammenfassung

*Stufe 1 bis 2: Kernaussagen für die Praxis*

:::slides-only{layout="section" minutes="0.5"}
# Zusammenfassung & Ausblick
## Praxis-Checkliste, Perspektiven & Vorschau auf VL 02
:::

### Praxis-Checkliste: 5 Fragen vor jedem KI-Projekt

Bevor Sie im Studium, in einer Projektarbeit oder im Beruf ein Machine-Learning-System vorschlagen oder bewerten, prüfen Sie diese fünf Fragen:

1. **Brauchen wir ML?** Reicht eine klare Regel oder eine einfache Datenanalyse?
2. **Wie sauber sind die Daten?** Sind Umfang, Datenschutz und Verzerrungen (Biases) geklärt?
3. **Woran messen wir Erfolg?** Generalisiert das Modell auf *neue* Fälle, und welche Fehler sind teuer?
4. **Trägt die Infrastruktur den Betrieb?** Passen Latenz, Speicher und Cloud-Kosten zum Ziel?
5. **Wer verantwortet den Betrieb?** Wie erkennen wir Datendrift (Data Drift) und Nebenwirkungen?

> **Kompaß:** Ein gutes KI-Projekt beginnt nicht beim neuesten Modell, sondern bei einer präzisen Frage und sauberen Daten.

:::slides-only{minutes="2" subtitle="Zusammenfassung · Praxis-Checkliste"}
### 5 Fragen vor jedem KI-Projekt
1. **Brauchen wir ML?** Reicht eine deterministische Regel oder eine gute Grafik?
2. **Wie sauber sind die Daten?** Sind Qualität, Datenschutz und Biases geklärt?
3. **Woran messen wir Erfolg?** Generalisiert das Modell auf *neue* Fälle, und welche Fehler kosten am meisten?
4. **Trägt die Infrastruktur den Betrieb?** Passen Latenz, Speicher und Cloud-Kosten zum Ziel?
5. **Wer verantwortet den Betrieb?** Wie erkennen wir Data Drift und Nebenwirkungen?

> **Kompaß:** Ein gutes KI-Projekt beginnt nicht beim neuesten Modell, sondern bei einer präzisen Frage und sauberen Daten.
<!-- notes -->
Die fünf Prüffragen kurz zusammenfassen und dann auf der letzten Folie den Ausblick sowie die Brücke zu Vorlesung 02 schlagen.
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus & Vorschau auf die nächste Vorlesung*

Die Grenzen dessen, was durch datengetriebene Kompression erreichbar ist, verschieben sich derzeit stetig in zwei Richtungen. Erstens entsteht mit **AI for Science** ein neues wissenschaftliches Werkzeug: Neben Proteinfaltung [@golkov2016protein; @jumper2021alphafold] und Wetterprognose [@lam2023graphcast] beschleunigen ML-Modelle heute Materialforschung, medizinische Bildgebung und physikalische Simulationen. Zweitens entwickeln sich KI-Systeme von passiven Vorhersage- oder Textwerkzeugen zu **autonomen algorithmischen und Software-Agenten**, die Hypothesen testen, Code schreiben, Experimente auswerten und komplexe Software oder mathematische Algorithmen iterativ verbessern [@novikov2025alphaevolve] ([Vorlesung 12](/12-agentic-ai/)).

In [Vorlesung 02 (Grundlagen Data Science)](/02-grundlagen-data-science/) schalten wir bewußt einen Gang zurück an den Anfang jeder erfolgreichen ML-Pipeline: Bevor Algorithmen lernen dürfen, stehen Sie als Mensch im Mittelpunkt. Sie lernen den strukturierten Data-Science-Prozeß kennen, untersuchen echte Datensätze mit **Explorativer Datenanalyse (EDA)**, formulieren und verifizieren belastbare Hypothesen, entlarven irreführende Visualisierungen und bereiten rohe, fehlerhafte Daten sauber für spätere Modelle auf.

:::slides-only{minutes="3" subtitle="Ausblick & Vorschau auf Vorlesung 2"}
### Ausblick & Nächste Woche (Vorlesung 2)
<div class="ml-cols">
<div class="ml-card">
<strong>Über Vorlesungsniveau hinaus</strong>
<ul>
<li><strong>AI for Science:</strong> Proteinfaltung [@jumper2021alphafold], Wetterprognosen [@lam2023graphcast] und Materialforschung.</li>
<li><strong>Algorithmische Agenten:</strong> Systeme wie AlphaEvolve verbessern Code und Algorithmen iterativ selbst [@novikov2025alphaevolve] (VL 12).</li>
<li><strong>Verantwortung:</strong> Erklärbarkeit, Fairness und EU AI Act (VL 09).</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche: Grundlagen Data Science</strong>
<ul>
<li><strong>Workflow:</strong> Vom Fachproblem zu einer prüfbaren Datenfrage (Harvard CS109 &amp; Lean-Startup-Hypothesen).</li>
<li><strong>Explorative Datenanalyse (EDA):</strong> Verteilungen, Ausreißer und Muster selbst entdecken.</li>
<li><strong>Visualisierung &amp; Fallstricke:</strong> Gute Diagramme bauen und irreführende Grafiken entlarven.</li>
<li><strong>Praxis:</strong> Erstes echtes Notebook zur Datenbereinigung (optional vorab: <em>Anhang A: Python</em>).</li>
</ul>
</div>
</div>

> **Nächste Woche (Vorlesung 2):** Bevor die Maschine lernt, lernen *Sie*, Daten systematisch zu lesen, Hypothesen zu prüfen und Rohdaten aufzubereiten.
<!-- notes -->
Sauberen Abschlußbogen schlagen und konkret Lust auf Vorlesung 2 machen: nächste Woche arbeiten wir erstmals direkt mit realen Datensätzen, EDA, Hypothesentests und Visualisierungs-Fallstricken. Kurz auf Anhang A (Python-Einstieg) verweisen.
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & kritische Analyse*

Prüfen Sie Ihr Verständnis entlang der drei Schwierigkeitsstufen:

**Stufe 1 (Verständnis):**

1. Erklären Sie in zwei bis drei eigenen Sätzen, warum **Deep Blue (1997)** kein Beispiel für modernes Machine Learning war und was der grundlegende Unterschied zu **AlphaGo (2016)** ist.
2. Nennen Sie ein Problem aus Ihrem eigenen Studienfach, für das klassische Programmierregeln besser geeignet sind als Machine Learning, und ein zweites, bei dem ML im Vorteil ist.
3. Warum reicht ein genialer Algorithmus allein laut Domingos [@domingos2012] und Banko & Brill [@banko2001] oft nicht aus?

**Stufe 2 (Anwendung):**

4. Öffnen Sie das interaktive Marimo-Experiment (`01_regeln_vs_ml.py`) im Abschnitt *Kurze Einführung*. Wie hoch ist die beste Trefferquote, die Sie per Hand erreichen, und wie nahe kommt das gelernte Modell? Warum erreicht selbst das ML-Modell keine 100 %?
5. Führen Sie eine eigene *Back-of-the-Envelope*-Abschätzung für eine Audio-Streaming-App mit 50 Millionen täglichen Nutzenden durch, die im Schnitt 20 Songs à 4 MB pro Tag streamen. Wie viel Datenvolumen (in TB/Tag und GB/s) muß das CDN ausliefern?

**Stufe 3 (Vertiefung & kritische Analyse):**

6. Vergleichen Sie Metas *Expected Value Model* (Instagram) mit YouTubes Optimierung auf *Expected Watch Time* [@covington2016youtube; @meta2023instagram]: Welche unerwünschten Effekte entstehen, wenn eine Plattform ausschließlich Klicks maximiert, und welche neuen Risiken können selbst bei einer reinen Watch-Time-Optimierung auftreten? Schlagen Sie zwei konkrete Gegenmaßnahmen für die Reranking-Stufe vor.

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
1. **Deep Blue vs. AlphaGo:** Deep Blue bewertete Schachstellungen mit einer von Menschen programmierten Bewertungsfunktion und massiver Alpha-Beta-Baumsuche, lernte also nicht aus Daten. AlphaGo hingegen erlernte seine Spielstärke über tiefe neuronale Netze (*Policy-* und *Value-Network*), *Monte-Carlo Tree Search* und Bestärkendes Lernen (Reinforcement Learning) und entdeckte Strategien jenseits menschlicher Lehrmeinung [@silver2016alphago].
2. **Regeln vs. ML im eigenen Fach (Beispiele):** *Klassische Regeln* eignen sich für eindeutige Gesetze oder Berechnungen (z. B. gesetzliche Umsatzsteuer, statistische Notenschlüssel, feste Ein- und Ausschlußkriterien in Fragebögen). *ML* ist im Vorteil bei unscharfen, hochdimensionalen Signalen (z. B. Betrugserkennung in Zahlungsströmen, automatische Auswertung offener Freitextantworten oder medizinische Bildbefundung).
3. **Daten vs. Algorithmus:** Selbst ein ausgefeilter Algorithmus kann auf zu wenigen oder verrauschten Daten keine stabilen Muster komprimieren. Empirisch übertrifft ein deutlich größerer, sauberer Datensatz mit einfachem Verfahren oft ein komplexes Verfahren auf knappen Daten [@banko2001; @domingos2012].
4. **Marimo-Experiment:** Das gelernte Modell erreicht auf den 60 synthetischen Datenpunkten typischerweise rund 90–95 % Trefferquote. 100 % sind mit einer einzelnen geraden Trennlinie unmöglich, weil die Daten gezielt realistisches Rauschen enthalten (einzelne Studierende bestehen trotz wenig Schlaf oder fallen trotz vieler Lernstunden durch).
5. **Rechenweg Audio-Streaming:**
   $$50 \cdot 10^6 \times 20 \times 4\,\text{MB} = 4 \cdot 10^9\,\text{MB/Tag} = 4.000\,\text{TB/Tag} = 4\,\text{PB/Tag}$$
   Geteilt durch $86.400\,\text{s/Tag}$ ergibt das eine durchschnittliche Auslieferungsrate von rund **$46{,}3\,\text{GB/s}$** (in Spitzenzeiten deutlich mehr).
6. **Expected Value vs. Watch Time (Diskussionspunkte):** Reine Klick-Maximierung fördert Clickbait und irreführende Vorschaubilder. Reine Watch-Time-Maximierung dämpft zwar kurzen Clickbait, kann aber überlange, fesselnde oder stark polarisierende Inhalte (*Rabbit Holes*) übermäßig begünstigen. Mögliche Gegenmaßnahmen im Reranking: explizite Zufriedenheitsumfragen und „Weniger anzeigen“-Signale stark negativ gewichten, Themen- und Autorenvielfalt erzwingen sowie automatische Safety-/Integrity-Filter anwenden.
:::

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen
- **Für alle Fachrichtungen (Pflicht-Leseempfehlung):** *Domingos (2012)* [@domingos2012] faßt auf zehn gut lesbaren Seiten die wichtigsten praktischen Lehren des Machine Learning zusammen, die den gesamten Kurs begleiten; *Banko & Brill (2001)* [@banko2001] liefert dazu die klassische empirische Studie zum Effekt großer Trainingsdatenmengen, und *Schmidhuber (2009)* [@schmidhuber2009compression] vertieft die Leitidee von Lernen als Kompression.
- **Für System- und Praxisinteressierte:** *Xu (2020)* [@xu2020systemdesign] führt praxisnah in das schrittweise System-Design-Vorgehen ein; *Kleppmann (2017, Kapitel 1)* [@kleppmann2017] erklärt fundiert die technischen Grundlagen verläßlicher und skalierbarer Datensysteme, und *Vorotilov & Shugaepov (2023)* [@meta2023instagram] sowie *Covington et al. (2016)* [@covington2016youtube] zeigen echte ML-Produktionsarchitekturen aus erster Hand.
- **Für wissenschaftliche Meilensteine & Vertiefung:** *Knuth & Moore (1975)* [@knuth1975alphabeta] & *Campbell et al. (2002)* [@campbell2002deepblue] (Alpha-Beta-Suche & Deep Blue), *Coulom (2006)* [@coulom2006mcts] & *Kocsis & Szepesvári (2006)* [@kocsis2006uct] (MCTS / UCT), *Silver et al. (2016)* [@silver2016alphago] (AlphaGo), *Golkov, Cremers et al. (2016)* [@golkov2016protein] (frühe tiefe Netze für Proteinkontakte), *Jumper et al. (2021)* [@jumper2021alphafold] (AlphaFold), *Lam et al. (2023)* [@lam2023graphcast] (GraphCast), *Hoffmann et al. (2022)* [@hoffmann2022chinchilla] (Chinchilla), *Penedo et al. (2023)* [@penedo2023refinedweb] & *Almazrouei et al. (2023)* [@almazrouei2023falcon] (RefinedWeb / Falcon) sowie *Novikov et al. (2025)* [@novikov2025alphaevolve] (AlphaEvolve) sind Schlüsselpublikationen dieses Kapitels.

### Weitere Links

- [AlphaGo Dokumentation (YouTube, kostenlos in voller Länge)](https://www.youtube.com/watch?v=WXuK6gekU1Y): Eindrucksvoller Einblick in den historischen Wettkampf gegen Lee Sedol und „Move 37“.
- [Google DeepMind: AlphaFold](https://deepmind.google/technologies/alphafold/): Überblick und frei zugängliche Proteinstruktur-Datenbank.
- [Stanford HAI: AI Index Report](https://aiindex.stanford.edu/): Jährlicher, datengestützter Überblick über Forschung, Rechenleistung, Wirtschaft und Gesellschaft.
- [Anhang A: Python, Notebooks & Marimo](/anhang-a-python-marimo/): Kompakter Einstieg ohne Programmier-Vorkenntnisse.
- [Anhang D: Projektarbeit & Semesterprojekt](/anhang-d-projektarbeit/): Leitfaden und Ideen für Ihr eigenes ML-Projekt im Semester.
