---
id: "03"
order: 3
act: 1
title: "Unüberwachtes Lernen"
subtitle: "Muster, Anomalien & Embeddings"
leitfrage: "Wie entdeckt erstmals die Maschine selbständig Muster, Anomalien, Gruppen und Ähnlichkeiten, ohne daß ihr jemand die richtige Antwort vorgibt?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

In **Vorlesung 2** lag die gesamte Detektivarbeit noch beim Menschen: Sie haben Rohdaten bereinigt, Kennzahlen geprüft, Diagramme entworfen und Hypothesen von Hand formuliert sowie getestet. Sobald ein Datensatz jedoch nicht mehr fünfzehn Spalten und einige tausend Zeilen umfaßt, sondern hundert Millionen Musikstücke, Millionen täglicher Kreditkartenzahlungen oder tausende hochauflösende Sensormerkmale, stößt die rein manuelle Suche an eine harte Grenze. Niemand kann hundert Millionen Lieder anhören und von Hand in Stimmungen sortieren, und keine Bank kann vorab jede erdenkliche neue Betrugsmasche als beschriftetes Trainingsbeispiel bereithalten.

Genau an dieser Schwelle beginnt das **unüberwachte Lernen (*Unsupervised Learning*)**. Zum ersten Mal in diesem Kurs übernimmt der **Algorithmus selbständig** die Suche nach verborgenen Strukturen in den Daten, und zwar **ohne vorgegebene Zielwerte (*Labels* $y$)**. Sie übergeben dem Verfahren lediglich die beobachteten Merkmale $X$ und stellen ihm eine strukturelle Frage: *Welche Beobachtungen ähneln einander so stark, daß sie eine Gruppe bilden? Welche einzelnen Datenpunkte fallen völlig aus dem Rahmen? Und wie lassen sich komplexe Objekte wie Lieder, Warenkörbe oder Texte als Punkte im Raum darstellen, so daß rechnerische Nähe inhaltlicher Ähnlichkeit entspricht?*

Im Alltag begegnen Ihnen unüberwachte Verfahren beinahe stündlich:
- **Musik- und Medienempfehlungen:** Wenn Spotify Ihnen montags in *Discover Weekly* Lieder vorschlägt, die genau zu Ihrer Lern- oder Laufstimmung passen, obwohl kein Redakteur diese Titel je gemeinsam verschlagwortet hat, stecken dahinter **Embeddings** und **Clusterverfahren** auf Millionen öffentlicher Playlists [@chen2018spotify], [@barkan2016item2vec].
- **Betrugs- und Störungserkennung:** Wenn Ihre Bank eine ungewöhnliche Abbuchung um 3:14 Uhr nachts aus einem fremden Land sofort blockiert, hat häufig eine **Anomalieerkennung** angeschlagen, die Abweichungen vom normalen Zahlungsmuster erkennt, ohne genau diesen Betrugsfall je zuvor gesehen zu haben [@liu2008isolation].
- **Foto-Mediatheken auf dem Smartphone:** Ihre Galerie gruppiert tausende Bilder automatisch nach denselben Gesichtern oder Orten, noch bevor Sie irgendeinen Namen eingetippt haben. Der Algorithmus findet die Gruppen; erst den Namen (*„Oma"*, *„Urlaub Lissabon"*) vergeben Sie als Mensch.
- **Online-Handel und Warenkörbe:** Hinweise wie *„Kunden, die diesen Artikel kauften, kauften auch …"* entspringen historisch dem unüberwachten Lernen von **Assoziationsregeln** auf Millionen Kassenzetteln [@agrawal1993association].
- **Automatische Werbe- und Verhaltensprofile im Web:** Dieselbe Gruppierungslogik wird im Hintergrund der Werbeindustrie genutzt, um Internetnutzer anhand ihres Surf- und Kaufverhaltens ohne ihr Wissen in feingliedrige Zielgruppen einzusortieren [@keegan2023xandr].

:::slides-only{minutes="3" subtitle="Motivation & Alltagsrelevanz"}
### Vom Menschen zur Maschine: Wo unüberwachtes Lernen Ihren Alltag prägt
- **Brücke aus VL 02:** Dort suchte der *Mensch* von Hand nach Mustern; ab heute sucht der **Algorithmus selbständig** ohne vorgegebene Zielwerte (*Labels* $y$).
- **Wo Ihnen unüberwachte Verfahren täglich begegnen:**
  - **Spotify & Streaming:** Gruppiert > 100 Mio. Songs nach Hörstimmungen statt starren Genres [@chen2018spotify].
  - **Banken & IT-Sicherheit:** Blockiert ungewöhnliche Buchungen oder Angriffe als *Anomalien* [@liu2008isolation].
  - **Smartphone-Fotos:** Sortiert Gesichter in Gruppen, noch bevor Sie einen Namen vergeben.
  - **E-Commerce & Ad-Tech:** Findet Warenkörbe [@agrawal1993association] und bildet automatische Nutzersegmente [@keegan2023xandr].

> **Kernidee:** Unüberwachtes Lernen komprimiert unbeschriftete Rohdaten $X$ in Gruppen, Ausreißer und Nachbarschaften; die Deutung bleibt beim Menschen.
<!-- notes -->
Den Übergang von Vorlesung 2 zu Vorlesung 3 klar markieren: In VL 2 haben wir als Menschen Plots gelesen; heute übergeben wir dem Computer erstmals Rohdaten ohne richtige Antwort (kein y) und lassen ihn Struktur entdecken. Das Smartphone-Foto-Beispiel macht sofort greifbar, was „ohne Label" heißt: Die App erkennt, daß 80 Fotos dasselbe Gesicht zeigen, weiß aber nicht, wie die Person heißt.
:::

### Gesellschaftlicher Realitätscheck: Der Xandr-Datensatz und Ihre Privatsphäre

Wie mächtig und zugleich heikel automatische Segmentierung im Alltag wirkt, zeigte im Juni 2023 eine vielbeachtete Untersuchung der Datenjournalisten **Jon Keegan und Joel Eastwood** bei *The Markup* [@keegan2023xandr]. Sie werteten eine öffentlich zugängliche interne Segment-Tabelle der zur Microsoft-Gruppe gehörenden Werbeplattform **Xandr** aus und stießen auf über **650.000 Zielgruppen-Kategorien**, mit denen Datenhändler und Werbetreibende Menschen anhand ihres Such-, Surf- und Einkaufsverhaltens etikettieren. Neben harmlosen Kaufinteressen wie Automarken oder Browser-Vorlieben fanden sich darunter hochsensible Segmente wie *„Heavy Purchasers of Pregnancy Tests"* (Häufigkäufer von Schwangerschaftstests), Hinweise auf Depressionen, chronische Krankheiten, ethnische Zugehörigkeit oder finanzielle Notlagen.

Technisch müssen solche Segmente nicht aus einem einzigen K-Means-Lauf stammen; in der Ad-Tech-Praxis fließen regelbasierte Schwellenwerte von Datenhändlern, statistische Ähnlichkeitsmodelle (*Lookalike Audiences*) und Verhaltenscluster zusammen. Entscheidend ist das zugrundeliegende Prinzip: Wer genug scheinbar beiläufige Verhaltensspuren $X$ sammelt, kann Menschen automatisiert in intime Gruppen einsortieren, ohne daß eine Person jemals ein Formular ausgefüllt oder einer solchen Kategorisierung bewußt zugestimmt hat. Bereits im Dezember 2009 brachte der damalige Google-Vorstandschef **Eric Schmidt** in der CNBC-Dokumentation *Inside the Mind of Google* auf eine Frage zur Suchmaschinen-Privatsphäre eine Haltung auf den Punkt, die bis heute heftige Kritik von Datenschützern auslöst: *„If you have something that you don't want anyone to know, maybe you shouldn't be doing it in the first place."* [@schmidt2009privacy]. Bürgerrechtsorganisationen wie die *Electronic Frontier Foundation (EFF)* hielten dem entgegen, daß Privatsphäre kein Versteck für Fehlverhalten ist, sondern ein Grundrecht zum Schutz vor asymmetrischer Macht und ungewollter Profilbildung, ein Thema, das wir in **Vorlesung 9 (Bias, Fairness & KI-Regulierung)** systematisch vertiefen.

:::slides-and-book{minutes="3" subtitle="Gesellschaft & Datenschutz"}
#### Automatische Zielgruppen-Segmentierung im Web: Der Xandr-Fall (2023)
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-xandr-segmente.png" alt="Auszug aus der geleakten Xandr-Segmentliste mit Spalten Data Provider Name, Segment ID und detaillierten Zielgruppen-Bezeichnungen von Nielsen Marketing Cloud" style="background:#ffffff;padding:6px;" />
<span><strong>Quelle:</strong> J. Keegan &amp; J. Eastwood, <em>The Markup</em> (08.06.2023): Auswertung von 650.000 Werbesegmenten des Microsoft-Werbenetzwerks Xandr [@keegan2023xandr].</span>
</div>
<div class="ml-card">
<strong>Warum Sie das kennen sollten:</strong>
<ul>
<li><strong>650.000 Segmente:</strong> Surf-, Such- und Kaufspuren ordnen Nutzer Profilen von Automarken bis zu Schwangerschaftstests oder Depressionsneigung zu [@keegan2023xandr].</li>
<li><strong>Historischer Kontrast:</strong> Eric Schmidt (CNBC, 2009): <em>„If you have something that you don't want anyone to know, maybe you shouldn't be doing it in the first place.“</em> [@schmidt2009privacy]</li>
<li><strong>Gegenposition:</strong> Privatsphäre schützt vor ungewollter Inferenz sensibler Merkmale (Vertiefung in VL 09).</li>
</ul>
</div>
</div>

> **Merksatz:** Dieselbe Mathematik, die Musikempfehlungen personalisiert, kann aus harmlosen Alltagsspuren hochsensible Eigenschaften ableiten.
<!-- notes -->
Links den echten Auszug der Xandr-Tabelle zeigen (Spalte Segment Name). Klar und präzise einordnen: Im Ad-Tech-Markt entstehen diese 650.000 Segmente aus einer Mischung aus Datenhändler-Regeln, Lookalike-Embeddings und Verhaltens-Clustering. Das verifizierte Zitat von Eric Schmidt (CNBC 2009) zeigt, wie leichtfertig Tech-Konzerne Privatsphäre lange abgetan haben.
:::

Nach diesem dritten Kapitel können Sie:
1. **Unüberwachtes Lernen** klar von überwachtem Lernen und Reinforcement Learning abgrenzen sowie seine vier Hauptaufgaben benennen.
2. Rechnerisch und visuell begründen, warum **Merkmalsskalierung (Standardisierung)** vor fast jedem Distanzverfahren zwingend erforderlich ist.
3. Den **K-Means-Algorithmus** Schritt für Schritt erklären, mit **Ellbogen-Methode** und **Silhouetten-Koeffizient** bewerten und seine geometrischen Grenzen gegen **DBSCAN** abwägen.
4. Ausreißer mit **Isolation Forest** aufspüren, die Rolle des Parameters `contamination` kritisch hinterfragen und **Dimensionsreduktion (PCA, t-SNE, UMAP)** sowie **Embeddings** sachgerecht interpretieren.
5. **Assoziationsregeln** über *Support*, *Confidence* und *Lift* auswerten sowie die vierstufige **Spotify-Empfehlungspipeline** als skalierbares Gesamtsystem nachvollziehen.

---

## Kurze Einführung

*Stufe 1: Einstieg*

### Wo steht unüberwachtes Lernen in der Landkarte des Machine Learning?

In **Vorlesung 1** haben Sie die Kernthese dieses Kurses kennengelernt: *Machine Learning komprimiert Daten so, daß echte Struktur erhalten bleibt und Zufallsrauschen verworfen wird* [@schmidhuber2009compression], [@domingos2012]. Innerhalb des maschinellen Lernens unterscheiden Lehrbücher wie *An Introduction to Statistical Learning (ISLP)* [@james2023islp] drei große Lernparadigmen danach, welches Rückmeldungssignal dem Algorithmus während des Trainings zur Verfügung steht:

1. **Unüberwachtes Lernen (*Unsupervised Learning*, Fokus dieser Woche):** Der Datensatz besteht ausschließlich aus Eingabemerkmalen $X = \{x_1, x_2, \dots, x_n\}$. Es existiert **keine** Spalte $y$ mit der „richtigen Lösung" und keine Belohnung. Das Modell sucht eigenständig nach Kompression durch Gruppen, Dichte, Nachbarschaften oder gemeinsame Häufigkeiten.
2. **Überwachtes Lernen (*Supervised Learning*, Vorlesungen 4 bis 9):** Zu jedem Beispiel $x_i$ ist ein bekannter Zielwert $y_i$ gegeben, etwa ein tatsächlicher Verkaufspreis oder die ärztlich bestätigte Diagnose *krank / gesund*. Der Algorithmus lernt eine Vorhersagefunktion $f(X) \approx y$.
3. **Bestärkendes Lernen (*Reinforcement Learning*, Vorlesung 13):** Ein Agent trifft fortlaufend Entscheidungen in einer Umgebung (z. B. beim Go-Spiel oder beim Nachtraining großer Sprachmodelle) und optimiert seine Strategie anhand zeitverzögerter Belohnungen (*Rewards*).

Innerhalb des unüberwachten Lernens begegnen Ihnen in Wissenschaft und Unternehmenspraxis vier eng verwandte Grundaufgaben, die das folgende Schaubild zusammenfaßt:

:::slides-and-book{minutes="3" subtitle="Einordnung & Überblick"}
#### Die drei ML-Paradigmen & die vier Aufgaben des unüberwachten Lernens

![Übersicht der drei Lernparadigmen im Machine Learning oben mit Hervorhebung des unüberwachten Lernens ohne Zielwerte y sowie darunter die vier Kernaufgaben A Clustering, B Anomalieerkennung, C Projektion und Embeddings sowie D Assoziationsregeln](/diagrams/03-unsupervised-ueberblick.drawio.svg)

*Abbildung 1: Einordnung des unüberwachten Lernens (oben links) und seine vier praktischen Grundfragen in Vorlesung 03.*

> **Das Wichtigste in Kürze:** Ohne Zielvariable $y$ kann ein Algorithmus nichts „beweisen"; er strukturiert und komprimiert Daten über ein mathematisches Maß für **Ähnlichkeit**.
<!-- notes -->
Oben kurz die drei Paradigmen aus VL 01 in Erinnerung rufen (heute nur X, kein y; ab nächster Woche in Akt II kommt y dazu; in VL 13 der Reward). Unten die vier Säulen der heutigen Vorlesung ankündigen: Gruppen (Clustering), Ausreißer (Anomalieerkennung), kompakte Koordinaten (Dimensionsreduktion & Embeddings) und gemeinsame Warenkörbe (Assoziationsregeln).
:::

### Das Grundprinzip: Ähnlichkeit als geometrischer Abstand

Wie soll ein Computer ohne menschliches Vorwissen entscheiden, ob zwei Kreditanträge, zwei Supermarktkunden oder zwei Lieder „ähnlich" sind? Die verblüffend einfache Grundidee fast aller Verfahren lautet: **Wir fassen jede Zeile einer Datentabelle als Punkt in einem geometrischen Raum auf und messen den Abstand zwischen den Punkten.**

Haben Sie für jeden Kreditantrag zwei numerische Merkmale gemessen, etwa das monatliche Einkommen $x_{i,1}$ und die beantragte Kreditsumme $x_{i,2}$, dann besitzt jeder Antrag exakte Koordinaten $(x_{i,1}, x_{i,2})$ auf einer zweidimensionalen Ebene. Kommt ein drittes Merkmal wie das Alter hinzu, liegen die Punkte in einem dreidimensionalen Raum; bei 128 Merkmalen in einem 128-dimensionalen Raum. Auch wenn wir uns mehr als drei Dimensionen bildlich nicht mehr vorstellen können, bleibt die Abstandsrechnung unverändert der Satz des Pythagoras. Der **euklidische Abstand (*Euclidean Distance*)** zweier Datenpunkte $x_i$ und $x_l$ über $p$ Merkmale lautet:

$$d(x_i, x_l) = \sqrt{\sum_{j=1}^{p} (x_{i,j} - x_{l,j})^2}$$

Kleiner Abstand bedeutet rechnerisch „hohe Ähnlichkeit", großer Abstand bedeutet „geringe Ähnlichkeit". Genau in dieser scheinbar harmlosen Summenformel lauert jedoch die folgenreichste Fehlerquelle des gesamten unüberwachten Lernens: **Die Formel kennt keine Maßeinheiten.** Sie quadriert und addiert nackte Zahlen. Was passiert, wenn eine Spalte in Euro bis `80.000` gemessen wird und die zweite Spalte in Tausend Euro (oder Lebensjahren) nur von `10` bis `300` reicht? Genau das prüfen wir im ersten Schritt der Detaillierung an echten Daten.

:::slides-only{minutes="3" subtitle="Grundprinzip"}
### Ähnlichkeit heißt Abstand im Merkmalsraum
- **Jede Tabellenzeile wird ein Punkt:** Mit $p$ numerischen Merkmalen liegt jede Beobachtung $x_i = (x_{i,1}, \dots, x_{i,p})$ als Koordinate im $p$-dimensionalen Raum.
- **Standardmaß (Euklidischer Abstand):** Verallgemeinerter Satz des Pythagoras über alle $p$ Merkmale:
  $$d(x_i, x_l) = \sqrt{(x_{i,1} - x_{l,1})^2 + \dots + (x_{i,p} - x_{l,p})^2}$$
- **Kleiner Abstand** $\rightarrow$ hohe rechnerische Ähnlichkeit; **großer Abstand** $\rightarrow$ unähnlich.
- **Versteckte Gefahr:** Die Summenformel addiert nackte Zahlen ohne Rücksicht auf deren Maßeinheit!

> **Leitfrage für den nächsten Schritt:** Was passiert mit dem Abstand, wenn Merkmal 1 in Tausenden (Einkommen) und Merkmal 2 in Hunderten (Kreditsumme in Tsd.) gemessen wird?
<!-- notes -->
Anschaulich zeigen: Für den Menschen ist „2.000 Euro Einkommensunterschied" und „150.000 Euro Kreditunterschied (als 150 in der Spalte gespeichert)" sofort unterscheidbar. Für Pythagoras ist 2.000 quadriert gleich 4.000.000, während 150 quadriert nur 22.500 ergibt!
:::

---

## Detaillierung

*Stufe 2: Anwendung & Methodik (mit optionalen Stufe-3-Vertiefungen)*

### Pflichtschritt vor Distanzverfahren: Merkmalsskalierung (Standardisierung)

Rechnen wir die Folgen unterschiedlicher Einheiten direkt am Einstiegsdatensatz `Loan_Data` nach. Der Datensatz umfaßt **614 reale Kreditanträge**; nach dem Herausfiltern von 31 extremen Ausreißern (dazu gleich mehr im Abschnitt *Anomalieerkennung*) verbleiben **583 reguläre Anträge** mit zwei Merkmalen: dem monatlichen Einkommen `ApplicantIncome` (Wertebereich ca. `150` bis `17.263`) und der beantragten Kreditsumme `LoanAmount` (gespeichert in Tausend, also ca. `9` bis `330`).

Nehmen wir zwei konkrete Antragsteller, die sich beim Monatseinkommen um moderat wirkende `2.000` Einheiten unterscheiden, bei der Kreditsumme dagegen um massive `100` Tausend:

$$d^2_{\text{roh}} = \underbrace{2.000^2}_{4.000.000} + \underbrace{100^2}_{10.000} = 4.010.000$$

Über **99,7 %** dieses quadrierten Abstands stammen allein aus der Einkommensspalte! Zieht man zufällige Paare aus allen 583 Kreditanträgen, liegt der mittlere Anteil des Einkommens am quadrierten Gesamtabstand sogar bei **99,94 %**. Ein Distanzalgorithmus auf den Rohdaten ist auf dem zweiten Auge faktisch blind: Er ignoriert die Kreditsumme fast vollständig und zerschneidet das Streudiagramm in schlichte **senkrechte Einkommensstreifen**. Würden Sie die Kreditsumme umgekehrt statt in Tausend Euro in einzelnen Cent notieren, würde plötzlich die Kreditsumme zu 99,99 % dominieren, obwohl sich am realen Sachverhalt kein einziger Euro geändert hat.

Um beide Merkmale gleichberechtigt zu machen, bringt die **Standardisierung (*z-Score-Skalierung*, in scikit-learn `StandardScaler`)** jede numerische Spalte $j$ vorab auf denselben Maßstab mit Mittelwert $0$ und Standardabweichung $1$:

$$z_{i,j} = \frac{x_{i,j} - \bar{x}_j}{s_j}$$

Hier bezeichnet $\bar{x}_j$ den Mittelwert und $s_j$ die Standardabweichung von Merkmal $j$. Ein Wert von $z_{i,j} = +1{,}5$ bedeutet nun unabhängig von der ursprünglichen Einheit: *„Dieser Antrag liegt anderthalb Standardabweichungen über dem Durchschnitt."* Nach der Standardisierung trägt das Einkommen im Median **41,9 %** und die Kreditsumme **58,1 %** zum Abstand bei. Wie drastisch sich das auf ein Clustering mit $k = 3$ Gruppen auswirkt, zeigt der direkte Vorher-Nachher-Vergleich auf denselben 583 Kreditanträgen:

:::slides-and-book{minutes="4" subtitle="Pflichtschritt Datenvorbereitung"}
#### Warum Sie vor jedem Distanzverfahren skalieren müssen

![Zweigeteilter Vergleich auf 583 realen Kreditanträgen mit k=3 Clustern: Links ohne Skalierung dominiert das Einkommen zu 99,9 Prozent und teilt die Punkte entlang senkrechter gestrichelter Linien; rechts mit z-Score-Skalierung zählen beide Merkmale und 160 weiß umrandete Anträge bzw. 27,4 Prozent wechseln ihr Cluster](/figures/03-skalierung-vergleich.png)

*Abbildung 2: Einfluß der z-Score-Standardisierung auf K-Means ($k = 3$, `Loan_Data`, $n = 583$). Rechts wechseln **160 Anträge (27,4 %, weiß umrandet)** ihre Gruppenzugehörigkeit.*

> **Praxisregel:** Vor jedem distanzbasierten Verfahren (K-Means, DBSCAN, k-NN, PCA) müssen Merkmale mit unterschiedlichen Einheiten skaliert werden; extreme Ausreißer bereinigt man *vorher*, weil sie $\bar{x}_j$ und $s_j$ verzerren!
<!-- notes -->
Links auf die zwei gestrichelten senkrechten Linien zeigen: Ohne Skalierung zieht K-Means einfach vertikale Schnitte bei ca. 4.500 und 8.800 Einkommen; ob jemand 30 Tsd. oder 320 Tsd. Kredit beantragt, ist dem Algorithmus egal! Rechts nach StandardScaler: Beide Achsen formen echte 2D-Gruppen (niedriges Einkommen/kleiner Kredit, mittleres Einkommen/hoher Kredit, hohes Einkommen), und mehr als jeder vierte Antrag (160 von 583 = 27,4 %, weiße Ringe) landet in einer anderen Gruppe!
:::

*(Hinweis zu Datenqualität und Imputation: Im Rohdatensatz `Loan_Data` fehlen bei 22 der 614 Zeilen Angaben in `LoanAmount`. Wie im ursprünglichen Übungs-Notebook wurden diese Lücken zur Veranschaulichung durch den robusten Spalten-Median `128,0` Tsd. ersetzt. In einem produktiven Kreditprozeß würden Sie vorab prüfen, **warum** die Werte fehlen, und niemals blind über Trainings- und Testdaten hinweg imputieren; diesen Fallstrick namens **Data Leakage** behandeln wir ausführlich in **Vorlesung 6**.)*

### Clusteranalyse mit K-Means

Die **Clusteranalyse (*Clustering*)** verfolgt ein klares Ziel: Eine unbeschriftete Punktwolke soll so in Gruppen eingeteilt werden, daß sich Objekte *innerhalb* derselben Gruppe möglichst stark ähneln, während sich verschiedene Gruppen möglichst deutlich voneinander unterscheiden [@james2023islp]. Das weltweit meistgenutzte Standardverfahren dafür ist **K-Means**, dessen algorithmische Grundform 1957 von **Stuart P. Lloyd** in den Bell Labs entwickelt (1982 im Journal publiziert [@lloyd1982kmeans]) und 1967 unabhängig von **James MacQueen** unter dem Namen *k-means* geprägt wurde [@macqueen1967kmeans].

Sie geben dem Verfahren vorab genau eine Zahl vor: die gewünschte Anzahl an Gruppen $k$ (etwa $k = 3$). Danach arbeitet K-Means in einer verblüffend schlichten Wechsel-Schleife aus zwei Schritten:

1. **Initialisierung:** Wähle $k$ Startpunkte im Raum als vorläufige **Clusterzentren (*Centroids*)** $\mu_1, \dots, \mu_k$ (klassisch zufällig, heute meist über das intelligentere `k-means++`-Verfahren [@arthur2007kmeanspp]).
2. **Zuordnungsschritt (*Assignment*):** Berechne für jeden Datenpunkt $x_i$ den euklidischen Abstand zu allen $k$ Zentren und ordne ihn demjenigen Zentrum zu, das ihm am nächsten liegt.
3. **Aktualisierungsschritt (*Update*):** Berechne für jede der $k$ Gruppen den neuen Schwerpunkt $\mu_j$ als arithmetisches Mittel (Durchschnitt aller Koordinaten) sämtlicher Punkte, die dieser Gruppe gerade zugeordnet wurden.
4. **Wiederholung bis zur Konvergenz:** Da sich die Zentren verschoben haben, können nun einige Grenzpunkte einem anderen Zentrum näher liegen. Wiederhole die Schritte 2 und 3 so lange, bis kein einziger Punkt mehr seine Gruppe wechselt.

![Vier Phasen einer K-Means-Iteration auf drei Punktwolken von links nach rechts: 1 Start mit 3 zufälligen weißen Kreuzen als Zentren, 2 Zuordnen jedes Punkts zum nächsten Zentrum, 3 Verschieben der Zentren in den Schwerpunkt ihrer Gruppe, 4 stabiler Endzustand nach Konvergenz](/figures/03-kmeans-schritte.png)

*Abbildung 3: Die vier Phasen von K-Means im Standbild: Nach wenigen Wechseln zwischen Zuordnen (2) und Schwerpunkt-Update (3) pendeln sich die Zentren stabil ein (4).*

:::slides-and-book{minutes="3" subtitle="Clustering · K-Means"}
#### Der K-Means-Algorithmus in vier iterativen Schritten
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-kmeans.gif" alt="Animation des K-Means-Algorithmus: Zufällige Startzentren wandern schrittweise durch abwechselnde Punktzuordnung und Mittelwertbildung in die Schwerpunkte der Cluster" style="max-height:265px;object-fit:contain;" />
<span><strong>Quelle:</strong> Interaktive K-Means-Visualisierung nach Andrey Shabalin (<code>shabal.in/visuals/kmeans</code>); Algorithmus nach Lloyd (1982) [@lloyd1982kmeans] &amp; MacQueen (1967) [@macqueen1967kmeans].</span>
</div>
<div class="ml-card">
<strong>Ablauf für vorgegebene Clusterzahl <em>k</em>:</strong>
<ol style="list-style:decimal;padding-left:1.25rem;margin-top:0.35rem;">
<li><strong>Start:</strong> Wähle <em>k</em> Startpunkte als vorläufige Clusterzentren (<em>Centroids</em>).</li>
<li><strong>Zuordnen:</strong> Weise jeden Punkt <em>x<sub>i</sub></em> dem Zentrum mit dem kleinsten Abstand zu.</li>
<li><strong>Zentren aktualisieren:</strong> Verschiebe jedes Zentrum in das arithmetische Mittel seiner Punkte.</li>
<li><strong>Wiederholen:</strong> Schritte 2 &amp; 3 iterieren, bis sich keine Zuordnung mehr ändert.</li>
</ol>
</div>
</div>

> **Wichtige Eigenschaft:** Da jedes Zentrum ein Mittelwert (*Mean*) ist, reagiert K-Means genau wie der Mittelwert aus Vorlesung 2 empfindlich auf extreme Ausreißer und unterschiedliche Maßstäbe.
<!-- notes -->
Die Animation links einmal durchlaufen lassen und parallel die 4 Schritte rechts mitsprechen. Den Namen „K-Means" wörtlich übersetzen: „k Mittelwerte"! Damit verstehen Studierende sofort aus Vorlesung 02 (Mean vs. Median), warum Ausreißer die Zentren zu sich herüberziehen.
:::

In Python (`scikit-learn`) umfaßt die gesamte Pipeline aus Standardisierung und K-Means nur wenige Zeilen:

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clean[["ApplicantIncome", "LoanAmount"]])

kmeans = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)
centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)
```

Der Aufruf `scaler.inverse_transform(...)` am Ende ist ein nützlicher Praxiskniff: Gerechnet wird im fair standardisierten z-Score-Raum, doch für Berichte an Fachabteilungen rechnen Sie die gefundenen Schwerpunkte wieder in vertraute Euro- und Kreditbeträge zurück.

### Interaktives Experiment: K-Means, Skalierung & Isolation Forest

Erproben Sie das Zusammenspiel aus Skalierung, Clusterzahl $k$, Zufallsstart und Anomalieerkennung nun selbst an den **614 realen Kreditanträgen**: Im ersten Reiter steuern Sie K-Means Einzelschritt für Einzelschritt (*Zuordnen $\rightarrow$ Zentren verschieben*) und schalten die Standardisierung live an und aus. Achten Sie dabei auf die Kennzahl *„Einkommen im Abstand"* (fast **100 %** ohne Skalierung gegenüber rund **42 %** mit Skalierung) sowie auf die Live-Ellbogenkurve darunter. Im zweiten Reiter verändern Sie den erwarteten Ausreißer-Anteil im **Isolation Forest** und ziehen neue Zufallswälder.

:::marimo{title="K-Means, Skalierung & Isolation Forest interaktiv" source="/notebooks/marimo/03_clustering_skalierung.py" description="Tab 1: Steuern Sie K-Means Schritt für Schritt auf 583 realen Kreditanträgen und schalten Sie die Skalierung um. Tab 2: Isolieren Sie Ausreißer per Isolation Forest."}
:::

:::slides-only{minutes="4" subtitle="Live-Experiment"}
### Live-Demo: K-Means, Skalierung & Isolation Forest erleben
<iframe src="/marimo/03_clustering_skalierung/index.html?embed=slide" title="Live-Demo K-Means Skalierung und Isolation Forest auf realen Kreditdaten" class="ml-demo-iframe"></iframe>

> **Beobachtung:** Ohne Skalierung liegt der Einkommens-Anteil am Abstand bei 99,9 % (senkrechte Streifen); ein Klick auf *Merkmale skalieren* formt sofort zweidimensionale Gruppen!
<!-- notes -->
Im Hörsaal zuerst unskaliert „Nächster Schritt" (2–3 mal) und „Bis zum Ende" klicken → senkrechte Streifen zeigen. Dann das Häkchen „Merkmale skalieren (Standardisierung)" setzen und erneut „Bis zum Ende" klicken → Einkommensanteil fällt von 99,9 % auf 41,9 %. Kurz auf Tab 2 („Anomalien") umschalten und den Regler von 2 % auf 10 % bewegen, um zu zeigen, daß der Anteil unsere Annahme ist!
:::

### Wie viele Cluster $k$ sind sinnvoll? Ellbogen-Methode & Silhouette

Weil im unüberwachten Lernen keine wahren Gruppenetiketten $y$ existieren, gibt es auf die Frage *„Was ist das richtige $k$?"* oft keine einzige mathematisch zwingende Antwort. Wählen Sie $k = 1$, landet alles in einem Topf und Sie haben nichts gelernt. Wählen Sie $k = 583$ (so viele Cluster wie Datenpunkte), sitzt jeder Antrag allein in seinem eigenen Cluster: Der Abstand zum eigenen Zentrum ist null, aber genau wie beim Auswendiglernen haben Sie **keinerlei Kompression oder Verallgemeinerung** erreicht. Zwischen diesen beiden Extremen helfen zwei komplementäre Diagnosewerkzeuge:

1. **Die Ellbogen-Methode (*Elbow Method*, nach Robert L. Thorndike, 1953 [@thorndike1953elbow]):** Für jedes $k = 2, 3, \dots, 9$ trainieren wir K-Means und notieren die **Summe der quadrierten Abstände (*Within-Cluster Sum of Squares*, kurz SSE oder in scikit-learn `inertia_`)** aller Punkte zu ihrem jeweils eigenen Clusterzentrum *(Achtung: SSE ist eine Summe quadrierter euklidischer Abstände, nicht etwa eine „durchschnittliche Standardabweichung"!)*. Mit wachsendem $k$ sinkt die SSE zwangsläufig immer weiter. Wir suchen im Liniendiagramm den Knick („Ellbogen"), ab dem ein weiteres Cluster die SSE nur noch geringfügig senkt.
2. **Der Silhouetten-Koeffizient (*Silhouette Score*, nach Peter J. Rousseeuw, 1987 [@rousseeuw1987silhouettes]):** Die SSE mißt nur, wie *kompakt* die Gruppen nach innen sind, nicht aber, wie klar sie nach *außen* von Nachbargruppen getrennt sind. Die Silhouette vergleicht für jeden Punkt seinen mittleren Abstand zur eigenen Gruppe mit dem mittleren Abstand zur nächstgelegenen fremden Gruppe und normiert das Verhältnis auf das Intervall $[-1, +1]$. Werte nahe $+1$ stehen für dicht gepackte, klar getrennte Cluster; Werte um $0$ deuten auf überlappende Grenzbereiche hin; negative Werte zeigen Punkte, die im falschen Cluster gelandet sind.

:::slides-and-book{minutes="3" subtitle="Cluster-Güte ohne Labels"}
#### Die richtige Clusterzahl finden: Ellbogen-Methode & Silhouette

![Zwei Liniendiagramme nebeneinander auf den skalierten Kreditanträgen für k=2 bis 9: Links fällt die SSE-Kurve von 581,5 bei k=2 über 429,3 bei k=3 und 340,7 bei k=4 immer flacher ab ohne scharfen Knick; rechts erreicht die mittlere Silhouette ihr Maximum 0,57 bei k=2 und pendelt für k=3 bis 9 um 0,34 bis 0,37](/figures/03-elbow-silhouette.png)

*Abbildung 4: Ellbogen-Kurve der SSE [@thorndike1953elbow] (links) und mittlere Silhouette [@rousseeuw1987silhouettes] (rechts) auf den standardisierten Kreditdaten.*

> **Ehrliche Praxislehre:** Auf echten Geschäftsdaten zeigt die Ellbogen-Kurve selten einen lehrbuchhaften 90-Grad-Knick. SSE und Silhouette grenzen sinnvolle Kandidaten ein (hier $k = 2$ bis $4$); die endgültige Wahl richtet sich nach der **fachlichen Handlungsfähigkeit**!
<!-- notes -->
Ganz bewußt dieses ehrliche Bild aus den echten Kreditdaten besprechen: In Lehrbüchern mit künstlichen Punktwolken gibt es immer einen scharfen Knick. In echten Einkommens- und Kundendaten gehen Menschen fließend ineinander über! Die Silhouette rechts favorisiert k=2 (grob: normale vs. sehr hohe Anträge), während ein Produktteam für Kreditpakete oft k=3 oder k=4 wählt, weil zwei Segmente operativ zu grob sind.
:::

:::vertiefung{title="Vertiefung 1: K-Means als Optimierungsproblem, Silhouetten-Formel & k-means++"}
Mathematisch minimiert K-Means die **Within-Cluster Sum of Squares (WCSS / SSE)** über eine Zerlegung der $n$ Punkte in $k$ disjunkte Mengen $C_1, \dots, C_k$ mit Zentren $\mu_1, \dots, \mu_k \in \mathbb{R}^p$:

$$J(C_1, \dots, C_k, \mu_1, \dots, \mu_k) = \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert_2^2$$

Das exakte globale Minimieren von $J$ ist für allgemeines $k$ und $p$ **NP-schwer**. Lloyds Algorithmus [@lloyd1982kmeans] löst das Problem als *alternierende Minimierung*:
- Hält man die Zentren $\mu_j$ fest, minimiert die Zuordnung jedes Punkts $x_i$ zum nächstgelegenen Zentrum $\arg\min_j \lVert x_i - \mu_j \rVert_2^2$ jeden einzelnen Summanden in $J$.
- Hält man die Mengen $C_j$ fest, verschwindet die Ableitung $\nabla_{\mu_j} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert_2^2 = -2 \sum_{x_i \in C_j} (x_i - \mu_j) = 0$ exakt beim arithmetischen Mittel $\mu_j = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i$.

Weil $J \ge 0$ in jedem Teilschritt monoton fällt und es nur endlich viele Partitionen ($k^n$) gibt, terminiert K-Means garantiert nach endlich vielen Schritten, allerdings möglicherweise in einem **schlechten lokalen Minimum**. Genau dieses Risiko senkt **k-means++** von **David Arthur und Sergei Vassilvitskii (2007)** [@arthur2007kmeanspp]: Das erste Zentrum wird gleichverteilt zufällig aus den Daten gezogen; jedes weitere Startzentrum wird mit einer Wahrscheinlichkeit proportional zum quadrierten Abstand $D(x_i)^2$ zum bisher nächsten Zentrum gewählt. Dadurch liegen die Startzentren weit auseinander, und K-Means erreicht beweisbar eine $\mathcal{O}(\log k)$-Approximation des globalen Optimums (in `scikit-learn` ist `init="k-means++"` mit `n_init=10` Wiederholungen heute Standard).

Für den **Silhouetten-Koeffizienten** [@rousseeuw1987silhouettes] berechnet man für jeden Punkt $i \in C_A$ die mittlere Innendistanz $a(i) = \frac{1}{|C_A|-1}\sum_{l \in C_A, l \neq i} d(x_i, x_l)$ sowie die kleinste mittlere Außendistanz zum besten Nachbarcluster $b(i) = \min_{B \neq A} \frac{1}{|C_B|}\sum_{l \in C_B} d(x_i, x_l)$ und setzt:

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \in [-1, +1]$$

Wegen der paarweisen Distanzen benötigt die exakte Silhouette über alle $n$ Punkte $\mathcal{O}(n^2)$ Rechenzeit; bei Millionen Datenpunkten zieht man daher eine repräsentative Zufallsstichprobe (z. B. `sample_size=10000` in `silhouette_score`).
:::

### Wo K-Means scheitert und wie DBSCAN beliebige Formen erkennt

So schnell und vielseitig K-Means auch ist, besitzt das Verfahren drei eingebaute geometrische Schwächen, die Sie vor jedem Praxiseinsatz kennen müssen:
1. **Nur kugelförmige (konvexe) Gruppen:** Weil jeder Punkt schlicht dem nächstgelegenen Schwerpunkt zugeordnet wird, zerschneidet K-Means den Raum entlang gerader Mittelsenkrechten (*Voronoi-Zellen*). Gebogene, längliche oder ineinander verschränkte Strukturen wie sichelförmige Halbmonde oder geografische Flußläufe zerreißt K-Means zwangsläufig in der Mitte.
2. **Zwangszuordnung jedes Ausreißers:** K-Means kennt keine Kategorie *„paßt nirgendwohin"*. Selbst ein extremer Meßfehler weit abseits aller Daten wird einem Cluster zugeschlagen und zieht dessen Schwerpunkt zu sich herüber.
3. **Vorab-Festlegung von $k$:** Sie müssen die Clusterzahl angeben, bevor Sie wissen, wie viele natürliche Häufungen im Raum existieren.

Genau für diese Fälle entwickelten **Martin Ester, Hans-Peter Kriegel, Jörg Sander und Xiaowei Xu** 1996 an der LMU München den dichtebasierten Algorithmus **DBSCAN (*Density-Based Spatial Clustering of Applications with Noise*)** [@ester1996dbscan]. Statt nach Mittelpunkten zu suchen, definiert DBSCAN ein Cluster so, wie unser Auge eine Menschenmenge auf einem Marktplatz wahrnimmt: als **zusammenhängende Region hoher Punktdichte**, getrennt durch leere Bereiche geringer Dichte. Sie geben zwei anschauliche Parameter an: einen Suchradius $\varepsilon$ (`eps`) und eine Mindestpunktzahl $\text{minPts}$ (`min_samples`). Liegen im Umkreis $\varepsilon$ eines Punkts mindestens $\text{minPts}$ Nachbarn, ist er ein **Kernpunkt (*Core Point*)** und wächst wie eine Kettenreaktion über alle dicht benachbarten Kernpunkte zu einem beliebig geformten Cluster zusammen. Vereinzelte Punkte in dünn besiedelten Regionen erhalten automatisch das Etikett **`-1` (Rauschen / Ausreißer)** und verfälschen keine Gruppe:

:::slides-and-book{minutes="3" subtitle="Grenzen von K-Means & Alternative"}
#### Wo K-Means scheitert und wie DBSCAN beliebige Formen erkennt

![Direkter Vergleich auf zwei verschränkten Halbmonden mit vier vereinzelten Rauschpunkten: Links teilt K-Means mit k=2 und zwei weißen Kreuzen beide Monde diagonal entzwei und schlägt die Ausreißer den Gruppen zu; rechts folgt DBSCAN exakt der gebogenen Form beider Monde und markiert die vier Ausreißer separat in Gelb](/figures/03-kmeans-vs-dbscan.png)

*Abbildung 5: K-Means [@lloyd1982kmeans] schneidet nicht-konvexe Formen entlang gerader Grenzen entzwei (links), während DBSCAN [@ester1996dbscan] zusammenhängender Punktdichte folgt und Rauschen aussondert (rechts).*

> **Wann welches Verfahren?** K-Means glänzt bei großen, annähernd kompakten Gruppen und zur schnellen Vektorraum-Teilung; DBSCAN gewinnt bei Geodaten, gebogenen Mustern und verrauschten Messungen (kämpft dafür aber, wenn Cluster stark unterschiedliche Dichten besitzen).
<!-- notes -->
Links auf die beiden weißen Kreuze (Zentren) zeigen: K-Means kann geometrisch gar nicht anders, als eine gerade Grenze zwischen die beiden Kreuze zu legen, und reißt beide Halbmonde auseinander. Rechts wandert DBSCAN wie bei einem Domino-Effekt von dichtem Nachbar zu dichtem Nachbar den Bogen entlang, braucht kein k vorab und markiert die vier Ausreißer am Rand gelb als Rauschen!
:::

*(Ergänzender Hinweis für das Selbststudium: Eine dritte klassische Familie bildet das **hierarchische Clustering** [@james2023islp]. Beim agglomerativen Vorgehen startet jeder Punkt als eigenes Mini-Cluster und verschmilzt schrittweise mit dem jeweils ähnlichsten Nachbarn zu einem Baumdiagramm, dem **Dendrogramm**. Das ist in Biologie und Psychologie bei einigen hundert Beobachtungen sehr beliebt, skaliert aber wegen des paarweisen Vergleichs schlecht auf Millionen Zeilen.)*

### Vom Cluster zur Maßnahme: Warum Menschen die Deutung übernehmen

Angenommen, Sie haben Ihre Kundendaten sauber standardisiert und K-Means liefert vier stabile Cluster zurück. Was steht dann in der Ausgabespalte von Python? Lediglich die nackten Ziffern `0`, `1`, `2` und `3`! **Ein unüberwachter Algorithmus versteht weder Betriebswirtschaft noch Psychologie.** Er liefert Ihnen weder einen sprechenden Gruppennamen noch eine Begründung oder Handlungsanweisung.

Der entscheidende Wertschöpfungsschritt nach jedem Clustering liegt deshalb beim **Zusammenspiel aus Datenanalyse und Domänenwissen** (erinnern Sie sich an Drew Conways Diagramm aus Vorlesung 2):
1. **Profile inspizieren:** Analystinnen und Analysten berechnen für jedes Cluster die Durchschnittswerte bzw. Mediane der Merkmale (rücktransformiert in die Originaleinheiten!) und prüfen, wodurch sich Gruppe `0` von Gruppe `1` abhebt.
2. **Sprechende Namen vergeben:** Erst Menschen übersetzen nüchterne Zahlenprofile in einprägsame Segmente wie *„Preissensible Gelegenheitskäufer"* oder *„Abwanderungsgefährdete Stammkunden"*.
3. **Maßnahmen ableiten und testen:** Fachabteilungen (etwa Marketing, Studienberatung oder Medizin) entwerfen pro Segment eine gezielte Intervention und überprüfen deren tatsächliche Wirkung anschließend im A/B-Test (Build–Measure–Learn aus Vorlesung 2).

Die folgende Tabelle veranschaulicht diese Übersetzungsbrücke anhand eines vereinfachten, illustrativen Praxisdatensatzes zum App-Kaufverhalten einer Kaffeehauskette (angelehnt an die *Starbucks Capstone Challenge*):

:::slides-and-book{minutes="3" subtitle="Transfer in die Praxis"}
#### Vom Cluster zur Geschäftsentscheidung (illustrativer Praxisdatensatz)

| Algorithmus-Output | Einlösequote | Ø Bestellwert | Menschlicher Segment-Name | Abgeleitete Fach-Strategie |
|---|---|---|---|---|
| **Cluster `0`** | Mittel (10–30 %) | Mittel (5–8 \$) | *Treue Morgen-Pendler* | Fokus auf Vorbestell-Tempo in der App & Treuepunkte statt Rabatte. |
| **Cluster `1`** | Hoch (> 85 %) | Niedrig (3–5 \$) | *Schnäppchenjäger* | Zeitlich begrenzte 2-für-1-Coupons in ruhigen Stunden (14–16 Uhr). |
| **Cluster `2`** | Niedrig (< 20 %) | Hoch (18–35 \$) | *Großkorb-Käufer* | Cross-Selling von Speisen & Kaffeebohnen ohne unnötige Nachlässe. |
| **Cluster `3`** | Sehr niedrig (< 5 %) | Niedrig (2–4 \$) | *Inaktive Nutzer* | Automatisierte Reaktivierung mit einmaligem Gratis-Getränk testen. |

*Tabelle 1: Illustratives Praxisbeispiel (vereinfacht nach Starbucks Capstone Challenge): Numerische Profile links, menschliche Strategie rechts.*

> **Merksatz:** K-Means endet bei Spalte 3; Segment-Name und Maßnahme (Spalten 4 & 5) stammen immer vom Menschen!
<!-- notes -->
Die scharfe Grenze zwischen Spalte 1–3 (Maschine) und Spalte 4–5 (Mensch) hervorheben: Wer Cluster 2 (Großkorb-Käufer, die ohnehin für 25 Dollar einkaufen) blind denselben 50-Prozent-Rabattcoupon schickt wie Cluster 1, vernichtet Marge! Transparent dazusagen: Die Zahlenbereiche entstammen einem vereinfachten illustrativen Datensatz zur App-Nutzung; im Abschnitt Case Study rechnen wir gleich exakt dieselbe Logik auf 4.338 echten Kunden des UCI Online Retail Datensatzes durch.
:::

### Anomalieerkennung mit Isolation Forest

Während Clustering nach dem *Typischen* sucht, fahndet die **Anomalieerkennung (*Anomaly Detection*)** gezielt nach dem *Untypischen*: nach einzelnen Beobachtungen, die so stark vom Grundmuster abweichen, daß der Verdacht auf einen Eingabefehler, einen defekten Sensor, eine seltene Krankheit oder einen Betrugsversuch entsteht.

Viele ältere Verfahren versuchen dazu zuerst mühsam zu beschreiben, wie „normale" Daten aussehen (etwa über Dichteschätzungen oder Abstände zu Nachbarn), was in vielen Dimensionen schnell langsam und ungenau wird. **Fei Tony Liu, Kai Ming Ting und Zhi-Hua Zhou** drehten diese Logik 2008 mit dem **Isolation Forest** elegant um [@liu2008isolation]: Statt das Normale zu modellieren, **isolieren sie direkt die Ausreißer**, weil Ausreißer zwei Eigenschaften vereinen: Sie sind *wenige* (*few*) und sie sind *anders* (*different*).

Das Prinzip funktioniert wie ein geometrisches Ratespiel mit zufälligen geraden Schnitten:
1. Ziehe eine Zufallsstichprobe der Daten (typischerweise 256 Punkte), wähle zufällig ein Merkmal (z. B. Einkommen oder Kreditsumme) und ziehe zufällig einen Schnittwert zwischen dessen Minimum und Maximum.
2. Wiederhole solche Zufallsschnitte rekursiv in einem Binärbaum (*Isolation Tree*), bis ein Punkt ganz allein in seinem Rechteck liegt (oder eine maximale Baumtiefe erreicht ist).
3. Baue einen ganzen Wald aus z. B. `100` solcher Zufallsbäume und berechne für jeden Datenpunkt seine **mittlere Pfadlänge** (Anzahl der nötigen Schnitte bis zur Isolierung).

Warum entlarvt das Ausreißer sofort? Ein Punkt weit draußen am Rand wird fast immer schon nach **zwei bis drei Zufallsschnitten** abgetrennt. Ein unauffälliger Punkt mitten im dichten Zentrum der Punktwolke ist dagegen von hunderten Nachbarn umzingelt und benötigt im Schnitt **deutlich mehr Schnitte**, bis er allein steht:

:::slides-and-book{minutes="3" subtitle="Anomalieerkennung · Grundprinzip"}
#### Anomalieerkennung mit Isolation Forest: Isolieren statt Profilieren

![Zwei Panels zur Intuition von Isolation Forest: Links liegt ein gelb markierter Ausreißer oben rechts bereits nach 3 zufälligen achsenparallelen Schnitten ganz allein in seinem Rechteck; rechts benötigt ein gelb markierter Punkt mitten in der dichten Punktwolke 13 immer engere Schnitte bis zur Isolierung](/figures/03-isolation-schnitte.png)

*Abbildung 6: Kernidee von Isolation Forest nach Liu, Ting & Zhou (2008) [@liu2008isolation]: Kurze mittlere Pfadlänge im Zufallswald = hohe Anomalie-Wahrscheinlichkeit.*

> **Praktischer Vorteil:** Da jeder Zufallsschnitt einzeln innerhalb des jeweiligen Merkmalsbereichs gezogen wird, ist Isolation Forest extrem schnell ($\mathcal{O}(n)$) und **unabhängig von der Skalierung** der Achsen!
<!-- notes -->
Das Bild wirkt sofort intuitiv: Links braucht man nur drei Schnitte mit dem Messer, und der Ausreißer oben rechts liegt allein auf dem Schneidebrett. Rechts mitten im Gedränge muß man dreizehnmal schneiden. Über 100 zufällige Bäume gemittelt ergibt die kurze Pfadlänge einen verläßlichen Anomalie-Score!
:::

Wenden wir `IsolationForest(n_estimators=100, contamination=0.05, random_state=0)` auf alle **614 Kreditanträge** unseres `Loan_Data`-Datensatzes an, sortiert der Algorithmus genau die extremen Randfälle am oberen und rechten Rand (Monatseinkommen bis `81.000` oder Kreditsummen bis `700` Tsd.) zuverlässig aus, bevor sie im anschließenden K-Means-Schritt die Mittelwerte verzerren können:

:::slides-and-book{minutes="3" subtitle="Anomalieerkennung in der Praxis"}
#### Isolation Forest auf 614 Kreditanträgen & die Contamination-Falle

![Vorher-Nachher-Streudiagramm auf Loan_Data: Links alle 614 Kreditanträge mit extremen Randpunkten bis 81.000 Einkommen und 700 Tsd. Kredit; rechts markiert Isolation Forest bei 5 Prozent Contamination genau die 31 äußeren Extremfälle in Gelb gegenüber 583 unauffälligen Anträgen in Petrol](/figures/03-isolation-forest-loan.png)

*Abbildung 7: Isolation Forest [@liu2008isolation] auf `Loan_Data` ($n = 614$): Bei `contamination=0.05` werden die 31 extremsten Anträge (rechts, gelb) als Anomalien markiert.*

> **Systemfalle `contamination`:** `0.05` *erkennt* nicht 5 % Fehler, sondern schneidet die obersten 5 % ab! Markierte Fälle immer fachlich prüfen.
<!-- notes -->
Unbedingt vor blindem `.drop()` warnen: In unserem Kredit-Tutorial filtern wir die 31 extremen Punkte heraus, damit K-Means die 583 Alltagsanträge sauber segmentiert. Im echten Bankgeschäft sind diese 31 Fälle aber oft keine Tippfehler, sondern entweder hochprofitable Private-Banking-Kunden oder Betrugsfälle, die ein Mensch einzeln prüfen muß!
:::

### Dimensionsreduktion: PCA, t-SNE und UMAP richtig lesen

Moderne Datensätze haben selten nur zwei Spalten. Ein kleines Graustufenbild von $8 \times 8$ Pixeln besitzt bereits $64$ Zahlenwerte (einen 64-dimensionalen Punkt), eine Genexpressionsmessung tausende Spalten. In hohen Dimensionen tritt ein unintuitives Phänomen auf, der **Fluch der Dimensionalität (*Curse of Dimensionality*)**: Das Volumen des Raums wächst exponentiell, alle Punkte rücken gefühlt an den Rand, und die euklidischen Abstände zwischen dem nächsten und dem fernsten Nachbarn gleichen sich immer stärker an. Gleichzeitig kann kein Mensch ein 64-dimensionales Streudiagramm betrachten.

Verfahren der **Dimensionsreduktion (*Dimensionality Reduction*)** komprimieren viele Spalten auf wenige aussagekräftige Koordinaten (z. B. auf 2D zur Visualisierung oder auf 20 bis 50 Hauptachsen zur Rauschunterdrückung), wobei zwei grundverschiedene Ziele unterschieden werden müssen:

- **Lineare Kompression mit der Hauptkomponentenanalyse (*Principal Component Analysis, PCA*, nach Karl Pearson, 1901 [@pearson1901pca]):** Stellen Sie sich eine schräg im Raum schwebende Zigarre oder ein Baguette vor, das Sie mit einer Taschenlampe an eine flache Wand projizieren. Halten Sie die Lampe ungünstig von vorn, sehen Sie an der Wand nur einen kleinen runden Kreis; halten Sie sie im optimalen Winkel von der Seite, zeigt der Schatten die volle Ausdehnung des Objekts. Genau diesen **informationsreichsten Schatten** berechnet die PCA: Die erste Hauptkomponente ist diejenige Richtung im Raum, entlang derer die Daten die **größte Varianz (Streuung)** aufweisen; die zweite Hauptkomponente steht rechtwinklig (orthogonal) darauf und fängt die größte verbliebene Restvarianz ein. PCA ist schnell, deterministisch, erhält globale Größenverhältnisse und eignet sich hervorragend zur linearen Vorverdichtung [@james2023islp].
- **Nichtlineare Nachbarschafts-Landkarten mit t-SNE (van der Maaten & Hinton, 2008 [@vandermaaten2008tsne]) und UMAP (McInnes, Healy & Melville, 2018 [@mcinnes2018umap]):** Wenn hochdimensionale Daten nicht wie eine gerade Zigarre, sondern wie ein aufgerolltes Blatt Papier (*Mannigfaltigkeit / Manifold*) im Raum gekrümmt sind, überlagert ein gerader PCA-Schatten verschiedene Lagen übereinander. **t-SNE** und das deutlich schnellere **UMAP** verfolgen deshalb ein anderes Ziel: Sie versuchen nicht, ferne Abstände linear zu erhalten, sondern **lokale Nachbarschaften** auf einer 2D-Fläche auszubreiten, so daß Punkte, die in 64 Dimensionen unmittelbare Nachbarn waren, auch im 2D-Plot als dichte Insel zusammenbleiben.

:::slides-only{minutes="3" subtitle="Dimensionsreduktion · Lineare Projektion"}
### Dimensionsreduktion: Der aussagekräftigste Schatten der Daten (PCA)
- **Warum reduzieren?** Viele Spalten erzeugen Redundanz, Rauschen und den *Fluch der Dimensionalität*; Menschen sehen maximal 2D oder 3D.
- **Hauptkomponentenanalyse (PCA, Karl Pearson 1901 [@pearson1901pca]):**
  - Sucht gedrehte, rechtwinklige Achsen (*Hauptkomponenten*) entlang der **größten Streuung (Varianz)** der standardisierten Daten.
  - Anschaulich: Derjenige **2D-Schatten** eines 3D-Objekts, der möglichst wenig Ausdehnung verschluckt.
- **Stärke:** Deterministisch, berechenbar für neue Punkte, globale Abstände und Richtungen bleiben linear interpretierbar [@james2023islp].
- **Grenze:** Rein *lineare* Projektion; stark gekrümmte Strukturen überlagern sich im Schatten.

> **Merke:** Auch vor der PCA müssen Merkmale mit verschiedenen Einheiten zwingend standardisiert werden, sonst wird schlicht die Spalte mit den größten Zahlen zur ersten Hauptkomponente!
<!-- notes -->
Die Schatten-Analogie kurz mit der Hand oder einem Stift vormachen: Von der Seite sieht man den ganzen Stift (maximale Varianz = 1. Hauptkomponente), von der Spitze aus sieht man nur einen Punkt (Informationsverlust).
:::

Der folgende direkte Vergleich auf **1.797 handgeschriebenen Ziffernbildern** (aus dem klassischen `digits`-Datensatz, je $8 \times 8 = 64$ Pixel Helligkeitswerte; die Farbe zeigt nachträglich zur Kontrolle die echte Ziffer `0` bis `9`, die keines der drei Verfahren beim Berechnen gesehen hat!) macht den Unterschied zwischen linearer Projektion und nichtlinearer Nachbarschaftskarte auf einen Blick sichtbar:

:::slides-and-book{minutes="3" subtitle="Nichtlineare 2D-Landkarten"}
#### PCA vs. t-SNE vs. UMAP: Datenlandkarten richtig lesen

![Dreiteiliger Vergleich auf 1.797 Ziffernbildern mit je 64 Pixeln projiziert auf 2 Dimensionen: Links bei PCA überlappen sich mehrere Ziffernwolken im Zentrum; in der Mitte bei t-SNE und rechts bei UMAP trennen sich die zehn Ziffern ohne Kenntnis der Labels in klar abgegrenzte farbige Inseln](/figures/03-dimensionsreduktion-ziffern.png)

*Abbildung 8: Dieselben 1.797 Ziffernbilder (64 Dimensionen) projiziert auf 2D mittels PCA [@pearson1901pca] (links), t-SNE [@vandermaaten2008tsne] (Mitte) und UMAP [@mcinnes2018umap] (rechts).*

> **Kritische Lesewarnung für t-SNE & UMAP:** Interpretieren Sie in t-SNE und UMAP ausschließlich, **welche Punkte gemeinsam eine lokale Insel bilden**! Der leere Abstand *zwischen* zwei Inseln und der scheinbare Durchmesser einer Insel sind verzerrt und **bedeutungslos**; außerdem dient t-SNE nur zur **Visualisierung**, nicht als Vorstufe für K-Means!
<!-- notes -->
Das Bild beeindruckt Studierende immer enorm: Keiner der drei Algorithmen wußte, welche Ziffer auf welchem 64-Pixel-Bild steht! Trotzdem sortieren t-SNE und UMAP alle Nullen, Einsen, Achten fast perfekt auf eigene Inseln. Sofort die Warnung hinterherschicken: Wenn rechts bei UMAP die blaue Insel weit rechts außen liegt, heißt das NICHT, daß diese Ziffer doppelt so unähnlich ist wie die grüne. Und niemals K-Means auf einem 2D-t-SNE-Plot ausführen, weil t-SNE Dichten künstlich auseinanderzieht!
:::

### Embeddings: Wie Wörter, Lieder und Produkte zu Koordinaten werden

Bisher lagen unsere Beobachtungen bereits als fertige Zahlenspalten vor (Einkommen, Kreditsumme, 64 Pixelwerte). Wie aber mißt ein Algorithmus den Abstand zwischen zwei **Wörtern** wie *„Cappuccino"* und *„Espresso"*, oder zwischen zwei **Songs** wie *„Blinding Lights"* und *„Midnight City"*, wenn zunächst nur deren Namen oder IDs existieren?

Die Schlüsselidee moderner KI heißt **Einbettung (*Embedding*)**: Statt daß Menschen mühsam hunderte Eigenschaftsspalten von Hand erfinden, **lernt ein Modell automatisch für jedes Objekt einen kompakten Vektor aus z. B. $d = 128$ oder $768$ reellen Zahlen**, und zwar allein aus dem **Kontext gemeinsamen Auftretens**. Den Durchbruch in der Sprachverarbeitung erzielten **Tomas Mikolov und Kollegen** 2013 bei Google mit **Word2Vec** [@mikolov2013word2vec]: Ein flaches neuronales Netz liest Milliarden Sätze und verschiebt die Wortvektoren so lange, bis Wörter, die regelmäßig in ähnlichen Nachbarschaften auftauchen (*„Man erkennt ein Wort an den Begleitern, die es umgeben"*), nahe beieinander im Vektorraum landen.

**Oren Barkan und Noam Koenigstein** übertrugen genau diesen Mechanismus 2016 bei Microsoft mit **Item2Vec** auf Produkte, Filme und Musikstücke [@barkan2016item2vec]: Ersetzt man „Satz" durch **Einkaufskorb** oder **Nutzer-Playlist** und „Wort" durch **Artikel** oder **Song**, dann entsteht ganz ohne manuelle Etiketten ein geometrischer Bedeutungsraum:
- Tauchen zwei Lieder immer wieder gemeinsam in Tausenden *„Late Night Synthwave"*- oder *„Fokus beim Lernen"*-Playlists auf, wandern ihre 128-dimensionalen Vektoren eng zusammen, selbst wenn niemand jemals ein Genre eingetragen hat.
- Die einzelnen 128 Achsen tragen keine menschlichen Spaltennamen wie „Tempo" oder „Gitarrenanteil" mehr; es sind **abstrakte, gelernte Kompressionsmerkmale** (*latente Dimensionen*).
- Zum Vergleichen zweier Embeddings nutzt man in hohen Dimensionen statt des euklidischen Abstands meist die **Kosinus-Ähnlichkeit (*Cosine Similarity*)**, die den Winkel zwischen zwei Vektoren mißt ($+1$ = gleiche Richtung / maximal ähnlich, $0$ = rechtwinklig / unabhängig, $-1$ = entgegengesetzt).

:::slides-only{minutes="3" subtitle="Repräsentationslernen · Embeddings"}
### Embeddings: Bedeutung als gelernte Koordinaten im Raum
- **Problem:** Wie mißt man Abstände zwischen Liedern, Wörtern oder Produkten ohne handgepflegte Tabellen?
- **Lösung (Word2Vec [@mikolov2013word2vec]; Item2Vec [@barkan2016item2vec]):**
  - **Satz $\leftrightarrow$ Playlist / Warenkorb**, **Wort $\leftrightarrow$ Song / Produkt**.
  - Ähnlicher Kontext in Millionen Sequenzen $\rightarrow$ nahe Vektoren im Raum (z. B. 128 Zahlen je Song).
- **Vergleichsmaß:** Meist **Kosinus-Ähnlichkeit** (Winkel zwischen Vektoren: $+1$ gleiche Richtung, $0$ unabhängig).
- **Kurs-Brücke:** Fundament für Recommender (heute), Deep Learning (VL 07), Transformer (VL 10) und RAG (VL 11)!

> **Kernthese:** Ein Embedding komprimiert Millionen Ko-Auftritte in dichte Koordinaten für Millisekunden-Suche [@schmidhuber2009compression].
<!-- notes -->
Hier leuchtet Studierenden ein, wie aus unstrukturierten Dingen (Songs, Texte, Produkte) überhaupt erst ein Zahlenraum für Clustering und Nachbarschaftssuche entsteht. Den Merksatz der Linguistik nennen: „You shall know a word by the company it keeps" (J. R. Firth); genau das macht Item2Vec mit Songs in Playlists!
:::

:::vertiefung{title="Vertiefung 2: Hauptkomponentenanalyse (PCA) über Kovarianzmatrix & Kosinus-Ähnlichkeit bei Embeddings"}
**1. Mathematische Herleitung der ersten Hauptkomponente (PCA) [@pearson1901pca]:**
Sei $Z \in \mathbb{R}^{n \times p}$ die bereits zentrierte und standardisierte Datenmatrix (Spaltenmittelwerte $0$). Wir suchen einen Richtungsvektor $w_1 \in \mathbb{R}^p$ der Länge $\lVert w_1 \rVert_2 = 1$, so daß die darauf projizierten Skalarprodukte $z_i^\top w_1$ maximale Stichprobenvarianz besitzen. Mit der empirischen Kovarianzmatrix $\Sigma = \frac{1}{n-1} Z^\top Z \in \mathbb{R}^{p \times p}$ lautet das Optimierungsproblem:

$$\max_{w_1 \in \mathbb{R}^p} \; w_1^\top \Sigma w_1 \quad \text{unter der Nebenbedingung} \quad w_1^\top w_1 = 1$$

Über den Lagrange-Ansatz $\mathcal{L}(w_1, \lambda) = w_1^\top \Sigma w_1 - \lambda (w_1^\top w_1 - 1)$ liefert Nullsetzen der Ableitung $\nabla_{w_1}\mathcal{L} = 2\Sigma w_1 - 2\lambda w_1 = 0$ unmittelbar die **Eigenwertgleichung**:

$$\Sigma w_1 = \lambda_1 w_1$$

Die erste Hauptkomponente $w_1$ ist somit der **Eigenvektor zum größten Eigenwert $\lambda_1$** der Kovarianzmatrix $\Sigma$, und $\lambda_1$ gibt exakt die erklärte Varianz entlang dieser Achse an! Allgemein liefern die Top-$m$ Eigenvektoren $W_m = [w_1, \dots, w_m]$ die beste lineare Rang-$m$-Approximation der Datenmatrix (in der Praxis numerisch stabil über die Singulärwertzerlegung $Z = U S V^\top$ berechnet). Der Anteil erklärter Gesamtvarianz beträgt $\frac{\sum_{j=1}^{m}\lambda_j}{\sum_{j=1}^{p}\lambda_j}$ (vgl. *Anhang B: Mathematik*).

**2. Kosinus-Ähnlichkeit vs. Euklidischer Abstand bei Embeddings:**
Für zwei Embedding-Vektoren $u, v \in \mathbb{R}^d$ ist die Kosinus-Ähnlichkeit definiert als:

$$\text{sim}_{\cos}(u, v) = \cos(\theta) = \frac{u^\top v}{\lVert u \rVert_2 \, \lVert v \rVert_2} = \frac{\sum_{j=1}^{d} u_j v_j}{\sqrt{\sum_{j=1}^{d} u_j^2}\sqrt{\sum_{j=1}^{d} v_j^2}} \in [-1, +1]$$

Normiert man alle Embedding-Vektoren vorab auf Einheitslänge ($\lVert u \rVert_2 = \lVert v \rVert_2 = 1$), so gilt für ihren quadrierten euklidischen Abstand die exakte Identität:

$$\lVert u - v \rVert_2^2 = \lVert u \rVert_2^2 + \lVert v \rVert_2^2 - 2 u^\top v = 2 - 2\cos(\theta)$$

Auf längennormierten Embeddings liefern **kleinster euklidischer Abstand** und **größte Kosinus-Ähnlichkeit** also exakt dieselbe Rangfolge der nächsten Nachbarn! Deshalb normieren Systeme wie Spotify ihre 128-D-Vektoren häufig auf Länge $1$ und können dann sowohl K-Means als auch schnelle Skalarprodukt-Suche konsistent im selben Raum einsetzen.
:::

### Assoziationsregeln & Warenkorbanalyse (*Market Basket Analysis*)

Bevor tiefe Embedding-Modelle aufkamen, lösten Handelshäuser und frühe Online-Shops das Problem *„Was wird typischerweise gemeinsam gekauft?"* mit einem besonders leicht interpretierbaren unüberwachten Verfahren: dem Lernen von **Assoziationsregeln (*Association Rule Learning*)**, begründet 1993 von **Rakesh Agrawal, Tomasz Imieliński und Arun Swami** bei IBM Almaden [@agrawal1993association].

Ausgangspunkt ist eine Tabelle mit $N$ Transaktionen (Warenkörben / Kassenzetteln), in der für jeden Einkauf lediglich vermerkt ist, welche Artikel enthalten waren (`True` / `False`). Gesucht sind belastbare Wenn-Dann-Regeln der Form $\{A\} \Rightarrow \{B\}$, wobei $A$ als **Vorbedingung (*Antecedent*)** und $B$ als **Folge (*Consequent*)** bezeichnet wird, etwa: *„Wenn ein Haushalt eine Espressomaschine ($A$) in den Warenkorb legt, kauft er überdurchschnittlich oft auch Entkalker ($B$)."*

:::slides-and-book{minutes="3" subtitle="Assoziationsregeln · Einstieg"}
#### Assoziationsregeln & Warenkorbanalyse („Kunden kauften auch …")
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-amazon-kunden.png" alt="Screenshot einer Amazon-Produktseite mit der Empfehlungsleiste Kunden, die diesen Artikel angesehen haben, haben auch angesehen" />
<span><strong>Alltagsbeispiel:</strong> Co-Occurrence-Empfehlungen im Online-Handel; algorithmische Grundlage nach Agrawal, Imieliński &amp; Swami (1993) [@agrawal1993association].</span>
</div>
<div class="ml-card">
<strong>Ziel der Market Basket Analysis:</strong>
<ul>
<li><strong>Eingabe:</strong> Tausende Warenkörbe als Mengen gekaufter Artikel (nur <code>True</code> / <code>False</code> je Artikel).</li>
<li><strong>Ausgabe:</strong> Leicht verständliche Regeln <strong>{Vorbedingung <em>A</em>} &rArr; {Folge <em>B</em>}</strong>.</li>
<li><strong>Apriori-Prinzip:</strong> Nur Artikelmengen prüfen, deren Einzelteile schon eine Mindest-Häufigkeit erreichen (spart Milliarden Kombinationen!).</li>
<li><strong>Wichtig:</strong> Gemeinsamer Kauf ist <em>Ko-Auftreten</em>, keine Kausalität!</li>
</ul>
</div>
</div>

> **Praxisnutzen:** Warenkorbregeln sind für Fachabteilungen sofort lesbar und steuern Cross-Selling, Regalplatzierung im Supermarkt sowie Produktbündel.
<!-- notes -->
Am Amazon-Screenshot aus den Originalfolien anknüpfen: Warum ist Apriori überhaupt als Algorithmus nötig? Bei nur 4.000 Artikeln im Shop gibt es 2 hoch 4.000 mögliche Artikelkombinationen! Das Apriori-Prinzip nutzt eine simple Monotonie-Regel: Wenn „Trüffelöl" allein schon in weniger als 1 % aller Körbe liegt, kann „Trüffelöl + Pasta" erst recht nicht in 1 % aller Körbe liegen, also streicht Apriori den gesamten Zweig sofort weg.
:::

Damit Sie aus tausenden möglichen Kandidatenregeln die tatsächlich wertvollen herausfiltern und nicht auf statistische Trivialitäten hereinfallen, müssen Sie **drei Kennzahlen gemeinsam** lesen:

1. **Support (Unterstützung / Grundhäufigkeit):** In welchem Anteil *aller* $N$ Warenkörbe kommen $A$ und $B$ gemeinsam vor?
   $$\text{Support}(A \Rightarrow B) = P(A \cap B) = \frac{\text{Warenkörbe mit } A \text{ und } B}{N}$$
   *Zweck:* Filtert seltene Zufallstreffer heraus, die nur zweimal im Jahr vorkommen.
2. **Confidence (Konfidenz / bedingte Kaufwahrscheinlichkeit):** Wenn Artikel $A$ bereits im Korb liegt, mit welcher Wahrscheinlichkeit liegt dann auch $B$ im selben Korb?
   $$\text{Confidence}(A \Rightarrow B) = P(B \mid A) = \frac{\text{Support}(A \cap B)}{\text{Support}(A)}$$
   *Falle:* Eine Confidence von `95 %` klingt spektakulär, ist aber **völlig wertlos**, wenn Artikel $B$ ohnehin in `95 %` aller Einkäufe steckt (etwa Plastiktüten im Supermarkt, Milch im Lebensmittelhandel oder Versandkosten im Online-Shop)!
3. **Lift (Hebelwirkung über den Zufall hinaus):** Um welchen **Faktor** steigt die Wahrscheinlichkeit für $B$, wenn $A$ gekauft wurde, verglichen mit der normalen Grundhäufigkeit von $B$?
   $$\text{Lift}(A \Rightarrow B) = \frac{\text{Confidence}(A \Rightarrow B)}{\text{Support}(B)} = \frac{P(A \cap B)}{P(A) \cdot P(B)}$$
   - $\text{Lift} = 1{,}0$: $A$ und $B$ sind statistisch unabhängig (reiner Zufall).
   - $\text{Lift} > 1{,}0$: Echte positive Kaufaffinität (z. B. $\text{Lift} = 3{,}4$ heißt: $3{,}4$-mal wahrscheinlicher als im Durchschnitt!).
   - $\text{Lift} < 1{,}0$: $A$ und $B$ verdrängen einander (Substitute, z. B. zwei konkurrierende Waschmittelmarken).

Wie lehrreich diese **Confidence-Falle** auf echten Daten zuschlägt, zeigt die Originaltabelle unserer Warenkorbanalyse auf den **457 deutschen Bestellungen** im *UCI Online Retail*-Datensatz [@chen2015onlineretail]:

:::slides-and-book{minutes="4" subtitle="Kennzahlen & Confidence-Falle"}
#### Support, Confidence & Lift: Warum Confidence allein in die Irre führt
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-regeln-tabelle.png" alt="Originale Pandas-Ausgabetabelle der deutschen Online-Retail-Assoziationsregeln mit Spalten antecedents, consequents, support, confidence und lift: Oben stehen Regeln auf POSTAGE mit 95,8 Prozent Confidence aber nur 1,17 Lift, darunter in Zeile 15 ROUND SNACK BOXES FRUITS auf WOODLAND mit 83,3 Prozent Confidence und starkem Lift 3,40" style="background:#ffffff;padding:4px;" />
<span><strong>Echtdaten-Auswertung (Deutschland, 457 Körbe):</strong> UCI Online Retail Datensatz (D. Chen, CC BY 4.0) [@chen2015onlineretail].</span>
</div>
<div class="ml-card">
<strong>Vergleichen Sie Zeile 9 mit Zeile 15:</strong>
<ul>
<li><strong>Zeile 9 (Trivialfalle):</strong> <em>Snack Boxes Fruits &rArr; POSTAGE</em> hat <strong>95,8 % Confidence</strong>, aber <code>POSTAGE</code> (Versandporto) steht ohnehin auf <strong>81,8 %</strong> aller Rechnungen! Der <strong>Lift beträgt nur 1,17</strong>.</li>
<li><strong>Zeile 15 (Echter Treffer):</strong> <em>Snack Boxes Fruits &rArr; Snack Boxes Woodland</em> hat 13,1 % Support, 83,3 % Confidence und einen <strong>Lift von 3,40</strong> (3,4-mal häufiger als Zufall!).</li>
<li><strong>Regel:</strong> Immer Mindest-Support setzen und nach <strong>Lift &gt; 1</strong> bewerten!</li>
</ul>
</div>
</div>

> **Merksatz:** *Support* sichert die wirtschaftliche Relevanz, *Confidence* nennt die Trefferquote, aber erst der **Lift** beweist, daß die Regel mehr leistet als das Empfehlen des Kassenschlagers!
<!-- notes -->
Dieses echte Ergebnis aus dem Kurs-Notebook ist didaktisch Gold wert: Wer nur nach Confidence absteigend sortiert (Zeile 9 bis 5), bekommt achtmal hintereinander den grandiosen Marketing-Tipp: „Empfehlen Sie Ihren deutschen Kunden doch Versandkosten (POSTAGE)!" Ein Blick in Spalte consequent support (0.818 = 81,8 %) und lift (1.17) entlarvt die Falle sofort, während Zeile 15 (Fruits → Woodland Snackboxen, Lift 3,40) ein echtes Cross-Selling-Paar zeigt.
:::

---

## Case Study

*Stufe 2: Systemarchitektur at Scale & Hands-on-Praxisanalyse*

In unserer zweiteiligen Case Study verbinden wir nun alle Werkzeuge dieses Kapitels: Im **ersten Teil (System Design at Scale)** untersuchen wir Schritt für Schritt, wie **Spotify** über hundert Millionen Musikstücke vollautomatisch über unüberwachte Embeddings und K-Means empfiehlt (und lösen damit unser Versprechen aus **Vorlesung 1** ein, die Kandidatensuche moderner Recommender-Systeme von innen zu öffnen). Im **zweiten Teil (Hands-on auf Echtdaten)** wenden wir Clustering, Anomalieerkennung und Assoziationsregeln gemeinsam auf den offenen **UCI Online Retail**-Datensatz [@chen2015onlineretail] an.

### Teil 1: Unsupervised Learning at Scale am Beispiel der Spotify-Musikempfehlung

Warum kann ein Streaming-Dienst mit **über 100 Millionen Songs** Musikempfehlungen nicht über handgepflegte Genre-Tabellen oder rein überwachtes Lernen lösen? Machen wir eine kurze Überschlagsrechnung (*Back-of-the-Envelope*, wie beim System Design in Vorlesung 1):
- **Unmögliche manuelle Verschlagwortung:** $100.000.000 \text{ Lieder} \times 3 \text{ Minuten} = 300.000.000 \text{ Minuten} \approx \mathbf{570 \text{ Jahre}}$ ununterbrochene Hörzeit. Kein Redaktionsteam der Welt kann diesen Katalog von Hand nach feinen Stimmungen verschlagworten.
- **Starre Genres verfehlen echte Hörsituationen:** Klassische Etiketten wie *„Pop"*, *„Rock"* oder *„Indie"* sind viel zu grob für konkrete Alltagskontexte wie *„Konzentriertes Programmieren um 23 Uhr"*, *„Regnerischer Sonntagmorgen"* oder *„Intervalltraining im Fitnessstudio"*.
- **Cold-Start-Problem neuer Künstler:** Täglich erscheinen zehntausende neue Titel unbekannter Musikerinnen und Musiker. Ein System, das nur auf globale Klick-Rekorde schaut, würde neue Künstler niemals entdecken.

:::slides-only{minutes="2" subtitle="Case Study Teil 1 · Ausgangsproblem"}
### Warum Spotify bei > 100 Mio. Songs unüberwachtes Lernen braucht
- **Skalierungs-Realität:** $100\text{ Mio. Songs} \times 3\text{ Min.} \approx \mathbf{570\text{ Jahre}}$ reine Hörzeit; manuelle Kuratierung ist unmöglich.
- **Schwäche starrer Genre-Tags:** Etiketten wie *„Pop"* oder *„Electronic"* erfassen keine feinen Hörstimmungen (*Fokus*, *Late Night*, *Workout*).
- **Cold-Start-Problem:** Neue Lieder und Nischen-Künstler haben anfangs kaum Klicks, tauchen aber früh in ersten thematischen Nutzer-Playlists auf [@chen2018spotify].
- **System-Anforderung (aus VL 01):** Training darf offline Stunden dauern, aber die Empfehlung beim Abspielen muß online in **wenigen Millisekunden** stehen!

> **Design-Idee:** Statt Musikexperten nach Etiketten zu fragen, nutzt Spotify Millionen **öffentlicher Nutzer-Playlists** als implizites kollektives Hörgedächtnis.
<!-- notes -->
Die 570-Jahre-Rechnung kurz wirken lassen und direkt die Verbindung zu System Design aus Vorlesung 01 (Instagram/YouTube) ziehen: Wir haben einen gigantischen Katalog (> 100 Mio. Items) und ein striktes Millisekunden-Budget beim Abruf.
:::

Wie baut man daraus eine vollautomatische, in Millisekunden antwortende Empfehlungspipeline? Spotify veröffentlichte für die Forschung unter anderem das **Spotify Million Playlist Dataset** (1 Million nutzererstellte Playlists mit über 2 Millionen eindeutigen Songs im Rahmen der *ACM RecSys Challenge 2018* [@chen2018spotify]). Die grundlegende industrielle Architektur kombiniert **Embeddings**, **K-Means-Clustering** und **Approximate Nearest Neighbors (ANN)** in vier aufeinander aufbauenden Stufen:

:::slides-and-book{minutes="3" subtitle="Case Study Spotify · Systemarchitektur"}
#### Überblick: Die vierstufige Spotify-Empfehlungspipeline

![Vierstufige Architektur-Pipeline von links nach rechts: 1 Implizite Rohdaten aus Millionen öffentlichen User-Playlists, 2 Item2Vec Embeddings in einem 128-D Vektorraum mit mehrstündigem Offline-Training, 3 K-Means Indexierung in tausende Stimmungs-Cluster zur Reduktion des Suchraums um Faktor über 1.000, 4 Echtzeit-Empfehlung über Approximate Nearest Neighbors in unter 20 Millisekunden](/diagrams/03-spotify-pipeline.drawio.svg)

*Abbildung 9: Zusammenspiel von Embeddings [@barkan2016item2vec], K-Means [@lloyd1982kmeans] und Nachbarschaftssuche für die schnelle Kandidatengenerierung (*Candidate Retrieval*, vgl. Vorlesung 1 [@covington2016youtube]).*

> **Architektur-Kniff:** Das teure Lernen der Vektoren und Cluster läuft **offline** im Hintergrund; zur **Online-Laufzeit** muß das System nur noch im passenden lokalen Cluster nach den nächsten Nachbarn suchen!
<!-- notes -->
Hier schließt sich der Kreis zu Vorlesung 01 (Instagram & YouTube Candidate Retrieval): Dort hatten wir versprochen zu erklären, wie eine Plattform in unter 20 Millisekunden aus 100 Millionen Medien die besten 200 Kandidaten herausfischt. Genau diese vier Boxen sind die Antwort!
:::

Verfolgen wir die vier Stufen nun konkret Schritt für Schritt an einem anschaulichen Ausschnitt:

**Schritt 1 (Unstrukturierte Playlists als Rohsignal) & Schritt 2 (Transformation in 128-D-Embeddings):**
Millionen Hörerinnen und Hörer stellen weltweit eigene Playlists für bestimmte Stimmungen zusammen, etwa *„Late Night"* mit `[Blinding Lights, Starboy, The Night We Met]` oder *„Synthwave"* mit `[Blinding Lights, Midnight City, Resonance]`. In der Datenbank stehen natürlich eindeutige Track-IDs. Das Embedding-Modell (**Item2Vec** [@barkan2016item2vec], analog zu **Word2Vec** [@mikolov2013word2vec]) behandelt jede Playlist als „Satz" und jeden Song als „Wort". Weil *Blinding Lights* (The Weeknd) und *Midnight City* (M83) über tausende unabhängige Playlists hinweg immer wieder in ähnlichen Nachbarschaften gespeichert werden, lernt das Modell für beide Songs sehr ähnliche 128-dimensionale Koordinatenvektoren (im illustrativen Zahlenbeispiel unten etwa `[0.428, -0.105, +0.891, ..., +0.034]` und `[0.395, -0.112, +0.844, ..., +0.051]`), während ein klassischer Rocksong wie *Sweet Child O' Mine* oder ein ruhiger *Lofi Study*-Beat in völlig anderen Regionen des 128-D-Raums landen:

:::slides-and-book{minutes="3" subtitle="Case Study Spotify · Schritt 1 & 2"}
#### Schritt 1 & 2: Von öffentlichen Playlists zu 128-D Song-Embeddings
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-spotify-schritt1.png" alt="Schritt 1 Input: Fünf unstrukturierte Nutzer-Playlists wie Late Night, Chill Beats, Rock Hits, Synthwave und Focus & Study mit jeweils drei beispielhaften Songtiteln" style="background:#ffffff;padding:4px;max-height:245px;object-fit:contain;" />
<span><strong>Schritt 1 (Rohdaten):</strong> Millionen öffentliche Playlists spiegeln echtes Hörverhalten statt starrer Genres wider [@chen2018spotify].</span>
</div>
<div class="ml-img-card">
<img src="/figures/03-orig-spotify-schritt2.png" alt="Schritt 2 Embedding-Tabelle: Vier Songs Blinding Lights, Midnight City, Sweet Child O' Mine und Lofi Study dargestellt als Zeilen mit 128 gelernten Zahlenwerten von Dim 1 bis Dim 128" style="background:#ffffff;padding:4px;max-height:245px;object-fit:contain;" />
<span><strong>Schritt 2 (Item2Vec, Beispielwerte):</strong> <em>Blinding Lights</em> und <em>Midnight City</em> erhalten ähnliche 128-D-Vektoren [@barkan2016item2vec].</span>
</div>
</div>

> **Aha-Moment:** Keine einzige der 128 Spalten wurde von einem Menschen benannt oder ausgefüllt; der gesamte Vektorraum entsteht unüberwacht aus gemeinsamem Playlist-Auftreten!
<!-- notes -->
Links zeigen, wie Blinding Lights sowohl in Playlist #1 (Late Night) als auch in Playlist #4 (Synthwave, zusammen mit Midnight City) auftaucht. Rechts in der 128-D-Tabelle (explizit als illustrative Beispielwerte gekennzeichnet) vergleichen: Zeile 1 (Blinding Lights: 0.428, -0.105, +0.891) und Zeile 2 (Midnight City: 0.395, -0.112, +0.844) liegen fast aufeinander, während Sweet Child O' Mine (-0.712, +0.540) weit entfernt liegt.
:::

**Schritt 3 (Vorfilterung über K-Means-Clustering) & Schritt 4 (Millisekunden-Empfehlung per ANN):**
Selbst mit fertigen 128-D-Vektoren wäre eine exakte Abstandsberechnung zwischen Ihrem gerade gehörten Lied und **allen 100 Millionen Katalog-Songs** bei Millionen gleichzeitigen Nutzern viel zu rechenintensiv. Deshalb unterteilt **K-Means** den 128-dimensionalen Vektorraum offline in tausende grobe Nachbarschafts-Cluster (die der Mensch zur Kontrolle per t-SNE oder UMAP in 2D sichtbar machen kann, siehe links). Hört eine Studentin nun *Blinding Lights* (roter Stern rechts), muß die **Approximate-Nearest-Neighbor-Suche (ANN)** zur Laufzeit nur noch das zugehörige lokale Cluster (und ggf. ein bis zwei angrenzende Nachbarcluster) durchsuchen und liefert in wenigen Millisekunden die engsten Vektornachbarn (*Starboy*, *Midnight City*, *Resonance*) als nächste Wiedergabevorschläge:

:::slides-and-book{minutes="3" subtitle="Case Study Spotify · Schritt 3 & 4"}
#### Schritt 3 & 4: K-Means-Vorfilterung & Echtzeit-Suche (ANN)
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-spotify-schritt3.png" alt="Schritt 3 Clustering im Vektorraum als vereinfachte 2D-t-SNE-Projektion mit drei klar getrennten Stimmungs-Clustern Lo-Fi/Study oben, Synthwave/Pop rechts und Classic Rock unten links" style="background:#ffffff;padding:4px;max-height:245px;object-fit:contain;" />
<span><strong>Schritt 3 (K-Means-Index):</strong> Teilt Millionen Songs in tausende Cluster (2D-Darstellung per t-SNE [@vandermaaten2008tsne]).</span>
</div>
<div class="ml-img-card">
<img src="/figures/03-orig-spotify-schritt4.png" alt="Schritt 4 Empfehlung via Nearest Neighbors: Um den aktuellen Song Blinding Lights als roter Stern spannt sich ein lokaler Suchradius, der Starboy, Midnight City und Resonance als nächste Nachbarn findet" style="background:#ffffff;padding:4px;max-height:245px;object-fit:contain;" />
<span><strong>Schritt 4 (ANN-Abruf):</strong> Findet im lokalen Cluster in Millisekunden die nächsten Nachbarn (illustrative 2D-Sicht).</span>
</div>
</div>

> **Technischer & wirtschaftlicher Hebel:** Kein manuelles Tagging, Millisekunden-Latenz dank K-Means-Vorfilterung und ein starker **Netzwerkeffekt**: Je mehr Playlists Nutzer erstellen, desto präziser werden die Embeddings!
<!-- notes -->
Links betonen: Das Clustering läuft im echten 128-D-Raum (nicht auf dem 2D-t-SNE-Bild, das dient nur uns Menschen zur Anschauung!). Rechts zeigen: Statt 100 Millionen Abstände zu rechnen, prüft ANN nur wenige tausend Kandidaten rund um das passende Clusterzentrum und antwortet in unter 20 Millisekunden.
:::

*(Ausblick auf das reale Gesamtsystem: Um selbst einen funkelnagelneuen Song zu empfehlen, der noch in **gar keiner** Playlist liegt, kombiniert Spotify diese Playlist-Embeddings zusätzlich mit Audio-Spektrogramm-Netzen aus **Vorlesung 8** sowie einem überwachten Ranking-Modell aus **Akt II & III**, das im zweiten Schritt Ihre persönliche Skip- und Hörhistorie einrechnet.)*

### Teil 2: Hands-on-Fallstudie auf dem UCI Online Retail Datensatz

Gehen wir von der Streaming-Plattform direkt in die klassische Unternehmenspraxis eines mittelständischen Online-Händlers. Der frei unter **CC BY 4.0** veröffentlichte **UCI Online Retail Datensatz** von **Daqing Chen** [@chen2015onlineretail] enthält **541.909 reale Bestellpositionen** eines britischen Geschenkartikel-Versenders aus den Jahren 2010/2011. An diesem einzigen Datensatz sehen Sie exemplarisch, wie eng **Data Cleaning (Vorlesung 2)** und **alle unüberwachten Verfahren (Vorlesung 3)** in der Praxis ineinandergreifen:

1. **Datenbereinigung vor dem Modellieren:** Ein erster Blick mit `df.isna().sum()` und in die Rechnungsnummern `InvoiceNo` offenbart drei typische Rohdaten-Hürden: **9.288 Zeilen** beginnen mit dem Buchstaben `C` (stornierte Bestellungen / *Cancellations*), bei **1.454 Zeilen** fehlt die Artikelbeschreibung `Description`, und bei **135.080 Zeilen** (Gastbestellungen) fehlt die `CustomerID`. Würden Sie Stornos mit negativen Mengen ungeprüft in ein Umsatz-Clustering schicken, entstünden unsinnige Geistergruppen!
2. **Kundensegmentierung per RFM & K-Means ($n = 4.338$ Kunden):** Für alle bereinigten Käufe mit bekannter Kundennummer aggregieren wir pro Kunde drei bewährte Verhaltenskennzahlen (*RFM-Modell*): **Recency** (Tage seit dem letzten Einkauf), **Frequency** (Anzahl Bestellungen) und **Monetary** (Gesamtumsatz in £). Weil Bestellhäufigkeit und Umsatz extrem rechtsschief verteilt sind (Median `674,50 £`, Maximum `280.206 £`!), wenden wir zuerst eine `log1p`-Transformation, anschließend den `StandardScaler` und danach **K-Means mit $k = 4$** an:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X_rfm = np.column_stack([
    rfm["Recency"],
    np.log1p(rfm["Frequency"]),
    np.log1p(rfm["Monetary"]),
])
X_rfm_scaled = StandardScaler().fit_transform(X_rfm)
rfm["Segment"] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X_rfm_scaled)
```

Erst nach dem Clustering inspizieren wir die vier Gruppenprofile und vergeben sprechende Namen. Das Ergebnis enthüllt eine massive wirtschaftliche Konzentration:

:::slides-and-book{minutes="3" subtitle="Case Study Teil 2 · Kundensegmentierung"}
#### 4.338 reale Online-Shop-Kunden mit K-Means in vier RFM-Segmente teilen

![Zweigeteilte Auswertung auf 4.338 Kunden des UCI Online Retail Datensatzes: Links Streudiagramm Recency in Tagen gegen logarithmischen Gesamtumsatz mit vier farblich getrennten Segmenten Stammkunden, Solide Käufer, Gelegenheitskäufer und Abgewandert; rechts Balkendiagramm der Umsatzanteile, in dem die 714 Stammkunden allein 65 Prozent des Gesamtumsatzes erwirtschaften](/figures/03-retail-rfm.png)

*Abbildung 10: K-Means-Segmentierung ($k = 4$, nach Log-Transformation & z-Score-Skalierung) auf 4.338 Kunden des UCI Online Retail Datensatzes [@chen2015onlineretail].*

> **Geschäftserkenntnis:** Lediglich **714 Stammkunden (16,5 % der Kundenbasis)** erwirtschaften **65 % des gesamten Jahresumsatzes**, während **1.624 abgewanderte Einmalkäufer (37 %)** nur 6 % beitragen!
<!-- notes -->
Hier sieht jeder sofort, wie aus dem abstrakten K-Means-Algorithmus harte Unternehmenssteuerung wird: Ohne Skalierung und Log-Transformation hätte K-Means nur 5 Großhändler in ein Cluster gesteckt und 4.333 Kunden in einen einzigen Klumpen geworfen. Sauber skaliert schält K-Means vier klar handhabbare Kundengruppen heraus.
:::

3. **Großhändler-Anomalien & Warenkorbregeln im selben Datensatz:** Wenden wir zusätzlich **Isolation Forest** (`contamination=0.01`) auf die 4.338 Kundenprofile an, isoliert der Algorithmus genau **44 extreme B2B-Wiederverkäufer** mit bis zu über 200 Bestellungen und sechsstelligen Jahresumsätzen (Abbildung 11 links), die völlig andere Konditionen benötigen als Privatkunden. Und gruppieren wir die britischen Einzelrechnungen per `groupby(['InvoiceNo', 'Description'])` zu booleschen Warenkörben (`True`/`False`), deckt der **Apriori-Algorithmus** (`min_support=0.02`) **76 belastbare Produktregeln** mit Lift-Werten bis über **22** auf (Abbildung 11 rechts, z. B. zusammengehörige Teetassen- und Gebäckdosen-Serien, die im Shop direkt als Set angeboten werden können):

:::slides-and-book{minutes="3" subtitle="Case Study Teil 2 · Anomalien & Warenkörbe"}
#### Großhändler-Anomalien & 76 Warenkorbregeln im UCI Online Retail Datensatz
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-retail-anomalien.png" alt="Log-Log-Streudiagramm Anzahl Bestellungen gegen Gesamtumsatz für 4.338 Online-Retail-Kunden: Isolation Forest markiert 44 extreme Großbesteller oben rechts und oben links in Gelb" />
<span><strong>Anomalieerkennung (1 %):</strong> Isolation Forest trennt 44 extreme B2B-Großkunden vom regulären Privatkundengeschäft [@liu2008isolation].</span>
</div>
<div class="ml-img-card">
<img src="/figures/03-retail-regeln.png" alt="Streudiagramm von 76 gefundenen UK-Assoziationsregeln mit Support auf der X-Achse, Confidence bis 0,90 auf der Y-Achse und farblich codiertem Lift bis über 22,5" />
<span><strong>Warenkorbanalyse (UK):</strong> 76 Apriori-Regeln ab 2 % Support mit hohem Lift bis &gt; 22 für gezieltes Cross-Selling [@agrawal1993association].</span>
</div>
</div>

> **Gesamtbild:** Auf ein und demselben Rohdatensatz liefert Data Cleaning saubere Käufe, *K-Means* die Kundenstrategie, *Isolation Forest* die B2B-Sonderfälle und *Apriori* die konkreten Produktempfehlungen!
<!-- notes -->
Beide Seiten kurz kontrastieren: Links oben links sieht man übrigens auch zwei gelbe Punkte mit nur 1 bzw. 2 Bestellungen, aber fast 100.000 £ Umsatz: klassische B2B-Sonderbestellungen oder Abrechnungs-Ausreißer, die ein Key-Account-Manager sofort prüfen sollte!
:::

---

## Zusammenfassung und Ausblick

*Stufe 1 bis 3: Kritische Einordnung, Selbsttest und Perspektive*

### Entdecken, nicht beweisen: Stärken und Grenzen des unüberwachten Lernens

Ziehen wir am Ende von **Akt I (Grundlagen: Daten & Muster)** eine nüchterne Bilanz. In älteren Praxisleitfäden liest man mitunter, unüberwachtes Lernen sei „besonders einfach anwendbar", weil man sich das mühsame Beschriften von Trainingsdaten spare. Das Gegenteil ist richtig: **Gerade weil die richtige Antwort $y$ fehlt, verlangt unüberwachtes Lernen besonders viel methodische Sorgfalt.** Ein überwachtes Modell in Vorlesung 4 wird Ihnen erbarmungslos in Euro oder Prozent anzeigen, wie stark seine Vorhersage danebenliegt; K-Means hingegen gibt *immer* bunt eingefärbte Gruppen aus, selbst auf reinem Zufallsrauschen oder unskalierten Hausnummern!

:::slides-only{minutes="3" subtitle="Kritische Bilanz"}
### Entdecken, nicht beweisen: Stärken & Preis des unüberwachten Lernens
<div class="ml-cols">
<div class="ml-card">
<strong>Wo unüberwachtes Lernen glänzt</strong>
<ul>
<li><strong>Keine Labels nötig:</strong> Sofort einsetzbar auf unbeschrifteten Rohdaten, Logs und Playlists.</li>
<li><strong>Entdeckt Unbekanntes:</strong> Findet neue Betrugsmuster, versteckte Segmente und latente Stimmungen.</li>
<li><strong>Komprimiert Kataloge:</strong> Embeddings &amp; Cluster machen Millionen Objekte in Millisekunden durchsuchbar.</li>
</ul>
</div>
<div class="ml-card">
<strong>Welchen Preis Sie dafür zahlen</strong>
<ul>
<li><strong>Hohe Abhängigkeit von Vorarbeit:</strong> Skalierung, Ausreißer, Distanzmaß und <em>k</em> verändern das Ergebnis massiv.</li>
<li><strong>Keine objektive „Wahrheit“:</strong> SSE &amp; Silhouette geben Hinweise, ersetzen aber keinen Test am echten Geschäftsziel.</li>
<li><strong>Keine Erklärung ab Werk:</strong> Namen, Kausalität und Maßnahmen müssen Menschen ableiten [@james2023islp].</li>
</ul>
</div>
</div>

> **Leitsatz zum Abschluß von Akt I:** Unüberwachtes Lernen liefert strukturierte **Hypothesen und Repräsentationen**, keine fertigen Beweise!
<!-- notes -->
Diese Gegenüberstellung schärft das kritische Urteilsvermögen: „Einfach aufrufen" (.fit_predict) dauert in Python eine Sekunde; beurteilen, ob die gefundenen Cluster stabil, fair und geschäftlich nützlich sind, ist die eigentliche Kunst.
:::

### Praxis-Checkliste: 5 Regeln für jedes unüberwachte Projekt

| Prüfpunkt | Warum er unverzichtbar ist | Typischer Anfängerfehler |
|---|---|---|
| **1. Erst Ausreißer prüfen, dann skalieren** | Extreme Meßfehler verzerren Mittelwert $\bar{x}_j$, Standardabweichung $s_j$ und jedes K-Means-Zentrum. | Ungereinigte, unskalierte Rohspalten direkt in `KMeans().fit()` übergeben. |
| **2. Mehrere $k$ & Zufallsstarts vergleichen** | Ellbogen, Silhouette und Stabilität über verschiedene Seeds zeigen, ob überhaupt reale Gruppenstruktur vorliegt. | Das erstbeste $k$ wählen und glatte Grenzen für Naturgesetze halten. |
| **3. Formannahme hinterfragen** | K-Means erkennt nur konvexe („kugelige") Wolken; bei Ketten, Geodaten oder Rauschen `DBSCAN` testen. | K-Means blind auf geografische Koordinaten oder Zeitverläufe anwenden. |
| **4. 2D-Projektionen nur lokal deuten** | t-SNE und UMAP zeigen Nachbarschafts-Inseln, verzerren aber Inselgrößen und globale Zwischenräume. | Auf einem 2D-t-SNE-Plot Abstände abmessen oder darauf K-Means trainieren. |
| **5. Warenkorbregeln nach Lift filtern** | Hohe *Confidence* entsteht oft allein durch allgegenwärtige Bestseller oder Versandgebühren (`POSTAGE`). | Regeln ausschließlich nach *Confidence* sortieren und Trivialitäten empfehlen. |

### Selbsttest und Übungen

Prüfen Sie Ihr Verständnis entlang der drei Schwierigkeitsstufen:

- **Stufe 1 (Verständnis):**
  1. Was unterscheidet **unüberwachtes Lernen** grundlegend von überwachtem Lernen, und warum kann ein Smartphone Gesichter zwar automatisch gruppieren, aber nicht von selbst benennen?
  2. Warum dominiert auf den unskalierten Kreditdaten das Monatseinkommen zu **99,9 %** den euklidischen Abstand, und wie behebt die **z-Score-Standardisierung** dieses Problem?
  3. Erklären Sie am `POSTAGE`-Beispiel aus dem Online-Retail-Datensatz, warum eine Assoziationsregel mit **95,8 % Confidence** trotzdem praktisch nutzlos sein kann und welche Kennzahl den Irrtum aufdeckt.
- **Stufe 2 (Anwendung):**
  4. Öffnen Sie das interaktive Experiment (`03_clustering_skalierung.py`) im Abschnitt *Detaillierung*. Stellen Sie $k = 4$ ein, lassen Sie K-Means einmal **ohne** und einmal **mit** Skalierung bis zum Ende laufen und vergleichen Sie die Clustergrößen sowie die Form der Gruppen im Streudiagramm. Wechseln Sie anschließend auf Reiter 2 (*Isolation Forest*) und vergleichen Sie `2 %` mit `12 %` erwartetem Anomalie-Anteil.
  5. Welches unüberwachte Verfahren wählen Sie jeweils und warum: (a) GPS-Standorte von Leihrollern in einer Stadt entlang gewundener Uferstraßen gruppieren und falsch abgestellte Einzelroller im Park als Rauschen markieren; (b) 10.000 Sensormessungen einer Turbine ohne vorherige Schadensbeispiele auf plötzliche Fehlfunktionen überwachen; (c) 50 stark korrelierte Fragebogen-Items einer psychologischen Studie linear auf drei Hauptfaktoren verdichten?
- **Stufe 3 (Vertiefung & kritische Systemanalyse):**
  6. Ein Datenanalyst projiziert 50.000 Kundenprofile mit 80 Spalten per **t-SNE** auf zwei Dimensionen, führt anschließend auf diesen zwei t-SNE-Koordinaten **K-Means mit $k = 5$** aus und berichtet dem Vorstand: *„Gruppe A und Gruppe B liegen im Plot doppelt so weit auseinander wie Gruppe A und C; außerdem ist Gruppe D vom Durchmesser her unser homogenstes Segment."* Benennen Sie **drei methodische Fehler** in dieser Argumentation und schlagen Sie eine saubere Pipeline vor.

:::vertiefung{title="Lösungshinweise zum Selbsttest"}
1. **Unüberwacht vs. überwacht & Foto-App:** Im unüberwachten Lernen existieren nur Eingabemerkmale $X$ ohne Zielwerte $y$. Die Foto-App berechnet für jedes Gesicht ein hochdimensionales Embedding und faßt nahe Vektoren zu Clustern (`Person 1`, `Person 2`) zusammen; welcher reale Name zu `Person 1` gehört, steckt nicht in den Pixeln und muß erst vom Menschen als Etikett ergänzt werden.
2. **99,9 % Einkommensdominanz & z-Score:** Weil im euklidischen Abstand Differenzen quadriert werden ($\Delta \text{Einkommen}^2 \approx 2.000^2 = 4.000.000$ vs. $\Delta \text{Kredit}^2 \approx 100^2 = 10.000$), übertönt die Spalte mit den größeren Zahlenwerten alle anderen. Die z-Score-Standardisierung $z_{i,j} = (x_{i,j} - \bar{x}_j)/s_j$ bringt jede Spalte auf Mittelwert $0$ und Standardabweichung $1$, so daß Abweichungen fair in Standardabweichungen gemessen werden.
3. **Confidence-Falle (`POSTAGE`):** `Confidence(A -> B) = P(B | A)` mißt nur, wie oft `POSTAGE` auftritt, *wenn* `Snack Boxes` gekauft wurden (95,8 %). Da `POSTAGE` aber bereits in 81,8 % *aller* deutschen Bestellungen enthalten ist, lag die Grundwahrscheinlichkeit vorher schon fast genauso hoch. Erst der **Lift** $= 0{,}958 / 0{,}818 = 1{,}17$ (nahe $1{,}0$) deckt auf, daß fast keine zusätzliche Kaufaffinität vorliegt.
4. **Interaktives Experiment:** Ohne Skalierung bei $k = 4$ entstehen vier rein vertikale Einkommensbänder (mit einer sehr großen Gruppe links und einer winzigen rechts). Mit aktivierter Standardisierung teilen sich auch mittlere Einkommen sauber in niedrige vs. hohe Kreditsummen auf. In Reiter 2 schneidet der Regler exakt die eingestellten `2 %` (~12 Punkte) bzw. `12 %` (~74 Punkte) der kürzesten Pfadlängen ab: Die Zahl der markierten Ausreißer folgt direkt Ihrer Vorgabe `contamination`.
5. **Verfahrenswahl:** (a) **DBSCAN**, weil Uferstraßen nicht-konvexe, langgezogene Formen bilden und Einzelroller im Park als Rauschen (`-1`) erkannt werden sollen; (b) **Isolation Forest**, weil er schnell in vielen Dimensionen seltene Abweichungen ohne gelabelte Schadenshistorie isoliert; (c) **Hauptkomponentenanalyse (PCA)** nach Standardisierung, weil sie korrelierte Variablen linear entlang maximaler Varianz auf wenige orthogonale Hauptachsen komprimiert.
6. **Drei Fehler der t-SNE-Pipeline:** (1) *Globale Abstände überinterpretiert:* In t-SNE sind große Zwischenräume zwischen getrennten Inseln nicht metrisch vergleichbar („doppelt so weit" ist falsch). (2) *Inselgröße überinterpretiert:* t-SNE gleicht lokale Dichten künstlich an; der optische Durchmesser verrät nicht die wahre Streuung eines Segments. (3) *Clustering auf 2D-t-SNE:* t-SNE kann durch Zufallsrauschen und den `perplexity`-Parameter Schein-Inseln erzeugen. *Saubere Pipeline:* Merkmale sinnvoll transformieren und mit `StandardScaler` skalieren $\rightarrow$ ggf. moderate lineare Vorverdichtung mit **PCA** (z. B. auf 15–20 Hauptkomponenten mit > 90 % erklärter Varianz) $\rightarrow$ **K-Means / DBSCAN** in diesem Raum berechnen und mit Silhouette + Fachprofilen validieren $\rightarrow$ t-SNE/UMAP erst *ganz am Ende* ausschließlich zur 2D-Visualisierung einfärben.
:::

### Ausblick (über Vorlesungsniveau hinaus)

Zwei moderne Entwicklungen haben die Grundideen dieser Vorlesung zum Motor der heutigen KI-Revolution gemacht:
- **Self-Supervised Learning & Contrastive Embeddings:** Große Sprachmodelle (VL 10) und moderne Bild-Text-Modelle wie *CLIP* starten ihr Training nicht mit Millionen teurer Hand-Labels, sondern wandeln unbeschriftete Rohdaten in Milliarden kleiner Lücken- oder Nachbarschaftsaufgaben um (*„Welches Wort folgt im Kontext?"*, *„Welches Bild und welche Bildunterschrift gehören im Embedding-Raum eng zusammen?"*). Das ist die direkte Skalierung des *Word2Vec*- und *Item2Vec*-Prinzips auf tiefe Transformer-Architekturen.
- **Vektordatenbanken (*Vector Databases*) & Retrieval-Augmented Generation (RAG):** Weil sich heute nicht nur Songs, sondern ganze Fachbücher, PDFs, Verträge und Bilder als hochdimensionale Embeddings speichern lassen, nutzen moderne Unternehmens-KI-Systeme genau dieselbe **Approximate-Nearest-Neighbor-Suche** wie Spotify (z. B. *HNSW*-Graphen oder produktquantisierte K-Means-Indizes in *FAISS*, *pgvector* oder *Qdrant*), um einem Sprachmodell in Millisekunden die relevantesten Textpassagen herauszusuchen (**Vorlesung 11**).

Damit schließen wir **Akt I (Grundlagen: Daten & Muster)** ab. In **Vorlesung 4 (Überwachtes Lernen I: Regression, Verlustfunktionen & Gradient Descent)** schlagen wir das nächste große Kapitel auf: Was wird möglich, wenn wir zu unseren Merkmalen $X$ tatsächlich die **wahre Zielgröße $y$ kennen** (etwa Immobilienpreise, Umsätze oder Diagnosen), und über welchen universellen Mechanismus *lernt* eine Maschine aus ihren eigenen Vorhersagefehlern?

:::slides-only{minutes="3" subtitle="Ausblick & Start in Akt II"}
### Ausblick & Nächste Woche (Vorlesung 4: Überwachtes Lernen I)
<div class="ml-cols">
<div class="ml-card">
<strong>Über Vorlesungsniveau hinaus</strong>
<ul>
<li><strong>Self-Supervised Learning:</strong> Skaliert das Kontext-Prinzip von Word2Vec/Item2Vec auf heutige Sprach- und Bild-Foundation-Models (VL 10).</li>
<li><strong>Vektordatenbanken (FAISS, HNSW):</strong> Dieselbe Millisekunden-Nachbarschaftssuche wie bei Spotify treibt heute <em>RAG-Wissenssysteme</em> an (VL 11).</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche: Start in Akt II!</strong>
<ul>
<li><strong>Von <em>X</em> zu (<em>X</em>, <em>y</em>):</strong> Erstmals kennt der Algorithmus die richtige Antwort (z. B. echte Miet- oder Hauspreise).</li>
<li><strong>Verlustfunktionen (Loss):</strong> Wie mißt ein Modell seinen eigenen Vorhersagefehler?</li>
<li><strong>Gradient Descent:</strong> Der universelle Lernmechanismus hinter fast jedem ML- und Deep-Learning-Modell!</li>
</ul>
</div>
</div>

> **Nächste Woche (Vorlesung 4):** Wie *lernt* ein Modell überhaupt aus Fehlern? Wir öffnen den Motorraum des überwachten Lernens!
<!-- notes -->
Akt I rund abschließen: VL 01 hat den Systemrahmen gespannt, VL 02 das menschliche Datenhandwerk gelegt, VL 03 gezeigt, wie Maschinen ohne Labels Struktur und Embeddings finden. Ab VL 04 (Akt II) lernen Maschinen gezielt Vorhersagen anhand bekannter Zielwerte y!
:::

---

## Literatur und weitere Links

### Verifizierte Quellen (IEEE)

<!-- bibliography -->

**Leseempfehlungen zur Einordnung:**
- **Lehrbuch-Einstieg (Open Access):** *James, Witten, Hastie, Tibshirani & Taylor (2023, ISLP, Kapitel 12: Unsupervised Learning)* [@james2023islp] erklärt PCA, K-Means und hierarchisches Clustering mit klaren Python-Beispielen und ist auf `statlearning.com` kostenlos abrufbar.
- **Klassiker zu Clustering & Gütemaßen:** *Lloyd (1982)* [@lloyd1982kmeans] und *MacQueen (1967)* [@macqueen1967kmeans] sind die beiden Ursprungspublikationen zu K-Means; *Arthur & Vassilvitskii (2007)* [@arthur2007kmeanspp] begründen die heute übliche `k-means++`-Initialisierung; *Thorndike (1953)* [@thorndike1953elbow] legte den Grundstein der Ellbogen-Heuristik, *Rousseeuw (1987)* [@rousseeuw1987silhouettes] führte die Silhouetten-Analyse ein, und *Ester et al. (1996)* [@ester1996dbscan] präsentierten DBSCAN für beliebig geformte Cluster mit Rauschen.
- **Anomalieerkennung, Projektion, Embeddings & Warenkörbe:** *Liu, Ting & Zhou (2008)* [@liu2008isolation] ist das überraschend leicht lesbare Originalpaper zum Isolation Forest; *Pearson (1901)* [@pearson1901pca], *van der Maaten & Hinton (2008)* [@vandermaaten2008tsne] und *McInnes, Healy & Melville (2018)* [@mcinnes2018umap] bilden das Fundament für PCA, t-SNE und UMAP; *Mikolov et al. (2013)* [@mikolov2013word2vec], *Barkan & Koenigstein (2016)* [@barkan2016item2vec] und *Chen et al. (2018)* [@chen2018spotify] zeigen den Weg von Wort- zu Song-Embeddings; *Agrawal, Imieliński & Swami (1993)* [@agrawal1993association] begründeten die Warenkorbanalyse (erprobt auf *Chens UCI Online Retail Datensatz* [@chen2015onlineretail]), und *Keegan & Eastwood (2023)* [@keegan2023xandr] dokumentieren am Xandr-Fall die gesellschaftliche Kehrseite automatischer Profilbildung.

### Weitere Links

- [Visualizing K-Means Clustering (Naftali Harris)](https://www.naftaliharris.com/blog/visualizing-k-means-clustering/): Interaktiver Simulator, in dem Sie Startzentren selbst setzen und K-Means auf verschiedensten Punktformen beobachten können.
- [Visualizing DBSCAN Clustering (Naftali Harris)](https://www.naftaliharris.com/blog/visualizing-dbscan-clustering/): Anschauliche Live-Animation, wie Radius `eps` und `minPoints` dichtebasierte Cluster Schritt für Schritt wachsen lassen.
- [How to Use t-SNE Effectively (Distill.pub)](https://distill.pub/2016/misread-tsne/): Herausragender interaktiver Fachartikel dazu, warum Clustergrößen und Abstände in t-SNE täuschen können.
- [Embedding Projector (Google / TensorFlow)](https://projector.tensorflow.org/): Interaktiver 3D-Explorer im Browser, mit dem Sie echte Wort- und Bild-Embeddings per PCA, t-SNE und UMAP drehen und nach nächsten Nachbarn durchsuchen können.
- [UCI Machine Learning Repository: Online Retail Dataset (CC BY 4.0)](https://archive.ics.uci.edu/dataset/352/online+retail): Offizielle Datensatz-Seite unserer E-Commerce-Fallstudie.
