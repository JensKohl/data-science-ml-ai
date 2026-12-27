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

In [Vorlesung 02](/02-grundlagen-data-science/) lag die gesamte Detektivarbeit noch beim Menschen: Sie haben Rohdaten bereinigt, Kennzahlen geprüft, Diagramme entworfen und Hypothesen von Hand formuliert sowie getestet. Sobald ein Datensatz jedoch nicht mehr fünfzehn Spalten und einige tausend Zeilen umfaßt, sondern hundert Millionen Musikstücke, Millionen täglicher Kreditkartenzahlungen oder tausende hochauflösende Sensormerkmale, stößt die rein manuelle Suche an eine harte Grenze. Niemand kann hundert Millionen Lieder anhören und von Hand in Stimmungen sortieren, und keine Bank kann vorab jede erdenkliche neue Betrugsmasche als beschriftetes Trainingsbeispiel bereithalten.

Genau an dieser Schwelle beginnt das **unüberwachte Lernen (*Unsupervised Learning*)**. Zum ersten Mal in diesem Kurs übernimmt der **Algorithmus selbständig** die Suche nach verborgenen Strukturen in den Daten, und zwar **ohne vorgegebene Zielwerte (*Labels* $y$)**. Sie übergeben dem Verfahren lediglich die beobachteten Merkmale $X$ und stellen ihm eine strukturelle Frage: *Welche Beobachtungen ähneln einander so stark, daß sie eine Gruppe bilden? Welche einzelnen Datenpunkte fallen völlig aus dem Rahmen? Und wie lassen sich komplexe Objekte wie Lieder, Warenkörbe oder Texte als Punkte im Raum darstellen, so daß rechnerische Nähe inhaltlicher Ähnlichkeit entspricht?*

Im Alltag begegnen Ihnen unüberwachte Verfahren beinahe stündlich:
- **Musik- und Medienempfehlungen:** Wenn Spotify Ihnen montags in *Discover Weekly* Lieder vorschlägt, die genau zu Ihrer Lern- oder Laufstimmung passen, obwohl kein Redakteur diese Titel je gemeinsam verschlagwortet hat, stecken dahinter **Embeddings** und **Clusterverfahren** auf Millionen öffentlicher Playlists [@chen2018spotify; @barkan2016item2vec].
- **Betrugs- und Störungserkennung:** Wenn Ihre Bank eine ungewöhnliche Abbuchung um 3:14 Uhr nachts aus einem fremden Land sofort blockiert, hat häufig eine **Anomalieerkennung** angeschlagen, die Abweichungen vom normalen Zahlungsmuster erkennt, ohne genau diesen Betrugsfall je zuvor gesehen zu haben [@liu2008isolation].
- **Foto-Mediatheken auf dem Smartphone:** Ihre Galerie gruppiert tausende Bilder automatisch nach denselben Gesichtern oder Orten, noch bevor Sie irgendeinen Namen eingetippt haben. Der Algorithmus findet die Gruppen; erst den Namen (*„Oma“*, *„Urlaub Lissabon“*) vergeben Sie als Mensch.
- **Online-Handel und Warenkörbe:** Hinweise wie *„Kunden, die diesen Artikel kauften, kauften auch …“* entspringen historisch dem unüberwachten Lernen von **Assoziationsregeln** auf Millionen Kassenzetteln [@agrawal1993association].
- **Automatische Werbe- und Verhaltensprofile im Web:** Dieselbe Gruppierungslogik wird im Hintergrund der Werbeindustrie genutzt, um Internetnutzer anhand ihres Surf- und Kaufverhaltens ohne ihr Wissen in feingliedrige Zielgruppen einzusortieren [@keegan2023xandr].

:::slides-only{minutes="3" subtitle="Motivation & Alltagsrelevanz"}
### Vom Menschen zur Maschine: Wo unüberwachtes Lernen Ihren Alltag prägt
- **Brücke aus VL 02:** Dort suchte der *Mensch* von Hand nach Mustern; ab heute sucht der **Algorithmus selbständig** ohne vorgegebene Zielwerte (*Labels* $y$).
- **Wo Ihnen unüberwachte Verfahren täglich begegnen:**
  - **Spotify & Streaming:** Gruppiert > 100 Mio. Songs nach Hörstimmungen statt starren Genres [@chen2018spotify].
  - **Banken & IT-Sicherheit:** Blockiert ungewöhnliche Buchungen oder Angriffe als *Anomalien* [@liu2008isolation].
  - **Smartphone-Fotos:** Sortiert Gesichter in Gruppen, noch bevor Sie einen Namen vergeben.
  - **E-Commerce & Ad-Tech:** Findet Warenkörbe [@agrawal1993association] und bildet automatische Nutzersegmente [@keegan2023xandr].

> **Kernidee:** Unüberwachtes Lernen komprimiert unbeschriftete Rohdaten selbständig in Gruppen, Ausreißer und Nachbarschaften; die Deutung bleibt beim Menschen.
<!-- notes -->
Den Übergang von Vorlesung 2 zu Vorlesung 3 klar markieren: In VL 2 haben wir als Menschen Plots gelesen; heute übergeben wir dem Computer erstmals Rohdaten ohne richtige Antwort (kein y) und lassen ihn Struktur entdecken. Das Smartphone-Foto-Beispiel macht sofort greifbar, was „ohne Label“ heißt: Die App erkennt, daß 80 Fotos dasselbe Gesicht zeigen, weiß aber nicht, wie die Person heißt.
:::

### Gesellschaftlicher Realitätscheck: Der Xandr-Datensatz und Ihre Privatsphäre

Wie mächtig und zugleich heikel automatische Segmentierung im Alltag wirkt, zeigte im Juni 2023 eine vielbeachtete Untersuchung der Datenjournalisten **Jon Keegan und Joel Eastwood** bei *The Markup* [@keegan2023xandr]:
- **Was passiert dabei genau mit Ihren Daten?** Beim alltäglichen Surfen, Suchen, Streamen oder Einkaufen sammeln Tracking-Pixel, Werbe-IDs und kommerzielle Datenhändler (wie *Nielsen Marketing Cloud / eXelate*) fortlaufend scheinbar harmlose Einzelspuren: besuchte Webseiten, Suchbegriffe, App-Nutzungszeiten, Standorte und Kartenkäufe. Automatisierte Regeln, Ähnlichkeitsmodelle (*Lookalike Audiences*) und Clusterverfahren bündeln Personen mit ähnlichen Verhaltensmustern im Hintergrund zu vermarktbaren Käuferprofilen.
- **Was kam bei der Untersuchung heraus?** In einer öffentlich erreichbaren internen Segment-Tabelle der zu Microsoft gehörenden Werbeplattform **Xandr** stießen die Journalisten auf über **650.000 kaufbare Zielgruppen-Segmente** (einen Originalauszug zeigt Abbildung 1). Neben alltäglichen Interessen wie Automarken oder Browser-Vorlieben fanden sich hochsensible Kategorien wie *„Heavy Purchasers of Pregnancy Tests“* (Häufigkäuferinnen von Schwangerschaftstests), Depressionsneigung, chronische Erkrankungen, ethnische Herkunft, Religion oder akute finanzielle Notlagen [@keegan2023xandr].
- **Warum ist das gefährlich?** Solche Profile werden in Echtzeit-Werbeauktionen (*Real-Time Bidding*) innerhalb von Millisekunden an Höchstbietende versteigert, ohne daß Betroffene davon wissen oder falsche Zuordnungen korrigieren können. Das öffnet dem gezielten Ausnutzen menschlicher Verwundbarkeit Tür und Tor, etwa durch überteuerte Kurzzeitkredite bei Finanznot, Glücksspielwerbung bei Suchtgefährdung, unbemerkte Preisdiskriminierung oder politisches Microtargeting.

Bereits im Dezember 2009 brachte der damalige Google-Vorstandschef **Eric Schmidt** in der CNBC-Dokumentation *Inside the Mind of Google* auf eine Frage zur Suchmaschinen-Privatsphäre eine Haltung auf den Punkt, die bis heute heftige Kritik von Datenschützern auslöst: *„If you have something that you don't want anyone to know, maybe you shouldn't be doing it in the first place.“* [@schmidt2009privacy]. Bürgerrechtsorganisationen wie die *Electronic Frontier Foundation (EFF)* hielten dem entgegen, daß Privatsphäre kein Versteck für Fehlverhalten ist, sondern ein Grundrecht zum Schutz vor asymmetrischer Macht und ungewollter Profilbildung; ein Thema, das wir in [Vorlesung 09 (Bias, Fairness & KI-Regulierung)](/09-explainable-ai-fairness/) systematisch vertiefen.

:::slides-and-book{minutes="3" subtitle="Gesellschaft & Datenschutz" title="Zielgruppen im Web: Der Xandr-Fall (2023)"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/03-orig-xandr-segmente.png" alt="Zugeschnittener und vergrößerter Auszug aus der geleakten Xandr-Segmentliste mit Spalten Data Provider Name, Segment ID und detaillierten Zielgruppen-Bezeichnungen von Nielsen Marketing Cloud" style="background:#ffffff;padding:2px;" />
<span><strong>Abbildung 1:</strong> Xandr-Segmentliste (J. Keegan &amp; J. Eastwood, <em>The Markup</em>, § 51 UrhG [@keegan2023xandr]): über 650.000 Zielgruppen-Segmente.</span>
</div>
<div class="ml-card">
<ul>
<li><strong>Profilbildung:</strong> Tracker, Apps &amp; Datenhändler (<em>Nielsen/eXelate</em>) bündeln Surf-, Standort- und Kaufspuren unbemerkt zu kaufbaren Profilen.</li>
<li><strong>Befund &amp; Risiko:</strong> <strong>650.000 Segmente</strong> (inkl. <em>Schwangerschaftstests, Depression, Krankheit, Finanznot</em> [@keegan2023xandr]) werden in Echtzeit versteigert (VL 09).</li>
<li><strong>Kontrast (E. Schmidt):</strong> <em>„If you have something that you don't want anyone to know…“</em> [@schmidt2009privacy] vs. Privatsphäre als Grundrecht.</li>
</ul>
</div>
</div>

> **Merksatz:** Dieselbe Gruppierungslogik, die Empfehlungen verbessert, kann aus beiläufigen Alltagsspuren intime Schwachstellen ableiten und kommerziell ausnutzen.
<!-- notes -->
Oben die Originaltabelle über die gesamte Folienbreite zeigen (Spalte Segment Name gut lesbar). Darunter in der kombinierten Box zuerst den Datenfluß erklären (Tracker → Datenhändler → Segment-ID) und dann klar benennen, warum das gefährlich ist: Wer als „depressionsgefährdet“ oder „hochverschuldet“ etikettiert wird, kann in Echtzeit-Werbeauktionen gezielt mit manipulativen oder räuberischen Angeboten adressiert werden.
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

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## Lernparadigmen & Ähnlichkeit als geometrischer Abstand
:::

### Wo steht unüberwachtes Lernen in der Landkarte des Machine Learning?

In [Vorlesung 01](/01-einfuehrung-und-uebersicht/) haben Sie die Kernthese dieses Kurses kennengelernt: *Machine Learning komprimiert Daten so, daß echte Struktur erhalten bleibt und Zufallsrauschen verworfen wird* [@schmidhuber2009compression; @domingos2012]. Innerhalb des maschinellen Lernens unterscheiden Lehrbücher wie *An Introduction to Statistical Learning (ISLP)* [@james2023islp] drei große Lernparadigmen danach, welches Rückmeldungssignal dem Algorithmus während des Trainings zur Verfügung steht:

1. **Unüberwachtes Lernen (*Unsupervised Learning*, Fokus dieser Woche):** Der Datensatz besteht ausschließlich aus Eingabemerkmalen $X = \{x_1, x_2, \dots, x_n\}$. Es existiert **keine** Spalte $y$ mit der „richtigen Lösung“ und keine Belohnung. Das Modell sucht eigenständig nach Kompression durch Gruppen, Dichte, Nachbarschaften oder gemeinsame Häufigkeiten.
2. **Überwachtes Lernen (*Supervised Learning*, [Vorlesung 04](/04-ueberwachtes-lernen-regression/) bis [Vorlesung 09](/09-explainable-ai-fairness/)):** Zu jedem Beispiel $x_i$ ist ein bekannter Zielwert $y_i$ gegeben, etwa ein tatsächlicher Verkaufspreis oder die ärztlich bestätigte Diagnose *krank / gesund*. Der Algorithmus lernt eine Vorhersagefunktion $f(X) \approx y$.
3. **Bestärkendes Lernen (*Reinforcement Learning*, [Vorlesung 13](/13-reinforcement-learning/)):** Ein Agent trifft fortlaufend Entscheidungen in einer Umgebung (z. B. beim Go-Spiel oder beim Nachtraining großer Sprachmodelle) und optimiert seine Strategie anhand zeitverzögerter Belohnungen (*Rewards*).

Innerhalb des unüberwachten Lernens begegnen Ihnen in Wissenschaft und Unternehmenspraxis vier eng verwandte Grundaufgaben, die Abbildung 2 zusammenfaßt:

:::slides-and-book{minutes="3" subtitle="Einordnung & Überblick" title="Die drei ML-Paradigmen & die vier Aufgaben des unüberwachten Lernens"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/03-unsupervised-ueberblick.drawio.svg" alt="Übersicht der drei Lernparadigmen im Machine Learning oben mit Hervorhebung des unüberwachten Lernens ohne Zielwerte y sowie darunter die vier Kernaufgaben A Clustering, B Anomalieerkennung, C Projektion und Embeddings sowie D Assoziationsregeln" />
<span class="ml-caption">Abbildung 2: Einordnung des unüberwachten Lernens (oben links) und seine vier praktischen Grundfragen in Vorlesung 03.</span>
</div>

> **Das Wichtigste in Kürze:** Ohne Zielvariable $y$ kann ein Algorithmus nichts „beweisen“; er strukturiert und komprimiert Daten über ein mathematisches Maß für **Ähnlichkeit**.
<!-- notes -->
Oben kurz die drei Paradigmen aus VL 01 in Erinnerung rufen (heute nur X, kein y; ab nächster Woche in Teil II kommt y dazu; in VL 13 der Reward). Unten die vier Säulen der heutigen Vorlesung ankündigen: Gruppen (Clustering), Ausreißer (Anomalieerkennung), kompakte Koordinaten (Dimensionsreduktion & Embeddings) und gemeinsame Warenkörbe (Assoziationsregeln).
:::

### Das Grundprinzip: Ähnlichkeit als geometrischer Abstand

Wie soll ein Computer ohne menschliches Vorwissen entscheiden, ob zwei Kreditanträge, zwei Supermarktkunden oder zwei Lieder „ähnlich“ sind? Die einfache Grundidee fast aller Verfahren lautet: **Wir fassen jede Zeile einer Datentabelle als Punkt in einem geometrischen Raum auf und messen den Abstand zwischen den Punkten.**

Haben Sie für jeden Kreditantrag zwei numerische Merkmale gemessen, etwa das monatliche Einkommen $x_{i,1}$ und die beantragte Kreditsumme $x_{i,2}$, dann besitzt jeder Antrag exakte Koordinaten $(x_{i,1}, x_{i,2})$ auf einer zweidimensionalen Ebene. Kommt ein drittes Merkmal wie das Alter hinzu, liegen die Punkte in einem dreidimensionalen Raum; bei 128 Merkmalen in einem 128-dimensionalen Raum. Auch wenn wir uns mehr als drei Dimensionen bildlich nicht mehr vorstellen können, bleibt die Abstandsrechnung unverändert der Satz des Pythagoras. Der **euklidische Abstand (*Euclidean Distance*)** zweier Datenpunkte $x_i$ und $x_l$ über $p$ Merkmale lautet:

$$d(x_i, x_l) = \sqrt{\sum_{j=1}^{p} (x_{i,j} - x_{l,j})^2}$$

Kleiner Abstand bedeutet rechnerisch „hohe Ähnlichkeit“, großer Abstand bedeutet „geringe Ähnlichkeit“. Genau in dieser scheinbar harmlosen Summenformel lauert jedoch die folgenreichste Fehlerquelle des gesamten unüberwachten Lernens: **Die Formel kennt keine Maßeinheiten.** Sie quadriert und addiert nackte Zahlen. Was passiert, wenn eine Spalte in Euro bis 80.000 gemessen wird und die zweite Spalte in Tausend Euro (oder Lebensjahren) nur von 10 bis 300 reicht? Genau das prüfen wir im ersten Schritt der Detaillierung an echten Daten.

:::slides-only{minutes="3" subtitle="Grundprinzip"}
### Ähnlichkeit heißt Abstand im Merkmalsraum
- **Jede Tabellenzeile wird ein Punkt:** Mit $p$ numerischen Merkmalen liegt jede Beobachtung $x_i = (x_{i,1}, \dots, x_{i,p})$ als Koordinate im $p$-dimensionalen Raum.
- **Standardmaß (Euklidischer Abstand):** Verallgemeinerter Satz des Pythagoras über alle $p$ Merkmale:
  $$d(x_i, x_l) = \sqrt{(x_{i,1} - x_{l,1})^2 + \dots + (x_{i,p} - x_{l,p})^2}$$
- **Kleiner Abstand** $\rightarrow$ hohe rechnerische Ähnlichkeit; **großer Abstand** $\rightarrow$ unähnlich.
- **Versteckte Gefahr:** Die Summenformel addiert nackte Zahlen ohne Rücksicht auf deren Maßeinheit!

> **Leitfrage für den nächsten Schritt:** Was passiert mit dem Abstand, wenn Merkmal 1 in Tausenden (Einkommen) und Merkmal 2 in Hunderten (Kreditsumme in Tsd.) gemessen wird?
<!-- notes -->
Anschaulich zeigen: Für den Menschen ist „2.000 Euro Einkommensunterschied“ und „150.000 Euro Kreditunterschied (als 150 in der Spalte gespeichert)“ sofort unterscheidbar. Für Pythagoras ist 2.000 quadriert gleich 4.000.000, während 150 quadriert nur 22.500 ergibt!
:::

---

## Detaillierung

*Stufe 2: Anwendung & Methodik (mit optionalen Stufe-3-Vertiefungen)*

:::slides-only{layout="section" minutes="0.5"}
# Clustering & Skalierung
## Wie Algorithmen ohne Labels Gruppen im Raum entdecken
:::

### Pflichtschritt vor Distanzverfahren: Merkmalsskalierung (Standardisierung)

Rechnen wir die Folgen unterschiedlicher Einheiten direkt am Einstiegsdatensatz `Loan_Data` [@analyticsvidhya2016loan] nach. Der Datensatz umfaßt **614 reale Kreditanträge**; nach dem Herausfiltern von 31 extremen Ausreißern (dazu gleich mehr im Abschnitt *Anomalieerkennung*) verbleiben **583 reguläre Anträge** mit zwei Merkmalen: dem monatlichen Einkommen `ApplicantIncome` (Wertebereich ca. 150 bis 17.263) und der beantragten Kreditsumme `LoanAmount` (gespeichert in Tausend, also ca. 9 bis 330).

Nehmen wir zwei konkrete Antragsteller, die sich beim Monatseinkommen um moderat wirkende 2.000 Einheiten unterscheiden, bei der Kreditsumme dagegen um massive 100 Tausend:

$$d^2_{\text{roh}} = \underbrace{2.000^2}_{4.000.000} + \underbrace{100^2}_{10.000} = 4.010.000$$

Über **99,7 %** dieses quadrierten Abstands stammen allein aus der Einkommensspalte! Zieht man zufällige Paare aus allen 583 Kreditanträgen, liegt der mittlere Anteil des Einkommens am quadrierten Gesamtabstand sogar bei **99,94 %**. Ein Distanzalgorithmus auf den Rohdaten ist auf dem zweiten Auge faktisch blind: Er ignoriert die Kreditsumme fast vollständig und zerschneidet das Streudiagramm in schlichte **senkrechte Einkommensstreifen**. Würden Sie die Kreditsumme umgekehrt statt in Tausend Euro in einzelnen Cent notieren, würde plötzlich die Kreditsumme zu 99,99 % dominieren, obwohl sich am realen Sachverhalt kein einziger Euro geändert hat.

Um beide Merkmale gleichberechtigt zu machen, bringt die **Standardisierung (*z-Score-Skalierung*, in scikit-learn `StandardScaler`)** jede numerische Spalte $j$ vorab auf denselben Maßstab mit Mittelwert $0$ und Standardabweichung $1$:

$$z_{i,j} = \frac{x_{i,j} - \bar{x}_j}{s_j}$$

Hier bezeichnet $\bar{x}_j$ den Mittelwert und $s_j$ die Standardabweichung von Merkmal $j$. Ein Wert von $z_{i,j} = +1{,}5$ bedeutet nun unabhängig von der ursprünglichen Einheit: *„Dieser Antrag liegt anderthalb Standardabweichungen über dem Durchschnitt.“* Nach der Standardisierung trägt das Einkommen im Median **41,9 %** und die Kreditsumme **58,1 %** zum Abstand bei. Wie stark sich das auf ein Clustering mit $k = 3$ Gruppen auswirkt, zeigt Abbildung 3 im direkten Vorher-Nachher-Vergleich auf denselben 583 Kreditanträgen:

:::slides-and-book{minutes="3" subtitle="Pflichtschritt Datenvorbereitung" title="Warum Sie vor jedem Distanzverfahren skalieren müssen"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-skalierung-vergleich.png" alt="Zweigeteilter Vergleich auf 583 realen Kreditanträgen mit k=3 Clustern: Links ohne Skalierung dominiert das Einkommen zu 99,9 Prozent und teilt die Punkte entlang senkrechter gestrichelter Linien; rechts mit z-Score-Skalierung zählen beide Merkmale und 160 weiß umrandete Anträge bzw. 27,4 Prozent wechseln ihr Cluster" />
<span class="ml-caption">Abbildung 3: Einfluß der z-Score-Standardisierung auf K-Means ($k = 3$, <code>Loan_Data</code> [@analyticsvidhya2016loan], $n = 583$). Rechts wechseln <strong>160 Anträge (27,4 %, weiß umrandet)</strong> ihr Cluster.</span>
</div>

> **Praxisregel:** Vor jedem distanzbasierten Verfahren (K-Means, DBSCAN, k-NN, PCA) müssen Merkmale mit unterschiedlichen Einheiten skaliert werden; extreme Ausreißer bereinigt man *vorher*, weil sie $\bar{x}_j$ und $s_j$ verzerren!
<!-- notes -->
Links auf die zwei gestrichelten senkrechten Linien zeigen: Ohne Skalierung zieht K-Means einfach vertikale Schnitte bei ca. 4.500 und 8.800 Einkommen; ob jemand 30 Tsd. oder 320 Tsd. Kredit beantragt, ist dem Algorithmus egal! Rechts nach StandardScaler: Beide Achsen formen echte 2D-Gruppen (niedriges Einkommen/kleiner Kredit, mittleres Einkommen/hoher Kredit, hohes Einkommen), und mehr als jeder vierte Antrag (160 von 583 = 27,4 %, weiße Ringe) landet in einer anderen Gruppe!
:::

*(Hinweis zu Datenqualität und Imputation: Im Rohdatensatz `Loan_Data` fehlen bei 22 der 614 Zeilen Angaben in `LoanAmount`. Wie im ursprünglichen Übungs-Notebook wurden diese Lücken zur Veranschaulichung durch den robusten Spalten-Median 128,0 Tsd. ersetzt. In einem produktiven Kreditprozeß würden Sie vorab prüfen, **warum** die Werte fehlen, und niemals blind über Trainings- und Testdaten hinweg imputieren; diesen Fallstrick namens **Data Leakage** behandeln wir ausführlich in [Vorlesung 06](/06-modell-evaluation/).)*

### Clusteranalyse mit K-Means

Die **Clusteranalyse (*Clustering*)** verfolgt ein klares Ziel: Eine unbeschriftete Punktwolke soll so in Gruppen eingeteilt werden, daß sich Objekte *innerhalb* derselben Gruppe möglichst stark ähneln, während sich verschiedene Gruppen möglichst deutlich voneinander unterscheiden [@james2023islp]. Das weltweit meistgenutzte Standardverfahren dafür ist **K-Means**, dessen algorithmische Grundform 1957 von **Stuart P. Lloyd** in den Bell Labs entwickelt (1982 im Journal publiziert [@lloyd1982kmeans]) und 1967 unabhängig von **James MacQueen** unter dem Namen *k-means* geprägt wurde [@macqueen1967kmeans].

Sie geben dem Verfahren vorab genau eine Zahl vor: die gewünschte Anzahl an Gruppen $k$ (etwa $k = 3$). Danach arbeitet K-Means in einer schlichten Wechsel-Schleife aus vier Schritten (dargestellt in Abbildung 4):

1. **Initialisierung:** Wähle $k$ Startpunkte als vorläufige **Clusterzentren (*Centroids*)** $\mu_1, \dots, \mu_k$. Statt rein zufälliger Wahl nutzt man heute **`k-means++`**: Nach einem zufälligen ersten Zentrum wird jedes weitere bevorzugt dort gezogen, wo der Abstand zu den bisherigen Zentren groß ist (proportional zu $D(x_i)^2$), so daß sich die Startzentren gut über alle Gruppen verteilen [@arthur2007kmeanspp].
2. **Zuordnungsschritt (*Assignment*):** Berechne für jeden Datenpunkt $x_i$ den euklidischen Abstand zu allen $k$ Zentren und ordne ihn demjenigen Zentrum zu, das ihm am nächsten liegt.
3. **Aktualisierungsschritt (*Update*):** Berechne für jede der $k$ Gruppen den neuen Schwerpunkt $\mu_j$ als arithmetisches Mittel (Durchschnitt aller Koordinaten) sämtlicher Punkte, die dieser Gruppe gerade zugeordnet wurden.
4. **Wiederholung bis zur Konvergenz:** Da sich die Zentren verschoben haben, können nun einige Grenzpunkte einem anderen Zentrum näher liegen. Wiederhole die Schritte 2 und 3 so lange, bis kein einziger Punkt mehr seine Gruppe wechselt.

![Vier Phasen einer K-Means-Iteration auf drei Punktwolken von links nach rechts: 1 Start mit 3 zufälligen weißen Kreuzen als Zentren, 2 Zuordnen jedes Punkts zum nächsten Zentrum, 3 Verschieben der Zentren in den Schwerpunkt ihrer Gruppe, 4 stabiler Endzustand nach Konvergenz](/figures/03-kmeans-schritte.png)

*Abbildung 4: Die vier Phasen von K-Means im Standbild: Nach wenigen Wechseln zwischen Zuordnen (2) und Schwerpunkt-Update (3) pendeln sich die Zentren stabil ein (4).*

:::slides-only{minutes="2.5" subtitle="Clustering · K-Means"}
### Der K-Means-Algorithmus in vier iterativen Schritten
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-kmeans.gif" alt="Animation des K-Means-Algorithmus: Zufällige Startzentren wandern schrittweise durch abwechselnde Punktzuordnung und Mittelwertbildung in die Schwerpunkte der Cluster" style="max-height:265px;object-fit:contain;" />
<span><strong>Quelle:</strong> K-Means-Visualisierung nach Andrey Shabalin (shabal.in/visuals/kmeans; Bildzitat nach § 51 UrhG); Algorithmus nach Lloyd [@lloyd1982kmeans] &amp; MacQueen [@macqueen1967kmeans].</span>
</div>
<div class="ml-card">
<strong>Ablauf für vorgegebene Clusterzahl <em>k</em>:</strong>
<ol style="list-style:decimal;padding-left:1.25rem;margin-top:0.35rem;">
<li><strong>Start:</strong> Wähle <em>k</em> Startzentren (<em>Centroids</em>), idealerweise weit gestreut via <code>k-means++</code> [@arthur2007kmeanspp].</li>
<li><strong>Zuordnen:</strong> Weise jeden Punkt <em>x<sub>i</sub></em> dem Zentrum mit dem kleinsten Abstand zu.</li>
<li><strong>Zentren aktualisieren:</strong> Verschiebe jedes Zentrum in das arithmetische Mittel seiner Punkte.</li>
<li><strong>Wiederholen:</strong> Schritte 2 &amp; 3 iterieren, bis sich keine Zuordnung mehr ändert.</li>
</ol>
</div>
</div>

> **Wichtige Eigenschaft:** Da jedes Zentrum ein Mittelwert (*Mean*) ist, reagiert K-Means genau wie der Mittelwert aus Vorlesung 2 empfindlich auf extreme Ausreißer und unterschiedliche Maßstäbe.
<!-- notes -->
Die Animation links einmal durchlaufen lassen und parallel die 4 Schritte rechts mitsprechen. Den Namen „K-Means“ wörtlich übersetzen: „k Mittelwerte“! Damit verstehen Studierende sofort aus Vorlesung 02 (Mean vs. Median), warum Ausreißer die Zentren zu sich herüberziehen.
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

### Interaktives Experiment: K-Means & Merkmalsskalierung

Erproben Sie das Zusammenspiel aus Skalierung, Clusterzahl $k$ und Zufallsstart nun selbst an den **583 bereinigten Kreditanträgen**: Steuern Sie K-Means Einzelschritt für Einzelschritt (*Zuordnen $\rightarrow$ Zentren verschieben*) und schalten Sie die Standardisierung live an und aus. Achten Sie dabei auf die Kennzahl *„Einkommen im Abstand“* (fast **100 %** ohne Skalierung gegenüber rund **42 %** mit Skalierung) sowie auf die Live-Ellbogenkurve darunter.

:::marimo{title="K-Means & Skalierung interaktiv" source="/notebooks/marimo/03_clustering_skalierung.py" height="680" description="Steuern Sie K-Means Schritt für Schritt auf 583 realen Kreditanträgen, schalten Sie die Standardisierung um und beobachten Sie die Live-Ellbogenkurve."}
:::

:::slides-only{minutes="3.5" subtitle="Live-Experiment · Clustering"}
### Live-Demo: K-Means & Skalierung erleben
<iframe src="/marimo/03_clustering_skalierung/index.html?embed=slide" title="Live-Demo K-Means und Skalierung auf realen Kreditdaten" class="ml-demo-iframe"></iframe>

> **Beobachtung:** Ohne Skalierung liegt der Einkommens-Anteil am Abstand bei 99,9 % (senkrechte Streifen); ein Klick auf *Merkmale skalieren* formt sofort zweidimensionale Gruppen!
<!-- notes -->
Im Hörsaal zuerst unskaliert „Nächster Schritt“ (2–3 mal) und „Bis zum Ende“ klicken → senkrechte Streifen zeigen. Dann das Häkchen „Merkmale skalieren (Standardisierung)“ setzen und erneut „Bis zum Ende“ klicken → Einkommensanteil fällt von 99,9 % auf 41,9 %.
:::

### Wie viele Cluster $k$ sind sinnvoll? Ellbogen-Methode & Silhouette

Weil im unüberwachten Lernen keine wahren Gruppenetiketten $y$ existieren, gibt es auf die Frage *„Was ist das richtige $k$?“* oft keine einzige mathematisch zwingende Antwort. Wählen Sie $k = 1$, landet alles in einem Topf und Sie haben nichts gelernt. Wählen Sie $k = 583$ (so viele Cluster wie Datenpunkte), sitzt jeder Antrag allein in seinem eigenen Cluster: Der Abstand zum eigenen Zentrum ist null, aber genau wie beim Auswendiglernen haben Sie **keinerlei Kompression oder Verallgemeinerung** erreicht. Zwischen diesen beiden Extremen helfen zwei komplementäre Diagnosewerkzeuge (gegenübergestellt in Abbildung 5):

1. **Die Ellbogen-Methode (*Elbow Method*, nach Robert L. Thorndike, 1953 [@thorndike1953elbow]):** Für jedes $k = 2, 3, \dots, 9$ trainieren wir K-Means und notieren die **Summe der quadrierten Abstände (*Within-Cluster Sum of Squares*, kurz SSE oder in scikit-learn `inertia_`)** aller Punkte zu ihrem jeweils eigenen Clusterzentrum *(Achtung: SSE ist eine Summe quadrierter euklidischer Abstände, nicht etwa eine „durchschnittliche Standardabweichung“!)*. Mit wachsendem $k$ sinkt die SSE zwangsläufig immer weiter. Wir suchen im Liniendiagramm den Knick („Ellbogen“), ab dem ein weiteres Cluster die SSE nur noch geringfügig senkt.

   **Vor- und Nachteile der Ellbogen-Methode im Überblick:**
   - **Vorteile:** Extrem schnell berechenbar ($\mathcal{O}(n \cdot k)$, da die SSE als `inertia_` direkt bei K-Means anfällt); intuitiv grafisch ablesbar und unmittelbar an die mathematische Zielfunktion von K-Means gekoppelt.
   - **Nachteile:** Auf realen Daten entsteht selten ein scharfer Knick (subjektive Auslegung); die SSE bewertet ausschließlich die Kompaktheit nach *innen* (fällt monoton mit wachsendem $k$, besitzt also kein echtes Optimum) und hängt direkt von Skalierung und Merkmalsanzahl ab.

2. **Der Silhouetten-Koeffizient (*Silhouette Score*, nach Peter J. Rousseeuw, 1987 [@rousseeuw1987silhouettes]):** Die SSE betrachtet nur den Blick nach *innen*: Sie wird automatisch kleiner, je feiner Sie Daten zersplittern. Der Silhouetten-Koeffizient bewertet dagegen **gleichzeitig den Zusammenhalt nach innen und die Abgrenzung nach außen**. Für jeden einzelnen Datenpunkt $i$ berechnet er zwei leicht verständliche Durchschnittsabstände:
   - **Innendistanz $a(i)$ (*Kohäsion*):** Wie weit ist Punkt $i$ im Durchschnitt von allen übrigen Punkten *seines eigenen* Clusters entfernt? (Klein = Punkt paßt eng in seine Gruppe.)
   - **Nächste Außendistanz $b(i)$ (*Separation*):** Wie weit ist Punkt $i$ im Durchschnitt von den Punkten des *nächstgelegenen fremden* Nachbarclusters entfernt? (Groß = klare Lücke zur nächsten Gruppe.)

   Aus beiden Werten bildet man das normierte Verhältnis $s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}$, gemittelt über alle Datenpunkte:
   - **Nahe $+1$ (z. B. $0{,}70$):** $a(i)$ ist viel kleiner als $b(i)$; die Gruppen sind eng gebündelt und deutlich voneinander getrennt.
   - **Um $0$:** $a(i) \approx b(i)$; der Punkt liegt genau im fließenden Übergangsbereich zwischen zwei Gruppen.
   - **Unter $0$ (bis $-1$):** Der Punkt liegt im Schnitt *näher* am fremden Nachbarcluster als an der eigenen Gruppe (Fehlzuordnung).

   **Vor- und Nachteile des Silhouetten-Koeffizienten im Überblick:**
   - **Vorteile:** Die Skala $[-1, +1]$ ist unabhängig von Maßeinheiten sofort interpretierbar; weil auch der Abstand zum Nachbarcluster eingeht, steigt die Silhouette im Gegensatz zur SSE **nicht** blind mit wachsendem $k$ weiter an, sondern markiert ein echtes Optimum.
   - **Nachteile:** Die Silhouette bevorzugt geometrisch **kompakte, kugelförmige Cluster** (langgezogene oder gebogene Gruppen wie bei DBSCAN erhalten oft zu Unrecht niedrige Werte); zudem müssen alle paarweisen Abstände berechnet werden ($\mathcal{O}(n^2)$ Rechenaufwand, weshalb man bei sehr großen Datensätzen auf Stichproben ausweicht), und ein hoher Wert garantiert noch keine geschäftlich nutzbare Segmentierung.

:::slides-and-book{minutes="3" subtitle="Cluster-Güte ohne Labels" title="Die richtige Clusterzahl finden: Ellbogen-Methode & Silhouette"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-elbow-silhouette.png" alt="Zwei Liniendiagramme nebeneinander auf den skalierten Kreditanträgen für k=2 bis 9: Links fällt die SSE-Kurve von 581,5 bei k=2 über 429,3 bei k=3 und 340,7 bei k=4 immer flacher ab ohne scharfen Knick; rechts erreicht die mittlere Silhouette ihr Maximum 0,57 bei k=2 und pendelt für k=3 bis 9 um 0,34 bis 0,37" />
<span class="ml-caption">Abbildung 5: Ellbogen-Kurve der SSE [@thorndike1953elbow] (links) und mittlere Silhouette [@rousseeuw1987silhouettes] (rechts) auf den standardisierten Kreditdaten.</span>
</div>

> **Praxisrealität:** Echte Daten zeigen selten einen klaren Knick. SSE und Silhouette grenzen sinnvolle Kandidaten ein (hier $k = 2$ bis $4$); **entscheidend ist am Ende, wie viele Segmente Sie operativ getrennt steuern können.**
<!-- notes -->
Ganz bewußt dieses nüchterne Bild aus den echten Kreditdaten besprechen: In Lehrbüchern mit künstlichen Punktwolken gibt es immer einen scharfen Knick. In echten Einkommens- und Kundendaten gehen Menschen fließend ineinander über! Die Silhouette rechts favorisiert k=2 (grob: normale vs. sehr hohe Anträge), während ein Produktteam für Kreditpakete oft k=3 oder k=4 wählt, weil zwei Segmente operativ zu grob sind.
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
2. **Zwangszuordnung jedes Ausreißers:** K-Means kennt keine Kategorie *„paßt nirgendwohin“*. Selbst ein extremer Meßfehler weit abseits aller Daten wird einem Cluster zugeschlagen und zieht dessen Schwerpunkt zu sich herüber.
3. **Vorab-Festlegung von $k$:** Sie müssen die Clusterzahl angeben, bevor Sie wissen, wie viele natürliche Häufungen im Raum existieren.

Genau für diese Fälle entwickelten **Martin Ester, Hans-Peter Kriegel, Jörg Sander und Xiaowei Xu** 1996 an der LMU München den dichtebasierten Algorithmus **DBSCAN (*Density-Based Spatial Clustering of Applications with Noise*)** [@ester1996dbscan]. Statt nach Mittelpunkten zu suchen, definiert DBSCAN ein Cluster so, wie unser Auge eine Menschenmenge auf einem Marktplatz oder eine Milchstraße am Nachthimmel wahrnimmt: als **zusammenhängende Region hoher Punktdichte**, die durch dünn besiedelte Freiflächen von anderen Gruppen getrennt ist.

Sie geben dem Algorithmus zwei anschauliche Nachbarschafts-Parameter vor: einen Suchradius $\varepsilon$ (`eps`) und eine Mindestanzahl von Punkten $\text{minPts}$ (`min_samples`). Damit teilt DBSCAN alle Datenpunkte automatisch in drei Rollen ein:
1. **Kernpunkte (*Core Points*):** Im Umkreis $\varepsilon$ rund um den Punkt liegen mindestens $\text{minPts}$ Punkte. Hier herrscht echte lokale Dichte.
2. **Randpunkte (*Border Points*):** Der Punkt hat selbst weniger als $\text{minPts}$ Nachbarn im Umkreis $\varepsilon$, liegt aber in Reichweite eines Kernpunkts (bildet also den äußeren Saum einer Gruppe).
3. **Rauschpunkte (*Noise / Ausreißer*, Label -1):** Weder Kernpunkt noch in Reichweite irgendeines Kernpunkts; der Punkt liegt isoliert im Leeren.

Der Ablauf gleicht einer Kettenreaktion: DBSCAN startet bei einem unbesuchten Kernpunkt, eröffnet ein neues Cluster und nimmt schrittweise alle Kern- und Randpunkte auf, die über sich überlappende $\varepsilon$-Kreise (*Dichte-Erreichbarkeit*) miteinander verbunden sind. Erst wenn die dichte Kette abreißt, ist das Cluster fertig.

**Vor- und Nachteile von DBSCAN im Praxiseinsatz:**
- **Vorteile:** Sie müssen **keine Clusterzahl $k$ vorab raten**; DBSCAN erkennt **beliebig geformte, gebogene oder verschränkte Strukturen** (etwa Straßenzüge, Küstenlinien oder Halbmonde) und sondert vereinzelte Ausreißer robust als **Rauschen (Label -1)** aus, statt Gruppenzentren zu verzerren.
- **Nachteile:** Das Ergebnis hängt spürbar von der Wahl der beiden Parameter $\varepsilon$ und $\text{minPts}$ ab (bei unskalierten Daten versagt der feste Kreisradius $\varepsilon$ sofort!); besitzt ein Datensatz gleichzeitig **sehr dichte und sehr lockere Cluster**, findet ein einziger globaler Radius $\varepsilon$ selten beide zugleich; in sehr hohen Dimensionen (> 50 Spalten) verliert die lokale Dichteschätzung durch den Fluch der Dimensionalität an Trennschärfe.

Den geometrischen Unterschied beider Verfahren auf nicht-konvexen Formen zeigt Abbildung 6:

:::slides-and-book{minutes="3" subtitle="Grenzen von K-Means & Alternative" title="Wo K-Means scheitert und wie DBSCAN beliebige Formen erkennt"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-kmeans-vs-dbscan.png" alt="Direkter Vergleich auf zwei verschränkten Halbmonden mit vier vereinzelten Rauschpunkten: Links teilt K-Means mit k=2 und zwei weißen Kreuzen beide Monde diagonal entzwei und schlägt die Ausreißer den Gruppen zu; rechts folgt DBSCAN exakt der gebogenen Form beider Monde und markiert die vier Ausreißer separat in Gelb" />
<span class="ml-caption">Abbildung 6: K-Means [@lloyd1982kmeans] schneidet nicht-konvexe Formen entlang gerader Grenzen entzwei (links), während DBSCAN [@ester1996dbscan] zusammenhängender Punktdichte folgt und Rauschen aussondert (rechts).</span>
</div>

> **Wann welches Verfahren?** K-Means für große, kompakte Gruppen und schnelle Vektorraum-Teilung; DBSCAN für gebogene Formen, Geodaten und Rauschen (kämpft bei stark unterschiedlichen Dichten).
<!-- notes -->
Links auf die beiden weißen Kreuze (Zentren) zeigen: K-Means kann geometrisch gar nicht anders, als eine gerade Grenze zwischen die beiden Kreuze zu legen, und reißt beide Halbmonde auseinander. Rechts wandert DBSCAN wie bei einem Domino-Effekt von dichtem Nachbar zu dichtem Nachbar den Bogen entlang, braucht kein k vorab und markiert die vier Ausreißer am Rand gelb als Rauschen!
:::

*(Ergänzender Hinweis für das Selbststudium: Eine dritte klassische Familie bildet das **hierarchische Clustering** [@james2023islp]. Beim agglomerativen Vorgehen startet jeder Punkt als eigenes Mini-Cluster und verschmilzt schrittweise mit dem jeweils ähnlichsten Nachbarn zu einem Baumdiagramm, dem **Dendrogramm**. Das ist in Biologie und Psychologie bei einigen hundert Beobachtungen sehr beliebt, skaliert aber wegen des paarweisen Vergleichs schlecht auf Millionen Zeilen.)*

### Vom Cluster zur Maßnahme: Warum Menschen die Deutung übernehmen

Angenommen, Sie haben Ihre Kundendaten sauber standardisiert und K-Means liefert vier stabile Cluster zurück. Was steht dann in der Ausgabespalte von Python? Lediglich die nackten Ziffern 0, 1, 2 und 3! **Ein unüberwachter Algorithmus versteht weder Betriebswirtschaft noch Psychologie.** Er liefert Ihnen weder einen sprechenden Gruppennamen noch eine Begründung oder Handlungsanweisung.

Der entscheidende Wertschöpfungsschritt nach jedem Clustering liegt deshalb beim **Zusammenspiel aus Datenanalyse und Domänenwissen** (erinnern Sie sich an Drew Conways Diagramm aus Vorlesung 2 [@conway2010venn]):
1. **Profile inspizieren:** Analystinnen und Analysten berechnen für jedes Cluster die Durchschnittswerte bzw. Mediane der Merkmale (rücktransformiert in die Originaleinheiten!) und prüfen, wodurch sich Gruppe 0 von Gruppe 1 abhebt.
2. **Sprechende Namen vergeben:** Erst Menschen übersetzen nüchterne Zahlenprofile in einprägsame Segmente wie *„Preissensible Gelegenheitskäufer“* oder *„Abwanderungsgefährdete Stammkunden“*.
3. **Maßnahmen ableiten und testen:** Fachabteilungen (etwa Marketing, Studienberatung oder Medizin) entwerfen pro Segment eine gezielte Intervention und überprüfen deren tatsächliche Wirkung anschließend im A/B-Test (Build–Measure–Learn aus Vorlesung 2 [@ries2011lean]).

Tabelle 1 veranschaulicht diese Übersetzungsbrücke anhand eines vereinfachten, illustrativen Praxisdatensatzes zum App-Kaufverhalten einer Kaffeehauskette (angelehnt an die *Starbucks Capstone Challenge* [@udacity2018starbucks]):

| Algorithmus-Output | Einlösequote Angebote | Ø Bestellwert | Durch Menschen definierter Segmentname | Abgeleitete Fach-Strategie |
|---|---|---|---|---|
| **Cluster 0** | Mittel (10–30 %) | Mittel (5–8 \$) | *Treue Morgen-Pendler* | Kaufen regelmäßig auf dem Arbeitsweg ohne starken Preisreiz. Statt Marge durch Rabattcoupons zu verschenken, steigern mobiles Vorbestell-Tempo (*Order-Ahead*) und doppelte Treuepunkte die Bindung. |
| **Cluster 1** | Hoch (> 85 %) | Niedrig (3–5 \$) | *Schnäppchenjäger* | Reagieren fast ausschließlich auf Preisaktionen bei kleinen Einzelkäufen. Zeitlich begrenzte 2-für-1-Coupons lenken diese Nachfrage gezielt in auslastungsschwache Nachmittagsstunden (14–16 Uhr), ohne Stoßzeiten zu belasten. |
| **Cluster 2** | Niedrig (< 20 %) | Hoch (18–35 \$) | *Großkorb-Käufer* | Bestellen bereits aus eigenem Antrieb große Körbe (z. B. Büro- oder Familienbestellungen) und ignorieren Kleincoupons. Gezieltes Cross-Selling passender Speisen, ganzer Kaffeebohnen und Gruppenboxen erhöht den Warenkorbwert ohne Preisnachlaß. |
| **Cluster 3** | Sehr niedrig (< 5 %) | Niedrig (2–4 \$) | *Schlafende / Inaktive Nutzer* | Haben die App installiert, drohen aber endgültig abzuwandern. Eine automatisierte Reaktivierungs-Nachricht mit einmaligem Gratis-Getränk testet im A/B-Vergleich, wer sich profitabel zurückgewinnen läßt. |

*Tabelle 1: Illustratives Praxisbeispiel (vereinfacht nach App-Telemetriedaten der Starbucks Capstone Challenge [@udacity2018starbucks]): Numerische Cluster-Profile links, menschliche Benennung und ausformulierte Geschäftsstrategie rechts.*

> **Merksatz:** K-Means clustert nur; die Ableitung von Handlungen oder Maßnahmen muß durch Menschen erfolgen.

:::slides-only{minutes="3" subtitle="Transfer in die Praxis · Illustrativer Praxisdatensatz"}
### Vom Cluster zur Geschäftsentscheidung

| Algorithmus-<br>Output | Einlösequote | Ø Bestellwert | Durch Menschen definierter Segmentname | Abgeleitete Fach-Strategie |
|---|---|---|---|---|
| **Cluster 0** | Mittel (10–30 %) | Mittel (5–8 \$) | *Treue Morgen-Pendler* | Kaufen ohne Preisreiz: Vorbestell-Tempo & Treuepunkte statt Rabatte. |
| **Cluster 1** | Hoch (> 85 %) | Niedrig (3–5 \$) | *Schnäppchenjäger* | Zeitlich begrenzte 2-für-1-Coupons gezielt in ruhige Stunden (14–16 Uhr) lenken. |
| **Cluster 2** | Niedrig (< 20 %) | Hoch (18–35 \$) | *Großkorb-Käufer* | Cross-Selling von Speisen, Bohnen & Gruppenboxen ohne unnötige Preisnachlässe. |
| **Cluster 3** | Sehr niedrig (< 5 %) | Niedrig (2–4 \$) | *Inaktive Nutzer* | Automatisierte Reaktivierungs-Kampagne mit einmaligem Gratis-Getränk im A/B-Test. |

*Tabelle 1: Illustratives Praxisbeispiel (vereinfacht nach Starbucks Capstone Challenge [@udacity2018starbucks]): Numerische Profile links, menschliche Strategie rechts.*

> **Merksatz:** K-Means clustert nur; die Ableitung von Handlungen oder Maßnahmen muß durch Menschen erfolgen.
<!-- notes -->
Die scharfe Grenze zwischen Spalte 1–3 (Maschine) und Spalte 4–5 (Mensch) hervorheben: Wer Cluster 2 (Großkorb-Käufer, die ohnehin für 25 Dollar einkaufen) blind denselben 50-Prozent-Rabattcoupon schickt wie Cluster 1, vernichtet Marge! Im Abschnitt Case Study rechnen wir gleich exakt dieselbe Logik auf 4.338 echten Kunden des UCI Online Retail Datensatzes durch.
:::

:::slides-only{layout="section" minutes="0.5"}
# Anomalieerkennung
## Ausreißer automatisch isolieren statt das Normale zu modellieren
:::

### Anomalieerkennung mit Isolation Forest

Während Clustering nach dem *Typischen* sucht, fahndet die **Anomalieerkennung (*Anomaly Detection*)** gezielt nach dem *Untypischen*: nach einzelnen Beobachtungen, die so stark vom Grundmuster abweichen, daß der Verdacht auf einen Eingabefehler, einen defekten Sensor, eine seltene Krankheit oder einen Betrugsversuch entsteht.

Viele ältere Verfahren versuchen dazu zuerst mühsam zu beschreiben, wie „normale“ Daten aussehen (etwa über Dichteschätzungen oder Abstände zu Nachbarn), was in vielen Dimensionen schnell langsam und ungenau wird. **Fei Tony Liu, Kai Ming Ting und Zhi-Hua Zhou** drehten diese Logik 2008 mit dem **Isolation Forest** elegant um [@liu2008isolation]: Statt das Normale zu modellieren, **isolieren sie direkt die Ausreißer**, weil Ausreißer zwei Eigenschaften vereinen: Sie sind *wenige* (*few*) und sie sind *anders* (*different*).

Das Prinzip funktioniert wie ein geometrisches Ratespiel mit zufälligen geraden Schnitten:
1. Ziehe eine Zufallsstichprobe der Daten (typischerweise 256 Punkte), wähle zufällig ein Merkmal (z. B. Einkommen oder Kreditsumme) und ziehe zufällig einen Schnittwert zwischen dessen Minimum und Maximum.
2. Wiederhole solche Zufallsschnitte rekursiv in einem Binärbaum (*Isolation Tree*), bis ein Punkt ganz allein in seinem Rechteck liegt (oder eine maximale Baumtiefe erreicht ist).
3. Baue einen ganzen Wald aus z. B. 100 solcher Zufallsbäume und berechne für jeden Datenpunkt seine **mittlere Pfadlänge** (Anzahl der nötigen Schnitte bis zur Isolierung).

Warum entlarvt das Ausreißer sofort? Ein Punkt weit draußen am Rand wird fast immer schon nach **zwei bis drei Zufallsschnitten** abgetrennt. Ein unauffälliger Punkt mitten im dichten Zentrum der Punktwolke ist dagegen von hunderten Nachbarn umzingelt und benötigt im Schnitt **deutlich mehr Schnitte**, bis er allein steht (Abbildung 7):

:::slides-and-book{minutes="2.5" subtitle="Anomalieerkennung · Grundprinzip" title="Anomalieerkennung mit Isolation Forest: Isolieren statt Profilieren"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-isolation-schnitte.png" alt="Zwei Panels zur Intuition von Isolation Forest: Links liegt ein gelb markierter Ausreißer oben rechts bereits nach 3 zufälligen achsenparallelen Schnitten ganz allein in seinem Rechteck; rechts benötigt ein gelb markierter Punkt mitten in der dichten Punktwolke 13 immer engere Schnitte bis zur Isolierung" />
<span class="ml-caption">Abbildung 7: Kernidee von Isolation Forest nach Liu, Ting &amp; Zhou [@liu2008isolation]: Kurze mittlere Pfadlänge im Zufallswald = hohe Anomalie-Wahrscheinlichkeit.</span>
</div>

> **Praktischer Vorteil:** Da jeder Zufallsschnitt einzeln innerhalb des jeweiligen Merkmalsbereichs gezogen wird, ist Isolation Forest extrem schnell ($\mathcal{O}(n)$) und **unabhängig von der Skalierung** der Achsen!
<!-- notes -->
Das Bild wirkt sofort intuitiv: Links braucht man nur drei Schnitte mit dem Messer, und der Ausreißer oben rechts liegt allein auf dem Schneidebrett. Rechts mitten im Gedränge muß man dreizehnmal schneiden. Über 100 zufällige Bäume gemittelt ergibt die kurze Pfadlänge einen verläßlichen Anomalie-Score!
:::

Wenden wir `IsolationForest(n_estimators=100, contamination=0.05, random_state=0)` auf alle **614 Kreditanträge** unseres `Loan_Data`-Datensatzes an, sortiert der Algorithmus genau die extremen Randfälle am oberen und rechten Rand (Monatseinkommen bis 81.000 oder Kreditsummen bis 700 Tsd.) zuverlässig aus (Abbildung 8), bevor sie im anschließenden K-Means-Schritt die Mittelwerte verzerren können:

:::slides-and-book{minutes="2.5" subtitle="Anomalieerkennung in der Praxis" title="Isolation Forest auf 614 Kreditanträgen & die Contamination-Falle"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-isolation-forest-loan.png" alt="Vorher-Nachher-Streudiagramm auf Loan_Data: Links alle 614 Kreditanträge mit extremen Randpunkten bis 81.000 Einkommen und 700 Tsd. Kredit; rechts markiert Isolation Forest bei 5 Prozent Contamination genau die 31 äußeren Extremfälle in Gelb gegenüber 583 unauffälligen Anträgen in Petrol" />
<span class="ml-caption">Abbildung 8: Isolation Forest [@liu2008isolation] auf <code>Loan_Data</code> [@analyticsvidhya2016loan] ($n = 614$): Bei <code>contamination=0.05</code> werden die 31 extremsten Anträge (rechts, gelb) als Anomalien markiert.</span>
</div>

> **Systemfalle `contamination`:** Der Wert 0,05 *erkennt* nicht 5 % Fehler, sondern schneidet die obersten 5 % ab! Markierte Fälle immer fachlich prüfen.
<!-- notes -->
Unbedingt vor blindem `.drop()` warnen: In unserem Kredit-Tutorial filtern wir die 31 extremen Punkte heraus, damit K-Means die 583 Alltagsanträge sauber segmentiert. Im echten Bankgeschäft sind diese 31 Fälle aber oft keine Tippfehler, sondern entweder hochprofitable Private-Banking-Kunden oder Betrugsfälle, die ein Mensch einzeln prüfen muß!
:::

#### Interaktives Experiment: Isolation Forest & Contamination-Schwelle

Testen Sie das Verhalten des **Isolation Forest** direkt an allen **614 Kreditanträgen**: Verstellen Sie den erwarteten Anomalie-Anteil von 0 % bis 15 % und ziehen Sie neue Zufallswälder, um zu beobachten, wie unmittelbar die Anzahl markierter Punkte von Ihrer `contamination`-Annahme abhängt.

:::marimo{title="Anomalieerkennung mit Isolation Forest interaktiv" source="/notebooks/marimo/03_isolation_forest.py" height="540" description="Steuern Sie den erwarteten Ausreißer-Anteil (0 % bis 15 %) auf allen 614 realen Kreditanträgen und erzeugen Sie neue Zufallswälder."}
:::

:::slides-only{minutes="2.5" subtitle="Live-Experiment · Anomalieerkennung"}
### Live-Demo: Isolation Forest & die Contamination-Annahme
<iframe src="/marimo/03_isolation_forest/index.html?embed=slide" title="Live-Demo Isolation Forest auf 614 realen Kreditanträgen" class="ml-demo-iframe"></iframe>

> **Beobachtung:** Bewegen Sie den Regler von 0 % über 2 % auf 12 %: Isolation Forest sortiert die Punkte nach Pfadlänge, aber *wo* geschnitten wird, bestimmt Ihre Annahme!
<!-- notes -->
Im Hörsaal den Regler von 0 % (keine Markierung) über 2 % auf 10–12 % ziehen und einmal auf „Neuer Wald“ klicken: Die extremen Punkte ganz außen bleiben stabil markiert, während im Grenzbereich die Zahl der gelben Punkte exakt unserer Vorgabe folgt.
:::

:::slides-only{layout="section" minutes="0.5"}
# Dimensionsreduktion & Embeddings
## Viele Spalten zusammenfassen und Objekte als Vektoren darstellen
:::

### Dimensionsreduktion: PCA, t-SNE und UMAP richtig lesen

Moderne Datensätze haben selten nur zwei Spalten. Ein kleines Graustufenbild von $8 \times 8$ Pixeln besitzt bereits $64$ Zahlenwerte (einen 64-dimensionalen Punkt), eine Genexpressionsmessung oder ein Kundenprofil schnell hunderte bis tausende Spalten. In so hohen Dimensionen treten zwei Probleme zugleich auf: Erstens hängen viele Spalten eng miteinander zusammen (etwa Wohnfläche, Zimmerzahl und Kaltmiete) und schleppen redundantes Meßrauschen mit. Zweitens entsteht der **Fluch der Dimensionalität (*Curse of Dimensionality*)**: Das Volumen des Raums wächst exponentiell, alle Punkte rücken an den äußeren Rand, euklidische Abstände gleichen sich immer stärker an, und kein Mensch kann eine 64-dimensionale Punktwolke mit bloßem Auge betrachten.

Verfahren der **Dimensionsreduktion (*Dimensionality Reduction*)** fassen viele Spalten auf wenige aussagekräftige Koordinaten zusammen (z. B. auf 15 bis 30 Sammelspalten zur Vorverdichtung oder auf 2 Dimensionen für ein Streudiagramm). Dabei müssen Sie drei Standardverfahren mit klar unterschiedlichen Zielen auseinanderhalten:

1. **Hauptkomponentenanalyse (*Principal Component Analysis, PCA*, nach Karl Pearson, 1901 [@pearson1901pca]):**
   Stellen Sie sich vor, Sie sollen ein längliches 3D-Modell eines Flugzeugs mit genau *einem* flachen 2D-Foto so abbilden, daß man möglichst viel von seiner wahren Gestalt erkennt. Fotografieren Sie frontal auf die Nase, schrumpft der gesamte Rumpf auf einen kleinen Punkt zusammen; wählen Sie dagegen den schrägen Blickwinkel entlang der längsten Ausdehnung, bleibt ein Maximum an Information erhalten. Genau diese optimal gedrehten Blickachsen berechnet die PCA auf standardisierten Zahlentabellen. Die **erste Hauptkomponente** ist eine gewichtete Summe (Linearkombination) der ursprünglichen Spalten in Richtung der **größten Streuung (Varianz)** der Daten. Die **zweite Hauptkomponente** steht rechtwinklig darauf und erfaßt die größte noch übrige Streuung. PCA ist sehr schnell, exakt reproduzierbar und verzerrt globale Größenverhältnisse nicht, kann aber ausschließlich **gerade (lineare) Schnitte** durch den Raum legen [@james2023islp].
2. **t-SNE (*t-Distributed Stochastic Neighbor Embedding*, van der Maaten & Hinton, 2008 [@vandermaaten2008tsne]):**
   Liegen Gruppen im hochdimensionalen Raum gekrümmt oder ineinander verschlungen (wie ein aufgerolltes Blatt Papier), fallen bei einer geraden PCA-Projektion verschiedene Lagen übereinander. **t-SNE** verzichtet deshalb bewußt darauf, große Entfernungen maßstabsgetreu abzubilden, und konzentriert sich allein auf **lokale Nachbarschaften**. Dazu wandelt das Verfahren paarweise Abstände im Originalraum über eine Gauß-Glocke in Nachbarschafts-Wahrscheinlichkeiten um (*„Wer sind meine engsten ~30 Nachbarn?“*, gesteuert über `perplexity`). Anschließend arrangiert es die Punkte iterativ auf einer 2D-Fläche so, daß echte Nachbarn als klar getrennte Inseln zusammenbleiben; eine breitrandige Student-$t$-Verteilung im 2D-Raum verhindert dabei, daß sich alle Punkte in der Mitte verklumpen.
3. **UMAP (*Uniform Manifold Approximation and Projection*, McInnes, Healy & Melville, 2018 [@mcinnes2018umap]):**
   **UMAP** verfolgt ein ähnliches Nachbarschaftsziel wie t-SNE, modelliert die Daten aber über einen gewichteten lokalen Nachbarschaftsgraphen (*fuzzy topological graph*) auf einer gekrümmten Fläche (*Mannigfaltigkeit*). In der Praxis läuft UMAP auf großen Datensätzen um Größenordnungen schneller als t-SNE und ordnet verwandte Inseln global oft etwas stimmiger zueinander an, bleibt aber ebenfalls eine **nichtlineare Visualisierungskarte**.

:::slides-only{minutes="2.5" subtitle="Dimensionsreduktion · Lineare Zusammenfassung"}
### Viele Spalten einfach zusammenfassen: Hauptkomponentenanalyse (PCA)
- **Alltagsproblem:** Tabellen mit 50 oder 1.000 Spalten enthalten viel Redundanz (z. B. Fläche, Zimmerzahl & Miete) und lassen sich nicht direkt plotten.
- **Was macht die PCA (Karl Pearson [@pearson1901pca])?**
  - Bündelt viele korrelierte Spalten zu wenigen neuen **Sammel-Achsen (*Hauptkomponenten*)**, die möglichst viel Information (Streuung) bewahren.
  - **Einfaches Bild:** Wie der beste Kamerawinkel auf ein 3D-Objekt, damit auf einem flachen 2D-Foto möglichst wenig verdeckt wird.
- **Stärke & Grenze:** Schnell, reproduzierbar und global maßstabsgetreu [@james2023islp], aber rein *linear* (vorher immer standardisieren!).

> **Merke:** PCA faßt redundante Zahlenspalten ohne Labels auf die wichtigsten linearen Hauptrichtungen zusammen.
<!-- notes -->
Ganz bodenständig erklären: Wenn in einem Fragebogen 20 Fragen fast dasselbe messen, faßt PCA diese 20 Spalten zu 2 oder 3 neuen Hauptachsen zusammen. Den Kamerawinkel am Stift zeigen: Von der Seite fotografiert erkennt man die volle Länge (maximale Varianz), von vorn fotografiert sieht man nur einen Punkt.
:::

Wie unterschiedlich diese drei Verfahren dieselben Daten abbilden, zeigt Abbildung 9 am klassischen Benchmark-Datensatz **Optical Recognition of Handwritten Digits** von **Ethem Alpaydin und Cenk Kaynak (1998)** aus dem UCI Machine Learning Repository [@alpaydin1998digits] (in `scikit-learn` als `load_digits` enthalten). Der Teildatensatz umfaßt **1.797 handgeschriebene Ziffern** (0 bis 9) von 13 verschiedenen Personen, die aus $32 \times 32$-Formularen auf Raster von je **$8 \times 8 = 64$ Graustufenwerten** (0 bis 16) verdichtet wurden. Jedes Bild ist für den Computer also lediglich eine Zeile aus 64 Zahlen; keines der drei Verfahren erhält beim Berechnen der 2D-Karte die Information, welche Ziffer auf einem Bild steht (die Farben wurden erst nachträglich zur menschlichen Kontrolle eingezeichnet!):

:::slides-and-book{minutes="2" subtitle="Gegenüberstellung · 64 Pixel auf 2D" title="PCA vs. t-SNE vs. UMAP auf 1.797 Ziffernbildern"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/03-dimensionsreduktion-ziffern.png" alt="Dreiteiliger Vergleich auf 1.797 Ziffernbildern mit je 64 Pixeln projiziert auf 2 Dimensionen: Links bei PCA überlappen sich mehrere Ziffernwolken im Zentrum; in der Mitte bei t-SNE und rechts bei UMAP trennen sich die zehn Ziffern ohne Kenntnis der Labels in klar abgegrenzte farbige Inseln" />
<span class="ml-caption">Abbildung 9: Dieselben 1.797 handgeschriebenen Ziffernbilder à 64 Pixel [@alpaydin1998digits] projiziert auf 2D mittels PCA [@pearson1901pca] (links), t-SNE [@vandermaaten2008tsne] (Mitte) und UMAP [@mcinnes2018umap] (rechts).</span>
</div>

> **Kontrollhinweis:** Keines der drei Verfahren kannte die Ziffern-Labels; die Farben wurden erst *nach* der 2D-Projektion zur Prüfung eingezeichnet.
<!-- notes -->
Die 1.797 Ziffernbilder (Alpaydin & Kaynak 1998, je 64 Pixel) jetzt groß über die ganze Folie zeigen: Links bei PCA überlappen sich die mittleren Ziffernwolken, während t-SNE und UMAP die zehn Ziffern ganz ohne Labels als getrennte Inseln entrollen. Auf der nächsten Folie fassen wir Stärken und Lesewarnungen zusammen.
:::

**Wie lesen Sie Abbildung 9 richtig?**
- **Links (PCA):** Mit nur zwei geraden Hauptachsen lassen sich zehn verschiedene Schreibweisen aus 64 Dimensionen nicht überschneidungsfrei trennen; zwar liegen 0 (blau unten) und 4/6 am Rand, doch in der Mitte fallen die linearen Schatten von 3, 5, 8 und 9 übereinander.
- **Mitte (t-SNE) & Rechts (UMAP):** Beide nichtlinearen Verfahren „entrollen“ die 64-dimensionale Nachbarschaftsstruktur deutlich: Fast jede Ziffer bildet ganz ohne Labels ihre eigene saubere Insel; selbst feine Ähnlichkeiten (etwa einzelne undeutlich geschriebene Einsen oder Neunen am Rand einer Nachbarinsel) werden sichtbar.
- **Warum Sie Abstände und Inselgrößen in t-SNE und UMAP niemals wörtlich nehmen dürfen:** Weil beide Verfahren lokale Dichten künstlich ausgleichen und Zwischenräume strecken oder stauchen, bedeutet eine große Lücke zwischen der blauen und der violetten Insel bei UMAP **nicht**, daß diese beiden Ziffern doppelt so verschieden sind wie zwei näher beieinander liegende Inseln! Ebenso verrät der optische Durchmesser einer Insel nicht deren wahre Streuung, und **K-Means darf niemals auf einem 2D-t-SNE-Plot ausgeführt werden** (clustern Sie im Original- oder PCA-Raum und nutzen Sie t-SNE/UMAP erst danach zur farblichen Darstellung!).

| Verfahren | Grundprinzip | Stärken | Schwächen & Lesewarnung |
|---|---|---|---|
| **PCA** [@pearson1901pca] | Lineare Projektion auf rechtwinklige Achsen maximaler Varianz | Sehr schnell, deterministisch, für neue Daten exakt berechenbar, Abstände global sinnvoll | Übersieht nichtlineare Krümmungen; Gruppen überlappen in 2D häufig |
| **t-SNE** [@vandermaaten2008tsne] | Nichtlinearer Abgleich lokaler Nachbarschafts-Wahrscheinlichkeiten | Trennt komplexe lokale Cluster in 2D oft gestochen scharf | Langsam bei großen $n$; Inselgrößen & Abstände zwischen Inseln **nicht** interpretierbar; nicht für nachgelagertes K-Means! |
| **UMAP** [@mcinnes2018umap] | Nichtlineares Auslegen eines lokalen Nachbarschaftsgraphen | Deutlich schneller als t-SNE, skaliert auf große Daten, erhält grobe Gruppenlage etwas besser | Ebenfalls nichtlineare Verzerrung: primär für Exploration & Visualisierung, abhängig von Hyperparametern |

:::slides-only{minutes="2" subtitle="Methodenvergleich · Stärken & Lesewarnung"}
### PCA vs. t-SNE vs. UMAP: Wann welches Verfahren?

<div class="ml-cols-3">
<div class="ml-card">
<strong>1. PCA (linear, 1901)</strong>
<ul class="ml-pm-list">
<li>Gerade Achsen größter Streuung [@pearson1901pca].</li>
<li class="ml-pm-plus">Schnell, reproduzierbar, global maßstabsgetreu.</li>
<li class="ml-pm-minus">Gekrümmte Gruppen überlappen in 2D [@alpaydin1998digits].</li>
</ul>
</div>
<div class="ml-card">
<strong>2. t-SNE (nichtlinear, 2008)</strong>
<ul class="ml-pm-list">
<li>Hält enge 64-D-Nachbarn lokal als 2D-Inseln zusammen [@vandermaaten2008tsne].</li>
<li class="ml-pm-plus">Trennt lokale Gruppen scharf.</li>
<li class="ml-pm-minus">Langsam; Inselgröße &amp; Lücken zwischen Inseln <strong>bedeutungslos</strong>!</li>
</ul>
</div>
<div class="ml-card">
<strong>3. UMAP (nichtlinear, 2018)</strong>
<ul class="ml-pm-list">
<li>Legt lokalen Nachbarschaftsgraphen in 2D aus [@mcinnes2018umap].</li>
<li class="ml-pm-plus">Viel schneller als t-SNE, etwas stabilere Großstruktur.</li>
<li class="ml-pm-minus">Nur als <em>Visualisierungskarte</em> lesen, nicht darauf K-Means rechnen!</li>
</ul>
</div>
</div>

> **Praxisregel:** Für Vorverdichtung vor K-Means nutzen Sie **PCA**; **t-SNE** und **UMAP** sind reine 2D-Visualisierungslupen ohne metrische Fernabstände!
<!-- notes -->
Die drei Spalten klar gegeneinander abgrenzen: PCA für maßstabsgetreue lineare Vorverdichtung, t-SNE und UMAP als visuelle Lupe für lokale Inseln, aber mit dem strikten Verbot, Zwischenräume mit dem Lineal auszumessen oder darauf K-Means auszuführen.
:::

### Von Zahlentabellen zu unstrukturierten Objekten: Embeddings

Halten wir kurz inne, um den Übergang zum nächsten zentralen Begriff der modernen KI sauber zu verstehen: Bei den Kreditanträgen, Supermarktkunden und den 64-Pixel-Ziffernbildern besaß jedes Objekt **von Anfang an fertige numerische Spalten**, auf denen K-Means oder PCA sofort Abstände ausrechnen konnten. In vielen der spannendsten Anwendungen heute haben Sie anfangs jedoch **überhaupt keine sinnvollen Zahlenspalten**, sondern nackte Symbole oder Identifikatoren: ein Wort wie *„Cappuccino“*, eine Song-ID wie *„Blinding Lights“* oder eine Artikelnummer im Online-Shop. Würden Sie jedem von 100 Millionen Songs einfach eine fortlaufende Nummer von 1 bis 100.000.000 geben, wäre Song 500 rechnerisch „nah“ an Song 501, obwohl das eine ein Kinderlied und das andere Death Metal sein kann!

Wie verwandelt man solche unstrukturierten Objekte überhaupt erst in sinnvolle Punkte im Raum? Die Antwort heißt **Einbettung (*Embedding*)**: Statt daß Menschen mühsam hunderte Eigenschaftsspalten von Hand pflegen, **lernt ein Modell automatisch für jedes Objekt eine feste Zahlenliste (einen Vektor aus z. B. $d = 128$ oder $768$ Koordinaten)** allein daraus, **in welchen Nachbarschaften das Objekt gemeinsam mit anderen auftritt**. Den Durchbruch in der Sprachverarbeitung erzielten **Tomas Mikolov und Kollegen** 2013 bei Google mit **Word2Vec** [@mikolov2013word2vec]: Ein flaches neuronales Netz liest Milliarden Textzeilen und verschiebt die Wortkoordinaten so lange, bis Begriffe, die regelmäßig in ähnlichen Satzkontexten stehen (*„Man erkennt ein Wort an den Begleitern, die es umgeben“*, nach dem Sprachwissenschaftler **John R. Firth, 1957** [@firth1957synopsis]), eng benachbarte Vektoren erhalten (*„Espresso“* landet dicht neben *„Cappuccino“*, weit weg von *„Schraubenschlüssel“*).

**Oren Barkan und Noam Koenigstein** übertrugen genau diesen Mechanismus 2016 bei Microsoft mit **Item2Vec** von Sprache auf Produkte, Filme und Musikstücke [@barkan2016item2vec]: Ersetzt man „Satz“ durch **Einkaufskorb** oder **Nutzer-Playlist** und „Wort“ durch **Artikel** oder **Song**, entsteht ganz ohne manuelle Verschlagwortung ein bedeutungstragender Koordinatenraum:
- Tauchen zwei Lieder tausendfach gemeinsam in *„Late Night Synthwave“*- oder *„Fokus beim Lernen“*-Playlists auf, rücken ihre 128-dimensionalen Vektoren eng zusammen.
- **Was bedeutet dabei „gelernte Kompressionsmerkmale (*latente Dimensionen*)“?** Das Wort *latent* (vom lateinischen *latere*, verborgen sein) beschreibt Eigenschaften, die nicht direkt als Rohspalte gemessen wurden, sondern die der Algorithmus aus Millionen Beobachtungen verdichtet hat. Eine naive **One-Hot-Codierung** würde für 100 Millionen Songs eine unbrauchbare Tabelle mit 100 Millionen Spalten voller Nullen und genau einer Eins anlegen. Stattdessen komprimiert das Embedding-Modell das gesamte Ko-Auftretens-Muster jedes Songs in 128 dichte Kommazahlen. Keine einzelne dieser 128 Zahlen trägt ein festes Etikett wie *„Tempo in BPM“*; vielmehr codieren Richtungen im 128-D-Raum verborgene Mischkonzepte wie *„nächtliche Elektronik-Stimmung“* oder *„akustische Café-Ruhe“*.
- Zum Vergleichen zweier Embeddings nutzt man in hohen Dimensionen meist die **Kosinus-Ähnlichkeit (*Cosine Similarity*)**, die den Winkel zwischen zwei Vektoren mißt ($+1$ = gleiche Richtung / maximal ähnlich, $0$ = rechtwinklig / unabhängig, $-1$ = entgegengesetzt).

**Vorteile und Nachteile von Embeddings im Überblick (und wo sie im Kurs wiederkehren):**
- **Vorteile:**
  1. *Massive Kompression ohne Handarbeit:* Verwandelt Millionen unstrukturierter Wörter, Lieder, Bilder oder Produkte vollautomatisch in kompakte Vektoren fester Länge (z. B. 128 Zahlen), auf denen Suche und Clustering in Millisekunden laufen.
  2. *Feine semantische Nuancen:* Erfaßt Stimmungen, Synonyme und implizite Ähnlichkeiten weit präziser als starre Kategorien oder Stichwortsuche.
  3. *Universeller Baustein:* Einmal gelernte Embeddings lassen sich als fertige Eingabemerkmale für spätere überwachte Modelle (**Teil II & Vorlesung 7**) weiterverwenden.
- **Nachteile & systematische Risiken:**
  1. *Fehlende Interpretierbarkeit einzelner Achsen:* Was genau Koordinate 47 mit dem Wert -0,31 inhaltlich bedeutet, kann kein Mensch direkt ablesen ([Vorlesung 09: Explainable AI](/09-explainable-ai-fairness/)).
  2. *Eingefrorene gesellschaftliche Vorurteile (Bias):* Weil Embeddings unkritisch aus historischen Texten oder Nutzerdaten lernen, bilden sie menschliche Stereotype direkt als geometrische Nähe ab, etwa geschlechtsspezifische Berufs-Assoziationen [@bolukbasi2016debiasing] ([Vorlesung 09: Bias & Fairness](/09-explainable-ai-fairness/)).
  3. *Statischer Vektor & Veralten (Drift):* Klassische Verfahren wie Word2Vec/Item2Vec vergeben pro Wort oder Song nur *einen* festen Vektor (das Wort *„Bank“* erhält denselben Vektor für Parkbank und Geldinstitut!) und veralten bei neuen Trends ([Vorlesung 06: Data Drift](/06-modell-evaluation/)). Erst die **Transformer-Architektur ([Vorlesung 10](/10-sequenzen-transformer-llm/))** erzeugt *kontextabhängige* Embeddings, und in [Vorlesung 11](/11-generative-ai-praxis/) speichern wir Dokument-Embeddings in **Vektordatenbanken für RAG-Systeme**.

:::slides-only{minutes="3" subtitle="Von Zahlentabellen zu Symbolen · Embeddings"}
### Embeddings: Wenn Objekte erst zu Koordinaten werden müssen
<div class="ml-cols">
<div class="ml-card">
<strong>Idee &amp; Ähnlichkeitsmaß</strong>
<ul>
<li><strong>Ausgangsproblem:</strong> Wörter, Songs oder Produkt-IDs besitzen anfangs keine sinnvollen Zahlenspalten.</li>
<li><strong>Word2Vec [@mikolov2013word2vec] &amp; Item2Vec [@barkan2016item2vec]:</strong> Satz &harr; Playlist / Warenkorb, Wort &harr; Song / Artikel; das Modell lernt pro Objekt z. B. <strong>128 latente Koordinaten</strong>.</li>
<li><strong>Kosinus-Ähnlichkeit:</strong> Mißt den Winkel zwischen zwei Vektoren (+1 sehr ähnlich, 0 unabhängig, −1 gegensätzlich).</li>
</ul>
</div>
<div class="ml-card">
<strong>Stärken &amp; Grenzen in der Praxis</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Kompression ohne Hand-Labels:</strong> Verdichtet Millionen Objekte auf feste, schnell durchsuchbare Vektoren.</li>
<li class="ml-pm-plus"><strong>Semantische Nuancen:</strong> Erfaßt Stimmungen und Synonyme viel feiner als starre Kategorien.</li>
<li class="ml-pm-minus"><strong>Intransparente Achsen &amp; Bias:</strong> Einzelkoordinaten sind nicht direkt erklärbar und übernehmen Vorurteile aus den Daten [@bolukbasi2016debiasing] (VL 09).</li>
<li class="ml-pm-minus"><strong>Statisch bei Mehrdeutigkeit:</strong> Kontextabhängige Bedeutungen lösen erst Transformer (VL 10) und RAG-Vektordatenbanken (VL 11).</li>
</ul>
</div>
</div>

> **Einfach gemerkt:** Ein Embedding übersetzt jedes Objekt (Wort, Song, Produkt) in eine feste Zahlenliste (Koordinaten): Was oft im selben Kontext auftaucht, liegt im Raum nah beieinander.
<!-- notes -->
Der Übergang ist jetzt völlig natürlich: Erst hatten wir Zahlen und haben sie geschrumpft (PCA/UMAP); jetzt haben wir Dinge OHNE Zahlen (Songs, Wörter) und lernen ihnen überhaupt erst Koordinaten an! Kurz auch die Kehrseite antippen: Wenn in Texten „Arzt“ öfter neben „er“ und „Pflegekraft“ öfter neben „sie“ steht, speichert das Embedding dieses Vorurteil als geometrische Nähe ab (Bolukbasi et al. 2016; greifen wir in Vorlesung 09 wieder auf).
:::

:::vertiefung{title="Vertiefung 2: Hauptkomponentenanalyse (PCA) über Kovarianzmatrix & Kosinus-Ähnlichkeit bei Embeddings"}
**1. Mathematische Herleitung der ersten Hauptkomponente (PCA) [@pearson1901pca]:**
Sei $Z \in \mathbb{R}^{n \times p}$ die bereits zentrierte und standardisierte Datenmatrix (Spaltenmittelwerte $0$). Wir suchen einen Richtungsvektor $w_1 \in \mathbb{R}^p$ der Länge $\lVert w_1 \rVert_2 = 1$, so daß die darauf projizierten Skalarprodukte $z_i^\top w_1$ maximale Stichprobenvarianz besitzen. Mit der empirischen Kovarianzmatrix $\Sigma = \frac{1}{n-1} Z^\top Z \in \mathbb{R}^{p \times p}$ lautet das Optimierungsproblem:

$$\max_{w_1 \in \mathbb{R}^p} \; w_1^\top \Sigma w_1 \quad \text{unter der Nebenbedingung} \quad w_1^\top w_1 = 1$$

Über den Lagrange-Ansatz $\mathcal{L}(w_1, \lambda) = w_1^\top \Sigma w_1 - \lambda (w_1^\top w_1 - 1)$ liefert Nullsetzen der Ableitung $\nabla_{w_1}\mathcal{L} = 2\Sigma w_1 - 2\lambda w_1 = 0$ unmittelbar die **Eigenwertgleichung**:

$$\Sigma w_1 = \lambda_1 w_1$$

Die erste Hauptkomponente $w_1$ ist somit der **Eigenvektor zum größten Eigenwert $\lambda_1$** der Kovarianzmatrix $\Sigma$, und $\lambda_1$ gibt exakt die erklärte Varianz entlang dieser Achse an! Allgemein liefern die Top-$m$ Eigenvektoren $W_m = [w_1, \dots, w_m]$ die beste lineare Rang-$m$-Approximation der Datenmatrix (in der Praxis numerisch stabil über die Singulärwertzerlegung $Z = U S V^\top$ berechnet). Der Anteil erklärter Gesamtvarianz beträgt $\frac{\sum_{j=1}^{m}\lambda_j}{\sum_{j=1}^{p}\lambda_j}$ (vgl. [Anhang B: Mathematik](/anhang-b-mathematik/)).

**2. Kosinus-Ähnlichkeit vs. Euklidischer Abstand bei Embeddings:**
Für zwei Embedding-Vektoren $u, v \in \mathbb{R}^d$ ist die Kosinus-Ähnlichkeit definiert als:

$$\text{sim}_{\cos}(u, v) = \cos(\theta) = \frac{u^\top v}{\lVert u \rVert_2 \, \lVert v \rVert_2} = \frac{\sum_{j=1}^{d} u_j v_j}{\sqrt{\sum_{j=1}^{d} u_j^2}\sqrt{\sum_{j=1}^{d} v_j^2}} \in [-1, +1]$$

Normiert man alle Embedding-Vektoren vorab auf Einheitslänge ($\lVert u \rVert_2 = \lVert v \rVert_2 = 1$), so gilt für ihren quadrierten euklidischen Abstand die exakte Identität:

$$\lVert u - v \rVert_2^2 = \lVert u \rVert_2^2 + \lVert v \rVert_2^2 - 2 u^\top v = 2 - 2\cos(\theta)$$

Auf längennormierten Embeddings liefern **kleinster euklidischer Abstand** und **größte Kosinus-Ähnlichkeit** also exakt dieselbe Rangfolge der nächsten Nachbarn! Deshalb normieren Systeme wie Spotify ihre 128-D-Vektoren häufig auf Länge $1$ und können dann sowohl K-Means als auch schnelle Skalarprodukt-Suche konsistent im selben Raum einsetzen.
:::

:::slides-only{layout="section" minutes="0.5"}
# Assoziationsregeln
## Warenkorbanalyse: Was wird typischerweise gemeinsam gekauft?
:::

### Assoziationsregeln & Warenkorbanalyse (*Market Basket Analysis*)

Bevor tiefe Embedding-Modelle aufkamen, lösten Handelshäuser und frühe Online-Shops das Problem *„Was wird typischerweise gemeinsam gekauft?“* mit einem besonders leicht interpretierbaren unüberwachten Verfahren: dem Lernen von **Assoziationsregeln (*Association Rule Learning*)**, begründet 1993 von **Rakesh Agrawal, Tomasz Imieliński und Arun Swami** bei IBM Almaden [@agrawal1993association]; den schnellen **Apriori-Algorithmus** zu ihrer Berechnung führten **Rakesh Agrawal und Ramakrishnan Srikant** ein Jahr später ein [@agrawal1994apriori].

Ausgangspunkt ist eine Tabelle mit $N$ Transaktionen (Warenkörben / Kassenzetteln), in der für jeden Einkauf lediglich vermerkt ist, welche Artikel enthalten waren (`True` / `False`). Gesucht sind belastbare Wenn-Dann-Regeln der Form <span style="white-space:nowrap;"><strong>{<em>A</em>}&nbsp;&rArr;&nbsp;{<em>B</em>},</strong></span> wobei *A* als **Vorbedingung (*Antecedent*)** und *B* als **Folge (*Consequent*)** bezeichnet wird (etwa: *„Wenn ein Haushalt eine Espressomaschine kauft, legt er überdurchschnittlich oft auch Entkalker in denselben Warenkorb.“*; ein bekanntes Alltagsbeispiel aus dem Online-Handel zeigt Abbildung 10).

:::slides-and-book{minutes="3" subtitle="Assoziationsregeln · Einstieg" title="Assoziationsregeln: „Kunden kauften auch …“"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/03-orig-amazon-kunden.png" alt="Zugeschnittene Empfehlungsleiste einer Amazon-Produktseite mit der Überschrift Kunden, die diesen Artikel angesehen haben, haben auch angesehen und sieben ähnlichen Whisky-Artikeln" style="background:#ffffff;padding:4px;" />
<span><strong>Abbildung 10:</strong> Co-Occurrence-Empfehlungsleiste im Online-Handel (amazon.de, Screenshot vom 13.10.2020; Bildzitat nach § 51 UrhG); Assoziationsregeln nach Agrawal et al. [@agrawal1993association] &amp; Apriori nach Agrawal &amp; Srikant [@agrawal1994apriori].</span>
</div>
<div class="ml-card">
<strong>Ziel der Market Basket Analysis:</strong>
<ul>
<li><strong>Eingabe &amp; Ausgabe:</strong> Tausende Warenkörbe als Mengen gekaufter Artikel (nur <code>True</code> / <code>False</code>) &rArr; leicht verständliche Regeln <strong>{Vorbedingung <em>A</em>} &rArr; {Folge <em>B</em>}</strong>.</li>
<li><strong>Apriori-Prinzip [@agrawal1994apriori]:</strong> Nur Artikelmengen prüfen, deren Einzelteile schon eine Mindest-Häufigkeit erreichen (spart Milliarden Kombinationen!).</li>
<li><strong>Wichtig:</strong> Gemeinsamer Kauf ist <em>Ko-Auftreten</em>, keine Kausalität!</li>
</ul>
</div>
</div>

> **Praxisnutzen:** Warenkorbregeln sind für Fachabteilungen sofort lesbar und steuern Cross-Selling, Regalplazierung im Supermarkt sowie Produktbündel.
<!-- notes -->
Am zugeschnittenen Amazon-Ausschnitt anknüpfen: Warum ist der Apriori-Algorithmus (Agrawal & Srikant 1994) überhaupt nötig? Bei nur 4.000 Artikeln im Shop gibt es 2 hoch 4.000 mögliche Artikelkombinationen! Das Apriori-Prinzip nutzt eine simple Monotonie-Regel: Wenn „Trüffelöl“ allein schon in weniger als 1 % aller Körbe liegt, kann „Trüffelöl + Pasta“ erst recht nicht in 1 % aller Körbe liegen, also streicht Apriori den gesamten Zweig sofort weg.
:::

Damit Sie aus tausenden möglichen Kandidatenregeln die tatsächlich wertvollen herausfiltern und nicht auf statistische Trivialitäten hereinfallen, müssen Sie **drei Kennzahlen gemeinsam** lesen:

1. **Support (Unterstützung / Grundhäufigkeit):** In welchem Anteil *aller* $N$ Warenkörbe kommen $A$ und $B$ gemeinsam vor?
   $$\text{Support}(A \Rightarrow B) = P(A \cap B) = \frac{\text{Warenkörbe mit } A \text{ und } B}{N}$$
   *Zweck:* Filtert seltene Zufallstreffer heraus, die nur zweimal im Jahr vorkommen.
2. **Confidence (Konfidenz / bedingte Kaufwahrscheinlichkeit):** Wenn Artikel $A$ bereits im Korb liegt, mit welcher Wahrscheinlichkeit liegt dann auch $B$ im selben Korb?
   $$\text{Confidence}(A \Rightarrow B) = P(B \mid A) = \frac{\text{Support}(A \cap B)}{\text{Support}(A)}$$
   *Falle:* Eine Confidence von 95 % klingt überzeugend, ist aber **völlig wertlos**, wenn Artikel $B$ ohnehin in 95 % aller Einkäufe steckt (etwa Plastiktüten im Supermarkt, Milch im Lebensmittelhandel oder Versandkosten im Online-Shop)!
3. **Lift (Hebelwirkung über den Zufall hinaus):** Um welchen **Faktor** steigt die Wahrscheinlichkeit für $B$, wenn $A$ gekauft wurde, verglichen mit der normalen Grundhäufigkeit von $B$?
   $$\text{Lift}(A \Rightarrow B) = \frac{\text{Confidence}(A \Rightarrow B)}{\text{Support}(B)} = \frac{P(A \cap B)}{P(A) \cdot P(B)}$$
   - $\text{Lift} = 1{,}0$: $A$ und $B$ sind statistisch unabhängig (reiner Zufall).
   - $\text{Lift} > 1{,}0$: Echte positive Kaufaffinität (z. B. $\text{Lift} = 3{,}4$ heißt: $3{,}4$-mal wahrscheinlicher als im Durchschnitt!).
   - $\text{Lift} < 1{,}0$: $A$ und $B$ verdrängen einander (Substitute, z. B. zwei konkurrierende Waschmittelmarken).

Wie lehrreich diese **Confidence-Falle** auf echten Daten zuschlägt, zeigt Abbildung 11 anhand unserer Warenkorbanalyse auf den **457 deutschen Bestellungen** im *UCI Online Retail*-Datensatz [@chen2015onlineretail]:

:::slides-and-book{minutes="3" subtitle="Kennzahlen & Confidence-Falle" title="Support, Confidence & Lift: Die Confidence-Falle"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/03-orig-regeln-tabelle.png" alt="Zugeschnittene und vergrößerte Ausgabetabelle der deutschen Online-Retail-Assoziationsregeln mit hervorgehobener Zeile 9 oben (POSTAGE, Confidence 0.958, Lift 1.171) und hervorgehobener Zeile 15 unten (WOODLAND, Confidence 0.833, Lift 3.400)" style="background:#ffffff;padding:2px;" />
<span><strong>Abbildung 11:</strong> Deutsche Assoziationsregeln (457 Körbe, UCI Online Retail Datensatz, CC BY 4.0 [@chen2015onlineretail]).</span>
</div>
<div class="ml-card">
<ul>
<li><strong>Zeile 9 (orange · Confidence-Falle):</strong> <em>Fruits &rArr; POSTAGE</em> hat <strong>95,8 % Confidence</strong>, aber <code>POSTAGE</code> steht auf 81,8 % aller Rechnungen (<strong>Lift 1,17</strong>) &rarr; <strong>Ergebnis: Trivialregel verwerfen.</strong></li>
<li><strong>Zeile 15 (grün · Echter Zusammenhang):</strong> <em>Fruits &rArr; Woodland</em> hat 13,1 % Support, 83,3 % Confidence und <strong>Lift 3,40</strong> (3,4&times; häufiger als Zufall) &rarr; <strong>Ergebnis: Woodland-Set gezielt im Warenkorb empfehlen.</strong></li>
</ul>
</div>
</div>

> **Merksatz:** *Support* zeigt die Grundhäufigkeit, *Confidence* nennt die Trefferquote, aber erst ein **Lift deutlich über 1** belegt einen echten Kaufzusammenhang statt bloßer Zufallstreffer bei Standardartikeln!
<!-- notes -->
Oben sind Zeile 9 und Zeile 15 über die volle Folienbreite sofort lesbar: Wer nur nach Confidence absteigend sortiert (Zeile 9 bis 5), bekommt achtmal hintereinander den nutzlosen Tipp „Empfehlen Sie Versandkosten (POSTAGE)!“ Ein Blick auf consequent support (0.818 = 81,8 %) und lift (1.17) entlarvt die Falle, während Zeile 15 (Fruits → Woodland Snackboxen, Lift 3,40) ein starkes Cross-Selling-Paar liefert.
:::

---

## Case Study

*Stufe 2: Systemarchitektur at Scale & Hands-on-Praxisanalyse*

In unserer zweiteiligen Case Study verbinden wir nun alle Werkzeuge dieses Kapitels: Im **ersten Teil (System Design at Scale)** untersuchen wir Schritt für Schritt, wie **Spotify** über hundert Millionen Musikstücke vollautomatisch über unüberwachte Embeddings und K-Means empfiehlt (und lösen damit unser Versprechen aus [Vorlesung 01](/01-einfuehrung-und-uebersicht/) ein, die Kandidatensuche moderner Recommender-Systeme von innen zu öffnen). Im **zweiten Teil (Hands-on auf Echtdaten)** wechseln wir von der Streaming-Plattform in ein klassisches Handelsunternehmen und wenden Datenbereinigung, K-Means-Kundensegmentierung, Anomalieerkennung und Assoziationsregeln gemeinsam auf den offenen **UCI Online Retail**-Datensatz [@chen2015onlineretail] an.

:::slides-only{layout="section" minutes="0.5"}
# Case Study Teil 1: Spotify
## Unsupervised Learning at Scale für über 100 Millionen Songs
:::

### Teil 1: Unsupervised Learning at Scale am Beispiel der Spotify-Musikempfehlung

Warum kann ein Streaming-Dienst mit **über 100 Millionen Songs** Musikempfehlungen nicht über handgepflegte Genre-Tabellen oder rein überwachtes Lernen lösen? Machen wir eine kurze Überschlagsrechnung (*Back-of-the-Envelope*, wie beim System Design in Vorlesung 1):
- **Unmögliche manuelle Verschlagwortung:** $100.000.000 \text{ Lieder} \times 3 \text{ Minuten} = 300.000.000 \text{ Minuten} \approx \mathbf{570 \text{ Jahre}}$ ununterbrochene Hörzeit. Kein Redaktionsteam der Welt kann diesen Katalog von Hand nach feinen Stimmungen verschlagworten.
- **Starre Genres verfehlen echte Hörsituationen:** Grobe Kategorien wie *„Pop“*, *„Rock“* oder *„Indie“* liefern keine treffsicheren Empfehlungen für konkrete Alltagskontexte wie *„Konzentriertes Programmieren um 23 Uhr“*, *„Regnerischer Sonntagmorgen“* oder *„Intervalltraining im Fitnessstudio“*.
- **Cold-Start-Problem neuer Künstler:** Täglich erscheinen zehntausende neue Titel unbekannter Musikerinnen und Musiker. Ein System, das nur auf globale Klick-Rekorde schaut, würde neue Künstler niemals entdecken.

:::slides-only{minutes="2" subtitle="Case Study Teil 1 · Ausgangsproblem"}
### Warum Spotify bei > 100 Mio. Songs unüberwachtes Lernen braucht
- **Skalierungs-Realität:** $100\text{ Mio. Songs} \times 3\text{ Min.} \approx \mathbf{570\text{ Jahre}}$ reine Hörzeit; manuelle Kuratierung ist unmöglich.
- **Schwäche starrer Genres:** Grobe Kategorien wie *„Pop“* oder *„Electronic“* liefern keine passenden Empfehlungen für feine Hörstimmungen (*Fokus*, *Late Night*, *Workout*).
- **Cold-Start-Problem:** Neue Lieder und Nischen-Künstler haben anfangs kaum Klicks, tauchen aber früh in ersten thematischen Nutzer-Playlists auf [@chen2018spotify].
- **System-Anforderung (aus VL 01):** Training darf offline Stunden dauern, aber die Empfehlung beim Abspielen muß online in **wenigen Millisekunden** stehen!

> **Design-Idee:** Statt redaktionell gepflegter Empfehlungen nutzt Spotify Millionen **öffentlicher Nutzer-Playlists** als implizites kollektives Hörgedächtnis.
<!-- notes -->
Die 570-Jahre-Rechnung kurz wirken lassen und direkt die Verbindung zu System Design aus Vorlesung 01 (Instagram/YouTube) ziehen: Wir haben einen gigantischen Katalog (> 100 Mio. Items) und ein striktes Millisekunden-Budget beim Abruf.
:::

Wie baut man daraus eine vollautomatische, in Millisekunden antwortende Empfehlungspipeline? Spotify veröffentlichte für die Forschung unter anderem das **Spotify Million Playlist Dataset** (1 Million nutzererstellte Playlists mit über 2 Millionen eindeutigen Songs im Rahmen der *ACM RecSys Challenge 2018* [@chen2018spotify]). Die grundlegende industrielle Architektur kombiniert **Embeddings**, **K-Means-Clustering** und **Approximate Nearest Neighbors (ANN)** in vier aufeinander aufbauenden Stufen (Abbildung 12):

:::slides-and-book{minutes="2.5" subtitle="Case Study Spotify · Systemarchitektur" title="Überblick: Die vierstufige Spotify-Empfehlungspipeline"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/03-spotify-pipeline.drawio.svg" alt="Vierstufige Architektur-Pipeline von links nach rechts: 1 Implizite Rohdaten aus Millionen öffentlichen User-Playlists, 2 Item2Vec Embeddings in einem 128-D Vektorraum mit mehrstündigem Offline-Training, 3 K-Means Indexierung in tausende Stimmungs-Cluster zur Reduktion des Suchraums um Faktor über 1.000, 4 Echtzeit-Empfehlung über Approximate Nearest Neighbors in unter 20 Millisekunden" />
<span class="ml-caption">Abbildung 12: Zusammenspiel von Embeddings [@barkan2016item2vec], K-Means [@lloyd1982kmeans] und Nachbarschaftssuche für die schnelle Kandidatengenerierung (<em>Candidate Retrieval</em>, vgl. Vorlesung 1 [@covington2016youtube]).</span>
</div>

> **Architektur-Kniff:** Das teure Lernen der Vektoren und Cluster läuft **offline** im Hintergrund; zur **Online-Laufzeit** muß das System nur noch im passenden lokalen Cluster nach den nächsten Nachbarn suchen!
<!-- notes -->
Hier schließt sich der Kreis zu Vorlesung 01 (Instagram & YouTube Candidate Retrieval): In Box 1 betonen, daß gemeinsames Auftreten von Songs echtes Hörverhalten und -stimmung abbildet; in Box 2 erklären, warum 128 Dimensionen gewählt werden (genug Ausdruckskraft für feine Nuancen, aber kompakt genug im RAM für Millisekunden-Suche über 100 Mio. Vektoren).
:::

Verfolgen wir die vier Stufen nun konkret Schritt für Schritt an einem anschaulichen Ausschnitt:

**Schritt 1 (Unstrukturierte Playlists als Rohsignal) & Schritt 2 (Transformation in 128-D-Embeddings):**
Millionen Hörerinnen und Hörer stellen weltweit eigene Playlists für bestimmte Stimmungen zusammen, etwa *„Late Night“* mit `[Blinding Lights, Starboy, The Night We Met]` oder *„Synthwave“* mit `[Blinding Lights, Midnight City, Resonance]` (Abbildung 13). Das Embedding-Modell (**Item2Vec** [@barkan2016item2vec], analog zu **Word2Vec** [@mikolov2013word2vec]) behandelt jede Playlist als „Satz“ und jeden Song als „Wort“. **Warum wählt man in der Praxis häufig genau $d = 128$ Dimensionen?** Diese Zahl ist ein bewährter technischer Kompromiß. Mit nur 3 oder 10 Zahlen ließen sich tausende feine Subkulturen, Sprachen und Stimmungen von 100 Millionen Liedern nicht trennscharf abbilden. Bei 4.096 Zahlen pro Song würden dagegen Hauptspeicherbedarf ($100\text{ Mio.} \times 128 \times 4\text{ Byte} \approx 51\text{ GB}$ gegenüber $> 1{,}6\text{ TB}$!) und Abrufzeit explodieren; zudem steigt das Risiko von Überanpassung. In 128 Dimensionen erkennt man ähnlichen Playlist-Kontext unmittelbar am **geringen Vektorabstand** (Abbildung 14): *Blinding Lights* und *Midnight City* erhalten sehr ähnliche Koordinaten, während *Sweet Child O' Mine* oder *Lofi Study* weit entfernt liegen:

:::slides-and-book{minutes="1.5" subtitle="Case Study Spotify · Schritt 1" title="Schritt 1: Öffentliche Nutzer-Playlists als implizites Rohsignal"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-orig-spotify-schritt1.png" alt="Schritt 1 Input: Fünf unstrukturierte Nutzer-Playlists wie Late Night, Chill Beats, Rock Hits, Synthwave und Focus & Study mit jeweils drei beispielhaften Songtiteln" style="background:#ffffff;padding:8px;" />
<span class="ml-caption">Abbildung 13: Öffentliche Nutzer-Playlists als Rohsignal – gemeinsames Auftreten bildet Hörverhalten und Stimmung ab [@chen2018spotify].</span>
</div>

> **Signal ohne Hand-Labels:** *Blinding Lights* taucht gemeinsam mit *Starboy* und *Midnight City* in thematischen Playlists auf – das reicht als Trainingsgrundlage!
<!-- notes -->
Die Beispiel-Playlists jetzt in voller Größe zeigen: Blinding Lights steht sowohl in Playlist #1 (Late Night) als auch in Playlist #4 (Synthwave, zusammen mit Midnight City). Genau aus Millionen solcher Ko-Auftreten lernt das Modell im nächsten Schritt die Vektoren.
:::

:::slides-and-book{minutes="1.5" subtitle="Case Study Spotify · Schritt 2" title="Schritt 2: Transformation in 128-D Song-Embeddings (Item2Vec)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-orig-spotify-schritt2.png" alt="Schritt 2 Embedding-Tabelle: Vier Songs Blinding Lights, Midnight City, Sweet Child O' Mine und Lofi Study dargestellt als Zeilen mit 128 gelernten Zahlenwerten von Dim 1 bis Dim 128" style="background:#ffffff;padding:8px;" />
<span class="ml-caption">Abbildung 14: Beispielhafte 128-D-Song-Embeddings nach Item2Vec [@barkan2016item2vec]: Ähnlicher Playlist-Kontext erzeugt geringen Vektorabstand (<em>Blinding Lights</em> &harr; <em>Midnight City</em>).</span>
</div>

> **Aha-Moment:** Keine einzige der 128 Spalten wurde von einem Menschen benannt oder ausgefüllt; der gesamte Vektorraum entsteht unüberwacht aus gemeinsamem Playlist-Auftreten!
<!-- notes -->
Die 128-D-Tabelle in voller Breite zeigen: Blinding Lights (0.428, -0.105, +0.891) und Midnight City (0.395, -0.112, +0.844) liegen im Vektorraum eng beieinander, während Sweet Child O' Mine und Lofi Study in ganz anderen Richtungen liegen.
:::

**Schritt 3 (Vorfilterung über K-Means-Clustering) & Schritt 4 (Millisekunden-Empfehlung per ANN):**
Selbst mit kompakten 128-D-Vektoren wäre eine exakte Abstandsberechnung zwischen Ihrem gerade gehörten Lied und **allen 100 Millionen Katalog-Songs** bei Millionen gleichzeitigen Nutzern viel zu rechenintensiv. Deshalb unterteilt **K-Means** den 128-dimensionalen Vektorraum offline in tausende grobe Nachbarschafts-Cluster (die der Mensch zur Kontrolle per t-SNE oder UMAP in 2D sichtbar machen kann, Abbildung 15). Hört eine Studentin nun *Blinding Lights* (roter Stern in Abbildung 16), muß die **Approximate-Nearest-Neighbor-Suche (ANN)** zur Laufzeit nur noch das zugehörige lokale Cluster (und ein bis zwei angrenzende Nachbarcluster) durchsuchen und liefert in wenigen Millisekunden die engsten Vektornachbarn (*Midnight City*, *Starboy*, *Resonance*) als nächste Wiedergabevorschläge:

:::slides-and-book{minutes="2" subtitle="Case Study Spotify · Schritt 3" title="Schritt 3: K-Means-Vorfilterung im Vektorraum"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/03-orig-spotify-schritt3.png" alt="Schritt 3 K-Means-Vorfilterung im Vektorraum als vereinfachte 2D-t-SNE-Projektion mit drei klar getrennten Stimmungs-Clustern Lo-Fi/Study oben (Coffee Shop, Lofi Study), Synthwave/Pop rechts (Midnight City, Blinding Lights) und Classic Rock unten links (Hotel California, Sweet Child O' Mine)" style="background:#ffffff;padding:6px;" />
<span class="ml-caption">Abbildung 15: K-Means-Indexierung des 128-D-Song-Raums (illustrative 2D-Projektion mittels t-SNE [@vandermaaten2008tsne]): Millionen Titel werden offline in tausende Stimmungs-Cluster unterteilt.</span>
</div>

> **Wichtig:** Das echte K-Means-Clustering läuft im 128-dimensionalen Embedding-Raum; die 2D-t-SNE-Projektion dient ausschließlich uns Menschen zur Anschauung!
<!-- notes -->
Die große, sauber entzerrte Grafik zeigen und ausdrücklich betonen: K-Means teilt offline den 128-D-Raum (nicht das 2D-t-SNE-Bild!) in tausende lokale Nachbarschaften und verkleinert den Suchraum damit um mehr als Faktor 1.000.
:::

:::slides-and-book{minutes="2" subtitle="Case Study Spotify · Schritt 4" title="Schritt 4: Echtzeit-Suche via Approximate Nearest Neighbors (ANN)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-orig-spotify-schritt4.png" alt="Schritt 4 Echtzeit-Empfehlung via Approximate Nearest Neighbors: Um den aktuellen Song Blinding Lights als roter Stern spannt sich ein lokaler gestrichelter Suchradius, der #1 Midnight City, #2 Starboy und #3 Resonance als nächste Nachbarn findet" style="background:#ffffff;padding:6px;" />
<span class="ml-caption">Abbildung 16: Lokale ANN-Nachbarschaftssuche rund um den aktuell gehörten Titel (<em>Blinding Lights</em>, schematische 2D-Sicht) im vorab bestimmten Cluster.</span>
</div>

> **Technischer & wirtschaftlicher Hebel:** Kein manuelles Tagging, Millisekunden-Latenz dank K-Means-Vorfilterung und ein starker **Netzwerkeffekt**: Je mehr Playlists Nutzer erstellen, desto präziser werden die Empfehlungen!
<!-- notes -->
Statt 100 Millionen Abstände zu berechnen, prüft ANN nur wenige tausend Kandidaten rund um das passende Clusterzentrum und liefert Midnight City, Starboy und Resonance in unter 20 Millisekunden.
:::

*(Ausblick auf das reale Gesamtsystem: Um selbst einen völlig neuen Song zu empfehlen, der noch in **gar keiner** Playlist liegt, kombiniert Spotify diese Playlist-Embeddings zusätzlich mit Audio-Spektrogramm-Netzen aus [Vorlesung 08](/08-computer-vision-cnn/) sowie einem überwachten Ranking-Modell aus Teil II & III, das im zweiten Schritt Ihre persönliche Skip- und Hörhistorie einrechnet.)*

:::slides-only{layout="section" minutes="0.5"}
# Case Study Teil 2: Online Retail
## Vom Streaming-Katalog zur Unternehmenspraxis: Segmente, Ausreißer & Warenkörbe
:::

### Teil 2: Hands-on-Fallstudie auf dem UCI Online Retail Datensatz

Nach der globalen Streaming-Architektur wechseln wir bewußt die Perspektive in ein klassisches mittelständisches Handelsunternehmen: Wie führt man auf einer ganz normalen Bestelldatenbank Schritt für Schritt eine vollständige unüberwachte Analyse von den unbereinigten Rohdaten bis zu belastbaren Kundensegmenten, Ausreißer-Prüfungen und Warenkorbregeln durch?

Grundlage ist der frei unter **CC BY 4.0** veröffentlichte **UCI Online Retail Datensatz** von **Daqing Chen** (London South Bank University [@chen2015onlineretail]). Er dokumentiert sämtliche **541.909 Bestellpositionen** eines britischen Online-Händlers für Geschenkartikel und Wohnaccessoires zwischen dem 01.12.2010 und dem 09.12.2011.

#### Schritt 1: Blick in die Rohdaten & gezielte Datenbereinigung (*Data Cleaning*)

Jede Zeile der Rohdatei entspricht **einer einzelnen Rechnungsposition** (nicht einem ganzen Einkauf!). Ein Blick auf vier exemplarische Originalzeilen in Tabelle 2 zeigt sofort die Struktur und die versteckten Tücken des Datensatzes:

| `InvoiceNo` | `StockCode` | `Description` | `Quantity` | `InvoiceDate` | `UnitPrice` (£) | `CustomerID` | `Country` |
|---|---|---|---|---|---|---|---|
| 536365 | 85123A | WHITE HANGING HEART T-LIGHT HOLDER | 6 | 2010-12-01 08:26 | 2,55 | 17850 | United Kingdom |
| 536365 | 71053 | WHITE METAL LANTERN | 6 | 2010-12-01 08:26 | 3,39 | 17850 | United Kingdom |
| 536365 | 84406B | CREAM CUPID HEARTS COAT HANGER | 8 | 2010-12-01 08:26 | 2,75 | 17850 | United Kingdom |
| **C536379** | D | Discount | **-1** | 2010-12-01 09:41 | 27,50 | 14527 | United Kingdom |

*Tabelle 2: Originalausschnitt aus `Online Retail.xlsx` [@chen2015onlineretail]: Die ersten drei Zeilen gehören zur selben Bestellung (`InvoiceNo` = 536365); die vierte Zeile mit vorangestelltem `C` ist eine Storno- bzw. Rabattbuchung mit negativer Menge.*

Eine systematische Qualitätsprüfung mit `df.isna().sum()` und Filterabfragen (wie in Vorlesung 2 gelernt) deckt vier Datenprobleme auf, die wir vor jedem Algorithmus sauber behandeln müssen:
1. **9.288 Storno-Positionen (`InvoiceNo` beginnt mit `"C"`):** Jedes vorangestellte `C` steht für *Cancellation* (Stornierung oder Gutschrift mit negativer Stückzahl). Blieben diese Zeilen im Datensatz, würden sie Umsätze künstlich verzerren und bei der Warenkorbanalyse abgebrochene Käufe als echte Empfehlungen mitzählen!
2. **1.454 Zeilen ohne Artikelbeschreibung (`Description` ist `NaN`)** sowie Buchungszeilen mit `Quantity <= 0` oder `UnitPrice <= 0` (Lagerkorrekturen, Gratis-Muster).
3. **135.080 Zeilen ohne Kundennummer (`CustomerID` ist `NaN`):** Rund ein Viertel aller Zeilen stammt von Gastbestellungen ohne registriertes Kundenkonto.
4. **Bewußte Gabelung der Pipeline:** Für die **Kundensegmentierung (RFM)** müssen wir Einkäufe über das ganze Jahr pro Person zusammenfassen; dafür sind Zeilen ohne `CustomerID` unbrauchbar, und nach Bereinigung bleiben **397.884 gültige Kaufpositionen von 4.338 eindeutigen Kunden**. Für die **Warenkorbanalyse (Schritt 5)** müssen wir dagegen nur wissen, welche Artikel auf *derselben Rechnung* (`InvoiceNo`) standen; dort behalten wir Gastbestellungen bewußt bei, um kein wertvolles Kaufmuster zu verschenken!

```python
import pandas as pd

df = pd.read_excel("Online Retail.xlsx")
df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df["Description"] = df["Description"].str.strip()

# 1. Stornos ("C..."), leere Artikelnamen sowie Null-/Negativpreise entfernen
valid = df[
    (~df["InvoiceNo"].str.startswith("C"))
    & df["Description"].notna()
    & (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0)
].copy()
valid["LineTotal"] = valid["Quantity"] * valid["UnitPrice"]

# 2. Für Kundensegmentierung: nur Zeilen mit bekannter CustomerID (397.884 Zeilen -> 4.338 Kunden)
cust_sales = valid.dropna(subset=["CustomerID"]).copy()
```

#### Schritt 2: Feature Engineering mit dem RFM-Modell & Diagnose der extremen Schiefe

Auf einer rohen Bestellpositionstabelle kann K-Means noch keine Kunden gruppieren, weil ein Stammkunde dort mit hunderten Einzelzeilen vertreten ist und ein Einmalkäufer nur mit einer einzigen. Wir verdichten die 397.884 Zeilen daher per `groupby("CustomerID")` auf **eine Profilzeile pro Kunde** mit den drei klassischen **RFM-Verhaltensmerkmalen** (Stichtag `ref_date` ist ein Tag nach der letzten Rechnung im Datensatz, also der 10.12.2011):

```python
ref_date = cust_sales["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = cust_sales.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda s: (ref_date - s.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("LineTotal", "sum"),
)
```

Ein Blick auf `rfm.describe()` über alle **4.338 Kunden** offenbart, warum ein direkter Aufruf von K-Means hier stark verzerren würde:
- **Recency ($R$, Tage seit letztem Kauf):** Minimum 1 Tag, Median 51 Tage, Mittelwert 92,5 Tage, Maximum 374 Tage.
- **Frequency ($F$, Anzahl getrennter Bestellungen):** Minimum 1, Median 2 Bestellungen, 75 %-Quantil 5 Bestellungen, aber das Maximum liegt bei **209 Bestellungen** (fast jeden zweiten Werktag eine Bestellung!).
- **Monetary ($M$, Gesamtumsatz in £):** Minimum 3,75 £, **Median 674,50 £**, 75 %-Quantil 1.661,70 £, Mittelwert 2.054,30 £, aber das Maximum schießt auf **280.206 £** hoch (mehr als das **415-fache** des typischen Kunden!).

#### Schritt 3: Warum `log1p` + `StandardScaler` vor `KMeans` unverzichtbar sind (mit Gegenprobe)

Um diese extrem rechtsschiefen und in völlig verschiedenen Einheiten (Tage, Bestellanzahl, Pfund) gemessenen Spalten für die euklidische Abstandsmessung tauglich zu machen, verketten wir drei präzise abgestimmte Schritte:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X_rfm_log = np.column_stack([
    np.log1p(rfm["Recency"]),
    np.log1p(rfm["Frequency"]),
    np.log1p(rfm["Monetary"]),
])
X_rfm_scaled = StandardScaler().fit_transform(X_rfm_log)
rfm["Segment"] = KMeans(n_clusters=4, random_state=0, n_init=10).fit_predict(X_rfm_scaled)
```

- **Was leistet `np.log1p(x)` $= \ln(1 + x)$?** Der Logarithmus übersetzt riesige absolute Pfund-Sprünge in **relative Größenordnungen**: Zwischen einem 50-£-Kleinkäufer und einem 500-£-Kunden liegt derselbe Faktor 10 wie zwischen 500 £ und 5.000 £ oder zwischen 5.000 £ und 50.000 £. Auf der Rohskala lägen die ersten beiden nur 450 £ auseinander, die letzten beiden dagegen 45.000 £; auf der Log-Skala sind beide Abstände exakt gleich groß ($\Delta \approx 2{,}30$). Das $+1$ verhindert lediglich mathematische Undefiniertheit bei Nullwerten ($\ln(1 + 0) = 0$).
- **Was leistet `StandardScaler`?** Selbst nach der Log-Transformation besitzen Log-Tage (Wertebereich 0,7 bis 5,9), Log-Bestellungen (0,7 bis 5,3) und Log-Umsatz (1,6 bis 12,5) unterschiedliche Mittelwerte und Streuungen. Die z-Score-Standardisierung bringt alle drei Achsen auf Mittelwert 0 und Standardabweichung 1, damit K-Means Aktualität, Treue und Umsatz gleich gewichtet.
- **Die harte Gegenprobe (Was passiert auf genau diesen Daten *ohne* `log1p` und `StandardScaler`?):** Führen Sie `KMeans(n_clusters=4)` direkt auf den unvorbereiteten `rfm`-Rohwerten aus, zählt rechnerisch nur die quadrierte Pfund-Spalte: **Cluster 0 verschluckt 4.300 der 4.338 Kunden (99,1 %!) in einem einzigen Riesenklumpen**, während die übrigen drei Cluster lediglich **31**, **5** und **2** extreme Großhändler abtrennen. Ohne `log1p` und `StandardScaler` lernen Sie über 99 % Ihrer Kundschaft buchstäblich gar nichts!

#### Schritt 4: Wertebereiche und Geschäftsstrategie der vier Kundensegmente

Transformieren wir die gefundenen vier Gruppen zurück in echte Tage, Bestellungen und britische Pfund, entsteht ein klares Bild der Kundenbasis (Tabelle 3 und Abbildung 17):

| Durch Menschen definierter Segmentname | Anzahl Kunden (Anteil) | Anteil am Gesamtumsatz | Wann letzter Kauf? (*Recency*: Median & IQR) | Bestellungen (*Frequency*: Median & IQR) | Wie viel Geld? (*Monetary*: Median, IQR & Spannweite) | Konkrete operative Maßnahme |
|---|---|---|---|---|---|---|
| **1. Stammkunden** | **714** (16,5 %) | **64,8 %** (~65 %) | Vor **8 Tagen** (IQR 3–16 Tage) | **10 Käufe** (IQR 7–15, bis 209) | Median **3.739 £** (IQR 2.361–6.393 £, Min–Max 809–280.206 £) | VIP-Betreuung, früher Zugang zu neuen Kollektionen, bevorzugter Versand; keine pauschalen Rabatte nötig. |
| **2. Solide Käufer** | **1.168** (26,9 %) | **23,7 %** (~24 %) | Vor **57 Tagen** (IQR 31–89 Tage) | **4 Käufe** (IQR 3–5, bis 14) | Median **1.352 £** (IQR 925–2.030 £, Min–Max 322–77.184 £) | Saisonale Produktempfehlungen (aus Warenkorbregeln!) nach ~45 Tagen Inaktivität, um den Übergang ins Stammkundensegment zu fördern. |
| **3. Gelegenheitskäufer** | **832** (19,2 %) | **5,2 %** (~5 %) | Vor **17 Tagen** (IQR 8–25, max. 51 Tage) | **2 Käufe** (IQR 1–3, bis 7) | Median **483 £** (IQR 290–732 £, Min–Max 35–3.861 £) | Frische Neukunden mit kleinem Korb: zeitnaher Zweitkauf-Anreiz oder Mindestbestellwert-Schwelle für kostenlosen Versand. |
| **4. Abgewandert** | **1.624** (37,4 %) | **6,2 %** (~6 %) | Vor **174 Tagen** (IQR 81–264, bis 374 Tage) | **1 Kauf** (IQR 1–2, bis 6) | Median **297 £** (IQR 164–438 £, Min–Max 4–2.169 £) | Einmaliger, automatisierter Rückgewinnungs-Test; kein teures Werbebudget verschwenden, falls keine Reaktion erfolgt. |

*Tabelle 3: Vollständiges empirisches Profil (Median, Interquartilsabstand Q25–Q75 sowie Minimum–Maximum) und abgeleitete Maßnahmen für die vier K-Means-Segmente auf dem UCI Online Retail Datensatz ($n = 4.338$ Kunden [@chen2015onlineretail]).*

Beachten Sie insbesondere den Unterschied zwischen Segment 3 und Segment 4: Beide weisen relativ niedrige Gesamtumsätze auf (483 £ vs. 297 £), doch während Segment 3 erst vor im Median **17 Tagen** aktiv eingekauft hat (hohes Entwicklungspotential!), liegt der letzte Kauf in Segment 4 bereits **174 Tage** (fast ein halbes Jahr) zurück. Erst die dreidimensionale Kombination aus $R$, $F$ und $M$ trennt vielversprechende Neukunden sauber von Karteileichen (Abbildung 17):

:::slides-and-book{minutes="3" subtitle="Case Study Teil 2 · E-Commerce-Praxis (UCI Online Retail)" title="Von Spotify zum Online-Handel: 4.338 Kunden in vier RFM-Segmente teilen"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/03-retail-rfm.png" alt="Zweigeteilte Auswertung auf 4.338 Kunden des UCI Online Retail Datensatzes: Links Streudiagramm Recency in Tagen gegen logarithmischen Gesamtumsatz mit vier farblich getrennten Segmenten Stammkunden, Solide Käufer, Gelegenheitskäufer und Abgewandert; rechts Balkendiagramm der Umsatzanteile, in dem die 714 Stammkunden allein 65 Prozent des Gesamtumsatzes erwirtschaften" />
<span class="ml-caption">Abbildung 17: K-Means ($k = 4$, nach <code>log1p</code>-Entzerrung &amp; <code>StandardScaler</code>) auf 4.338 Kunden des UCI Online Retail Datensatzes [@chen2015onlineretail]: Stammkunden (Median 8 Tage, 3.739 £), Solide Käufer (57 Tage, 1.352 £), Gelegenheitskäufer (17 Tage, 483 £), Abgewandert (174 Tage, 297 £).</span>
</div>

> **Warum `log1p` + Skalierung?** Ohne Vorverarbeitung wirft K-Means **4.300 von 4.338 Kunden (99,1 %) in einen einzigen Topf**; erst entzerrt & skaliert zeigt sich, daß **714 Stammkunden (16,5 %)** allein **65 % des Umsatzes** tragen!
<!-- notes -->
Saubere Überleitung von Spotify zum Online-Shop: Nach 100 Mio. Songs schauen wir uns jetzt eine klassische Bestelldatenbank (UCI Online Retail, 541.909 Zeilen, nach Storno-Bereinigung 4.338 Kunden) an. Die Gegenprobe nennen: Ohne log1p und StandardScaler landen 4.300 Kunden in Cluster 0 und 31 / 5 / 2 Großhändler in den anderen drei Clustern! Mit log1p + StandardScaler trennen sich Stammkunden (letzter Kauf Median 8 Tage, 3.739 Pfund) sauber von Soliden Käufern (57 Tage, 1.352 Pfund), frischen Gelegenheitskäufern (17 Tage, 483 Pfund) und Abgewanderten (174 Tage, 297 Pfund).
:::

#### Schritt 5: Großhändler-Anomalien (`IsolationForest`) & Warenkorbregeln (`Apriori`) im Detail

Auf exakt demselben Datensatz beantworten nun unsere beiden weiteren unüberwachten Werkzeuge zwei unmittelbare Folgefragen des Händler-Teams:

1. **Welche Einzelkonten verhalten sich völlig anders als normale Privatkunden?**
   Ein Aufruf von `IsolationForest(n_estimators=100, contamination=0.01, random_state=42)` auf den 4.338 Kundenprofilen markiert genau **44 Ausreißer-Konten** (Abbildung 18 in Gelb). Schaut man diese 44 Punkte im Log-Log-Diagramm genauer an, erkennt man sofort **zwei wirtschaftlich grundverschiedene Ausreißer-Gruppen**:
   - *Rechts oben (30 bis 209 Bestellungen, 10.000 £ bis 280.206 £ Umsatz):* Gewerbliche **B2B-Wiederverkäufer und Einrichtungshäuser**, die den Online-Shop wie einen Großhändler nutzen und eigene Rahmenverträge statt Endkunden-Marketing brauchen.
   - *Links oben (nur 1 bis 2 Bestellungen, aber 77.184 £ bzw. 168.470 £ Umsatz!):* Seltene Einzel-Großaufträge. Prüft man diese beiden Kundennummern in den Rohdaten nach, entdeckt man eine aufschlußreiche Besonderheit des Datensatzes: Es handelt sich um massive Einzelbestellungen (z. B. 80.995 Papier-Bastelvögel in einer einzigen Rechnung!), die wenige Minuten später in einer `C`-Storno-Rechnung komplett wieder storniert wurden! Ohne die Anomalieerkennung wäre dieser Buchungsfehler unbemerkt im Jahresumsatz von Segment 2 bzw. Segment 1 verschwunden!

:::slides-and-book{minutes="2" subtitle="Case Study Teil 2 · Anomalieerkennung" title="Großhändler-Anomalien im UCI Online Retail Datensatz"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/03-retail-anomalien.png" alt="Log-Log-Streudiagramm Anzahl Bestellungen gegen Gesamtumsatz für 4.338 Online-Retail-Kunden: Isolation Forest markiert 44 extreme Großbesteller oben rechts und oben links in Gelb" />
<span class="ml-caption">Abbildung 18: Anomalieerkennung (1 %) per Isolation Forest [@liu2008isolation] auf 4.338 Kunden [@chen2015onlineretail]: trennt 44 extreme B2B-Großkunden und Storno-Einzelfälle vom Privatkundengeschäft.</span>
</div>

> **Key-Account- & Fehler-Alarm:** Oben rechts sitzen gewerbliche Wiederverkäufer, oben links zwei extreme Einzelbestellungen (77 Tsd. & 168 Tsd. £), die sofort wieder storniert wurden!
<!-- notes -->
Im Log-Log-Plot auf die beiden gelben Gruppen zeigen: Oben rechts sind echte B2B-Großhändler (bis 209 Bestellungen / 280.000 £), oben links zwei extreme Einmal-Buchungen, die wenige Minuten später per C-Storno rückgängig gemacht wurden.
:::

2. **Welche konkreten Produkte gehören im Shop als Set zusammen?**
   Für die Warenkorbanalyse in Großbritannien (18.019 bereinigte Rechnungen in `valid` inklusive Gastbestellungen über 3.996 Artikel) gruppieren wir alle Positionen derselben `InvoiceNo` zu einer booleschen Matrix (`True`, sobald ein Artikel mindestens einmal im Korb lag) und starten den **Apriori-Algorithmus** [@agrawal1994apriori] (`mlxtend`):

```python
from mlxtend.frequent_patterns import apriori, association_rules

basket_uk = (
    valid[valid["Country"] == "United Kingdom"]
    .groupby(["InvoiceNo", "Description"])["Quantity"]
    .sum().unstack().fillna(0) > 0
)
freq_items = apriori(basket_uk, min_support=0.02, use_colnames=True)
rules_uk = association_rules(freq_items, metric="lift", min_threshold=1.2)
rules_uk = rules_uk.sort_values("lift", ascending=False)
```

   Warum taucht in Großbritannien übrigens **keine** `POSTAGE`-Falle wie zuvor bei den deutschen Bestellungen auf? Weil der Händler seinen Sitz in Großbritannien hat und Inlandspakete ohne separate Auslands-Portoposition (`POSTAGE`) abrechnet, während auf fast jeder deutschen Auslandsrechnung (81,8 %) `POSTAGE` als eigene Zeile verbucht wurde! Unter den **218 gefundenen britischen Regeln** ab 2 % Mindest-Support (Confidence bis 90,3 %, Lift bis 27,20, dargestellt in Abbildung 19) stechen sofort hochgradig stimmige **Dekorations- und Geschirr-Serien** hervor:
   - <span style="white-space:nowrap;">`{WOODEN STAR CHRISTMAS SCANDINAVIAN}` &rArr; `{WOODEN HEART CHRISTMAS SCANDINAVIAN}`:</span> Support 2,0 % (368 Körbe), Confidence **76,8 %**, **Lift 27,20** (wird über 27-mal häufiger zusammen gekauft als bei Zufall!).
   - *Grüne + rosafarbene Regency-Teetasse* &rArr; *pinkfarbene Regency-Teetasse*: Support 2,7 % (492 Körbe), Confidence **70,3 %**, **Lift 18,04** (wer zwei Farben der Geschirrserie sammelt, legt in 7 von 10 Fällen auch die dritte Farbe dazu).

   Aus solchen Regeln mit hohem Lift leitet der Shop unmittelbar konkrete Maßnahmen ab: **3er-Sparbündel auf der Produktseite**, automatische *„Vervollständigen Sie Ihr Set“*-Hinweise im Warenkorb sowie benachbarte Lagerplätze im Versandzentrum, damit Picker zusammengehörige Artikel ohne Laufwege greifen können.

:::slides-and-book{minutes="2" subtitle="Case Study Teil 2 · Warenkorbanalyse" title="218 Warenkorbregeln im UCI Online Retail Datensatz (UK)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/03-retail-regeln.png" alt="Streudiagramm von 218 gefundenen UK-Assoziationsregeln auf valid mit Support auf der X-Achse, Confidence bis 0,90 auf der Y-Achse und farblich codiertem Lift bis 27,2" />
<span class="ml-caption">Abbildung 19: Warenkorbanalyse (UK, <code>valid</code>, 18.019 Körbe [@chen2015onlineretail]): 218 Apriori-Regeln [@agrawal1994apriori] ab 2 % Support mit Lift bis 27,2 für gezieltes Cross-Selling.</span>
</div>

> **Gesamtbild:** Auf ein und demselben Rohdatensatz liefert Data Cleaning saubere Käufe, *K-Means* die Kundenstrategie, *Isolation Forest* die B2B-Sonderfälle und *Apriori* die konkreten Produktempfehlungen!
<!-- notes -->
Im Plot auf die gelb leuchtenden Spitzenpunkte links oben zeigen: Das Weihnachts-Deko-Set erreicht über 27-fachen Lift gegenüber Zufall. Zusammen mit RFM und Isolation Forest sehen die Studierenden hier den kompletten unüberwachten Werkzeugkasten auf einem einzigen Datensatz!
:::

> **Begleitendes `uv`- & Colab-Notebook (Hands-on Unsupervised Learning):** Reproduzieren Sie Data Cleaning (`valid` vs. `cust_sales`), RFM-Segmentierung inkl. `log1p`-Gegenprobe, `IsolationForest`, `Apriori` (`POSTAGE`-Falle & 218 UK-Regeln) sowie die Stufe-3-Challenge (`DBSCAN` & `PCA`) selbständig im Übungs-Notebook ([`03_online_retail_unsupervised.ipynb`](/notebooks/exercises/03_online_retail_unsupervised.ipynb) · [In Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/03_online_retail_unsupervised.ipynb)) und vergleichen Sie Ihre Ergebnisse mit der Musterlösung ([`03_online_retail_unsupervised_loesung.ipynb`](/notebooks/solutions/03_online_retail_unsupervised_loesung.ipynb) · [Lösung in Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/03_online_retail_unsupervised_loesung.ipynb)). Lokal genügt im Projektverzeichnis `uv sync && uv run jupyter lab`.

---

## Zusammenfassung

*Stufe 1 bis 2: Kritische Einordnung & Praxisregeln*

:::slides-only{layout="section" minutes="0.5"}
# Zusammenfassung & Ausblick
## Stärken, Grenzen & Brücke zum überwachten Lernen (Teil II)
:::

### Entdecken, nicht beweisen: Stärken und Grenzen des unüberwachten Lernens

Ziehen wir am Ende von **Teil I (Grundlagen: Daten & Muster)** eine nüchterne Bilanz. In älteren Praxisleitfäden liest man mitunter, unüberwachtes Lernen sei „besonders einfach anwendbar“, weil man sich das mühsame Beschriften von Trainingsdaten spare. Das Gegenteil ist richtig: **Gerade weil die richtige Antwort $y$ fehlt, verlangt unüberwachtes Lernen besonders viel methodische Sorgfalt.** Ein überwachtes Modell in [Vorlesung 04](/04-ueberwachtes-lernen-regression/) wird Ihnen unmittelbar in Euro oder Prozent anzeigen, wie stark seine Vorhersage danebenliegt; K-Means hingegen gibt *immer* bunt eingefärbte Gruppen aus, selbst auf reinem Zufallsrauschen oder unskalierten Hausnummern!

:::slides-only{minutes="2.5" subtitle="Kritische Bilanz"}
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

> **Leitsatz zum Abschluß von Teil I:** Unüberwachtes Lernen liefert strukturierte **Hypothesen und Repräsentationen**, keine fertigen Beweise!
<!-- notes -->
Diese Gegenüberstellung schärft das kritische Urteilsvermögen: „Einfach aufrufen“ (.fit_predict) dauert in Python eine Sekunde; beurteilen, ob die gefundenen Cluster stabil, fair und geschäftlich nützlich sind, ist die eigentliche Kunst.
:::

### Praxis-Checkliste: 5 Regeln für jedes unüberwachte Projekt

| Prüfpunkt | Warum er unverzichtbar ist | Typischer Anfängerfehler |
|---|---|---|
| **1. Erst Ausreißer prüfen, dann skalieren** | Extreme Meßfehler verzerren Mittelwert $\bar{x}_j$, Standardabweichung $s_j$ und jedes K-Means-Zentrum. | Ungereinigte, unskalierte Rohspalten direkt in `KMeans().fit()` übergeben. |
| **2. Mehrere $k$ & Zufallsstarts vergleichen** | Ellbogen, Silhouette und Stabilität über verschiedene Seeds zeigen, ob überhaupt reale Gruppenstruktur vorliegt. | Das erstbeste $k$ wählen und glatte Grenzen für Naturgesetze halten. |
| **3. Formannahme hinterfragen** | K-Means erkennt nur konvexe („kugelige“) Wolken; bei Ketten, Geodaten oder Rauschen `DBSCAN` testen. | K-Means blind auf geografische Koordinaten oder Zeitverläufe anwenden. |
| **4. 2D-Projektionen nur lokal deuten** | t-SNE und UMAP zeigen Nachbarschafts-Inseln, verzerren aber Inselgrößen und globale Zwischenräume. | Auf einem 2D-t-SNE-Plot Abstände abmessen oder darauf K-Means trainieren. |
| **5. Warenkorbregeln nach Lift filtern** | Hohe *Confidence* entsteht oft allein durch allgegenwärtige Bestseller oder Versandgebühren (`POSTAGE`). | Regeln ausschließlich nach *Confidence* sortieren und Trivialitäten empfehlen. |

---

## Ausblick

*Über Vorlesungsniveau hinaus & Start in Teil II*

Zwei moderne Entwicklungen haben die Grundideen dieser Vorlesung zum Motor der heutigen KI-Revolution gemacht:
- **Self-Supervised Learning & Contrastive Embeddings:** Große Sprachmodelle ([Vorlesung 10](/10-sequenzen-transformer-llm/)) und moderne Bild-Text-Modelle wie *CLIP* [@radford2021clip] starten ihr Training nicht mit Millionen teurer Hand-Labels, sondern wandeln unbeschriftete Rohdaten in Milliarden kleiner Lücken- oder Nachbarschaftsaufgaben um (*„Welches Wort folgt im Kontext?“*, *„Welches Bild und welche Bildunterschrift gehören im Embedding-Raum eng zusammen?“*). Das ist die direkte Skalierung des *Word2Vec*- und *Item2Vec*-Prinzips auf tiefe Transformer-Architekturen.
- **Vektordatenbanken (*Vector Databases*) & Retrieval-Augmented Generation (RAG):** Weil sich heute nicht nur Songs, sondern ganze Fachbücher, PDFs, Verträge und Bilder als hochdimensionale Embeddings speichern lassen, nutzen moderne Unternehmens-KI-Systeme genau dieselbe **Approximate-Nearest-Neighbor-Suche** wie Spotify (z. B. *HNSW*-Graphen [@malkov2020hnsw] oder produktquantisierte K-Means-Indizes in *FAISS* [@johnson2021faiss], *pgvector* oder *Qdrant*), um einem Sprachmodell in Millisekunden die relevantesten Textpassagen herauszusuchen ([Vorlesung 11](/11-generative-ai-praxis/)).

Damit schließen wir **Teil I (Grundlagen: Daten & Muster)** ab. In [Vorlesung 04 (Überwachtes Lernen I: Regression)](/04-ueberwachtes-lernen-regression/) schlagen wir das nächste große Kapitel auf: Was wird möglich, wenn wir zu unseren Merkmalen $X$ tatsächlich die **wahre Zielgröße $y$ kennen** (etwa Immobilienpreise, Umsätze oder Diagnosen), und über welchen universellen Mechanismus *lernt* eine Maschine aus ihren eigenen Vorhersagefehlern?

:::slides-only{minutes="2.5" subtitle="Ausblick & Start in Teil II"}
### Ausblick & Nächste Woche (Vorlesung 4: Überwachtes Lernen I)
<div class="ml-cols">
<div class="ml-card">
<strong>Über Vorlesungsniveau hinaus</strong>
<ul>
<li><strong>Self-Supervised Learning:</strong> Skaliert das Kontext-Prinzip von Word2Vec/Item2Vec auf heutige Sprach- und Bild-Foundation-Models wie CLIP [@radford2021clip] (VL 10).</li>
<li><strong>Vektordatenbanken (HNSW [@malkov2020hnsw], FAISS [@johnson2021faiss]):</strong> Dieselbe Millisekunden-Nachbarschaftssuche wie bei Spotify treibt heute <em>RAG-Wissenssysteme</em> an (VL 11).</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche: Start in Teil II!</strong>
<ul>
<li><strong>Von <em>X</em> zu (<em>X</em>, <em>y</em>):</strong> Erstmals kennt der Algorithmus die richtige Antwort (z. B. echte Miet- oder Hauspreise).</li>
<li><strong>Verlustfunktionen (Loss):</strong> Wie mißt ein Modell seinen eigenen Vorhersagefehler?</li>
<li><strong>Gradient Descent:</strong> Der universelle Lernmechanismus hinter fast jedem ML- und Deep-Learning-Modell!</li>
</ul>
</div>
</div>

> **Nächste Woche (Vorlesung 4):** Wie *lernt* ein Modell überhaupt aus Fehlern? Wir öffnen den Motorraum des überwachten Lernens!
<!-- notes -->
Teil I rund abschließen: VL 01 hat den Systemrahmen gespannt, VL 02 das menschliche Datenhandwerk gelegt, VL 03 gezeigt, wie Maschinen ohne Labels Struktur und Embeddings finden. Ab VL 04 (Teil II) lernen Maschinen gezielt Vorhersagen anhand bekannter Zielwerte y!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Systemanalyse*

Prüfen Sie Ihr Verständnis entlang der drei Schwierigkeitsstufen:

**Stufe 1 (Verständnis):**

1. Was unterscheidet **unüberwachtes Lernen** grundlegend von überwachtem Lernen, und warum kann ein Smartphone Gesichter zwar automatisch gruppieren, aber nicht von selbst benennen?
2. Warum dominiert auf den unskalierten Kreditdaten das Monatseinkommen zu **99,9 %** den euklidischen Abstand, und wie behebt die **z-Score-Standardisierung** dieses Problem?
3. Erklären Sie am `POSTAGE`-Beispiel aus dem Online-Retail-Datensatz, warum eine Assoziationsregel mit **95,8 % Confidence** trotzdem praktisch nutzlos sein kann und welche Kennzahl den Irrtum aufdeckt.

**Stufe 2 (Anwendung):**

4. Öffnen Sie im Abschnitt *Detaillierung* zuerst das K-Means-Experiment (`03_clustering_skalierung.py`): Stellen Sie $k = 4$ ein, lassen Sie K-Means einmal **ohne** und einmal **mit** Skalierung bis zum Ende laufen und vergleichen Sie die Clustergrößen sowie die Form der Gruppen. Öffnen Sie anschließend im Abschnitt *Anomalieerkennung* das Isolation-Forest-Experiment (`03_isolation_forest.py`) und vergleichen Sie 0 %, 2 % und 12 % erwarteten Anomalie-Anteil.
5. Welches unüberwachte Verfahren wählen Sie jeweils und warum: (a) GPS-Standorte von Leihrollern in einer Stadt entlang gewundener Uferstraßen gruppieren und falsch abgestellte Einzelroller im Park als Rauschen markieren; (b) 10.000 Sensormessungen einer Turbine ohne vorherige Schadensbeispiele auf plötzliche Fehlfunktionen überwachen; (c) 50 stark korrelierte Fragebogen-Items einer psychologischen Studie linear auf drei Hauptfaktoren verdichten?

**Stufe 3 (Vertiefung & kritische Systemanalyse):**

6. Ein Datenanalyst projiziert 50.000 Kundenprofile mit 80 Spalten per **t-SNE** auf zwei Dimensionen, führt anschließend auf diesen zwei t-SNE-Koordinaten **K-Means mit $k = 5$** aus und berichtet dem Vorstand: *„Gruppe A und Gruppe B liegen im Plot doppelt so weit auseinander wie Gruppe A und C; außerdem ist Gruppe D vom Durchmesser her unser homogenstes Segment.“* Benennen Sie **drei methodische Fehler** in dieser Argumentation und schlagen Sie eine saubere Pipeline vor.

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
1. **Unüberwacht vs. überwacht & Foto-App:** Im unüberwachten Lernen existieren nur Eingabemerkmale $X$ ohne Zielwerte $y$. Die Foto-App berechnet für jedes Gesicht ein hochdimensionales Embedding und faßt nahe Vektoren zu Clustern (Person 1, Person 2) zusammen; welcher reale Name zu Person 1 gehört, steckt nicht in den Pixeln und muß erst vom Menschen als Etikett ergänzt werden.
2. **99,9 % Einkommensdominanz & z-Score:** Weil im euklidischen Abstand Differenzen quadriert werden ($\Delta \text{Einkommen}^2 \approx 2.000^2 = 4.000.000$ vs. $\Delta \text{Kredit}^2 \approx 100^2 = 10.000$), übertönt die Spalte mit den größeren Zahlenwerten alle anderen. Die z-Score-Standardisierung $z_{i,j} = (x_{i,j} - \bar{x}_j)/s_j$ bringt jede Spalte auf Mittelwert $0$ und Standardabweichung $1$, so daß Abweichungen fair in Standardabweichungen gemessen werden.
3. **Confidence-Falle (`POSTAGE`):** `Confidence(A -> B) = P(B | A)` mißt nur, wie oft `POSTAGE` auftritt, *wenn* `Snack Boxes` gekauft wurden (95,8 %). Da `POSTAGE` aber bereits in 81,8 % *aller* deutschen Bestellungen enthalten ist, lag die Grundwahrscheinlichkeit vorher schon fast genauso hoch. Erst der **Lift** $= 0{,}958 / 0{,}818 = 1{,}17$ (nahe $1{,}0$) deckt auf, daß fast keine zusätzliche Kaufaffinität vorliegt.
4. **Interaktive Experimente:** Ohne Skalierung bei $k = 4$ entstehen in `03_clustering_skalierung.py` vier rein vertikale Einkommensbänder (mit einer sehr großen Gruppe links und einer winzigen rechts). Mit aktivierter Standardisierung teilen sich auch mittlere Einkommen sauber in niedrige vs. hohe Kreditsummen auf. In `03_isolation_forest.py` markiert der Regler exakt 0 Punkte bei 0 %, rund 12 Punkte bei 2 % und rund 74 Punkte bei 12 %: Die Zahl der markierten Ausreißer folgt direkt Ihrer Vorgabe `contamination`.
5. **Verfahrenswahl:** (a) **DBSCAN**, weil Uferstraßen nicht-konvexe, langgezogene Formen bilden und Einzelroller im Park als Rauschen (Label -1) erkannt werden sollen; (b) **Isolation Forest**, weil er schnell in vielen Dimensionen seltene Abweichungen ohne gelabelte Schadenshistorie isoliert; (c) **Hauptkomponentenanalyse (PCA)** nach Standardisierung, weil sie korrelierte Variablen linear entlang maximaler Varianz auf wenige orthogonale Hauptachsen komprimiert.
6. **Drei Fehler der t-SNE-Pipeline:** (1) *Globale Abstände überinterpretiert:* In t-SNE sind große Zwischenräume zwischen getrennten Inseln nicht metrisch vergleichbar („doppelt so weit“ ist falsch). (2) *Inselgröße überinterpretiert:* t-SNE gleicht lokale Dichten künstlich an; der optische Durchmesser verrät nicht die wahre Streuung eines Segments. (3) *Clustering auf 2D-t-SNE:* t-SNE kann durch Zufallsrauschen und den `perplexity`-Parameter Schein-Inseln erzeugen. *Saubere Pipeline:* Merkmale sinnvoll transformieren und mit `StandardScaler` skalieren $\rightarrow$ ggf. moderate lineare Vorverdichtung mit **PCA** (z. B. auf 15–20 Hauptkomponenten mit > 90 % erklärter Varianz) $\rightarrow$ **K-Means / DBSCAN** in diesem Raum berechnen und mit Silhouette + Fachprofilen validieren $\rightarrow$ t-SNE/UMAP erst *ganz am Ende* ausschließlich zur 2D-Visualisierung einfärben.
:::

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen
- **Lehrbuch-Einstieg (Open Access):** *James, Witten, Hastie, Tibshirani & Taylor (2023, ISLP, Kapitel 12: Unsupervised Learning)* [@james2023islp] erklärt PCA, K-Means und hierarchisches Clustering mit klaren Python-Beispielen und ist auf [statlearning.com](https://www.statlearning.com/) kostenlos abrufbar.
- **Klassiker zu Clustering & Gütemaßen:** *Lloyd (1982)* [@lloyd1982kmeans] und *MacQueen (1967)* [@macqueen1967kmeans] sind die beiden Ursprungspublikationen zu K-Means; *Arthur & Vassilvitskii (2007)* [@arthur2007kmeanspp] begründen die heute übliche `k-means++`-Initialisierung; *Thorndike (1953)* [@thorndike1953elbow] legte den Grundstein der Ellbogen-Heuristik, *Rousseeuw (1987)* [@rousseeuw1987silhouettes] führte die Silhouetten-Analyse ein, und *Ester et al. (1996)* [@ester1996dbscan] präsentierten DBSCAN für beliebig geformte Cluster mit Rauschen.
- **Anomalieerkennung, Projektion, Embeddings & Warenkörbe:** *Liu, Ting & Zhou (2008)* [@liu2008isolation] ist das überraschend leicht lesbare Originalpaper zum Isolation Forest; *Pearson (1901)* [@pearson1901pca], *van der Maaten & Hinton (2008)* [@vandermaaten2008tsne] und *McInnes, Healy & Melville (2018)* [@mcinnes2018umap] bilden das Fundament für PCA, t-SNE und UMAP (illustriert auf dem UCI-Zifferndatensatz von *Alpaydin & Kaynak, 1998* [@alpaydin1998digits]); *Firth (1957)* [@firth1957synopsis], *Mikolov et al. (2013)* [@mikolov2013word2vec], *Barkan & Koenigstein (2016)* [@barkan2016item2vec], *Bolukbasi et al. (2016)* [@bolukbasi2016debiasing] und *Chen et al. (2018)* [@chen2018spotify] zeigen den Weg von Wort- zu Song-Embeddings samt ihren Bias-Risiken; *Agrawal, Imieliński & Swami (1993)* [@agrawal1993association] begründeten die Warenkorbanalyse und *Agrawal & Srikant (1994)* [@agrawal1994apriori] den Apriori-Algorithmus (erprobt auf *Chens UCI Online Retail Datensatz* [@chen2015onlineretail]); *Malkov & Yashunin (2020)* [@malkov2020hnsw] und *Johnson, Douze & Jégou (2021)* [@johnson2021faiss] dokumentieren schnelle ANN-Suchstrukturen; und *Keegan & Eastwood (2023)* [@keegan2023xandr] zeigen am Xandr-Fall die gesellschaftliche Kehrseite automatischer Profilbildung.

### Weitere Links

- [Visualizing K-Means Clustering (Naftali Harris)](https://www.naftaliharris.com/blog/visualizing-k-means-clustering/): Interaktiver Simulator, in dem Sie Startzentren selbst setzen und K-Means auf verschiedensten Punktformen beobachten können.
- [Visualizing DBSCAN Clustering (Naftali Harris)](https://www.naftaliharris.com/blog/visualizing-dbscan-clustering/): Anschauliche Live-Animation, wie Radius `eps` und `minPoints` dichtebasierte Cluster Schritt für Schritt wachsen lassen.
- [How to Use t-SNE Effectively (Distill.pub)](https://distill.pub/2016/misread-tsne/): Herausragender interaktiver Fachartikel dazu, warum Clustergrößen und Abstände in t-SNE täuschen können.
- [Embedding Projector (Google / TensorFlow)](https://projector.tensorflow.org/): Interaktiver 3D-Explorer im Browser, mit dem Sie echte Wort- und Bild-Embeddings per PCA, t-SNE und UMAP drehen und nach nächsten Nachbarn durchsuchen können.
- [UCI Machine Learning Repository: Online Retail Dataset (CC BY 4.0)](https://archive.ics.uci.edu/dataset/352/online+retail): Offizielle Datensatz-Seite unserer E-Commerce-Fallstudie.
