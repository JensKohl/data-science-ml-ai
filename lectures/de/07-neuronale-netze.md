---
id: "07"
order: 7
act: 3
title: "Neuronale Netze & Deep Learning Grundlagen"
subtitle: "Vom künstlichen Neuron über Backpropagation zum ersten PyTorch-Modell"
leitfrage: "Wie funktionieren Neuronale Netze, und warum lösen sie Probleme, an denen klassische Modelle scheitern?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Wenn Ihr Smartphone beim Joggen automatisch erkennt, ob Sie gerade ebenmäßig laufen, eine Treppe hinaufsteigen oder nach einem Sturz reglos am Boden liegen, wertet es in Echtzeit Hunderte roher Meßpunkte aus Beschleunigungssensor und Gyroskop aus [@anguita2013har]. Ihr Smartphone erhält dabei keine fertige Tabelle mit einer Spalte „Treppensteigen“, sondern lediglich einen fortlaufenden Strom hunderter einzelner Beschleunigungs- und Drehraten-Meßwerte pro Sekunde.

Warum stoßen die klassischen Modelle aus **[Vorlesung 04](/04-ueberwachtes-lernen-regression/) bis [06](/06-modell-evaluation/)** hier an eine Grenze? In **[Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/)** haben wir gesehen, daß Entscheidungsbäume, Random Forests und Gradient Boosting auf **strukturierten, heterogenen Tabellen** (wie Patienten-Stammdaten, Kreditanträgen oder Marketing-Kampagnen) bis heute oft die erste Wahl sind [@grinsztajn2022tabular; @mcelfresh2023tabzilla]: Dort trägt jede einzelne Spalte (etwa *Alter = 68 Jahre* oder *Thrombozyten < 150*) bereits eine klare fachliche Bedeutung, so daß wenige Wenn-Dann-Einteilungen genügen. Auf **rohen Sensorsignalen, Audiodaten oder hochdimensionalen dichten Merkmalsräumen** sagt ein einzelner Meßpunkt (*„Beschleunigung zum Zeitpunkt $t = 0{,}42\,\text{s}$ beträgt $+0{,}13\,g$“*) dagegen für sich allein fast nichts aus. Erst das Zusammenspiel Hunderter benachbarter Werte bildet ein sinnvolles Muster wie Schrittfrequenz, Bewegungsenergie oder Körperhaltung.

Früher mußten Fachleute solche Merkmale in wochenlanger Handarbeit konstruieren (**Feature Engineering**, vgl. **[Vorlesung 02](/02-grundlagen-data-science/)**). **Künstliche Neuronale Netze (*Artificial Neural Networks*, KNN)** und **Tiefes Lernen (*Deep Learning*)** gehen einen grundlegend anderen Weg: Ihre Zwischenschichten formen die benötigten Merkmale (*interne Repräsentationen*) **selbständig Schicht für Schicht direkt aus den Rohdaten** [@rumelhart1986backprop; @goodfellow2016deeplearning]. Genau diese **automatische Merkmalsbildung** nennt man in der Fachsprache **Repräsentationslernen (*Representation Learning*)**, und sie markiert den Beginn von **Teil III (Deep Learning & Verantwortung)** unseres Kurses:

- **Gesundheit, Sport & Psychologie:** Tragbare Sensoren (*Wearables*), EKG-/EEG-Auswertungen und Stimmprofile liefern kontinuierliche Signalströme, in denen mehrschichtige Netze Bewegungsmuster, Schlafphasen oder Herzrhythmusstörungen erkennen, ohne daß jede Schwingungsform vorab von Hand als Formel programmiert werden muß [@anguita2013har].
- **Wirtschaft, Plattformen & Empfehlungssysteme:** Sobald Millionen Zeilen laufend in Paketen (*Mini-Batches*) eintreffen und numerische Merkmale mit gelernten **Einbettungen (*Embeddings*, [Vorlesung 03](/03-unueberwachtes-lernen/))** kombiniert werden (wie im zweistufigen Ranking von Instagram und YouTube aus **[Vorlesung 01](/01-einfuehrung-und-uebersicht/)** [@covington2016youtube; @meta2023instagram]), spielen tiefe Netze ihre Skalierbarkeit voll aus.
- **Fundament für alle modernen KI-Systeme:** Jedes System, das wir in den kommenden Wochen behandeln, von spezialisierten Bildnetzen (**[Vorlesung 08](/08-computer-vision-cnn/)**) über **Transformer und große Sprachmodelle ([Vorlesung 10](/10-sequenzen-transformer-llm/) und [11](/11-generative-ai-praxis/))** bis zu **KI-Agenten ([Vorlesung 12](/12-agentic-ai/))**, besteht im Kern aus denselben Bausteinen, die Sie heute kennenlernen.

:::slides-only{minutes="2.5" subtitle="Start in Teil III: Deep Learning"}
### Warum Neuronale Netze? Wenn Rohdaten keine direkt verwendbaren Merkmale liefern
- **Rückblick Vorlesung 04 bis 06:** Auf strukturierten Tabellen (*Alter, Laborwert, Zinssatz*) trägt jede Spalte bereits eine feste Fachbedeutung; **Baum-Ensembles** sind dort stark [@grinsztajn2022tabular].
- **Herausforderung bei Sensoren, Audio & Text:** Ein Smartphone-Sensor liefert Hunderte roher Meßpunkte pro Sekunde [@anguita2013har]; ein einzelner Meßwert allein hat kaum Aussagekraft.
- **Kernidee von Deep Learning:** Statt Merkmale mühsam von Hand zu programmieren (*Feature Engineering*), lernt ein mehrschichtiges Netz **geeignete Zwischenmerkmale selbständig aus den Daten** [@goodfellow2016deeplearning].
- **Grundlage für den weiteren Kurs:** Dieselben Bausteine tragen Computer Vision (VL 08) sowie Transformer, Sprachmodelle und Agenten (VL 10 bis 12).

> Ein Neuronales Netz kombiniert gewichtete Summen, Verlustfunktionen, Gradient Descent und Validierung (Vorlesung 04 bis 06) so, daß es komplexe Muster direkt aus Rohdaten lernen kann.
<!-- notes -->
Mit dem Smartphone in der Hosentasche einsteigen: Woher weiß das Gerät, ob Sie sitzen, stehen oder Treppen steigen? Auf 1.152 rohen Beschleunigungswerten bricht unsere Logistische Regression aus Vorlesung 05 auf rund 58 % Genauigkeit ein, während ein kleines mehrschichtiges Netz heute über 90 % erreicht, ganz ohne handgebaute Frequenzformeln.
:::

Wie ordnet sich **Deep Learning** präzise gegenüber den bisherigen Verfahren ein? Empirische Vergleichsstudien von **Léo Grinsztajn, Edouard Oyallon und Gaël Varoquaux (2022)** [@grinsztajn2022tabular] sowie die breit angelegte Benchmark-Untersuchung **TabZilla** von **Duncan McElfresh et al. (2023)** [@mcelfresh2023tabzilla] zeigen ein klares, praxisnahes Bild: Auf klassischen, unregelmäßigen Tabellen mit gemischten Kategorien, schiefen Verteilungen und harten Schwellenwerten bleiben Gradient Boosting und Random Forests selbst bei größeren Stichproben erstaunlich oft vorn. Neuronale Netze gewinnen dagegen systematisch dort die Oberhand, wo **(1)** dichte, kontinuierliche oder unstrukturierte Rohsignale vorliegen, **(2)** riesige Datenströme inkrementell in kleinen Paketen (*Mini-Batches*) verarbeitet und mit Embeddings verknüpft werden oder **(3)** verschiedene Datentypen (*multimodal*: Zahlen, Signale, Text, Bild) gemeinsam in einem einzigen End-to-End-Modell gelernt werden.

:::slides-only{minutes="2.5" subtitle="Einordnung nach Teil II"}
### Wo stehen wir? Klassisches Tabellen-ML vs. Neuronale Netze
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Stärken von Baum-Ensembles (VL 05) [@grinsztajn2022tabular; @mcelfresh2023tabzilla]</strong>
<ul>
<li><strong>Heterogene Tabellen:</strong> Gemischte Spalten, Ausreißer &amp; scharfe Wenn-Dann-Schwellen.</li>
<li><strong>Wenig Aufwand:</strong> Kaum Skalierung nötig, schnelles Training auf CPU.</li>
<li><strong>Uninformative Spalten:</strong> Werden von Bäumen beim Split leicht ignoriert.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Stärken Neuronaler Netze (ab VL 07) [@goodfellow2016deeplearning; @prince2023udl]</strong>
<ul>
<li><strong>Automatische Merkmalsbildung (Repräsentationslernen):</strong> Verdeckte Schichten formen passende Zwischenmerkmale direkt aus rohen Signalen, Audio, Text &amp; Bildern.</li>
<li><strong>Skalierung &amp; Streaming:</strong> Trainiert in kleinen <em>Mini-Batches</em> auf Millionen Zeilen &amp; GPUs.</li>
<li><strong>Baukasten-Prinzip:</strong> Beliebig kombinierbar mit Embeddings (VL 03) &amp; multimodalen Daten.</li>
</ul>
</div>
</div>
</div>

> **Einordnung:** Deep Learning ersetzt die Methoden aus Teil II nicht pauschal, sondern erschließt genau jene Datenwelten, in denen einzelne Rohspalten erst durch gelernte Kombinationen Bedeutung erhalten.
<!-- notes -->
Wichtige Erwartungsklärung gleich zu Beginn: Studierende sollen nicht mit dem Irrglauben herausgehen, Deep Learning schlage auf jeder kleinen Excel-Tabelle automatisch XGBoost. Beides hat sein klares Einsatzgebiet.
:::

Nach diesem siebten Kapitel können Sie:
1. Erklären, wie ein einzelnes **künstliches Neuron (*Perzeptron*)** aufgebaut ist, warum es mit Sigmoid-Aktivierung exakt unserer **Logistischen Regression** aus **Vorlesung 05** entspricht und weshalb die populäre Gehirn-Analogie in die Irre führt [@mcculloch1943neuron; @rosenblatt1958perceptron].
2. Anhand des historischen **XOR-Problems** [@minsky1969perceptrons] begründen, warum ein einzelnes Neuron nur eine Gerade ziehen kann, weshalb ein mehrschichtiges Netz **ohne** nicht-lineare Aktivierungsfunktion algebraisch wieder zu einer einzigen Geraden kollabiert und warum erst eine **nicht-lineare Aktivierung** im Hidden Layer beliebige Funktionen approximierbar macht [@cybenko1989approximation; @leshno1993multilayer].
3. Die Architektur eines **Mehrschichtigen Perzeptrons (*Multi-Layer Perceptron*, MLP)** samt Parameterzahl, den wichtigsten Aktivierungsfunktionen (**ReLU** [@fukushima1969relu; @nair2010relu], **GELU** [@hendrycks2016gelu], **Sigmoid**, **Tanh**, **Softmax**) und den passenden Ausgabeschichten für Regression, binäre und Mehrklassen-Klassifikation bestimmen.
4. Den **4-Schritte-Trainingszyklus** (**Forward Pass → Verlustberechnung → Backpropagation → Gewichts-Update**) [@linnainmaa1976autodiff; @werbos1974backprop; @rumelhart1986backprop], das Zusammenspiel von **Batch-Größe, Epochen, Lernrate und Optimierer (SGD vs. AdamW)** [@kingma2015adam; @loshchilov2019adamw] sowie Gegenmaßnahmen gegen typische Schwächen (**Vanishing Gradients, tote ReLUs, Overfitting → Dropout & Early Stopping** [@hanson1990stochastic; @srivastava2014dropout]) anwenden.
5. In **PyTorch** [@paszke2019pytorch] ein eigenes `nn.Module` mit sauberem Trainings- und Prüfzyklus (`model.train()` vs. `model.eval()`) auf **1.152 rohen Smartphone-Sensordaten** (UCI HAR [@anguita2013har]) umsetzen und bewerten.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# 1. Kurze Einführung
## Vom einzelnen Neuron zur Macht der Nicht-Linearität
:::

### Die Black Box öffnen: Ein künstliches Neuron ist ein alter Bekannter

Der Begriff *Neuronales Netz* klingt nach Neurowissenschaft und geheimnisvoller Denkmaschine. Öffnen wir jedoch einen einzelnen Knoten (*Node*) eines solchen Netzes, erleben wir eine unmittelbare Überraschung: **Sie kennen diesen Baustein bereits vollständig aus Vorlesung 04 und Vorlesung 05.**

Ein einzelnes **künstliches Neuron** (oft auch **Perzeptron** genannt) führt für einen Eingabevektor $x = (x_1, x_2, \dots, x_p)$ lediglich zwei elementare Rechenschritte aus (Abbildung 1):
1. **Gewichtete Summe plus Bias:** Jeder Eingang $x_j$ wird mit einem lernbaren **Gewicht** $w_j$ multipliziert (das angibt, wie stark und in welche Richtung dieses Merkmal den Knoten beeinflußt); dazu kommt ein **Bias** $b$ als Grundverschiebung, damit der Knoten auch dann feuern kann, wenn alle Eingaben gleich null sind:
   $$z = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b = w^\top x + b$$
   Das ist buchstäblich die lineare Gleichung aus **Vorlesung 04**!
2. **Aktivierungsfunktion $\phi(z)$:** Das Zwischenergebnis $z$ wird anschließend durch eine nicht-lineare Funktion geschickt, die die Ausgabe $a = \phi(z)$ des Knotens formt. Setzen wir für $\phi(z)$ speziell die S-förmige **Sigmoid-Funktion** $\sigma(z) = 1 / (1 + e^{-z})$ ein, erhalten wir **eins zu eins die Logistische Regression aus Vorlesung 05** [@cox1958logistic].

Ebenso wichtig ist eine klare Abgrenzung, **was ein künstliches Neuron *nicht* ist**: Als der Neurophysiologe **Warren McCulloch** und der Logiker **Walter Pitts** im Jahr **1943** das erste mathematische Schwellenwert-Neuron formulierten [@mcculloch1943neuron] und der Psychologe **Frank Rosenblatt** daraus **1958** das lernfähige **Perzeptron** entwickelte [@rosenblatt1958perceptron], ließen sich beide von Nervenzellen im Gehirn inspirieren. Moderne künstliche Netze ahmen jedoch **kein biologisches Gehirn** nach: Echte Nervenzellen kommunizieren über zeitlich getaktete elektrochemische Spannungsimpulse (*Spikes*), hunderte Botenstoffe und komplexe lokale Umbauprozesse. Ein künstliches Neuron ist dagegen eine einfache, glatt ableitbare Rechenfunktion, die genau deshalb auf Grafikkarten milliardenfach parallel ausgewertet werden kann.

:::slides-only{minutes="2.5" subtitle="Mentaler Anker"}
### Vom linearen Modell zum künstlichen Neuron: Was steckt dahinter?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Was ein künstliches Neuron tatsächlich berechnet</strong>
<ol>
<li><strong>Gewichtete Summe (VL 04):</strong> Multipliziert Eingaben <em>xⱼ</em> mit Gewichten <em>wⱼ</em> und addiert den Bias <em>b</em> zum Score <em>z = wᵀx + b</em>.</li>
<li><strong>Aktivierung (VL 05):</strong> Schickt <em>z</em> durch eine nicht-lineare Funktion <em>a = φ(z)</em>.</li>
<li><strong>Aha-Effekt:</strong> Mit <em>φ = Sigmoid</em> ist ein einzelnes Neuron <strong>exakt unsere Logistische Regression!</strong></li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Was es NICHT ist (Abgrenzung zur Biologie)</strong>
<ul>
<li><strong>Historische Inspiration:</strong> McCulloch &amp; Pitts (1943) [@mcculloch1943neuron] sowie Rosenblatt (1958) [@rosenblatt1958perceptron].</li>
<li><strong>Keine Biologie:</strong> Keine elektrochemischen Impulse, keine Synapsen-Biochemie, kein „Denken“.</li>
<li><strong>Reine Algebra:</strong> Differenzierbare Rechenknoten, optimiert mit Gradient Descent (VL 04).</li>
</ul>
</div>
</div>
</div>

> Ein einzelnes künstliches Neuron berechnet eine gewichtete Summe plus Bias mit anschließender Aktivierungsfunktion: Mit Sigmoid entspricht das exakt der Logistischen Regression aus Vorlesung 05.
<!-- notes -->
Hier fällt bei vielen Studierenden die Ehrfurcht vor dem Begriff „Neuronales Netz“ ab: Ein einzelner Knoten ist keine Magie, sondern unsere vertraute Geradengleichung plus eine einfache Knick- oder S-Kurve dahinter.
:::

:::slides-and-book{minutes="3.0" subtitle="Gewichtete Summe, Bias & Aktivierung" title="Übersicht Neuron (Perzeptron)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/07-neuron-anatomie.drawio.svg" alt="Übersicht eines künstlichen Neurons von links nach rechts: Links die Eingaben x_1, x_2 bis x_p, deren Verbindungspfeile mit den lernbaren Gewichten w_1, w_2 bis w_p beschriftet sind; in der Mitte Schritt 1 Gewichtete Summe plus Bias b ergibt den linearen Score z = w_1 x_1 + ... + w_p x_p + b (exakt wie in Vorlesung 04 und 05); rechts daneben Schritt 2 Aktivierungsfunktion phi(z) wie ReLU oder Sigmoid erzeugt den nicht-linearen Knick zur Ausgabe a, die an die nächste Schicht oder die finale Vorhersage y_hat weitergegeben wird" />
<span class="ml-caption"><strong>Abbildung 1:</strong> Übersicht eines künstlichen Neurons (Perzeptron). Während <strong>Gewichte <em>w<sub>j</sub></em></strong> und <strong>Bias <em>b</em></strong> die im Training gelernten Modellparameter sind, sorgt erst die <strong>Aktivierungsfunktion <em>φ(z)</em></strong> dafür, daß zusammengeschaltete Knoten mehr können als eine einfache Gerade [@rosenblatt1958perceptron; @goodfellow2016deeplearning].</span>
</div>

> **Rolle von Gewicht und Bias:** Die Gewichte $w_j$ bestimmen, wie stark jeder Eingang wirkt; der Bias $b$ verschiebt die Aktivierungsschwelle (genau wie der Achsenabschnitt bei $x = 0$ in **Vorlesung 04**).
<!-- notes -->
Die drei Elemente am Diagramm festmachen: 1. Gewichte w_j = Drehregler für Einflußstärke und Vorzeichen; 2. Bias b = Grundschwelle auch bei x = 0; 3. Aktivierungsfunktion phi(z) = der entscheidende nicht-lineare Baustein, dessen Bedeutung wir sofort auf der nächsten Folie am XOR-Problem sehen.
:::

### Warum ein einzelnes Neuron scheitert und warum Nicht-Linearität Pflicht ist

Wenn ein einzelnes Neuron der Logistischen Regression entspricht, teilt es auch deren fundamentale Schwäche: Es kann den Merkmalsraum **nur mit einer einzigen geraden Linie** (bzw. Hyperebene) zerschneiden.

Im Jahr **1969** bewiesen **Marvin Minsky und Seymour Papert** in ihrem berühmten Buch *Perceptrons* mathematisch, daß ein einschichtiges Perzeptron deshalb selbst an scheinbar kinderleichten logischen Verknüpfungen scheitert: dem **Exklusiv-Oder (*XOR*)** [@minsky1969perceptrons]. Beim XOR lautet die Antwort genau dann *„Ja“ (Klasse 1)*, wenn **entweder** Merkmal $x_1$ **oder** Merkmal $x_2$ hoch ist, aber **nicht beide gleichzeitig** (Alltagsbeispiel: Ein Medikament wirkt nur, wenn Wirkstoff A *oder* Wirkstoff B gegeben wird; fehlen beide, wirkt nichts, und zusammen heben sie sich gegenseitig auf). Zeichnet man diese vier Fälle in ein Koordinatensystem (Abbildung 2, links), liegen zwei orangefarbene Dreiecke links oben und rechts unten sowie zwei blaue Kreise links unten und rechts oben übers Kreuz verteilt. Legen Sie ein Lineal beliebig auf dieses Bild: **Keine einzige gerade Linie der Welt kann beide Gruppen trennen.** Ein einzelnes Neuron kommt nicht über ~50 % Raten hinaus. Diese Erkenntnis trug Ende der 1960er-Jahre maßgeblich zum ersten „KI-Winter“ bei (**Vorlesung 01**).

Um diese Grenze einer einzelnen Geraden zu überwinden, liegt es nahe, mehrere Schichten künstlicher Neuronen hintereinanderzuschalten. Doch das bloße Stapeln mehrerer Schichten reicht mathematisch noch nicht aus: Verzichtet man auf eine nicht-lineare Aktivierungsfunktion (oder setzt $\phi(z) = z$), läßt sich die Hintereinanderschaltung zweier linearer Schichten algebraisch wieder zu einer einzigen zusammenfassen:

$$h = W_1 x + b_1 \quad \Longrightarrow \quad \hat{y} = W_2 h + b_2 = W_2 (W_1 x + b_1) + b_2 = \underbrace{(W_2 W_1)}_{W_{\text{gesamt}}}\, x + \underbrace{(W_2 b_1 + b_2)}_{b_{\text{gesamt}}}$$

Das Produkt zweier Matrizen ist wieder nur eine einzige Matrix! **Selbst wenn Sie 100 lineare Schichten ohne Aktivierungsfunktion übereinanderstapeln, bricht das gesamte tiefe Netz algebraisch zu einer einzigen Geraden zusammen** (Abbildung 2, ganz links).

:::slides-only{minutes="2.5" subtitle="Warum Tiefe allein nicht genügt"}
### Die XOR-Schranke & die Pflicht zur Nicht-Linearität
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Das XOR-Problem (Minsky &amp; Papert 1969) [@minsky1969perceptrons]</strong>
<ul>
<li><strong>Exklusiv-Oder:</strong> Klasse 1 gilt bei „A <em>oder</em> B, aber nicht beides gleichzeitig“ (Punkte liegen übers Kreuz).</li>
<li><strong>Harte Grenze für 1 Neuron:</strong> Keine einzige gerade Linie kann die vier Quadranten trennen (~50 % Trefferquote).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Warum Nicht-Linearität zwingend ist</strong>
<ul>
<li><strong>Ohne Aktivierung (<em>φ(z) = z</em>):</strong> <em>W₂(W₁x + b₁) + b₂ = W_neu · x + b_neu</em>.</li>
<li><strong>Konsequenz:</strong> Selbst 100 gestapelte lineare Schichten ergeben wieder nur <strong>eine einzige Gerade</strong>!</li>
<li><strong>Lösung:</strong> Erst eine nicht-lineare „Knick-Funktion“ (wie <strong>ReLU</strong>) zwischen den Schichten erlaubt gekrümmte oder geknickte Grenzen.</li>
</ul>
</div>
</div>
</div>

> **Grundgesetz des Deep Learning:** Tiefe (viele Schichten) entfaltet erst zusammen mit einer **nicht-linearen Aktivierungsfunktion** nach jeder verdeckten Schicht ihre Wirkung.
<!-- notes -->
Die kleine Rechnung rechts ist einer der wichtigsten Aha-Momente der gesamten Vorlesung: Eine lineare Funktion einer linearen Funktion bleibt immer linear. Erst der kleine Knick bei ReLU verhindert, daß sich alle Schichten zu einer einzigen Matrix zusammenmultiplizieren lassen.
:::

Sobald wir zwischen den Schichten eine nicht-lineare Aktivierungsfunktion einsetzen, ändert sich das Bild sofort (Abbildung 2). Klassische S-Kurven wie **Sigmoid** oder **Tanh** legen weich gerundete Kurvenbögen um die Quadranten. Die moderne **Gleichrichter-Einheit (*Rectified Linear Unit*, ReLU)** $\text{ReLU}(z) = \max(0, z)$ kappt negative Werte auf null und läßt positive unverändert durch [@fukushima1969relu; @nair2010relu]; sie formt scharfe, stückweise lineare Knick-Kanten und trennt alle vier XOR-Quadranten zu **100,0 %** sauber!

:::slides-and-book{minutes="3.0" subtitle="Einfluß der Aktivierungsfunktion in PyTorch" title="XOR & Aktivierungsfunktionen: Linear vs. Sigmoid vs. Tanh vs. ReLU"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/07-xor-und-raumfaltung.png" alt="Vierteiliger Entscheidungsgrenzen-Vergleich eines MLPs (1 Hidden Layer mit 16 Knoten) auf 180 verrauschten XOR-Datenpunkten: 1. Ohne Aktivierung (Linear) kollabiert zu einer einzigen Geraden und erreicht nur 50,6 % Trefferquote; 2. MLP mit Sigmoid formt eine weiche Bogen-Grenze mit 100,0 % Trefferquote; 3. MLP mit Tanh bildet symmetrisch gerundete Kurvengrenzen mit 100,0 % Trefferquote; 4. MLP mit ReLU formt scharfe stückweise lineare Knick-Kanten um die vier Quadranten mit 100,0 % Trefferquote" />
<span class="ml-caption"><strong>Abbildung 2:</strong> Vier in PyTorch trainierte Netze identischer Breite (16 verdeckte Knoten) auf denselben XOR-Punktwolken: Ohne Aktivierungsfunktion (links) kollabiert das Netz zu einer Geraden (50,6 %); <strong>Sigmoid</strong> und <strong>Tanh</strong> formen weiche Bögen, während <strong>ReLU</strong> (rechts) über scharfe Knick-Kanten alle vier Quadranten sauber trennt (100,0 %) [@minsky1969perceptrons; @fukushima1969relu; @nair2010relu].</span>
</div>

> **Kernbotschaft der Grafik:** Ohne nicht-lineare Aktivierung bleibt jedes Netz eine Gerade; die Wahl der Aktivierungsfunktion bestimmt, ob die Entscheidungsgrenze aus weichen Bögen (Sigmoid, Tanh) oder schnellen linearen Knicken (ReLU) geformt wird!
<!-- notes -->
Alle vier Modelle haben exakt dieselbe Architektur (2 -> 16 -> 1, also 65 Parameter). Nur die Aktivierungsfunktion nach den 16 Knoten ändert sich: Links ohne Aktivierung scheitert das Netz mit 50,6 %; daneben sieht man unmittelbar, wie Sigmoid/Tanh runde Übergänge zeichnen und ReLU das Koordinatensystem über gerade Knickkanten unterteilt.
:::

---

## Detaillierung

*Stufe 2: Anwendung & Mechanik*

:::slides-only{layout="section" minutes="0.5"}
# 2. Aufbau eines Multi-Layer Perceptrons
## Schichten, Aktivierungsfunktionen & Ausgabeköpfe
:::

### Vom einzelnen Knoten zum Mehrschichtigen Perzeptron (MLP)

Schalten wir viele künstliche Neuronen schichtweise hintereinander, entsteht ein **Mehrschichtiges Perzeptron (*Multi-Layer Perceptron*, MLP)**, auch **vollvernetztes Feedforward-Netz** genannt (Abbildung 3, links). Historisch entwickelten **Alexey Ivakhnenko und Valentin Lapa** bereits **1965** die ersten funktionierenden Lernverfahren für tiefe mehrschichtige Vorwärtsnetze (*Group Method of Data Handling*, 1971 schon mit acht gelernten Schichten [@ivakhnenko1965cybernetic; @schmidhuber2022history]), lange bevor sich ab den 2000er-Jahren der Begriff **Deep Learning** für Netze mit mehreren verdeckten Schichten etablierte. Jedes MLP gliedert sich in drei Arten von Schichten:

1. **Eingabeschicht (*Input Layer*):** Nimmt die $p$ Merkmale $x_1, \dots, x_p$ eines Datenpunkts entgegen und reicht sie unverändert weiter. Hier findet noch keinerlei Berechnung statt, es gibt also auch keine lernbaren Gewichte. Das bedeutet konkret: Jedes einzelne Eingabemerkmal erhält genau einen eigenen Eingangsknoten (bei einer Tabelle mit 10 Spalten also 10 Eingänge, bei unseren 1.152 Sensorwerten 1.152 Eingänge und bei Bildern in **Vorlesung 08** zunächst ein Eingang pro Farbwert jedes Pixels).
2. **Verdeckte Schichten (*Hidden Layers*):** Eine oder mehrere Zwischenschichten zwischen Eingabe und Ausgabe. Ist jeder Knoten einer Schicht mit sämtlichen Knoten der Vorgängerschicht verbunden, spricht man von einer **vollvernetzten Schicht (*Fully Connected Layer* / in PyTorch `nn.Linear`, in älteren Bibliotheken auch *Dense Layer*)**. Hier findet das **Repräsentationslernen** statt: Die ersten verdeckten Schichten kombinieren Rohmerkmale zu einfachen Teilmustern; tiefere Schichten fügen diese Teilmuster zu immer aussagekräftigeren Zwischenmerkmalen zusammen [@rumelhart1986backprop; @prince2023udl].
3. **Ausgabeschicht (*Output Layer*):** Erzeugt das Endergebnis $\hat{y}$ des Netzes. Ihre Knotenanzahl richtet sich strikt nach Ihrer Fachaufgabe: 1 Knoten für Regression oder binäre Ja/Nein-Klassifikation, $K$ Knoten für eine Einteilung in $K$ Kategorien (etwa 6 Alltagsaktivitäten in unserer Smartphone-Fallstudie).

:::slides-and-book{minutes="3.0" subtitle="Architektur & Schutz vor Auswendiglernen" title="Mehrschichtiges Perzeptron (MLP): Vollvernetzte Schichten & Dropout"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/07-mlp-architektur-und-dropout.drawio.svg" alt="Zweigeteiltes Architekturdiagramm: Links a) Vollvernetztes Feedforward-Netz (MLP) mit Input Layer (reicht Merkmale x_1, x_2 bis x_p ohne Gewichte weiter), zwei verdeckten ReLU-Schichten (Hidden Layer 1 mit Knoten h_1^(1) bis h_4^(1) und Hidden Layer 2 mit Knoten h_1^(2) bis h_3^(2)) und Output Layer (y_hat_1 bis y_hat_k); rechts b) Dropout im Training (z. B. p = 0,3), bei dem pro Mini-Batch zufällig 30 % der verdeckten Knoten rot durchgestrichen und stummgeschaltet werden, während im Testmodus model.eval() alle Knoten aktiv sind" />
<span class="ml-caption"><strong>Abbildung 3:</strong> Links die Grundarchitektur eines vollvernetzten <strong>Multi-Layer Perceptrons (MLP)</strong> mit schichtweiser Notation <em>h<sub>j</sub><sup>(l)</sup></em> für Knoten <em>j</em> in verdeckter Schicht <em>l</em>; rechts das Regularisierungsprinzip <strong>Dropout</strong> (Vorläufer: <em>Stochastic Delta Rule</em> [@hanson1990stochastic]; moderne Formulierung [@hinton2012dropout; @srivastava2014dropout]), das wir in Kürze gegen Overfitting einsetzen.</span>
</div>

> **Architektur-Faustregel:** Die **Breite** (Knoten pro Schicht) bestimmt, wie viele Teilmuster parallel gebildet werden; die **Tiefe** (Anzahl der Hidden Layers) bestimmt, wie hierarchisch diese Teilmuster aufeinander aufbauen.
<!-- notes -->
Links die Informationsrichtung klarmachen: Feedforward heißt streng von links nach rechts ohne Schleifen; h_j^(l) bezeichnet die Aktivierung von Knoten j in Hidden Layer l. Rechts schon kurz auf Dropout hinweisen: Weil vollvernetzte Schichten sehr schnell Hunderttausende Gewichte besitzen, wird das zufällige Stummschalten einzelner Knoten im Training unser wichtigster Schutzschild gegen Auswendiglernen.
:::

Wie viele lernbare Parameter $(w, b)$ besitzt ein solches Netz? Zwischen einer Schicht mit $n_{\text{ein}}$ Eingängen und einer Folgeschicht mit $n_{\text{aus}}$ Knoten braucht jeder der $n_{\text{aus}}$ Zielknoten genau $n_{\text{ein}}$ Verbindungsgewichte plus 1 eigenen Bias, zusammen also **$(n_{\text{ein}} + 1) \cdot n_{\text{aus}}$ Parameter**. In unserer späteren Smartphone-Fallstudie (1.152 Rohsignale → 256 → 128 → 6 Klassen) ergibt das bereits $(1.152 + 1)\cdot 256 + (256 + 1)\cdot 128 + (128 + 1)\cdot 6 = \mathbf{328.838}$ lernbare Zahlen!

Genau hier schließt sich auch der Kreis zum XOR-Problem: Während ein Netz *ohne* nicht-lineare Aktivierung selbst mit 100 Schichten linear bleibt, bewies **George Cybenko (1989)** mit dem **Universellen Approximationssatz (*Universal Approximation Theorem*)** [@cybenko1989approximation] – später von **Moshe Leshno et al. (1993)** auf jede nicht-polynomielle Aktivierung wie ReLU verallgemeinert [@leshno1993multilayer] –, daß **mit nicht-linearer Aktivierungsfunktion** theoretisch schon **ein einziger hinreichend breiter Hidden Layer** jede beliebige stetige Funktion auf einem beschränkten Bereich beliebig genau annähern kann. Warum bauen wir in der Praxis trotzdem **tiefe** Netze mit mehreren moderat breiten Schichten statt einer einzigen gigantischen Schicht? Weil eine einzige Schicht exponentiell viele Knoten bräuchte und hoffnungslos auswendig lernen würde, während mehrere aufeinanderfolgende Schichten wiederkehrende Teilstrukturen **kompakt wiederverwenden** (unsere **Kernthese der Kompression** aus **Vorlesung 01**!) [@goodfellow2016deeplearning; @prince2023udl].

:::slides-only{minutes="2.5" subtitle="Parameterzahl & theoretische Tragweite"}
### Parameterzählung & Universeller Approximationssatz
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Wie viele Parameter lernt eine Schicht?</strong>
<ul>
<li><strong>Formel je <code>nn.Linear(n_ein, n_aus)</code>:</strong> (<em>n</em><sub>ein</sub> · <em>n</em><sub>aus</sub>) Gewichte + <em>n</em><sub>aus</sub> Biases.</li>
<li><strong>Rechenbeispiel Case Study (1.152 → 256 → 128 → 6):</strong>
  <ul>
  <li>Schicht 1: 1.152 × 256 + 256 = 295.168</li>
  <li>Schicht 2: 256 × 128 + 128 = 32.896</li>
  <li>Ausgabe: 128 × 6 + 6 = 774 ⇒ <strong>328.838</strong> Parameter!</li>
  </ul>
</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Universeller Approximationssatz [@cybenko1989approximation; @leshno1993multilayer]</strong>
<ul>
<li><strong>Voraussetzung Nicht-Linearität:</strong> Nur <em>mit</em> nicht-linearer Aktivierung (wie Sigmoid oder ReLU) läßt sich in <em>einem</em> hinreichend breiten Hidden Layer jede stetige Kurve beliebig genau aus Teilstücken zusammensetzen (kein Widerspruch zum linearen Kollaps ohne φ!).</li>
<li><strong>Warum trotzdem mehrere Schichten (Tiefe)?</strong> <em>Eine</em> riesige Schicht bräuchte dafür extrem viele Knoten und würde Rauschen auswendig lernen; <strong>mehrere schmalere Schichten kombinieren Teilmuster viel sparsamer</strong> [@prince2023udl].</li>
</ul>
</div>
</div>
</div>

> Ein vollvernetztes Netz besitzt oft Hunderttausende freie Gewichte: Das verleiht ihm enorme Ausdruckskraft, macht aber eine gezielte **Regularisierung gegen Overfitting** unverzichtbar.
<!-- notes -->
Kurz vorrechnen lassen: Allein die erste Schicht verschlingt fast 90 % aller Parameter (295.168 von 328.838). Genau diese Beobachtung erklärt übrigens nächste Woche sofort, warum man auf 48-Megapixel-Fotos kein vollvernetztes MLP loslassen kann!
:::

### Aktivierungsfunktionen und die passende Ausgabeschicht wählen

Welche Aktivierungsfunktion $\phi(z)$ gehört in die **verdeckten Schichten**, und welche gehört in die **Ausgabeschicht**? Hier lohnt sich eine saubere Trennung, weil beide Stellen völlig unterschiedliche Aufgaben erfüllen (Abbildung 4 und Abbildung 5):

1. **Klassische S-Kurven (Sigmoid und Tanh):** Jahrzehntelang nutzte man in allen Schichten $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ oder den nullzentrierten Tangens hyperbolicus $\tanh(z) \in (-1, 1)$. Ihr gravierender Nachteil in tiefen Netzen liegt an den Rändern (Abbildung 4, links): Sobald $|z| > 3$ wird, verläuft die Kurve fast waagerecht; ihre Ableitung $\sigma'(z)$ beträgt selbst im steilsten Punkt bei $z = 0$ höchstens **0,25** und nahe den Rändern nahezu **0,00**. Multipliziert man beim Rückwärtslernen viele solcher Faktoren $\le 0{,}25$ über fünf oder zehn Schichten hinweg, versickert das Fehlersignal fast vollständig (**verschwindende Gradienten / *Vanishing Gradients***, erstmals mathematisch analysiert und bewiesen von **Sepp Hochreiter 1991** in seiner Diplomarbeit bei **Jürgen Schmidhuber** [@hochreiter1991untersuchungen; @schmidhuber2022history]).
2. **Moderne Standards für Hidden Layers (ReLU und GELU):** Die **Rectified Linear Unit** $\text{ReLU}(z) = \max(0, z)$ wurde bereits **1969** von **Kunihiko Fukushima** in mehrschichtigen analogen Netzen eingeführt [@fukushima1969relu; @schmidhuber2022history] und **2010** von **Vinod Nair und Geoffrey Hinton** als Durchbruch für modernes Deep Learning wiederentdeckt [@nair2010relu]. Ihre Stärke (Abbildung 4, rechts): Für alle positiven Eingaben ($z > 0$) ist ihre **Steigung exakt konstant gleich 1**, so daß Fehlersignale ungedämpft durch viele Schichten fließen, und die Berechnung `max(0, z)` kostet fast keine Rechenzeit. In modernen Sprachmodellen (**Vorlesung 10**) nutzt man häufig **GELU (*Gaussian Error Linear Unit*, Hendrycks & Gimpel 2016)** [@hendrycks2016gelu], eine sanft abgerundete Schwester der ReLU ohne harten Knick bei $z = 0$.

:::slides-and-book{minutes="2.5" subtitle="Verdeckte Schichten im großen Vergleich" title="Aktivierungsfunktionen für Hidden Layers: Sigmoid & Tanh vs. ReLU & GELU"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/07-aktivierungsfunktionen-hidden.png" alt="Zweiteilige Großgrafik der Aktivierungsfunktionen für verdeckte Schichten: Links 1. Klassische S-Kurven Sigmoid in (0, 1) und Tanh in (-1, 1) samt rot gestrichelter Ableitung sigma'(z) kleiner gleich 0,25 und rot hinterlegten Sättigungszonen links und rechts (Steigung nahe 0, Vanishing Gradients); Rechts 2. Moderne Standards für Hidden Layers ReLU = max(0, z) mit konstanter Steigung 1 für z > 0 sowie sanft abgerundete GELU-Kurve, inklusive Hinweis auf Ausgabe und Steigung 0 für z < 0" />
<span class="ml-caption"><strong>Abbildung 4:</strong> Warum <strong>ReLU</strong> [@fukushima1969relu; @nair2010relu] und <strong>GELU</strong> [@hendrycks2016gelu] (rechts) heute Sigmoid und Tanh (links) in verdeckten Schichten abgelöst haben: Für <em>z</em> &gt; 0 bleibt die Ableitung konstant 1, statt in flachen Sättigungszonen zu verschwinden (<strong>Vanishing Gradients</strong> [@hochreiter1991untersuchungen]).</span>
</div>

> **Merksatz für die Praxis:** In **alle verdeckten Schichten** gehört standardmäßig **ReLU** (oder **GELU**); in der **Ausgabeschicht** steht je nach Aufgabe eine **lineare Ausgabe $\hat{y} = z$** (Regression), **Sigmoid** (2 Klassen) oder **Softmax** ($K$ Klassen).
<!-- notes -->
Beide Hälften jetzt groß nebeneinander zeigen: Links erkennt man sofort, warum Sigmoid-Netze ab wenigen Schichten kaum noch lernen (maximale Steigung 0,25, an den Rändern fast 0). Rechts hält ReLU die Steigung für alle aktiven Knoten konstant auf 1.
:::

3. **Die Ausgabeschicht (Linear, Sigmoid oder Softmax):** Am Ende des Netzes wollen wir keine Zwischenmerkmale mehr formen, sondern exakt das gewünschte Werteformat Ihrer Aufgabe ausgeben:
   - **Regression ($y \in \mathbb{R}$, z. B. Immobilienpreis oder Temperatur aus Vorlesung 04):** Die Ausgabeschicht besteht aus einem einzelnen vollvernetzten Knoten (`nn.Linear(n_letzte, 1)`), der wie bei der Linearen Regression die gewichtete Summe plus Bias berechnet: $\hat{y} = w_{\text{aus}}^\top h + b_{\text{aus}}$. Dahinter folgt die **Identitätsfunktion** $\phi(z) = z$ (also **keine begrenzende Kurve wie Sigmoid oder ReLU**), damit der Ausgang jeden beliebigen positiven wie negativen Zahlenwert von $-\infty$ bis $+\infty$ vorhersagen kann *(mit Sigmoid wäre jede Preisvorhersage zwischen 0 und 1 eingesperrt; mit ReLU wären keine negativen Werte wie −5 °C möglich)*. Passende Verlustfunktion: **`nn.MSELoss()`** oder **`nn.L1Loss()`** (MAE).
   - **Binäre Klassifikation ($y \in \{0, 1\}$, z. B. stationär ja/nein aus Vorlesung 05):** 1 Ausgang mit **Sigmoid** liefert eine Wahrscheinlichkeit $\hat{p} \in (0, 1)$; Verlustfunktion: **Binäre Kreuzentropie** (in PyTorch numerisch stabil zusammengefaßt als **`nn.BCEWithLogitsLoss()`** direkt auf dem Rohscore $z$).
   - **Mehrklassen-Klassifikation ($K \ge 3$ Kategorien, z. B. 6 Smartphone-Aktivitäten):** $K$ Ausgangsknoten liefern zunächst unnormierte Rohscores (**Logits**) $z_1, \dots, z_K \in \mathbb{R}$, die auch negativ sein können (Abbildung 5, links). Die **Softmax-Funktion** rechnet diesen Vektor über die Exponentialfunktion in positive Klassenwahrscheinlichkeiten $\hat{p}_k \in (0, 1)$ um, die sich garantiert zu **1,0 (100 %)** summieren (Abbildung 5, rechts):

     $$\hat{p}_k = \text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

     In PyTorch übernimmt **`nn.CrossEntropyLoss()`** sowohl die Softmax-Umrechnung als auch den Kreuzentropie-Verlust in einem einzigen, numerisch stabilen Schritt *(deshalb darf vor `nn.CrossEntropyLoss()` im PyTorch-Modell kein zweites `nn.Softmax()` mehr stehen!)*.

:::slides-and-book{minutes="2.0" subtitle="Ausgabeschicht bei Mehrklassen-Aufgaben" title="Softmax in der Ausgabeschicht: Von Rohscores zu Wahrscheinlichkeiten"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/07-softmax-ausgabeschicht.png" alt="Zweiteilige Darstellung der Softmax-Ausgabeschicht am Beispiel der 6 Smartphone-Aktivitäten: Links 1. Vor Softmax liegen unnormierte positive und negative Rohscores (Logits z_k) vor (Gehen +3,1, Treppe hoch +1,4, Treppe runter +0,5, Stehen -0,9, Sitzen -1,2, Liegen -2,1); Rechts 2. Nach Softmax entstehen über die Exponentialfunktion positive Klassenwahrscheinlichkeiten mit exakter Gesamtsumme 100,0 % (Gehen 77,3 %, Treppe hoch 14,1 %, Treppe runter 5,7 %, Stehen 1,4 %, Sitzen 1,0 %, Liegen 0,4 %)" />
<span class="ml-caption"><strong>Abbildung 5:</strong> Arbeitsweise der <strong>Softmax-Ausgabeschicht</strong> bei <em>K</em> = 6 Zielklassen: Beliebige positive und negative Rohscores <em>z<sub>k</sub></em> (links) werden über <em>e<sup>z<sub>k</sub></sup></em> / Σ<sub><em>j</em></sub> <em>e<sup>z<sub>j</sub></sup></em> in eine gültige Wahrscheinlichkeitsverteilung mit Summe 100,0 % überführt (rechts; Einzelwerte auf eine Nachkommastelle gerundet) [@goodfellow2016deeplearning; @prince2023udl].</span>
</div>

> **Warum Softmax zur Ausgabeschicht gehört:** Anders als ReLU wirkt Softmax nicht auf jeden Knoten isoliert, sondern koppelt alle $K$ Ausgangsknoten gemeinsam, damit die Wahrscheinlichkeiten zusammen exakt 100 % ergeben.
<!-- notes -->
Links zeigen, daß aus der letzten linearen Schicht auch negative Zahlen wie -1,2 oder -2,1 herauskommen. Durch e hoch z_k werden alle Werte strikt positiv, große Vorsprünge (wie +3,1 bei Gehen) werden betont, und durch das Teilen durch die Gesamtsumme addieren sich alle Balken rechts exakt auf 100 %.
:::

:::slides-only{minutes="2.5" subtitle="Baukasten für Ihre Modelle"}
### Wegweiser: Welche Ausgabeschicht & Verlustfunktion für welche Aufgabe?

| Aufgabe | Ausgabeknoten | Aktivierung am Ausgang | Verlustfunktion (Theorie) | Kanonische Wahl in PyTorch |
|---|---:|---|---|---|
| **Regression** (z.&nbsp;B. Preis, Temperatur, VL&nbsp;04) | 1 | **Linear / Identität** ($\hat{y} = z \in \mathbb{R}$) | MSE oder MAE | Rohausgang + `nn.MSELoss()` |
| **Binäre Klassifikation** (Ja / Nein, VL&nbsp;05) | 1 | **Sigmoid** $\sigma(z) \in (0, 1)$ | Binäre Kreuzentropie (Log-Loss) | 1 Rohlogit + **`nn.BCEWithLogitsLoss()`** |
| **Mehrklassen** ($K \ge 3$ Kategorien) | $K$ | **Softmax** ($\sum \hat{p}_k = 1$) | Mehrklassen-Kreuzentropie | $K$ Rohlogits + **`nn.CrossEntropyLoss()`** |

> **Wichtige PyTorch-Stolperfalle:** `nn.BCEWithLogitsLoss()` und `nn.CrossEntropyLoss()` berechnen Sigmoid bzw. Softmax **bereits intern** numerisch stabil. Die letzte Schicht Ihres `nn.Module` gibt daher stets die **unveränderten Rohscores (Logits)** zurück!
<!-- notes -->
Diesen Praxis-Hinweis dick unterstreichen: Fast jeder PyTorch-Einsteiger baut einmal versehentlich `nn.Softmax()` ans Ende des Netzes und übergibt das Ergebnis dann an `nn.CrossEntropyLoss()`: Das wendet Softmax doppelt an und bremst das Lernen massiv aus.
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 3. Wie ein Neuronales Netz lernt
## Backpropagation, Hyperparameter, Fallstricke & PyTorch
:::

### Der 4-Schritte-Trainingszyklus und die Intuition hinter Backpropagation

Wie findet ein Netz für **328.838 Gewichte und Biases** gleichzeitig passende Zahlenwerte? Genau wie bei der Linearen Regression in **Vorlesung 04** durch wiederholtes Ausprobieren, Fehlermessen und Korrigieren entlang der steilsten Fehlersteigung (**Gradientenabstieg / *Gradient Descent*** [@cauchy1847gradient; @robbins1951stochastic]). Für jedes kleine Datenpaket (**Mini-Batch**, z. B. 64 Zeitfenster) durchläuft das Netz exakt **vier Schritte** (Abbildung 6):

1. **Vorwärtsdurchlauf (*Forward Pass*):** Der Mini-Batch $X_{\text{Batch}}$ wandert Schicht für Schicht von links nach rechts durch das Netz, bis an der Ausgabeschicht die aktuellen Vorhersagen $\hat{y}$ anliegen. Zu Trainingsbeginn sind die Gewichte zufällig initialisiert, die erste Vorhersage ist also noch reines Raten.
2. **Verlustberechnung (*Compute Loss*):** Die Verlustfunktion vergleicht $\hat{y}$ mit den wahren Zielwerten $y_{\text{Batch}}$ und verdichtet alle Abweichungen des Pakets zu einer einzigen Fehlerzahl $\mathcal{L}$ (in der Literatur wird der Einzel-Fehler oft *Loss* und der Durchschnitt über den Datensatz *Cost* genannt; in PyTorch heißt der Batch-Durchschnitt einheitlich `loss`).
3. **Fehlerrückführung (*Backpropagation*):** Jetzt stellt sich die Kernfrage der **Verantwortungszuweisung (*Credit Assignment*)**: *Welches der 328.838 Gewichte tief im Inneren war zu welchem Anteil an diesem Fehler schuld?* Genau das beantwortet **Backpropagation**: Durch wiederholtes Anwenden der **Kettenregel der Differentialrechnung** (erstmals **1676** von **Gottfried Wilhelm Leibniz** in Differentialschreibweise formuliert [@leibniz1676chainrule]) von hinten nach vorn berechnet der Algorithmus in einem einzigen Rückwärtsdurchlauf für **jedes** Gewicht $w$ im gesamten Netz den exakten numerischen Wert der partiellen Ableitung $\frac{\partial \mathcal{L}}{\partial w}$.
4. **Gewichts-Update (*Optimizer Step*):** Der Optimierer berechnet daraus das numerische Korrektur-Delta $\Delta w$ (gesteuert durch die **Lernrate $\eta$**) und zieht es vom jeweiligen Gewicht ab, so daß der Verlust sinkt (im einfachsten Fall $w \leftarrow w - \eta \cdot \frac{\partial \mathcal{L}}{\partial w}$).

Auch hier lohnt der genaue Blick in die Wissenschaftsgeschichte [@schmidhuber2022history]: Das zugrundeliegende mathematische Verfahren, die **automatische Differentiation im Rückwärtsmodus**, wurde bereits **1970** vom finnischen Informatiker **Seppo Linnainmaa** in seiner Masterarbeit inklusive Programmcode beschrieben [@linnainmaa1976autodiff]. **Paul Werbos** schlug **1974** in seiner Harvard-Dissertation erstmals vor, genau dieses Verfahren zum Trainieren künstlicher Neuronaler Netze einzusetzen [@werbos1974backprop]. Weltweit bekannt wurde Backpropagation schließlich **1986** durch den *Nature*-Artikel von **David Rumelhart, Geoffrey Hinton und Ronald Williams**, die eindrucksvoll zeigten, wie verdeckte Schichten dadurch sinnvolle interne Merkmalsdarstellungen entwickeln [@rumelhart1986backprop].

:::slides-and-book{minutes="3.0" subtitle="Das Herzstück jedes Trainingslaufs" title="Der 4-Schritte-Trainingszyklus eines Neuronalen Netzes (pro Mini-Batch)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/07-trainingszyklus-backprop.drawio.svg" alt="Kreisförmiges 4-Schritte-Diagramm des Trainingszyklus pro Mini-Batch mit den zugehörigen PyTorch-Befehlen: 1. Vorwärtsdurchlauf (Forward Pass, blau): Mini-Batch X_batch fließt von links nach rechts zur Vorhersage y_hat (logits = model(X_batch)); 2. Verlustberechnung (Compute Loss, gelb): Verlustfunktion vergleicht y_hat mit y_batch zur Fehlerzahl L (loss = criterion(logits, y_batch)); 3. Fehlerrückführung (Backpropagation, schieferblau): Kettenregel zerlegt den Fehler rückwärts in Gradienten dL/dw für jedes Gewicht (optimizer.zero_grad(); loss.backward()); 4. Gewichts-Update (Optimizer Step, grün): Optimierer korrigiert alle Gewichte entgegen der Fehlersteigung (optimizer.step()), bevor der nächste Mini-Batch startet; in der Mitte der Hinweis: 1 Durchlauf aller Batches = 1 Epoche" />
<span class="ml-caption"><strong>Abbildung 6:</strong> Der vierstufige Lernzyklus pro Mini-Batch und seine direkte 1:1-Übersetzung in fünf Zeilen PyTorch-Code (historische Entwicklung der Fehlerrückführung: Linnainmaa, Masterarbeit 1970 / Aufsatz [@linnainmaa1976autodiff]; Werbos [@werbos1974backprop]; Rumelhart, Hinton &amp; Williams [@rumelhart1986backprop]).</span>
</div>

> **Effizienz der Backpropagation:** Um für alle 328.838 Gewichte die passenden Korrektur-Deltas $\Delta w$ zu bestimmen, liefert Backpropagation (`loss.backward()`) per Kettenregel in **einem einzigen Rückwärtsdurchlauf** für jedes Gewicht den exakten Gradientenwert $\frac{\partial \mathcal{L}}{\partial w}$ (statt jedes Gewicht einzeln im Probedurchlauf zu testen); anschließend zieht der Optimierer (`optimizer.step()`) das jeweilige Delta numerisch vom Gewicht ab.
<!-- notes -->
Den Effizienzgewinn greifbar machen: Ohne Backpropagation müßte man für ein Sprachmodell mit 7 Milliarden Parametern 7 Milliarden Mal den gesamten Text durchrechnen, nur um einen einzigen Lernschritt zu machen. Mit Backpropagation kostet der Rückwärtsdurchlauf ungefähr genausoviel Rechenzeit wie ein einziger Vorwärtsdurchlauf!
:::

Wie funktioniert die **Kettenregel** bei dieser „Fehler-Zurechnung rückwärts“ anschaulich? Denken Sie an eine **Fahrrad-Gangschaltung mit mehreren Zahnrädern**: Dreht Ihre Tretkurbel das mittlere Zahnrad **doppelt** so schnell ($2\times$) und treibt dieses mittlere Zahnrad das Hinterrad **dreimal** so schnell an ($3\times$), dann dreht sich das Hinterrad insgesamt **$2 \times 3 = 6$-mal** so schnell wie Ihre Kurbel [@leibniz1676chainrule]. Exakt nach diesem Übersetzungsprinzip multipliziert Backpropagation die Empfindlichkeiten der hintereinandergeschalteten Schichten von hinten nach vorn (die allgemeinen Ableitungsregeln finden Sie kompakt im **Anhang B**):

$$\frac{\partial \mathcal{L}}{\partial w_1} = \underbrace{\frac{\partial \mathcal{L}}{\partial \hat{y}}}_{\text{Fehler am Ausgang}} \cdot \underbrace{\frac{\partial \hat{y}}{\partial a_1}}_{\text{Gewicht zum Ausgang}} \cdot \underbrace{\frac{\partial a_1}{\partial z_1}}_{\text{Steigung der Aktivierung}} \cdot \underbrace{\frac{\partial z_1}{\partial w_1}}_{\text{Eingang } x}$$

War ein Pfad im Vorwärtsdurchlauf auf null geschaltet (etwa ein inaktives ReLU-Neuron mit $z_1 < 0$ und Steigung 0), wird das gesamte Produkt zu 0: Dieser Knoten war am aktuellen Fehler unbeteiligt und erhält **keine Korrektur**. Trug ein Knoten über ein starkes Gewicht dagegen viel zum Ausgangsfehler bei, erhält sein Gewicht entsprechend eine große Korrektur.

:::slides-only{minutes="3.0" subtitle="Intuition & Historie"}
### Backpropagation intuitiv: Fehler-Zurechnung über die Kettenregel
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Die Kettenregel (Leibniz 1676) [@leibniz1676chainrule]</strong>
<ul>
<li><strong>Übersetzungs-Prinzip:</strong> Wie bei Zahnrädern (2× mal 3× = 6×) multiplizieren sich die Empfindlichkeiten von hinten nach vorn: <em>∂L/∂w₁ = (∂L/∂ŷ) · (∂ŷ/∂a₁) · (∂a₁/∂z₁) · (∂z₁/∂w₁)</em>.</li>
<li><strong>Direkte Folgen für das Lernen:</strong> Eingang = 0 oder inaktives ReLU → keine Korrektur; flache Sigmoid-Kurve → kaum Signal; großer Anteil am Fehler → starke Korrektur.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Historische Priorität [@schmidhuber2022history]</strong>
<ol>
<li><strong>Seppo Linnainmaa (1970 / 1976):</strong> Automatische Differentiation im Rückwärtsmodus samt Programmcode [@linnainmaa1976autodiff].</li>
<li><strong>Paul Werbos (1974):</strong> Erste Anwendung des Verfahrens auf künstliche Neuronale Netze [@werbos1974backprop].</li>
<li><strong>Rumelhart, Hinton &amp; Williams (1986):</strong> Zeigten in <em>Nature</em>, wie verdeckte Schichten dadurch eigene Merkmale lernen [@rumelhart1986backprop].</li>
</ol>
</div>
</div>
</div>

> **Merksatz zur Backpropagation:** Die Kettenregel reicht den Vorhersagefehler von hinten nach vorn durch alle Schichten zurück und bestimmt für jedes Gewicht exakt den Anteil, mit dem es zum Fehler am Ausgang beigetragen hat.
<!-- notes -->
An diesem einen Produkt aus vier Faktoren erkennt man später auch sofort das Vanishing-Gradient-Problem: Ist jeder mittlere Faktor bei Sigmoid höchstens 0,25, bleibt nach acht Schichten nur noch 0,25 hoch 8 = 0,000015 übrig – die erste Schicht spürt vom Fehler nichts mehr!
:::

:::vertiefung{title="Mathematische Vertiefung 1: Ein kompletter Backpropagation-Schritt mit konkreten Zahlen"}
Rechnen wir einen vollständigen Zyklus von Hand an einem winzigen **2-Schichten-Mini-Netz** durch (für die Grundlagen der Ableitungen und der Kettenregel siehe **Anhang B**):
- **Gegeben:** Ein Datenpunkt $x = 2{,}0$ mit wahrem Zielwert $y = 1{,}0$ und quadratischem Verlust $\mathcal{L} = \frac{1}{2}(\hat{y} - y)^2$.
- **Startparameter:** Verdecktes Neuron mit $w_1 = 0{,}5$, $b_1 = 0{,}0$ und ReLU-Aktivierung $a_1 = \max(0, z_1)$; Ausgangsneuron (linear) mit $w_2 = -0{,}4$, $b_2 = 0{,}2$, Lernrate $\eta = 0{,}1$.

1. **Forward Pass (von links nach rechts):**
   $$z_1 = w_1 x + b_1 = 0{,}5 \cdot 2{,}0 + 0{,}0 = \mathbf{1{,}0} \quad \Longrightarrow \quad a_1 = \text{ReLU}(1{,}0) = \mathbf{1{,}0}$$
   $$\hat{y} = w_2 a_1 + b_2 = (-0{,}4)\cdot 1{,}0 + 0{,}2 = \mathbf{-0{,}2}$$
2. **Verlust $\mathcal{L}$ berechnen:**
   $$\mathcal{L} = \frac{1}{2}(-0{,}2 - 1{,}0)^2 = \frac{1}{2}(-1{,}2)^2 = \mathbf{0{,}72}$$
3. **Backpropagation (von rechts nach links per Kettenregel):**
   - Ableitung am Ausgang: $\frac{\partial \mathcal{L}}{\partial \hat{y}} = \hat{y} - y = \mathbf{-1{,}2}$ (Vorhersage liegt um 1,2 zu tief).
   - Gradienten der **Ausgabeschicht**:
     $$\frac{\partial \mathcal{L}}{\partial w_2} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot a_1 = (-1{,}2)\cdot 1{,}0 = \mathbf{-1{,}2}, \qquad \frac{\partial \mathcal{L}}{\partial b_2} = \mathbf{-1{,}2}$$
   - Fehlersignal zurück in die **verdeckte Schicht** reichen (da $z_1 = 1{,}0 > 0$, ist die ReLU-Steigung $\text{ReLU}'(z_1) = 1$):
     $$\frac{\partial \mathcal{L}}{\partial a_1} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot w_2 = (-1{,}2)\cdot (-0{,}4) = \mathbf{+0{,}48} \quad \Longrightarrow \quad \frac{\partial \mathcal{L}}{\partial z_1} = +0{,}48 \cdot 1 = \mathbf{+0{,}48}$$
     $$\frac{\partial \mathcal{L}}{\partial w_1} = \frac{\partial \mathcal{L}}{\partial z_1} \cdot x = 0{,}48 \cdot 2{,}0 = \mathbf{+0{,}96}, \qquad \frac{\partial \mathcal{L}}{\partial b_1} = \mathbf{+0{,}48}$$
4. **Gewichts-Update ($\theta_{\text{neu}} = \theta - \eta \cdot \text{Gradient}$ mit $\eta = 0{,}1$):**
   $$w_2^{\text{neu}} = -0{,}4 - 0{,}1\cdot(-1{,}2) = \mathbf{-0{,}28}, \quad b_2^{\text{neu}} = 0{,}2 - 0{,}1\cdot(-1{,}2) = \mathbf{+0{,}32}$$
   $$w_1^{\text{neu}} = 0{,}5 - 0{,}1\cdot 0{,}96 = \mathbf{0{,}404}, \quad b_1^{\text{neu}} = 0{,}0 - 0{,}1\cdot 0{,}48 = \mathbf{-0{,}048}$$
   *Probe im nächsten Forward Pass:* $z_1^{\text{neu}} = 0{,}404 \cdot 2 - 0{,}048 = 0{,}76 \Rightarrow \hat{y}^{\text{neu}} = -0{,}28 \cdot 0{,}76 + 0{,}32 = \mathbf{+0{,}107}$. Der Fehler $\mathcal{L}$ ist in einem einzigen Schritt von **0,72 auf 0,399 fast halbiert**!
   Exakt diese Rechnung übernimmt `loss.backward()` in PyTorch automatisch für Hunderttausende Gewichte.
:::

### Die vier zentralen Stellschrauben (Hyperparameter) des Trainings

Während Gewichte und Biases vom Netz selbst gelernt werden, legen Sie vor dem Start vier zusammenhängende **Hyperparameter** fest, die Geschwindigkeit, Stabilität und Generalisierung des Trainings steuern (Abbildung 7):

1. **Batch-Größe (*Batch Size*):** Bestimmt, wie viele Trainingsbeispiele gemeinsam als Paket durch das Netz geschickt werden, bevor ein Gewichts-Update erfolgt.
   - *Full-Batch* (alle 5.858 Zeitfenster auf einmal): Macht nur **ein einziges** Update pro Epoche, verbraucht viel Speicher und kommt extrem träge voran (Abbildung 7, rechts, rote gestrichelte Linie).
   - *Reines Einzel-SGD (Batch Size = 1)*: Aktualisiert nach jedem Datenpunkt, springt aber nervös hin und her und lastet parallele Hardware schlecht aus.
   - *Mini-Batch (32, 64 oder 128, Praxisstandard)*: Vereint flotte Hardware-Parallelisierung mit vielen gezielten Updates pro Epoche (92 Updates je Epoche bei Batch Size = 64), wobei das leichte Stichproben-Rauschen dem Netz sogar hilft, flache, gut generalisierende Minima zu finden [@goodfellow2016deeplearning].
2. **Anzahl der Epochen (*Epochs*):** Eine **Epoche** bedeutet, daß das Netz **einmal den gesamten Trainingsdatensatz** (aufgeteilt in seine Mini-Batches) gesehen hat. Zu wenige Epochen führen zu **Underfitting**; trainiert man dagegen über zu viele Epochen ohne rechtzeitigen Abbruch (**Early Stopping**) oder Regularisierung (**Dropout**, **Weight Decay**), lernt das Netz die Trainingsdaten auswendig (**Overfitting**). In der Praxis wählt man eine großzügige Obergrenze (z. B. 40 bis 100 Epochen) und stoppt automatisch über **Early Stopping** am besten Validierungspunkt.
3. **Lernrate (*Learning Rate* $\eta$):** Der mit Abstand wichtigste Hyperparameter! Ist $\eta$ viel zu klein, kriecht das Training kaum vom Fleck; ist $\eta$ zu groß (z. B. $\eta = 0{,}025$ bei AdamW in Abbildung 7, links), überspringt der Optimierer das Tal und der Verlust schwankt heftig. Bewährter Startwert für Adam / AdamW ist **0,001** ($10^{-3}$) bis **0,0005** ($5 \cdot 10^{-4}$); fortgeschrittene Läufe senken $\eta$ gegen Trainingsende sanft ab (*Learning Rate Decay / Cosine Annealing* [@loshchilov2017sgdr]).
4. **Optimierer (*Optimizer*, SGD vs. Adam / AdamW):** Klassischer **Stochastic Gradient Descent (SGD)** nutzt für alle 328.838 Gewichte dieselbe starre Schrittweite und kommt in engen Schluchten nur langsam voran; **Momentum** (Polyak 1964 [@polyak1964momentum]) glättet die Richtung wie eine träge rollende Kugel. **Adam (*Adaptive Moment Estimation*, Kingma & Ba 2015)** [@kingma2015adam] kombiniert dieses Richtungs-Gedächtnis mit einer **individuell angepaßten Schrittweite für jedes einzelne Gewicht**. **Ilya Loshchilov und Frank Hutter (2019)** zeigten auf der ICLR, daß die klassische $L_2$-Gewichtsbremse innerhalb der adaptiven Skalierung von Adam verzerrt wird, und entkoppelten den Schrumpfungsschritt sauber als **AdamW (*Adam with Decoupled Weight Decay*)** [@loshchilov2019adamw] – heute der verläßliche Standard-Optimierer in PyTorch und modernen Sprachmodellen.

:::slides-only{minutes="2.5" subtitle="Training effizient takten"}
### Epochen & Mini-Batches: Warum Batch Size 32–128 der Standard ist

| Strategie | Updates je Epoche (bei 5.858&nbsp;Zeilen) | Rechengeschwindigkeit & Hardware | Lernverhalten & Generalisierung |
|---|---:|---|---|
| **Einzel-SGD (Batch&nbsp;=&nbsp;1)** | 5.858&nbsp;Updates | Langsam (keine Matrix-Parallelität) | Stark verrauschte Sprünge |
| **Mini-Batch (32 bis 128)** | **46 bis 184&nbsp;Updates** | **Schnell** (ideal für CPU &amp; GPU) | **Bester Kompromiß:** stabil + hilfreiches Rauschen |
| **Großer Batch (512+)** | 12&nbsp;Updates | Schnelle Epoche, hoher Speicherbedarf | Wenige Schritte je Epoche, oft spitzere Minima |
| **Full-Batch (5.858)** | Nur 1&nbsp;Update! | Träge bei großen Datenmengen | Exakter Gradient, braucht sehr viele Epochen |

> **Begriffs-Anker:** **1 Epoche** = das gesamte Trainingsset wurde einmal durchlaufen; **1 Iteration (Step)** = ein Vorwärts-/Rückwärts-Update auf genau **einem Mini-Batch**.
<!-- notes -->
Häufige Prüfungs- und Verständnisfrage kurz klären: Wenn 6.400 Trainingszeilen mit Batch Size 64 über 10 Epochen trainiert werden, wie oft werden die Gewichte aktualisiert? Pro Epoche 100 Batches = 100 Updates, über 10 Epochen also insgesamt 1.000 Gewichts-Updates!
:::

:::slides-and-book{minutes="3.0" subtitle="Echte PyTorch-Messung auf unseren Sensordaten" title="Optimierer, Lernrate & Batch-Größe im direkten PyTorch-Vergleich"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/07-optimizer-und-batchsize.png" alt="Zweiteilige PyTorch-Experimentgrafik auf den Smartphone-Sensordaten (UCI HAR): Links 1. Optimierer und Lernrate im Vergleich über 20 Epochen: AdamW mit zu hoher Lernrate 0,025 (rot gestrichelt) schwankt stark instabil über 1,0; klassisches SGD mit 0,008 (gelb) sinkt nur langsam; SGD mit Momentum 0,9 (blau) und AdamW mit moderater Lernrate 0,0005 (grün) erreichen bereits nach wenigen Epochen niedrige Validierungsverluste unter 0,25; Rechts 2. Einfluß der Batch-Größe bei gleicher Epochenzahl: Mini-Batch 64 (92 Updates/Epoche, grün) und Mini-Batch 16 (blau) erreichen rasch hohe Validierungs-Genauigkeit, während Full-Batch 5.858 (nur 1 Update/Epoche, rot gestrichelt) deutlich langsamer aufholt" />
<span class="ml-caption"><strong>Abbildung 7:</strong> Reale PyTorch-Trainingsläufe eines dreischichtigen MLPs auf dem Smartphone-Datensatz: Links der Einfluß von Optimierer und Lernrate <em>η</em> [@polyak1964momentum; @kingma2015adam; @loshchilov2019adamw]; rechts der Unterschied zwischen 92 Mini-Batch-Updates (Batch Size = 64) und einem einzigen Full-Batch-Update pro Epoche.</span>
</div>

> **Bewährtes Startrezept für fast jedes neue MLP:** **AdamW** mit Lernrate **$\eta = 0{,}001$** (bzw. $5 \cdot 10^{-4}$), **Batch Size = 64** und Überwachung des Validierungsverlusts für **Early Stopping**.
<!-- notes -->
Beide Hälften zeigen echte Messungen aus unserem PyTorch-Skript über 20 Epochen: Links sieht man sofort, wie eine um Faktor 50 zu große Lernrate (0,025 rot gestrichelt) das Training komplett destabilisiert, während AdamW mit η = 0,0005 in wenigen Epochen ins Tal fällt. Rechts sieht man, warum Full-Batch bei gleicher Epochenzahl chancenlos zurückbleibt: In 20 Epochen durfte Full-Batch nur 20 Schritte gehen, Mini-Batch 64 dagegen 1.840 Schritte!
:::

### Systematische Herausforderungen beim Training tiefer Netze & Gegenmaßnahmen

Weil tiefe Netze Hunderttausende gekoppelter Gewichte über viele Schichten hinweg multiplizieren, treten vier **typische systematische Schwächen** auf, die Sie an klaren Symptomen erkennen und gezielt abstellen können (Abbildung 8):

1. **Unskalierte Eingaben & ungeeignete Startgewichte:** Haben Merkmale völlig verschiedene Größenordnungen (oder setzen Sie versehentlich alle Startgewichte auf exakt 0), explodieren die Zwischensummen $z$ bis zu `NaN`-Fehlern bzw. lernen alle Knoten einer Schicht wegen identischer Symmetrie exakt dasselbe! *Gegenmaßnahme:* Eingaben stets mit einem auf `X_train` gefitteten `StandardScaler` normieren (**Vorlesung 03 & 06**) und eine zur Aktivierungsfunktion passende Zufalls-Initialisierung wählen (**Kaiming-He-Initialisierung** für ReLU [@he2015delving], **Xavier-/Glorot-Initialisierung** für Tanh/Sigmoid [@glorot2010understanding]; Details zu PyTorchs Voreinstellung siehe Vertiefung 2).
2. **Verschwindende Gradienten (*Vanishing Gradients*, Hochreiter 1991 [@hochreiter1991untersuchungen; @schmidhuber2022history]):** Bei Sigmoid- oder Tanh-Ketten schrumpft das rückpropagierte Fehlersignal von Schicht zu Schicht gegen null, so daß die vorderen Schichten praktisch eingefroren bleiben. *Gegenmaßnahme:* **ReLU** [@fukushima1969relu; @nair2010relu] oder **GELU** [@hendrycks2016gelu] in den verdeckten Schichten nutzen (und bei sehr tiefen Architekturen Normalisierungs- und Kurzschluß-Verbindungen ergänzen, siehe Ausblick).
3. **Tote ReLU-Knoten (*Dead ReLUs*):** Stößt ein zu grober Lernschritt den Bias eines ReLU-Knotens so weit ins Negative, daß für *alle* Trainingspunkte $z < 0$ gilt, gibt der Knoten nur noch 0 aus – und weil seine Steigung links von null ebenfalls 0 ist, fließt nie wieder ein Gradient durch ihn hindurch. *Gegenmaßnahme:* Moderate Lernrate ($\eta \le 10^{-3}$) mit AdamW oder glatte bzw. durchlässige Varianten wie GELU [@hendrycks2016gelu] oder LeakyReLU [@maas2013leakyrelu].
4. **Massives Overfitting (Auswendiglernen):** Mit 328.838 Parametern kann ein MLP problemlos die individuellen Eigenheiten einzelner Trainingspersonen auswendig lernen; der Trainingsverlust sinkt gegen 0,00, während der **Validierungsverlust wieder ansteigt** (**Vorlesung 06**). *Drei zusammenwirkende Gegenmaßnahmen:*
   - **Dropout:** Während jedes Trainings-Batches schaltet `nn.Dropout(p)` zufällig einen Anteil $p$ (typisch 0,2 bis 0,4) der verdeckten Knoten vorübergehend auf 0 (und skaliert die verbleibenden Knoten im *Inverted Dropout* automatisch mit $\frac{1}{1-p}$ hoch). Dadurch darf sich kein Knoten blind auf einen bestimmten Nachbarknoten verlassen (*Co-Adaptation* wird unterbunden), und das Netz verhält sich wie ein Ensemble vieler ausgedünnter Teilnetze. Konzeptionell geht dieses stochastische Ausblenden während des Lernens bereits auf **Stephen J. Hansons *Stochastic Delta Rule* (1990)** zurück [@hanson1990stochastic; @schmidhuber2022history]; **Geoffrey Hinton et al. (2012)** prägten den Namen **Dropout** [@hinton2012dropout], und **Nitish Srivastava et al. (2014)** etablierten es als Standardwerkzeug im Deep Learning [@srivastava2014dropout].
   - **Entkoppelter Weight Decay (AdamW):** Hält die Beträge der Gewichte analog zur Ridge-Regularisierung aus **Vorlesung 04** moderat [@loshchilov2019adamw].
   - **Frühzeitiger Abbruch (*Early Stopping*):** Speichert nach jeder Epoche den Modellzustand (`state_dict`), solange der Validierungsverlust einen neuen Tiefstwert erreicht, und bricht das Training ab, sobald sich der Validierungsverlust über mehrere Gedulds-Epochen (*Patience*) nicht mehr verbessert.

:::slides-and-book{minutes="3.0" subtitle="Systematische Diagnose & Abhilfe" title="Vier typische systematische Schwächen tiefer Netze & ihre Gegenmaßnahmen"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/07-fallstricke-und-gegenmassnahmen.drawio.svg" alt="Vierspaltige Übersicht systematischer Deep-Learning-Schwächen mit roten Symptom-Karten oben und grünen Gegenmaßnahmen unten: 1. Unskalierte Eingaben (z in extremen Bereichen, Loss schwankt oder wird NaN -> StandardScaler nur auf X_train plus gezielte He-/Xavier-Init wie nn.init.kaiming_normal_); 2. Vanishing Gradients (Sigmoid/Tanh-Ränder haben Steigung kleiner gleich 0,25, frühe Schichten lernen nichts -> ReLU oder GELU in Hidden Layers, bei sehr tiefen Netzen Skip Connections & BatchNorm); 3. Tote ReLUs / Instabilität (zu hohe Lernrate stößt Knoten dauerhaft in z < 0 mit Steigung 0 -> AdamW mit moderater Lernrate um 0,001, Scheduler oder GELU / LeakyReLU); 4. Starkes Overfitting (Train-Loss sinkt gegen 0, Val-Loss steigt wieder -> Dropout p = 0,2 bis 0,4, Weight Decay in AdamW und Early Stopping am Validierungs-Minimum)" />
<span class="ml-caption"><strong>Abbildung 8:</strong> Die vier häufigsten Fehlerquellen beim Trainieren mehrschichtiger Netze und ihre direkten technischen Gegenmaßnahmen [@glorot2010understanding; @he2015delving; @maas2013leakyrelu; @hanson1990stochastic; @srivastava2014dropout; @loshchilov2019adamw].</span>
</div>

> **Praxis-Merksatz:** Wenn ein Neuronales Netz nicht lernt oder schlecht generalisiert, liegt es fast immer an einer dieser vier Stellen: **Skalierung**, **Aktivierung**, **Lernrate** oder **fehlender Regularisierung**.
<!-- notes -->
Diese vier Spalten sind der praktische Debugging-Leitfaden für Studierende: Bevor man blind Schichten hinzufügt, prüft man der Reihe nach: 1. Sind meine Daten skaliert? 2. Steht ReLU/GELU in den Hidden Layers? 3. Ist die Lernrate um 0,001? 4. Greifen Dropout und Early Stopping?
:::

:::slides-only{minutes="2.5" subtitle="Schutzschild gegen Auswendiglernen"}
### Overfitting im Netz stoppen: Dropout, Weight Decay & Early Stopping
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Dropout (<code>nn.Dropout(p=0.3)</code>)</strong>
<ul>
<li><strong>Prinzip:</strong> Schaltet im Training pro Batch zufällig 30 % der Knoten stumm; verhindert blindes Aufeinander-Verlassen (<em>Co-Adaptation</em>).</li>
<li><strong>Historie [@schmidhuber2022history]:</strong> Vorläufer <em>Stochastic Delta Rule</em> (Hanson 1990 [@hanson1990stochastic]) → Name &amp; Durchbruch Hinton et al. (2012) [@hinton2012dropout] &amp; Srivastava et al. (2014) [@srivastava2014dropout].</li>
<li><strong>Wichtig:</strong> Bei der Prüfung (<code>model.eval()</code>) sind wieder <strong>alle</strong> Knoten aktiv!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Weight Decay (AdamW) &amp; Early Stopping</strong>
<ul>
<li><strong>Weight Decay [@loshchilov2019adamw]:</strong> Schrumpft zu große Gewichte sanft in jedem Schritt (wie Ridge-Bremse in VL 04).</li>
<li><strong>Early Stopping:</strong> Prüft nach jeder Epoche den <strong>Validierungs-Verlust</strong> (ohne Gradienten-Update!).</li>
<li><strong>Checkpoint sichern:</strong> Steigt der Validierungs-Verlust wieder an, lädt man die Gewichte der besten Epoche zurück.</li>
</ul>
</div>
</div>
</div>

> **Zwingende Umschaltung in PyTorch:** Vor dem Training **`model.train()`** (Dropout eingeschaltet), vor jeder Validierung und jedem Test **`model.eval()`** (Dropout ausgeschaltet)!
<!-- notes -->
Der Hinweis auf `model.train()` vs. `model.eval()` spart Studierenden in der Praxis Stunden der Fehlersuche: Vergißt man beim Testen `model.eval()`, würfelt Dropout auch bei der Vorhersage weiter zufällig Knoten weg und verschlechtert die Testgenauigkeit unnötig.
:::

:::slides-only{minutes="2.5" subtitle="Lernkurven sicher interpretieren"}
### Diagnose-Kompaß: Trainings- und Validierungskurven richtig lesen

| Beobachtung im Verlust-Plot (Train-Loss vs. Val-Loss) | Diagnose | Konkreter nächster Schritt |
|---|---|---|
| **Beide Verluste bleiben hoch** und sinken kaum | **Underfitting** (oder $\eta$ viel zu klein) | Mehr Knoten/Schichten, länger trainieren oder Lernrate $\eta$ leicht anheben |
| **Loss springt wild auf und ab** oder wird `NaN` | **Instabilität** ($\eta$ zu groß / unskaliert) | `StandardScaler` prüfen und Lernrate um **Faktor 5 bis 10 senken** |
| **Train-Loss $\to 0$, aber Val-Loss steigt ab Epoche $k$ wieder** | **Overfitting** (Auswendiglernen!) | **Early Stopping** bei Epoche $k$, **Dropout** erhöhen (0,2&nbsp;→&nbsp;0,4), `weight_decay` |
| **Train-Loss leicht höher als Val-Loss**, beide sinken ruhig | **Normal bei aktivem Dropout!** | Kein Fehler: Im Training fehlt ein Teil der Knoten, in `model.eval()` helfen alle mit |

> **Lernkurven auswerten:** Vergleichen Sie in jeder Epoche Trainings- und Validierungsverlust: Steigt der Validierungsverlust wieder an, stoppen Sie per Early Stopping. Bei aktivem Dropout kann der Validierungsverlust anfangs niedriger liegen als der Trainingsverlust, weil unter `model.eval()` wieder alle Knoten mitrechnen.
<!-- notes -->
Die vierte Tabellenzeile beantwortet eine Frage, die garantiert in jedem Hands-on-Kurs kommt: „Warum ist mein Validierungsfehler plötzlich besser als mein Trainingsfehler – habe ich ein Datenleck?“ Nein: Bei aktivem Dropout wird der Trainingsverlust mit gedrosselten Knoten gemessen, der Validierungsverlust in `model.eval()` dagegen mit dem vollständigen Netz!
:::

:::vertiefung{title="Mathematische & technische Vertiefung 2: Warum Kaiming-He-Initialisierung die Varianz über viele Schichten stabil hält"}
Warum darf man alle Gewichte eines Netzes zu Beginn **niemals auf exakt 0** setzen, aber auch nicht aus einer Standardnormalverteilung $\mathcal{N}(0, 1)$ würfeln?
- **Das Symmetrie-Problem bei $W = 0$:** Starten alle Knoten einer verdeckten Schicht mit identischen Gewichten 0, berechnen sie im Forward Pass exakt denselben Wert und erhalten im Backward Pass exakt denselben Gradienten – sämtliche 256 Knoten blieben für alle Zeiten identische Klone eines einzigen Neurons!
- **Das Varianz-Problem bei zu großen oder zu kleinen Zufallszahlen:** Hat eine Schicht $n_{\text{ein}}$ unkorrelierte Eingänge mit Mittelwert 0 und Varianz 1 (z. B. $n_{\text{ein}} = 1.152$), dann gilt für die Varianz der Summe $z = \sum_{j=1}^{n_{\text{ein}}} w_j x_j$:
  $$\text{Var}(z) = n_{\text{ein}} \cdot \text{Var}(w) \cdot \text{Var}(x)$$

  Würfelt man $w \sim \mathcal{N}(0, 1)$, wächst die Varianz schon in der ersten Schicht um den Faktor 1.152 an (nach wenigen Schichten Überlauf zu `Inf`/`NaN`). Für symmetrische Aktivierungen wie Tanh leiteten **Xavier Glorot und Yoshua Bengio (2010)** die **Xavier-Initialisierung** ($\text{Var}(w) = \frac{2}{n_{\text{ein}} + n_{\text{aus}}}$) her [@glorot2010understanding]. Weil eine nachgeschaltete **ReLU-Aktivierung** im Mittel genau die negative Hälfte aller Signale auf 0 kappt (die Varianz also halbiert), zeigten **Kaiming He, Xiangyu Zhang, Shaoqing Ren und Jian Sun (2015)** [@he2015delving], daß die Varianz über beliebig viele ReLU-Schichten genau dann konstant nahe 1 bleibt, wenn gilt:
  $$\text{Var}(w) = \frac{2}{n_{\text{ein}}} \quad \Longleftrightarrow \quad \text{Standardabweichung } \sigma_w = \sqrt{\frac{2}{n_{\text{ein}}}}$$

  **Wichtiger PyTorch-Praxishinweis:** Aus historischen Kompatibilitätsgründen nutzt `nn.Linear` in PyTorch per Default `nn.init.kaiming_uniform_(weight, a=math.sqrt(5))`. Mit $a = \sqrt{5}$ entspricht das einer Gleichverteilung auf $[-1/\sqrt{n_{\text{ein}}},\, +1/\sqrt{n_{\text{ein}}}]$ mit Varianz $\text{Var}(w) = \frac{1}{3\,n_{\text{ein}}}$ – also **Faktor 6 kleiner** als das theoretische He-ReLU-Optimum $\frac{2}{n_{\text{ein}}}$! Für flache 2- bis 3-Schichten-MLPs genügt dieser Standard in der Praxis völlig; für tiefere ReLU-Architekturen empfiehlt es sich jedoch, die Gewichte explizit mit `nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")` (bzw. `nn.init.xavier_uniform_(layer.weight)` bei Tanh/Sigmoid) zu initialisieren (Details zu Erwartungswert und Varianz linearer Summen finden Sie in **[Anhang B](/anhang-b-mathematik/)**).
:::

:::slides-only{layout="section" minutes="0.5"}
# 3b. PyTorch & Live-Labor
## Vom `nn.Module`-Bauplan zum 5-Zeilen-Trainingszyklus
:::

### Ihr erstes vollständiges Neuronales Netz in PyTorch

Ab diesem Kapitel nutzen wir für alle Deep-Learning-Modelle **PyTorch** (**Adam Paszke et al., NeurIPS 2019** [@paszke2019pytorch]), das sich in Forschung und Industrie durchgesetzt hat, weil sich jedes Modell wie ganz normaler, zeilenweise nachvollziehbarer Python-Code liest (*Define-by-Run* [@raschka2022pytorch; @zhang2023d2l]).

Der folgende Codeblock zeigt, wie übersichtlich ein dreischichtiges MLP mit ReLU und Dropout als Unterklasse von `nn.Module` aufgebaut wird:

```python
import torch
import torch.nn as nn

class ActivityMLP(nn.Module):
    def __init__(self, in_features: int = 1152, num_classes: int = 6, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),  # Verdeckte Schicht 1
            nn.ReLU(),                    # Nicht-lineare Aktivierung
            nn.Dropout(dropout),          # Zufälliges Ausblenden im Training
            nn.Linear(256, 128),          # Verdeckte Schicht 2
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),  # Ausgabeschicht: 6 Rohscores (Logits)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)                # Vorwärtsdurchlauf von links nach rechts
```

PyTorch arbeitet statt mit NumPy-Arrays mit **`torch.Tensor`-Objekten**, die ohne Änderung der Modelllogik über eine 3-stufige Gerätewahl (`cuda` für NVIDIA-GPUs → `mps` für Apple Silicon → `cpu` als Fallback) per `.to(device)` beschleunigt berechnet werden und ihre gesamte Rechenhistorie für `loss.backward()` automatisch mitprotokollieren (*Autograd*).

:::slides-only{minutes="3.0" subtitle="Schritt 1 in PyTorch: Netzarchitektur als Klasse definieren"}
### Ein komplettes MLP in PyTorch definieren (`nn.Module`)

```python
import torch.nn as nn

class ActivityMLP(nn.Module):
    def __init__(self, in_features: int = 1152, num_classes: int = 6, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256), nn.ReLU(), nn.Dropout(dropout),  # Hidden Layer 1
            nn.Linear(256, 128),         nn.ReLU(), nn.Dropout(dropout),  # Hidden Layer 2
            nn.Linear(128, num_classes),  # Ausgabeschicht: 6 Rohscores (Logits, OHNE Softmax!)
        )

    def forward(self, x):
        return self.net(x)
```

> PyTorch trennt Aufbau und Rechnung klar: In `__init__` legen Sie die Schichten fest, in `forward` nur den Weg der Daten vom Input- zum Output-Layer. Alle Ableitungen für das Lernen berechnet PyTorch automatisch [@paszke2019pytorch; @raschka2022pytorch].
<!-- notes -->
Darauf hinweisen, wie lesbar das im Vergleich zu älteren Frameworks ist: Man sieht auf einen Blick die Zahlenkette 1152 -> 256 -> 128 -> 6, dazwischen jeweils ReLU und Dropout, und am Ende bewußt keine Softmax-Schicht, weil `CrossEntropyLoss` das übernimmt.
:::

Ebenso klar folgt die Trainingsschleife in PyTorch immer demselben **5-Zeilen-Muster pro Mini-Batch**, ergänzt um einen abgetrennten Validierungsblock unter `with torch.no_grad():` (der die Gradienten-Buchführung für schnellere, speichersparende Prüfung abschaltet):

```python
from torch.utils.data import TensorDataset, DataLoader

# 3-stufige Gerätewahl: NVIDIA-GPU (cuda) -> Apple Silicon (mps) -> CPU
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

train_loader = DataLoader(TensorDataset(X_tr_tensor, y_tr_tensor), batch_size=64, shuffle=True)
model = ActivityMLP(in_features=1152, num_classes=6, dropout=0.35).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)

for epoch in range(1, 41):
    model.train()   # Trainingsmodus: Gewichte werden in der Schleife angepaßt (Dropout aktiv)
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()                   # 1. Alte Gradienten auf 0 setzen!
        logits = model(X_batch)                 # 2. Forward Pass
        loss = criterion(logits, y_batch)       # 3. Verlust messen
        loss.backward()                         # 4. Backpropagation (Kettenregel)
        optimizer.step()                        # 5. Gewichte aktualisieren

    model.eval()    # Prüfmodus: Modell eingefroren, keine Gewichtsanpassung (Dropout aus)
    with torch.no_grad():                       # Kein Lernen auf Validierungsdaten!
        val_loss = criterion(model(X_val_tensor.to(device)), y_val_tensor.to(device)).item()
```

Warum ist Zeile 1 (`optimizer.zero_grad()`) in jedem Batch unverzichtbar? Weil PyTorch neue Gradienten standardmäßig auf bestehende Gradienten **aufaddiert** (nützlich, wenn große Pakete auf kleinen Grafikkarten in Teil-Batches zerlegt werden). Ohne `zero_grad()` würden sich alte und neue Fehlersteigungen vermischen und die Schrittweite verfälschen.

:::slides-only{minutes="3.0" subtitle="Schritt 2 in PyTorch: ActivityMLP instanziieren und trainieren"}
### PyTorch-Zyklus: `train()` vs. `eval()`

```python {10-14}
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
model = ActivityMLP(in_features=1152, num_classes=6, dropout=0.35).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)

for epoch in range(1, 41):
    model.train()           # Trainingsmodus: Gewichte werden angepaßt (Dropout aktiv)
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()               # 1. Alte Gradienten löschen!
        logits = model(X_batch)             # 2. Forward Pass (ruft ActivityMLP.forward auf)
        loss = criterion(logits, y_batch)   # 3. Verlust berechnen
        loss.backward()                     # 4. Backpropagation (dL/dw)
        optimizer.step()                    # 5. Gewichte anpassen
    model.eval()            # Prüfmodus: eingefroren, kein Update (Dropout aus)
    with torch.no_grad():
        val_loss = criterion(model(X_val_tensor.to(device)), y_val_tensor.to(device)).item()
```

> **Diese fünf Zeilen bleiben im gesamten weiteren Kurs gleich** – egal ob Sie heute ein MLP auf Sensordaten, nächste Woche ein Bildnetz oder in Vorlesung 10 einen Transformer trainieren!
<!-- notes -->
Direkte Brücke zu unserem 5-Phasen-Schema aus Vorlesung 06: Oben unter `model.train()` sind die Gewichte offen; unten unter `model.eval()` und `with torch.no_grad()` ist das Netz für die Validierungsprüfung strikt eingefroren.
:::

### Interaktives Experiment: Entscheidungsgrenzen und Training im MLP-Labor

Bevor wir auf unseren hochdimensionalen Smartphone-Datensatz wechseln, erproben Sie das Zusammenspiel aller Bausteine im folgenden **interaktiven MLP-Labor** in zwei Dimensionen. Schalten Sie zwischen **XOR**, **konzentrischen Kreisen** und **zwei verschränkten Spiralen** um und vergleichen Sie *1 Neuron (Logistische Regression)* mit einem mehrschichtigen Netz. Testen Sie dabei vor allem die Einstellung **KEINE / Linear**: Sie sehen sofort live, wie selbst ein breites Netz aus 20 → 16 Knoten ohne nicht-lineare Aktivierung zu einer starren Geraden zusammenfällt (und bei Lernrate $\eta = 0{,}000$ vollständig eingefroren bleibt):

:::marimo{title="Interaktives MLP- & Backpropagation-Labor" source="/notebooks/marimo/07_mlp_spielplatz.py" description="Trainieren Sie live im Browser ein Multi-Layer Perceptron auf XOR, Kreisen und Spiralen: Verändern Sie Architektur, Aktivierungsfunktion (ReLU, Tanh, Sigmoid, Linear), Lernrate (ab 0,000) und Dropout und beobachten Sie Entscheidungsgrenze sowie Trainings- und Validierungsverlust in Echtzeit."}
:::

:::slides-only{minutes="4.0" subtitle="Interaktives Live-Experiment"}
### Live-Demo: Interaktives MLP-Labor
<iframe src="/marimo/07_mlp_spielplatz/index.html?embed=slide" title="Interaktives MLP- und Backpropagation-Labor für XOR, Kreise und Spiralen mit wählbarer Architektur, Aktivierungsfunktion, Lernrate und Dropout" class="ml-demo-iframe"></iframe>

> **Im Hörsaal testen:** 1. Bei *XOR* auf *1 Neuron* stellen (~50 % Grenze) → 2. Auf *Tiefes MLP (12 → 8)* mit *KEINE / Linear* stellen (immer noch nur 1 Gerade!) → 3. Auf **ReLU** umschalten (alle 4 Quadranten sofort getrennt) → 4. Auf *Zwei Spiralen* wechseln und live **▶ Trainieren** starten!
<!-- notes -->
Diese vier Klicks in 90 Sekunden machen die Theorie der letzten 40 Minuten unvergeßlich: Zuerst sieht jeder das Scheitern der einzelnen Geraden, dann den Kollaps ohne Aktivierungsfunktion, und beim Umschalten auf ReLU formt sich live vor den Augen der Studierenden die geschlossene Entscheidungsgrenze um die Punkte.
:::

---

## Case Study

*Stufe 2: Vollständige Praxis-Fallstudie mit PyTorch auf realen Smartphone-Rohsignalen*

:::slides-only{layout="section" minutes="0.5"}
# 4. Case Study
## Aktivitätserkennung aus Smartphone-Rohdaten (UCI HAR)
:::

### Ausgangslage: Alltagsaktivitäten direkt aus rohen Smartphone-Sensoren erkennen (UCI HAR)

Prüfen wir nun an einem echten, interdisziplinären Praxisdatensatz, was ein **Mehrschichtiges Perzeptron in PyTorch** leistet, wenn wir **auf jegliches manuelles Feature Engineering verzichten**. Wir nutzen den bekannten **UCI Human Activity Recognition Using Smartphones Dataset** von **Davide Anguita et al. (2013)** [@anguita2013har; @anguita2013hardataset] (Lizenz CC BY 4.0):

- **Versuchsaufbau:** 30 Probandinnen und Probanden im Alter von 19 bis 48 Jahren trugen ein handelsübliches Smartphone an der Hüfte und führten sechs Alltagsaktivitäten aus: **Gehen, Treppe hoch, Treppe runter, Sitzen, Stehen** und **Liegen**.
- **Die rohen Eingabedaten (1.152 Meßwerte je Zeitfenster):** Beschleunigungssensor (*Accelerometer*) und Drehratensensor (*Gyroskop*) zeichneten mit 50 Hz in allen drei Raumachsen ($x, y, z$) auf. Jedes Zeitfenster von 2,56 Sekunden umfaßt 128 aufeinanderfolgende Zeitpunkte über 9 Sensorkanäle (Körperbeschleunigung, Gesamtbeschleunigung inkl. Erdschwerkraft sowie Winkelgeschwindigkeit in $x, y, z$), zusammen also **9 × 128 = 1.152 rohe kontinuierliche Sensorwerte** pro Zeile (insgesamt 10.299 Zeitfenster). Abbildung 9 zeigt exemplarisch den Verlauf der rohen Gesamtbeschleunigung (`total_acc_x`, `total_acc_y`, `total_acc_z`) für Gehen, Sitzen und Liegen.
- **Aufteilung strikt nach Personen (Schutz vor Data Leakage, Vorlesung 06):** Würde man alle 10.299 Zeitfenster zufällig per `train_test_split` mischen, lägen Sekunde 1 und Sekunde 3 derselben Person gleichzeitig im Training und im Test (**Gruppen-Datenleck**, **Vorlesung 06** [@kapoor2023leakage]). Das Netz würde dann bloß den individuellen Gang dieser Person wiedererkennen, statt allgemein gültige Bewegungsmuster zu lernen! Der Datensatz trennt daher strikt **nach Personen**: 21 Personen (7.352 Fenster) stehen für die Modellentwicklung bereit, während **9 völlig unbekannte Personen (2.947 Fenster)** erst ganz am Schluß zur einmaligen Abschlußprüfung herangezogen werden. Aus den 21 Entwicklungspersonen trennen wir ebenso strikt 4 Personen (1.494 Fenster) als **Validierungsmenge** ab und fitten den `StandardScaler` ausschließlich auf den verbleibenden 17 Trainingspersonen (5.858 Fenster).

:::slides-only{minutes="2.5" subtitle="Versuchsaufbau & Trennung nach Personen"}
### Case Study: Aktivitätserkennung mit Smartphone-Sensoren
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1.152 rohe Sensorwerte (UCI HAR [@anguita2013har])</strong>
<ul>
<li><strong>30 Versuchspersonen</strong> mit Smartphone an der Hüfte, <strong>6 Aktivitäten:</strong> <em>Gehen, Treppe hoch, Treppe runter, Sitzen, Stehen, Liegen</em>.</li>
<li><strong>Rohsignale (50 Hz, 2,56 s):</strong> 9 Achsen (Beschleunigung &amp; Gyroskop in <em>x, y, z</em>) × 128 Zeitpunkte = <strong>1.152 rohe Meßwerte je Fenster</strong>.</li>
<li><strong>Herausforderung:</strong> Einzelne Zeitpunkte schwingen um 0 – erst nicht-lineare Kombinationen verraten Bewegung &amp; Lage!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Strikter Personen-Split (kein Data Leakage, VL 06!)</strong>
<ul>
<li><strong>Training (17 Personen, 5.858 Fenster):</strong> <code>StandardScaler</code> fitten &amp; Netzgewichte lernen.</li>
<li><strong>Validierung (4 Personen, 1.494 Fenster):</strong> Dropout &amp; <strong>Early-Stopping-Epoche</strong> bestimmen.</li>
<li><strong>Test (9 völlig neue Personen, 2.947 Fenster):</strong> Einmalige eingefrorene Abschlußprüfung (<code>model.eval()</code>).</li>
</ul>
</div>
</div>
</div>

> Damit das Netz echte Bewegungsmuster statt einzelner Personen lernt, stammen Training (17 Personen), Validierung (4 Personen) und Test (9 neue Personen) von komplett getrennten Teilnehmenden.
<!-- notes -->
Kurz betonen, warum dieser Datensatz so lehrreich ist: Würden wir per Zufalls-Split mischen, läge die scheinbare Genauigkeit sofort über 97 %, weil das Modell den individuellen Gang von Person 7 wiedererkennt. Auf völlig unbekannten Personen zu bestehen ist der einzig belastbare Praxistest.
:::

:::slides-and-book{minutes="2.0" subtitle="Ein Blick in die rohen Beschleunigungsdaten (50 Hz)" title="Wie sehen die 1.152 rohen Sensorwerte für Gehen, Sitzen und Liegen aus?"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/07-har-rohsignale-streifen.png" alt="Dreiteilige Zeitreihen-Grafik der rohen Gesamtbeschleunigung total_acc_x, total_acc_y und total_acc_z über 0 bis 2,54 Sekunden (50 Hz) aus dem UCI-HAR-Datensatz: 1. Gehen zeigt starke rhythmische Schrittschwingungen um 1 g; 2. Sitzen verläuft ruhig mit Erdschwerkraft auf der vertikalen x-Achse (nahezu identisch zum Stehen am Hüftgurt); 3. Liegen verläuft ebenfalls ruhig, aber mit um 90 Grad auf die y- und z-Achse gekipptem Schwerkraftvektor" />
<span class="ml-caption"><strong>Abbildung 9:</strong> Eigene Darstellung der rohen Smartphone-Gesamtbeschleunigung (<code>total_acc_x/y/z</code>, 0–2,54 s) aus <code>uci_har_smartphones.npz</code> (CC BY 4.0) [@anguita2013har]: Beim <strong>Gehen</strong> liefern erst die rhythmischen Auslenkungen das Signal für die ReLU-Schichten; beim <strong>Liegen</strong> kippt die Erdschwerkraft eindeutig um 90°, während <strong>Sitzen</strong> und <strong>Stehen</strong> am Hüftgurt physikalisch fast dieselbe ruhige Vertikallage zeigen.</span>
</div>

> **Physikalischer Vorblick auf das Training:** Beim **Gehen** schwingt der Sensor rhythmisch auf und ab, beim **Liegen** kippt die Schwerkraft um 90° – **Sitzen** und **Stehen** sehen am Hüftgurt dagegen fast deckungsgleich aus!
<!-- notes -->
An diesen drei Streifen wird die ganze Fallstudie in 60 Sekunden intuitiv greifbar: Links sieht man das Schwingungsproblem für lineare Modelle (Auf und Ab hebt sich im Mittel auf), rechts sieht man, warum Liegen zu 100 % erkannt wird, und in der Mitte ahnt man schon den Grund für die spätere Hauptverwechslung Sitzen vs. Stehen.
:::

### Overfitting auf fremden Personen beobachten und mit Dropout + Early Stopping abfangen

Trainieren wir unser PyTorch-Modell `ActivityMLP` (1.152 → 256 → 128 → 6, 328.838 Parameter) über 40 Epochen auf den 17 Trainingspersonen einmal **ohne jede Regularisierung** (`dropout=0.0`, kein Weight Decay) und einmal **mit Regularisierung** (`dropout=0.35`, AdamW mit `weight_decay=0.02` und Sicherung des besten Validierungs-Checkpoints), zeigt Abbildung 10 den Lehrbuchfall aus **Vorlesung 06**:

- **Ohne Regularisierung (Abbildung 10, links):** Der blaue Trainingsverlust stürzt binnen weniger Epochen auf **0,016** ab (~99,6 % Trainingsgenauigkeit). Das Netz prägt sich die individuellen Schrittmuster der 17 Trainingspersonen bis ins kleinste Detail ein. Auf den 4 fremden Validierungspersonen erreicht der rote Verlust sein Minimum (0,273) bereits nach Epoche 2 und klettert danach immer weiter bis über **0,42** nach oben, weil das Netz immer selbstsicherer falsche personenspezifische Details verallgemeinert!
- **Mit Dropout ($p = 0{,}35$) + AdamW + Early Stopping (Abbildung 10, rechts):** Durch das zufällige Ausblenden von 35 % der Knoten in jedem Batch bleibt der Trainingsverlust bewußt etwas höher, dafür sinkt der grüne **Validierungsverlust** deutlich tiefer auf **0,196** (Epoche 4, markiert durch den gelben Punkt) und verläuft insgesamt wesentlich flacher. Genau diesen gesicherten Bestzustand (`best_state_dict`) laden wir für die Abschlußprüfung zurück.

:::slides-and-book{minutes="3.0" subtitle="Regularisierung in Aktion" title="Lernkurven auf Smartphone-Rohsignalen: Overfitting vs. Dropout + Early Stopping"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/07-har-lernkurven-dropout.png" alt="Zweiteiliger Verlustverlauf über 40 Epochen auf den 1.152 Smartphone-Rohsignalen: Links 1. Ohne Regularisierung (kein Dropout, Adam): Der blaue Trainings-Verlust fällt fast auf null (~0,016), während der rote Validierungs-Verlust auf den 4 fremden Personen ab Epoche 2 wieder steil über 0,40 bis 0,54 ansteigt (rot markierte Overfitting-Zone: Netz lernt 17 Trainingspersonen auswendig); Rechts 2. Mit Dropout (p = 0,35) plus AdamW plus Early Stopping: Der grüne Validierungs-Verlust erreicht bei Epoche 4 einen deutlich niedrigeren Tiefstwert von 0,196 (gelbe gestrichelte Linie: Bestes Modell gesichert) und bleibt flacher" />
<span class="ml-caption"><strong>Abbildung 10:</strong> Echte PyTorch-Verlustkurven auf 1.152 Smartphone-Rohsignalen: Ohne Regularisierung (links) lernt das 328.838-Parameter-Netz die 17 Trainingspersonen auswendig; <strong>Dropout (<em>p</em> = 0,35)</strong>, <strong>Weight Decay (AdamW)</strong> und <strong>Early Stopping</strong> (rechts) senken den Validierungsverlust von 0,273 auf <strong>0,196</strong> [@srivastava2014dropout; @loshchilov2019adamw].</span>
</div>

> **Beachten Sie Epoche 1 bis 4 rechts:** Weil im Training 35 % der Knoten durch Dropout stummgeschaltet sind, liegt der grüne Validierungsverlust (`model.eval()`, alle Knoten aktiv) anfangs sogar *unter* dem blauen Trainingsverlust!
<!-- notes -->
Links zeigen, wie trügerisch ein Blick nur auf den Trainingsverlust wäre: Nach 40 Epochen meldet das unregularisierte Netz stolz fast 0,000 Trainingsfehler, wird auf fremden Menschen aber von Epoche zu Epoche unsicherer. Rechts sichert Early Stopping exakt den Punkt bester Verallgemeinerung.
:::

### Modellvergleich auf 9 völlig neuen Personen & physikalische Fehleranalyse

Werten wir nun sämtliche klassischen Modelle aus **Vorlesung 05** sowie unser eingefrorenes **PyTorch-MLP** auf denselben 1.152 rohen Sensordaten der **9 ungesehenen Testpersonen (2.947 Zeitfenster)** aus (Abbildung 11 und Tabelle). Neben der Gesamt-Trefferquote (**Test-Accuracy**) weisen wir den **Macro-F1** aus: Dazu wird der aus **Vorlesung 06** bekannte F1-Score (ausgewogener Kompromiß aus Precision und Recall) zunächst für jede der sechs Aktivitäten einzeln berechnet und anschließend gleichgewichtet über alle sechs Klassen gemittelt, damit jede Aktivität exakt gleich stark zählt:

| Modell auf 1.152&nbsp;rohen Sensorwerten (ohne Hand-Features) | Test-Accuracy (9&nbsp;neue Personen) | Macro-F1 | Einordnung des Ergebnisses |
|---|---:|---:|---|
| **1. Mehrheits-Baseline (`DummyClassifier`)** | 18,2&nbsp;% | 5,1&nbsp;% | Rät immer *Liegen* (537&nbsp;/&nbsp;2.947&nbsp;Fälle) |
| **2. Logistische Regression (linear, VL&nbsp;05)** | **57,8&nbsp;%** | 54,8&nbsp;% | **Scheitert an Rohschwingungen** (Mittelwert einer Schwingung um 0 bleibt 0!) |
| **3. Einzelner Entscheidungsbaum (`max_depth=12`, VL&nbsp;05)** | 73,4&nbsp;% | 72,5&nbsp;% | Einzelne Zeitpunkte $x_t \le c$ erfassen keine Bewegungsenergie |
| **4. Random Forest (200&nbsp;Bäume, VL&nbsp;05)** | 86,0&nbsp;% | 85,7&nbsp;% | Ensemble glättet, braucht aber hunderte Einzelpunkt-Schnitte |
| **5. Gradient Boosting (`HistGradientBoostingClassifier`, VL&nbsp;05)** | 90,5&nbsp;% | 90,3&nbsp;% | Stärkstes klassisches Modell durch sequentielle Fehlerkorrektur |
| **6. PyTorch-MLP *ohne* Regularisierung (40&nbsp;Epochen)** | 89,3&nbsp;% | 89,4&nbsp;% | Lernt Trainingspersonen auswendig (Overfitting) |
| **7. PyTorch-MLP *mit* Dropout (0,35) + AdamW + Early Stopping** | **90,9&nbsp;%** | **90,8&nbsp;%** | **Bestes Modell auf Rohsignalen:** lernt eigene interne Signalmerkmale! |

Zwei Ergebnisse dieser Tabelle verdienen besondere Beachtung:
1. **Warum bricht die Logistische Regression auf 57,8 % ein (während sie auf den 561 von Ingenieuren handgebauten Frequenz- und Energiemerkmalen desselben Datensatzes über 94 % erreicht)?** Weil eine Gehbewegung den Beschleunigungssensor abwechselnd nach oben (+0,8 g) und nach unten (−0,8 g) auslenkt (Abbildung 9, links) – und zu welchem exakten Zeitpunkt innerhalb des 2,56-Sekunden-Fensters der Schritt beginnt, ist reiner Zufall! Eine einzelne gewichtete Summe $w^\top x$ kann keine Bewegungsintensität (wie Quadrate $x_t^2$ oder Beträge $|x_t|$) berechnen. Die verdeckten **ReLU-Schichten** unseres MLPs lernen solche Gleichrichtungs- und Energiemerkmale dagegen völlig selbständig!
2. **Wo irrt selbst unser bestes PyTorch-MLP noch (Abbildung 11, rechts)?** Ein Blick in die **6×6-Konfusionsmatrix** offenbart ein bemerkenswert klares Muster: **Liegen** wird zu **100,0 % (537 von 537 Fenstern!)** fehlerfrei erkannt, weil die Erdschwerkraft das Smartphone waagerecht durchdringt (Abbildung 9, rechts). Auch die drei Geh-Aktivitäten werden zu rund 90 bis 99 % sauber getrennt. Von den insgesamt 269 Fehlklassifikationen im gesamten Testdatensatz entfallen **152 Fehler (82 + 70 = 56,5 % aller Fehler!) auf eine einzige Verwechslung: Sitzen ↔ Stehen** (rot umrandet). Warum? Weil das Smartphone in dieser Studie **an der Hüfte** getragen wurde – und ein Hüftgurt hängt sowohl beim ruhigen Stehen als auch beim aufrechten Sitzen nahezu reglos und senkrecht im Schwerefeld der Erde (Abbildung 9, Mitte)!

:::slides-and-book{minutes="3.0" subtitle="Praxistest auf unbekannten Personen" title="Modellvergleich auf 1.152 Rohsignalen & 6×6-Konfusionsmatrix"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/07-har-modellvergleich-konfusion.png" alt="Zweiteilige Ergebnisgrafik auf den 2.947 Testfenstern von 9 neuen Personen: Links 1. Balkendiagramm der Test-Accuracy ohne Hand-Features: Mehrheits-Baseline 18,2 %, Logistische Regression 57,8 % (rot), Entscheidungsbaum 73,4 %, Random Forest 86,0 %, PyTorch-MLP ohne Dropout 89,3 %, Gradient Boosting 90,5 % und PyTorch-MLP mit Dropout, AdamW und Early Stopping an der Spitze mit 90,9 %; Rechts 2. Dunkle kontrastreiche 6x6-Konfusionsmatrix des PyTorch-MLP: Liegen wird perfekt erkannt (537/537), Gehen (462), Treppe hoch (422) und Treppe runter (414) sehr zuverlässig, während der rot gestrichelt markierte Block Sitzen vs. Stehen mit 82 plus 70 = 152 Verwechslungen über die Hälfte aller Fehler ausmacht" />
<span class="ml-caption"><strong>Abbildung 11:</strong> Abschlußprüfung auf 9 völlig unbekannten Personen (2.947 Zeitfenster, 1.152 Rohsignale ohne Hand-Features): Während die lineare Logistische Regression auf 57,8 % einbricht, erreicht das regularisierte <strong>PyTorch-MLP 90,9 %</strong> (links); über die Hälfte aller Restfehler entfällt auf die physikalisch kaum unterscheidbare Hüftlage <strong>Sitzen ↔ Stehen</strong> (rechts) [@anguita2013har].</span>
</div>

> **Zwei zentrale Lehren:** **(1)** Tiefe ReLU-Schichten lernen fehlende Signalmerkmale selbständig (+33 Prozentpunkte gegenüber Logistischer Regression); **(2)** wo den Sensordaten selbst die Information fehlt (*Hüfttelefon bei Sitzen vs. Stehen*), stößt auch jedes Neuronale Netz an eine physikalische Grenze.
<!-- notes -->
Rechts das rote gestrichelte Quadrat zeigen: Liegen hat 537 Treffer und 0 Fehler! Aber zwischen Sitzen und Stehen am Hüftgurt fehlt der Kniewinkel – ein wunderbares Beispiel dafür, daß Konfusionsmatrizen aus Vorlesung 06 uns sagen, wann wir nicht ein noch tieferes Netz, sondern einen Sensor am Oberschenkel oder Handgelenk brauchen!
:::

:::slides-only{minutes="2.5" subtitle="Was uns die Fehleranalyse lehrt"}
### Was das Netz aus Rohsignalen lernt und wo seine Grenze liegt
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Warum das MLP (+33 %-Punkte vs. Log. Regr.) gewinnt</strong>
<ul>
<li><strong>Rohschwingung um 0:</strong> Ein Schritt pendelt zwischen +0,8 g und −0,8 g mit zufälliger Startphase – eine einzelne lineare Summe hebt sich gegenseitig auf (57,8 %).</li>
<li><strong>Automatische Merkmalsbildung:</strong> Die verdeckten ReLU-Schichten formen aus den 1.152 Rohwerten selbständig neue Zwischenmerkmale wie Bewegungsstärke &amp; Achsenkopplung (90,9 %)!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Warum Sitzen ↔ Stehen (56,5 % aller Fehler) bleibt</strong>
<ul>
<li><strong>Liegen (537 / 537 = 100 %):</strong> Schwerkraftvektor kippt um 90° – eindeutig im Sensor sichtbar.</li>
<li><strong>Sitzen vs. Stehen (82 + 70 Fehler):</strong> Ein Smartphone <em>am Hüftgurt</em> hängt in beiden Haltungen ruhig und senkrecht.</li>
<li><strong>Praxis-Konsequenz:</strong> Kein noch so tiefes Netz ersetzt fehlende Sensorinformation!</li>
</ul>
</div>
</div>
</div>

> **Ingenieur-Fazit:** Deep Learning erspart Ihnen mühsames Hand-Feature-Engineering auf Rohsignalen, aber die **Fehleranalyse per Konfusionsmatrix (VL 06)** verrät Ihnen, wo die physikalische Grenze Ihrer Eingangsdaten liegt.
<!-- notes -->
Schöner Rückbezug auf Vorlesung 02 („Garbage in, garbage out“ bzw. Informationsgehalt der Daten): Würde ein Produktteam hier drei Monate lang immer größere Netze trainieren, statt den Sensor ans Handgelenk oder in die Hosentasche am Oberschenkel zu verlegen, würde es am falschen Hebel drehen.
:::

*Zum eigenständigen Nachprogrammieren und Experimentieren stehen Ihnen die geprüften PyTorch-Notebooks unter [`07_smartphone_aktivitaet_pytorch.ipynb`](/notebooks/exercises/07_smartphone_aktivitaet_pytorch.ipynb) (Übungs-Notebook mit Lücken) sowie [`07_smartphone_aktivitaet_pytorch_loesung.ipynb`](/notebooks/solutions/07_smartphone_aktivitaet_pytorch_loesung.ipynb) (vollständige Musterlösung, direkt lauffähig lokal und in Google Colab) zur Verfügung.*

---

## Zusammenfassung

*Stufe 2: Praxis-Kompaß & Mythos vs. Realität*

:::slides-only{layout="section" minutes="0.5"}
# 5. Zusammenfassung & Ausblick
## Praxis-Kompaß, Mythen & Ausblick auf Computer Vision
:::

### Praxis-Kompaß & Mythos vs. Realität: Wann lohnt sich ein Neuronales Netz?

Um für eigene Projekte (etwa Ihr Semesterprojekt in **[Anhang D](/anhang-d-projektarbeit/)**) fundiert zwischen den Baum-Ensembles aus **[Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/)** und einem Neuronalen Netz abzuwägen, fassen wir die wichtigsten Entscheidungsregeln sowie fünf hartnäckige Alltags-Mythen zusammen:

| Frage / Kriterium | Baum-Ensemble (Random Forest, XGBoost) | Neuronales Netz / Deep Learning |
|---|---|---|
| **Typische Datenform** | Strukturierte, heterogene Tabellen (Kategorien, Alter, Beträge, fehlende Werte) [@grinsztajn2022tabular] | Rohe Signale, Sensoren, Audio, Bilder (VL&nbsp;08), Text/Sequenzen (VL&nbsp;10) &amp; multimodale Daten |
| **Feature Engineering** | Spalten tragen bereits Fachbedeutung; bei Rohsignalen Hand-Features nötig | **Lernt interne Repräsentationen selbständig** in den verdeckten Schichten |
| **Datensatzgröße &amp; Streaming** | Sehr stark von 200 bis 500.000+&nbsp;Tabellenzeilen [@mcelfresh2023tabzilla] | Skaliert über **Mini-Batches** &amp; **Embeddings** auf Millionen Zeilen und laufende Datenströme |
| **Vorverarbeitung &amp; Tuning** | Kaum Skalierung nötig, wenige robuste Standardparameter | **Skalierung Pflicht**, empfindlicher gegenüber Lernrate $\eta$, Architektur &amp; Dropout |
| **Rechenaufwand &amp; Erklärbarkeit** | Sekunden auf CPU; direkte Baumstruktur / Feature Importance | Höherer Trainingsaufwand (profitiert stark von GPUs); erfordert XAI-Verfahren (**Vorlesung&nbsp;09**) |

:::slides-only{minutes="2.5" subtitle="Entscheidungshilfe für die Praxis"}
### Praxis-Kompaß: Wann Baum-Ensemble (VL 05), wann Neuronales Netz (VL 07)?

| Kriterium | Baum-Ensemble (XGBoost, Random Forest) | Neuronales Netz (PyTorch) |
|---|---|---|
| **Datenstruktur** | Klassische, heterogene Tabellen [@grinsztajn2022tabular; @mcelfresh2023tabzilla] | Rohsignale, Audio, Bilder (VL&nbsp;08), Sprache (VL&nbsp;10), Multimodal |
| **Merkmale** | Einzelspalten sind bereits fachlich aussagekräftig | **Automatische Merkmalsbildung** direkt aus gekoppelten Rohwerten |
| **Skalierung &amp; Streaming** | Komplett im Speicher, extrem stark bis Hunderttausende Zeilen | **Mini-Batch-Training** auf Millionen Zeilen + lernbare Embeddings |
| **Aufwand &amp; Pflege** | Kaum Skalierung nötig, schnell auf CPU | `StandardScaler`, Lernrate $\eta$, Dropout &amp; Early Stopping Pflicht |

> **Empfehlung:** Starten Sie bei klassischen Tabellen immer zuerst mit einer einfachen Baseline und einem Baum-Ensemble; setzen Sie Neuronale Netze ein, sobald Rohsignale, unstrukturierte Daten, Embeddings oder sehr große Datenströme vorliegen.
<!-- notes -->
Diese Tabelle verbindet Teil II und Teil III zu einem stimmigen Werkzeugkasten: Ein guter Data Scientist hat keinen „Hammer für alles“, sondern wählt das Modell passend zur Struktur der Daten.
:::

Ebenso hilfreich ist es, fünf verbreitete **Mythen über Neuronale Netze** klar gegen die technische Realität abzugrenzen:

1. **Mythos 1:** *„Neuronale Netze funktionieren wie das menschliche Gehirn.“* → **Realität:** Nur der Name stammt aus einer historischen Analogie von 1943 [@mcculloch1943neuron]; technisch handelt es sich um Matrizenmultiplikationen, einfache Knickfunktionen (ReLU) und die Kettenregel der Differentialrechnung (Backpropagation).
2. **Mythos 2:** *„Je mehr Schichten, desto besser das Ergebnis.“* → **Realität:** Ohne nicht-lineare Aktivierung bringen 100 Schichten gar nichts (alles kollabiert zu einer Geraden), und auf begrenzten Daten führt ein unnötig großes Netz ohne Regularisierung lediglich zu schnellerem **Overfitting**.
3. **Mythos 3:** *„Deep Learning schlägt klassisches ML auf jedem Datensatz.“* → **Realität:** Auf unregelmäßigen Tabellendaten liegen Gradient Boosting und Random Forests oft vorn und trainieren in einem Bruchteil der Zeit [@grinsztajn2022tabular; @mcelfresh2023tabzilla].
4. **Mythos 4:** *„Bei Deep Learning ist Datenvorverarbeitung überflüssig.“* → **Realität:** Zwar entfällt oft das manuelle Bauen von Frequenz- oder Kantenmerkmalen, doch **Skalierung (`StandardScaler`)**, **saubere Gruppen-/Zeitsplits gegen Data Leakage (VL 06)** und **Datenqualität (VL 02)** bleiben unverzichtbar.
5. **Mythos 5:** *„Ein Trainingsverlust von 0,000 beweist ein perfektes Modell.“* → **Realität:** Ein Trainingsverlust nahe null bei gleichzeitig steigendem Validierungsverlust ist das klassische Warnsignal für **Auswendiglernen** (Abbildung 10, links).

:::slides-only{minutes="2.5" subtitle="Fünf verbreitete Irrtümer entkräftet"}
### Mythos vs. Realität im Deep Learning
- **Mythos 1: „Arbeitet wie ein biologisches Gehirn“** → **Realität:** Rein algebraische Ketten aus $w^\top x + b$, ReLU und Kettenregel (Backpropagation) [@rumelhart1986backprop].
- **Mythos 2: „Mehr Schichten sind automatisch besser“** → **Realität:** Ohne Nicht-Linearität kollabiert alles zu einer Geraden; zu große Netze ohne Dropout neigen sofort zu Overfitting.
- **Mythos 3: „Schlägt klassisches ML überall“** → **Realität:** Auf heterogenen Tabellen bleiben XGBoost &amp; Random Forest oft überlegen und deutlich schneller [@grinsztajn2022tabular; @mcelfresh2023tabzilla].
- **Mythos 4: „Vorverarbeitung wird überflüssig“** → **Realität:** Hand-Features entfallen oft, aber **Skalierung** und **saubere Gruppen-/Zeitsplits gegen Data Leakage (VL 06)** bleiben Pflicht!
- **Mythos 5: „Trainings-Loss 0,00 = perfektes Modell“** → **Realität:** Entscheidend ist allein das Minimum des **Validierungsverlusts** (*Early Stopping*) plus Test auf ungesehenen Daten.

> **Fazit:** Gute verdeckte Schichten komprimieren tausende, möglicherweise verrauschte Rohwerte auf wenige tragfähige Muster; ein Netz ohne Regularisierung speichert dagegen Zufälle und scheitert an neuen Personen.
<!-- notes -->
Jeder dieser fünf Punkte faßt einen Kernabschnitt der heutigen Vorlesung in einem einzigen einprägsamen Kontrastpaar zusammen.
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus: Wie Netze mit hunderten Schichten trainierbar wurden*

Mit ReLU, Dropout, AdamW und PyTorch beherrschen Sie das Fundament moderner Neuronaler Netze. Drei weiterführende Bausteine machten es ab Mitte der 2010er-Jahre möglich, Netze von wenigen Schichten auf **hunderte Schichten** und **Milliarden Parameter** zu skalieren:

1. **Normalisierungsschichten (*Batch Normalization* & *Layer Normalization*):** Selbst wenn wir die Eingangsdaten $X$ zu Beginn sauber mit dem `StandardScaler` normieren, verschieben sich die Verteilungen der Zwischenergebnisse *mitten im Netz* nach jedem Gewichts-Update ständig. **Sergey Ioffe und Christian Szegedy (2015)** führten deshalb **Batch Normalization (`nn.BatchNorm1d`)** ein [@ioffe2015batchnorm], die Zwischenaktivierungen direkt innerhalb des Netzes pro Mini-Batch wieder auf Mittelwert 0 und Varianz 1 zentriert (mit zwei lernbaren Feinreglern für Skalierung und Verschiebung). Das stabilisiert das Training erheblich und erlaubt größere Lernraten; in Sprachmodellen (**[Vorlesung 10](/10-sequenzen-transformer-llm/)**) übernimmt die eng verwandte **Layer Normalization (`nn.LayerNorm`, Ba, Kiros & Hinton 2016)** [@ba2016layernorm] diese Rolle.
2. **Kurzschluß-Verbindungen (*Skip / Residual Connections*):** Stapelt man 50 oder 100 Schichten übereinander, wird es selbst mit ReLU schwer, Signale und Gradienten verlustfrei durch das gesamte Netz zu transportieren. Die direkte Folge: Schwächt sich dieses Fehlersignal auf dem Rückweg ab, erhalten die vorderen Schichten kaum noch sinnvolle Gewichts-Updates, so daß ein herkömmliches Netz ab einer gewissen Tiefe trotz mehr Schichten sogar **schlechter** lernt als ein flacheres Netz. **Rupesh Kumar Srivastava, Klaus Greff und Jürgen Schmidhuber** lösten diese Barriere im **Mai 2015** mit **Highway Networks** [@srivastava2015highway; @schmidhuber2022history]: Über gelernte Durchlaß-Tore (*Gates*, inspiriert von LSTM-Speicherzellen) konnten Informationen erstmals ungehindert über **mehr als 100 Schichten** hinwegfließen. Wenige Monate später (**Dezember 2015 / CVPR 2016**) vereinfachten **Kaiming He et al.** dieses Prinzip zu offenen, ungetakteten Additions-Brücken $y = F(x) + x$ (**Residual Networks / *ResNet*** [@he2016resnet]): Jede Schicht muß dann nur noch die kleine *Änderung (das Residuum)* $F(x)$ zum durchgereichten Eingang $x$ dazulernen – ein Grundprinzip, das heute in fast jedem tiefen Modell und jedem Transformer steckt!
3. **Hardware-Beschleunigung auf GPUs und Ausblick auf Vorlesung 08:** Warum beschleunigen Grafikkarten (*GPUs*, **[Vorlesung 01](/01-einfuehrung-und-uebersicht/)**) gerade Neuronale Netze um Größenordnungen? Weil `nn.Linear(1152, 256)` für einen Mini-Batch aus 64 Beispielen nichts anderes ist als **eine einzige dichte Matrixmultiplikation** $(64 \times 1.152) \cdot (1.152 \times 256)$, deren Tausende Skalarprodukte eine GPU mit tausenden Rechenkernen gleichzeitig in einem Takt erledigt. Für spezielle Daten mit fester räumlicher Nachbarschaft wie hochauflösende Fotos wäre ein vollvernetztes MLP dennoch verschwenderisch und blind gegenüber Verschiebungen – genau dafür lernen Sie in **[Vorlesung 08 (*Computer Vision & Transfer Learning*)](/08-computer-vision-cnn/)** spezialisierte Bildarchitekturen kennen.

:::slides-only{minutes="2.5" subtitle="Über das Vorlesungsniveau hinaus & Vorschau"}
### Ausblick: Was extrem tiefe Netze möglich machte & Vorschau auf VL 08
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Drei Schlüssel für hunderte Schichten</strong>
<ul>
<li><strong>1. Normalisierung im Netz:</strong> <em>BatchNorm</em> (Ioffe &amp; Szegedy 2015 [@ioffe2015batchnorm]) &amp; <em>LayerNorm</em> (Ba et al. 2016 [@ba2016layernorm]) halten Zwischenwerte stabil um 0.</li>
<li><strong>2. Skip / Residual Connections:</strong> <em>Highway Networks</em> (Srivastava, Greff &amp; Schmidhuber, Mai 2015 [@srivastava2015highway]) &amp; <em>ResNet</em> (<em>y = F(x) + x</em>, He et al. 2016 [@he2016resnet]) leiten Gradienten direkt über 100+ Schichten.</li>
<li><strong>3. GPU-Parallelität (VL 01):</strong> Ein ganzer Mini-Batch-Layer ist <em>eine</em> hochparallele Matrixmultiplikation.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Vorschau auf Vorlesung 08 (Computer Vision)</strong>
<ul>
<li><strong>Heute erreicht:</strong> Sie verstehen Neuronen, ReLU, Softmax, Backpropagation, Dropout, AdamW und den PyTorch-Training-Loop.</li>
<li><strong>Offene Grenze bei Fotos:</strong> Ein Smartphone-Foto hat Millionen Pixel mit fester räumlicher Nachbarschaft.</li>
<li><strong>Nächste Woche:</strong> Wie Maschinen Bilder effizient „sehen“ und wie wir vortrainierte Modelle per <strong>Transfer Learning</strong> nutzen!</li>
</ul>
</div>
</div>
</div>

> **Fazit zu Vorlesung 07:** Ein Neuronales Netz lernt komplexe Zusammenhänge durch das Zusammenspiel aus gewichteten Summen, nicht-linearen Aktivierungsfunktionen, Backpropagation und gezielter Regularisierung gegen Overfitting.
<!-- notes -->
Ruhiger Bogen zum Abschluß: Alle Werkzeuge, die Studierende heute in PyTorch kennengelernt haben (`nn.Module`, `DataLoader`, `CrossEntropyLoss`, `AdamW`, `loss.backward()`, `Dropout`, Early Stopping), verwenden wir nächste Woche eins zu eins weiter!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

#### Stufe 1: Verständnisfragen (ohne Code beantwortbar)

1. Jemand aus Ihrem Projektteam baut ein sehr tiefes Netz aus fünf aufeinanderfolgenden `nn.Linear`-Schichten (100 → 64 → 64 → 32 → 16 → 1), vergißt aber sämtliche `nn.ReLU()`-Aufrufe dazwischen. Welche Art von Entscheidungsgrenze kann dieses Netz maximal lernen, und warum?
2. Berechnen Sie die exakte Anzahl lernbarer Parameter (Gewichte plus Biases) eines MLPs für 20 Eingabemerkmale mit einer verdeckten ReLU-Schicht aus 50 Knoten und einer Ausgabeschicht für 4 Zielklassen. Welche Verlustfunktion wählen Sie in PyTorch, und warum steht vor ihr kein `nn.Softmax()` im Modell?
3. Erklären Sie, warum beim Einsatz von `nn.Dropout(p=0.35)` vor der Validierung zwingend `model.eval()` aufgerufen werden muß und weshalb der Validierungsverlust in den ersten Epochen sogar niedriger ausfallen kann als der Trainingsverlust.

#### Stufe 2: Anwendungs- und Interpretationsaufgaben

4. Ein Trainingsdatensatz umfaßt 12.800 Beispiele. Sie trainieren mit `batch_size=64` über 30 Epochen. Wie viele Vorwärts-/Rückwärts-Updates (`optimizer.step()`) führt PyTorch insgesamt aus? Was passiert, wenn Sie in der Schleife `optimizer.zero_grad()` vergessen?
5. Öffnen Sie das interaktive **MLP-Labor** (oder [`notebooks/marimo/07_mlp_spielplatz.py`](/notebooks/marimo/07_mlp_spielplatz.py)), wählen Sie **„3. Zwei verschränkte Spiralen“** und *Tiefes MLP (12 → 8)*. Vergleichen Sie über 200 Epochen die Aktivierungen **Sigmoid** und **ReLU** bei Lernrate 0,020. Warum lernt das Sigmoid-Netz die inneren Spiralwindungen deutlich schlechter?

#### Stufe 3: Vertiefungs-Challenge (PyTorch-Experiment im Smartphone-Notebook)

6. Öffnen Sie [`07_smartphone_aktivitaet_pytorch.ipynb`](/notebooks/exercises/07_smartphone_aktivitaet_pytorch.ipynb): Unser zweischichtiges `ActivityMLP` (1.152 → 256 → 128 → 6, `dropout=0.35`) erreichte auf den 9 neuen Personen **90,9 % Test-Accuracy**. Prüfen Sie zwei gezielte Erweiterungen aus dem Ausblick: (a) Fügen Sie nach jeder `nn.Linear`-Schicht (vor `nn.ReLU()`) eine **`nn.BatchNorm1d`**-Schicht ein, und (b) ersetzen Sie `nn.ReLU()` durch **`nn.GELU()`**. Wie verändern sich bester Validierungsverlust, Trainingsstabilität und die Verwechslungszahl zwischen *Sitzen* und *Stehen*?

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
- **Zu 1:** Das Netz kann **ausschließlich eine einzige lineare Hyperebene (Gerade)** lernen – exakt wie ein einzelnes Neuron! Weil $W_5(W_4(\dots(W_1 x + b_1)\dots)) = W_{\text{gesamt}} x + b_{\text{gesamt}}$ gilt, bricht jede Kette rein linearer Abbildungen ohne nicht-lineare Aktivierung zu einer einzigen linearen Schicht zusammen.
- **Zu 2:** Schicht 1 (20 → 50): $20 \times 50 + 50 = \mathbf{1.050}$ Parameter; Ausgabeschicht (50 → 4): $50 \times 4 + 4 = \mathbf{204}$ Parameter; zusammen **1.254 Parameter** (ReLU selbst hat 0 lernbare Parameter!). In PyTorch wählt man **`nn.CrossEntropyLoss()`**; da diese Funktion `LogSoftmax` intern numerisch stabil berechnet, würde ein vorgeschaltetes `nn.Softmax()` die Normierung doppelt ausführen und die Gradienten verfälschen.
- **Zu 3:** Im Trainingsmodus (`model.train()`) schaltet Dropout in jedem Durchlauf zufällig 35 % der Knoten ab. Bliebe Dropout beim Testen aktiv, wären Vorhersagen zufallsbehaftet und ungenauer; `model.eval()` aktiviert wieder 100 % aller Knoten. Genau deshalb ist das vollständige Netz bei der Validierung in frühen Epochen oft schon treffsicherer als das künstlich gedrosselte Netz während des Trainings.
- **Zu 4:** Pro Epoche gibt es $12.800 / 64 = \mathbf{200}$ Mini-Batches (also 200 Gewichts-Updates); über 30 Epochen führt PyTorch insgesamt $200 \times 30 = \mathbf{6.000}$ Gewichts-Updates aus. Ohne `optimizer.zero_grad()` addiert PyTorch die neuen Gradienten auf die sämtlicher vorherigen Batches auf, so daß die Updates rasch unkontrolliert überschießen.
- **Zu 5:** Sigmoid hat eine maximale Ableitung von 0,25 (und an den Rändern nahe 0). Über zwei verdeckte Schichten hinweg kommt an der ersten Schicht nur ein stark abgeschwächtes Fehlersignal an (*Vanishing Gradients*), während ReLU für alle aktiven Knoten ($z > 0$) die volle Steigung 1 durchreicht und die engen Krümmungen der Spirale viel rascher trennt.
- **Zu 6:** Mit `nn.BatchNorm1d` und `nn.GELU()` verläuft der Validierungsverlust noch ruhiger und die Test-Accuracy auf den 9 unbekannten Personen steigt typischerweise um weitere 0,5 bis 1,2 Prozentpunkte an; die physikalische Grundverwechslung *Sitzen ↔ Stehen* bleibt jedoch die Hauptfehlerquelle, weil am Hüftgurt der Kniewinkel fehlt (vollständiger Code in [`07_smartphone_aktivitaet_pytorch_loesung.ipynb`](/notebooks/solutions/07_smartphone_aktivitaet_pytorch_loesung.ipynb)).
:::

---

## Literatur und weitere Links

*Stufe 2/3: Primärquellen, Open-Access-Lehrbücher & interaktive Ressourcen*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **S. J. D. Prince (2023), *Understanding Deep Learning* (MIT Press) [@prince2023udl]:** Herausragend illustriertes, modernes Lehrbuch, das vom Autor offiziell als **kostenloses PDF samt interaktiven Python-Notebooks** bereitgestellt wird und den Bogen von flachen Netzen und Backpropagation bis zu Transformern besonders anschaulich spannt.
- **A. Zhang, Z. C. Lipton, M. Li & A. J. Smola (2023), *Dive into Deep Learning* (Cambridge University Press) [@zhang2023d2l] & S. Raschka, Y. Liu, V. Mirjalili (2022), *Machine Learning with PyTorch and Scikit-Learn* [@raschka2022pytorch]:** Zwei erstklassige Praxiswerke für sauberen PyTorch-Code (*Dive into Deep Learning* ist auf [d2l.ai](https://d2l.ai/) komplett frei mit ausführbaren Notebooks verfügbar).
- **I. Goodfellow, Y. Bengio & A. Courville (2016), *Deep Learning* (MIT Press) [@goodfellow2016deeplearning]:** Das klassische mathematische Referenzwerk zu Feedforward-Netzen, Optimierung und Regularisierung (auf [deeplearningbook.org](https://www.deeplearningbook.org/) frei im Browser lesbar).
- **D. E. Rumelhart, G. E. Hinton & R. J. Williams (1986), *Learning representations by back-propagating errors* [@rumelhart1986backprop] & J. Schmidhuber (2022), *Annotated History of Modern AI and Deep Learning* [@schmidhuber2022history]:** Der historische vierseitige *Nature*-Artikel zum Repräsentationslernen zusammen mit Schmidhubers quellenkritischer Chronologie der tatsächlichen Erstentdeckungen (Ivakhnenko 1965, Fukushima 1969, Linnainmaa 1970, Werbos 1974, Hanson 1990, Highway Networks 2015).

### Weitere geprüfte Links

- **TensorFlow Playground (Daniel Smilkov & Shan Carter): Visueller Browser-Sandkasten für Schichten, Knoten und Aktivierungsfunktionen:** [https://playground.tensorflow.org/](https://playground.tensorflow.org/)
- **3Blue1Brown (Grant Sanderson): *But what is a neural network?* & *What is backpropagation really doing?* (visuelle Video-Einführung):** [https://www.3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks)
- **Simon J. D. Prince: *Understanding Deep Learning* (freies Buch-PDF & interaktive Colab-Notebooks):** [https://udlbook.github.io/udlbook/](https://udlbook.github.io/udlbook/)
- **Offizielle PyTorch-Einsteiger-Tutorials (*Learn the Basics*):** [https://pytorch.org/tutorials/beginner/basics/intro.html](https://pytorch.org/tutorials/beginner/basics/intro.html)
- **Originaldatensatz der Case Study (*UCI Human Activity Recognition Using Smartphones*, Anguita et al. 2013, CC BY 4.0):** [https://doi.org/10.24432/C54S4K](https://doi.org/10.24432/C54S4K)
