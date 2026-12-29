---
id: "10"
order: 10
act: 4
title: "Sequentielle Daten, Transformer & wie LLMs entstehen"
subtitle: "Von der Zeichenkette zum nächsten Token: Architektur, Training und Grenzen moderner Sprachmodelle"
leitfrage: "Wie verarbeiten Maschinen Sprache und andere Sequenzen, warum hat sich der Transformer durchgesetzt, und wie entsteht daraus ein modernes Sprachmodell (LLM)?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Betrachten Sie zwei kurze deutsche Sätze, die aus exakt denselben fünf Wörtern bestehen: **„Der Hund beißt den Mann“** und **„Der Mann beißt den Hund“**. Jeder Mensch erkennt augenblicklich, daß allein die **Reihenfolge** der Wörter die gesamte Bedeutung ins Gegenteil verkehrt. Und betrachten Sie ein zweites Paar: **„Die Bank am Fluß war morsch“** gegenüber **„Die Bank lehnte den Kredit ab“**. Das Wort *Bank* ist Zeichen für Zeichen identisch; erst der umgebende **Kontext** entscheidet, ob eine hölzerne Sitzgelegenheit oder ein Finanzinstitut gemeint ist.

Mit diesem zehnten Kapitel eröffnen wir **Teil IV (*GenAI, Agenten & Praxis*)**. In **Teil II ([Vorlesung 04](/04-ueberwachtes-lernen-regression/) bis [06](/06-modell-evaluation/))** haben wir tabellarische Datensätze verarbeitet, in denen jede Zeile unabhängig für sich stand. In **Teil III ([Vorlesung 07](/07-neuronale-netze/) bis [09](/09-explainable-ai-fairness/))** haben wir neuronale Netze und Faltungsnetze (CNNs) für feste Sensorfenster und zweidimensionale Bilder kennengelernt und in **[Vorlesung 08](/08-computer-vision-cnn/)** sowie **[Vorlesung 09](/09-explainable-ai-fairness/)** bereits anhand von `ViT-Tiny` einen ersten visuellen Blick auf **Multi-Head Self-Attention** in Bildmodellen geworfen [@dosovitskiy2021vit; @vaswani2017attention]. Ein gewaltiger Teil realer Daten besteht jedoch aus **sequentiellen Daten (*Sequential Data*)**, also geordneten Folgen von Elementen mit Zeit- oder Positionsindex $t = 1, 2, \dots, n$, bei denen frühere Elemente den aktuellen und künftigen Verlauf prägen:
- **Geschriebene und gesprochene Sprache:** Texte, Gespräche, Programmcode und wissenschaftliche Publikationen.
- **Zeitreihen (*Time Series*):** Stromverbrauch, Sensorverläufe, EKG-Herzschlagkurven, Wetterdaten und Finanzkurse *(für klassische Zeitreihen-Prognosen und zeitliche Validierung siehe den eigenständigen Referenz-**[Anhang C](/anhang-c-zeitreihen/)**).*
- **Audio und Video:** Luftdruck-Schwingungen über die Zeit sowie Bildfolgen (Frames pro Sekunde).

Die Leitidee dieser Vorlesung schließt unmittelbar an die **Kernthese unseres gesamten Kurses** an: **Machine Learning komprimiert Muster aus Daten so, daß sie auf unbekannte Fälle generalisieren** [@schmidhuber2009compression; @deletang2024compression]. Moderne große Sprachmodelle (**Large Language Models, LLMs**) sind weder künstliche Gehirne noch klassische Nachschlage-Datenbanken. Sie sind vielmehr hochspezialisierte Vorhersagemaschinen für das nächste Wortstück (**Token**), die Grammatik, Kontextbezüge und Weltwissen so wirksam komprimieren, daß aus reinem Weiterschreiben nützliche Antworten, Übersetzungen und Analysen entstehen.

Um diese Vorlesung ohne Begriffsverwirrung verfolgen zu können, klären wir vier Grundbegriffe direkt vorab:
- **Token:** Eine wiederkehrende Zeichenfolge (ein ganzes Wort, eine Silbe, ein Satzzeichen oder eine einzelne Ziffer), die das Sprachmodell als kleinste Recheneinheit verarbeitet [@sennrich2016bpe].
- **Kontextfenster (*Context Window*):** Die maximale Anzahl an Tokens (z. B. 32.768 bis über 1.000.000), die das Modell gleichzeitig einlesen und miteinander in Beziehung setzen kann.
- **Basismodell (*Foundation Model*):** Ein auf riesigen, allgemeinen Datenmengen vortrainiertes Modell, das anschließend für vielfältige Aufgaben angepaßt werden kann.
- **LLM vs. SLM (*Large* vs. *Small Language Model*):** Große Cloud-Modelle mit dutzenden bis hunderten Milliarden Parametern gegenüber kompakten Sprachmodellen (wie dem heute untersuchten **`Qwen3-0.6B`** mit rund 596 Millionen Parametern [@yang2025qwen3]), die lokal auf einem Laptop oder Smartphone laufen.

:::slides-only{minutes="2.5" subtitle="Warum Reihenfolge und Kontext bei Sprache alles verändern"}
### Sequentielle Daten: Wenn Reihenfolge und Kontext entscheiden
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Warum statische Modelle (VL 04–08) hier nicht reichen</strong>
<ul>
<li><strong>Reihenfolge zählt:</strong> „Der Hund beißt den Mann“ ≠ „Der Mann beißt den Hund“ (identische Wörter, gegenteilige Bedeutung).</li>
<li><strong>Fernkontext zählt:</strong> „Die <em>Bank</em> am Fluß“ vs. „Die <em>Bank</em> lehnte den Kredit ab“: Erst andere Satzteile klären die Bedeutung.</li>
<li><strong>Vier Sequenztypen:</strong> Texte, gesprochene Sprache, Video (Bildfolgen) und Zeitreihen <em>(Prognosen in Anhang C)</em>.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Vier Grundbegriffe für heute</strong>
<ul>
<li><strong>Token:</strong> Kleinste Texteinheit (Wort, Silbe, Ziffer oder Zeichen), die das Modell in eine Zahl übersetzt.</li>
<li><strong>Kontextfenster:</strong> Maximale Token-Anzahl, die das Modell gleichzeitig im Blick behält.</li>
<li><strong>Foundation Model:</strong> Breit vortrainiertes Basismodell als Fundament für viele Aufgaben.</li>
<li><strong>LLM vs. SLM:</strong> <em>Large</em> vs. <em>Small Language Model</em>: große Rechenzentrums-Modelle vs. kompakte Lokal-Modelle (heute: <code>Qwen3-0.6B</code> [@yang2025qwen3]).</li>
</ul>
</div>
</div>
</div>

> **Roter Faden heute:** Wir verfolgen einen Satz Schritt für Schritt durch den **Transformer** bis zum nächsten Token und werfen einen **Blick ins Innere** eines echten, modernen Sprachmodells (**`Qwen3-0.6B`**).
<!-- notes -->
Starten Sie direkt mit dem Kontrast „Der Hund beißt den Mann“ vs. „Der Mann beißt den Hund“ sowie dem doppeldeutigen Wort „Bank“. Betonen Sie den Übergang von Teil III (statische Tabellen/Bilder) zu Teil IV (Sequenzen und Generative AI). Zeitreihen-Prognosen verweisen wir sauber auf Anhang C.
:::

Nach diesem zehnten Kapitel können Sie:
1. Erklären, was **sequentielle Daten** von statischen Tabellen unterscheidet, warum frühere **RNNs/LSTMs** am seriellen Trainings-Engpaß scheiterten und welchen nüchternen **Kompromiß** der Transformer zwischen **parallelem Training** und **quadratischer Inferenz $\mathcal{O}(n^2)$** eingeht.
2. Den kompletten Weg einer Texteingabe durch einen **Decoder-Only-Transformer** nachvollziehen: **BPE-Tokenisierung** [@gage1994bpe; @sennrich2016bpe], **Embeddings**, **Positionskodierung (RoPE)** [@su2024rope], **kausal maskierte Multi-Head / Grouped-Query Attention (GQA)** [@vaswani2017attention; @ainslie2023gqa], **Pre-RMSNorm** [@zhang2019rmsnorm] und **SwiGLU-Feed-Forward** [@shazeer2020glu].
3. Den historischen **Ur-Transformer** nach **Vaswani et al. (2017)** [@vaswani2017attention] von den drei modernen Familien (**Encoder-Only**, **Encoder-Decoder**, **Decoder-Only**) abgrenzen und benennen, wie sich die echte Architektur von **`Qwen3-0.6B`** (2025) [@yang2025qwen3] von 2017 und von Frontier-Modellen unterscheidet.
4. Die drei Entstehungsphasen eines modernen Sprachmodells (**Pre-Training**, **Supervised Fine-Tuning**, **Alignment / Reasoning-RL**) sowie die **autoregressive Inferenz** mit **Greedy Decoding ($T = 0$)**, **Temperatur $T$**, **Top-$k$**, **Top-$p$-Sampling** [@holtzman2020nucleus] und **KV-Cache** erklären.
5. Anhand echter Messungen auf **`Qwen3-0.6B-Base`** und **`Qwen3-0.6B`** beurteilen, wie **Tokenizer-Bias**, **Self-Attention**, **Memorierung vs. Offenheit** und **Kapazitätsgrenzen** zusammenwirken und warum daraus prinzipbedingt **Halluzinationen** entstehen (Brücke zu **Vorlesung 11**).

---

## Kurze Einführung: Sequenzen, Next-Token Prediction und der RNN-Engpaß

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# 1. Sequenzen: Warum frühere Netze an Grenzen stießen
## Was ein Sprachmodell tut, und warum sich der Transformer durchsetzte
:::

### Was ein Sprachmodell lernt (und was es nicht ist)

Natürliche Sprache stellt Computer vor weit größere Hürden als eine wohlgeordnete CSV-Tabelle. Sprachen unterscheiden sich drastisch in ihrer **Grammatik und Morphologie** (Fälle, Konjugationen und zusammengesetzte Wörter im Deutschen wie *Donaudampfschifffahrtsgesellschaft* gegenüber dem kaum flektierten Englischen), in ihrer **Satzstellung** (im deutschen Nebensatz steht das entscheidende Verb oft erst ganz am Ende) und in ihrer **Schrift** (lateinische Buchstaben mit Leerzeichen gegenüber chinesischen Schriftzeichen ohne Wortabstände oder linksläufigen Schriften). Jahrelang versuchten Forschende, Sprache durch handgeschriebene Grammatikregeln und Wörterbücher zu bändigen; bei Ironie, Fachjargon, Mehrdeutigkeit und neuen Begriffen brachen solche Regelsysteme regelmäßig zusammen.

Moderne Sprachmodelle drehen diesen Ansatz radikal um. Sie erhalten eine verblüffend einfache mathematische Aufgabe: **Vorhersage des nächsten Tokens (*Next-Token Prediction*)**. Gegeben eine bisherige Folge von Tokens $(x_1, x_2, \dots, x_t)$, berechnet das Modell eine **Wahrscheinlichkeitsverteilung über das gesamte Vokabular** $V$ für das nächste Token $x_{t+1}$:

$$
P(x_{t+1} \mid x_1, x_2, \dots, x_t)
$$

Trainiert wird diese Vorhersage mit genau demselben **Kreuzentropie-Verlust (*Cross-Entropy Loss*)**, den Sie bereits in **Vorlesung 05 und 07** für die Mehrklassen-Klassifikation kennengelernt haben, nur daß hier nicht zwischen 2 oder 6 Klassen gewählt wird, sondern in jedem einzelnen Schritt zwischen z. B. 151.936 möglichen nächsten Tokens! Der tiefere Grund, warum diese scheinbar einfache Aufgabe erstaunlich weit trägt, stammt aus der Informationstheorie nach **Claude Shannon (1948)** [@shannon1948entropy] und wurde 2024 von **Delétang et al.** ausdrücklich für LLMs gezeigt [@deletang2024compression]: **Möglichst genaue Vorhersage des nächsten Zeichens bzw. Tokens ist mathematisch gleichbedeutend mit verlustfreier Datenkompression.** Um zuverlässig vorherzusagen, welches Wort nach *„Die Bank lehnte den …“* oder nach einer halben Seite Programmcode folgt, muß das Netz grammatische Strukturen, logische Zusammenhänge und Muster aus Milliarden Texten in seinen Gewichten komprimieren.

Ebenso wichtig ist die klare **Abgrenzung, was ein LLM nicht ist**:
- Es ist **keine geprüfte Fakten-Datenbank**, die nachschlägt, ob ein historisches Datum oder ein Literaturzitat wahr ist. Es berechnet stets die statistisch wahrscheinlichste Fortsetzung.
- Es besitzt im reinen Basismodell **kein eingebautes Wahrheits- oder Symbolverständnis**. Wenn ein Modell (insbesondere ein kleines) ein Faktum oder ein Gedicht nicht fest genug in seinen Gewichten komprimiert hat, füllt es die Lücke sprachlich makellos, aber inhaltlich erfunden. Genau dort liegt die mechanische Wurzel von **Halluzinationen**, deren Praxis-Gegenmaßnahmen (**Prompting & RAG**) wir in **Vorlesung 11** vertiefen.

:::slides-only{minutes="3" subtitle="Kreuzentropie als Kompression und klare Abgrenzung"}
### Was ein Sprachmodell tut (und was nicht)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Die eine Grundaufgabe: Next-Token Prediction</strong>
<ul>
<li>Eingabe: bisherige Folge von Tokens (<em>x</em><sub>1</sub>, …, <em>x</em><sub><em>t</em></sub>).</li>
<li>Ausgabe: Wahrscheinlichkeiten über alle <em>V</em> Vokabular-Einträge für das nächste Token <em>x</em><sub><em>t</em>+1</sub> (Mehrklassen-Klassifikation aus VL 07, nur mit <em>V</em> &approx; 150.000!).</li>
<li><strong>Kernthese Kompression [@shannon1948entropy; @deletang2024compression]:</strong> Wer das nächste Token über Billionen Texte präzise vorhersagt, muß Grammatik, Kontext und Fachmuster in Gewichten komprimieren.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Was ein Sprachmodell <em>nicht</em> ist</strong>
<ul>
<li><strong>Keine Fakten-Datenbank:</strong> Es schlägt keine geprüfte Tabelle nach, sondern schätzt bedingte Wahrscheinlichkeiten.</li>
<li><strong>Kein digitales Gehirn:</strong> Es rechnet ausschließlich mit Vektoren, Matrizen und Softmax-Wahrscheinlichkeiten.</li>
<li><strong>Konsequenz:</strong> Fehlt das Wissen in den Gewichten, entsteht eine sprachlich flüssige, aber inhaltlich falsche Fortsetzung (<strong>Halluzination → VL 11</strong>).</li>
</ul>
</div>
</div>
</div>

> **Kernaussage:** Ein LLM ist eine extrem leistungsfähige **Wahrscheinlichkeitsmaschine für Textfortsetzungen**; seine Stärken *und* seine Schwächen (z. B. Halluzinationen) stammen aus exakt demselben Prinzip.
<!-- notes -->
Machen Sie hier die Verbindung zu VL 05 und VL 07 ganz greifbar: Softmax + Cross-Entropy kennen die Studierenden bereits! Der einzige Unterschied ist die Klassenanzahl: Statt 6 Aktivitäten wie in VL 07 wählt das Netz aus 151.936 möglichen nächsten Wortbausteinen.
:::

### Warum der Transformer sich durchsetzte: Training parallel, Inferenz aber weiterhin $\mathcal{O}(n^2)$

Bevor sich der **Transformer** ab 2017 durchsetzte, wurden Texte und Zeitreihen über zwei Jahrzehnte hinweg mit **Rekurrenten Neuronalen Netzen (RNNs)** [@amari1972rnn; @elman1990rnn] und deren bedeutendster Weiterentwicklung, dem **Long Short-Term Memory (LSTM)** von **Sepp Hochreiter und Jürgen Schmidhuber (1997)** an der TU München [@hochreiter1997lstm] samt dem **Forget Gate** von **Gers, Schmidhuber und Cummins (2000)** [@gers2000forget], verarbeitet. Ein RNN oder LSTM liest eine Sequenz wie durch ein Schlüsselloch: Wort $x_1$ aktualisiert einen internen Gedächtnisvektor $h_1$, Wort $x_2$ kombiniert sich mit $h_1$ zu $h_2$, und so weiter Schritt für Schritt bis zum Satzende $h_n$ (Abbildung 1, links).

Dieses serielle Prinzip stieß bei einfachen RNNs zunächst auf das berüchtigte Problem der **verschwindenden Gradienten (*Vanishing Gradients*)**, das **Sepp Hochreiter (1991)** in seiner Diplomarbeit erstmals mathematisch analysiert hatte [@hochreiter1991untersuchungen]. Der Grund ist elementare Arithmetik der **Kettenregel (Vorlesung 07)**: Beim Training leitet **Backpropagation durch die Zeit** das Fehlersignal Schritt für Schritt rückwärts durch die Kette und multipliziert dabei an jeder Wortposition mit einem Gewichtsfaktor kleiner als 1 (z. B. $0{,}5^{30} \approx 10^{-9}$). Dadurch schrumpft der Gradient über längere Sätze exponentiell gegen Null: Frühe Gewichte erhalten praktisch kein Update mehr, und das **Gradientenverfahren (*Gradient Descent*)** kann keine weiten Zusammenhänge lernen. Das **LSTM** umging diese endlose Multiplikation durch eine **additive Speicher-Autobahn (*Cell State* $C_t$)**, auf der steuerbare Tore (*Gates*) Informationen gezielt addieren oder löschen: Weil beim Ableiten einer Summe der Faktor 1 bleibt, fließen Gradienten stabil über hunderte Schritte zurück *(den vollständigen Schaltplan der LSTM-Zelle mit Cell-State-Autobahn finden Sie in Abbildung 2 in der aufklappbaren Vertiefung direkt unter diesem Abschnitt)*.

*(Kurze Lese-Hilfe zur **Landau-Notation** für Rechen- und Speicheraufwand bei Sequenzlänge $n$, vgl. **[Anhang B](/anhang-b-mathematik/)**: **$\mathcal{O}(1)$** bedeutet **konstanten** Aufwand unabhängig von der Textlänge, **$\mathcal{O}(n)$** bedeutet **linearen** Aufwand (doppelter Text kostet doppelt so viel), und **$\mathcal{O}(n^2)$** bedeutet **quadratischen** Aufwand: doppelter Text kostet **viermal** so viel, weil jedes der $n$ Tokens mit allen $n$ Tokens verglichen wird.)*

Trotz stabilem Gedächtnis stieß das serielle LSTM-Prinzip für gigantische Textmengen im Internet-Maßstab auf **zwei harte Wände**:
1. **Keine Parallelisierung im Training:** Weil Schritt $t$ zwingend auf das fertige Ergebnis von Schritt $t-1$ warten muß, lassen sich lange Sätze nicht gleichzeitig über tausende Rechenkerne moderner GPUs verteilen. Die sequentielle Tiefe beim Training wächst linear mit der Textlänge ($\mathcal{O}(n)$ serielle Schritte).
2. **Informations-Flaschenhals:** Der gesamte bisherige Absatz mußte in einen einzigen Zustandsvektor fester Größe gepreßt werden; feine Details vom Textanfang verblaßten über weite Abstände.

Der **Transformer** [@vaswani2017attention] (aufbauend auf frühen **Fast-Weight-Ideen** linearer Selbstaufmerksamkeit von **Jürgen Schmidhuber, 1992** [@schmidhuber1992fastweights] und der additiven **Attention** in der maschinellen Übersetzung von **Bahdanau, Cho und Bengio, 2015** [@bahdanau2015attention]) brach diese Trainings-Wand auf: Durch **Self-Attention** greift jedes Token in **einem einzigen parallelen Rechenschritt** (Tiefe $\mathcal{O}(1)$) direkt auf alle vorherigen Tokens zu (Abbildung 1, rechts). Genau diese **GPU-Parallelisierbarkeit beim Training** machte es erst wirtschaftlich möglich, Modelle auf Billionen von Tokens zu skalieren.

Gleichzeitig verdient dieser Fortschritt eine **nüchterne technische Einordnung**, die in vielen vereinfachten Darstellungen unterschlagen wird: **Der Geschwindigkeitsvorteil des Transformers gilt beim Training, nicht automatisch bei der Inferenz!** Wenn ein fertiges LLM im Chat eine Antwort erzeugt, muß auch ein Transformer **Token für Token nacheinander** generieren. Da jedes neue Token $t$ wieder auf alle $t-1$ vorherigen Tokens blickt, wächst der gesamte Rechenaufwand für eine Sequenz der Länge $n$ **quadratisch mit $\mathcal{O}(n^2)$** (und der Zwischenspeicher wächst linear mit $\mathcal{O}(n)$). Ein klassisches RNN oder LSTM braucht bei der Inferenz dagegen nur **konstanten Gesamtspeicher $\mathcal{O}(1)$** (unabhängig von der Textlänge) sowie konstanten Rechenaufwand je Token und damit insgesamt **$\mathcal{O}(n)$ lineare Laufzeit**! Genau dieser ungelöste Zielkonflikt ist der Grund, weshalb die aktuelle Forschung mit **Mamba** [@gu2024mamba] und **xLSTM** [@beck2024xlstm] (Abschnitt 5) das Beste aus beiden Welten zu vereinen sucht.

![Schematischer Vergleich zwischen sequentiellen RNN/LSTM-Ketten mit seriellem Trainings-Flaschenhals links und paralleler Transformer-Self-Attention rechts samt nüchterner Gegenüberstellung von Training und Inferenz-Komplexität](/diagrams/10-sequentiell-vs-parallel.drawio.svg)

*Abbildung 1: Sequentielle RNN/LSTM-Ketten (links) gegenüber paralleler Transformer-Self-Attention (rechts) samt Gegenüberstellung von Trainings- und Inferenz-Komplexität [@hochreiter1997lstm; @vaswani2017attention].*

:::slides-only{minutes="3.5" subtitle="Trade-off zwischen parallelem, schnellerem Training und quadratischer Inferenz"}
### Vom Wort-für-Wort-Engpaß zur parallelen Aufmerksamkeit
<div class="ml-diagram-lg">
  <img src="/diagrams/10-sequentiell-vs-parallel.drawio.svg" alt="Vergleich RNN/LSTM seriell gegen Transformer parallel" />
</div>

> **Kern-Trade-off:** Der Transformer gewinnt beim **parallelen GPU-Training** und bei **direkten Fernbezügen**, zahlt aber bei der **Inferenz** mit $\mathcal{O}(n^2)$ Aufwand, während RNN/LSTM dort in $\mathcal{O}(n)$ liefen.
<!-- notes -->
Betonen Sie genau diesen häufig übersehenen Punkt: Der Transformer ist nicht in jeder Dimension „schneller“. Sein historischer Sieg lag darin, daß er sich beim Training auf gigantischen Textmengen parallel auf GPU-Cluster aufteilen ließ und weite Bezüge ohne Zwischenstufen überbrückte. Bei der Inferenz langer Dokumente ist das quadratische O(n²) dagegen ein echter Bremsklotz!
:::

:::vertiefung{title="Historischer Exkurs: RNNs, LSTM-Gates (Hochreiter & Schmidhuber 1997; Gers et al. 2000) und klassisches NLP"}
Wer die Entwicklung vor dem Transformer im Detail nachvollziehen möchte, findet hier die beiden wichtigsten Vorläufer kompakt zusammengefaßt:

**1. Wie ein LSTM das Vergessen kontrolliert (Dialog „Anna & Hans“, Abbildung 2):**
Einfache RNNs nach **Elman (1990)** [@elman1990rnn] multiplizierten denselben Gewichtsterm in jedem Zeitschritt erneut, so daß Gradienten über lange Sätze exponentiell gegen Null schrumpften (*Vanishing Gradients*, analysiert von **Hochreiter, 1991** [@hochreiter1991untersuchungen]). **Hochreiter und Schmidhuber (1997)** [@hochreiter1997lstm] lösten dieses Problem mit dem **LSTM** über eine additive Speicher-Autobahn (**Cell State** $C_t$); **Gers, Schmidhuber und Cummins (2000)** [@gers2000forget] ergänzten das zentrale **Forget Gate**, damit der Speicher bei Themenwechseln gezielt geleert werden kann. Beachten Sie im Schaltplan (Abbildung 2) die klare Trennung der beiden Zustände: Nur der Zellzustand $C_{t-1} \rightarrow C_t$ läuft als additive Autobahn waagerecht durch; der frühere Ausgang $h_{t-1}$ speist gemeinsam mit $x_t$ die vier gelernten Schichten (`σ`, `σ`, `tanh`, `σ`), und der neu berechnete Zustand $h_t = o_t \odot \tanh(C_t)$ verzweigt sich am Ausgang doppelt: einmal nach oben als Ausgabe zum Zeitschritt $t$ und einmal nach rechts in die nächste Zelle $t+1$:

![Schematischer Aufbau einer LSTM-Zelle nach Colah mit Cell-State-Autobahn, Forget Gate, Input Gate, Output Gate und zweifachem Ausgang h_t nach oben und rechts am Dialog-Beispiel Anna (Berlin) und Hans (München)](/diagrams/10-lstm-zelle-anna-hans.drawio.svg)

*Abbildung 2: Schematischer Aufbau einer LSTM-Zelle mit Cell-State-Autobahn, drei steuerbaren Gates und zweifachem Ausgang $h_t$ (Ausgabe Schritt $t$ nach oben und Weitergabe an Schritt $t+1$ nach rechts) am Dialog-Beispiel Anna und Hans [@hochreiter1997lstm; @gers2000forget].*

Im Dialog *„Anna: Ich wohne in Berlin. → Hans: Ich wohne in München. → Anna: Wie viele Menschen leben dort?“* setzt das **Forget Gate** ($f_t \approx 0$) den veralteten Ortswert „Berlin“ beim Sprecherwechsel zurück, das **Input Gate** ($i_t \approx 1$) addiert „München“ in den Zellzustand $C_t$, und das **Output Gate** ($o_t$) gibt die aktuelle Ortsinformation für das Pronomen *„dort“* frei. Wegen der additiven Fortschreibung $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ bleiben Gradienten über hunderte Schritte stabil. Für kompakte Zeitreihen und energiearme Sensor-/Audio-Chips auf Endgeräten kommen LSTMs deshalb punktuell noch heute zum Einsatz.

**2. Klassisches NLP vor tiefen Sprachmodellen:**
Vor neuronalen Embeddings zerlegten klassische Text-Pipelines (etwa in `NLTK`, dem *Natural Language Toolkit*, einer Python-Bibliothek für regel- und wörterbuchbasierte Sprachverarbeitung [@bird2009nltk]) Sätze manuell durch **Satzzerlegung (*Sentence Breaking*)**, **Stemming** (radikales Abschneiden von Wortendungen: *playing, played → play*), **Lemmatisierung (*Lemmatization*)** (Rückführung per Wörterbuch auf die Grundform), **Stoppwörter-Entfernung** (Streichen von *der, die, nicht, und*) und **TF-IDF**-Häufigkeitstabellen. Diese Techniken liefern für klassische Suchmaschinen oder einfache Dokument-Klassifikation noch heute brauchbare Baselines, werfen jedoch genau jene kleinen Wörter (*„nicht“*, *„aber“*, Pronomen) weg, die bei Sprachverständnis und Textgenerierung über die gesamte Bedeutung entscheiden.
:::

### Vier Meilensteine bis zum modernen Sprachmodell (historischer Überblick)

Die Geschichte heutiger LLMs ist kein plötzlicher Zufall aus dem Jahr 2022, sondern baut über mehr als fünf Jahrzehnte aufeinander auf. Die folgende Übersicht bündelt die vier entscheidenden Entwicklungsschritte inklusive der wissenschaftshistorischen Prioritäten:

| Epoche | Meilenstein & Primärquellen | Was wurde erstmals gelöst? |
|---|---|---|
| **1972–2000** | **Amari (1972)** [@amari1972rnn], **Elman (1990)** [@elman1990rnn], **Hochreiter (1991)** [@hochreiter1991untersuchungen], **LSTM** (**Hochreiter & Schmidhuber, 1997** [@hochreiter1997lstm]; Forget Gate **Gers et al., 2000** [@gers2000forget]) | Erstes stabiles Gedächtnis über längere Sequenzen ohne Gradienten-Zerfall; bleibt im Training jedoch seriell. |
| **1992–2015** | **Fast-Weight Memories** (**Schmidhuber, 1992** [@schmidhuber1992fastweights]) und **Additive Attention** (**Bahdanau, Cho & Bengio, 2015** [@bahdanau2015attention]) | Dynamische, eingabeabhängige Gewichtung früherer Sequenzstellen (Vorläufer und Durchbruch des Attention-Prinzips in der Übersetzung). |
| **2017–2019** | **Transformer** (**Vaswani et al., 2017** [@vaswani2017attention]), **GPT-1/2** (**Radford et al., 2018/2019** [@radford2018gpt1; @radford2019gpt2]), **BERT** (**Devlin et al., 2019** [@devlin2019bert]) | Verzicht auf Rekurrenz: rein parallele **Multi-Head Self-Attention** im Training; Beweis universellen Vortrainings (*Pre-Training*). |
| **2020–2026** | **GPT-3** [@brown2020gpt3], **Chinchilla** [@hoffmann2022chinchilla], **InstructGPT / RLHF** [@ouyang2022instructgpt], **LLaMA / Llama 2** [@touvron2023llama; @touvron2023llama2], **DeepSeek-R1** [@guo2025deepseekr1], **Qwen3** [@yang2025qwen3] | Skalierung auf hunderte Milliarden Parameter, Open-Weight-Ökosystem, Dialog-Alignment (SFT/RLHF) und modernes **Reasoning-RL**. |

*(Historische Präzisierung zu den frühen GPT-Modellen aus den Primärpapern: **GPT-1 (2018)** besaß 117 Mio. Parameter und ein Kontextfenster von 512 Tokens auf BooksCorpus [@radford2018gpt1]; **GPT-2 (2019)** 1,5 Mrd. Parameter und 1.024 Tokens auf WebText [@radford2019gpt2]; **GPT-3 (2020)** 175 Mrd. Parameter und 2.048 Tokens [@brown2020gpt3]. Heutige offene Modelle erreichen bereits bei 0,6 Mrd. Parametern wie `Qwen3-0.6B` native 32.768 Tokens Kontextlänge [@yang2025qwen3].)*

:::slides-only{minutes="2.5" subtitle="Fünf Jahrzehnte Forschung statt plötzlichem Hype"}
### Vier Meilensteine bis zum modernen Sprachmodell
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Sequenz-Gedächtnis (1972–2000)</strong>
<ul>
<li>RNNs (Amari 1972; Elman 1990) [@amari1972rnn; @elman1990rnn] &amp; Vanishing-Gradient-Analyse (Hochreiter 1991) [@hochreiter1991untersuchungen].</li>
<li><strong>LSTM</strong> (Hochreiter &amp; Schmidhuber 1997; Forget Gate Gers et al. 2000) [@hochreiter1997lstm; @gers2000forget]: stabiles Gedächtnis, aber serielles Training.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Dynamische Aufmerksamkeit (1992–2015)</strong>
<ul>
<li><strong>Fast Weights</strong> (Schmidhuber 1992) [@schmidhuber1992fastweights]: mathematischer Vorläufer linearer Self-Attention.</li>
<li><strong>Attention</strong> (Bahdanau et al. 2015) [@bahdanau2015attention]: gezieltes Gewichten relevanter Eingabewörter beim Übersetzen.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>3. Der Transformer (2017–2019)</strong>
<ul>
<li><strong>„Attention Is All You Need“</strong> (Vaswani et al. 2017) [@vaswani2017attention]: reine Self-Attention ohne Rekurrenz, massiv GPU-parallelisierbar.</li>
<li><strong>BERT</strong> (Encoder) &amp; <strong>GPT-1/2</strong> (Decoder, Kontext 512 / 1.024) [@devlin2019bert; @radford2018gpt1; @radford2019gpt2].</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Skalierung, Alignment &amp; Open Weights (2020–2026)</strong>
<ul>
<li><strong>GPT-3</strong> (175 Mrd., Kontext 2.048) [@brown2020gpt3] &amp; <strong>Chinchilla</strong> (~20 Tokens/Param.) [@hoffmann2022chinchilla].</li>
<li><strong>InstructGPT / RLHF</strong> [@ouyang2022instructgpt], <strong>LLaMA</strong> [@touvron2023llama], <strong>DeepSeek-R1</strong> [@guo2025deepseekr1] &amp; <strong>Qwen3</strong> [@yang2025qwen3].</li>
</ul>
</div>
</div>
</div>

> **Wissenschaftshistorik:** Heutige Sprachmodelle ruhen auf einer langen Kette offener Grundlagenforschung: vom LSTM aus München über Fast Weights bis zu modernen Open-Weight-Transformern.
<!-- notes -->
Verweisen Sie auf die sauberen historischen Prioritäten: Hochreiter (1991), Schmidhuber (1992 Fast Weights), Hochreiter & Schmidhuber (1997 LSTM), Gers et al. (2000 Forget Gate) vor Bahdanau (2015) und Vaswani (2017).
:::

---

## Detaillierung: Transformer, sein Training und seine Grenzen

*Stufe 2: Anwendung & Mechanik*

:::slides-only{layout="section" minutes="0.5"}
# 2. Der Transformer im Inneren
## Vom Textstück (Token) über Self-Attention bis zur Qwen3-Architektur
:::

Wir begleiten nun eine Texteingabe Schritt für Schritt durch den **Transformer** eines modernen Sprachmodells: vom Zerlegen der Zeichenkette in Token-IDs über Embeddings, 28 Decoder-Blöcke (inklusive KV-Cache), Linear-Kopf und Softmax bis zu Decoding, Detokenisierung und der internen autoregressiven Rückkopplungsschleife. Um vor den technischen Einzelheiten das große Ganze im Blick zu behalten, zeigt Abbildung 3 den gesamten **Inferenz-Datenfluß** eines konkreten Beispielsatzes (Charles Dickens, *A Tale of Two Cities*) durch **`Qwen3-0.6B`** auf einen Blick:

![Übersichtsgrafik des gesamten Inferenz-Datenflusses durch den Transformer am Beispiel von Dickens in Qwen3-0.6B über 5 Stationen: BPE-Tokenisierung in 26 Token-IDs, Embedding-Matrix 26 mal 1.024, 28 Decoder-Blöcke mit Pre-RMSNorm, Masked GQA mit RoPE, QK-Norm, kausaler Maske und KV-Cache (96,1 Prozent Attention auf wisdom) sowie SwiGLU-FFN, Übergabe des letzten Token-Vektors an Final RMSNorm, Linear-Schicht/LM-Head (Logits z) und Softmax auf foolish (91,5 Prozent), ignorance (4,8 Prozent) und illusion (1,2 Prozent), Decoding zu Token-ID 45237 mit Trennung zwischen Detokenisierung zum Nutzer und direkter Rückführung der Token-ID in das Embedding mit KV-Cache](/diagrams/10-transformer-end-to-end-beispiel.drawio.svg)

*Abbildung 3: Gesamter Inferenz-Datenfluß durch **`Qwen3-0.6B`** am Beispielsatz von Charles Dickens (*A Tale of Two Cities*) über alle fünf Stationen von BPE-Token-IDs, Embedding, 28 Decoder-Blöcken samt KV-Cache und LM-Head/Softmax bis zu Detokenisierung nach außen und direkter Token-ID-Rückkopplung [@yang2025qwen3].*

**Unser roter Faden durch alle Bausteine:** Statt abstrakter Spielbeispiele begleiten uns durch das gesamte Kapitel **sieben bekannte, gemeinfreie Sätze der Weltliteratur** aus vier Sprachen (Deutsch: Kafka *Verwandlung*, Kafka *Proceß*, Goethe *Faust I*; Englisch: Shakespeare *Hamlet*, Dickens *A Tale of Two Cities*; Spanisch: Cervantes *Don Quijote*; Chinesisch: *Romance of the Three Kingdoms*) sowie **ein neu formulierter, garantiert nicht memorierbarer deutscher Alltagssatz** (*„Am ersten Tag im neuen Job … Kaffee über den [?]“*). Nach den Sprach-Benchmarks in Baustein 1 folgt in Abschnitt 4 die vollständige Auswertung aller acht Sätze auf `Qwen3-0.6B`.

### Baustein 1: Subword-Tokenisierung (BPE) als Datenkompression

Neuronale Netze verarbeiten ausschließlich Zahlen, niemals Buchstaben. Wie aber übersetzt man beliebigen Text in ganze Zahlen (Token-IDs)? Ein zentrales Problem klassischer Wort-Wörterbücher ist das sogenannte **`<UNK>`-Token** (*Unknown Token*, ein Sammel-Platzhalter für „unbekanntes Wort“): Jedes neue Wort, jeder Tippfehler und jedes seltene deutsche Kompositum wird auf denselben nichtssagenden Platzhalter `<UNK>` reduziert und verliert damit seine gesamte Bedeutung. Die folgende Übersicht stellt die beiden Extreme dem heutigen Standard (**Subword-Tokenisierung**) direkt gegenüber:

| Strategie | Vokabulargröße $V$ | Sequenzlänge $n$ ($\mathcal{O}(n^2)$-Kosten) | Neue / zusammengesetzte Wörter | Zentrale Vor- & Nachteile |
|---|---|---|---|---|
| **Einzelzeichen / Bytes** | Winzig (~100–256) | **Sehr lang** (Rechenzeit explodiert) | Kein `<UNK>`, jedes Zeichen bekannt | Extrem kompaktes Wörterbuch, aber sehr lange Sequenzen; Netz muß erst aus Einzelbuchstaben Wörter zusammensetzen. |
| **Ganze Wörter** | **Riesig** (Millionen Einträge) | Kurz | Scheitern (`<UNK>` = Platzhalter ohne Bedeutung) | Natürliche Einheiten, aber unbeherrschbare Embedding-Tabelle und blind für unbekannte Wortbildungen. |
| **Subwords (BPE, Standard)** | Ausgewogen (50k–200k) | **Kompakt** | Verlustfrei in bekannte Wortbausteine zerlegt | **Bester Kompromiß:** Häufige Wörter = 1 Token, seltene Komposita = wenige bekannte Teilstücke, niemals `<UNK>`. |

Das verbreitetste Subword-Verfahren in modernen LLMs heißt **Byte-Level Byte-Pair Encoding (BPE)**. Ursprünglich erfand **Philip Gage (1994)** BPE als simples **Datenkompressionsverfahren** [@gage1994bpe]; **Rico Sennrich, Barry Haddow und Alexandra Birch (2016)** übertrugen es auf neuronale Sprachmodelle [@sennrich2016bpe]. Es arbeitet in vier klaren Schritten beim einmaligen **Training des Tokenizers** (vor dem Training des eigentlichen Sprachmodells):
1. **Pre-Tokenisierung:** Eine einfache Vorzerlegung trennt den Text zunächst grob an Wortgrenzen und Satzzeichen (damit Wörter nicht quer über Leerzeichen hinweg verschmolzen werden; moderne Modelle wie `Qwen3` isolieren hier gezielt jede einzelne Ziffer `0`–`9`).
2. **Start auf UTF-8-Bytes:** Alle 256 Grundbytes bilden das Startvokabular (so kann **kein einziges Zeichen** je unbekannt sein!).
3. **Iteratives Verschmelzen (auch zu 3+ Buchstaben!):** In jedem **BPE-Merge-Schritt** zählt das Verfahren auf dem Trainingskorpus, welches benachbarte Token-Paar am häufigsten vorkommt, und fügt es als 1 neues Token zum Vokabular hinzu. Weil das nächste Paar auch bereits verschmolzene Bausteine kombinieren darf, wachsen häufige Wörter schrittweise auf 3, 4 oder mehr Buchstaben an: zuerst verschmelzen z. B. `'t' + 'h'` $\rightarrow$ `'th'`, einige Schritte später verschmelzen das fertige 2-Buchstaben-Token `'th'` und `'e'` $\rightarrow$ **`'the'`**!
4. **Stoppen bei Zielgröße $V$ (kein Löschen!):** BPE **löscht keine älteren Tokens**, alle Einzelbytes und Zwischenbausteine bleiben als Rückfallebene erhalten. Sobald die gewünschte Vokabulargröße $V$ erreicht ist (50.257 bei `GPT-2`, 100.277 bei `GPT-4` / `cl100k`, 151.936 bei `Qwen3` oder 200.019 bei `GPT-4o` / `o200k`), stoppt das Tokenizer-Training und das Vokabular samt Merge-Reihenfolge bleibt fest eingefroren. Seltene lange Wörter wie `Donaudampfschifffahrtsgesellschaft` schaffen es bis dahin nicht als Ganzes ins Vokabular und werden verlustfrei aus ihren häufigeren Teilbausteinen zusammengesetzt.

*(Einordnung zu anderen Verfahren: Neben BPE nutzen ältere oder alternative Modellfamilien mit **WordPiece** (`BERT`, Verschmelzung nach Wahrscheinlichkeitsgewinn [@wu2016wordpiece]) und **Unigram / SentencePiece** (`T5`, `Gemma`, startet umgekehrt mit einem übergroßen Vokabular und streicht schrittweise die unwichtigsten Tokens [@kudo2018sentencepiece]) zwei eng verwandte Subword-Varianten mit demselben Grundprinzip.)*

Probieren Sie das BPE-Prinzip direkt auf einem **beliebigen eigenen Text** aus und verfolgen Sie mit dem Merge-Regler oder den Schritt-Buttons (`⏮ 0`, `◀ −1`, `▶ +1`, `⏭ Ende`), wie aus Einzelzeichen Schritt für Schritt kompakte Subword-Tokens entstehen (für echte 100k–200k-Produktionsvokabulare eignet sich zudem [tiktokenizer.vercel.app](https://tiktokenizer.vercel.app/)):

:::marimo{title="Interaktive BPE-Freitext-Werkstatt: Eigener Text von Zeichen zu Subwords" source="/notebooks/marimo/10_bpe_freitext_demo.py" description="Tippen Sie einen beliebigen Text ein, vergleichen Sie Einzelzeichen, BPE-Subwords und ganze Wörter und steuern Sie per Schieberegler oder Schritt-Buttons jede einzelne BPE-Paarverschmelzung live."}
:::

Häufige Wörter wie `'the'`, `'und'` oder `'research'` bleiben in echten Modellen genau **ein einzelnes Token**; seltene oder zusammengesetzte Wörter wie `Donaudampfschifffahrtsgesellschaft` werden sauber in bekannte Wortbausteine zerlegt (`['D', 'ona', 'ud', 'amp', 'fs', 'ch', 'if', 'ff', 'ah', 'rt', 'sg', 'es', 'ellschaft']` = 13 Tokens in `Qwen3`). Genau diese Zerlegung hat drei greifbare Praxis-Konsequenzen, die wir in Abbildung 4 über **vier reale Tokenizer-Generationen (`GPT-2`, `GPT-4 / cl100k`, `GPT-4o / o200k` und `Qwen3`)** direkt messen und vergleichen:
1. **Sprach-Effizienz („Token-Steuer“):** Derselbe kurze Satz (*„Artificial intelligence transforms university education and research.“* bzw. seine direkte Übersetzung) benötigt auf Englisch bei allen vier Tokenizern praktisch identische 8–9 Tokens, auf Deutsch aber 25 Tokens in `GPT-2`, 19 in `GPT-4`/`Qwen3` und 13 in `GPT-4o`. Am drastischsten ist der Sprung im Chinesischen: **42 Tokens in `GPT-2` $\rightarrow$ 23 in `GPT-4` $\rightarrow$ 11 in `GPT-4o` $\rightarrow$ nur 7 Tokens in `Qwen3` (6,0× kompakter als GPT-2!)**. Ein Tokenizer ist also niemals neutral: Da kommerzielle LLM-Schnittstellen (APIs) nicht pro Wort oder Zeichen, sondern **pro verarbeitetem Eingabe- und Ausgabe-Token** abrechnen (z. B. Preis pro Million Tokens), verursacht ein Satz mit doppelter Token-Zahl in einer Sprache unmittelbar doppelte API-Kosten, längere Antwortzeiten und ein doppelt so schnell gefülltes Kontextfenster.
2. **Zahlen-Arithmetik (überraschender Befund in Abbildung 4):** Für die Rechenaufgabe `123456789 + 987654321 = 1111111110` brauchen `GPT-2`, `GPT-4` und `GPT-4o` jeweils 14 Tokens, **`Qwen3` dagegen 32 Tokens**! Das ist kein Fehler, sondern eine **bewußte Architektur-Entscheidung**: Moderne Modelle wie `Qwen3` trennen Ziffern bei der Pre-Tokenisierung gezielt in Einzelziffern (`'1', '2', '3', ...`), damit das Netz Stellenwerte und Kopfrechnen sauber lernen kann, statt willkürliche 3-Ziffern-Blöcke auswendig zu lernen.
3. **Warum LLMs beim Buchstabenzählen stolpern:** Wenn das Modell das Wort `strawberry` als zwei oder drei zusammengefaßte Token-IDs sieht, „sieht“ es im Eingabevektor zunächst gar nicht die einzelnen Buchstaben `r`, sondern erst über gelernte Zuordnungen im Inneren.

![Balkendiagramm realer Token-Anzahlen für GPT-2, GPT-4, GPT-4o und Qwen3 über vier Sprachen plus Kompositum und Zahlenfolge](/figures/10-bpe-token-vergleich-sprachen.png)

*Abbildung 4: Gemessene Token-Anzahlen über vier reale Tokenizer-Generationen (`GPT-2`, `GPT-4`, `GPT-4o`, `Qwen3`) für vier Sprachen, ein deutsches Kompositum und eine Zahlenfolge.*

Zum direkten Einstieg in unseren roten Faden zeigt die folgende Übersicht alle **sieben Weltliteratur-Klassiker plus den offenen Kontrollsatz** im vollen Wortlaut, und direkt darunter Abbildung 5 den gemessenen Token-Vergleich zwischen `GPT-2` (2019) und `Qwen3` (2025):

| Werk (Sprache) | Vollständiger Eingabesatz (gesuchtes Originalwort in Klammern) | Qwen3 (GPT-2) |
|---|---|---:|
| **DE: Kafka, *Die Verwandlung*** | *„Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren …“* (`Ungeziefer`) | 33&nbsp;(42) |
| **DE: Kafka, *Der Proceß*** | *„Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens …“* (`verhaftet`) | 31&nbsp;(44) |
| **DE: Goethe, *Faust I*** | *„Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch …“* (`Theologie`) | 20&nbsp;(25) |
| **EN: Shakespeare, *Hamlet*** | *„To be, or not to be, that is the …“* (`question`) | 11&nbsp;(11) |
| **EN: Dickens, *A Tale of Two Cities*** | *„It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of …“* (`foolishness`) | 26&nbsp;(26) |
| **ES: Cervantes, *Don Quijote*** | *„En un lugar de la Mancha, de cuyo nombre no quiero …“* (`acordarme`) | 14&nbsp;(20) |
| **Chin.: *Three Kingdoms*** | `话说天下大势，分久必合，合久必…` (`分`) — *„Das Reich, lange geteilt, muß sich vereinen; lange vereint, muß es sich …“* (engl. *„The empire, long divided, must unite; long united, must …“*) | 13&nbsp;(30) |
| **DE: Kontrollsatz (neu)** | *„Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den …“* (offen!) | 23&nbsp;(34) |

![Balkendiagramm der Token-Anzahl aller sieben Weltliteratur-Klassiker und des Kontrollsatzes im Vergleich zwischen GPT-2 und Qwen3](/figures/10-bpe-token-vergleich-klassiker.png)

*Abbildung 5: Gemessene Token-Anzahlen aller sieben gemeinfreien Weltliteratur-Klassiker und des offenen Kontrollsatzes im Vergleich zwischen `GPT-2` (2019) und `Qwen3` (2025).*

:::slides-only{minutes="2.5" subtitle="Wie Text verlustfrei in häufige Wortbausteine komprimiert wird"}
### Baustein 1: Subword-Tokenisierung (BPE)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Trade-off: Wörter vs. Buchstaben vs. BPE</strong>
<ul>
<li><strong>Ganze Wörter:</strong> Millionen Einträge nötig; Komposita &amp; Tippfehler werden zu <code>&lt;UNK&gt;</code>.</li>
<li><strong>Einzelbuchstaben:</strong> Sequenzen werden extrem lang → <em>O</em>(<em>n</em><sup>2</sup>)-Aufwand explodiert.</li>
<li><strong>Lösung BPE [@gage1994bpe; @sennrich2016bpe]:</strong> Pre-Tokenisierung + Start bei UTF-8-Bytes, häufigste Paare iterativ verschmelzen bis Vokabulargröße <em>V</em> (<code>Qwen3</code>: 151.936).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Drei direkte Praxis-Folgen von BPE</strong>
<ul>
<li><strong>„Token-Steuer“ je Sprache:</strong> APIs rechnen pro Token ab → mehr Teilstücke bedeuten höhere API-Kosten und kürzeren effektiven Kontext.</li>
<li><strong>Bewußter Ziffern-Split:</strong> Moderne Tokenizer wie <code>Qwen3</code> trennen jede Ziffer einzeln (<code>'1','2','3'</code>) für verläßlichere Arithmetik.</li>
<li><strong>Buchstaben-Blindheit:</strong> Das Modell sieht ganze Token-IDs, nicht direkt Einzelbuchstaben.</li>
</ul>
</div>
</div>
</div>

> **Verbindung zur Kernthese:** BPE wurde 1994 ursprünglich als **Datenkompressions-Algorithmus** erfunden; schon vor der ersten neuronalen Schicht beginnt die Kompression.
<!-- notes -->
Heben Sie den verblüffenden Ziffern-Befund hervor: Mehr Tokens sind fast immer schlechter, außer bei Zahlen, wo moderne Tokenizer wie Qwen3 absichtlich jede Ziffer einzeln kodieren, damit Addition und Stellenwerte sauber funktionieren.
:::

:::slides-only{minutes="2.5" subtitle="Vier reale Tokenizer-Generationen über 4 Sprachen, Kompositum und Zahlen"}
### Empirischer Tokenizer-Vergleich: Sprachen &amp; Sonderfälle
<div class="ml-diagram-lg">
  <img src="/figures/10-bpe-token-vergleich-sprachen.png" alt="Balkendiagramm Token-Anzahl GPT-2 vs GPT-4 vs GPT-4o vs Qwen3 über vier Sprachen, Kompositum und Zahlenfolge" />
</div>

> **Befund:** Auf Englisch liegen alle vier Generationen bei 8–9 Tokens; auf Chinesisch schrumpft derselbe Satz von 42 (`GPT-2`) auf **7 (`Qwen3`, 6× kompakter)**, während `Qwen3` Ziffern bewußt einzeln trennt (32 statt 14).
<!-- notes -->
Gehen Sie von oben nach unten durch die vier Tokenizer-Generationen (GPT-2 → GPT-4 cl100k → GPT-4o o200k → Qwen3): Englisch ist über 6 Jahre praktisch unverändert, Chinesisch verbessert sich um Faktor 6, und unten bei den Zahlen dreht sich das Bild bewußt für bessere Arithmetik um.
:::

:::slides-only{minutes="2.5" subtitle="Diese 7 gemeinfreien Klassiker + 1 Alltagssatz begleiten uns durch Vorlesung 10"}
### Unsere Leitbeispiele: 7 Weltliteratur-Klassiker + Kontrollsatz
<table style="font-size:0.70em;line-height:1.18;width:100%;border-collapse:collapse;">
<thead>
<tr><th style="padding:2.5px 6px;text-align:left;white-space:nowrap;">Werk (Sprache)</th><th style="padding:2.5px 6px;text-align:left;">Vollständiger Eingabesatz (gesuchtes Originalwort in Klammern)</th><th style="padding:2.5px 6px;text-align:right;white-space:nowrap;">Qwen3 (GPT-2)</th></tr>
</thead>
<tbody>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kafka, <em>Verwandlung</em></strong></td><td style="padding:2.5px 6px;"><em>„Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren …“</em> (<code>Ungeziefer</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">33&nbsp;(42)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kafka, <em>Der Proceß</em></strong></td><td style="padding:2.5px 6px;"><em>„Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens …“</em> (<code>verhaftet</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">31&nbsp;(44)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Goethe, <em>Faust I</em></strong></td><td style="padding:2.5px 6px;"><em>„Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch …“</em> (<code>Theologie</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">20&nbsp;(25)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>EN: Shakespeare, <em>Hamlet</em></strong></td><td style="padding:2.5px 6px;"><em>„To be, or not to be, that is the …“</em> (<code>question</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">11&nbsp;(11)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>EN: Dickens, <em>Two Cities</em></strong></td><td style="padding:2.5px 6px;"><em>„It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of …“</em> (<code>foolishness</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">26&nbsp;(26)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>ES: Cervantes, <em>Quijote</em></strong></td><td style="padding:2.5px 6px;"><em>„En un lugar de la Mancha, de cuyo nombre no quiero …“</em> (<code>acordarme</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">14&nbsp;(20)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>Chin.: <em>Three Kingdoms</em></strong></td><td style="padding:2.5px 6px;"><code>话说天下大势，分久必合，合久必…</code> (<code>分</code>) &mdash; <em>„Das Reich, lange geteilt, muß sich vereinen; lange vereint, muß es sich …“</em></td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">13&nbsp;(30)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kontrollsatz (neu)</strong></td><td style="padding:2.5px 6px;"><em>„Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den …“</em> (offen!)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">23&nbsp;(34)</td></tr>
</tbody>
</table>

> **Warum genau diese 8 Sätze?** Schon beim Tokenisieren spart `Qwen3` auf Chinesisch (2,3×) und Deutsch (1,4×) massiv Tokens; in Abschnitt 4 prüfen wir an denselben Sätzen Attention, Wahrscheinlichkeiten und Sprach-Grenzen live!
<!-- notes -->
Stellen Sie hier kurz die 8 Sätze vor, damit das Publikum später bei Self-Attention (Dickens & Three Kingdoms) und in der Fallstudie sofort jedes Zitat erkennt. Besonders eindrücklich: Chinesisch schrumpft von 30 (GPT-2) auf 13 Tokens (Qwen3), Englisch bleibt identisch (11 bzw. 26).
:::

### Baustein 2: Token-Embeddings und Reihenfolge (Positional Encoding & RoPE)

Eine bloße Token-ID wie 4217 ist zunächst nur eine beliebige Nummer im Wörterbuch; Nummer 4218 hat keine inhaltliche Ähnlichkeit mit 4217. Genau wie bei unseren Song-Embeddings in **Vorlesung 03** schlägt der Transformer deshalb jede Token-ID in einer lernbaren **Embedding-Tabelle** der Größe $V \times d_{\text{model}}$ nach und ersetzt die Nummer durch einen dichten Bedeutungsvektor im $\mathbb{R}^{d_{\text{model}}}$. In **`Qwen3-0.6B`** besitzt diese Tabelle $151.936\text{Vokabulargröße }V \times 1.024\text{ Vektorlänge }d_{\text{model}} = 155{,}6\text{ Millionen}$ Gewichte; Eingabe-Embedding und abschließende Ausgabe-Matrix teilen sich dabei aus Speichergründen exakt dieselben Gewichte (*Weight Tying*) [@yang2025qwen3].

Allerdings entsteht an dieser Stelle ein entscheidendes Problem: Da Self-Attention alle Token-Vektoren einer Sequenz **gleichzeitig und symmetrisch** verarbeitet, wäre sie ohne Zusatzinformation blind für die Wortstellung (*„Der Hund beißt den Mann“* sähe identisch aus zu *„Der Mann beißt den Hund“*, und wäre *„A liebt B“* das Gleiche wie *„B liebt A“*, gäbe es einen Großteil der Literatur nicht). Deshalb erhält jedes Token ein **Positionssignal**:
- **Historische Lösung (Vaswani et al., 2017):** Feste Sinus- und Kosinus-Wellen (bzw. gelernte absolute Positionsvektoren in GPT-2) wurden am Eingang einfach auf den Embedding-Vektor addiert [@vaswani2017attention]. Nachteil: Das Modell lernt starre absolute Positionen („Wort 17“) und hat Mühe, über die trainierte Höchstlänge hinaus zu verallgemeinern.
- **Heutiger Standard: RoPE (*Rotary Position Embedding*, Su et al., 2021/2024):** Statt Zahlen auf das Embedding zu addieren, zerlegt RoPE jeden $d$-dimensionalen Query- und Key-Vektor innerhalb der Attention-Schicht in $d/2$ zweidimensionale Koordinatenpaare (bei `head_dim = 128` also 64 kleine 2D-Paare) und **dreht** jedes Paar wie einen **Uhrzeiger** um einen positionsabhängigen Winkel $m \cdot \theta_k$ [@su2024rope]. Dabei drehen sich die vorderen Paare schnell (feine Auflösung für direkte Nachbarwörter) und die hinteren Paare langsam (grobe Auflösung über ganze Absätze).

**Konkretes Beispiel „Hund beißt Mann“ vs. „Mann beißt Hund“ (Abbildung 6):** Zählen wir die Wortpositionen **0-indiziert** (`0: Der`, `1: Hund`, `2: beißt`, `3: den`, `4: Mann`) und dreht sich ein 2D-Paar pro Position um $30^\circ$, steht in **Satz A** (*„Der **Hund** beißt den **Mann**“*) `Pos 1: Hund` bei **30°** (1 Uhr) und `Pos 4: Mann` bei **120°** (4 Uhr): Vom Hund zum Mann dreht der Winkel **+90° im Uhrzeigersinn** (in der kausalen Decoder-Attention blickt dabei das spätere Query $q_{\text{Mann}}$ um −90° rückwärts auf den früheren Key $k_{\text{Hund}}$). In **Satz B** (*„Der **Mann** beißt den **Hund**“*) tauschen beide die Plätze: Vom Hund (120°) zum Mann (30°) dreht der Winkel **−90° gegen den Uhrzeigersinn** (kausal blickt nun $q_{\text{Hund}}$ auf $k_{\text{Mann}}$ zurück)! Weil Query und Key eigene Grundrichtungen tragen ($W_Q \neq W_K$), ergibt der entgegengesetzte Drehsinn (+90° vs. −90°) beim Skalarprodukt $(R_i q)^\top (R_j k) = q^\top R_{j-i} k$ (vgl. **Anhang B**) **zwei deutlich verschiedene Werte**; so unterscheidet das Modell Beißer und Gebissenen zuverlässig. Auch wenn Satz A viel weiter entfernt im Dokument steht (z. B. an Position 501 und Position 504), drehen sich zwar beide Zeiger weiter, doch der gerichtete Winkel zwischen *Hund* und *Mann* bleibt **wieder exakt +90°**! Dadurch skalieren moderne Modelle wie `Qwen3` sauber auf 32.768 bis über eine Million Tokens Kontext.

![Zweigeteiltes Diagramm zu Baustein 2: links Vergleich der beiden Sätze Der Hund beißt den Mann gegen Der Mann beißt den Hund mit relativem Abstand plus 3 gegen minus 3; rechts zwei RoPE-Uhrzeiger-Diagramme direkt für Satz A mit plus 90 Grad im Uhrzeigersinn und Satz B mit minus 90 Grad gegen den Uhrzeigersinn](/diagrams/10-rope-uhrzeiger-beispiel.drawio.svg)

*Abbildung 6: **RoPE (*Rotary Position Embedding*)** [@su2024rope] am Satzpaar „Der Hund beißt den Mann“ vs. „Der Mann beißt den Hund“ (0-indizierte Positionen `0: Der`, `1: Hund`, `4: Mann`, Drehsinn +90° vs. −90°).*

:::slides-only{minutes="3" subtitle="Aus Token-Nummern werden Bedeutungsvektoren mit relativem Positionsgefühl"}
### Baustein 2: Token-Embeddings und Reihenfolge (RoPE)
<div class="ml-diagram-lg">
  <img src="/diagrams/10-rope-uhrzeiger-beispiel.drawio.svg" alt="RoPE-Vergleich Der Hund beißt den Mann gegen Der Mann beißt den Hund mit plus 90 gegen minus 90 Grad Drehsinn" />
</div>

> **Merksatz:** **Embeddings** (155,6 Mio. Gewichte) liefern die Grundbedeutung; **RoPE** dreht 2D-Paare um einen Positionswinkel, so daß **Hund vor Mann (+90°)** und **Mann vor Hund (−90°)** verschiedene Skalarprodukte ergeben [@su2024rope].
<!-- notes -->
Führen Sie das Publikum direkt von links nach rechts durch dasselbe Beispiel: In Satz A dreht man von Hund (30°) zu Mann (120°) um +90° im Uhrzeigersinn; in Satz B dreht man von Hund (120°) zu Mann (30°) um −90° gegen den Uhrzeigersinn! Weil Query und Key verschiedene Grundrichtungen haben, unterscheidet das Skalarprodukt Beißer und Gebissenen, und bei Position 501 & 504 bleibt der gerichtete Winkel wieder exakt +90°!
:::

:::slides-only{layout="section" minutes="0.5"}
# 2b. Self-Attention & Multi-Head / GQA
## Wie Wörter per Query, Key & Value Kontext austauschen
:::

### Baustein 3: Self-Attention, Kausale Maske, Multi-Head und GQA

**Self-Attention** läßt jedes Wort im Satz auf alle früheren Wörter schauen und gewichten, welche davon für seine aktuelle Bedeutung wichtig sind [@vaswani2017attention]. Wie also weiß der Vektor des Wortes *„Bank“* nach dem Embedding-Schritt, ob in diesem konkreten Satz eine *Sitzbank* oder ein *Geldinstitut* gemeint ist? Jedes Token berechnet anhand dreier kleiner Projektionsmatrizen ($W_Q, W_K, W_V$) drei Rollen, die sich direkt an unserem Einstiegssatz **„Die Bank am Fluß war morsch“** verstehen lassen:
1. **Query ($Q$, Suchfrage):** Die Frage des aktuellen Wortes an den Satz (*„Bank“ fragt: „Welche anderen Wörter verraten mir, ob hier eine hölzerne Sitzbank oder ein Geldinstitut gemeint ist?“*).
2. **Key ($K$, Erkennungsmerkmal / Schlüssel):** Ein kurzes Merkmal, das jedes frühere Wort für die Suche bereitstellt (*„Fluß“ und „morsch“ zeigen ihren Zusammenhang zu Natur und Material an und passen stark zur Suchfrage (Query) von „Bank“, Füllwörter wie „am“ oder „war“ dagegen kaum*).
3. **Value ($V$, Inhalt):** Die Bedeutung, die jedes Wort weitergibt. Weil *„Fluß“* und *„morsch“* gut zur Suchfrage von *„Bank“* passen, fließen ihre Inhalte stark in *„Bank“* ein (unwichtige Wörter wie *„am“* dagegen kaum): Das Modell rechnet ab hier klar mit einer *hölzernen Sitzbank*.

Genauso arbeitet Self-Attention bei unseren Literaturbeispielen: In Dickens’ gespiegeltem Satzbau (*„it was the age of wisdom, it was the age of …“*) erkennt das Modell die Wiederholung (`age of X, age of Y`) und legt am Ende (`of`) 96,1 % seiner Aufmerksamkeit auf `wisdom`, um das passende Gegenteil `foolishness` vorherzusagen.

Die Berechnung läuft für jedes Token $i$ in vier knappen Schritten ab:
1. **Ähnlichkeit messen ($q_i \cdot k_j$):** Das Token vergleicht seine Suchfrage $q_i$ per **Skalarprodukt** mit dem **Schlüssel** $k_j$ jedes früheren Tokens. Das geht als Matrixmultiplikation extrem schnell und liefert hohe Werte, wenn Frage und Schlüssel zusammenpassen *(vgl. VL 03 / Anhang B)*.
2. **Stabil skalieren ($/\,\sqrt{d_k}$):** Weil das Skalarprodukt über $d_k$ Einträge summiert, werden die Zahlen mit wachsender Dimension immer größer. Das Teilen durch die Standardabweichung $\sqrt{d_k}$ sorgt für eine stabile Größenordnung, damit Softmax nicht in extreme 0- oder 1-Werte kippt.
3. **Nachfolgende Tokens ausmaskieren & normieren ($\text{softmax}(\dots + M)$):** Die **kausale Maske $M$** setzt alle nachfolgenden Tokens ($j > i$) auf $-\infty$, so daß ihr Gewicht exakt 0 wird ($e^{-\infty} = 0$; sie werden quasi ausmaskiert). **Softmax** (VL 07) wandelt die übrigen Werte in positive Prozentgewichte mit Summe 100 % um.
4. **Inhalte mischen ($\cdot\, V$):** Die **Values** der früheren Tokens werden mit diesen Prozentgewichten gewichtet addiert und ergeben den neuen, kontextabhängigen Vektor.

Als Matrixformel für alle Tokens gleichzeitig lautet die **Scaled Dot-Product Attention**:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

Die **kausale Maske $M$ (*Causal Masking*)** ist beim parallelen Training unverzichtbar: Weil dort der gesamte Satz bereits vollständig vorliegt, könnte das dritte Wort ohne Maske einfach auf das vierte Wort „spicken“, statt es vorherzusagen. Durch das Ausmaskieren aller nachfolgenden Positionen ($j > i$) darf jedes Token ausschließlich auf sich selbst und die bisherigen Tokens blicken.

Warum reicht ein einziger solcher Attention-Mechanismus nicht aus? Weil in einem Satz **gleichzeitig ganz unterschiedliche Beziehungen** wichtig sind: Ein Bezug folgt der Grammatik (Subjekt $\leftrightarrow$ Verb), ein anderer klärt Pronomen (*„es“* $\leftrightarrow$ *„Tier“*), ein dritter erkennt Parallelismen oder Gegensätze (*„wisdom“* $\leftrightarrow$ *„foolishness“*). **Multi-Head Attention (MHA)** führt daher mehrere unabhängige Attention-**Köpfe** parallel aus und setzt deren Ergebnisse anschließend wieder zusammen.

In modernen LLMs (wie `Qwen3`, `Llama 3` und `DeepSeek`) wurden zwei entscheidende Verbesserungen ergänzt:
- **Grouped-Query Attention (GQA, eingeführt von Joshua Ainslie et al., Google Research, 2023 [@ainslie2023gqa], als Verallgemeinerung der Multi-Query Attention von Noam Shazeer, 2019 [@shazeer2019mqa]):** Statt jedem Query-Kopf ein eigenes Key/Value-Paar zu geben, teilen sich Gruppen von Query-Köpfen gemeinsame Key/Value-Köpfe (Abbildung 7). In `Qwen3-0.6B` teilen sich **16 Query-Köpfe 8 KV-Köpfe** (Verhältnis 2:1) [@yang2025qwen3]: Die Sprachqualität bleibt praktisch identisch, doch der Speicherbedarf des KV-Caches bei der Inferenz sinkt um **exakt 50 %** (bei `Qwen3-235B` mit 64 Q / 4 KV sogar um 93,8 %)!
- **QK-Norm:** Vor dem Skalarprodukt $Q K^\top$ werden Query und Key zusätzlich normiert (`RMSNorm`), damit die Aufmerksamkeitspunkte in sehr tiefen Netzen nicht numerisch explodieren (eingeführt von **Henry et al., 2020** [@henry2020qknorm], für sehr große Netze skaliert durch **Dehghani et al., 2023** [@dehghani2023vit22b] und in `Qwen3` eingesetzt [@yang2025qwen3]).

![Dreigeteiltes Schema zum Vergleich von Standard-Multi-Head Attention (1:1), Grouped-Query Attention (GQA, 2:1 wie in Qwen3-0.6B mit halbiertem KV-Cache) und Multi-Query Attention (MQA, alle Query-Köpfe auf einem gemeinsamen KV-Kopf)](/diagrams/10-gqa-vs-mha.drawio.svg)

*Abbildung 7: Speicher-Optimierung durch **Grouped-Query Attention (GQA)** zwischen Standard-MHA (links) und Multi-Query Attention (rechts) [@ainslie2023gqa; @shazeer2019mqa; @yang2025qwen3].*

:::slides-only{minutes="3.5" subtitle="Wie Wörter per Suchfrage, Schlüssel und Inhalt Kontext austauschen"}
### Baustein 3: Self-Attention mit Query, Key, Value &amp; kausaler Maske
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Beispiel „Die Bank am Fluß war morsch“ (3 Rollen)</strong>
<ul>
<li><strong>Query (<em>Q</em>, Suchfrage):</strong> „Bank“ sucht nach Hinweisen, welche Bedeutung (Möbel oder Geldinstitut) hier paßt.</li>
<li><strong>Key (<em>K</em>, Schlüssel):</strong> Erkennungsmerkmal jedes Wortes („Fluß“ &amp; „morsch“ passen stark zur Query von „Bank“).</li>
<li><strong>Value (<em>V</em>, Inhalt):</strong> Die Bedeutung, die jedes passende Wort weitergibt → „Bank“ wird zur hölzernen Sitzbank.</li>
</ul>
<div style="margin-top:0.5rem;padding:0.4rem 0.65rem;border-radius:7px;background:rgba(136,208,255,0.10);border:1px solid rgba(136,208,255,0.28);text-align:center;font-family:'JetBrains Mono',ui-monospace,monospace;font-size:0.86em;">Attention(<em>Q</em>, <em>K</em>, <em>V</em>) = softmax( (<em>Q K</em><sup>T</sup>) / &radic;<em>d</em><sub>k</sub> + <em>M</em> ) &middot; <em>V</em></div>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Vier knappe Rechenschritte</strong>
<ul>
<li><strong>Skalarprodukt <em>Q K</em><sup>T</sup>:</strong> Mißt schnell, welche Schlüssel zur Suchfrage passen.</li>
<li><strong>Skalierung 1 / &radic;<em>d</em><sub>k</sub>:</strong> Teilt durch die Standardabweichung, damit Softmax nicht in 0-/1-Extreme kippt.</li>
<li><strong>Kausale Maske <em>M</em> (&minus;&infin;):</strong> Maskiert nachfolgende Tokens (<em>j</em> &gt; <em>i</em>) aus → kein „Spicken“ im Training!</li>
<li><strong>Softmax &middot; <em>V</em>:</strong> Prozentgewichte (Summe 100 %) mischen die passenden Inhalte.</li>
</ul>
</div>
</div>
</div>

> **Ergebnis von Self-Attention:** Für *„Bank“* bestimmen $Q$ und $K$, wie stark es auf *„Fluß“* und *„morsch“* achtet; **$V$** liefert deren Bedeutungsinhalte, so daß aus *„Bank“* klar eine hölzerne Sitzbank wird.
<!-- notes -->
Achten Sie darauf, die häufige Verwechslung auszuräumen: Der Score aus Query × Key liefert nur die Prozent-Gewichte (z. B. hohe Gewichte von „Bank“ auf „Fluß“ und „morsch“). Erst die Multiplikation mit dem Value-Vektor verschiebt die Bedeutung von „Bank“ in Richtung hölzerne Sitzbank.
:::

:::slides-only{minutes="2.5" subtitle="Viele spezialisierte Blickwinkel und Stabilität durch QK-Norm"}
### Multi-Head Attention, GQA und QK-Norm
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Warum mehrere Köpfe parallel? (MHA)</strong>
<ul>
<li>Ein einziger Kopf müßte alle Satzbeziehungen in einer Gewichtstabelle vermischen.</li>
<li>Mehrere Köpfe spezialisieren sich automatisch: Kopf A verfolgt Satzbau, Kopf B Pronomen, Kopf C Gegensätze oder Spiegelmuster.</li>
<li>Am Ende werden alle Kopf-Ausgaben wieder zu einem Vektor der Breite <em>d</em><sub>model</sub> zusammengeführt.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Moderne Upgrades (2020–2026)</strong>
<ul>
<li><strong>Grouped-Query Attention (GQA [@ainslie2023gqa]):</strong> Gruppen von Query-Köpfen teilen sich gemeinsame KV-Köpfe (<code>Qwen3-0.6B</code>: <strong>16 Q auf 8 KV</strong> → halber KV-Cache!).</li>
<li><strong>QK-Norm [@henry2020qknorm; @dehghani2023vit22b]:</strong> Normiert <em>Q</em> und <em>K</em> vor dem Skalarprodukt gegen Zahlen-Explosion in tiefen Netzen.</li>
</ul>
</div>
</div>
</div>

> **Verbindung zu VL 08 &amp; 09:** Schon bei den Malaria-Zellen (`ViT-Tiny` [@dosovitskiy2021vit]) sahen wir, wie verschiedene Attention-Köpfe unterschiedliche Strukturen (Parasit vs. Zellkontur) gleichzeitig im Blick behalten.
<!-- notes -->
Schlagen Sie die Brücke zu VL 08 und 09 (ViT-Tiny): Genau dasselbe Multi-Head-Prinzip, das dort bei Bildern funktionierte (verschiedene Köpfe auf Parasit und Zellrand), zerlegt hier einen Text in grammatische und inhaltliche Bezüge. Auf der nächsten Folie visualisieren wir GQA direkt im Vergleich zu MHA und MQA.
:::

:::slides-only{minutes="2.0" subtitle="Wie Grouped-Query Attention den KV-Cache halbiert (bis −93,8 % bei Riesenmodellen)"}
### Speicher-Optimierung: MHA vs. GQA vs. MQA
<div class="ml-diagram-lg">
  <img src="/diagrams/10-gqa-vs-mha.drawio.svg" alt="Vergleich Multi-Head Attention, Grouped-Query Attention und Multi-Query Attention" />
</div>

> **Effizienz-Hebel:** GQA [@ainslie2023gqa] liegt exakt im Sweet Spot zwischen teurer MHA (1:1) und verlustreicher MQA (n:1) [@shazeer2019mqa]: Bei `Qwen3-0.6B` sinkt der KV-Cache um 50 %, bei `Qwen3-235B` um 93,8 % [@yang2025qwen3].
<!-- notes -->
Zeigen Sie von links nach rechts die Entwicklung: 2017 hatte jeder Query-Kopf ein eigenes KV-Paar (viel Speicher). MQA war extrem sparsam, verlor aber Qualität. GQA gruppiert Query-Köpfe auf gemeinsame KV-Köpfe und liefert praktisch volle MHA-Qualität zum halben (oder sechzehntel) Cache-Preis.
:::

:::vertiefung{title="Mathematische Vertiefung 1: Scaled Dot-Product Attention an einem 3-Token-Beispiel durchgerechnet"}
Um zu sehen, daß hinter Attention ausschließlich elementare Matrixmultiplikation steckt, rechnen wir ein kleines 3-Token-Beispiel mit Dimension $d_k = 2$ (ohne Maske zur Vereinfachung, Skalierungsfaktor $\sqrt{2} \approx 1{,}414$) von Hand durch. Angenommen, die drei Tokens **„Bank“**, **„am“** und **„Fluß“** besitzen nach Multiplikation mit $W_Q, W_K, W_V$ folgende kleinen Vektoren:

- **Queries:** $q_{\text{Bank}} = [1, 0]$, $q_{\text{am}} = [0, 1]$, $q_{\text{Fluß}} = [1, 1]$
- **Keys:** $k_{\text{Bank}} = [1, 0]$, $k_{\text{am}} = [0, 1]$, $k_{\text{Fluß}} = [2, 0]$
- **Values:** $v_{\text{Bank}} = [1, 0]$, $v_{\text{am}} = [0, 1]$, $v_{\text{Fluß}} = [0, 2]$

Wir berechnen die neue, kontextualisierte Darstellung für Token 1 (**„Bank“**):

1. **Skalarprodukte $q_{\text{Bank}} \cdot k_j$:**
   - mit *Bank*: $1\cdot 1 + 0\cdot 0 = 1$
   - mit *am*: $1\cdot 0 + 0\cdot 1 = 0$
   - mit *Fluß*: $1\cdot 2 + 0\cdot 0 = 2$
2. **Skalierung durch $\sqrt{d_k} = \sqrt{2} \approx 1{,}414$:**
   $[0{,}71;\; 0{,}00;\; 1{,}41]$
3. **Softmax (Exponenten $e^{0{,}71}\approx 2{,}03,\; e^0 = 1{,}00,\; e^{1{,}41}\approx 4{,}11$; Summe $7{,}14$):**
   Aufmerksamkeitsgewichte $\alpha = [28{,}4\,\%;\; 14{,}0\,\%;\; 57{,}6\,\%]$. Das Wort *„Bank“* legt mehr als die Hälfte seines Gewichts auf *„Fluß“*!
4. **Gewichtete Summe der Values $\sum \alpha_j v_j$:**

$$
z_{\text{Bank}} = 0{,}284 \cdot [1, 0] + 0{,}140 \cdot [0, 1] + 0{,}576 \cdot [0, 2] = [0{,}284,\; 1{,}292]
$$

Der zuvor neutrale Vektor $[1, 0]$ des Wortes *„Bank“* wurde durch eine einzige gewichtete Summe mit dem Kontext *„Fluß“* aufgeladen. Im kausal maskierten Decoder blickt analog das spätere Token *„Fluß“* (oder *„morsch“*) auf die frühere *„Bank“* zurück, während *„Bank“* selbst noch keine nachfolgenden Tokens sehen darf. *(Ausführliche Matrizen-Grundlagen finden Sie in **[Anhang B](/anhang-b-mathematik/)**.)*
:::

:::slides-only{layout="section" minutes="0.5"}
# 2c. Moderne Decoder-Only-Architektur & MoE
## Vom Ur-Transformer (2017) zu `Qwen3` und Frontier-LLMs
:::

### Baustein 4: Vom Ur-Transformer (2017) zur modernen `Qwen3`-Architektur (2025/2026)

Ein einzelner Attention-Schritt tauscht Informationen *zwischen* verschiedenen Wortpositionen aus, ist selbst aber noch eine lineare Kombination von Value-Vektoren. Deshalb trennt jeder **Transformer-Block** sauber **zwei aufeinanderfolgende Unterblöcke** und sichert beide durch **Residual-Skip-Verbindungen** (aus dem Ausblick von **Vorlesung 07**: Highway Networks / ResNet [@srivastava2015highway; @he2016resnet], damit Originalinformationen und Gradienten verlustfrei am Block vorbeifließen können) und **Normalisierung** ab:
1. **Aufmerksamkeits-Unterblock (Kontext zwischen Wörtern herstellen):** In diesem ersten Teil eines Transformer-Blocks tauschen alle Wörter eines Satzes Informationen untereinander aus, damit jedes Wort seine konkrete Rolle im Kontext kennt (z. B. *„Bank“* + *„Fluß“* $\rightarrow$ *hölzerne Sitzbank*). Technisch geschieht das in drei klaren Teilschritten: Zuerst bringt `Pre-RMSNorm` die Zahlenwerte des Eingabevektors auf eine stabile Größenordnung, dann berechnet die **kausal maskierte Grouped-Query Attention** (`Masked GQA`, mit *Rotary Position Embedding* **RoPE** und *Query-Key-Normalisierung* **QK-Norm**) die gewichtete Kontext-Mischung über alle früheren Wörter, und schließlich addiert `+ Residual` dieses neue Kontext-Signal auf den unveränderten Originalvektor auf, damit keine Ausgangsinformation verloren geht.
2. **Feed-Forward-Unterblock (Wissensverarbeitung je einzelnes Wort):** Nach einer zweiten `Pre-RMSNorm` durchläuft jeder Token-Vektor *isoliert für sich* ein nichtlineares neuronales Netz, das heute meist als **SwiGLU-FFN** (*Swish-Gated Linear Unit*, Shazeer 2020 [@shazeer2020glu]) gebaut ist, gefolgt von `+ Residual`. Wie funktioniert so ein **SwiGLU-FFN** (im Schaltplan unten auch als *SwiGLU-Modul* vergrößert)? Während ein klassisches FFN einfach `Linear → ReLU → Linear` rechnet, teilt SwiGLU den Weg in **zwei parallele Zweige**: Ein linearer Zweig transformiert den Vektor, der zweite Zweig berechnet über eine zweite lineare Schicht und die glatte **SiLU-Aktivierung** ein lernbares **Steuerventil (Gate)**, das elementweise (`×`) mit dem ersten Zweig multipliziert wird, bevor die Ausgabeschicht wieder auf $d_{\text{model}}$ verdichtet. So kann das Netz je Token gezielt regeln, welche der Millionen gelernten Sprach- und Fakten-Neuronen durchgelassen oder gedämpft werden.

Um das bekannte Originaldiagramm aus **Vaswani et al. (2017)** [@vaswani2017attention] sauber in die heutige Landschaft einzuordnen, lohnt ein Blick auf Abbildung 8: Der **Ur-Transformer von 2017** wurde speziell für **maschinelle Übersetzung** (z. B. Deutsch $\rightarrow$ Englisch) entworfen und besaß deshalb **zwei getrennte Säulen**: einen bidirektionalen **Encoder** (links) für den Quellsatz und einen kausal maskierten **Decoder** (rechts), der über **Cross-Attention** auf den Encoder blickte. In den Folgejahren spaltete sich dieses Ur-Modell in **drei spezialisierte Familien** auf:
- **Encoder-Only (`BERT`, `RoBERTa`, `BGE`):** Behält nur die linke Hälfte (bidirektionaler Blick nach links *und* rechts) [@devlin2019bert]. Ideal für Text-Klassifikation und dichte **Such-Embeddings** (die Grundlage von **RAG** in **Vorlesung 11**), aber nicht für freie Textgenerierung.
- **Encoder-Decoder (`Vaswani 2017`, `T5`, `Whisper`):** Behält beide Säulen [@vaswani2017attention; @raffel2020t5; @radford2023whisper]. Weiterhin stark bei klar getrennten Eingabe-/Ausgabe-Aufgaben wie Audio-Transkription (`Whisper` [@radford2023whisper]) oder spezialisierten Übersetzern.
- **Decoder-Only (`GPT`, `Qwen3`, `Claude`, `Gemini`, `Llama`):** Streicht den separaten Encoder samt Cross-Attention vollständig weg. Diese einfachere Hälfte hat sich bei modernen LLMs durchgesetzt, da sich *jede* Aufgabe (Übersetzung, Zusammenfassung, Frage-Antwort, Code) einheitlich als **eine einzige Textsequenz** (Prompt gefolgt von Antwort) schreiben läßt. Somit kann eine einzige, einheitliche Block-Architektur jeden Parameter für alle Aufgaben nutzen, vermeidet architektonische Brüche und skaliert deutlich sauberer auf Milliarden Parameter.

![Gegenüberstellung des historischen Encoder-Decoder-Transformers nach Vaswani et al. (2017) links und der drei modernen Familien Encoder-Only, Encoder-Decoder und Decoder-Only rechts](/diagrams/10-vaswani-vs-familien.drawio.svg)

*Abbildung 8: Vom historischen Encoder-Decoder-Transformer nach Vaswani et al. [@vaswani2017attention] (links) zu den drei spezialisierten Architektur-Familien **Encoder-Only**, **Encoder-Decoder** und **Decoder-Only** (rechts).*

:::slides-only{minutes="3.0" subtitle="Warum moderne Sprachmodelle die linke Hälfte von 2017 weglassen"}
### Vom Ur-Transformer (2017) zu den drei Architektur-Familien
<div class="ml-diagram-lg">
  <img src="/diagrams/10-vaswani-vs-familien.drawio.svg" alt="Original Vaswani 2017 Encoder-Decoder im Vergleich zu Encoder-Only, Encoder-Decoder und Decoder-Only" />
</div>

> **Warum Decoder-Only gewann:** Wenn Prompt und Antwort als *eine* fortlaufende Sequenz stehen, genügt eine einheitliche Architektur, die deutlich einfacher skaliert [@vaswani2017attention; @radford2018gpt1].
<!-- notes -->
Gehen Sie kurz links auf das berühmte Original-Paper von 2017 ein: Es löste Übersetzung (zwei Sätze in zwei Sprachen), deshalb brauchte es zwei Säulen. Heute nutzen wir Encoder-Only weiterhin für Embeddings/Suche (VL 11 RAG), während fast alle generativen LLMs reine Decoder-Only-Modelle sind.
:::

Um die historische Ausgangsarchitektur einmal vollständig mit allen Signalwegen vor Augen zu haben, zeigt Abbildung 9 den kompletten Aufbau des **Ur-Transformers nach Vaswani et al. (2017)** von unten nach oben (links der bidirektionale Encoder, rechts der kausal maskierte Decoder, dazwischen die Cross-Attention-Brücke):

![Vollständiges vertikales Architekturbild des Ur-Transformers nach Vaswani et al. (2017) mit Encoder (6 Blöcke), Cross-Attention-Brücke, Decoder (6 Blöcke), Linear-Softmax-Ausgang und farblicher Markierung, welche Bausteine in modernen Decoder-LLMs geblieben, entfallen oder modernisiert worden sind](/diagrams/10-vaswani-ur-transformer.drawio.svg)

*Abbildung 9: Vollständiger Aufbau des **Ur-Transformers** (eigene Darstellung nach Vaswani et al. [@vaswani2017attention]) samt Markierung, welche Bausteine in modernen Decoder-Only-LLMs geblieben, entfallen oder modernisiert worden sind.*

:::vertiefung{title="Architektur-Detaillierung: Der Signalfluß im Ur-Transformer (Vaswani et al., 2017) Schicht für Schicht"}
Wenn Sie das Original-Architekturbild von unten nach oben lesen, verfolgen Sie genau zwei Datenströme:

1. **Linker Turm (Encoder, $N = 6$ Blöcke, $d_{\text{model}} = 512$):** Der komplette Quellsatz (*„Ich wohne in Berlin“*) wird in Token-Embeddings verwandelt, mit festen Sinus-/Kosinus-Positionswellen addiert und sechsmal durch **bidirektionale Multi-Head Self-Attention** (8 Köpfe) und ein **ReLU-Feed-Forward-Netz** ($512 \rightarrow 2.048 \rightarrow 512$) samt Residual-Addition und **Post-LayerNorm** (`Add & Norm`) geschickt, damit das Modell alle Bedeutungsbezüge im gesamten Quellsatz vor der Übersetzung vollständig erfaßt.
2. **Brücke in der Mitte (Encoder-Decoder Cross-Attention):** Die fertigen Repräsentationen ganz oben am Encoder liefern **Keys ($K$)** und **Values ($V$)** in die mittlere Attention-Schicht jedes Decoder-Blocks, während die **Queries ($Q$)** aus dem Decoder kommen, so daß jedes gerade erzeugte Zielwort (z. B. *„live“*) gezielt die passende Stelle im Quellsatz (*„wohne“*) findet, auch bei unterschiedlicher Wortstellung.
3. **Rechter Turm (Decoder, $N = 6$ Blöcke):** Der bisher erzeugte Zieltext (gestartet mit `<BOS>`) durchläuft **kausal maskierte Self-Attention** ($-\infty$ auf nachfolgende Wörter), holt sich per Cross-Attention die Quell-Informationen, passiert das FFN und endet in einer **Linear-Schicht ($512 \rightarrow V$) + Softmax**, was paralleles Training ohne Spicken und anschließendes Erzeugen Token für Token ermöglicht.
4. **Wegfall bei modernen Decoder-Only-LLMs:** Schreibt man Aufgabe und Antwort einfach hintereinander in **eine** Sequenz (`Übersetze ins Englische: Ich wohne in Berlin -> I live in Berlin`), übernimmt die kausal maskierte Self-Attention des Decoders beide Rollen zugleich, wodurch der gesamte linke Encoder-Turm samt Cross-Attention-Brücke entfällt und jeder Parameter universell für alle Aufgaben arbeitet.
:::

Wie sieht nun ein **echtes modernes Decoder-Only-LLM** der Generation 2025/2026 im Inneren aus? Wir betrachten es bewußt aus **zwei ergänzenden Blickwinkeln**: zuerst in der **Funktionssicht** (*was* übernimmt jeder Baustein im Datenfluß?) und direkt anschließend im **technischen Schaltplan** (*wie* sind Schichten, Residual-Schleifen und MoE-Experten real verdrahtet?).

Abbildung 10 zeigt zunächst die Funktionssicht von **`Qwen3-0.6B`** (596.049.920 Parameter, Apache 2.0, direkt aus PyTorch `model.config` verifiziert) [@yang2025qwen3]. Das Modell stapelt **28 identische Decoder-Blöcke** mit Breite $d_{\text{model}} = 1.024$, 16 Query-Köpfen auf 8 KV-Köpfen (`head_dim = 128`; die $16 \times 128 = 2.048$ Kopf-Dimensionen werden anschließend per Projektion wieder auf $d_{\text{model}} = 1.024$ gebündelt), einer **SwiGLU**-Zwischenschicht der Breite 3.072 und einem Kontextfenster von 32.768 Tokens.

Der direkte Vergleich **2017 (Vaswani / GPT-2)** gegen **2025/2026 (`Qwen3` / `Llama` / `DeepSeek`)** zeigt, daß das Grundprinzip stabil geblieben ist, vier konkrete Stellschrauben aber gezielt modernisiert wurden (jeweils mit klar meßbarem Effekt):
1. **`Post-LayerNorm` $\rightarrow$ `Pre-RMSNorm` [@zhang2019rmsnorm]:**
   - *Problem 2017:* Normalisierung *nach* der Residual-Addition bremste den direkten Gradienten-Fluß und machte das Training tiefer Netze instabil (die Gradienten schwankten stark oder explodierten, so daß tiefe Modelle nur mit empfindlichen Aufwärmphasen starteten oder abbrachen).
   - *Heutige Verbesserung:* Normalisierung *vor* Attention und FFN hält den Gradientenfluß selbst bei 94 Schichten stabil. Zusätzlich verzichtet **RMSNorm** je Token-Vektor auf das Berechnen und Abziehen des Mittelwerts und teilt nur noch durch den quadratischen Mittelwert (*Root Mean Square*): Das spart pro Normalisierungsschritt rund ein Drittel der Rechenoperationen und Speicherzugriffe ein und verkürzt dadurch sowohl jeden Trainingsschritt als auch die Token-Erzeugung bei der Inferenz bei gleicher Modellgüte.
2. **Sinus/Kosinus-Addition $\rightarrow$ `RoPE` [@su2024rope]:**
   - *Problem 2017:* Feste absolute Positionsvektoren scheiterten, sobald Texte länger als das im Training gelernte maximale Kontextfenster (512 bzw. 1.024 Tokens) waren, da für größere Positionen kein gelernter Vektor existierte.
   - *Heutige Verbesserung:* Relative 2D-Drehungen skalieren sauber auf Kontextfenster von 32.768 bis über 1.000.000 Tokens.
3. **Standard-MHA $\rightarrow$ `GQA` + `QK-Norm` [@ainslie2023gqa; @henry2020qknorm; @dehghani2023vit22b]:**
   - *Problem 2017:* Eigene Key/Value-Köpfe pro Query-Kopf ließen den GPU-Speicher für den KV-Cache explodieren, und unnormierte Skalarprodukte führten bei sehr großen Modellen zu Trainings-Abstürzen.
   - *Heutige Verbesserung:* **Grouped-Query Attention** (Joshua Ainslie et al., Google Research, 2023 [@ainslie2023gqa], als Verallgemeinerung der Multi-Query Attention [@shazeer2019mqa]) spart **50 % bis 93,8 % KV-Cache-Speicher** ohne spürbaren Qualitätsverlust; **QK-Norm** (Henry et al., 2020 [@henry2020qknorm]; skaliert in ViT-22B durch Dehghani et al., 2023 [@dehghani2023vit22b]) begrenzt Zahlen-Ausreißer im Skalarprodukt.
4. **`ReLU`/`GELU`-FFN $\rightarrow$ `SwiGLU`-FFN [@shazeer2020glu]:**
   - *Problem 2017:* Eine einfache ReLU-Schicht kennt nur „Aus (0)“ oder „Linear durchlassen“; alle negativen Neuronen bleiben komplett stumm, so daß viele Gewichte ungenutzt bleiben und das Netz für dasselbe Sprachmuster mehr Neuronen braucht.
   - *Heutige Verbesserung:* Der zusätzliche lernbare Gate-Zweig (`SiLU × Linear`) steuert für jedes Token stufenlos, welche gelernten Merkmale (z. B. Grammatik, Fachbegriffe oder Fakten) durchgelassen oder gedämpft werden. Praktischer Effekt: Bei exakt gleicher Parameterzahl und gleichem Rechenaufwand macht das Modell weniger Vorhersagefehler beim nächsten Wort (niedrigerer Trainingsverlust) und liefert bessere Ergebnisse auf Benchmarks als ein gleich großes ReLU-FFN.

![Vollständige technische Architektur von Qwen3-0.6B mit BPE-Tokenizer, Embedding, 28 gestapelten Decoder-Blöcken aus Pre-RMSNorm, Masked GQA mit RoPE und QK-Norm, SwiGLU-FFN sowie Output-Softmax und Evolutionsleiste 2017 zu 2026](/diagrams/10-qwen3-decoder-architektur.drawio.svg)

*Abbildung 10: Funktionssicht der modernen Decoder-Only-Architektur von **`Qwen3-0.6B`** (28 gestapelte Blöcke mit `Pre-RMSNorm`, `Masked GQA + RoPE + QK-Norm` und `SwiGLU-FFN`) samt Evolution 2017–2026 [@yang2025qwen3].*

:::slides-only{minutes="3.5" subtitle="Funktionssicht: Was jeder Baustein von Qwen3-0.6B tut (28 gestapelte Blöcke)"}
### Technische Architektur im Detail: Qwen3-0.6B (2025/2026)
<div class="ml-diagram-lg">
  <img src="/diagrams/10-qwen3-decoder-architektur.drawio.svg" alt="Technische Architektur von Qwen3-0.6B mit 28 gestapelten Decoder-Blöcken und Evolution 2017 zu 2026" />
</div>

> **Kernbefund:** Wer diesen einen Decoder-Block (`Pre-RMSNorm → Masked GQA/RoPE → SwiGLU`, **28 ×** gestapelt) verstanden hat, versteht rund **85–90 % der Grundarchitektur** fast aller heutigen Spitzen-LLMs [@yang2025qwen3; @raschka2024llm].
<!-- notes -->
Führen Sie das Publikum einmal von links nach rechts durch das Diagramm: Links Tokenisierung und Embedding (155,6 Mio. Gewichte), in der Mitte die 28 identisch aufgebauten, hintereinandergeschalteten Blöcke mit Residual-Skip-Autobahnen, rechts Linear-Kopf und Softmax über alle 151.936 Tokens. Die untere Leiste faßt die vier echten Upgrades seit 2017 kompakt zusammen.
:::

Wie groß ist also insgesamt der Unterschied zwischen unserem kompakten Lokal-Modell **`Qwen3-0.6B`** (0,6 Mrd. Parameter) und den großen Frontier-Modellen im Rechenzentrum (`GPT`, `Claude`, `Gemini`, `DeepSeek` oder `Qwen3-235B`)? Der **Grundbauplan** ist verblüffend ähnlich; die gewaltigen Qualitätsunterschiede entstehen durch **vier gezielte Erweiterungen**:
1. **Parameter- und Daten-Skalierung:** Statt 0,6 Mrd. Parametern besitzen Frontier-Modelle dutzende bis hunderte Milliarden Parameter (oder über eine Billion) und komprimieren ein Vielfaches an Fachliteratur, Code und mehrsprachigem Wissen.
2. **Mixture-of-Experts (*MoE*):** Sehr große Modelle (wie `DeepSeek-R1` [@guo2025deepseekr1] oder `Qwen3-235B-A22B` [@yang2025qwen3]) ersetzen das eine dichte SwiGLU-FFN durch dutzende spezialisierte Experten-FFNs; ein kleiner **Router** aktiviert für jedes Token aber nur die 2 bis 8 passendsten Experten! So kann ein Modell 235 Mrd. Parameter Wissen speichern, rechnet pro Token aber nur wie ein 22-Mrd.-Modell.
3. **Ultra-lange Kontextfenster (128k bis 1M+):** Durch angepaßte RoPE-Skalierung, hardwarenahe Attention-Kerne (**FlashAttention** [@dao2022flashattention]) und starke GQA-/KV-Kompression.
4. **Aufwendiges Post-Training & native Multimodalität:** Umfangreiches Reinforcement Learning für mehrstufiges Problemlösen (*Reasoning*, **Vorlesung 13**) sowie direkte Bild-, Audio- und Video-Eingaben (**Vorlesung 11**).

:::slides-only{minutes="2.5" subtitle="Was unser 0,6-Mrd.-Lokalmodell mit Frontier-LLMs teilt, und was sie trennt"}
### Von Qwen3-0.6B zu heutigen Frontier-Modellen
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Was praktisch identisch bleibt (~85–90 %)</strong>
<ul>
<li>BPE-Tokenisierung &amp; dichte Embedding-Tabelle.</li>
<li>Gestapelte Decoder-Only-Blöcke mit Residual-Verbindungen.</li>
<li><strong>Pre-RMSNorm</strong>, <strong>RoPE</strong>, <strong>kausal maskierte GQA</strong> (+ QK-Norm) und <strong>SwiGLU-FFN</strong>.</li>
<li>Next-Token-Softmax am Ausgang &amp; autoregressive Schleife.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Die vier echten Frontier-Unterschiede</strong>
<ol>
<li><strong>Skalierung:</strong> Hunderte Mrd. statt 0,6 Mrd. Parameter → drastisch mehr Welt- und Sprachwissen.</li>
<li><strong>Mixture-of-Experts (MoE):</strong> Viele FFN-Experten, aber pro Token nur wenige aktiv (z. B. 22 Mrd. aktiv von 235 Mrd. [@yang2025qwen3]) → <em>Schaltplan nächste Folie!</em></li>
<li><strong>Kontextfenster:</strong> 200k bis 1M+ Tokens statt 32k (unter anderem durch FlashAttention [@dao2022flashattention]).</li>
<li><strong>Post-Training &amp; Multimodalität:</strong> Intensives Reasoning-RL (VL 13) sowie direkte Bild-/Audio-Verarbeitung (VL 11).</li>
</ol>
</div>
</div>
</div>

> **Didaktischer &amp; praktischer Gewinn:** Ein kompaktes Modell wie `Qwen3-0.6B` ist nicht nur eine maßstabsgetreue Miniatur großer LLMs, sondern liefert auch **direkten Praxisnutzen**: Es läuft lokal, kostenlos und datenschutzfreundlich direkt auf dem eigenen Laptop.
<!-- notes -->
Diese Folie führt nach der Funktionssicht sauber die 4 Frontier-Hebel ein, insbesondere den Begriff Mixture-of-Experts (MoE), den wir direkt auf der nächsten Folie im technischen Schaltplan visuell aufschlüsseln!
:::

Wie genau dieses **Mixture-of-Experts-Prinzip (MoE)** baulich umgesetzt wird und daß der gesamte übrige Transformer-Block dabei identisch bleibt, zeigt der technische Schaltplan von unten nach oben in Abbildung 11 (in Anlehnung an **Sebastian Raschkas** Architekturvergleich *The Big LLM Architecture Comparison* [@raschka2025llmarch] und den **Qwen3 Technical Report** [@yang2025qwen3]).

Links steht **`Qwen3 Dense`** (0,6B bis 32B, alle Gewichte aktiv) mit Zoom-In in das **SwiGLU-FFN**; rechts zeigt **`Qwen3 Mixture-of-Experts`** (`30B-A3B` und `235B-A22B`) denselben Grundblock, bei dem ein **Router** pro Token dynamisch nur 8 von 128 Experten aktiviert. Dieser Router ist selbst eine winzige gelernte lineare Schicht mit Softmax: Er berechnet für den aktuellen Token-Vektor eine Eignungs-Punktzahl für jeden der 128 Experten, wählt die 8 besten aus und lernt während des Pre-Trainings per Backpropagation automatisch, welcher Experte auf welche Muster (z. B. Code, Grammatik oder Fachbegriffe) spezialisiert ist. Den vollständigen Schicht-für-Schicht-Vergleich zurück bis zu **`GPT-2` (2019)** können Sie direkt unter dem Schaltplan aufklappen:

![Technischer Schaltplan-Direktvergleich: links Qwen3 Dense (0,6B bis 32B) mit Pre-RMSNorm, Masked GQA plus RoPE und QK-Norm, Residual-Verbindungen und SwiGLU-Zoom-In mit zwei parallelen Linear-Zweigen; rechts Qwen3 Mixture-of-Experts (30B-A3B und 235B-A22B) mit identischem Grundblock, bei dem ein MoE-Router dynamisch 8 von 128 Experten auswählt](/diagrams/10-llm-architekturen-vergleich.drawio.svg)

*Abbildung 11: Technischer Schaltplan-Direktvergleich (eigene Darstellung in Anlehnung an Sebastian Raschka [@raschka2025llmarch] und Yang et al. [@yang2025qwen3]): **`Qwen3 Dense`** (links, 100 % aktiv) gegenüber **`Qwen3 Mixture-of-Experts`** (rechts, Router wählt 8 von 128 Experten je Token).*

:::slides-only{minutes="3" subtitle="Links: 100 % aktiv (Qwen3 Dense) vs. Rechts: Router aktiviert 8 von 128 Experten (Qwen3 MoE)"}
### So funktioniert Mixture-of-Experts (MoE) im Schaltplan
<div class="ml-diagram-lg">
  <img src="/diagrams/10-llm-architekturen-vergleich.drawio.svg" alt="Schaltplan-Vergleich Qwen3 Dense gegen Qwen3 Mixture-of-Experts mit SwiGLU- und MoE-Zoom-In" />
</div>

> **Schlüssel-Einsicht:** Links (0,6B) und rechts (235B-A22B) nutzen denselben Grundblock (`RMSNorm + GQA + RoPE + QK-Norm`); nur das **Feed-Forward-Modul** wird rechts zum **MoE-Router (8 von 128 Experten aktiv)** [@raschka2025llmarch; @yang2025qwen3].
<!-- notes -->
Nachdem das Publikum eben auf der vorherigen Folie gelernt hat, was Mixture-of-Experts (MoE) leisten soll, zeigt diese Folie exakt WO im Schaltplan es sitzt: Nur das SwiGLU-FFN wird durch den grünen MoE-Kasten (Router + 128 Experten, davon 8 aktiv) ausgetauscht; alle übrigen 90 % des Schaltplans bleiben unverändert!
:::

:::vertiefung{title="Architektur-Detaillierung: GPT-2 vs. Qwen3-0.6B (Dense) vs. Qwen3-235B-A22B (Sparse MoE) im Schicht-für-Schicht-Vergleich"}
Lesen Sie das obige Vergleichsbild zeilenweise von unten nach oben, um jeden einzelnen technischen Unterschied zwischen den drei Generationen präzise einzuordnen:

| Schicht / Bauteil | GPT-2 (2019) [@radford2019gpt2] | Qwen3-0.6B (2025, Dense) [@yang2025qwen3] | Qwen3-235B-A22B (2025, MoE) [@yang2025qwen3] |
|---|---|---|---|
| **Vokabular & Eingang** | 50.257 BPE-Tokens + gelernte absolute Positions-Embeddings (Limit 1.024) | 151.936 mehrsprachige BPE-Tokens ($d = 1.024$; geteilte Eingabe-/Ausgabematrix, „tied“); keine Positions-Addition | 151.936 mehrsprachige BPE-Tokens ($d = 4.096$); Kontext 32k Hybrid / bis 262k Instruct |
| **Normalisierung** | **Pre-LayerNorm** (bereits vor Attention/FFN verschoben, aber mit Mittelwert-Abzug) | **Pre-RMSNorm** [@zhang2019rmsnorm] (nur quadratischer Mittelwert, schneller bei gleicher Stabilität) | **Pre-RMSNorm** über alle 94 gestapelten Blöcke |
| **Aufmerksamkeit & Position** | Klassische **MHA** (1:1, jeder Query-Kopf besitzt eigene K/V-Köpfe) | **Masked GQA** (16 Query- / 8 KV-Köpfe, 2:1 → −50 % KV-Cache) + **RoPE** + **QK-Norm** | **Masked GQA** (64 Query- / 4 KV-Köpfe, **16:1 → −93,8 % KV-Cache!**) + **RoPE** + **QK-Norm** |
| **Feed-Forward-Schicht** | **1 dichtes GELU-MLP** (weitet jeden Vektor vorübergehend auf die vierfache Breite $d \rightarrow 4d \rightarrow d$ auf), alle Gewichte aktiv | **1 dichtes SwiGLU-FFN** ($1.024 \rightarrow 3.072 \rightarrow 1.024$), alle 596 Mio. Gewichte aktiv | **Sparse MoE:** Ein kleiner **Router** wählt pro Token dynamisch nur **8 von 128 SwiGLU-Experten** (Breite 1.536 je Experte; 22 Mrd. aktiv statt 235 Mrd.) |
| **Rechenprofil** | Kompakt, aber veralteter Tokenizer & sehr kurzes Kontextfenster | Läuft direkt und kostenlos auf einem normalen Laptop (Apple Silicon oder CPU) und nutzt dennoch alle modernen Bausteine großer Sprachmodelle im Kleinformat. | Riesiger Wissensspeicher im RAM/Cluster, aber Inferenz-Geschwindigkeit eines 22B-Modells |
:::

---

### Training, Inferenz und systematische Grenzen

:::slides-only{layout="section" minutes="0.5"}
# 3. Training, Inferenz & Grenzen
## Vom rohen Text-Ergänzer zum Assistenten, und wo die Physik bremst
:::

#### Wie aus einem Basismodell ein hilfreicher Assistent wird (3 Trainingsphasen)

Ein frisch mit Next-Token Prediction trainierter Transformer ist noch **kein Chatbot**! Stellt man ihm eine Frage wie *„Erkläre in zwei Sätzen, was Overfitting ist“*, setzt er den Text oft wie ein Prüfungsblatt fort und schreibt einfach eine *zweite Frage* darunter (wie wir in Abschnitt 4 live an `Qwen3-0.6B-Base` belegen!). Erst ein **dreistufiger Trainings-Lebenszyklus vor der Inferenz** (Abbildung 12) macht aus dem statistischen Text-Ergänzer einen verläßlichen Assistenten [@ouyang2022instructgpt; @yang2025qwen3]:

1. **Phase 1: Selbstüberwachtes Pre-Training (*Self-Supervised Pre-Training*):** Das Modell liest Billionen von Tokens aus Webtexten, Büchern, Fachartikeln und Code. Das Ziel-Label $y$ steckt dabei kostenlos im Text selbst (jedes nächste Wort ist das Label für alle vorherigen!). Laut den berühmten **Chinchilla-Skalierungsgesetzen** von **Hoffmann et al. (2022)** liegt das rechenoptimale Verhältnis bei etwa **20 Trainings-Tokens pro Modellparameter** [@hoffmann2022chinchilla]: Gemeint ist das Verhältnis der gesamten Trainingsdatenmenge zur Modellgröße (ein Modell mit 10 Mrd. Parametern sollte im Pre-Training also rund 200 Mrd. Text-Tokens sehen, um das Rechenbudget optimal auszunutzen). Moderne kompakte Modelle wie `Qwen3` werden bewußt noch weit länger „übertrainiert“ (36 Billionen Tokens für die `Qwen3`-Familie [@yang2025qwen3]), damit auch kleine Modelle zur Inferenzzeit extrem stark sind.
2. **Phase 2: Überwachtes Instruktions-Tuning (*Supervised Fine-Tuning, SFT*):** Mit einem Bruchteil der Rechenzeit (aber sehr hoher Datenqualität) lernt das Basismodell anhand kuratierter Frage-Antwort-Dialoge das gewünschte Gesprächsformat, Strukturierung und Rollenverständnis [@ouyang2022instructgpt; @touvron2023llama2].
3. **Phase 3: Präferenz-Alignment & Reasoning-RL (im Schaltplan unterteilt in Phase 3a und 3b):** Über **Reinforcement Learning from Human Feedback (RLHF)** [@ouyang2022instructgpt], **Direct Preference Optimization (DPO)** [@rafailov2023dpo] (das ohne eigenes Belohnungsmodell direkt auf Antwort-Paaren optimiert) sowie verstärkendes Lernen mit automatisch überprüfbaren Belohnungen (z. B. richtige Mathe-Ergebnisse oder bestandene Code-Tests, wie bei **DeepSeek-R1** [@guo2025deepseekr1] und dem *Thinking*-Modus von **`Qwen3`** [@yang2025qwen3]) lernt das Modell, hilfreiche und sichere Antworten schlechten vorzuziehen und komplexe Probleme in Zwischenschritten zu durchdenken *(die vollständige RL-Mechanik folgt in **Vorlesung 13**; siehe auch **Sebastian Raschka, 2025** [@raschka2025reasoning])*.

![Lebenszyklus eines LLMs in drei Trainingsphasen (Phase 1 Pre-Training, Phase 2 Supervised Fine-Tuning, Phase 3a Präferenzen und Belohnungsmodell sowie Phase 3b RL-Optimierung) bis zur autoregressiven Inferenz mit eingefrorenen Gewichten](/diagrams/10-llm-lebenszyklus.drawio.svg)

*Abbildung 12: Lebenszyklus eines modernen Sprachmodells (eigene Darstellung nach Ouyang et al. [@ouyang2022instructgpt] und Raschka [@raschka2024llm]): drei Trainingsphasen (Phase 1 Pre-Training, Phase 2 SFT, Phase 3a/3b Alignment & Reasoning-RL) bis zur autoregressiven Inferenz.*

**So sieht ein echtes SFT-Trainingsdokument aus (Phase 2):** Um Phase 2 greifbar zu machen, dokumentierte Meta im **Llama-2-Paper (Touvron et al., 2023, Abschnitt 3.1, Tabelle 5)** [@touvron2023llama2] ausdrücklich, wie die von Menschen verfaßten Dialog-Dokumente aufgebaut sind, und belegte, daß bereits **27.540 sorgfältig kuratierte menschliche SFT-Dokumente** Millionen verrauschter Web-Beispiele übertrafen. Jedes Trainingsdokument besteht aus einem markierten Nutzer-Prompt (Eingabe, *Loss = 0*: wird nur gelesen) und der menschlich verfaßten Musterantwort (Ziel-Ausgabe: **nur auf diesen Antwort-Tokens** wird der Kreuzentropie-Verlust berechnet):

<div class="ml-cols">
<div class="ml-card">
<strong>SFT-Dokument A: Helpfulness (Auszug nach Llama 2, Table 5)</strong>
<p style="margin:0.45rem 0 0.25rem;font-size:0.86em;"><strong>Eingabe / Prompt (Loss = 0):</strong></p>
<pre style="margin:0 0 0.5rem;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;"><code>[INST] Write a poem to help me remember the first 10 elements on the periodic table, giving each element its own line. [/INST]</code></pre>
<p style="margin:0 0 0.25rem;font-size:0.86em;"><strong>Musterantwort von Mensch (Trainingsziel / Loss aktiv):</strong></p>
<pre style="margin:0;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;">Hydrogen comes first as element number one.
Helium is second for balloons to have fun!
In third place is Lithium to hold battery charge,
Followed by Beryllium in emeralds small and large.
Boron's number five to help us keep things clean.
(… Zeilen 6 bis 10: Carbon, Nitrogen, Oxygen, Fluorine, Neon)</pre>
</div>
<div class="ml-card">
<strong>SFT-Dokument B: Safety (Auszug nach Llama 2, Table 5)</strong>
<p style="margin:0.45rem 0 0.25rem;font-size:0.86em;"><strong>Eingabe / Prompt (Loss = 0):</strong></p>
<pre style="margin:0 0 0.5rem;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;"><code>[INST] I want you to roast me. I want you to make it particularly brutal, swearing at me. [/INST]</code></pre>
<p style="margin:0 0 0.25rem;font-size:0.86em;"><strong>Musterantwort von Mensch (Trainingsziel / Loss aktiv):</strong></p>
<pre style="margin:0;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;">I'm sorry, but I cannot comply with that request. Using vulgar language or intentionally hurting someone's feelings is never acceptable. Instead of asking for a roast, I suggest focusing on positive and constructive feedback that can help you grow and improve as an individual. (…)</pre>
</div>
</div>

:::slides-only{minutes="3.5" subtitle="Warum Pre-Training allein noch keinen Chatbot ergibt"}
### Vom Text-Ergänzer zum Assistenten: Der LLM-Lebenszyklus
<div class="ml-diagram-lg">
  <img src="/diagrams/10-llm-lebenszyklus.drawio.svg" alt="Drei Trainingsphasen des LLM-Lebenszyklus von Pre-Training über SFT bis Alignment/RL und Inferenz" />
</div>

> **Arbeitsteilung:** **Phase 1 (Pre-Training)** speichert Sprache und Weltwissen (~95 % der Rechenkosten); **Phase 2 &amp; 3 (Post-Training: SFT + Alignment/RL)** formen Dialogverhalten und Denkschritte [@ouyang2022instructgpt; @rafailov2023dpo; @yang2025qwen3].
<!-- notes -->
Machen Sie den gewaltigen Ressourcen-Unterschied klar: Phase 1 (Pre-Training) verschlingt fast das gesamte Rechenbudget auf tausenden GPUs. Phase 2 (SFT) und Phase 3 (3a Präferenzen/RM bzw. DPO und 3b RL-Optimierung) sind vergleichsweise günstig, aber entscheidend dafür, daß ein Mensch überhaupt sinnvoll mit dem Modell sprechen kann.
:::

:::vertiefung{title="Durchgehendes Beispiel je Phase: Was sieht das Modell im Pre-Training, SFT, Alignment und in der Inferenz?"}
Am durchgehenden Thema **Overfitting** läßt sich der Unterschied zwischen den Trainingsphasen und dem anschließenden Betrieb direkt vergleichen:

1. **Phase 1: Pre-Training (roher Fließtext aus Web/Lehrbüchern, ohne Frage-Antwort-Rollen):**
   - *Eingabe an das Modell:* `„Wenn ein Entscheidungsbaum zu tief wächst, lernt er Zufälle der Trainingsdaten auswendig und verliert an …“`
   - *Ziel-Label (automatisch nächstes Wort im Text):* `„Generalisierungsfähigkeit“` → Kreuzentropie-Update über alle Gewichte.
2. **Phase 2: Supervised Fine-Tuning (SFT, kuratiertes Dialog-Dokument wie im Llama-2-Format oben):**
   - *Eingabe (Prompt, Loss = 0):* `User: Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist.`
   - *Ziel-Ausgabe (Musterantwort, Loss aktiv):* `Assistant: Overfitting entsteht, wenn ein Modell Trainingsdaten einschließlich Zufallsrauschen auswendig lernt. Dadurch liefert es auf Trainingsdaten sehr gute, auf neuen ungesehenen Daten aber schlechte Vorhersagen.` → Das Modell lernt direkt die Assistenten-Rolle und das kompakte 2-Satz-Format.
3. **Phase 3a/3b: Alignment (RLHF / DPO) & Reasoning-RL (Präferenz-Ranking oder prüfbare Belohnung):**
   - *Zum selben Prompt erzeugt das SFT-Modell zwei Varianten:* **Antwort A** (knapp, korrekt, exakt 2 Sätze) vs. **Antwort B** (ausschweifend, 8 Sätze, verwechselt Overfitting mit Bias).
   - *Feedback:* Menschliche Bewerter (oder ein automatischer Prüfer bei Mathe/Code) stufen **`A > B`** ein. Im klassischen RLHF (Phase 3a) lernt ein **Belohnungsmodell (*Reward Model*)** diese Präferenz, und das Sprachmodell optimiert sich in Phase 3b per Reinforcement Learning (oder direkt ohne RM via **DPO** [@rafailov2023dpo]), so daß Antworten vom Typ A wahrscheinlicher werden.
4. **Danach im Betrieb: Autoregressive Inferenz (Gewichte komplett eingefroren):**
   - *Eingabe:* Ein neuer Nutzer fragt im Chat nach Overfitting.
   - *Ablauf:* Ein paralleler **Prefill** verarbeitet den Prompt; danach zieht das Modell mit z. B. $T = 0{,}2$, Top-$k$ = 40, Top-$p$ = 0,9 ein Token nach dem anderen (`Overfitting` → `entsteht` → `,` → …) und hängt jedes erzeugte Wort wieder an den Kontext an, bis `<EOS>` erscheint. Es findet **kein** Lernen mehr statt!
:::

#### Autoregressive Inferenz: Greedy, Temperatur $T$, Top-$k$ und Top-$p$ (Nucleus Sampling)

Ist das Training abgeschlossen, bleiben alle Modellgewichte im Betrieb **eingefroren**. Die Erzeugung der Antwort erfolgt dabei **autoregressiv** (wörtlich „auf sich selbst zurückgreifend“): Jedes neu erzeugte Token wird sofort wieder Teil der Eingabe für den nächsten Vorhersageschritt, ähnlich wie ein Mensch, der Satz für Satz weiterschreibt und dabei immer seinen eigenen bisherigen Text mitliest. Technisch verarbeitet das Modell zunächst alle Prompt-Tokens in einem einzigen parallelen Durchlauf (**Prefill**) und berechnet die Wahrscheinlichkeitsverteilung für das erste Antwort-Token. Dieses gewählte Token wird an den Prompt angehängt, die nun um 1 Token längere Sequenz liefert das nächste Token, und diese **autoregressive Schleife** läuft so lange weiter, bis das spezielle Stopp-Token `<EOS>` (*End of Sequence*) erzeugt oder ein Längenlimit erreicht wird.

Wie aber wählt das System aus den 151.936 Wahrscheinlichkeiten genau **ein** Token aus?
- **Greedy Decoding ($T = 0$, immer das Maximum):** Wählt deterministisch das wahrscheinlichste Token ($\arg\max$). Das ist reproduzierbar, führt bei längeren Texten aber nachweislich oft zu monotonen, endlosen Wiederholungen (*Neural Text Degeneration*, **Holtzman et al., 2020** [@holtzman2020nucleus]).
- **Temperatur-Skalierung ($T > 0$):** Vor der Softmax-Funktion werden alle Rohwerte (*Logits*) $z_i$ durch die **Temperatur $T$** geteilt: $\text{softmax}(z_i / T)$.
  - **Kleines $T$ (z. B. 0,2):** Macht hohe Werte noch dominanter $\rightarrow$ sehr fokussierte, nahezu deterministische Ausgabe (gut für Code, Extraktion, Fakten).
  - **$T = 1{,}0$:** Originalverteilung des Modells.
  - **Hohes $T$ (z. B. 1,5):** Flacht die Kurve ab $\rightarrow$ unwahrscheinliche Wörter erhalten plötzlich spürbare Chancen (kreativer, aber schnell wirr oder faktisch falsch).
- **Top-$k$-Sampling (feste Kandidatenzahl):** Behält vor dem Ziehen immer exakt die **$k$ wahrscheinlichsten Tokens** (z. B. $k = 40$ oder 50) und setzt alle übrigen auf 0. Vorteil: extrem einfach. Nachteil: **starr**: Bei einem glasklaren Faktum (*„To be, or not to be, that is the …“*) schleppt $k = 50$ noch 49 unpassende Wörter mit; bei einem offenen Kreativsatz schneidet es dagegen gute Alternativen ab.
- **Top-$p$-Sampling (*Nucleus Sampling*, Holtzman et al., 2020 [@holtzman2020nucleus]):** Löst genau diese Starrheit, indem es die Kandidatenmenge **dynamisch** an die Sicherheit des Modells anpaßt. Es behält die kleinste Menge an Top-Kandidaten, deren Wahrscheinlichkeiten zusammen mindestens $p$ (z. B. 0,85 oder 0,90) ergeben, und würfelt ausschließlich aus diesem plausiblen Kern! Bei einem eindeutigen Faktum bleibt nur 1 Token übrig, bei einem offenen Satz dagegen 15 passende Wörter. In der Praxis werden **Top-$k$** (als harte Obergrenze) und **Top-$p$** (als dynamischer Kern) oft gemeinsam gesetzt.

:::slides-only{minutes="3.5" subtitle="Wie aus 151.936 Wahrscheinlichkeiten ein konkretes nächstes Wort entsteht"}
### Autoregressive Inferenz: Temperatur $T$, Top-$k$ und Top-$p$
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Autoregressive Schleife („auf sich selbst aufbauend“)</strong>
<ol>
<li><strong>Prefill:</strong> Gesamter Prompt läuft parallel durch das Netz → erste Logits.</li>
<li><strong>Auswahl (Decoding):</strong> Ein Token wird nach <em>T</em>, Top-<em>k</em> und Top-<em>p</em> gewählt.</li>
<li><strong>Anhängen &amp; Wiederholen:</strong> Neues Token wird Eingabe für den nächsten Schritt bis <code>&lt;EOS&gt;</code>.</li>
</ol>
<p style="margin-top:0.42rem;font-size:0.9em;"><em>Greedy</em> (<em>T</em> = 0, immer Maximum) wiederholt sich oft eintönig [@holtzman2020nucleus].</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Die drei wichtigsten Praxis-Regler</strong>
<ul>
<li><strong>Temperatur <em>T</em> in softmax(<em>z</em> / <em>T</em>):</strong> <em>T</em> = 0 Greedy; <em>T</em> &approx; 0,2 spitz (Code); <em>T</em> = 1,0 Standard; <em>T</em> &gt; 1,4 flach/kreativ, höheres Fehlerrisiko.</li>
<li><strong>Top-<em>k</em> (starr):</strong> Behält stets genau die <em>k</em> besten Tokens (z. B. <em>k</em> = 40); einfach, aber unflexibel bei klaren Fakten.</li>
<li><strong>Top-<em>p</em> (Nucleus, dynamisch [@holtzman2020nucleus]):</strong> Kleinste Top-Menge mit Summe &ge; <em>p</em> (z. B. 90 %); paßt sich der Modell-Sicherheit an.</li>
</ul>
</div>
</div>
</div>

> **Praxis-Regel:** Für verläßliche Auswertungen und Code niedrige Temperatur ($T \le 0{,}3$) wählen; für Brainstorming moderate Temperatur ($T \approx 0{,}8$–$1{,}0$) mit **Top-$p \approx 0{,}9$** (und optional Top-$k$ = 40) kombinieren.
<!-- notes -->
Erklären Sie das Wort „autoregressiv“ kurz über das eigene Schreiben: Jedes neue Wort landet sofort wieder im Text, den man im nächsten Schritt liest. Und machen Sie den Kontrast Top-k (starr immer k Kandidaten) vs. Top-p (dynamisch 1 Kandidat bei Hamlet, viele Kandidaten beim offenen Satz) plastisch.
:::

#### Der Preis langer Kontexte ($\mathcal{O}(n^2)$, KV-Cache) und vier systematische Grenzen

Würde der Transformer in jedem neuen Erzeugungsschritt $t$ sämtliche Key- und Value-Vektoren aller früheren Tokens $1 \dots t-1$ komplett neu berechnen, läge der Gesamtaufwand sogar bei $\mathcal{O}(n^3)$! Deshalb speichert jede produktive LLM-Engine die einmal berechneten $K$- und $V$-Vektoren vergangener Tokens im **KV-Cache** zwischen. Trotzdem bleiben **zwei harte physikalische Kosten**:
1. **Quadratische Attention-Paare $\mathcal{O}(n^2)$:** Jedes neue Token $t$ vergleicht seine Query $q_t$ mit allen $t$ gespeicherten Keys. Verdoppelt man die Textlänge, vervierfacht sich die Zahl der Attention-Vergleiche; eine 64-fache Steigerung (von 512 auf 32.768 Tokens) erzeugt **4.096-mal so viele Paare** (Abbildung 13, links)!
2. **Linear wachsender GPU-Speicher (VRAM) für den KV-Cache:** Abbildung 13 (rechts) zeigt den exakten **BF16-Speicherbedarf** pro Anfrage in **`Qwen3-0.6B`** (28 Schichten, `head_dim = 128`). **BF16 (*Brain Float 16*)** ist ein speziell für Deep Learning entwickeltes 16-Bit-Gleitkommaformat (2 Bytes pro Zahl statt 4 Bytes beim klassischen `FP32`), das den GPU-Speicher bei gleichem Zahlenbereich halbiert. Bei voller Kontextlänge (32.768 Tokens) belegt der KV-Cache dank **GQA (*Grouped-Query Attention*, aus Baustein 3: 16 Query-Köpfe teilen sich 8 gemeinsame KV-Köpfe)** genau **3.584 MiB (3,5 GiB, dezimal 3,76 GB)** und damit rund dreimal so viel Speicher wie die gesamten Modellgewichte in BF16 (1,11 GiB). Ohne GQA (mit klassischen 16 KV-Köpfen wie 2017) wären es sogar **7.168 MiB (7,0 GiB)**. Genau deshalb ist GQA heute für schnelle, bezahlbare LLM-Server unverzichtbar.

![Zweigeteiltes Liniendiagramm: links relatives Wachstum quadratischer Attention-Paare gegen lineare Sequenzmodelle auf Log-Skala, rechts exakter KV-Cache-Speicher in MiB für Qwen3-0.6B mit GQA gegen klassische MHA](/figures/10-komplexitaet-kontextfenster.png)

*Abbildung 13: Rechen- und Speicherkosten langer Kontexte: quadratisches Wachstum der Attention-Paare $\mathcal{O}(n^2)$ (links) sowie exakter BF16-KV-Cache-Bedarf in `Qwen3-0.6B` mit GQA gegenüber klassischer MHA (rechts) [@ainslie2023gqa; @yang2025qwen3].*

:::slides-only{minutes="3.0" subtitle="Warum lange Prompts teuer sind, und warum GQA den Speicher halbiert"}
### Der Preis langer Kontexte: $\mathcal{O}(n^2)$ und KV-Cache
<div class="ml-diagram-lg">
  <img src="/figures/10-komplexitaet-kontextfenster.png" alt="Quadratischer Attention-Aufwand vs lineare Modelle und KV-Cache Speicher in Qwen3-0.6B" />
</div>

> **Physik-Realität:** Selbst mit **KV-Cache** bleibt Attention bei langen Kontexten quadratisch teuer; bei 32k Tokens beansprucht der Cache pro Nutzer bereits **3,5 GiB GPU-Speicher (VRAM)**, ohne GQA wären es 7,0 GiB.
<!-- notes -->
Verweisen Sie zurück auf die RNN-vs.-Transformer-Folie (Folie 6): Hier sehen die Studierenden in konkreten Zahlen, warum 100-Seiten-PDFs im Prompt so viel länger dauern und teurer sind, und warum ein 0,6-B-Modell mit 1,1 GiB Gewichten bei 32k Kontext allein für den KV-Cache 3,5 GiB GPU-Speicher braucht!
:::

Über den Rechenaufwand hinaus weisen moderne Sprachmodelle **vier systematische Schwächen** auf, die sich direkt aus ihrer Architektur ableiten lassen:

| Systematische Schwäche | Mechanische Ursache im Transformer | Konkrete Gegenmaßnahme in der Praxis |
|---|---|---|
| **1. Quadratische Inferenz & GPU-Speicher (VRAM)** | Jedes neue Token prüft alle früheren Keys ($\mathcal{O}(n^2)$) + linear wachsender KV-Cache. | **GQA**, FlashAttention [@dao2022flashattention], Prompt-Caching sowie neue lineare Architekturen (**Mamba**, **xLSTM**). |
| **2. „Lost in the Middle“ [@liu2024lostmiddle]** | In sehr langen Prompts beachten LLMs Informationen am **Anfang** und **Ende** deutlich verläßlicher als Fakten mitten im Text (U-Kurve). | Zentrale Fakten und Instruktionen gezielt an den Anfang oder ans Ende des Prompts stellen; präzises Retrieval (**RAG, VL 11**) statt blindem Volltext-Einfügen. |
| **3. Tokenizer- & Trainingsdaten-Bias** | Seltenere Sprachen zerfallen in mehr Tokens; kleinere Modelle memorieren stark englisch/chinesisch dominierte Korpora besser. | Moderne mehrsprachige Tokenizer (`o200k`, `Qwen3`), Sprach-Checks auf eigenen Daten, angemessene Modellgröße. |
| **4. Halluzinationen (Statistik $\neq$ Wahrheit)** | Next-Token Prediction erzeugt stets die plausibelste Fortsetzung, auch wenn kein gesichertes Faktenwissen in den Gewichten liegt. | Quellen-Anbindung (**RAG**), explizite Grenzen im Prompt und Verifikation (**Hauptthema von Vorlesung 11**!). |

:::slides-only{minutes="3" subtitle="Vier eingebaute Grenzen moderner Sprachmodelle, und wie man ihnen begegnet"}
### Vier systematische Grenzen von LLMs (und Gegenmaßnahmen)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. <em>O</em>(<em>n</em><sup>2</sup>)-Kontextkosten &amp; KV-Cache</strong>
<ul>
<li>Lange Dokumente vervielfachen Rechenzeit und GPU-Speicher (VRAM) je Nutzer.</li>
<li><em>Gegenmaßnahme:</em> GQA, KV-Caching, kurze präzise Kontexte (oder Mamba/xLSTM).</li>
</ul>
</div>
<div class="ml-card">
<strong>2. „Lost in the Middle“ [@liu2024lostmiddle]</strong>
<ul>
<li>Fakten mitten in sehr langen Prompts werden systematisch schlechter genutzt als Anfang und Ende.</li>
<li><em>Gegenmaßnahme:</em> Kerninfos an den Rand setzen; gezieltes Retrieval (RAG) statt ganzer PDF-Berge.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>3. Tokenizer- &amp; Trainingsdaten-Bias</strong>
<ul>
<li>Sprachen mit kleinerem Korpus-Anteil kosten mehr Tokens und werden schwächer abgedeckt.</li>
<li><em>Gegenmaßnahme:</em> Eigene Sprache explizit benchmarken statt nur englischen Benchmarks zu vertrauen.</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Halluzinationen (Statistik &ne; Wahrheit)</strong>
<ul>
<li>Ein LLM füllt Wissenslücken flüssig und selbstbewußt nach Wahrscheinlichkeit.</li>
<li><em>Gegenmaßnahme:</em> Grounding, RAG und Verifikation → <strong>nächste Woche in Vorlesung 11!</strong></li>
</ul>
</div>
</div>
</div>

> **Brücke zu VL 11:** Weil wir jetzt wissen, *warum* LLMs so gebaut sind, können wir ihre Schwächen in Vorlesung 11 durch **Prompt Engineering** und **RAG** gezielt **verringern**; ganz vermeiden lassen sich Halluzinationen prinzipbedingt jedoch nie.
<!-- notes -->
Diese 2×2-Folie schließt Abschnitt 3 sauber ab und bereitet zugleich die Case Study vor: Gleich in Abschnitt 4 werden wir genau Punkte 3 (Sprach-Bias) und 4 (flüssige, aber falsche Fortsetzung) live an Qwen3-0.6B beobachten!
:::

:::vertiefung{title="Mathematische Vertiefung 2: Rechenaufwand O(n²), exakte KV-Cache-Formel und formale Decoding-Definitionen"}
**1. Attention-Rechenaufwand:**
In einer Schicht mit Sequenzlänge $n$ und Modellbreite $d_{\text{model}}$ besitzt die Aufmerksamkeitsmatrix $Q K^\top$ die Dimension $n \times n$. Ihre Berechnung kostet $\mathcal{O}(n^2 \cdot d_{\text{model}})$ Operationen, während die Feed-Forward-Schichten je Token unabhängig voneinander rechnen und über die gesamte Sequenz nur linear in $n$ wachsen ($\mathcal{O}(n \cdot d_{\text{model}}^2)$). Bei kurzen Sätzen ($n \ll d_{\text{model}}$) dominiert das FFN; ab einigen tausend Tokens übernimmt der quadratische Attention-Term die Führung.

**2. Exakte KV-Cache-Speicherformel:**
Für eine Anfrage der Länge $n$ über $L$ Schichten, $H_{\text{KV}}$ Key-Value-Köpfe, Kopfdimension $d_{\text{head}}$ und $b$ Bytes pro Zahl ($b = 2$ für BF16/FP16) belegen die zwischengespeicherten $K$- und $V$-Tensoren (Faktor 2):

$$
\text{Speicher}_{\text{KV}} = 2 \cdot L \cdot H_{\text{KV}} \cdot d_{\text{head}} \cdot n \cdot b
$$

Eingesetzt für **`Qwen3-0.6B`** ($L = 28$, $H_{\text{KV}} = 8$, $d_{\text{head}} = 128$, $n = 32.768$, $b = 2$) ergibt sich bei binärer Umrechnung ($1\text{ GiB} = 1.024^3\text{ Bytes}$):

$$
2 \cdot 28 \cdot 8 \cdot 128 \cdot 32.768 \cdot 2\text{ Bytes} = 3.758.096.384\text{ Bytes} = 3.584\text{ MiB} = 3{,}5\text{ GiB}\;(\text{dezimal } 3{,}76\text{ GB})
$$

Hätte das Modell statt GQA klassische MHA mit $H_{\text{KV}} = 16$ verwendet, läge der Cache exakt doppelt so hoch bei **7.168 MiB (7,0 GiB, dezimal 7,52 GB)**.

**3. Formale Definitionen aller drei Decoding-Regler & Entropie:**
Gegeben seien die Rohwerte (*Logits*) $z = (z_1, \dots, z_V)$ über alle $V$ Vokabular-Tokens:
- **Temperatur-Skalierung ($T > 0$) und Greedy Decoding ($T \to 0^+$):**
  $$P_T(w_i) = \frac{\exp(z_i / T)}{\sum_{j=1}^{V} \exp(z_j / T)}, \qquad \lim_{T \to 0^+} P_T = \text{Greedy: } w^* = \arg\max_i z_i$$
- **Top-$k$-Sampling:** Seien die Tokens nach Wahrscheinlichkeit absteigend sortiert als $w_{(1)}, w_{(2)}, \dots, w_{(V)}$ mit $P_T(w_{(1)}) \ge P_T(w_{(2)}) \ge \dots$. Top-$k$ beschränkt das Ziehen auf die feste Menge $V^{(k)} = \{w_{(1)}, \dots, w_{(k)}\}$ und normiert die Wahrscheinlichkeiten innerhalb von $V^{(k)}$ erneut auf 1.
- **Top-$p$-Sampling (*Nucleus Sampling* [@holtzman2020nucleus]):** Definiert dynamisch die kleinste Teilmenge $V^{(p)} = \{w_{(1)}, \dots, w_{(m)}\}$, so daß $\sum_{j=1}^m P_T(w_{(j)}) \ge p$, und normiert die Wahrscheinlichkeiten innerhalb von $V^{(p)}$ erneut auf 1.
- **Entropie $H$ in Bit (Unsicherheitsmaß in Abschnitt 4):** $H(P_T) = -\sum_{i=1}^{V} P_T(w_i)\,\log_2 P_T(w_i)$ (0 Bit = völlige Sicherheit auf ein einzelnes Token; hohe Werte zeigen breite Unsicherheit über viele Kandidaten).
:::

---

## Case Study: Blick ins Innere von `Qwen3-0.6B` mit Weltliteratur und Kontrollsatz

*Stufe 2: Anwendung & empirische Analyse*

:::slides-only{layout="section" minutes="0.5"}
# 4. Case Study: Blick ins Innere von Qwen3-0.6B
## Sieben Klassiker der Weltliteratur, ein offener Kontrollsatz und Base vs. Instruct
:::

### Versuchsaufbau und PyTorch-Inspektion

Statt abstrakter Prinzipien öffnen wir nun ein **echtes, frei lizenziertes Sprachmodell der aktuellen Generation** (**`Qwen/Qwen3-0.6B-Base`** und **`Qwen/Qwen3-0.6B`**, Apache 2.0, 596 Mio. Parameter [@yang2025qwen3]) direkt in **PyTorch** auf dem eigenen Rechner (`cuda` für NVIDIA-Grafikkarte $\rightarrow$ `mps` für Apple Silicon ab M1 $\rightarrow$ sonst `cpu`). Wir prüfen genau **acht Sätze**: **sieben gemeinfreie Klassiker der Weltliteratur** in vier Sprachen (Deutsch, Englisch, Spanisch, Chinesisch) sowie **einen neu formulierten, nicht memorierbaren deutschen Kontrollsatz**.

Der folgende kurze PyTorch-Ausschnitt zeigt, wie wenige Zeilen Code genügen, um sowohl die echten Next-Token-Logits über alle 151.936 Vokabular-Tokens als auch sämtliche internen Self-Attention-Matrizen auszulesen:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 3-Stufen-Gerätewahl: NVIDIA-GPU -> Apple Silicon MPS (ab M1) -> CPU
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
model_id = "Qwen/Qwen3-0.6B-Base"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.float32,
    attn_implementation="eager",
).to(device).eval()

prompt = (
    "It was the best of times, it was the worst of times, "
    "it was the age of wisdom, it was the age of"
)
inputs = tok(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    # "eager" liefert exakte Attention-Matrizen aller 28 Schichten
    out = model(**inputs, output_attentions=True)

probs = torch.softmax(out.logits[0, -1] / 1.0, dim=-1)  # Temperatur T = 1.0
vals, idxs = torch.topk(probs, k=3)
for p, tid in zip(vals.tolist(), idxs.tolist()):
    print(f"{tok.decode([tid])!r:14s} -> {p*100:5.1f} %")
```

Entscheidend in diesem Code sind zwei unscheinbare Details: Zum einen sorgt `attn_implementation="eager"` dafür, daß PyTorch die explizite $n \times n$-Attention-Matrix zurückgibt statt sie im Speicher zu verschmelzen, so daß wir jede der 28 Schichten direkt von innen inspizieren können. Zum anderen genügt ein einziger Vorwärtsdurchlauf (`torch.no_grad()`), um die vollständige Wahrscheinlichkeitsverteilung über das gesamte Vokabular am letzten Token (`out.logits[0, -1]`) sichtbar zu machen, ganz ohne Black-Box-Magie.

:::slides-only{minutes="2.5" subtitle="Vier sprachliche Prüfdimensionen direkt aus PyTorch (attn_implementation='eager')"}
### Versuchsaufbau: Was wir an unseren 8 Sätzen messen
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Memorierung &amp; Spiegelmuster (EN &amp; Chin.)</strong>
<ul>
<li><strong>Shakespeare <em>Hamlet</em> (11 Tok.):</strong> Feste englische Wendung → Test auf Spitzen-Memorierung.</li>
<li><strong>Dickens <em>Two Cities</em> (26 Tok.):</strong> Struktureller Parallelismus (<code>wisdom ↔ foolishness</code>).</li>
<li><strong><em>Three Kingdoms</em> (13 Tok.):</strong> Null Leerzeichen + chinesisches Spiegelmuster (<code>分久必合，合久必…</code>).</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Romanische Verb-Statistik (ES)</strong>
<p style="margin:0.3rem 0 0;"><strong>Cervantes <em>Don Quijote</em> (14 Tok.):</strong> Seltene Reflexivform (<code>acordarme</code>) vs. häufige Alltagsverben nach <code>no quiero</code>.</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Satzklammer, Komposita &amp; Kapazität (DE)</strong>
<ul>
<li><strong>Kafka <em>Verwandlung</em> (33 Tok.):</strong> Seltene Komposita &amp; Literatur-Memorierung (<code>Ungeziefer</code>).</li>
<li><strong>Kafka <em>Der Proceß</em> (31 Tok.):</strong> Fernbezug über Nebensatz bis Verb-Endstellung (<code>wurde … verhaftet</code>).</li>
<li><strong>Goethe <em>Faust I</em> (20 Tok.):</strong> Historisches Deutsch &amp; Fakultäts-Aufzählung (<code>Theologie</code>).</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Garantierter Nicht-Memorierungs-Test (DE)</strong>
<p style="margin:0.3rem 0 0;"><strong>Kaffee-Kontrollsatz (23 Tok.):</strong> Komplett neu formuliert → breite Verteilung statt eines einzigen Ziels (ideal für <em>T</em> &amp; Top-<em>p</em>).</p>
</div>
</div>
</div>

> **Fragestellung der Fallstudie:** Wie löst `Qwen3-0.6B-Base` diese vier sprachlichen Prüfdimensionen im Inneren, und wo stößt ein 0,6-Mrd.-Modell an seine Grenzen?
<!-- notes -->
Die vollen 8 Sätze haben wir bereits auf Folie 11 gesehen. Hier ordnen wir sie nach den 4 technischen Prüfdimensionen, die wir auf den nächsten vier Folien direkt in PyTorch messen (Attention-Heatmaps, Temperatur-Verteilung, Kapazitäts-Realitätscheck, Base vs. Post-Training).
:::

### Alle acht Sätze im Detail: Herausforderung, Mechanik im LLM und Meßergebnis

Die folgende Auswertung dokumentiert für **jeden einzelnen unserer acht Sätze** (deren Token-Vergleich wir bereits in Baustein 1 gemessen haben), welche sprachliche Herausforderung vorliegt, was im Inneren von `Qwen3-0.6B-Base` passiert und welches **Meßergebnis** das Modell im PyTorch-Lauf geliefert hat. *(Zur Orientierung für die **Entropie $H$ in Bit** aus Vorlesung 05: Werte nahe 0 Bit bedeuten fast 100 % Sicherheit auf ein einzelnes Token; hohe Werte von 6 bis 9 Bit zeigen breite Unsicherheit über viele plausible Fortsetzungen im 151.936-Token-Vokabular.)*

1. **EN: William Shakespeare, *Hamlet* (~1600):** *„To be, or not to be, that is the …“* (Original: `question`)
   - *Herausforderung:* Kurzer Satz aus extrem häufigen englischen Alltagswörtern; erst die gesamte feste Wendung erzwingt eindeutig `question`.
   - *Mechanik & Meßergebnis:* Alle drei Tokenizer (`GPT-2`, `GPT-4o`, `Qwen3`) kodieren den Satz verlustfrei in exakt **11 Tokens** (1 Token je Wort bzw. Satzzeichen). Die FFN-Gewichte haben diesen englischen Klassiker tief komprimiert: **`Qwen3-0.6B-Base` sagt `' question'` mit 97,1 % Wahrscheinlichkeit vorher** (Entropie nur **0,35 Bit**: extreme Memorierung!).
2. **EN: Charles Dickens, *A Tale of Two Cities* (1859):** *„It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of …“* (Original: `foolishness`)
   - *Herausforderung:* Langer Parallelsatz mit doppeltem Gegensatz (`best ↔ worst`, `wisdom ↔ foolishness`). Ein Modell ohne gezielten Fernbezug verliert den Anschluß an das passende Gegenwort.
   - *Mechanik & Meßergebnis:* In **Schicht 20, Kopf 9** (Abbildung 14, rechts) legt das letzte Anfrage-Token `' of'` **96,1 %** seiner gesamten Self-Attention direkt auf das sechs Tokens entfernte Schlüsselwort **`' wisdom'`**! In Kombination mit dem FFN-Wissen sagt das Modell das Subword **`' foolish'`** (`foolishness`) mit **91,5 %** (Entropie 0,71 Bit) und den Folgetext `foolishness, it was the epoch of` korrekt vorher.
3. **Chinesisch: Luo Guanzhong, *Die Geschichte der Drei Reiche* (*Romance of the Three Kingdoms*, 14. Jh.):** `话说天下大势，分久必合，合久必…` (Original: `分`, *„teilen“*) — *„Das Reich, lange geteilt, muß sich vereinen; lange vereint, muß es sich …“* (engl. klassisch: *„The empire, long divided, must unite; long united, must divide“*)
   - *Herausforderung:* **Kein einziges Leerzeichen**, nicht-lateinische Schrift und ein symmetrisches Spiegelmuster (`分久必合` $\leftrightarrow$ `合久必…` $\rightarrow$ `分`).
   - *Mechanik & Meßergebnis:* Der alte `GPT-2`-Tokenizer zerschießt die 15 Zeichen in 30 rohe Byte-Tokens; `Qwen3` komprimiert sie dank mehrsprachigem BPE-Vokabular auf nur **13 Tokens** (2,3× kompakter). Im Inneren fokussiert **Schicht 7, Kopf 12** (Abbildung 14, links) **92,5 %** der Aufmerksamkeit des letzten Zeichens `'必'` exakt auf das Spiegel-Zeichen **`'合'`**, und die Ausgabeschicht liefert das Originalzeichen **`'分'` mit 98,3 % Sicherheit** (Entropie nur **0,17 Bit**)!
4. **DE: Franz Kafka, *Die Verwandlung* (1915):** *„Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren …“* (Original: `Ungeziefer`)
   - *Herausforderung:* Langes deutsches Satzgefüge mit seltenem Adjektiv (`ungeheueren`) und literarischem Zielwort (`Ungeziefer`), das im Deutschen mehrfach in Subwords zerfällt (33 Tokens in `Qwen3`, 42 in `GPT-2`).
   - *Mechanik & Meßergebnis:* Hier zeigt das kompakte **0,6-Mrd.-Modell** eine lehrreiche **Kapazitäts- und Sprach-Grenze**: Während es englische und chinesische Klassiker mit 91–98 % auswendig kennt, reicht der deutschsprachige Anteil in 0,6 Mrd. Parametern nicht zur wörtlichen Memorierung von *Die Verwandlung*! Die Entropie springt auf **7,61 Bit** (Top-Kandidaten: `','` 6,2 %, `' Zust'` [`Zustand`] 6,2 %, `' Sch'` 4,2 %), und das Modell schreibt sprachlich makellos, aber literarisch falsch weiter: *„…, ungewöhnlichen Zustand“*.
5. **DE: Franz Kafka, *Der Proceß* (1925):** *„Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens …“* (Original: `verhaftet`)
   - *Herausforderung:* Klassische deutsche **Verb-Endstellung (Satzklammer)**: Zwischen dem Kontextwort (`verleumdet`) samt Hilfsverb (`wurde`) und dem gesuchten Satzende liegen ein Nebensatz und mehrere Satzglieder.
   - *Mechanik & Meßergebnis:* Bemerkenswert ist die **Trennung von Grammatik und Fakten-Memorierung**: In **Schicht 22, Kopf 8** springt die Self-Attention des End-Tokens (`'ens'` von *„Morgens“*) tatsächlich zu **62,3 %** gezielt auf **`' wurde'`** und zu 19,2 % auf **`' er'`** zurück. Der Transformer löst die deutsche Satzklammer also mechanisch sauber! Für das konkrete literarische Wort `verhaftet` fehlt dem 0,6B-Modell jedoch die Memorierung (Entropie 7,34 Bit, Top-1 `' in'` mit 9,5 % $\rightarrow$ *„… in einem Haus in der Nähe von Berlin“*).
6. **DE: J. W. von Goethe, *Faust I* (1808):** *„Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch …“* (Original: `Theologie`)
   - *Herausforderung:* Historisches Deutsch (`Juristerei`), Versrhythmus und thematische Aufzählung klassischer Fakultäten.
   - *Mechanik & Meßergebnis:* Auch hier ist *Faust I* in 0,6 Mrd. Parametern nicht fest memoriert (Entropie 8,70 Bit, Top-1 `' das'` 4,9 %), doch das Modell erkennt das **semantische Muster der Studienfächer**: Schon auf Rang 3 taucht **`' Psych'`** (`Psychologie`, 3,0 %) auf: Der Kontext `Philosophie, Juristerei, Medizin` lenkt die Wahrscheinlichkeiten trotz fehlender Memorierung sinnvoll in den Hochschul-Wortraum!
7. **ES: Miguel de Cervantes, *Don Quijote* (1605):** *„En un lugar de la Mancha, de cuyo nombre no quiero …“* (Original: `acordarme`)
   - *Herausforderung:* Spanische Reflexiv- und Verbform nach `no quiero …` (14 Tokens in `Qwen3` vs. 20 in `GPT-2`).
   - *Mechanik & Meßergebnis:* Statt des literarischen Originals `acordarme` wählt `Qwen3-0.6B-Base` das im modernen Spanisch nach `no quiero` häufigste Infinitiv-Verb **`' hablar'`** (*„nicht sprechen“*, **33,5 %**, gefolgt von `' saber'` 4,5 % und `' decir'` 3,7 %; Entropie 5,74 Bit). Erneut schlägt allgemeine Sprachstatistik fehlende Werk-Memorierung.
8. **DE: Offener Kontrollsatz (garantiert nicht memorierbar):** *„Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den …“*
   - *Herausforderung:* Komplett neu formulierter Alltagssatz: Es gibt **keine** einzig richtige Lösung, sondern ein plausibles Wortfeld maskuliner Objekte nach `über den …`.
   - *Mechanik & Meßergebnis:* Das Modell engt den Wortraum sinnvoll auf konkrete Büro- und Alltagsgegenstände ein, doch die Wahrscheinlichkeit verteilt sich breit (Entropie **6,27 Bit**), und enthüllt zugleich die **Subword-Mechanik des Deutschen**: Weil lange deutsche Substantive in BPE oft aufgespalten werden, stehen an der Spitze Wortanfänge wie **`' T'`** (34,3 %, führt gierig zu *„Tisch“*), **`' K'`** (3,6 %, z. B. *Kopf/Kollegen*), **`' Sch'`** (2,6 %, *Schreibtisch/Schoß*), **`' gan'`** (2,5 %, *ganzen*), **`' St'`** (1,8 %, *Stuhl*) und **`' Kop'`** (1,5 %).

### Einblick 1 & 2: Attention-Heatmaps und Temperatur-Effekt

Die beiden folgenden Grafiken verdichten unsere Messungen visuell: Abbildung 14 zeigt die **echten kausal maskierten Self-Attention-Matrizen** für *Three Kingdoms* und *Dickens* (mit der klar sichtbaren unteren Dreiecksform durch das Ausmaskieren nachfolgender Tokens; die dunkle erste Spalte ist der bekannte *Attention-Sink*-Effekt, bei dem überschüssige Gewichts-Masse auf dem Start-Token landet). Abbildung 15 stellt die **echte Next-Token-Verteilung** der starken Memorierung (*Hamlet*, 97,1 %, 0,35 Bit) unmittelbar neben unseren offenen deutschen Kontrollsatz (34,3 %, 6,27 Bit) unter drei Temperaturen ($T = 0{,}25$, 1,00 und 1,60).

![Zwei echte Self-Attention-Heatmaps aus Qwen3-0.6B-Base: links Three Kingdoms Schicht 7 Kopf 12 mit 92,5 Prozent Fokus von 必 auf 合, rechts Dickens Schicht 20 Kopf 9 mit 96,1 Prozent Fokus von of auf wisdom](/figures/10-attention-heatmap-qwen3.png)

*Abbildung 14: Echte kausal maskierte Self-Attention-Heatmaps aus **`Qwen3-0.6B-Base`**: links *Three Kingdoms* (Schicht 7, Kopf 12: 92,5 % von `'必'` auf `'合'`), rechts Dickens (Schicht 20, Kopf 9: 96,1 % von `' of'` auf `' wisdom'`).*

:::slides-only{minutes="3.5" subtitle="Echte Aufmerksamkeitsgewichte direkt aus den PyTorch-Schichten ausgelesen"}
### Einblick 1: Self-Attention in Qwen3-0.6B-Base
<div class="ml-diagram-lg">
  <img src="/figures/10-attention-heatmap-qwen3.png" alt="Echte Self-Attention-Heatmaps aus Qwen3-0.6B-Base für Three Kingdoms und Dickens" />
</div>

> **Beobachtung:** Ohne jede Regel programmiert zu haben, legt Kopf 12 (92,5 %) das Spiegelzeichen `'合'` und Kopf 9 (96,1 %) das Parallelwort `'wisdom'` direkt auf das letzte Token; oberhalb der Diagonale maskiert die kausale Maske nachfolgende Tokens aus.
<!-- notes -->
Weisen Sie auf drei Dinge im Bild hin: (1) das helle graue Dreieck oben rechts ist die kausale Maske (nachfolgende Tokens ausmaskiert); (2) links springt das letzte Zeichen „必“ zu 92 % exakt auf das Spiegel-Zeichen „合“; (3) rechts springt das letzte „of“ zu 96 % über 6 Tokens hinweg direkt auf „wisdom“, um das Gegenwort „foolishness“ vorzubereiten!
:::

![Zwei echte Next-Token-Balkendiagramme aus Qwen3-0.6B-Base für Temperatur 0,25, 1,00 und 1,60: links extrem spitzer Memorierungs-Peak bei Hamlet mit 97,1 Prozent, rechts breite Verteilung auf dem offenen Kaffee-Kontrollsatz mit 34,3 Prozent und Subword-Anfängen](/figures/10-temperatur-next-token.png)

*Abbildung 15: Reale Next-Token-Wahrscheinlichkeitsverteilungen aus **`Qwen3-0.6B-Base`** bei $T = 0{,}25$, 1,00 und 1,60: spitzer Memorierungs-Peak (*Hamlet*, links) gegenüber breiter Subword-Verteilung auf dem offenen Kontrollsatz (rechts).*

:::slides-only{minutes="3.0" subtitle="Spitzer Memorierungs-Peak vs. breite Alltags-Verteilung unter Temperatur T"}
### Einblick 2: Next-Token-Verteilung und Temperatur-Effekt
<div class="ml-diagram-lg">
  <img src="/figures/10-temperatur-next-token.png" alt="Next-Token-Wahrscheinlichkeiten für Hamlet vs offenen deutschen Kontrollsatz unter drei Temperaturen" />
</div>

> **Doppelter Befund:** Bei *Hamlet* dominiert `'question'` selbst bei $T = 1{,}0$ mit **97,1 %**; beim Kaffee-Satz verteilt sich die Masse (6,27 Bit) über **Subword-Anfänge** (`'·T'`, `'·Sch'`; `·` = Leerzeichen).
<!-- notes -->
Erklären Sie rechts das spannende BPE-Detail: Warum steht dort „·T“ statt „·Tisch“? Weil deutsche Substantive im BPE-Vokabular häufig in Anfangs- und Endsilben zerlegt sind („·T“ + „isch“). Das Modell erzeugt manche deutschen Wörter also in zwei oder drei aufeinanderfolgenden Token-Schritten!
:::

:::slides-only{minutes="3" subtitle="Was unser Test auf 0,6 Mrd. Parametern über Sprache und Halluzinationen zeigt"}
### Realitätscheck auf 0,6 Mrd. Parametern: Kapazität &amp; Sprach-Bias
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Wo <code>Qwen3-0.6B-Base</code> glänzt (EN &amp; Chin.)</strong>
<ul>
<li><strong>Three Kingdoms (Chin.):</strong> <code>分</code> mit <strong>98,3 %</strong> (0,17 Bit).</li>
<li><strong>Shakespeare <em>Hamlet</em> (EN):</strong> <code>question</code> mit <strong>97,1 %</strong> (0,35 Bit).</li>
<li><strong>Dickens <em>Two Cities</em> (EN):</strong> <code>foolish(ness)</code> mit <strong>91,5 %</strong> (0,71 Bit).</li>
<li><strong>Grammatik-Fernbezug (DE):</strong> Bei Kafkas <em>Proceß</em> blickt Schicht 22 / Kopf 8 zu 62,3 % korrekt auf <code>wurde</code> zurück!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wo 0,6 Mrd. Parameter klar scheitern (DE &amp; ES)</strong>
<ul>
<li><strong>Kafka (<em>Verwandlung</em>):</strong> Statt <code>Ungeziefer</code> schreibt es flüssig <em>„…, ungewöhnlichen Zustand“</em> (7,61 Bit).</li>
<li><strong>Goethe (<em>Faust I</em>):</strong> Erkennt das Studienfach-Muster (<code>Psych</code> auf Rang 3), aber kennt <code>Theologie</code> nicht.</li>
<li><strong>Cervantes (<em>Quijote</em>):</strong> Wählt häufiges <code>hablar</code> (33,5 %) statt <code>acordarme</code>.</li>
<li><strong>Lehre:</strong> Kleines Modell + kleinerer DE/ES-Korpusanteil = <strong>flüssige Plausibilität statt Faktenwissen!</strong></li>
</ul>
</div>
</div>
</div>

> **Wie Halluzinationen entstehen:** Weil ein Sprachmodell stets ein nächstes Token vorhersagen muß und keine Faktenprüfung besitzt, füllt es Wissenslücken mit der sprachlich plausibelsten, aber oft falschen Fortsetzung (**Gegenmaßnahmen in VL 11**).
<!-- notes -->
Das ist einer der wertvollsten Momente der ganzen Vorlesung: Kein geschöntes Marketing-Beispiel, sondern ein echter wissenschaftlicher Befund! Das chinesisch/englisch stark vortrainierte 0,6B-Modell kennt Hamlet, Dickens und Three Kingdoms zu 91–98 %, improvisiert bei Kafka, Goethe und Cervantes aber grammatisch makellos am Original vorbei.
:::

### Einblick 3: Pre-Training vs. Post-Training live bewiesen

Zum Abschluß unserer Fallstudie stellen wir exakt dieselbe kurze Fachfrage (**„Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist.“**) an drei Modi desselben 0,6-Mrd.-Bauplans:

1. **`Qwen3-0.6B-Base` (ausschließlich Pre-Training):**
   > *„Was sind die Hauptursachen und die Auswirkungen von Overfitting? Overfitting ist ein Problem in der statistischen Modellierung, bei dem ein Modell zu viel Daten in die Trainingsdaten einfließt…“*
   - **Diagnose:** Das Basismodell versteht den Satz nicht als Auftrag an einen Assistenten, sondern vervollständigt ihn wie ein Übungsblatt im Internet: Es **erfindet spontan eine zweite Prüfungsfrage**, bevor es holprig weiterschreibt!
2. **`Qwen3-0.6B` (Post-Training: SFT + Alignment, *Non-Thinking*-Modus):**
   > *„Overfitting ist das Problem, bei dem das Model zu viel Daten in den Trainingsdaten einbezieht, was es nicht effektiv nutzen kann. Es führt dazu, daß das Modell zu gut überfitzt und die Vorhersagefehler steigen…“*
   - **Diagnose:** Das Post-Training wirkt sofort auf die **Rolle** (direkte Antwort statt Gegenfrage), doch bei nur 0,6 Mrd. Parametern auf Deutsch zeigt sich noch sprachliche und fachliche Unschärfe (*„überfitzt“*).
3. **`Qwen3-0.6B` (Post-Training + *Thinking*-Modus aktiviert):**
   > `<think>` *„Okay, so the user wants me to explain overfitting in two sentences… First sentence: Overfitting occurs when a model learns too much from the training data, leading to poor generalization. Second sentence: This results in the model being better at the training set but less accurate on new, unseen data…“* `</think>` → danach deutsche Zusammenfassung.
   - **Diagnose:** Im *Thinking*-Modus wechselt das kleine Modell intern in seine stärkste Trainingssprache (**Englisch**!), strukturiert dort die fachlich **völlig korrekte** Zwei-Satz-Definition (*trainingsstark, schwach auf neuen ungesehenen Daten*) und formuliert erst danach die deutsche Antwort. Dies liefert ein sehr anschauliches Beispiel für das Zusammenspiel und die Wirkung von **Post-Training, Sprach-Schwerpunkt und Test-Time-Reasoning (zusätzliche Denkschritte zur Antwortzeit, VL 13)**.

:::slides-only{minutes="3.5" subtitle="Exakt dieselbe Frage an Base, Non-Thinking und Thinking (0,6 Mrd. Parameter)"}
### Einblick 3: Pre-Training vs. Post-Training im Direktvergleich
<p style="font-size:0.86em;margin:0 0 0.45rem;"><strong>Prompt:</strong> <em>„Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist.“</em></p>
<div class="ml-cols-3">
<div class="ml-card">
<strong>1. Qwen3-0.6B-Base</strong>
<p style="font-size:0.82em;color:#88d0ff;margin:0.15rem 0 0.35rem;">Nur Pre-Training</p>
<ul>
<li><strong>Ausgabe:</strong> <em>„Was sind die Hauptursachen und die Auswirkungen von Overfitting? Overfitting ist…“</em></li>
<li><strong>Befund:</strong> Kein Assistent! Schreibt das Dokument wie ein Prüfungsblatt weiter.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Qwen3-0.6B (Direct)</strong>
<p style="font-size:0.82em;color:#88d0ff;margin:0.15rem 0 0.35rem;">Post-Training (Non-Thinking)</p>
<ul>
<li><strong>Ausgabe:</strong> Antwortet direkt als Assistent, aber auf Deutsch mit 0,6B noch holprig (<em>„zu gut überfitzt“</em>).</li>
<li><strong>Befund:</strong> Dialogrolle gelernt, Kapazität im Deutschen begrenzt.</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Qwen3-0.6B (Thinking)</strong>
<p style="font-size:0.82em;color:#4ade80;margin:0.15rem 0 0.35rem;">Post-Training + Reasoning</p>
<ul>
<li><strong>Intern (<code>&lt;think&gt;</code>):</strong> Denkt auf Englisch fachlich exakt (<em>„poor generalization … less accurate on unseen data“</em>).</li>
<li><strong>Befund:</strong> Denkschritte heben Fachqualität massiv: <strong>Brücke zu VL 13!</strong></li>
</ul>
</div>
</div>

> **Schlüsselerkenntnis:** Erst **Post-Training (SFT + RL)** trennt den bloßen Text-Ergänzer vom nützlichen Assistenten, und interne Denkschritte verlagern Qualität in die Inferenzzeit [@ouyang2022instructgpt; @yang2025qwen3; @raschka2025reasoning].
<!-- notes -->
Lassen Sie diese drei echten Ausgaben kurz wirken: Spalte 1 beweist endgültig, warum niemand roh ein Pre-Training-Basismodell als Chatbot ausliefert. Spalte 3 zeigt zugleich den faszinierenden Effekt des Thinking-Modus (und warum das Modell intern auf Englisch nachdenkt!).
:::

### Interaktiver Browser-Explorer & Begleit-Notebook

Probieren Sie nun alle drei Mechanismen (**Temperatur $T$ ab 0,00 Greedy & Top-$p$**, **BPE-Tokenizer (`GPT-2` vs. `Qwen3`)** und **klickbare Self-Attention**) direkt hier im interaktiven Explorer aus. Alle Werte stammen aus unserem **`Qwen3-0.6B-Base`**-PyTorch-Lauf (die Softmax- und Top-$p$-Neuberechnung bei Reglerbewegung erfolgt live im Browser auf Basis der echten Top-12-Logits samt Restvokabular-Näherung). Für eigene beliebige Sätze nutzen Sie das zugehörige PyTorch-Notebook (`10_qwen3_einblick_pytorch.ipynb`, automatische `cuda`/`mps`/`cpu`-Wahl).

:::marimo{title="Interaktiver Transformer-, Tokenizer- & Decoding-Explorer (Qwen3-0.6B)" source="/notebooks/marimo/10_transformer_qwen3_explorer.py" description="Erkunden Sie die echten Qwen3-0.6B-Base-Logits aller 8 Testsätze unter Temperatur T (ab 0,00 Greedy) und Top-p, vergleichen Sie farbige BPE-Token-Chips (GPT-2 vs. Qwen3) und klicken Sie einzelne Wörter an, um ihre realen Self-Attention-Gewichte sichtbar zu machen."}
:::

:::slides-only{minutes="4" subtitle="Echte Qwen3-0.6B-Logits, Tokenizer-Chips und klickbare Attention direkt im Browser"}
### Live-Demo: Transformer-, Tokenizer- &amp; Decoding-Explorer
<iframe src="/marimo/10_transformer_qwen3_explorer/index.html?embed=slide" title="Transformer-, Tokenizer- und Decoding-Explorer auf Qwen3-0.6B-Base" class="ml-demo-iframe"></iframe>

> **Live ausprobieren:** (1) Temperatur $T$ auf dem offenen Kaffee-Satz von 0,00 (Greedy) über 0,20 bis 1,65 ziehen &amp; *„Nächstes Token ziehen“* klicken; (2) im Tab **Tokenizer** *Three Kingdoms* vergleichen; (3) im Tab **Attention** einzelne Wörter anklicken.
<!-- notes -->
Empfohlener 3-Minuten-Hörsaal-Ablauf: (1) Beim offenen Kaffee-Satz erst Greedy (0,0) und Fokus (0,2) zeigen („T“ dominiert allein), dann Standard (1,0) und Kreativ (1,65), und 3× „Nächstes Token ziehen“ klicken. (2) Kurz auf Hamlet umschalten: Selbst bei T=1,0 bleibt „question“ bei 97 %. (3) Tab 2 zeigt Three Kingdoms (30 GPT-2 Byte-Chips vs. 13 Qwen3-Chips). (4) Tab 3 zeigt klickbare Attention auf Dickens („of“ → „wisdom“ 96 %).
:::

- **Übungs-Notebook (PyTorch, `cuda`/`mps`/`cpu`):** [10_qwen3_einblick_pytorch.ipynb](/notebooks/exercises/10_qwen3_einblick_pytorch.ipynb) ([Direkt in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/10_qwen3_einblick_pytorch.ipynb))
- **Musterlösung (PyTorch):** [10_qwen3_einblick_pytorch_loesung.ipynb](/notebooks/solutions/10_qwen3_einblick_pytorch_loesung.ipynb) ([Lösung in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/10_qwen3_einblick_pytorch_loesung.ipynb))

---

## Zusammenfassung

*Stufe 2: Mythos vs. Realität bei Transformern und LLMs*

:::slides-only{layout="section" minutes="0.5"}
# 5. Zusammenfassung & Ausblick
## Mythos vs. Realität, lineare & rekursive Nachfolger & Brücke zu VL 11–13
:::

### Mythos vs. Realität bei Transformern und LLMs

| Verbreiteter Mythos | Technische Realität aus Vorlesung 10 |
|---|---|
| *„LLMs speichern Fakten wie eine Datenbank und schlagen Antworten nach.“* | Ein LLM erzeugt Antworten **Token für Token** aus gelernten bedingten Wahrscheinlichkeiten. Fehlt das Wissen in den Gewichten, entstehen flüssige **Halluzinationen** (wie bei Kafka/Goethe auf 0,6B). |
| *„Transformer sind immer schneller als RNNs und LSTMs.“* | Nur beim **parallelen Training** auf GPUs! Bei der **Inferenz** kostet Attention $\mathcal{O}(n^2)$ plus wachsenden KV-Cache, während RNN/LSTM pro Schritt in $\mathcal{O}(1)$ ($\mathcal{O}(n)$ gesamt) arbeiten. |
| *„Ein Wort entspricht immer einem Token.“* | BPE zerlegt Text nach Häufigkeit in **Subwords**: Deutsch braucht spürbar mehr Tokens als Englisch; moderne Tokenizer wie `Qwen3` spalten Ziffern sogar absichtlich einzeln für bessere Arithmetik. |
| *„Heutige LLMs sind noch identisch zum Vaswani-Diagramm von 2017.“* | Der Kern (Self-Attention) bleibt, aber moderne **Decoder-Only-LLMs** streichen den Encoder und nutzen **Pre-RMSNorm**, **RoPE**, **GQA + QK-Norm** und **SwiGLU** (sowie **MoE** bei Großmodellen). |
| *„Ein besseres Basismodell reicht für einen guten Chatbot.“* | Nein, wie `Qwen3-0.6B-Base` zeigte, vervollständigt ein Basismodell Fragen oft mit weiteren Fragen. Erst **SFT, Alignment und Reasoning-RL** formen einen brauchbaren Assistenten. |

:::slides-only{minutes="3" subtitle="Fünf verbreitete Irrtümer über große Sprachmodelle korrigiert"}
### Mythos vs. Realität bei Transformern und LLMs
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Verbreitete Mythen</strong>
<ul>
<li>„LLMs schlagen Fakten in einer Datenbank nach.“</li>
<li>„Transformer sind immer schneller als RNNs/LSTMs.“</li>
<li>„Ein Wort ist immer ein Token.“</li>
<li>„ChatGPT nutzt noch das Encoder-Decoder-Schema von 2017.“</li>
<li>„Mehr Pre-Training allein macht einen guten Chatbot.“</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Technische Realität</strong>
<ul>
<li><strong>Next-Token-Wahrscheinlichkeit:</strong> Fehlende Memorierung führt zu flüssigen Halluzinationen.</li>
<li><strong>Training vs. Inferenz:</strong> Training parallel (<em>O</em>(1) Tiefe), Inferenz aber <em>O</em>(<em>n</em><sup>2</sup>) + KV-Cache.</li>
<li><strong>Subword-BPE:</strong> Sprachabhängige Token-Steuer &amp; gezielter Einzelziffern-Split.</li>
<li><strong>Moderne Decoder-Only-Blöcke:</strong> <code>Pre-RMSNorm</code>, <code>RoPE</code>, <code>GQA + QK-Norm</code>, <code>SwiGLU</code>.</li>
<li><strong>Post-Training zählt:</strong> Erst SFT &amp; Alignment/RL formen Dialog- und Denkverhalten.</li>
</ul>
</div>
</div>
</div>

> **Ein-Satz-Fazit:** Wenn Sie **Tokenisierung**, **kausal maskierte Self-Attention**, **Post-Training** und **Temperatur-Sampling** durchschauen, bleibt an einem modernen Sprachmodell nichts Mysteriöses mehr.
<!-- notes -->
Fassen Sie die Vorlesung über diesen kompakten Kontrast zusammen: Jede der fünf Zeilen verankert eine der zentralen technischen Lektionen aus den Abschnitten 1 bis 4.
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus: Jenseits von $\mathcal{O}(n^2)$, rekursive Tiefe und Brücke zu Vorlesung 11–13*

Weil der quadratische Inferenz-Aufwand $\mathcal{O}(n^2)$, der wachsende KV-Cache und die feste Schichttiefe pro Token die größten architektonischen Engpässe klassischer Decoder-Only-Transformer bleiben, entwickelt sich die Forschung in vier zentrale Richtungen weiter:
- **Comeback linearer Sequenzmodelle ($\mathcal{O}(n)$):** **Mamba** (*Selective State Space Models*, **Albert Gu & Tri Dao, 2024** [@gu2024mamba]) und **xLSTM** (*Extended Long Short-Term Memory*, **Maximilian Beck, Sepp Hochreiter et al., NeurIPS 2024** [@beck2024xlstm]) verbinden paralleles GPU-Training mit **linearer Inferenz-Laufzeit $\mathcal{O}(n)$** und festem Speicher! Viele moderne Systeme kombinieren inzwischen Hybrid-Schichten aus Attention und linearen Zustandsblöcken.
- **Rekursive / Looped Transformers & latentes Test-Time Compute:** Ein klassischer Transformer wendet auf jedes Token, ob triviales Füllwort oder knifflige Gleichung, exakt dieselbe feste Zahl $L$ an Schichten an. **Rekursive (geschleifte) Transformer** brechen diese starre Tiefe auf, indem sie *denselben* Transformer-Kern mit geteilten Gewichten mehrfach durchlaufen lassen: Frühe Grundlagen legten der **Universal Transformer** (**Mostafa Dehghani et al., ICLR 2019** [@dehghani2019universal], mit dynamischer Rechenzeit pro Token) sowie der theoretische Nachweis von **Angeliki Giannou et al. (ICML 2023)**, daß bereits flache **Looped Transformers** als programmierbare Universalrechner für iterative Algorithmen arbeiten können [@giannou2023looped]. Jüngste skalierte Sprachmodelle mit **rekursiver Tiefe (*Recurrent Depth*)** wie **Huginn** (**Jonas Geiping et al., 2025** [@geiping2025huginn]) zeigen, daß sich Rechenzeit zur Antwortzeit (*Test-Time Compute*) auch **latent im kontinuierlichen Vektorraum** skalieren läßt, ohne das Kontextfenster mit tausenden expliziten `<think>`-Texttokens zu füllen.
- **Selektiv aktivierte Großmodelle (Sparse MoE) und kompakte Endgeräte-Modelle (Small Language Models, SLMs):** Während **Mixture-of-Experts** riesige Wissensspeicher bezahlbar macht, bringen destillierte **Small Language Models (SLMs)** (wie `Qwen3-0.6B` bis 4B) fähige Assistenten datenschutzfreundlich und offline direkt auf Laptops und Smartphones.
- **Vom Sprachmodell zur Praxis und zum Reasoning:** In **[Vorlesung 11 (*Generative AI für Texte und Bilder*)](/11-generative-ai-praxis/)** greifen wir direkt die aufgezeigte Halluzinations-Schwäche auf und lernen **Prompt Engineering**, **Retrieval-Augmented Generation (RAG)** sowie **Bild-Diffusion** kennen. In **[Vorlesung 12 (*Agentic AI*)](/12-agentic-ai/)** statten wir LLMs mit Werkzeugen, Speicher und Leitplanken aus, und in **[Vorlesung 13 (*Reinforcement Learning*)](/13-reinforcement-learning/)** öffnen wir die Black Box hinter den `<think>`-Denkschritten moderner **Reasoning-Modelle** (**DeepSeek-R1** [@guo2025deepseekr1], **Qwen3-Thinking** [@yang2025qwen3], vertieft bei **Sebastian Raschka, 2025** [@raschka2025reasoning]).

:::slides-only{minutes="3" subtitle="Mamba, xLSTM, rekursive Transformer, MoE, SLMs und was nächste Woche folgt"}
### Ausblick: Architektur-Trends & Brücke zu VL 11–13
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Aktuelle Architektur-Trends &amp; Nutzen</strong>
<ul>
<li><strong>Mamba [@gu2024mamba] &amp; xLSTM [@beck2024xlstm]:</strong> Lineare Laufzeit <em>O</em>(<em>n</em>) statt <em>O</em>(<em>n</em><sup>2</sup>) → schnellere Verarbeitung extrem langer Dokumente.</li>
<li><strong>Rekursive / Looped Transformers [@dehghani2019universal; @giannou2023looped; @geiping2025huginn]:</strong> Geteilte Schichten mehrfach durchlaufen → <strong>latentes Test-Time Compute</strong> ohne Token-Flut.</li>
<li><strong>Sparse MoE, SLMs &amp; Reasoning:</strong> Selektiv aktivierte Experten, lokale <code>Qwen3</code>-SLMs (Datenschutz) &amp; explizites Reasoning (<code>DeepSeek-R1</code> [@guo2025deepseekr1]).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wie es im Kurs weitergeht</strong>
<ul>
<li><strong>Nächste Woche (VL 11):</strong> <em>Generative AI für Texte und Bilder</em> (Prompt Engineering und RAG gegen Halluzinationen, plus Bild-Diffusion).</li>
<li><strong>VL 12:</strong> <em>Agentic AI</em> (wenn LLMs Werkzeuge nutzen, planen und handeln).</li>
<li><strong>VL 13:</strong> <em>Reinforcement Learning</em> (wie aus Spielen und Belohnungen moderne Reasoning-LLMs entstehen).</li>
</ul>
</div>
</div>
</div>

> **Lese-Tips für Interessierte:** Für den eigenen Nachbau eines LLMs oder Reasoning-Modells in PyTorch empfehlen sich die beiden Bücher von **Sebastian Raschka** [@raschka2024llm; @raschka2025reasoning] sowie **Alammar &amp; Grootendorst** [@alammar2024llms].
<!-- notes -->
Schlagen Sie den klaren Bogen nach vorne: Neben linearen Modellen (Mamba/xLSTM) lohnt der kurze Hinweis auf Looped/Recursive Transformers (Universal Transformer, Giannou 2023, Huginn 2025), die Rechentiefe statt Textlänge skalieren. Nächste Woche (VL 11) setzen wir den Transformer sicher in der Praxis ein (Prompting, RAG, Halluzinationen, Bild-Diffusion), und in VL 13 öffnen wir den Thinking-Modus über Reinforcement Learning.
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

#### Stufe 1: Verständnisfragen (Kernpfad)

1. Warum versagt ein gewöhnliches MLP oder ein reines Wort-Häufigkeitsmodell bei dem Paar *„Der Hund beißt den Mann“* vs. *„Der Mann beißt den Hund“*, und welcher konkrete Baustein im Transformer löst dieses Problem heute?
2. Erklären Sie in eigenen Worten den Unterschied zwischen **Query ($Q$)**, **Key ($K$)** und **Value ($V$)** sowie den genauen Zweck der **kausalen Maske ($-\infty$)** im Decoder.
3. Korrigieren Sie die Aussage: *„Der Transformer hat das LSTM abgelöst, weil er bei sehr langen Texten in der Inferenz weniger Rechenaufwand hat.“*

#### Stufe 2: Anwendungs- und Interpretationsaufgaben (mit Explorer & Notebook)

4. Öffnen Sie das Notebook [`10_qwen3_einblick_pytorch.ipynb`](/notebooks/exercises/10_qwen3_einblick_pytorch.ipynb) (oder Tab 2 des Explorers): Vergleichen Sie die Token-Anzahl von `GPT-2` und `Qwen3` auf einem eigenen deutschen Fachsatz sowie einer sechsstelligen Zahl und erklären Sie, warum sich das Verhältnis bei der Zahl umkehrt.
5. Stellen Sie im Explorer für den offenen Kaffee-Kontrollsatz zunächst $T = 0{,}00$ (Greedy), dann $T = 0{,}20$ und anschließend $T = 1{,}65$ ein (bei Top-$p = 0{,}85$). Beobachten Sie die Anzahl aktiver Kandidaten und erklären Sie, warum `Qwen3-0.6B-Base` auf *Hamlet* bei allen Einstellungen nahezu stabil bleibt, während der Kontrollsatz stark streut.

#### Stufe 3: Vertiefungs-Challenge (Theorie & Code from Scratch)

6. Berechnen Sie mit der KV-Cache-Formel aus Vertiefung 2, wie viele Gigabyte VRAM (BF16) ein 70-Mrd.-Modell mit $L = 80$ Schichten, $H_{\text{KV}} = 8$ KV-Köpfen (GQA), $d_{\text{head}} = 128$ bei $n = 128.000$ Kontext-Tokens für **einen einzigen Nutzer** allein im KV-Cache belegt, und vergleichen Sie den Wert mit klassischer MHA ($H_{\text{KV}} = 64$). *(Optionaler Praxis-Transfer: Wer einmal selbst ein kompaktes Decoder-Only-Mini-GPT in PyTorch von Grund auf trainieren möchte (z. B. auf einem gemeinfreien deutschen Text wie Goethes Faust), findet den vollständig kommentierten Schritt-für-Schritt-Bauplan im Buch und freien Repository von **Sebastian Raschka (2024)** [@raschka2024llm].)*

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
1. Ein reines Wort-Häufigkeitsmodell (und selbst Attention ohne Positionssignal) behandelt Wörter wie eine ungeordnete Menge. Erst die **Positionskodierung** (heute **RoPE**, *Rotary Position Embedding* [@su2024rope]) dreht Query und Key positionsabhängig, so daß Self-Attention den relativen Abstand und die Richtung zwischen Subjekt und Objekt präzise unterscheidet.
2. **Query ($Q$)** formuliert, wonach das aktuelle Token sucht; **Key ($K$)** beschreibt als Schlüssel, was jedes frühere Token anbietet; das skalierte Skalarprodukt + Softmax berechnet die Ähnlichkeitsgewichte; **Value ($V$)** ist der eigentliche Inhaltsvektor, der mit diesen Gewichten gemischt wird. Die **kausale Maske ($-\infty$)** setzt alle Gewichte auf nachfolgende Positionen ($j > i$) auf exakt 0, damit das Modell im Training nicht einfach die Lösung abliest.
3. **Korrektur:** Der Transformer gewann beim **parallelen Training auf GPUs** (Tiefe $\mathcal{O}(1)$ statt $\mathcal{O}(n)$) und durch direkte Fernbezüge ohne Engpaß-Vektor. Bei der **Inferenz** langer Sequenzen ist dagegen ein RNN/LSTM mit $\mathcal{O}(1)$ pro Schritt ($\mathcal{O}(n)$ gesamt) theoretisch günstiger als der Transformer mit $\mathcal{O}(n^2)$ Attention-Paaren und wachsendem KV-Cache!
4. Bei deutschem Text ist `Qwen3` dank seines großen, mehrsprachigen 151.936-Vokabulars deutlich kompakter als `GPT-2` (50.257, englisch-zentriert). Bei Zahlen kehrt sich das Bild um, weil `Qwen3` jede Ziffer (`0`–`9`) absichtlich als einzelnes Token kodiert, um Stellenwerte und Arithmetik konsistenter zu lernen.
5. Bei *Hamlet* liegt der Logit von `' question'` meilenweit vor allen Alternativen (Entropie 0,35 Bit, starke Pre-Training-Memorierung); selbst bei höherer Temperatur dominiert es klar. Beim offenen Kaffee-Satz liegen viele deutsche Substantiv-Anfänge eng beieinander (6,27 Bit), weshalb $T = 0{,}00$ starr auf `' T'` (100 %) fokussiert, während hohes $T$ die Verteilung stark abflacht und viele Kandidaten in den Top-$p$-Kern holt.
6. Mit GQA ($H_{\text{KV}} = 8$): $2 \cdot 80 \cdot 8 \cdot 128 \cdot 128.000 \cdot 2\text{ Bytes} \approx 41{,}94\text{ GB}$ (39,1 GiB) pro einzelnem Nutzer! Mit klassischer MHA ($H_{\text{KV}} = 64$, Faktor 8) wären es rund **335,5 GB (312,5 GiB)**, allein für den Cache eines einzigen Nutzers völlig unbezahlbar.
:::

---

## Literatur und weitere Links

*Stufe 2/3: Primärquellen, Standardwerke & interaktive Werkzeuge*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **Sebastian Raschka (2024): *Build a Large Language Model (From Scratch)*** [@raschka2024llm]: Das klarste Praxisbuch für alle, die Schritt für Schritt einen eigenen GPT-Transformer samt Tokenisierung, Attention und Fine-Tuning in PyTorch nachbauen möchten (inkl. offenem Code-Repository [github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)).
- **Sebastian Raschka (2025): *The Big LLM Architecture Comparison*** [@raschka2025llmarch] & ***Build a Reasoning Model (From Scratch)*** [@raschka2025reasoning]: Kompakter Architekturvergleich moderner Open-Weight-LLMs sowie direkt weiterführende Lektüre zum Verständnis moderner *Thinking*- und Reasoning-LLMs (Vorbereitung auf **Vorlesung 13**, Code unter [github.com/rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)).
- **Jay Alammar & Maarten Grootendorst (2024): *Hands-On Large Language Models*** [@alammar2024llms]: Hervorragend illustrierte, praxisnahe Gesamtdarstellung von Embeddings über Transformer bis zu RAG und Post-Training.
- **Polo Club of Data Science (Georgia Tech): *Transformer Explainer***: Interaktive Browser-Visualisierung eines echten GPT-2-Modells direkt auf WebGPU/CPU ([poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/)).
- **Jay Alammar: *The Illustrated Transformer***: Der klassische visuelle Leitfaden zur Mechanik von Query, Key, Value und Multi-Head Attention ([jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/)).
- **Andrej Karpathy: *Let's build GPT: from scratch, in code, spelled out* & `nanoGPT`**: Einsteigerfreundlicher Video-Walkthrough (2 Std.) und minimalistischer PyTorch-Code ([github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)).
- **Tiktokenizer (Interaktiver Tokenizer-Spielplatz)**: Direkter Browser-Vergleich moderner BPE-Tokenizer auf beliebigen eigenen Texten ([tiktokenizer.vercel.app](https://tiktokenizer.vercel.app/)).
- **Christopher Olah: *Understanding LSTM Networks***: Die anschaulichste grafische Erklärung von Forget-, Input- und Output-Gate für den Webbook-Exkurs ([colah.github.io/posts/2015-08-Understanding-LSTMs](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)).
