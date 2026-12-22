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

Betrachten Sie zwei kurze deutsche Sätze, die aus exakt denselben vier Wörtern bestehen: **„Der Hund beißt den Mann“** und **„Der Mann beißt den Hund“**. Jeder Mensch erkennt augenblicklich, daß allein die **Reihenfolge** der Wörter die gesamte Bedeutung ins Gegenteil verkehrt. Und betrachten Sie ein zweites Paar: **„Die Bank am Fluß war morsch“** gegenüber **„Die Bank lehnte den Kredit ab“**. Das Wort *Bank* ist Zeichen für Zeichen identisch; erst der umgebende **Kontext** entscheidet, ob eine hölzerne Sitzgelegenheit oder ein Finanzinstitut gemeint ist.

Mit diesem zehnten Kapitel eröffnen wir **Part IV (*GenAI, Agenten & Praxis*)**. In **Part II (Vorlesung 04 bis 06)** haben wir tabellarische Datensätze verarbeitet, in denen jede Zeile unabhängig für sich stand. In **Part III (Vorlesung 07 bis 09)** haben wir neuronale Netze und Faltungsnetze (CNNs) für feste Sensorfenster und zweidimensionale Bilder kennengelernt und am Ende von **Vorlesung 09** bereits einen ersten Blick auf **Multi-Head Self-Attention** in Bildmodellen geworfen [@oquab2024dinov2; @vaswani2017attention]. Ein gewaltiger Teil realer Daten besteht jedoch aus **sequentiellen Daten (*Sequential Data*)**, also geordneten Folgen von Elementen mit Zeit- oder Positionsindex $t = 1, 2, \dots, n$, bei denen frühere Elemente den aktuellen und künftigen Verlauf prägen:
- **Geschriebene und gesprochene Sprache:** Texte, Gespräche, Programmcode und wissenschaftliche Publikationen.
- **Zeitreihen (*Time Series*):** Stromverbrauch, Sensorverläufe, EKG-Herzschlagkurven, Wetterdaten und Finanzkurse *(für klassische Zeitreihen-Prognosen und zeitliche Validierung siehe den eigenständigen Referenz-**Anhang C**)*.
- **Audio und Video:** Luftdruck-Schwingungen über die Zeit sowie Bildfolgen (Frames pro Sekunde).

Die Leitidee dieser Vorlesung schließt unmittelbar an die **Kernthese unseres gesamten Kurses** an: **Machine Learning komprimiert Muster aus Daten so, daß sie auf unbekannte Fälle generalisieren** [@schmidhuber2009compression; @deletang2024compression]. Moderne große Sprachmodelle (**Large Language Models, LLMs**) sind weder künstliche Gehirne noch klassische Nachschlage-Datenbanken. Sie sind vielmehr hochspezialisierte Vorhersagemaschinen für das nächste Wortstück (**Token**), die Grammatik, Kontextbezüge und Weltwissen so wirksam komprimieren, daß aus reinem Weiterschreiben nützliche Antworten, Übersetzungen und Analysen entstehen.

Um diese Vorlesung ohne Begriffsverwirrung verfolgen zu können, klären wir vier Grundbegriffe direkt vorab:
- **Token:** Eine wiederkehrende Zeichenfolge (ein ganzes Wort, eine Silbe, ein Satzzeichen oder eine einzelne Ziffer), die das Sprachmodell als kleinste Recheneinheit verarbeitet [@sennrich2016bpe].
- **Kontextfenster (*Context Window*):** Die maximale Anzahl an Tokens (z. B. `32.768` bis über `1.000.000`), die das Modell gleichzeitig einlesen und miteinander in Beziehung setzen kann.
- **Basismodell (*Foundation Model*):** Ein auf riesigen, allgemeinen Datenmengen vortrainiertes Modell, das anschließend für vielfältige Aufgaben angepaßt werden kann.
- **LLM vs. SLM (*Large* vs. *Small Language Model*):** Große Cloud-Modelle mit dutzenden bis hunderten Milliarden Parametern gegenüber kompakten Sprachmodellen (wie dem heute untersuchten **`Qwen3-0.6B`** mit rund `596 Millionen` Parametern [@yang2025qwen3]), die lokal auf einem Laptop oder Smartphone laufen.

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
<li><strong>LLM vs. SLM:</strong> Riesige Rechenzentrums-Modelle vs. kompakte Lokal-Modelle (heute: <code>Qwen3-0.6B</code> [@yang2025qwen3]).</li>
</ul>
</div>
</div>
</div>

> **Roter Faden heute:** Wir verfolgen einen Satz Schritt für Schritt durch den **Transformer** bis zum nächsten Token und röntgen ein echtes, modernes Sprachmodell (**`Qwen3-0.6B`**) von innen.
<!-- notes -->
Starten Sie direkt mit dem Kontrast „Der Hund beißt den Mann“ vs. „Der Mann beißt den Hund“ sowie dem doppeldeutigen Wort „Bank“. Betonen Sie den Übergang von Part III (statische Tabellen/Bilder) zu Part IV (Sequenzen und Generative AI). Zeitreihen-Prognosen verweisen wir sauber auf Anhang C.
:::

Nach diesem zehnten Kapitel können Sie:
1. Erklären, was **sequentielle Daten** von statischen Tabellen unterscheidet, warum frühere **RNNs/LSTMs** am seriellen Trainings-Engpaß scheiterten und welchen ehrlichen **Kompromiß** der Transformer zwischen **parallelem Training** und **quadratischer Inferenz $\mathcal{O}(n^2)$** eingeht.
2. Den kompletten Weg einer Texteingabe durch einen **Decoder-Only-Transformer** nachvollziehen: **BPE-Tokenisierung** [@gage1994bpe; @sennrich2016bpe], **Embeddings**, **Positionskodierung (RoPE)** [@su2024rope], **kausal maskierte Multi-Head / Grouped-Query Attention (GQA)** [@vaswani2017attention; @ainslie2023gqa], **Pre-RMSNorm** [@zhang2019rmsnorm] und **SwiGLU-Feed-Forward** [@shazeer2020glu].
3. Den historischen **Ur-Transformer** nach **Vaswani et al. (2017)** [@vaswani2017attention] von den drei modernen Familien (**Encoder-Only**, **Encoder-Decoder**, **Decoder-Only**) abgrenzen und benennen, wie sich die echte Architektur von **`Qwen3-0.6B`** (2025) [@yang2025qwen3] von 2017 und von Frontier-Modellen unterscheidet.
4. Die drei Entstehungsphasen eines modernen Sprachmodells (**Pre-Training**, **Supervised Fine-Tuning**, **Alignment / Reasoning-RL**) sowie die **autoregressive Inferenz** mit **Temperatur $T$**, **Top-$p$-Sampling** [@holtzman2020nucleus] und **KV-Cache** erklären.
5. Anhand echter Messungen auf **`Qwen3-0.6B-Base`** und **`Qwen3-0.6B`** beurteilen, wie **Tokenizer-Bias**, **Self-Attention**, **Memorierung vs. Offenheit** und **Kapazitätsgrenzen** zusammenwirken und warum daraus prinzipbedingt **Halluzinationen** entstehen (Brücke zu **Vorlesung 11**).

---

## Kurze Einführung: Sequenzen, Next-Token Prediction und der RNN-Engpaß

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# 1. Sequenzen & das Engpaß-Problem
## Was ein Sprachmodell wirklich tut, und warum der Transformer sich durchsetzte
:::

### Was ein Sprachmodell eigentlich lernt (und was es nicht ist)

Natürliche Sprache stellt Computer vor weit größere Hürden als eine wohlgeordnete CSV-Tabelle. Sprachen unterscheiden sich drastisch in ihrer **Grammatik und Morphologie** (Fälle, Konjugationen und zusammengesetzte Wörter im Deutschen wie *Donaudampfschifffahrtsgesellschaft* gegenüber dem kaum flektierten Englischen), in ihrer **Satzstellung** (im deutschen Nebensatz steht das entscheidende Verb oft erst ganz am Ende) und in ihrer **Schrift** (lateinische Buchstaben mit Leerzeichen gegenüber chinesischen Schriftzeichen ohne Wortabstände oder linksläufigen Schriften). Jahrelang versuchten Forschende, Sprache durch handgeschriebene Grammatikregeln und Wörterbücher zu bändigen; bei Ironie, Fachjargon, Mehrdeutigkeit und neuen Begriffen brachen solche Regelsysteme regelmäßig zusammen.

Moderne Sprachmodelle drehen diesen Ansatz radikal um. Sie erhalten eine verblüffend schlichte mathematische Aufgabe: **Vorhersage des nächsten Tokens (*Next-Token Prediction*)**. Gegeben eine bisherige Folge von Tokens $(x_1, x_2, \dots, x_t)$, berechnet das Modell eine **Wahrscheinlichkeitsverteilung über das gesamte Vokabular** $V$ für das nächste Token $x_{t+1}$:

$$
P(x_{t+1} \mid x_1, x_2, \dots, x_t)
$$

Trainiert wird diese Vorhersage mit genau demselben **Kreuzentropie-Verlust (*Cross-Entropy Loss*)**, den Sie bereits in **Vorlesung 05 und 07** für die Mehrklassen-Klassifikation kennengelernt haben, nur daß hier nicht zwischen `2` oder `6` Klassen gewählt wird, sondern in jedem einzelnen Schritt zwischen z. B. `151.936` möglichen nächsten Tokens! Der tiefere Grund, warum diese scheinbar einfache Aufgabe erstaunlich weit trägt, stammt aus der Informationstheorie nach **Claude Shannon (1948)** [@shannon1948entropy] und wurde 2024 von **Delétang et al.** ausdrücklich für LLMs gezeigt [@deletang2024compression]: **Möglichst genaue Vorhersage des nächsten Zeichens ist mathematisch gleichbedeutend mit verlustfreier Datenkompression.** Um zuverlässig vorherzusagen, welches Wort nach *„Die Bank lehnte den …“* oder nach einer halben Seite Programmcode folgt, muß das Netz grammatische Strukturen, logische Zusammenhänge und Muster aus Milliarden Texten in seinen Gewichten komprimieren.

Ebenso wichtig ist die klare **Abgrenzung, was ein LLM nicht ist**:
- Es ist **keine geprüfte Fakten-Datenbank**, die nachschlägt, ob ein historisches Datum oder ein Literaturzitat wahr ist. Es berechnet stets die statistisch wahrscheinlichste Fortsetzung.
- Es besitzt im reinen Basismodell **kein eingebautes Wahrheits- oder Symbolverständnis**. Wenn ein kleines Modell ein Faktum oder ein Gedicht nicht fest genug in seinen Gewichten komprimiert hat, füllt es die Lücke sprachlich makellos, aber inhaltlich erfunden. Genau dort liegt die mechanische Wurzel von **Halluzinationen**, deren Praxis-Gegenmaßnahmen (**Prompting & RAG**) wir in **Vorlesung 11** vertiefen.

:::slides-only{minutes="3" subtitle="Kreuzentropie als Kompression und klare Abgrenzung"}
### Was ein Sprachmodell wirklich tut (und was nicht)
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

> **Mentales Modell:** Ein LLM ist eine extrem leistungsfähige **Wahrscheinlichkeitsmaschine für Textfortsetzungen**; seine Stärken *und* seine Halluzinationen stammen aus exakt demselben Prinzip.
<!-- notes -->
Machen Sie hier die Verbindung zu VL 05 und VL 07 ganz greifbar: Softmax + Cross-Entropy kennen die Studierenden bereits! Der einzige Unterschied ist die Klassenanzahl: Statt 6 Aktivitäten wie in VL 07 wählt das Netz aus 151.936 möglichen nächsten Wortbausteinen.
:::

### Warum der Transformer sich durchsetzte: Training parallel, Inferenz aber weiterhin $\mathcal{O}(n^2)$

Bevor sich der **Transformer** ab 2017 durchsetzte, wurden Texte und Zeitreihen über zwei Jahrzehnte hinweg mit **Rekurrenten Neuronalen Netzen (RNNs)** [@amari1972rnn; @elman1990rnn] und deren bedeutendster Weiterentwicklung, dem **Long Short-Term Memory (LSTM)** von **Sepp Hochreiter und Jürgen Schmidhuber (1997)** an der TU München [@hochreiter1997lstm] samt dem **Forget Gate** von **Gers, Schmidhuber und Cummins (2000)** [@gers2000forget], verarbeitet. Ein RNN oder LSTM liest eine Sequenz wie durch ein Schlüsselloch: Wort $x_1$ aktualisiert einen internen Gedächtnisvektor $h_1$, Wort $x_2$ kombiniert sich mit $h_1$ zu $h_2$, und so weiter Schritt für Schritt bis zum Satzende $h_n$ (Abbildung 1, links).

Dieses serielle Prinzip löste durch das LSTM zwar das berüchtigte Problem der **verschwindenden Gradienten (*Vanishing Gradients*)**, das **Sepp Hochreiter (1991)** in seiner Diplomarbeit erstmals mathematisch analysiert hatte [@hochreiter1991untersuchungen]. Doch für gigantische Textmengen im Internet-Maßstab stieß es auf **zwei harte Wände**:
1. **Keine Parallelisierung im Training:** Weil Schritt $t$ zwingend auf das fertige Ergebnis von Schritt $t-1$ warten muß, lassen sich lange Sätze nicht gleichzeitig über tausende Rechenkerne moderner GPUs verteilen. Die sequentielle Tiefe beim Training wächst linear mit der Textlänge ($\mathcal{O}(n)$ serielle Schritte).
2. **Informations-Flaschenhals:** Der gesamte bisherige Absatz mußte in einen einzigen Zustandsvektor fester Größe gepreßt werden; feine Details vom Textanfang verblaßten über weite Abstände.

Der **Transformer** [@vaswani2017attention] (aufbauend auf frühen **Fast-Weight-Ideen** linearer Selbstaufmerksamkeit von **Jürgen Schmidhuber, 1992** [@schmidhuber1992fastweights] und der additiven **Attention** in der maschinellen Übersetzung von **Bahdanau, Cho und Bengio, 2015** [@bahdanau2015attention]) brach diese Trainings-Wand auf: Durch **Self-Attention** greift jedes Token in **einem einzigen parallelen Rechenschritt** (Tiefe $\mathcal{O}(1)$) direkt auf alle vorherigen Tokens zu (Abbildung 1, rechts). Genau diese **GPU-Parallelisierbarkeit beim Training** machte es erst wirtschaftlich möglich, Modelle auf Billionen von Tokens zu skalieren.

Gleichzeitig verdient dieser Fortschritt eine **ehrliche technische Einordnung**, die in vielen vereinfachten Darstellungen unterschlagen wird: **Der Geschwindigkeitsvorteil des Transformers gilt beim Training, nicht automatisch bei der Inferenz!** Wenn ein fertiges LLM im Chat eine Antwort erzeugt, muß auch ein Transformer **Token für Token nacheinander** generieren. Da jedes neue Token $t$ wieder auf alle $t-1$ vorherigen Tokens blickt, wächst der gesamte Rechenaufwand für eine Sequenz der Länge $n$ **quadratisch mit $\mathcal{O}(n^2)$** (und der Zwischenspeicher wächst linear mit $\mathcal{O}(n)$). Ein klassisches RNN oder LSTM braucht bei der Inferenz dagegen nur **konstanten Gesamtspeicher $\mathcal{O}(1)$** (unabhängig von der Textlänge) sowie konstanten Rechenaufwand je Token und damit insgesamt **$\mathcal{O}(n)$ lineare Laufzeit**! Genau dieser ungelöste Zielkonflikt ist der Grund, weshalb die aktuelle Forschung mit **Mamba** [@gu2024mamba] und **xLSTM** [@beck2024xlstm] (Abschnitt 5) das Beste aus beiden Welten zu vereinen sucht.

![Schematischer Vergleich zwischen sequentiellen RNN/LSTM-Ketten mit seriellem Trainings-Flaschenhals links und paralleler Transformer-Self-Attention rechts samt ehrlicher Gegenüberstellung von Training und Inferenz-Komplexität](/diagrams/10-sequenziell-vs-parallel.drawio.svg)

:::slides-only{minutes="3.5" subtitle="Warum GPUs den Transformer lieben, und welchen Preis die Inferenz zahlt"}
### Vom Wort-für-Wort-Engpaß zur parallelen Aufmerksamkeit
<div class="ml-fig">
  <img src="/diagrams/10-sequenziell-vs-parallel.drawio.svg" alt="Vergleich RNN/LSTM seriell gegen Transformer parallel" style="max-height: 295px;" />
</div>

> **Ehrlicher Trade-off:** Der Transformer gewinnt beim **parallelen GPU-Training** und bei **direkten Fernbezügen**, zahlt aber bei der **Inferenz** mit $\mathcal{O}(n^2)$ Aufwand, während RNN/LSTM dort in $\mathcal{O}(n)$ liefen.
<!-- notes -->
Betonen Sie genau diesen häufig übersehenen Punkt: Der Transformer ist nicht in jeder Dimension „schneller“. Sein historischer Sieg lag darin, daß er sich beim Training auf gigantischen Textmengen parallel auf GPU-Cluster aufteilen ließ und weite Bezüge ohne Zwischenstufen überbrückte. Bei der Inferenz langer Dokumente ist das quadratische O(n²) dagegen ein echter Bremsklotz!
:::

:::vertiefung{title="Historischer Exkurs: RNNs, LSTM-Gates (Hochreiter & Schmidhuber 1997; Gers et al. 2000) und klassisches NLP"}
Wer die Entwicklung vor dem Transformer im Detail nachvollziehen möchte, findet hier die beiden wichtigsten Vorläufer kompakt zusammengefaßt:

**1. Wie ein LSTM das Vergessen kontrolliert (Dialog „Anna & Hans“):**
Einfache RNNs nach **Elman (1990)** [@elman1990rnn] multiplizierten denselben Gewichtsterm in jedem Zeitschritt erneut, so daß Gradienten über lange Sätze exponentiell gegen Null schrumpften (*Vanishing Gradients*, analysiert von **Hochreiter, 1991** [@hochreiter1991untersuchungen]). **Hochreiter und Schmidhuber (1997)** [@hochreiter1997lstm] lösten dieses Problem mit dem **LSTM** über eine additive Speicher-Autobahn (**Cell State** $C_t$); **Gers, Schmidhuber und Cummins (2000)** [@gers2000forget] ergänzten das zentrale **Forget Gate**, damit der Speicher bei Themenwechseln gezielt geleert werden kann:

![Schematischer Aufbau einer LSTM-Zelle mit Cell State, Forget Gate, Input Gate und Output Gate am Dialog-Beispiel Anna (Berlin) und Hans (München)](/diagrams/10-lstm-zelle-anna-hans.drawio.svg)

Im Dialog *„Anna: Ich wohne in Berlin. → Hans: Ich wohne in München. → Anna: Wie viele Menschen leben dort?“* setzt das **Forget Gate** ($f_t \approx 0$) den veralteten Ortswert „Berlin“ beim Sprecherwechsel zurück, das **Input Gate** ($i_t \approx 1$) addiert „München“ in den Zellzustand $C_t$, und das **Output Gate** ($o_t$) gibt die aktuelle Ortsinformation für das Pronomen *„dort“* frei. Wegen der additiven Fortschreibung $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ bleiben Gradienten über hunderte Schritte stabil. Für kompakte Zeitreihen und energiearme Sensor-/Audio-Chips auf Endgeräten kommen LSTMs deshalb punktuell noch heute zum Einsatz.

**2. Klassisches NLP vor tiefen Sprachmodellen:**
Vor neuronalen Embeddings zerlegten klassische Text-Pipelines (etwa in `NLTK`) Sätze manuell durch **Satzzerlegung (*Sentence Breaking*)**, **Stemming** (radikales Abschneiden von Wortendungen: *playing, played → play*), **Lemmatisierung (*Lemmatization*)** (Rückführung per Wörterbuch auf die Grundform), **Stoppwörter-Entfernung** (Streichen von *der, die, nicht, und*) und **TF-IDF**-Häufigkeitstabellen. Diese Techniken liefern für klassische Suchmaschinen oder einfache Dokument-Klassifikation noch heute brauchbare Baselines, werfen jedoch genau jene kleinen Wörter (*„nicht“*, *„aber“*, Pronomen) weg, die bei Sprachverständnis und Textgenerierung über die gesamte Bedeutung entscheiden.
:::

### Vier Meilensteine bis zum modernen Sprachmodell (historischer Überblick)

Die Geschichte heutiger LLMs ist kein plötzlicher Zufall aus dem Jahr 2022, sondern baut über mehr als fünf Jahrzehnte aufeinander auf. Die folgende Übersicht bündelt die vier entscheidenden Entwicklungsschritte inklusive der wissenschaftshistorischen Prioritäten:

| Epoche | Meilenstein & Primärquellen | Was wurde erstmals gelöst? |
|---|---|---|
| **1972–2000** | **Amari (1972)** [@amari1972rnn], **Elman (1990)** [@elman1990rnn], **Hochreiter (1991)** [@hochreiter1991untersuchungen], **LSTM** (**Hochreiter & Schmidhuber, 1997** [@hochreiter1997lstm]; Forget Gate **Gers et al., 2000** [@gers2000forget]) | Erstes stabiles Gedächtnis über längere Sequenzen ohne Gradienten-Zerfall; bleibt im Training jedoch seriell. |
| **1992–2015** | **Fast-Weight Memories** (**Schmidhuber, 1992** [@schmidhuber1992fastweights]) und **Additive Attention** (**Bahdanau, Cho & Bengio, 2015** [@bahdanau2015attention]) | Dynamische, eingabeabhängige Gewichtung früherer Sequenzstellen (Vorläufer und Durchbruch des Attention-Prinzips in der Übersetzung). |
| **2017–2019** | **Transformer** (**Vaswani et al., 2017** [@vaswani2017attention]), **GPT-1/2** (**Radford et al., 2018/2019** [@radford2018gpt1; @radford2019gpt2]), **BERT** (**Devlin et al., 2019** [@devlin2019bert]) | Verzicht auf Rekurrenz: rein parallele **Multi-Head Self-Attention** im Training; Beweis universellen Vortrainings (*Pre-Training*). |
| **2020–2026** | **GPT-3** [@brown2020gpt3], **Chinchilla** [@hoffmann2022chinchilla], **InstructGPT / RLHF** [@ouyang2022instructgpt], **LLaMA** [@touvron2023llama], **DeepSeek-R1** [@guo2025deepseekr1], **Qwen3** [@yang2025qwen3] | Skalierung auf hunderte Milliarden Parameter, Open-Weight-Ökosystem, Dialog-Alignment (SFT/RLHF) und modernes **Reasoning-RL**. |

*(Historische Präzisierung zu den frühen GPT-Modellen aus den Primärpapern: **GPT-1 (2018)** besaß `117 Mio.` Parameter und ein Kontextfenster von `512` Tokens auf BooksCorpus [@radford2018gpt1]; **GPT-2 (2019)** `1,5 Mrd.` Parameter und `1.024` Tokens auf WebText [@radford2019gpt2]; **GPT-3 (2020)** `175 Mrd.` Parameter und `2.048` Tokens [@brown2020gpt3]. Heutige offene Modelle erreichen bereits bei `0,6 Mrd.` Parametern wie `Qwen3-0.6B` native `32.768` Tokens Kontextlänge [@yang2025qwen3].)*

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
<li><strong>BERT</strong> (Encoder) &amp; <strong>GPT-1/2</strong> (Decoder, Kontext <code>512 / 1.024</code>) [@devlin2019bert; @radford2018gpt1; @radford2019gpt2].</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Skalierung, Alignment &amp; Open Weights (2020–2026)</strong>
<ul>
<li><strong>GPT-3</strong> (<code>175 Mrd.</code>, Kontext <code>2.048</code>) [@brown2020gpt3] &amp; <strong>Chinchilla</strong> (~20 Tokens/Param.) [@hoffmann2022chinchilla].</li>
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

## Detaillierung: Der Transformer-Motor, Training und Grenzen

*Stufe 2: Anwendung & Mechanik*

:::slides-only{layout="section" minutes="0.5"}
# 2. Der Transformer-Motor im Inneren
## Vom Textstück (Token) über Self-Attention bis zur Qwen3-Architektur
:::

Wir begleiten nun eine Texteingabe Schritt für Schritt durch den Motor eines modernen Sprachmodells: vom Zerlegen der Zeichenkette bis zur fertigen Wahrscheinlichkeitsverteilung für das nächste Token.

### Baustein 1: Subword-Tokenisierung (BPE) als Datenkompression

Neuronale Netze verarbeiten ausschließlich Zahlen, niemals Buchstaben. Wie aber übersetzt man beliebigen Text in ganze Zahlen (Token-IDs)? Zwei naheliegende Extreme scheitern in der Praxis sofort:
- **Ganze Wörter als Einheiten:** Ein Wörterbuch aller deutschen Zusammensetzungen, Tippfehler, Fachbegriffe, fremdsprachigen Namen und Zahlen müßte Millionen Einträge umfassen. Jedes unbekannte neue Wort würde als `<UNK>` (*Unknown*) verloren gehen.
- **Einzelne Buchstaben als Einheiten:** Das Vokabular wäre winzig (~100 Zeichen), aber schon ein normaler Absatz würde tausende Schritte lang. Bei quadratischem Attention-Aufwand $\mathcal{O}(n^2)$ würden Kontextfenster und Rechenzeit explodieren, und das Netz müßte mühsam erst aus Einzelbuchstaben Wortbedeutungen rekonstruieren.

Die Lösung, die heute praktisch jedes moderne LLM nutzt, heißt **Subword-Tokenisierung**, meist mittels **Byte-Pair Encoding (BPE)**. Ursprünglich erfand **Philip Gage (1994)** BPE als simples **Datenkompressionsverfahren** [@gage1994bpe]; **Rico Sennrich, Barry Haddow und Alexandra Birch (2016)** übertrugen es auf neuronale Sprachmodelle [@sennrich2016bpe]. Das Verfahren arbeitet erstaunlich schlicht:
1. Starte mit allen einzelnen UTF-8-Bytes (so kann **kein einziges Zeichen** je unbekannt sein!).
2. Zähle auf dem Trainingskorpus, welches benachbarte Zeichen- oder Bausteinpaar am häufigsten vorkommt, und verschmelze es zu einem neuen Token (z. B. `e` + `r` $\rightarrow$ `er`, später `v` + `er` $\rightarrow$ `ver`).
3. Wiederhole diese Verschmelzung, bis das gewünschte Vokabular $V$ erreicht ist (z. B. `50.257` Tokens bei GPT-2, `151.936` bei `Qwen3` oder `200.019` bei `GPT-4o`).

Häufige Wörter wie `the`, `und` oder `research` bleiben genau **ein einzelnes Token**; seltene oder zusammengesetzte Wörter wie `Donaudampfschifffahrtsgesellschaft` werden sauber in bekannte Wortbausteine zerlegt (`['D', 'ona', 'ud', 'amp', 'fs', 'ch', 'if', 'ff', 'ah', 'rt', 'sg', 'es', 'ellschaft']` = `13` Tokens in `Qwen3`). Genau diese Zerlegung hat drei greifbare Praxis-Konsequenzen, die wir in Abbildung 2 direkt gemessen haben:
1. **Sprach-Effizienz („Token-Steuer“):** Derselbe kurze Satz (*„Artificial intelligence transforms university education and research.“* bzw. seine direkte Übersetzung) benötigt im englisch-zentrierten **GPT-2-Tokenizer (2019)** genau `9` Tokens auf Englisch, aber `25` Tokens auf Deutsch (`2,8×` so viele!) und sogar **`42` Tokens auf Chinesisch** (`4,7×` so viele, weil GPT-2 chinesische Zeichen in einzelne UTF-8-Bytes zerhackt!). Im modernen, mehrsprachigen **`Qwen3`-Tokenizer (2025)** schrumpft derselbe chinesische Satz auf nur **`7` Tokens** (`6,0×` kompakter als GPT-2!) und Deutsch auf `19` Tokens (`GPT-4o`: `13` Tokens). Ein Tokenizer ist also niemals neutral: Er bestimmt unmittelbar API-Kosten, Antwortgeschwindigkeit und verfügbare Kontextlänge je Sprache!
2. **Zahlen-Arithmetik (überraschender Befund in Abbildung 2A):** Für die Rechenaufgabe `123456789 + 987654321 = 1111111110` brauchen `GPT-2` und `GPT-4o` je `14` Tokens, **`Qwen3` dagegen `32` Tokens**! Das ist kein Fehler, sondern eine **bewußte Architektur-Entscheidung**: Moderne Modelle wie `Qwen3` trennen Ziffern gezielt in Einzelziffern (`'1', '2', '3', ...`), damit das Netz Stellenwerte und Kopfrechnen sauber lernen kann, statt willkürliche 3-Ziffern-Blöcke auswendig zu lernen.
3. **Warum LLMs beim Buchstabenzählen stolpern:** Wenn das Modell das Wort `strawberry` als zwei oder drei zusammengefaßte Token-IDs sieht, „sieht“ es im Eingabevektor zunächst gar nicht die einzelnen Buchstaben `r`, sondern erst über gelernte Zuordnungen im Inneren.

![Zweigeteiltes Balkendiagramm realer Token-Anzahlen für GPT-2, GPT-4o und Qwen3 über vier Sprachen plus Kompositum und Zahlenfolge links sowie alle sieben Weltliteratur-Klassiker und den Kontrollsatz rechts](/figures/10-bpe-token-vergleich.png)

:::slides-only{minutes="3" subtitle="Wie Text verlustfrei in häufige Wortbausteine komprimiert wird"}
### Baustein 1: Subword-Tokenisierung (BPE)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Warum weder ganze Wörter noch Buchstaben reichen</strong>
<ul>
<li><strong>Ganze Wörter:</strong> Millionen Einträge nötig; neue Komposita oder Tippfehler werden zu <code>&lt;UNK&gt;</code>.</li>
<li><strong>Einzelbuchstaben:</strong> Sequenzen werden extrem lang → quadratischer <em>O</em>(<em>n</em><sup>2</sup>)-Aufwand explodiert.</li>
<li><strong>Lösung BPE [@gage1994bpe; @sennrich2016bpe]:</strong> Start bei UTF-8-Bytes, häufigste Paare iterativ verschmelzen bis Vokabulargröße <em>V</em> (<code>Qwen3</code>: <code>151.936</code> Tokens).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Drei direkte Praxis-Folgen von BPE</strong>
<ul>
<li><strong>„Token-Steuer“ je Sprache:</strong> Weniger trainierte Sprachen zerfallen in mehr Teilstücke → höhere API-Kosten und kürzerer effektiver Kontext.</li>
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

:::slides-only{minutes="3.5" subtitle="Echte Messungen über Englisch, Deutsch, Spanisch, Chinesisch und Zahlen"}
### Empirischer Tokenizer-Vergleich: Sprach-Effizienz und Bias
<div class="ml-fig">
  <img src="/figures/10-bpe-token-vergleich.png" alt="Balkendiagramm Token-Anzahl GPT-2 vs GPT-4o vs Qwen3 über vier Sprachen und sieben Klassiker" style="max-height: 295px;" />
</div>

> **Befund:** Derselbe chinesische Satz schrumpft von `42` Tokens (`GPT-2`) auf nur **`7` Tokens (`Qwen3`, `6×` kompakter)**; ein Tokenizer ist eine folgenreiche Design- und Fairness-Entscheidung.
<!-- notes -->
Zeigen Sie links die drei Extrempunkte: Englisch liegt bei allen drei Tokenizern fast identisch (8–9 Tokens), Chinesisch explodiert im alten GPT-2 auf 42 Byte-Tokens und fällt in Qwen3 auf 7, und bei der Zahlenfolge zerlegt Qwen3 bewußt jede Einzelziffer (32 statt 14 Tokens).
:::

### Baustein 2: Token-Embeddings und Reihenfolge (Positional Encoding & RoPE)

Eine bloße Token-ID wie `4217` ist zunächst nur eine beliebige Nummer im Wörterbuch; Nummer `4218` hat keine inhaltliche Ähnlichkeit mit `4217`. Genau wie bei unseren Song-Embeddings in **Vorlesung 03** schlägt der Transformer deshalb jede Token-ID in einer lernbaren **Embedding-Tabelle** der Größe $V \times d_{\text{model}}$ nach und ersetzt die Nummer durch einen dichten Bedeutungsvektor im $\mathbb{R}^{d_{\text{model}}}$. In **`Qwen3-0.6B`** besitzt diese Tabelle $151.936 \times 1.024 = 155{,}6\text{ Millionen}$ Gewichte und wird aus Speichergründen mit der Ausgabeschicht geteilt (*Weight Tying*) [@yang2025qwen3].

Allerdings entsteht an dieser Stelle ein entscheidendes Problem: Da Self-Attention alle Token-Vektoren einer Sequenz **gleichzeitig und symmetrisch** verarbeitet, wäre sie ohne Zusatzinformation blind für die Wortstellung (*„Der Hund beißt den Mann“* sähe identisch aus zu *„Der Mann beißt den Hund“*). Deshalb erhält jedes Token ein **Positionssignal**:
- **Historische Lösung (Vaswani et al., 2017):** Feste Sinus- und Kosinus-Wellen (bzw. gelernte absolute Positionsvektoren in GPT-2) wurden am Eingang einfach auf den Embedding-Vektor addiert [@vaswani2017attention]. Nachteil: Das Modell lernt starre absolute Positionen („Wort 17“) und hat Mühe, über die trainierte Höchstlänge hinaus zu verallgemeinern.
- **Heutiger Standard: RoPE (*Rotary Position Embedding*, Su et al., 2021/2024):** Statt Zahlen zu addieren, **dreht** RoPE die Query- und Key-Vektoren innerhalb jeder Attention-Schicht um einen positionsabhängigen Winkel [@su2024rope]. Das mathematisch Elegante daran: Beim anschließenden Skalarprodukt $q_i^\top k_j$ (Ähnlichkeitsmaß zweier Vektoren, vgl. **Anhang B**) hängt das Ergebnis nur noch vom **relativen Abstand $(i - j)$** zwischen beiden Wörtern ab! Dadurch skalieren moderne Modelle wie `Qwen3` problemlos auf `32.768` bis über eine Million Tokens Kontext.

:::slides-only{minutes="3" subtitle="Aus Token-Nummern werden Bedeutungsvektoren mit Positionsgefühl"}
### Baustein 2: Token-Embeddings und Reihenfolge (RoPE)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Token-Embedding (Brücke zu VL 03)</strong>
<ul>
<li>Eine Token-ID (z. B. <code>#4217</code>) trägt keine Ähnlichkeit zur Nachbarnummer <code>#4218</code>.</li>
<li>Lernbare Nachschlagetabelle <em>V</em> &times; <em>d</em><sub>model</sub> wandelt jede ID in einen dichten Bedeutungsvektor.</li>
<li><strong>Konkret in <code>Qwen3-0.6B</code>:</strong> 151.936 &times; 1.024 = <strong>155,6 Mio.</strong> Gewichte (26 % des gesamten Modells, mit dem Ausgang geteilt).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Warum Position nötig ist, und wie RoPE sie löst</strong>
<ul>
<li>Ohne Positionsinformation ist Attention eine ungeordnete Wortmenge („A liebt B“ = „B liebt A“).</li>
<li><strong>2017 (Vaswani / GPT-2):</strong> Sinus/Kosinus-Vektor am Eingang addiert (starr bei sehr langen Texten).</li>
<li><strong>Heute (RoPE [@su2024rope]):</strong> Dreht Query- &amp; Key-Vektoren um einen Positionswinkel → das Skalarprodukt mißt direkt den <strong>relativen Abstand (<em>i</em> &minus; <em>j</em>)</strong>.</li>
</ul>
</div>
</div>
</div>

> **Merksatz:** Das **Embedding** liefert die Grundbedeutung eines Wortbausteins (*„Bank“*), **RoPE** codiert die relative Reihenfolge, und erst **Self-Attention** verknüpft beides mit dem konkreten Satzkontext.
<!-- notes -->
Verweisen Sie zurück auf VL 03 (Song-Embeddings bei Spotify). Die Grundidee ist dieselbe: Wörter mit ähnlichem Gebrauch wandern im 1.024-dimensionalen Raum nahe zusammen. Bei RoPE genügt die geometrische Intuition einer Uhrzeiger-Drehung: Zwei Zeiger, die 3 Schritte auseinanderstehen, haben immer denselben Winkelabstand, egal ob sie bei Wort 5 und 8 oder bei Wort 500 und 503 stehen.
:::

### Baustein 3: Self-Attention, Kausale Maske, Multi-Head und GQA

Wie aber weiß der Bedeutungsvektor des Wortes *„Bank“* nach dem Embedding-Schritt, ob er in diesem konkreten Satz eine *Sitzbank* oder ein *Geldinstitut* meint? Genau das leistet **Scaled Dot-Product Self-Attention** [@vaswani2017attention]. Jedes Token erstellt aus seinem aktuellen Vektor mittels dreier kleiner linearer Projektionsmatrizen ($W_Q, W_K, W_V$) drei spezialisierte Rollen, die sich über eine **Bibliotheks-Analogie** sofort merken lassen:
1. **Query ($Q$, Suchfrage):** *„Wonach suche ich gerade im bisherigen Satz?“* (Beispiel: Das Token `of` am Ende von Dickens’ *„age of wisdom, it was the age of …“* sucht nach dem passenden Gegenbegriff aus dem parallelen Teilsatz.)
2. **Key ($K$, Buchrücken / Etikett):** *„Welche Art von Information biete ich anderen Tokens an?“* (Beispiel: Das frühere Token `wisdom` meldet: „Ich bin das zentrale Substantiv der parallelen Wendung *age of …*!“)
3. **Value ($V$, Buchinhalt):** *„Welchen konkreten Bedeutungsvektor liefere ich tatsächlich zurück, wenn ich ausgewählt werde?“*

Nun vergleicht jedes Token $i$ seine Suchfrage $q_i$ per Skalarprodukt mit den Etiketten $k_j$ aller Tokens $j$, teilt zur Zahlenstabilität durch $\sqrt{d_k}$ und normiert die Ähnlichkeitswerte über **Softmax** zu **Aufmerksamkeitsgewichten** zwischen `0` und `1`, die sich auf `100 %` summieren. Mit diesen Gewichten wird schließlich der gewichtete Durchschnitt der Inhaltsvektoren $V$ gebildet:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

Das entscheidende Sicherheitsventil für Sprachmodelle ist dabei die **kausale Maske $M$ (*Causal Masking*)**: Beim Training liegt der gesamte Trainingssatz bereits vollständig vor. Dürfte das dritte Wort schon auf das vierte Wort schauen, würde das Modell im Training einfach „spicken“ statt vorherzusagen! Deshalb setzt die Maske $M$ alle Einträge oberhalb der Hauptdiagonale (alle künftigen Positionen $j > i$) vor der Softmax-Funktion auf $-\infty$, wodurch ihr Gewicht exakt `0` wird ($e^{-\infty} = 0$). So darf jedes Token ausschließlich auf sich selbst und die Vergangenheit blicken.

Warum reicht ein einziger solcher Attention-Mechanismus nicht aus? Weil in einem Satz **gleichzeitig ganz unterschiedliche Beziehungen** wichtig sind: Ein Bezug folgt der Grammatik (Subjekt $\leftrightarrow$ Verb), ein anderer klärt Pronomen (*„es“* $\leftrightarrow$ *„Tier“*), ein dritter erkennt Parallelismen oder Gegensätze (*„wisdom“* $\leftrightarrow$ *„foolishness“*). **Multi-Head Attention (MHA)** führt daher mehrere unabhängige Attention-**Köpfe** parallel aus und setzt deren Ergebnisse anschließend wieder zusammen.

In modernen LLMs (wie `Qwen3`, `Llama 3` und `DeepSeek`) wurden zwei entscheidende Verbesserungen ergänzt:
- **Grouped-Query Attention (GQA, Ainslie et al., 2023):** Statt jedem Query-Kopf ein eigenes Key/Value-Paar zu geben, teilen sich Gruppen von Query-Köpfen gemeinsame Key/Value-Köpfe (in `Qwen3-0.6B`: **`16` Query-Köpfe teilen sich `8` KV-Köpfe**) [@ainslie2023gqa; @yang2025qwen3]. Die Qualität bleibt praktisch identisch, doch der Speicherbedarf des KV-Caches bei der Inferenz sinkt um **exakt `50 %`**!
- **QK-Norm:** Vor dem Skalarprodukt $Q K^\top$ werden Query und Key zusätzlich normiert (`RMSNorm`), damit die Aufmerksamkeitspunkte in sehr tiefen Netzen nicht numerisch explodieren [@yang2025qwen3].

:::slides-only{minutes="4" subtitle="Wie Wörter per Suchfrage, Etikett und Inhalt Kontext austauschen"}
### Baustein 3: Self-Attention mit Query, Key, Value & kausaler Maske
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Die Bibliotheks-Analogie (je Token 3 Vektoren)</strong>
<ul>
<li><strong>Query (<em>Q</em>, Suchfrage):</strong> Welche Kontext-Info brauche ich gerade?</li>
<li><strong>Key (<em>K</em>, Buchrücken):</strong> Was biete ich anderen Tokens an?</li>
<li><strong>Value (<em>V</em>, Buchinhalt):</strong> Welchen konkreten Bedeutungsvektor liefere ich zurück?</li>
</ul>
<div style="margin-top:0.55rem;padding:0.42rem 0.65rem;border-radius:7px;background:rgba(136,208,255,0.10);border:1px solid rgba(136,208,255,0.28);text-align:center;font-family:'JetBrains Mono',ui-monospace,monospace;font-size:0.86em;">Attention(<em>Q</em>, <em>K</em>, <em>V</em>) = softmax( (<em>Q K</em><sup>T</sup>) / &radic;<em>d</em><sub>k</sub> + <em>M</em> ) &middot; <em>V</em></div>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Drei zentrale Design-Tricks</strong>
<ul>
<li><strong>Skalierung 1 / &radic;<em>d</em><sub>k</sub>:</strong> Verhindert zu große Skalarprodukte, bei denen Softmax sättigt.</li>
<li><strong>Kausale Maske <em>M</em> (&minus;&infin;):</strong> Blendet alle künftigen Wörter (<em>j</em> &gt; <em>i</em>) aus: kein „Spicken“ beim Training!</li>
<li><strong>Vorläufer:</strong> Lineare Fast Weights (Schmidhuber 1992) [@schmidhuber1992fastweights] → additive Attention (Bahdanau et al. 2015) [@bahdanau2015attention] → Vaswani et al. (2017) [@vaswani2017attention].</li>
</ul>
</div>
</div>
</div>

> **Wichtig zur Abgrenzung:** $Q \cdot K^\top$ berechnet *wie stark* zwei Wörter zusammenhängen (das Gewicht); **$V$ (Value)** ist der *Inhalt*, der mit diesen Gewichten gemischt wird.
<!-- notes -->
Achten Sie darauf, die häufige Verwechslung auszuräumen: Der Score aus Query × Key liefert nur die Prozent-Gewichte (z. B. 96 % auf „wisdom“). Erst die Multiplikation mit dem Value-Vektor transportiert die eigentliche Information weiter.
:::

:::slides-only{minutes="3" subtitle="Viele spezialisierte Blickwinkel und halber Speicher durch GQA"}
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
<strong>Moderne Upgrades (2023–2026)</strong>
<ul>
<li><strong>Grouped-Query Attention (GQA [@ainslie2023gqa]):</strong> Mehrere Query-Köpfe teilen sich gemeinsame Key/Value-Köpfe (<code>Qwen3-0.6B</code>: <strong><code>16 Q</code> auf <code>8 KV</code></strong>).</li>
<li><strong>Direkter Gewinn:</strong> Halbiert den KV-Cache-Speicher bei der Inferenz nahezu ohne Qualitätsverlust!</li>
<li><strong>QK-Norm [@yang2025qwen3]:</strong> Normiert <em>Q</em> und <em>K</em> vor dem Skalarprodukt gegen Zahlen-Explosion in tiefen Netzen.</li>
</ul>
</div>
</div>
</div>

> **Verbindung zu VL 09:** Schon bei den Malaria-Zellen (`DINOv2`) sahen wir, wie verschiedene Attention-Köpfe unterschiedliche Strukturen (Parasit vs. Zellkontur) gleichzeitig im Blick behalten.
<!-- notes -->
Schlagen Sie die Brücke zu VL 09 (DINOv2): Genau dasselbe Multi-Head-Prinzip, das dort bei Bildern funktionierte (Kopf 1 auf Parasit, Kopf 2 auf Zellrand), zerlegt hier einen Text in grammatische und inhaltliche Bezüge.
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

Der zuvor neutrale Vektor `[1, 0]` des Wortes *„Bank“* wurde durch eine einzige gewichtete Summe mit dem Kontext *„Fluß“* aufgeladen. Im kausal maskierten Decoder blickt analog das spätere Token *„Fluß“* (oder *„morsch“*) auf die frühere *„Bank“* zurück, während *„Bank“* selbst noch nicht in die Zukunft schauen darf. *(Ausführliche Matrizen-Grundlagen finden Sie in **Anhang B**.)*
:::

### Baustein 4: Vom Ur-Transformer (2017) zur modernen `Qwen3`-Architektur (2025/2026)

Ein einzelner Attention-Schritt tauscht Informationen *zwischen* verschiedenen Wortpositionen aus, ist selbst aber noch eine lineare Kombination von Value-Vektoren. Deshalb packt jeder **Transformer-Block** zwei Unterbausteine hintereinander und sichert beide durch **Residual-Skip-Verbindungen** (aus dem Ausblick von **Vorlesung 07**: Highway Networks / ResNet [@srivastava2015highway; @he2016resnet]) und **Normalisierung** ab:
1. **Aufmerksamkeits-Unterblock (Kontext-Austausch):** `Pre-RMSNorm` $\rightarrow$ `Masked GQA (mit RoPE & QK-Norm)` $\rightarrow$ `+ Residual`.
2. **Feed-Forward-Unterblock (Wissensverarbeitung je Token):** `Pre-RMSNorm` $\rightarrow$ `SwiGLU-FFN` (ein nichtlineares MLP, das jeden Token-Vektor einzeln erst verbreitert und wieder verdichtet) $\rightarrow$ `+ Residual`. Während Attention die Brücke *zwischen* Wörtern schlägt, speichern die Millionen Gewichte der Feed-Forward-Schichten den Großteil des gelernten Sprach- und Faktenwissens.

Um das bekannte Originaldiagramm aus **Vaswani et al. (2017)** [@vaswani2017attention] sauber in die heutige Landschaft einzuordnen, lohnt ein Blick auf Abbildung 3: Der **Ur-Transformer von 2017** wurde speziell für **maschinelle Übersetzung** (z. B. Deutsch $\rightarrow$ Englisch) entworfen und besaß deshalb **zwei getrennte Säulen**: einen bidirektionalen **Encoder** (links) für den Quellsatz und einen kausal maskierten **Decoder** (rechts), der über **Cross-Attention** auf den Encoder blickte. In den Folgejahren spaltete sich dieses Ur-Modell in **drei spezialisierte Familien** auf:
- **Encoder-Only (`BERT`, `RoBERTa`, `BGE`):** Behält nur die linke Hälfte (bidirektionaler Blick nach links *und* rechts) [@devlin2019bert]. Ideal für Text-Klassifikation und dichte **Such-Embeddings** (die Grundlage von **RAG** in **Vorlesung 11**), aber nicht für freie Textgenerierung.
- **Encoder-Decoder (`Vaswani 2017`, `T5`, `Whisper`):** Behält beide Säulen [@vaswani2017attention; @raffel2020t5]. Weiterhin stark bei klar getrennten Eingabe-/Ausgabe-Aufgaben wie Audio-Transkription (`Whisper`) oder spezialisierten Übersetzern.
- **Decoder-Only (`GPT`, `Qwen3`, `Claude`, `Gemini`, `Llama`):** Streicht den separaten Encoder samt Cross-Attention vollständig weg! Warum hat sich ausgerechnet diese einfachere Hälfte bei modernen LLMs durchgesetzt? Weil sich *jede* Aufgabe (Übersetzung, Zusammenfassung, Frage-Antwort, Code) einheitlich als **eine einzige Textsequenz** (Prompt gefolgt von Antwort) schreiben läßt. Eine einzige, einheitliche Block-Architektur nutzt jeden Parameter für alle Aufgaben, vermeidet architektonische Brüche und skaliert deutlich sauberer auf Milliarden Parameter.

![Gegenüberstellung des historischen Encoder-Decoder-Transformers nach Vaswani et al. (2017) links und der drei modernen Familien Encoder-Only, Encoder-Decoder und Decoder-Only rechts](/diagrams/10-vaswani-vs-familien.drawio.svg)

:::slides-only{minutes="3.5" subtitle="Warum moderne Sprachmodelle die linke Hälfte von 2017 weglassen"}
### Vom Ur-Transformer (2017) zu den drei Architektur-Familien
<div class="ml-fig">
  <img src="/diagrams/10-vaswani-vs-familien.drawio.svg" alt="Original Vaswani 2017 Encoder-Decoder im Vergleich zu Encoder-Only, Encoder-Decoder und Decoder-Only" style="max-height: 295px;" />
</div>

> **Warum Decoder-Only gewann:** Wenn Prompt und Antwort als *eine* fortlaufende Sequenz stehen, genügt eine einheitliche Architektur, die deutlich einfacher skaliert [@vaswani2017attention; @radford2018gpt1].
<!-- notes -->
Gehen Sie kurz links auf das berühmte Original-Paper von 2017 ein: Es löste Übersetzung (zwei Sätze in zwei Sprachen), deshalb brauchte es zwei Säulen. Heute nutzen wir Encoder-Only weiterhin für Embeddings/Suche (VL 11 RAG), während fast alle generativen LLMs reine Decoder-Only-Modelle sind.
:::

Um die historische Ausgangsarchitektur einmal vollständig mit allen Signalwegen vor Augen zu haben, zeigt das folgende Architekturbild den kompletten Aufbau des **Ur-Transformers nach Vaswani et al. (2017)** von unten nach oben (links der bidirektionale Encoder, rechts der kausal maskierte Decoder, dazwischen die Cross-Attention-Brücke):

![Vollständiges vertikales Architekturbild des Ur-Transformers nach Vaswani et al. (2017) mit Encoder (6 Blöcke), Cross-Attention-Brücke, Decoder (6 Blöcke), Linear-Softmax-Ausgang und farblicher Markierung, welche Bausteine in modernen Decoder-LLMs geblieben, entfallen oder modernisiert worden sind](/diagrams/10-vaswani-ur-transformer.drawio.svg)

:::vertiefung{title="Architektur-Detaillierung: Der Signalfluß im Ur-Transformer (Vaswani et al., 2017) Schicht für Schicht"}
Wenn Sie das Original-Architekturbild von unten nach oben lesen, verfolgen Sie genau zwei Datenströme:

1. **Linker Turm (Encoder, $N = 6$ Blöcke, $d_{\text{model}} = 512$):** Der komplette Quellsatz (*„Ich wohne in Berlin“*) wird in Token-Embeddings verwandelt, mit festen Sinus-/Kosinus-Positionswellen addiert und sechsmal durch zwei Unterschichten geschickt: **bidirektionale Multi-Head Self-Attention** (`8` Köpfe, jedes Wort sieht linke *und* rechte Nachbarn) und ein **ReLU-Feed-Forward-Netz** (`512 → 2.048 → 512`). Nach jeder Unterschicht folgt eine Residual-Addition samt **Post-LayerNorm** (`Add & Norm`).
2. **Brücke in der Mitte (Encoder-Decoder Cross-Attention):** Die fertigen Repräsentationen ganz oben am Encoder liefern **Keys ($K$)** und **Values ($V$)** direkt in die mittlere Attention-Schicht jedes Decoder-Blocks. Die **Queries ($Q$)** kommen dagegen aus dem Decoder. So fragt das englische Zielwort *„live“* gezielt den deutschen Quellsatz ab und fokussiert auf *„wohne“*.
3. **Rechter Turm (Decoder, $N = 6$ Blöcke):** Der bisher erzeugte Zieltext (*rechtsverschoben* mit Start-Token `<BOS>`) läuft zunächst durch **kausal maskierte Self-Attention** ($-\infty$ auf künftige Wörter), holt sich dann per Cross-Attention die Quell-Informationen, passiert das FFN und endet oben in einer **Linear-Schicht (`512 → V`) + Softmax**.
4. **Was bei modernen Decoder-Only-LLMs wegfällt:** Schreibt man Aufgabe und Antwort einfach hintereinander in **eine** Sequenz (`Übersetze ins Englische: Ich wohne in Berlin -> I live in Berlin`), übernimmt die kausal maskierte Self-Attention des Decoders beide Rollen zugleich. Der gesamte linke Encoder-Turm samt Cross-Attention-Brücke kann entfallen, und jeder Parameter arbeitet universell für jede Aufgabe.
:::

Wie sieht nun ein **echtes modernes Decoder-Only-LLM** der Generation 2025/2026 im Inneren aus? Wir betrachten es bewußt aus **zwei ergänzenden Blickwinkeln**: zuerst in der **Funktionssicht** (*was* übernimmt jeder Baustein im Datenfluß?) und direkt anschließend im **technischen Schaltplan** (*wie* sind Schichten, Residual-Schleifen und MoE-Experten real verdrahtet?). Abbildung 4 zeigt zunächst die Funktionssicht von **`Qwen3-0.6B`** (`596.049.920` Parameter, Apache 2.0, direkt aus PyTorch `model.config` verifiziert) [@yang2025qwen3]. Das Modell stapelt **`28` identische Decoder-Blöcke** mit Breite $d_{\text{model}} = 1.024$, `16` Query-Köpfen auf `8` KV-Köpfen (`head_dim = 128`; die `16 × 128 = 2.048` Kopf-Dimensionen werden anschließend per Projektion wieder auf $d_{\text{model}} = 1.024$ gebündelt), einer **SwiGLU**-Zwischenschicht der Breite `3.072` und einem Kontextfenster von `32.768` Tokens.

Der direkte Vergleich **2017 (Vaswani / GPT-2)** gegen **2025/2026 (`Qwen3` / `Llama` / `DeepSeek`)** zeigt, daß das Grundprinzip stabil geblieben ist, vier konkrete Stellschrauben aber gezielt modernisiert wurden:
1. **`Post-LayerNorm` $\rightarrow$ `Pre-RMSNorm` [@zhang2019rmsnorm]:** Die Normalisierung wandert *vor* Attention und FFN (stabilerer Gradientenfluß in tiefen Netzen) und spart sich das Mittelwert-Abziehen (*Root Mean Square Norm*: schneller bei gleicher Güte).
2. **Sinus/Kosinus-Addition $\rightarrow$ `RoPE` [@su2024rope]:** Relative Abstände statt starrer absoluter Positionsnummern.
3. **Standard-MHA $\rightarrow$ `GQA` + `QK-Norm` [@ainslie2023gqa; @yang2025qwen3]:** Halbiert den KV-Cache-Speicher und bremst Zahlen-Ausreißer.
4. **`ReLU`/`GELU`-FFN $\rightarrow$ `SwiGLU`-FFN [@shazeer2020glu]:** Ein zusätzlicher lernbarer Gate-Zweig im Feed-Forward-Netz erhöht die Ausdruckskraft je Parameter spürbar.

![Vollständige technische Architektur von Qwen3-0.6B mit BPE-Tokenizer, Embedding, 28 Decoder-Blöcken aus Pre-RMSNorm, Masked GQA mit RoPE und QK-Norm, SwiGLU-FFN sowie Output-Softmax und Evolutionsleiste 2017 zu 2026](/diagrams/10-qwen3-decoder-architektur.drawio.svg)

:::slides-only{minutes="4" subtitle="Funktionssicht: Was jeder Baustein von Qwen3-0.6B tut (und 4 Upgrades seit 2017)"}
### Technische Architektur im Detail: Qwen3-0.6B (2025/2026)
<div class="ml-fig">
  <img src="/diagrams/10-qwen3-decoder-architektur.drawio.svg" alt="Technische Architektur von Qwen3-0.6B mit 28 Decoder-Blöcken und Evolution 2017 zu 2026" style="max-height: 300px;" />
</div>

> **Kernbefund:** Wer diesen einen Decoder-Block (`Pre-RMSNorm → Masked GQA/RoPE → SwiGLU`) verstanden hat, versteht rund **85–90 % der Grundarchitektur** fast aller heutigen Spitzen-LLMs [@yang2025qwen3; @raschka2024llm].
<!-- notes -->
Führen Sie das Publikum einmal von links nach rechts durch das Diagramm: Links Tokenisierung und Embedding (155,6 Mio. Gewichte), in der Mitte die 28 identischen Blöcke mit Residual-Skip-Autobahnen, rechts Linear-Kopf und Softmax über alle 151.936 Tokens. Die untere Leiste faßt die vier echten Upgrades seit 2017 kompakt zusammen.
:::

Wie groß ist also der Unterschied zwischen unserem kompakten Lokal-Modell **`Qwen3-0.6B`** (`0,6 Mrd.` Parameter) und den großen Frontier-Modellen im Rechenzentrum (`GPT`, `Claude`, `Gemini`, `DeepSeek` oder `Qwen3-235B`)? Der **Grundbauplan** ist verblüffend ähnlich; die gewaltigen Qualitätsunterschiede entstehen durch **vier gezielte Erweiterungen**:
1. **Parameter- und Daten-Skalierung:** Statt `0,6 Mrd.` Parametern besitzen Frontier-Modelle dutzende bis hunderte Milliarden Parameter (oder über eine Billion) und komprimieren ein Vielfaches an Fachliteratur, Code und mehrsprachigem Wissen.
2. **Mixture-of-Experts (*MoE*):** Sehr große Modelle (wie `DeepSeek-R1` [@guo2025deepseekr1] oder `Qwen3-235B-A22B` [@yang2025qwen3]) ersetzen das eine dichte SwiGLU-FFN durch dutzende spezialisierte Experten-FFNs; ein kleiner **Router** aktiviert für jedes Token aber nur die `2` bis `8` passendsten Experten! So kann ein Modell `235 Mrd.` Parameter Wissen speichern, rechnet pro Token aber nur wie ein `22-Mrd.`-Modell.
3. **Ultra-lange Kontextfenster (`128k` bis `1M+`):** Durch angepaßte RoPE-Skalierung, hardwarenahe Attention-Kerne (*FlashAttention*) und starke GQA-/KV-Kompression.
4. **Aufwendiges Post-Training & native Multimodalität:** Umfangreiches Reinforcement Learning für mehrstufiges Problemlösen (*Reasoning*, **Vorlesung 13**) sowie direkte Bild-, Audio- und Video-Eingaben (**Vorlesung 11**).

:::slides-only{minutes="3" subtitle="Was unser 0,6-Mrd.-Lokalmodell mit Frontier-LLMs teilt, und was sie trennt"}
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
<li><strong>Skalierung:</strong> Hunderte Mrd. statt <code>0,6 Mrd.</code> Parameter → drastisch mehr Welt- und Sprachwissen.</li>
<li><strong>Mixture-of-Experts (MoE):</strong> Viele FFN-Experten, aber pro Token nur wenige aktiv (z. B. <code>22 Mrd.</code> aktiv von <code>235 Mrd.</code> [@yang2025qwen3]).</li>
<li><strong>Kontextfenster:</strong> <code>200k</code> bis <code>1M+</code> Tokens statt <code>32k</code>.</li>
<li><strong>Post-Training &amp; Multimodalität:</strong> Intensives Reasoning-RL (VL 13) sowie direkte Bild-/Audio-Verarbeitung (VL 11).</li>
</ol>
</div>
</div>
</div>

> **Didaktischer Gewinn:** Ein lokales Modell wie `Qwen3-0.6B` ist kein Spielzeug-Nachbau, sondern eine **maßstabsgetreue Miniatur-Ausgabe** der echten modernen LLM-Technik.
<!-- notes -->
Diese Folie beantwortet eine typische Rückfrage von Studierenden: „Ist das kleine 0,6B-Modell überhaupt noch aktuell?“ Ja: Der Block ist baulich modern (2025/2026); wir zeigen ehrlich die 4 Hebel, über die Frontier-Modelle ihre gewaltige Mehrleistung erzielen.
:::

Während die vorige Abbildung die **Funktion** der einzelnen Bausteine von links nach rechts erklärt, zeigt der folgende **technische Schaltplan** die vollständige vertikale **Struktur und Verdrahtung** von unten nach oben (in Anlehnung an **Sebastian Raschka, 2025** und den **Qwen3 Technical Report** [@yang2025qwen3; @raschka2025reasoning]): links **`Qwen3 Dense`** (`0,6B` bis `32B`) mit Zoom-In in das **SwiGLU-Modul**, rechts **`Qwen3 Mixture-of-Experts`** (`30B-A3B` und `235B-A22B`) mit identischem Grundblock, bei dem ein **Router** pro Token dynamisch nur `8` von `128` Experten aktiviert. Den vollständigen Schicht-für-Schicht-Vergleich zurück bis zu **`GPT-2` (2019)** können Sie direkt unter dem Schaltplan aufklappen:

![Technischer Schaltplan-Direktvergleich in Anlehnung an Sebastian Raschka (2025): links Qwen3 Dense (0,6B bis 32B) mit Pre-RMSNorm, Masked GQA plus RoPE und QK-Norm, Residual-Verbindungen und SwiGLU-Zoom-In; rechts Qwen3 Mixture-of-Experts (30B-A3B und 235B-A22B) mit identischem Grundblock, bei dem ein MoE-Router dynamisch 8 von 128 Experten auswählt](/diagrams/10-llm-architekturen-vergleich.drawio.svg)

:::slides-only{minutes="3" subtitle="Struktursicht (Schaltplan nach Raschka, 2025): Wie Dense und Sparse MoE verdrahtet sind"}
### Architektur-Schaltplan: Qwen3 Dense vs. Qwen3 MoE
<div class="ml-fig">
  <img src="/diagrams/10-llm-architekturen-vergleich.drawio.svg" alt="Schaltplan-Vergleich Qwen3 Dense gegen Qwen3 Mixture-of-Experts mit SwiGLU- und MoE-Zoom-In" style="max-height: 295px;" />
</div>

> **Schlüssel-Einsicht:** Links (`0,6B`) und rechts (`235B-A22B`) nutzen denselben Grundblock (`RMSNorm + GQA + RoPE + QK-Norm`); nur das **Feed-Forward-Modul** wird rechts zum **MoE-Router (`8` von `128` Experten aktiv)**.
<!-- notes -->
Schlagen Sie explizit die Brücke zur Funktionssicht zwei Folien vorher: „Sie erkennen alle Bausteine aus der Funktionssicht wieder, diesmal als echten technischen Schaltplan von unten nach oben.“ Lassen Sie den Blick an beiden Schaltplänen nach oben wandern: Unten Eingabe und Embedding, dann der farbige Transformer-Block mit expliziten Residual-Schleifen (+), seitlich angedocktem RoPE und QK-Norm, und oben im Zoom-In links das SwiGLU-Gate (SiLU × Linear) gegen rechts den MoE-Router über 128 Experten!
:::

:::vertiefung{title="Architektur-Detaillierung: GPT-2 vs. Qwen3-0.6B (Dense) vs. Qwen3-235B-A22B (Sparse MoE) im Schicht-für-Schicht-Vergleich"}
Lesen Sie das obige Vergleichsbild zeilenweise von unten nach oben, um jeden einzelnen technischen Unterschied zwischen den drei Generationen präzise einzuordnen:

| Schicht / Bauteil | `GPT-2` (2019) [@radford2019gpt2] | `Qwen3-0.6B` (2025 Dense) [@yang2025qwen3] | `Qwen3-235B-A22B` (2025 MoE) [@yang2025qwen3] |
|---|---|---|---|
| **Vokabular & Eingang** | `50.257` BPE-Tokens + gelernte absolute Positions-Embeddings (Limit `1.024`) | `151.936` mehrsprachige BPE-Tokens (`d = 1.024`, *tied*); keine Positions-Addition | `151.936` mehrsprachige BPE-Tokens (`d = 4.096`); Kontext `32k` Hybrid / bis `262k` Instruct |
| **Normalisierung** | **Pre-LayerNorm** (bereits vor Attention/FFN verschoben, aber mit Mittelwert-Abzug) | **Pre-RMSNorm** [@zhang2019rmsnorm] (nur quadratischer Mittelwert, schneller bei gleicher Stabilität) | **Pre-RMSNorm** über alle `94` gestapelten Blöcke |
| **Aufmerksamkeit & Position** | Klassische **MHA** (`1:1`, jeder Query-Kopf besitzt eigene K/V-Köpfe) | **Masked GQA** (`16` Query- / `8` KV-Köpfe, `2:1` → `-50 %` KV-Cache) + **RoPE** + **QK-Norm** | **Masked GQA** (`64` Query- / `4` KV-Köpfe, **`16:1` → `-93,8 %` KV-Cache!**) + **RoPE** + **QK-Norm** |
| **Feed-Forward-Schicht** | **1 dichtes GELU-MLP** ($d \rightarrow 4d \rightarrow d$), alle Gewichte bei jedem Token aktiv | **1 dichtes SwiGLU-MLP** (`1.024 → 3.072 → 1.024`), alle `596 Mio.` Gewichte aktiv | **Sparse MoE:** Ein kleiner **Router** wählt pro Token dynamisch nur **`8` von `128` SwiGLU-Experten** (Breite `1.536` je Experte; `22 Mrd.` aktiv statt `235 Mrd.`) |
| **Rechenprofil** | Kompakt, aber veralteter Tokenizer & sehr kurzes Kontextfenster | Ideal für lokale Laptops (`mps`) und Lehr-Inspektion; voller moderner Dense-Standard | Riesiger Wissensspeicher im RAM/Cluster, aber Inferenz-Geschwindigkeit eines `22B`-Modells |
:::

---

### Training, Inferenz und systematische Grenzen

:::slides-only{layout="section" minutes="0.5"}
# 3. Training, Inferenz & Grenzen
## Vom rohen Text-Ergänzer zum Assistenten, und wo die Physik bremst
:::

#### Wie aus einem Basismodell ein hilfreicher Assistent wird (3 Trainingsphasen)

Ein frisch mit Next-Token Prediction trainierter Transformer ist noch **kein Chatbot**! Stellt man ihm eine Frage wie *„Erkläre in zwei Sätzen, was Overfitting ist“*, setzt er den Text oft wie ein Prüfungsblatt fort und schreibt einfach eine *zweite Frage* darunter (wie wir in Abschnitt 4 live an `Qwen3-0.6B-Base` belegen!). Erst ein **dreistufiger Lebenszyklus** (Abbildung 5) macht aus dem statistischen Text-Ergänzer einen verläßlichen Assistenten [@ouyang2022instructgpt; @yang2025qwen3]:

1. **Phase 1: Selbstüberwachtes Pre-Training (*Self-Supervised Pre-Training*):** Das Modell liest Billionen von Tokens aus Webtexten, Büchern, Fachartikeln und Code. Das Ziel-Label $y$ steckt dabei kostenlos im Text selbst (jedes nächste Wort ist das Label für alle vorherigen!). Laut den berühmten **Chinchilla-Skalierungsgesetzen** von **Hoffmann et al. (2022)** liegt das rechenoptimale Verhältnis bei etwa **`20` Trainings-Tokens pro Modellparameter** [@hoffmann2022chinchilla]; moderne kompakte Modelle wie `Qwen3` werden bewußt noch weit länger „übertrainiert“ (z. B. `36 Billionen` Tokens für die `Qwen3`-Familie [@yang2025qwen3]), damit auch kleine Modelle zur Inferenzzeit extrem stark sind.
2. **Phase 2: Überwachtes Instruktions-Tuning (*Supervised Fine-Tuning, SFT*):** Mit einem Bruchteil der Rechenzeit (aber sehr hoher Datenqualität) lernt das Basismodell anhand kuratierter Frage-Antwort-Dialoge das gewünschte Gesprächsformat, Strukturierung und Rollenverständnis.
3. **Phase 3: Präferenz-Alignment & Reasoning-RL:** Über **Reinforcement Learning from Human Feedback (RLHF)** [@ouyang2022instructgpt], **Direct Preference Optimization (DPO)** sowie verstärkendes Lernen mit automatisch überprüfbaren Belohnungen (z. B. richtige Mathe-Ergebnisse oder bestandene Code-Tests, wie bei **DeepSeek-R1** [@guo2025deepseekr1] und dem *Thinking*-Modus von **`Qwen3`** [@yang2025qwen3]) lernt das Modell, hilfreiche und sichere Antworten schlechten vorzuziehen und komplexe Probleme in Zwischenschritten zu durchdenken *(die vollständige RL-Mechanik folgt in **Vorlesung 13**; siehe auch **Sebastian Raschka, 2025** [@raschka2025reasoning])*.

![Vierstufiger Lebenszyklus eines LLMs von Pre-Training über Supervised Fine-Tuning und Alignment/Reasoning-RL bis zur autoregressiven Inferenz mit eingefrorenen Gewichten](/diagrams/10-llm-lebenszyklus.drawio.svg)

:::slides-only{minutes="4" subtitle="Warum Pre-Training allein noch keinen Chatbot ergibt"}
### Vom Text-Ergänzer zum Assistenten: Der LLM-Lebenszyklus
<div class="ml-fig">
  <img src="/diagrams/10-llm-lebenszyklus.drawio.svg" alt="Vier Phasen des LLM-Lebenszyklus von Pre-Training bis Inferenz" style="max-height: 295px;" />
</div>

> **Arbeitsteilung:** **Pre-Training** speichert Sprache und Weltwissen durch Kompression (~95 % der Rechenkosten); **Post-Training (SFT + RL)** formt daraus Dialogverhalten und Denkschritte [@ouyang2022instructgpt; @yang2025qwen3].
<!-- notes -->
Machen Sie den gewaltigen Ressourcen-Unterschied klar: Pre-Training verschlingt fast das gesamte Rechenbudget auf tausenden GPUs. SFT und Alignment sind vergleichsweise günstig, aber entscheidend dafür, daß ein Mensch überhaupt sinnvoll mit dem Modell sprechen kann.
:::

#### Autoregressive Inferenz: Greedy, Temperatur $T$ und Top-$p$ (Nucleus Sampling)

Ist das Training abgeschlossen, bleiben alle Modellgewichte im Betrieb **eingefroren**. Erhält das Modell Ihren Prompt, verarbeitet es zunächst alle Prompt-Tokens in einem einzigen parallelen Durchlauf (**Prefill**) und berechnet die Wahrscheinlichkeitsverteilung für das erste Antwort-Token. Dieses gewählte Token wird an den Prompt angehängt, die nun um `1` Token längere Sequenz liefert das nächste Token, und diese **autoregressive Schleife** läuft so lange weiter, bis das spezielle Stopp-Token `<EOS>` (*End of Sequence*) erzeugt oder ein Längenlimit erreicht wird.

Wie aber wählt das System aus den `151.936` Wahrscheinlichkeiten genau **ein** Token aus?
- **Greedy Decoding (immer das Maximum):** Wählt stur das wahrscheinlichste Token. Das ist reproduzierbar, führt bei längeren Texten aber nachweislich oft zu monotonen, endlosen Wiederholungen (*Neural Text Degeneration*, **Holtzman et al., 2020** [@holtzman2020nucleus]).
- **Temperatur-Skalierung ($T > 0$):** Vor der Softmax-Funktion werden alle Rohwerte (*Logits*) $z_i$ durch die **Temperatur $T$** geteilt: $\text{softmax}(z_i / T)$.
  - **Kleines $T$ (z. B. $0{,}2$):** Macht hohe Werte noch dominanter $\rightarrow$ sehr fokussierte, nahezu deterministische Ausgabe (gut für Code, Extraktion, Fakten).
  - **$T = 1{,}0$:** Originalverteilung des Modells.
  - **Hohes $T$ (z. B. $1{,}5$):** Flacht die Kurve ab $\rightarrow$ unwahrscheinliche Wörter erhalten plötzlich spürbare Chancen (kreativer, aber schnell wirr oder faktisch falsch).
- **Top-$p$-Sampling (*Nucleus Sampling*, Holtzman et al., 2020 [@holtzman2020nucleus]):** Schneidet den langen Schwanz hunderttausender unsinniger Niedrig-Wahrscheinlichkeits-Tokens dynamisch ab. Es behält genau die kleinste Menge an Top-Kandidaten, deren Wahrscheinlichkeiten zusammen mindestens $p$ (z. B. `0,85` oder `0,90`) ergeben, und würfelt ausschließlich aus diesem plausiblen Kern! Bei einem eindeutigen Faktum enthält der Kern vielleicht nur `1` Token, bei einem offenen Kreativsatz dagegen `15` passende Wörter.

:::slides-only{minutes="3.5" subtitle="Wie aus 151.936 Wahrscheinlichkeiten ein konkretes nächstes Wort entsteht"}
### Autoregressive Inferenz: Temperatur $T$ und Top-$p$
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Die Erzeugungs-Schleife (Token für Token)</strong>
<ol>
<li><strong>Prefill:</strong> Gesamter Prompt läuft parallel durch das Netz → erste Logits.</li>
<li><strong>Auswahl (Decoding):</strong> Ein Token wird nach Temperatur <em>T</em> und Top-<em>p</em> gewählt.</li>
<li><strong>Anhängen &amp; Wiederholen:</strong> Neues Token an Kontext hängen bis <code>&lt;EOS&gt;</code>.</li>
</ol>
<p style="margin-top:0.45rem;font-size:0.92em;"><em>Greedy</em> (immer Maximum) wiederholt sich oft eintönig [@holtzman2020nucleus].</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Die zwei wichtigsten Praxis-Regler</strong>
<ul>
<li><strong>Temperatur <em>T</em> in softmax(<em>z</em> / <em>T</em>):</strong>
  <ul>
  <li><em>T</em> &approx; 0,2: spitz, reproduzierbar (Code, Analyse).</li>
  <li><em>T</em> &approx; 1,0: ausgewogener Standard.</li>
  <li><em>T</em> &gt; 1,4: flach, kreativ, höheres Fehlerrisiko.</li>
  </ul>
</li>
<li><strong>Top-<em>p</em> (Nucleus Sampling [@holtzman2020nucleus]):</strong> Behält nur die kleinste Top-Menge mit Summe &ge; <em>p</em> (z. B. <code>85 %</code>) und schneidet unsinnige Ausreißer-Tokens dynamisch ab.</li>
</ul>
</div>
</div>
</div>

> **Praxis-Regel:** Für verläßliche Auswertungen und Code niedrige Temperatur ($T \le 0{,}3$) wählen; für Brainstorming moderate Temperatur ($T \approx 0{,}8$–$1{,}0$) mit **Top-$p \approx 0{,}9$** kombinieren.
<!-- notes -->
Erklären Sie Top-p kurz plastisch: Statt stur immer die Top-50 Wörter zuzulassen (wie bei Top-k), paßt Top-p die Kandidatenmenge an die Situation an. Bei „To be, or not to be, that is the ...“ liegt „question“ allein schon über 97 %, also bleibt nur 1 Kandidat übrig; bei einem offenen Satz bleiben automatisch dutzende plausible Wörter im Topf.
:::

#### Der Preis langer Kontexte ($\mathcal{O}(n^2)$, KV-Cache) und vier systematische Grenzen

Würde der Transformer in jedem neuen Erzeugungsschritt $t$ sämtliche Key- und Value-Vektoren aller früheren Tokens $1 \dots t-1$ komplett neu berechnen, läge der Gesamtaufwand sogar bei $\mathcal{O}(n^3)$! Deshalb speichert jede produktive LLM-Engine die einmal berechneten $K$- und $V$-Vektoren vergangener Tokens im **KV-Cache** zwischen. Trotzdem bleiben **zwei harte physikalische Kosten**:
1. **Quadratische Attention-Paare $\mathcal{O}(n^2)$:** Jedes neue Token $t$ vergleicht seine Query $q_t$ mit allen $t$ gespeicherten Keys. Verdoppelt man die Textlänge, vervierfacht sich die Zahl der Attention-Vergleiche; eine `64`-fache Steigerung (von `512` auf `32.768` Tokens) erzeugt **`4.096`-mal so viele Paare** (Abbildung 6, links)!
2. **Linear wachsender GPU-Speicher (VRAM) für den KV-Cache:** Abbildung 6 (rechts) zeigt den exakten **BF16-Speicherbedarf** (16-Bit-Gleitkommazahlen, `2 Bytes` je Wert) pro Anfrage in **`Qwen3-0.6B`** (`28` Schichten, `head_dim = 128`). Bei voller Kontextlänge (`32.768` Tokens) belegt der KV-Cache mit **GQA (`8` KV-Köpfe)** **`3.584 MiB` (`3,5 GiB`, dezimal `3,76 GB`)** und damit rund dreimal so viel Speicher wie die gesamten Modellgewichte in BF16 (`1,11 GiB`). Ohne GQA (mit klassischen `16` KV-Köpfen wie 2017) wären es sogar **`7.168 MiB` (`7,0 GiB`)**. Genau deshalb ist GQA heute für schnelle, bezahlbare LLM-Server unverzichtbar.

![Zweigeteiltes Liniendiagramm: links relatives Wachstum quadratischer Attention-Paare gegen lineare Sequenzmodelle auf Log-Skala, rechts exakter KV-Cache-Speicher in MB für Qwen3-0.6B mit GQA gegen klassische MHA](/figures/10-komplexitaet-kontextfenster.png)

:::slides-only{minutes="3.5" subtitle="Warum lange Prompts teuer sind, und warum GQA den Speicher halbiert"}
### Der Preis langer Kontexte: $\mathcal{O}(n^2)$ und KV-Cache
<div class="ml-fig">
  <img src="/figures/10-komplexitaet-kontextfenster.png" alt="Quadratischer Attention-Aufwand vs lineare Modelle und KV-Cache Speicher in Qwen3-0.6B" style="max-height: 295px;" />
</div>

> **Physik-Realität:** Selbst mit **KV-Cache** bleibt Attention bei langen Kontexten quadratisch teuer; bei `32k` Tokens beansprucht der Cache pro Nutzer bereits **`3,5 GiB` GPU-Speicher (VRAM)**, ohne GQA wären es `7,0 GiB`.
<!-- notes -->
Verweisen Sie zurück auf die RNN-vs.-Transformer-Folie (Folie 6): Hier sehen die Studierenden in konkreten Zahlen, warum 100-Seiten-PDFs im Prompt so viel länger dauern und teurer sind, und warum ein 0,6-B-Modell mit 1,1 GiB Gewichten bei 32k Kontext allein für den KV-Cache 3,5 GiB GPU-Speicher braucht!
:::

Über den Rechenaufwand hinaus weisen moderne Sprachmodelle **vier systematische Schwächen** auf, die sich direkt aus ihrer Architektur ableiten lassen:

| Systematische Schwäche | Mechanische Ursache im Transformer | Konkrete Gegenmaßnahme in der Praxis |
|---|---|---|
| **1. Quadratische Inferenz & GPU-Speicher (VRAM)** | Jedes neue Token prüft alle früheren Keys ($\mathcal{O}(n^2)$) + linear wachsender KV-Cache. | **GQA**, Kontext-Kompression, Prompt-Caching sowie neue lineare Architekturen (**Mamba**, **xLSTM**). |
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

> **Brücke zu VL 11:** Weil wir jetzt wissen, *warum* LLMs so gebaut sind, können wir ihre Schwächen in Vorlesung 11 gezielt durch **Prompt Engineering** und **RAG** abfangen.
<!-- notes -->
Diese 2×2-Folie schließt Abschnitt 3 sauber ab und bereitet zugleich die Case Study vor: Gleich in Abschnitt 4 werden wir genau Punkte 3 (Sprach-Bias) und 4 (flüssige, aber falsche Fortsetzung) live an Qwen3-0.6B beobachten!
:::

:::vertiefung{title="Mathematische Vertiefung 2: Rechenaufwand O(n²), exakte KV-Cache-Formel und Top-k / Top-p"}
**1. Attention-Rechenaufwand:**
In einer Schicht mit Sequenzlänge $n$ und Modellbreite $d_{\text{model}}$ besitzt die Aufmerksamkeitsmatrix $Q K^\top$ die Dimension $n \times n$. Ihre Berechnung kostet $\mathcal{O}(n^2 \cdot d_{\text{model}})$ Operationen, während die Feed-Forward-Schichten je Token unabhängig voneinander rechnen und über die gesamte Sequenz nur linear in $n$ wachsen ($\mathcal{O}(n \cdot d_{\text{model}}^2)$). Bei kurzen Sätzen ($n \ll d_{\text{model}}$) dominiert das FFN; ab einigen tausend Tokens übernimmt der quadratische Attention-Term die Führung.

**2. Exakte KV-Cache-Speicherformel:**
Für eine Anfrage der Länge $n$ über $L$ Schichten, $H_{\text{KV}}$ Key-Value-Köpfe, Kopfdimension $d_{\text{head}}$ und $b$ Bytes pro Zahl (`b = 2` für BF16/FP16) belegen die zwischengespeicherten $K$- und $V$-Tensoren (Faktor `2`):

$$
\text{Speicher}_{\text{KV}} = 2 \cdot L \cdot H_{\text{KV}} \cdot d_{\text{head}} \cdot n \cdot b
$$

Eingesetzt für **`Qwen3-0.6B`** ($L = 28$, $H_{\text{KV}} = 8$, $d_{\text{head}} = 128$, $n = 32.768$, $b = 2$) ergibt sich bei binärer Umrechnung ($1\text{ GiB} = 1.024^3\text{ Bytes}$):

$$
2 \cdot 28 \cdot 8 \cdot 128 \cdot 32.768 \cdot 2\text{ Bytes} = 3.758.096.384\text{ Bytes} = 3.584\text{ MiB} = 3{,}5\text{ GiB}\;(\text{dezimal } 3{,}76\text{ GB})
$$

Hätte das Modell statt GQA klassische MHA mit $H_{\text{KV}} = 16$ verwendet, läge der Cache exakt doppelt so hoch bei **`7.168 MiB` (`7,0 GiB`, dezimal `7,52 GB`)**.

**3. Formale Definition von Top-$p$ (Nucleus Sampling):**
Seien die nach Wahrscheinlichkeit absteigend sortierten Tokens $w_{(1)}, w_{(2)}, \dots, w_{(V)}$ mit $P_T(w_{(1)}) \ge P_T(w_{(2)}) \ge \dots$. Dann definiert Top-$p$ die kleinste Teilmenge $V^{(p)} = \{w_{(1)}, \dots, w_{(m)}\}$, so daß $\sum_{j=1}^m P_T(w_{(j)}) \ge p$, und normiert die Wahrscheinlichkeiten innerhalb von $V^{(p)}$ erneut auf `1` [@holtzman2020nucleus].
:::

---

## Case Study: Röntgenblick in `Qwen3-0.6B` mit Weltliteratur und Kontrollsatz

*Stufe 2: Anwendung & empirische Analyse*

:::slides-only{layout="section" minutes="0.5"}
# 4. Case Study: Röntgenblick in Qwen3-0.6B
## Sieben Klassiker der Weltliteratur, ein offener Kontrollsatz und Base vs. Instruct
:::

### Versuchsaufbau und PyTorch-Inspektion

Statt abstrakter Prinzipien öffnen wir nun ein **echtes, frei lizenziertes Sprachmodell der aktuellen Generation** (**`Qwen/Qwen3-0.6B-Base`** und **`Qwen/Qwen3-0.6B`**, Apache 2.0, `596 Mio.` Parameter [@yang2025qwen3]) direkt in **PyTorch** auf dem eigenen Rechner (`cuda` $\rightarrow$ Apple Silicon `mps` $\rightarrow$ `cpu`). Wir prüfen genau **acht Sätze**: **sieben gemeinfreie Klassiker der Weltliteratur** in vier Sprachen (Deutsch, Englisch, Spanisch, Chinesisch) sowie **einen neu formulierten, nicht memorierbaren deutschen Kontrollsatz**.

Der folgende kurze PyTorch-Ausschnitt zeigt, wie wenige Zeilen Code genügen, um sowohl die echten Next-Token-Logits über alle `151.936` Vokabular-Tokens als auch sämtliche internen Self-Attention-Matrizen auszulesen:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 3-Stufen-Gerätewahl: NVIDIA-GPU -> Apple Silicon MPS -> CPU
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
model_id = "Qwen/Qwen3-0.6B-Base"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation="eager").to(device).eval()

prompt = "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of"
inputs = tok(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    out = model(**inputs, output_attentions=True)  # "eager" liefert exakte Attention-Matrizen

probs = torch.softmax(out.logits[0, -1] / 1.0, dim=-1)  # Temperatur T = 1.0
vals, idxs = torch.topk(probs, k=3)
for p, tid in zip(vals.tolist(), idxs.tolist()):
    print(f"{tok.decode([tid])!r:14s} -> {p*100:5.1f} %")
```

Entscheidend in diesem Code sind zwei unscheinbare Details: Zum einen sorgt `attn_implementation="eager"` dafür, daß PyTorch die explizite $n \times n$-Attention-Matrix zurückgibt statt sie im Speicher zu verschmelzen, so daß wir das Innere jeder der `28` Schichten röntgen können. Zum anderen genügt ein einziger Vorwärtsdurchlauf (`torch.no_grad()`), um die vollständige Wahrscheinlichkeitsverteilung über das gesamte Vokabular am letzten Token (`out.logits[0, -1]`) sichtbar zu machen, ganz ohne Black-Box-Magie.

:::slides-only{minutes="3" subtitle="Vier Sprachen, sieben Klassiker und ein garantierter Nicht-Memorierungs-Test"}
### Versuchsaufbau: Acht Sätze auf dem Prüfstand
<table style="font-size:0.65em;line-height:1.18;width:100%;border-collapse:collapse;">
<thead>
<tr><th style="padding:3px 6px;text-align:left;">Sprache &amp; Werk (alle gemeinfrei)</th><th style="padding:3px 6px;text-align:left;">Was macht diesen Satz für ein LLM schwierig?</th><th style="padding:3px 6px;text-align:left;white-space:nowrap;">Qwen3 (GPT-2)</th></tr>
</thead>
<tbody>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kafka, <em>Verwandlung</em></strong></td><td style="padding:2.5px 6px;">Seltene deutsche Komposita &amp; Test für Literatur-Memorierung (<code>Ungeziefer</code>)</td><td style="padding:2.5px 6px;white-space:nowrap;"><code>33</code> (<code>42</code>)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kafka, <em>Der Proceß</em></strong></td><td style="padding:2.5px 6px;">Fernbezug über Nebensatz bis Verb-Endstellung (<code>verleumdet … wurde … verhaftet</code>)</td><td style="padding:2.5px 6px;white-space:nowrap;"><code>31</code> (<code>44</code>)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Goethe, <em>Faust I</em></strong></td><td style="padding:2.5px 6px;">Historisches Deutsch &amp; Fakultäts-Aufzählung (<code>Philosophie, Juristerei, Medizin …</code>)</td><td style="padding:2.5px 6px;white-space:nowrap;"><code>20</code> (<code>25</code>)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>EN: Shakespeare, <em>Hamlet</em></strong></td><td style="padding:2.5px 6px;">Hochfrequentes Englisch (1 Token je Wort/Zeichen), feste Wendung (<code>question</code>)</td><td style="padding:2.5px 6px;white-space:nowrap;"><code>11</code> (<code>11</code>)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>EN: Dickens, <em>Two Cities</em></strong></td><td style="padding:2.5px 6px;">Struktureller Parallelismus &amp; Gegensatz-Bezug (<code>wisdom ↔ foolishness</code>)</td><td style="padding:2.5px 6px;white-space:nowrap;"><code>26</code> (<code>26</code>)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>ES: Cervantes, <em>Quijote</em></strong></td><td style="padding:2.5px 6px;">Romanische Verb-Konjugation &amp; Reflexivform (<code>no quiero acordarme</code>)</td><td style="padding:2.5px 6px;white-space:nowrap;"><code>14</code> (<code>20</code>)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>ZH: <em>Three Kingdoms</em></strong></td><td style="padding:2.5px 6px;"><strong>Null Leerzeichen</strong> + Spiegelmuster <code>分久必合，合久必[分]</code> + Tokenizer-Bias</td><td style="padding:2.5px 6px;white-space:nowrap;"><code>13</code> (<code>30</code>)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kontrollsatz (Kaffee)</strong></td><td style="padding:2.5px 6px;"><strong>Garantiert nie gesehen:</strong> offene Fortsetzung nach <code>… über den [?]</code></td><td style="padding:2.5px 6px;white-space:nowrap;"><code>23</code> (<code>34</code>)</td></tr>
</tbody>
</table>

> **Fragestellung der Fallstudie:** Wie löst `Qwen3-0.6B` diese acht unterschiedlichen sprachlichen Hürden im Inneren, und wo stößt ein `0,6-Mrd.`-Modell ehrlich an seine Grenzen?
<!-- notes -->
Erklären Sie das Experiment wie einen medizinischen Belastungstest. Jeder Satz prüft eine andere Fähigkeit des Transformers: vom chinesischen Zeichenstrom ohne Leerzeichen über Dickens' Parallelismus bis zum offenen deutschen Alltagssatz, den das Modell unmöglich auswendig kennen kann.
:::

### Alle acht Sätze im Detail: Schwierigkeit, Mechanik im LLM und echtes Meßergebnis

Die folgende Auswertung dokumentiert für **jeden einzelnen unserer acht Sätze**, welche sprachliche Schwierigkeit vorliegt, was im Inneren von `Qwen3-0.6B-Base` passiert und welches **echte Ergebnis** das Modell im PyTorch-Lauf geliefert hat. *(Zur Orientierung für die **Entropie $H$ in Bit** aus Vorlesung 05: Werte nahe `0 Bit` bedeuten fast `100 %` Sicherheit auf ein einzelnes Token; hohe Werte von `6` bis `9 Bit` zeigen breite Unsicherheit über viele plausible Fortsetzungen im `151.936`-Token-Vokabular.)*

1. **EN: William Shakespeare, *Hamlet* (~1600):** *„To be, or not to be, that is the …“* (Original: `question`)
   - *Schwierigkeit:* Kurzer Satz aus extrem häufigen englischen Alltagswörtern; erst die gesamte feste Wendung erzwingt eindeutig `question`.
   - *Mechanik & echtes Meßergebnis:* Alle drei Tokenizer (`GPT-2`, `GPT-4o`, `Qwen3`) kodieren den Satz verlustfrei in exakt **`11` Tokens** (`1` Token je Wort bzw. Satzzeichen). Die FFN-Gewichte haben diesen weltberühmten englischen Klassiker tief komprimiert: **`Qwen3-0.6B-Base` sagt `' question'` mit `97,1 %` Wahrscheinlichkeit vorher** (Entropie nur **`0,35 Bit`**: extreme Memorierung!).
2. **EN: Charles Dickens, *A Tale of Two Cities* (1859):** *„It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of …“* (Original: `foolishness`)
   - *Schwierigkeit:* Langer Parallelsatz mit doppeltem Gegensatz (`best ↔ worst`, `wisdom ↔ foolishness`). Ein Modell ohne gezielten Fernbezug verliert den Anschluß an das passende Gegenwort.
   - *Mechanik & echtes Meßergebnis:* In **Schicht 20, Kopf 9** (Abbildung 7, rechts) legt das letzte Anfrage-Token `' of'` sagenhafte **`96,1 %`** seiner gesamten Self-Attention direkt auf das sechs Tokens entfernte Schlüsselwort **`' wisdom'`**! In Kombination mit dem FFN-Wissen sagt das Modell das Subword **`' foolish'`** (`foolishness`) mit **`91,5 %`** (Entropie `0,71 Bit`) und den Folgetext `foolishness, it was the epoch of` korrekt vorher.
3. **ZH: Luo Guanzhong, *Die Geschichte der Drei Reiche* (*Romance of the Three Kingdoms*, 14. Jh.):** `话说天下大势，分久必合，合久必…` (Original: `分`, *„Was lange getrennt ist, muß sich vereinen; was lange vereint ist, muß sich trennen“*)
   - *Schwierigkeit:* **Kein einziges Leerzeichen**, nicht-lateinische Schrift und ein symmetrisches Spiegelmuster (`分久必合` $\leftrightarrow$ `合久必[分]`).
   - *Mechanik & echtes Meßergebnis:* Der alte `GPT-2`-Tokenizer zerschießt die `15` Zeichen in `30` rohe Byte-Tokens; `Qwen3` komprimiert sie dank mehrsprachigem BPE-Vokabular auf nur **`13` Tokens** (`2,3×` kompakter). Im Inneren fokussiert **Schicht 7, Kopf 12** (Abbildung 7, links) **`92,5 %`** der Aufmerksamkeit des letzten Zeichens `'必'` exakt auf das Spiegel-Zeichen **`'合'`**, und die Ausgabeschicht liefert das Originalzeichen **`'分'` mit `98,3 %` Sicherheit** (Entropie nur **`0,17 Bit`**)!
4. **DE: Franz Kafka, *Die Verwandlung* (1915):** *„Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren …“* (Original: `Ungeziefer`)
   - *Schwierigkeit:* Langes deutsches Satzgefüge mit seltenem Adjektiv (`ungeheueren`) und literarischem Zielwort (`Ungeziefer`), das im Deutschen mehrfach in Subwords zerfällt (`33` Tokens in `Qwen3`, `42` in `GPT-2`).
   - *Mechanik & ehrliches Meßergebnis:* Hier zeigt das kompakte **`0,6-Mrd.`-Modell** eine lehrreiche **Kapazitäts- und Sprach-Grenze**: Während es englische und chinesische Klassiker mit `91–98 %` auswendig kennt, reicht der deutschsprachige Anteil in `0,6 Mrd.` Parametern nicht zur wörtlichen Memorierung von *Die Verwandlung*! Die Entropie springt auf **`7,61 Bit`** (Top-Kandidaten: `','` `6,2 %`, `' Zust'` [`Zustand`] `6,2 %`, `' Sch'` `4,2 %`), und das Modell schreibt sprachlich makellos, aber literarisch falsch weiter: *„…, ungewöhnlichen Zustand“*.
5. **DE: Franz Kafka, *Der Proceß* (1925):** *„Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens …“* (Original: `verhaftet`)
   - *Schwierigkeit:* Klassische deutsche **Verb-Endstellung (Satzklammer)**: Zwischen dem Kontextwort (`verleumdet`) samt Hilfsverb (`wurde`) und dem gesuchten Satzende liegen ein Nebensatz und mehrere Satzglieder.
   - *Mechanik & echtes Meßergebnis:* Bemerkenswert ist die **Trennung von Grammatik und Fakten-Memorierung**: In **Schicht 22, Kopf 8** springt die Self-Attention des End-Tokens (`'ens'` von *„Morgens“*) tatsächlich zu **`62,3 %`** gezielt auf **`' wurde'`** und zu `19,2 %` auf **`' er'`** zurück. Der Transformer löst die deutsche Satzklammer also mechanisch sauber! Für das konkrete literarische Wort `verhaftet` fehlt dem `0,6B`-Modell jedoch die Memorierung (Entropie `7,34 Bit`, Top-1 `' in'` mit `9,5 %` $\rightarrow$ *„… in einem Haus in der Nähe von Berlin“*).
6. **DE: J. W. von Goethe, *Faust I* (1808):** *„Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch …“* (Original: `Theologie`)
   - *Schwierigkeit:* Historisches Deutsch (`Juristerei`), Versrhythmus und thematische Aufzählung klassischer Fakultäten.
   - *Mechanik & echtes Meßergebnis:* Auch hier ist *Faust I* in `0,6 Mrd.` Parametern nicht fest memoriert (Entropie `8,70 Bit`, Top-1 `' das'` `4,9 %`), doch das Modell erkennt das **semantische Muster der Studienfächer**: Schon auf Rang 3 taucht **`' Psych'`** (`Psychologie`, `3,0 %`) auf: Der Kontext `Philosophie, Juristerei, Medizin` lenkt die Wahrscheinlichkeiten trotz fehlender Memorierung sinnvoll in den Hochschul-Wortraum!
7. **ES: Miguel de Cervantes, *Don Quijote* (1605):** *„En un lugar de la Mancha, de cuyo nombre no quiero …“* (Original: `acordarme`)
   - *Schwierigkeit:* Spanische Reflexiv- und Verbform nach `no quiero …` (`14` Tokens in `Qwen3` vs. `20` in `GPT-2`).
   - *Mechanik & echtes Meßergebnis:* Statt des literarischen Originals `acordarme` wählt `Qwen3-0.6B-Base` das im modernen Spanisch nach `no quiero` häufigste Infinitiv-Verb **`' hablar'`** (*„nicht sprechen“*, **`33,5 %`**, gefolgt von `' saber'` `4,5 %` und `' decir'` `3,7 %`; Entropie `5,74 Bit`). Erneut schlägt allgemeine Sprachstatistik fehlende Werk-Memorierung.
8. **DE: Offener Kontrollsatz (garantiert nicht memorierbar):** *„Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den …“*
   - *Schwierigkeit:* Komplett neu formulierter Alltagssatz: Es gibt **keine** einzig richtige Lösung, sondern ein plausibles Wortfeld maskuliner Objekte nach `über den …`.
   - *Mechanik & echtes Meßergebnis:* Das Modell engt den Wortraum sinnvoll auf konkrete Büro- und Alltagsgegenstände ein, doch die Wahrscheinlichkeit verteilt sich breit (Entropie **`6,27 Bit`**), und enthüllt zugleich die **Subword-Mechanik des Deutschen**: Weil lange deutsche Substantive in BPE oft aufgespalten werden, stehen an der Spitze Wortanfänge wie **`' T'`** (`34,3 %`, führt gierig zu *„Tisch“*), **`' K'`** (`3,6 %`, z. B. *Kopf/Kollegen*), **`' Sch'`** (`2,6 %`, *Schreibtisch/Schoß*), **`' gan'`** (`2,5 %`, *ganzen*), **`' St'`** (`1,8 %`, *Stuhl*) und **`' Kop'`** (`1,5 %`).

### Röntgenbild 1 & 2: Attention-Heatmaps und Temperatur-Effekt

Die beiden folgenden Grafiken verdichten unsere Messungen visuell: Abbildung 7 zeigt die **echten kausal maskierten Self-Attention-Matrizen** für *Three Kingdoms* und *Dickens* (mit der klar sichtbaren unteren Dreiecksform durch die kausale Maske). Abbildung 8 stellt die **echte Next-Token-Verteilung** der starken Memorierung (*Hamlet*, `97,1 %`, `0,35 Bit`) unmittelbar neben unseren offenen deutschen Kontrollsatz (`34,3 %`, `6,27 Bit`) unter drei Temperaturen ($T = 0{,}25$, $1{,}00$ und $1{,}60$).

![Zwei echte Self-Attention-Heatmaps aus Qwen3-0.6B-Base: links Three Kingdoms Schicht 7 Kopf 12 mit 92,5 Prozent Fokus von 必 auf 合, rechts Dickens Schicht 20 Kopf 9 mit 96,1 Prozent Fokus von of auf wisdom](/figures/10-attention-heatmap-qwen3.png)

:::slides-only{minutes="3.5" subtitle="Echte Aufmerksamkeitsgewichte direkt aus den PyTorch-Schichten ausgelesen"}
### Röntgenbild 1: Self-Attention in Qwen3-0.6B-Base
<div class="ml-fig">
  <img src="/figures/10-attention-heatmap-qwen3.png" alt="Echte Self-Attention-Heatmaps aus Qwen3-0.6B-Base für Three Kingdoms und Dickens" style="max-height: 295px;" />
</div>

> **Sichtbarer Beweis:** Ohne jede Regel programmiert zu haben, legt Kopf 12 (`92,5 %`) das Spiegelzeichen `合` und Kopf 9 (`96,1 %`) das Parallelwort `wisdom` direkt auf das letzte Token; oberhalb der Diagonale blockiert die kausale Maske.
<!-- notes -->
Weisen Sie auf drei Dinge im Bild hin: (1) das helle graue Dreieck oben rechts ist die kausale Maske (Zukunft gesperrt); (2) links springt das letzte Zeichen „必“ zu 92 % exakt auf das Spiegel-Zeichen „合“; (3) rechts springt das letzte „of“ zu 96 % über 6 Tokens hinweg direkt auf „wisdom“, um das Gegenwort „foolishness“ vorzubereiten!
:::

![Zwei echte Next-Token-Balkendiagramme aus Qwen3-0.6B-Base für Temperatur 0,25, 1,00 und 1,60: links extrem spitzer Memorierungs-Peak bei Hamlet mit 97,1 Prozent, rechts breite Verteilung auf dem offenen Kaffee-Kontrollsatz mit 34,3 Prozent und Subword-Anfängen](/figures/10-temperatur-next-token.png)

:::slides-only{minutes="3.5" subtitle="Spitzer Memorierungs-Peak vs. breite Alltags-Verteilung unter Temperatur T"}
### Röntgenbild 2: Next-Token-Verteilung und Temperatur-Effekt
<div class="ml-fig">
  <img src="/figures/10-temperatur-next-token.png" alt="Next-Token-Wahrscheinlichkeiten für Hamlet vs offenen deutschen Kontrollsatz unter drei Temperaturen" style="max-height: 272px;" />
</div>

> **Doppelter Befund:** Bei `Hamlet` dominiert `question` selbst bei $T=1{,}0$ mit **`97,1 %`**; beim Kaffee-Satz verteilt sich die Masse (`6,27 Bit`) über **Subword-Anfänge** (`·T`, `·Sch`; `·` = Leerzeichen).
<!-- notes -->
Erklären Sie rechts das spannende BPE-Detail: Warum steht dort „·T“ statt „·Tisch“? Weil deutsche Substantive im BPE-Vokabular häufig in Anfangs- und Endsilben zerlegt sind („·T“ + „isch“). Das Modell erzeugt manche deutschen Wörter also in zwei oder drei aufeinanderfolgenden Token-Schritten!
:::

:::slides-only{minutes="3" subtitle="Was unser ehrlicher Test auf 0,6 Mrd. Parametern über Sprache und Halluzinationen enthüllt"}
### Realitätscheck auf 0,6 Mrd. Parametern: Kapazität & Sprach-Bias
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Wo <code>Qwen3-0.6B-Base</code> glänzt (EN &amp; ZH)</strong>
<ul>
<li><strong>Three Kingdoms (ZH):</strong> <code>分</code> mit <strong><code>98,3 %</code></strong> (<code>0,17 Bit</code>).</li>
<li><strong>Shakespeare <em>Hamlet</em> (EN):</strong> <code>question</code> mit <strong><code>97,1 %</code></strong> (<code>0,35 Bit</code>).</li>
<li><strong>Dickens <em>Two Cities</em> (EN):</strong> <code>foolish(ness)</code> mit <strong><code>91,5 %</code></strong> (<code>0,71 Bit</code>).</li>
<li><strong>Grammatik-Fernbezug (DE):</strong> Bei Kafkas <em>Proceß</em> blickt Schicht 22 / Kopf 8 zu <code>62,3 %</code> korrekt auf <code>wurde</code> zurück!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wo <code>0,6 Mrd.</code> Parameter ehrlich scheitern (DE &amp; ES)</strong>
<ul>
<li><strong>Kafka (<em>Verwandlung</em>):</strong> Statt <code>Ungeziefer</code> schreibt es flüssig <em>„…, ungewöhnlichen Zustand“</em> (<code>7,61 Bit</code>).</li>
<li><strong>Goethe (<em>Faust I</em>):</strong> Erkennt das Studienfach-Muster (<code>Psych</code> auf Rang 3), aber kennt <code>Theologie</code> nicht.</li>
<li><strong>Cervantes (<em>Quijote</em>):</strong> Wählt häufiges <code>hablar</code> (<code>33,5 %</code>) statt <code>acordarme</code>.</li>
<li><strong>Lehre:</strong> Kleines Modell + kleinerer DE/ES-Korpusanteil = <strong>flüssige Plausibilität statt Faktenwissen!</strong></li>
</ul>
</div>
</div>
</div>

> **Live-Beweis für Halluzinationen:** Ein Sprachmodell schweigt nicht, wenn es ein Werk nicht kennt: Es füllt die Lücke mit der sprachlich plausibelsten Fortsetzung (**Gegenmaßnahmen in VL 11**).
<!-- notes -->
Das ist einer der wertvollsten Momente der ganzen Vorlesung: Kein geschöntes Marketing-Beispiel, sondern ein echter wissenschaftlicher Befund! Das chinesisch/englisch stark vortrainierte 0,6B-Modell kennt Hamlet, Dickens und Three Kingdoms zu 91–98 %, improvisiert bei Kafka, Goethe und Cervantes aber grammatisch makellos am Original vorbei.
:::

### Röntgenbild 3: Pre-Training vs. Post-Training live bewiesen

Zum Abschluß unserer Fallstudie stellen wir exakt dieselbe kurze Fachfrage (**„Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist.“**) an drei Modi desselben `0,6-Mrd.`-Bauplans:

1. **`Qwen3-0.6B-Base` (ausschließlich Pre-Training):**
   > *„Was sind die Hauptursachen und die Auswirkungen von Overfitting? Overfitting ist ein Problem in der statistischen Modellierung, bei dem ein Modell zu viel Daten in die Trainingsdaten einfließt…“*
   - **Diagnose:** Das Basismodell versteht den Satz nicht als Auftrag an einen Assistenten, sondern vervollständigt ihn wie ein Übungsblatt im Internet: Es **erfindet spontan eine zweite Prüfungsfrage**, bevor es holprig weiterschreibt!
2. **`Qwen3-0.6B` (Post-Training: SFT + Alignment, *Non-Thinking*-Modus):**
   > *„Overfitting ist das Problem, bei dem das Model zu viel Daten in den Trainingsdaten einbezieht, was es nicht effektiv nutzen kann. Es führt dazu, dass das Modell zu gut überfitzt und die Vorhersagefehler steigen…“*
   - **Diagnose:** Das Post-Training wirkt sofort auf die **Rolle** (direkte Antwort statt Gegenfrage), doch bei nur `0,6 Mrd.` Parametern auf Deutsch zeigt sich noch sprachliche und fachliche Unschärfe (*„überfitzt“*).
3. **`Qwen3-0.6B` (Post-Training + *Thinking*-Modus aktiviert):**
   > `<think>` *„Okay, so the user wants me to explain overfitting in two sentences… First sentence: Overfitting occurs when a model learns too much from the training data, leading to poor generalization. Second sentence: This results in the model being better at the training set but less accurate on new, unseen data…“* `</think>` → danach deutsche Zusammenfassung.
   - **Diagnose:** Im *Thinking*-Modus wechselt das kleine Modell intern in seine stärkste Trainingssprache (**Englisch**!), strukturiert dort die fachlich **völlig korrekte** Zwei-Satz-Definition (*trainingsstark, schwach auf neuen ungesehenen Daten*) und formuliert erst danach die deutsche Antwort. Ein anschaulicheres Live-Beispiel für die Wirkung von **Post-Training, Sprach-Schwerpunkt und Test-Time-Reasoning (zusätzliche Denkschritte zur Antwortzeit, VL 13)** gibt es kaum!

:::slides-only{minutes="3.5" subtitle="Exakt dieselbe Frage an Base, Non-Thinking und Thinking (0,6 Mrd. Parameter)"}
### Röntgenbild 3: Pre-Training vs. Post-Training im Direktvergleich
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
<li><strong>Ausgabe:</strong> Antwortet direkt als Assistent, aber auf Deutsch mit <code>0,6B</code> noch holprig (<em>„zu gut überfitzt“</em>).</li>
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

Probieren Sie nun alle drei Mechanismen (**Temperatur $T$ & Top-$p$**, **BPE-Tokenizer (`GPT-2` vs. `Qwen3`)** und **klickbare Self-Attention**) direkt hier im interaktiven Explorer aus. Alle Werte stammen exakt aus unserem **`Qwen3-0.6B-Base`**-PyTorch-Lauf (die Softmax- und Top-$p$-Neuberechnung bei Reglerbewegung läuft mathematisch exakt im Browser). Für eigene beliebige Sätze nutzen Sie das zugehörige PyTorch-Notebook (`10_qwen3_einblick_pytorch.ipynb`, automatische `cuda`/`mps`/`cpu`-Wahl).

:::marimo{title="Interaktiver Transformer-, Tokenizer- & Decoding-Explorer (Qwen3-0.6B)" source="/notebooks/marimo/10_transformer_qwen3_explorer.py" description="Erkunden Sie die echten Qwen3-0.6B-Base-Logits aller 8 Testsätze unter Temperatur T und Top-p, vergleichen Sie farbige BPE-Token-Chips (GPT-2 vs. Qwen3) und klicken Sie einzelne Wörter an, um ihre realen Self-Attention-Gewichte sichtbar zu machen."}
:::

:::slides-only{minutes="4" subtitle="Echte Qwen3-0.6B-Logits, Tokenizer-Chips und klickbare Attention direkt im Browser"}
### Live-Demo: Transformer-, Tokenizer- & Decoding-Explorer
<div style="margin:0.05rem 0 0.15rem;">
  <iframe src="/marimo/10_transformer_qwen3_explorer/index.html?embed=1" title="Transformer Explorer Qwen3" style="width:100%;height:274px;border:1px solid rgba(136,208,255,0.28);border-radius:10px;background:#ffffff;"></iframe>
</div>

> **Live ausprobieren:** (1) Temperatur $T$ auf dem offenen Kaffee-Satz von `0,20` auf `1,65` ziehen & *„Nächstes Token ziehen“* klicken; (2) im Tab **Tokenizer** *Three Kingdoms* vergleichen; (3) im Tab **Attention** einzelne Wörter anklicken.
<!-- notes -->
Empfohlener 3-Minuten-Hörsaal-Ablauf: (1) Beim offenen Kaffee-Satz erst Fokus (0,2) zeigen („T“ dominiert fast allein), dann Standard (1,0) und Kreativ (1,65), und 3× „Nächstes Token ziehen“ klicken. (2) Kurz auf Hamlet umschalten: Selbst bei T=1,0 bleibt „question“ bei 97 %. (3) Tab 2 zeigt Three Kingdoms (30 GPT-2 Byte-Chips vs. 13 Qwen3-Chips). (4) Tab 3 zeigt klickbare Attention auf Dickens („of“ → „wisdom“ 96 %).
:::

- **Übungs-Notebook (PyTorch, `cuda`/`mps`/`cpu`):** [10_qwen3_einblick_pytorch.ipynb](/notebooks/exercises/10_qwen3_einblick_pytorch.ipynb)
- **Musterlösung (PyTorch):** [10_qwen3_einblick_pytorch_loesung.ipynb](/notebooks/solutions/10_qwen3_einblick_pytorch_loesung.ipynb)

---

## Zusammenfassung und Ausblick

*Stufe 2 & 3: Synthese, Selbsttest & Forschungs-Horizont*

### Mythos vs. Realität bei Transformern und LLMs

| Verbreiteter Mythos | Technische Realität aus Vorlesung 10 |
|---|---|
| *„LLMs speichern Fakten wie eine Datenbank und schlagen Antworten nach.“* | Ein LLM erzeugt Antworten **Token für Token** aus gelernten bedingten Wahrscheinlichkeiten. Fehlt das Wissen in den Gewichten, entstehen flüssige **Halluzinationen** (wie bei Kafka/Goethe auf `0,6B`). |
| *„Transformer sind immer schneller als RNNs und LSTMs.“* | Nur beim **parallelen Training** auf GPUs! Bei der **Inferenz** kostet Attention $\mathcal{O}(n^2)$ plus wachsenden KV-Cache, während RNN/LSTM pro Schritt in $\mathcal{O}(1)$ ($\mathcal{O}(n)$ gesamt) arbeiten. |
| *„Ein Wort entspricht immer einem Token.“* | BPE zerlegt Text nach Häufigkeit in **Subwords**: Deutsch braucht spürbar mehr Tokens als Englisch; moderne Tokenizer wie `Qwen3` spalten Ziffern sogar absichtlich einzeln für bessere Arithmetik. |
| *„Heutige LLMs sind noch identisch zum Vaswani-Diagramm von 2017.“* | Der Kern (Self-Attention) bleibt, aber moderne **Decoder-Only-LLMs** streichen den Encoder und nutzen **Pre-RMSNorm**, **RoPE**, **GQA + QK-Norm** und **SwiGLU** (sowie **MoE** bei Riesenmodellen). |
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

### Selbsttest und Übungen

**Stufe 1: Verständnisfragen (Kernpfad)**
1. Warum versagt ein gewöhnliches MLP oder ein reines Wort-Häufigkeitsmodell bei dem Paar *„Der Hund beißt den Mann“* vs. *„Der Mann beißt den Hund“*, und welcher konkrete Baustein im Transformer löst dieses Problem heute?
2. Erklären Sie in eigenen Worten den Unterschied zwischen **Query ($Q$)**, **Key ($K$)** und **Value ($V$)** sowie den genauen Zweck der **kausalen Maske ($-\infty$)** im Decoder.
3. Korrigieren Sie die Aussage: *„Der Transformer hat das LSTM abgelöst, weil er bei sehr langen Texten in der Inferenz weniger Rechenaufwand hat.“*

**Stufe 2: Anwendungs- und Interpretationsaufgaben (mit Explorer & Notebook)**
4. Öffnen Sie das Notebook `10_qwen3_einblick_pytorch.ipynb` (oder Tab 2 des Explorers): Vergleichen Sie die Token-Anzahl von `GPT-2` und `Qwen3` auf einem eigenen deutschen Fachsatz sowie einer sechsstelligen Zahl und erklären Sie, warum sich das Verhältnis bei der Zahl umkehrt.
5. Stellen Sie im Explorer für den offenen Kaffee-Kontrollsatz zunächst $T = 0{,}20$ und anschließend $T = 1{,}65$ ein (bei Top-$p = 0{,}85$). Beobachten Sie die Anzahl aktiver Kandidaten und erklären Sie, warum `Qwen3-0.6B-Base` auf `Hamlet` bei beiden Einstellungen nahezu stabil bleibt, während der Kontrollsatz stark streut.

**Stufe 3: Vertiefungs-Challenge (Theorie & Code from Scratch)**
6. Berechnen Sie mit der KV-Cache-Formel aus Vertiefung 2, wie viele Gigabyte VRAM (BF16) ein `70-Mrd.`-Modell mit $L = 80$ Schichten, $H_{\text{KV}} = 8$ KV-Köpfen (GQA), $d_{\text{head}} = 128$ bei $n = 128.000$ Kontext-Tokens für **einen einzigen Nutzer** allein im KV-Cache belegt, und vergleichen Sie den Wert mit klassischer MHA ($H_{\text{KV}} = 64$). *(Optionaler Praxis-Transfer: Wer einmal selbst ein kompaktes Decoder-Only-Mini-GPT in PyTorch von Grund auf trainieren möchte (z. B. auf einem gemeinfreien deutschen Text wie Goethes Faust) findet den vollständig kommentierten Schritt-für-Schritt-Bauplan im Buch und freien Repository von **Sebastian Raschka (2024)** [@raschka2024llm].)*

<details>
<summary><strong>Lösungshinweise zum Selbsttest (alle 6 Aufgaben)</strong></summary>

1. Ein reines Wort-Häufigkeitsmodell (und selbst Attention ohne Positionssignal) behandelt Wörter wie eine ungeordnete Menge. Erst die **Positionskodierung** (heute **RoPE**, *Rotary Position Embedding* [@su2024rope]) dreht Query und Key positionsabhängig, so daß Self-Attention den relativen Abstand und die Richtung zwischen Subjekt und Objekt präzise unterscheidet.
2. **Query ($Q$)** formuliert, wonach das aktuelle Token sucht; **Key ($K$)** beschreibt, was jedes frühere Token anbietet; das skalierte Skalarprodukt + Softmax berechnet die Ähnlichkeitsgewichte; **Value ($V$)** ist der eigentliche Inhaltsvektor, der mit diesen Gewichten gemischt wird. Die **kausale Maske ($-\infty$)** setzt alle Gewichte auf künftige Positionen ($j > i$) auf exakt `0`, damit das Modell im Training nicht einfach die Lösung abliest.
3. **Korrektur:** Der Transformer gewann beim **parallelen Training auf GPUs** (Tiefe $\mathcal{O}(1)$ statt $\mathcal{O}(n)$) und durch direkte Fernbezüge ohne Engpaß-Vektor. Bei der **Inferenz** langer Sequenzen ist dagegen ein RNN/LSTM mit $\mathcal{O}(1)$ pro Schritt ($\mathcal{O}(n)$ gesamt) theoretisch günstiger als der Transformer mit $\mathcal{O}(n^2)$ Attention-Paaren und wachsendem KV-Cache!
4. Bei deutschem Text ist `Qwen3` dank seines großen, mehrsprachigen `151.936`-Vokabulars deutlich kompakter als `GPT-2` (`50.257`, englisch-zentriert). Bei Zahlen kehrt sich das Bild um, weil `Qwen3` jede Ziffer (`0`–`9`) absichtlich als einzelnes Token kodiert, um Stellenwerte und Arithmetik konsistenter zu lernen.
5. Bei `Hamlet` liegt der Logit von `' question'` meilenweit vor allen Alternativen (Entropie `0,35 Bit`, starke Pre-Training-Memorierung); selbst bei höherer Temperatur dominiert es klar. Beim offenen Kaffee-Satz liegen viele deutsche Substantiv-Anfänge eng beieinander (`6,27 Bit`), weshalb hohes $T$ die Verteilung stark abflacht und viele Kandidaten in den Top-$p$-Kern holt.
6. Mit GQA ($H_{\text{KV}} = 8$): $2 \cdot 80 \cdot 8 \cdot 128 \cdot 128.000 \cdot 2\text{ Bytes} \approx 41{,}94\text{ GB}$ (`39,1 GiB`) pro einzelnem Nutzer! Mit klassischer MHA ($H_{\text{KV}} = 64$, Faktor `8`) wären es rund **`335,5 GB` (`312,5 GiB`)**, allein für den Cache eines einzigen Nutzers völlig unbezahlbar.

</details>

### Ausblick: Jenseits von $\mathcal{O}(n^2)$ und Brücke zu Vorlesung 11 & 13

Weil der quadratische Inferenz-Aufwand $\mathcal{O}(n^2)$ und der wachsende KV-Cache bei sehr langen Dokumenten, Codebasen und Videoströmen der größte verbleibende Engpaß des Transformers sind, verlagert sich die aktuelle Forschung in drei spannende Richtungen:
- **Comeback linearer Sequenzmodelle ($\mathcal{O}(n)$):** **Mamba** (*Selective State Space Models*, **Albert Gu & Tri Dao, 2024** [@gu2024mamba]) und **xLSTM** (*Extended Long Short-Term Memory*, **Maximilian Beck, Sepp Hochreiter et al., NeurIPS 2024** [@beck2024xlstm]) verbinden paralleles GPU-Training mit **linearer Inferenz-Laufzeit $\mathcal{O}(n)$** und festem Speicher! Viele moderne Systeme kombinieren inzwischen Hybrid-Schichten aus Attention und linearen Zustandsblöcken.
- **Sparsame Riesen (MoE) und kompakte Endgeräte-Modelle (SLMs):** Während **Mixture-of-Experts** riesige Wissensspeicher bezahlbar macht, bringen destillierte **SLMs** (wie `Qwen3-0.6B` bis `4B`) fähige Assistenten datenschutzfreundlich direkt auf Laptops und Smartphones.
- **Vom Sprachmodell zur Praxis und zum Reasoning:** In **Vorlesung 11 (*Generative AI in der Praxis*)** greifen wir direkt die heute entdeckte Halluzinations-Schwäche auf und lernen **Prompt Engineering**, **Retrieval-Augmented Generation (RAG)** sowie **Bild-Diffusion** kennen. Und in **Vorlesung 13 (*Reinforcement Learning*)** öffnen wir die Black Box hinter den `<think>`-Denkschritten moderner **Reasoning-Modelle** (**DeepSeek-R1** [@guo2025deepseekr1], **Qwen3-Thinking** [@yang2025qwen3], vertieft bei **Sebastian Raschka, 2025** [@raschka2025reasoning]).

:::slides-only{minutes="3" subtitle="Lineare Sequenzmodelle, MoE, SLMs und was nächste Woche folgt"}
### Ausblick: Jenseits von $\mathcal{O}(n^2)$ und Brücke zu VL 11 & 13
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Aktuelle Architektur-Trends (2024–2026)</strong>
<ul>
<li><strong>Mamba [@gu2024mamba] &amp; xLSTM [@beck2024xlstm]:</strong> Lineare Laufzeit <em>O</em>(<em>n</em>) statt <em>O</em>(<em>n</em><sup>2</sup>) bei langen Kontexten (moderne Rückkehr rekurrenter Ideen!).</li>
<li><strong>Mixture-of-Experts (MoE):</strong> Hunderte Mrd. Parameter Wissen, aber pro Token nur ein Bruchteil aktiv.</li>
<li><strong>SLMs &amp; Reasoning-Modelle:</strong> Lokale Modelle (<code>Qwen3</code>) &amp; verstärkendes Denken (<code>DeepSeek-R1</code> [@guo2025deepseekr1]; Raschka [@raschka2024llm; @raschka2025reasoning]).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wie es im Kurs weitergeht</strong>
<ul>
<li><strong>Nächste Woche (VL 11):</strong> <em>Generative AI in der Praxis</em> (Prompt Engineering und RAG gegen Halluzinationen, plus Bild-Diffusion).</li>
<li><strong>VL 12:</strong> <em>Agentic AI</em> (wenn LLMs Werkzeuge nutzen, planen und handeln).</li>
<li><strong>VL 13:</strong> <em>Reinforcement Learning</em> (wie aus Spielen und Belohnungen moderne Reasoning-LLMs entstehen).</li>
</ul>
</div>
</div>
</div>

> **Lese-Tips für Interessierte:** Für den eigenen Nachbau eines LLMs oder Reasoning-Modells in PyTorch empfehlen sich die beiden Bücher von **Sebastian Raschka** [@raschka2024llm; @raschka2025reasoning] sowie **Alammar &amp; Grootendorst** [@alammar2024llms].
<!-- notes -->
Schlagen Sie den klaren Bogen nach vorne: Heute haben wir den Motor unter der Motorhaube zerlegt; nächste Woche (VL 11) lernen wir, ihn sicher zu fahren (Prompting, RAG, Halluzinationen, Bild-Diffusion), und in VL 13 öffnen wir den Thinking-Modus über Reinforcement Learning.
:::

---

## Literatur und weitere Links

### Primärliteratur und Lehrbücher (IEEE)

<!-- bibliography -->

### Kommentierte Lese-Empfehlungen & interaktive Werkzeuge

- **Sebastian Raschka (2024): *Build a Large Language Model (From Scratch)*** [@raschka2024llm]: Das klarste Praxisbuch für alle, die Schritt für Schritt einen eigenen GPT-Transformer samt Tokenisierung, Attention und Fine-Tuning in PyTorch nachbauen möchten (inkl. offenem Code-Repository [github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)).
- **Sebastian Raschka (2025): *Build a Reasoning Model (From Scratch)*** [@raschka2025reasoning]: Direkt weiterführende Lektüre zum Verständnis moderner *Thinking*- und Reasoning-LLMs (Vorbereitung auf **Vorlesung 13**, Code unter [github.com/rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)).
- **Jay Alammar & Maarten Grootendorst (2024): *Hands-On Large Language Models*** [@alammar2024llms]: Hervorragend illustrierte, praxisnahe Gesamtdarstellung von Embeddings über Transformer bis zu RAG und Post-Training.
- **Polo Club of Data Science (Georgia Tech): *Transformer Explainer***: Interaktive Browser-Visualisierung eines echten GPT-2-Modells direkt auf WebGPU/CPU ([poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/)).
- **Jay Alammar: *The Illustrated Transformer***: Der klassische visuelle Leitfaden zur Mechanik von Query, Key, Value und Multi-Head Attention ([jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/)).
- **Andrej Karpathy: *Let's build GPT: from scratch, in code, spelled out* & `nanoGPT`**: Einsteigerfreundlicher Video-Walkthrough (2 Std.) und minimalistischer PyTorch-Code ([github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)).
- **Tiktokenizer (Interaktiver Tokenizer-Spielplatz)**: Direkter Browser-Vergleich moderner BPE-Tokenizer auf beliebigen eigenen Texten ([tiktokenizer.vercel.app](https://tiktokenizer.vercel.app/)).
- **Christopher Olah: *Understanding LSTM Networks***: Die anschaulichste grafische Erklärung von Forget-, Input- und Output-Gate für den Webbook-Exkurs ([colah.github.io/posts/2015-08-Understanding-LSTMs](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)).
