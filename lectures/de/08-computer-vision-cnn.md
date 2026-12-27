---
id: "08"
order: 8
act: 3
title: "Computer Vision: CNNs, Data Augmentation & Transfer Learning"
subtitle: "Wie Maschinen Bilder verstehen und mit vortrainiertem Wissen effizienter erkennen"
leitfrage: "Wie „sehen“ Maschinen Bilder? Wie nutzen wir vortrainiertes Wissen und was bringt das?"
duration: "90 Min"
hasSlides: true
maxSlides: 36
maxMinutes: 95
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Wenn Sie Ihr Smartphone morgens per Blick entsperren, eine Kamera im Fahrzeug ein verschmutztes Tempolimit-Schild bei Regen erfaßt, eine Fertigungslinie Haarrisse auf Solarzellen aussortiert oder ein digitales Mikroskop tausende rote Blutkörperchen auf Malaria-Erreger prüft [@rajaraman2018malaria; @reeschanner2023malaria], löst im Hintergrund ein Spezialgebiet des Deep Learnings dieselbe Grundaufgabe: **Maschinelles Sehen (*Computer Vision*)**. Für uns Menschen wirkt das Erkennen eines Hundes, eines Gesichts oder eines violetten Punktes in einer Zelle mühelos, weil rund ein Drittel unserer Großhirnrinde auf visuelle Verarbeitung spezialisiert ist [@hubel1962receptive]. Für einen Computer dagegen existiert auf einem Foto zunächst weder „Hund“ noch „Zelle“, sondern lediglich ein riesiges Zahlengitter aus Millionen einzelner Helligkeits- und Farbpunkte.

Warum genügt dafür nicht einfach das **Mehrschichtige Perzeptron (MLP)** aus **[Vorlesung 07](/07-neuronale-netze/)**? Auf unseren 1.152 Smartphone-Sensorwerten konnte ein vollvernetztes MLP noch problemlos lernen. Ein einziges aktuelles Smartphone-Foto mit **48 Megapixeln** besteht jedoch aus 48.000.000 Bildpunkten mal drei Farbkanälen (**Rot, Grün, Blau**), also **144 Millionen Eingabezahlen** pro Bild! Würden wir ein solches Foto flachklopfen und in eine einzige verdeckte Schicht mit nur 1.000 Knoten schicken, müßte allein diese erste Schicht **144 Milliarden Verbindungsgewichte** lernen. Schlimmer noch: Rückt das fotografierte Objekt im Bild nur um zehn Pixel nach rechts, wandern sämtliche Zahlen auf völlig andere Eingangsknoten, und ein vollvernetztes MLP steht vor einem scheinbar unbekannten Datensatz.

Dieses achte Kapitel zeigt Ihnen die zwei wichtigsten Ideen, mit denen moderne Bild-KI beide Hürden überwindet:
1. **Faltungsnetze (*Convolutional Neural Networks*, CNNs):** Statt jeden Bildpunkt starr mit jedem Knoten zu verdrahten, gleiten winzige lernbare Filterfenster (oft nur 3 × 3 Pixel groß) wie eine Lupe über das gesamte Bild [@fukushima1980neocognitron; @lecun1998lenet]. Sie teilen sich ihre wenigen Gewichte über alle Bildpositionen hinweg und komprimieren Pixel schrittweise von einfachen Kanten über Texturen bis zu vollständigen Objekten (unsere **Kernthese der Kompression** aus **[Vorlesung 01](/01-einfuehrung-und-uebersicht/)** in Reinform).
2. **Wissenstransfer (*Transfer Learning*):** In der professionellen Praxis trainiert fast niemand ein großes Bildnetz bei Null. Statt dessen übernehmen wir ein **vortrainiertes Modell (*Pre-trained Backbone*)**, das auf Millionen Bildern bereits ein allgemeines Verständnis für Kanten, Formen und Oberflächen erworben hat [@deng2009imagenet; @yosinski2014transferable], und passen in **PyTorch** lediglich die obersten Schichten gezielt an unseren eigenen Anwendungsfall an. Das senkt Trainingszeit, Rechenkosten und benötigte Bildmenge oft um mehr als 90 %.

:::slides-only{minutes="2.5" subtitle="Warum klassische Netze an Pixelgittern scheitern und zwei Konzepte das Problem lösen"}
### Maschinelles Sehen im Alltag und die Grundidee moderner Bildmodelle
- **Alltagsrelevanz:** Gesichtserkennung am Smartphone, Verkehrszeichenerkennung im Auto [@ciresan2012mcdnn], optische Qualitätskontrolle sowie Radiologie & Mikroskopie [@rajaraman2018malaria].
- **Grenze vollvernetzter MLPs (VL 07):** Ein einziges 48-Megapixel-Farbfoto enthält **144 Millionen RGB-Zahlen**; ein vollvernetztes MLP explodiert in der Parameterzahl und scheitert schon an leicht verschobenen Objekten.
- **Idee 1 (CNNs):** Kleine lernbare Filter (3 × 3) gleiten über das Bild und erkennen Muster **unabhängig von ihrer Position** [@fukushima1980neocognitron; @lecun1998lenet].
- **Idee 2 (Transfer Learning):** In der Praxis startet fast niemand bei Null: Wir übernehmen auf Millionen Bildern vortrainierte Netze [@deng2009imagenet; @yosinski2014transferable] und passen sie ressourcensparend an.

> Computer Vision verbindet räumliche Kompression (kleine geteilte Filter statt Milliarden Einzelgewichte) mit vortrainiertem Vorwissen (**Transfer Learning**).
<!-- notes -->
Anschaulicher Kontrast zu Vorlesung 07: Letzte Woche hatten wir 1.152 Sensorwerte pro Zeitfenster. Heute hat schon ein kleines Smartphone-Foto über 100.000-mal mehr Zahlenwerte! Genau deshalb brauchen wir eine Architektur, die die zweidimensionale Nachbarschaft von Pixeln ausnutzt.
:::

Nach diesem achten Kapitel können Sie:
1. Erklären, wie digitale Bilder als dreidimensionale **Tensoren `(Kanäle, Höhe, Breite)`** dargestellt und normiert werden und warum vollvernetzte MLPs an **Parameter-Explosion** sowie fehlender **Verschiebungsrobustheit** scheitern.
2. Die Funktionsweise einer **2D-Faltungsschicht (`nn.Conv2d`)** mit **Filterkern (*Kernel*)**, **Schrittweite (*Stride*)** und **Rand-Auffüllung (*Padding*)** sowie von **Max-Pooling** und **Global Average Pooling** [@lin2014nin] an konkreten Zahlenbeispielen nachvollziehen [@fukushima1980neocognitron; @weng1993cresceptron; @lecun1998lenet].
3. **Datenaugmentierung (*Data Augmentation*)** fachgerecht auswählen und begründen, warum künstliche Bildvarianten **ausschließlich auf den Trainingsdaten** erzeugt werden dürfen (**Vorlesung 06**).
4. Den zweistufigen Workflow des **Transfer Learnings** (**Phase 1: eingefrorene Merkmalsextraktion** vs. **Phase 2: gezieltes Fine-Tuning mit kleiner Lernrate**) anwenden und wichtige Architekturen (**VGG16** [@simonyan2015vgg], **ResNet50** [@he2016resnet], **MobileNetV2** [@sandler2018mobilenetv2], **EfficientNet** [@tan2019efficientnet]) nach Genauigkeit, Tiefe, Modellgröße und Geschwindigkeit einordnen.
5. In **PyTorch** (mit automatischer Beschleunigung auf NVIDIA-`CUDA` oder Apple-Silicon-`MPS`) eine lecksichere medizinische Fallstudie auf **27.558 echten Malaria-Zellbildern** [@rajaraman2018malaria] umsetzen, typische Praxis-Fehler (**falsche Kanal-Skalierung, Domain Shift, Patienten-Leakage**) erkennen und die Brücke zu **Vision Transformern** [@dosovitskiy2021vit] sowie **Explainable AI (Vorlesung 09)** schlagen.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# 1. Kurze Einführung
## Wie Computer Bilder sehen & warum MLPs daran scheitern
:::

### Wie „sieht“ ein Computer ein Bild? Pixel-Matrizen und RGB-Kanäle

Zoomen Sie in ein beliebiges digitales Foto weit genug hinein, löst sich jedes Motiv in ein Schachbrett winziger einfarbiger Quadrate auf: die **Bildpunkte (*Pixel*, kurz für *Picture Elements*)**.

- **Graustufenbilder (1 Kanal):** Ein Schwarz-Weiß-Bild der Höhe $H$ und Breite $W$ ist eine zweidimensionale Zahlenmatrix der Form $(1, H, W)$. Bei üblichen 8-Bit-Bilddateien (`.jpg`, `.png`) speichert jeder Bildpunkt eine ganze Zahl zwischen **0 (tiefschwarz)** und **255 (reinweiß)**, insgesamt also $2^8 = 256$ Abstufungen *(Vorsicht vor einem häufigen Zählfehler: Weil die Zählung bei 0 beginnt, lautet der höchste Pixelwert **255** und nicht 256!)*.
- **Farbbilder (3 RGB-Kanäle):** Ein normales Farbfoto legt drei solcher Helligkeitsgitter exakt übereinander: einen Kanal für **Rot (R)**, einen für **Grün (G)** und einen für **Blau (B)**. Wo alle drei Kanäle den Wert 255 tragen, sehen wir Weiß; wo Rot und Blau hoch sind und Grün niedrig ist, entsteht genau jenes Violett, das uns gleich bei angefärbten Malaria-Erregern unter dem Mikroskop wiederbegegnen wird. In **PyTorch** wird jedes Einzelbild standardmäßig in der Reihenfolge **`(Kanäle C, Höhe H, Breite W)`** gespeichert (z. B. `(3, 224, 224)`), ein Mini-Batch aus $B = 32$ Bildern entsprechend als vierdimensionaler Tensor `(32, 3, 224, 224)` *(in älteren Bibliotheken wie Keras/PIL begegnet Ihnen oft die Reihenfolge `(H, W, C)`; `torchvision` übernimmt diese Umstellung beim Laden automatisch)*.
- **Pflichtschritt Normierung (warum rohe Werte von 0 bis 255 das Lernen ausbremsen):** Würden wir unskalierte Pixelwerte bis 255 direkt in eine Schicht einspeisen, entstünden schon beim ersten Skalarprodukt $\sum w_i x_i$ große, ausschließlich positive Summen. Das hat zwei gravierende Nachteile: Erstens drückt es Aktivierungen in extreme Wertebereiche, so daß Gradienten stark schwanken und man die Lernrate künstlich klein halten muß; zweitens erzwingen rein positive Eingaben ($x_i \ge 0$), daß alle Gewichte eines Neurons in einem Schritt nur gemeinsam steigen oder fallen können (langsamer Zickzack-Pfad im Verlustgebirge, vgl. **Vorlesung 04 & 07**). Deshalb erfolgt vor jedem Bildtraining eine zweistufige Normierung (Abbildung 1):
  1. **Skalierung (`ToTensor`):** Teilen aller Ganzzahlen durch **255,0** überführt das Raster [0..255] verlustfrei in Fließkommazahlen aus [0,0..1,0].
  2. **Kanalweise Standardisierung (`Normalize`):** Pro Farbkanal $c \in \{R, G, B\}$ ziehen wir den Kanal-Mittelwert $\mu_c$ ab und teilen durch die Kanal-Standardabweichung $\sigma_c$: $x_c^{\text{norm}} = (x_c - \mu_c) / \sigma_c$. Damit schwanken alle Eingaben ausgewogen um **0** (mit Streuung 1). Beim **Transfer Learning** setzen wir hier zwingend die Original-Statistiken des Vortrainings ein (für **ImageNet** [@deng2009imagenet]: $\mu = [0{,}485;\; 0{,}456;\; 0{,}406]$ und $\sigma = [0{,}229;\; 0{,}224;\; 0{,}225]$), damit die vortrainierten Filter genau die Werteverteilung vorfinden, für die ihre Gewichte einst kalibriert wurden.

:::slides-and-book{minutes="2.0" subtitle="Vom Mikroskopfoto über 8-Bit-Pixelzahlen und drei RGB-Gitter zum normierten PyTorch-Tensor" title="Wie „sieht“ ein Computer ein Bild? Vom Foto zum 3D-Tensor"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/08-bild-als-rgb-tensor.png" alt="Vierstufige Bildleiste an einer echten infizierten NIH-Blutzelle: 1. Farbbild (128x128 Pixel = 49.152 Farbwerte mit gelbem Lupenrahmen auf dem Parasiten), 2. Lupe auf einen 6x6-Pixelausschnitt mit den ganzzahligen 8-Bit-Helligkeitswerten des Grünkanals zwischen 71 und 143, 3. Zerlegung in den dreidimensionalen PyTorch-Tensor (C=3, H, W) aus drei getrennten Helligkeitsgittern R, G und B, 4. Histogramm nach Normierung (x/255 minus mu geteilt durch sigma), zentriert um 0 für stabile Gradienten" />
<span class="ml-caption"><strong>Abbildung 1:</strong> Vom digitalen Foto zum trainingsfertigen 3D-Tensor <code>(C = 3, H, W)</code> in vier Schritten: Jedes Farbbild besteht aus drei übereinanderliegenden Ganzzahl-Gittern (0..255; Panel 2 zeigt den Grünkanal), die vor dem Training auf [0, 1] skaliert und kanalweise um 0 standardisiert werden.</span>
</div>

> Für den Computer ist ein Foto kein Bedeutungsbild, sondern ein dreidimensionaler Tensor `(C, H, W)` aus Hunderttausenden bis Millionen normierter Zahlenwerte.
<!-- notes -->
In der vierstufigen Bildleiste sieht man den Weg auf einen Blick: Links die Blutzelle, daneben in der 6×6-Lupe die echten 8-Bit-Ganzzahlen des Grünkanals zwischen 71 (dunkler Parasit) und 143 (helles Zellplasma), daneben die drei getrennten Farbmatrizen R, G, B und ganz rechts die um 0 zentrierte Verteilung nach (x/255 − μ) / σ.
:::

:::slides-only{minutes="2.0" subtitle="Digitale Bilder als Zahlenwürfel & Pflichtschritt Normierung"}
### Pixel-Tensoren, RGB-Kanäle & Normierung in PyTorch
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Vom Foto zum 3D-Zahlenwürfel</strong>
<ul>
<li><strong>Graustufen:</strong> 1 Gitter <code>(1, H, W)</code> von <strong>0 (schwarz) bis 255 (weiß)</strong> (256 Stufen ab 0!).</li>
<li><strong>Farbbild (RGB):</strong> 3 Gitter für <strong>Rot, Grün, Blau</strong> → PyTorch-Form <code>(C, H, W)</code>, Batch <code>(B, C, H, W)</code>.</li>
<li><strong>Umstellung:</strong> <code>torchvision</code> wandelt PIL-/NumPy-Form <code>(H, W, C)</code> automatisch in <code>(C, H, W)</code> um.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Warum Normierung Pflicht bleibt (VL 07)</strong>
<ul>
<li><strong>1. Skalieren (<code>ToTensor</code>, / 255,0):</strong> Bringt rohe Pixel aus [0..255] verlustfrei in [0,0..1,0].</li>
<li><strong>2. Zentrieren (<code>Normalize</code>, (<em>x</em> − <em>μ</em>) / <em>σ</em>):</strong> Mittelwert 0, Streuung 1 je Kanal → stabile Gradienten.</li>
<li><strong>Transfer Learning:</strong> Zwingend mit den Original-Statistiken des Vortrainings (z. B. ImageNet) normieren!</li>
</ul>
</div>
</div>
</div>

> **Praxis-Regel:** Rohe 8-Bit-Pixel (0..255) bremsen Gradienten aus; `ToTensor` und kanalweises `Normalize` sind vor jedem Bildtraining Pflicht.
<!-- notes -->
Kurz die zwei Schritte festigen: Erstens die Achsenreihenfolge `(C, H, W)` in PyTorch statt `(H, W, C)` in älteren Keras-/PIL-Pipelines, zweitens der Grund für die Normierung auf Mittelwert 0 und Streuung 1 – exakt wie bei den tabellarischen Merkmalen in Vorlesung 04 und 07.
:::

### Warum vollvernetzte MLPs an Bildern scheitern

Stellen Sie sich vor, wir sollen auf Fotos zuverlässig erkennen, ob ein Hund zu sehen ist oder ob eine Blutzelle einen Malaria-Parasiten trägt. Schon auf kleinen Standardbildern der Größe 224 × 224 Pixel (3 × 224 × 224 = 150.528 Zahlenwerte) scheitert das vollvernetzte MLP aus **Vorlesung 07** an zwei grundlegenden Problemen:

1. **Die Parameter-Explosion (Verlust der räumlichen Nachbarschaft):** Um ein Bild in `nn.Linear` einzuspeisen, muß man das 2D-Raster zu einem langen 1D-Vektor aus 150.528 Zahlen flachklopfen (`Flatten`). Dadurch vergißt das Netz sofort, daß Pixel (10, 15) direkt über Pixel (11, 15) liegt! Verbindet man diese 150.528 Eingänge vollvernetzt mit einer ersten verdeckten Schicht aus 1.000 Knoten, entstehen allein in dieser ersten Schicht $(150.528 + 1) \times 1.000 = \mathbf{150.529.000}$ Gewichte (rund 600 MB Speicherplatz nur für Schicht 1). Auf normalen Datensätzen lernt ein solches Monster-Netz Hintergrund-Zufälle sofort auswendig (**massives Overfitting**).
2. **Fehlende Verschiebungsrobustheit (*Translation Invariance / Equivariance*):** Betrachten Sie die beiden echten Labrador-Aufnahmen in Abbildung 2 (links): Es handelt sich zweifellos um dieselbe Hunderasse, doch Blickrichtung, Körperhaltung, Ausleuchtung, Bildausschnitt und Grashintergrund unterscheiden sich komplett. Vergleicht man Aufnahme A und Aufnahme B **Pixel für Pixel an festen Koordinaten**, stimmt fast kein einziger Eingangswert überein! Ein vollvernetztes MLP, das in Aufnahme A an den Koordinaten (45, 30) eine Hundeohr-Kante gelernt hat, muß dieselbe Hundeohr-Kante an Position (50, 95) von Grund auf über völlig andere Gewichte neu erlernen. Ebenso kann in der Mikroskopie ein Malaria-Erreger links oben, mittig oder ganz am unteren Zellrand liegen: Eine Diagnose darf niemals davon abhängen, an welcher Pixel-Adresse ein gesuchtes Merkmal zufällig auftritt.

:::slides-only{minutes="2.5" subtitle="Zwei fundamentale Hürden bei Bilddaten"}
### Warum scheitern vollvernetzte MLPs (VL 07) an Fotos?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Problem 1: Parameter-Explosion</strong>
<ul>
<li>Ein moderates 224 × 224-RGB-Bild besitzt bereits <strong>150.528 Eingabewerte</strong> (ein 48-MP-Foto: 144 Mio.!).</li>
<li>Vollvernetzte Schicht mit 1.000 Knoten:<br/>150.528 × 1.000 + 1.000 ≈ <strong>150,5 Mio. Gewichte allein in Schicht 1!</strong></li>
<li><strong>Folge:</strong> Enormer Speicherbedarf &amp; sofortiges Auswendiglernen zufälliger Pixelmuster.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Problem 2: Starre Pixel-Koordinaten</strong>
<ul>
<li><code>Flatten</code> zerstört die 2D-Nachbarschaft (oben/unten/nebenan geht verloren).</li>
<li><strong>Varianz realer Fotos:</strong> Position, Perspektive, Drehung, Zoom, Hoch-/Querformat &amp; Licht wechseln ständig.</li>
<li><strong>Folge:</strong> Verschiebt sich ein Objekt um wenige Pixel, landen seine Merkmale auf völlig anderen MLP-Gewichten!</li>
</ul>
</div>
</div>
</div>

> Ein vollvernetztes MLP prüft nur starre Koordinaten (*„Welcher Farbwert steht exakt an Pixel-Adresse (45, 30)?“*), statt ein gesuchtes Objektmuster unabhängig von seiner Position im Bild wiederzuerkennen.
<!-- notes -->
Im späteren Malaria-Experiment werden wir genau das mit Zahlen belegen: Selbst ein vollvernetztes MLP mit über 3,1 Millionen Parametern kommt auf neuen Patienten-Zellen kaum über 68 % Genauigkeit hinaus, weil der Erreger jedes Mal an einer anderen Stelle der Zelle sitzt!
:::

:::slides-and-book{minutes="2.5" subtitle="Gleiches Objekt, andere Pixel: die Lösung durch lokale Filter" title="Visuelle Varianz & lokale Kantenextraktion am echten Foto"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/08-bild-invarianz-und-sobel.png" alt="Vierteilige Gegenüberstellung an zwei realen Labrador-Fotografien: 1. Labrador Aufnahme A (Blick nach links vor hohem Gras), 2. Labrador Aufnahme B (andere Pose und Perspektive auf Rasen, so daß jeder einzelne Pixel verschoben ist), 3. Ausgabe einer PyTorch-Conv2d-Faltung für vertikale Kanten (Sobel X + ReLU mit nur 9 Gewichten hebt Beine, Brust und Schnauze überall im Bild hervor), 4. Ausgabe für horizontale Kanten (Sobel Y + ReLU hebt Rückenlinie, Bauch und Pfoten unabhängig vom Ort hervor)" />
<span class="ml-caption"><strong>Abbildung 2:</strong> Zwei reale Aufnahmen eines Labradors (Panel 1 &amp; 2; Originalfotos: Wikipedia / Wikimedia Commons, CC BY-SA 3.0 / Public Domain) unterscheiden sich an fast jeder festen Pixel-Koordinate. Eine lokale 3 × 3-Faltung (<code>nn.Conv2d</code> in PyTorch, Panel 3 &amp; 4) benötigt dagegen nur <strong>9 Zahlen</strong>, um vertikale bzw. horizontale Konturen an jeder beliebigen Bildstelle zuverlässig hervorzuheben.</span>
</div>

> **Schlüsselprinzip (Panel 3 & 4):** Ein einziger 3 × 3-Filter aus nur 9 Gewichten erkennt jede vertikale bzw. horizontale Kontur im gesamten Foto – unabhängig davon, ob das Objekt links, mittig oder rechts liegt.
<!-- notes -->
Auf Panel 1 und 2 zeigen: Für ein menschliches Auge zweimal sofort „gelber Labrador“. Für ein starres Pixelgitter an Position (100, 100) ist links helles Fell und rechts grüner Rasen. Auf Panel 3 und 4 zeigen: Schon zwei winzige 3×3-Filter schälen aus den Hunderttausenden Farbwerten die klaren Umrisse von Rücken, Beinen und Kopf heraus!
:::

### Die Kernidee und Historie der Convolutional Neural Networks (CNNs)

Wie gelangt die Natur vom rohen Lichtreiz auf der Netzhaut zur Objekterkennung? Ende der 1950er- und Anfang der 1960er-Jahre entdeckten die späteren Nobelpreisträger **David Hubel und Torsten Wiesel**, daß Nervenzellen in der primären Sehrinde (*visueller Kortex*) nicht auf das gesamte Gesichtsfeld gleichzeitig reagieren, sondern jeweils nur ein winziges lokales Fenster (**rezeptives Feld / *Receptive Field***) beobachten [@hubel1962receptive]: *Einfache Zellen* feuern bei Kanten einer bestimmten Ausrichtung, während nachgeschaltete *komplexe Zellen* diese Signale bündeln und unempfindlich gegenüber kleinen Ortsverschiebungen machen.

Genau dieses Bauprinzip übersetzten Forscher Schritt für Schritt in lernfähige künstliche Netze [@schmidhuber2022history]:
- **1979 / 1980 (Geburt der CNN-Architektur):** Der japanische Informatiker **Kunihiko Fukushima** (der 1969 bereits `ReLU` eingeführt hatte, vgl. **Vorlesung 07**) entwarf mit dem **Neocognitron** das erste tiefe Faltungsnetz aus abwechselnden Merkmals- und Verdichtungsschichten für verschiebungsrobuste Mustererkennung [@fukushima1980neocognitron], damals noch mit unüberwachten lokalen Lernregeln.
- **1987 bis 1998 (Gewichts-Teilung, Backpropagation & Max-Pooling):** **Alexander Waibel et al.** kombinierten gleitende, geteilte Gewichte (*Weight Sharing*) erstmals in **Time-Delay Neural Networks (TDNN)** erfolgreich mit Backpropagation [@waibel1989tdnn]. **Yann LeCun et al.** übertrugen das end-to-end per Backpropagation trainierte 2D-Faltungsnetz (**LeNet**) ab **1989/1998** auf handschriftliche Postleitzahlen und Bankschecks [@lecun1998lenet], während **Juyang Weng et al. (1992/1993)** im **Cresceptron** das heute allgegenwärtige **Max-Pooling** einführten [@weng1993cresceptron].
- **2011 / 2012 (Der GPU-Durchbruch):** Lange galten tiefe CNNs für hochauflösende Alltagsfotos als zu rechenintensiv. Ab **2011** zeigten **Dan Cireșan, Ueli Meier und Jürgen Schmidhuber** am Schweizer Forschungsinstitut IDSIA, daß schnell auf Grafikkarten (*GPUs*) trainierte tiefe Max-Pooling-CNNs (**DanNet / MCDNN**) internationale Bilderkennungswettbewerbe gewinnen und bei der deutschen Verkehrszeichenerkennung (*GTSRB*) mit 99,46 % erstmals die menschliche Fehlerrate unterbieten [@ciresan2012mcdnn; @schmidhuber2022history]. Kurz darauf (**Herbst 2012**) senkten **Alex Krizhevsky, Ilya Sutskever und Geoffrey Hinton** mit **AlexNet** (ebenfalls GPU-CNN mit ReLU und Dropout) auf der großen **ImageNet-Datenbank** (1,28 Mio. Fotos aus 1.000 Objektklassen [@deng2009imagenet]) die Top-5-Fehlerrate schlagartig von 26,2 % auf 15,3 % [@krizhevsky2012alexnet] und lösten damit den weltweiten Deep-Learning-Boom in Industrie und Wissenschaft aus.

Jedes **Convolutional Neural Network (CNN)** beruht dabei auf **drei einfachen Konstruktionsprinzipien**:
1. **Lokale Verbindungen (*Local Connectivity*):** Jeder Filter betrachtet immer nur eine kleine Nachbarschaft (z. B. 3 × 3 Pixel) statt des gesamten Bildes auf einmal.
2. **Geteilte Gewichte (*Weight Sharing*):** Derselbe 3 × 3-Filter tastet mit exakt denselben 9 Gewichten jede Stelle des Bildes ab. Das sorgt gleichzeitig für **drastische Parameter-Ersparnis** und für **Verschiebungsäquivarianz** (*wandert der Parasit im Bild nach rechts, wandert auch der Ausschlag in der Ausgabekarte exakt nach rechts mit*).
3. **Hierarchische Verdichtung:** Mehrere hintereinandergeschaltete Blöcke verkleinern schrittweise die räumliche Bildfläche und bauen gleichzeitig immer reichhaltigere Merkmale auf: **Schicht 1 erkennt Kanten und Farbkontraste → Schicht 2 Texturen, Bögen und Ringe → Schicht 3 Objektteile → Klassifikationskopf trifft die Entscheidung**.

:::slides-only{minutes="2.5" subtitle="Drei Bauprinzipien & historische Meilensteine"}
### Grundidee & Historie der Convolutional Neural Networks (CNNs)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Drei Prinzipien statt Vollvernetzung</strong>
<ol>
<li><strong>Lokale Fenster:</strong> Ein Filter prüft nur direkte Nachbarpixel (z. B. 3 × 3).</li>
<li><strong>Geteilte Gewichte (<em>Weight Sharing</em>):</strong> Derselbe Filter gleitet über das ganze Bild → erkennt Muster überall mit <strong>wenigen Parametern</strong>!</li>
<li><strong>Hierarchie:</strong> Frühe Schichten lernen Kanten, mittlere Formen, tiefe ganze Objekte.</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Historische Linie [@schmidhuber2022history]</strong>
<ul>
<li><strong>1962 Hubel &amp; Wiesel:</strong> Rezeptive Felder im Sehkortex [@hubel1962receptive].</li>
<li><strong>1980 Fukushima:</strong> <em>Neocognitron</em> (erste CNN-Hierarchie) [@fukushima1980neocognitron].</li>
<li><strong>1989–98 Waibel / LeCun / Weng:</strong> Weight Sharing + Backprop (<em>TDNN</em> [@waibel1989tdnn], <em>LeNet</em> [@lecun1998lenet]) &amp; <em>Max-Pooling</em> [@weng1993cresceptron].</li>
<li><strong>2011/12 GPU-Durchbruch:</strong> Cireșan, Meier &amp; Schmidhuber (übermenschliche Verkehrszeichen-Erkennung [@ciresan2012mcdnn]) &amp; <em>AlexNet</em> auf ImageNet [@deng2009imagenet; @krizhevsky2012alexnet].</li>
</ul>
</div>
</div>
</div>

> Ein CNN ersetzt Milliarden ortsfester Einzelgewichte durch wenige bewegliche Filter, die ihre gelernten Muster an jeder Stelle des Bildes wiederverwenden.
<!-- notes -->
Die historische Einordnung zeigt Studierenden wieder schön, wie Wissenschaft funktioniert: Die Architekturidee stammt bereits von 1980 (Fukushima) und Ende der 1980er (Waibel, LeCun), aber erst als um 2011/2012 schnelle GPUs (Cireșan/Schmidhuber, Krizhevsky/Hinton) und Millionen Bilder (ImageNet von Li Fei-Fei und Jia Deng) dazukamen, zündete die Technologie in der Breite (unsere 4 Säulen aus Vorlesung 01!).
:::

---

## Detaillierung

*Stufe 2: Anwendung & Mechanik*

:::slides-only{layout="section" minutes="0.5"}
# 2. Bausteine eines CNNs & Data Augmentation
## Faltung, Pooling, Merkmalshierarchie & Trainingsvarianten
:::

### Baustein 1 & 2: Die Faltungsschicht (`Conv2d`) und das Pooling (`MaxPool2d`)

Schauen wir uns an einem überschaubaren Zahlenbeispiel genau an, was im Inneren eines CNN-Blocks passiert (Abbildung 3):

1. **Die Faltungsschicht (`nn.Conv2d`):** Stellen Sie sich links ein kleines 5 × 5-Graustufenbild vor, das links eine helle Fläche (10) und rechts eine dunkle Fläche (0), also in der Mitte eine **vertikale Hell-Dunkel-Kante**, enthält. Darüber legen wir eine kleine 3 × 3-Gewichtsmatrix, den **Filter (*Kernel*)**. An jeder Position multipliziert der Filter seine 9 Gewichte Element für Element mit den 9 darunterliegenden Bildpixeln und addiert alle Produkte (plus einen optionalen Bias $b$) zu einer einzigen Zahl auf (**Skalarprodukt**, vgl. **Anhang B**). Oben links ergibt die Rechnung mit dem klassischen vertikalen Kantenfilter $[+1, 0, -1;\; +2, 0, -2;\; +1, 0, -1]$ den starken positiven Wert **40**, weil links helle Pixel auf positive Gewichte und rechts dunkle Pixel auf negative Gewichte treffen. Liegt derselbe Filter hingegen komplett über einer einheitlichen Fläche (z. B. lauter 0 oder lauter 10), heben sich +1/+2/+1 und −1/−2/−1 exakt zu **0** auf! Schiebt man das 3 × 3-Fenster Zeile für Zeile über das gesamte Bild und schickt das Ergebnis durch **`ReLU`** ($\max(0, z)$), entsteht eine zweidimensionale **Merkmalskarte (*Feature Map*)**, die genau dort hell aufleuchtet, wo das gesuchte Muster im Bild auftritt.
   - **Wichtige Klarstellung:** In der klassischen Bildbearbeitung (etwa in Photoshop) waren solche Sobel- oder Schärfefilter fest von Menschen vorprogrammiert. **In einem CNN starten die 9 Zahlen jedes Filters zufällig und werden im Training vollautomatisch per Backpropagation gelernt!**
2. **Die Pooling-Schicht (`nn.MaxPool2d`):** Direkt hinter Faltung und ReLU folgt häufig ein **Max-Pooling** mit einem 2 × 2-Fenster und **Schrittweite `stride=2`** (Abbildung 3, rechts): Das Gitter wird in nicht überlappende 2 × 2-Blöcke unterteilt, und aus jedem Block überlebt lediglich der **größte Zahlenwert** (z. B. $\max(1, 4, 8, 9) = \mathbf{9}$ und $\max(3, 12, 7, 4) = \mathbf{12}$) [@weng1993cresceptron]. Das halbiert sowohl Höhe als auch Breite, reduziert die Datenmenge sofort um **75 %**, benötigt **null lernbare Parameter** und macht das Netz unempfindlich gegenüber kleinen Verschiebungen: Ob die Kante im 2 × 2-Quadrat links oben oder rechts unten auftrat, der Maximalwert 12 bleibt derselbe.

:::slides-and-book{minutes="3.0" subtitle="Faltung und Verdichtung am konkreten Zahlenbeispiel" title="Die zwei Kernoperationen eines CNNs: 2D-Faltung (Conv2d) & Max-Pooling"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/08-faltung-und-pooling.drawio.svg" alt="Zweigeteiltes Diagramm: Links a) 2D-Faltung (Conv2d), bei der ein 3x3-Filter (+1, 0, -1; +2, 0, -2; +1, 0, -1) über eine 5x5-Bildmatrix mit vertikaler Kante (links 10, rechts 0) gleitet und per Skalarprodukt plus ReLU eine 3x3-Feature-Map erzeugt, die genau entlang der Kante den Wert 40 und auf homogenen Flächen 0 liefert; Rechts b) Max-Pooling mit 2x2-Fenster und Stride = 2, das eine 4x4-Karte in vier farbige 2x2-Blöcke teilt und jeweils das Maximum (9, 12, 15, 7) behält, was 75 % Daten spart bei 0 lernbaren Gewichten" />
<span class="ml-caption"><strong>Abbildung 3:</strong> Funktionsweise einer <strong>Faltungsschicht (<code>Conv2d</code>, links)</strong> und einer <strong>Max-Pooling-Schicht (2 × 2, <code>stride=2</code>, rechts)</strong> [@fukushima1980neocognitron; @weng1993cresceptron; @lecun1998lenet]. Im echten CNN werden sämtliche Filtergewichte per Backpropagation aus den Daten gelernt.</span>
</div>

> **Merksatz:** **`Conv2d + ReLU`** beantwortet an jeder Stelle *„Wie stark paßt dieses Muster hier?“*; **Max-Pooling (2 × 2, `stride=2`)** behält je Region das stärkste Signal und viertelt die Pixelanzahl ohne ein einziges Zusatzgewicht.
<!-- notes -->
Links die eine Zeile gemeinsam im Kopf nachrechnen: Links stehen dreimal 10 mal (+1, +2, +1) = 10 + 20 + 10 = 40; in der Mitte mal 0 = 0; rechts steht 0 mal (−1, −2, −1) = 0; Summe = 40! Rechts beim Max-Pooling explizit auf Stride = 2 hinweisen: Das 2×2-Fenster springt jeweils um 2 Spalten weiter, damit sich die Blöcke nicht überlappen und aus 4×4 exakt 2×2 wird.
:::

Vier zentrale **Einstellgrößen (*Hyperparameter der Schicht*)** steuern jede `nn.Conv2d`-Schicht in PyTorch:
- **Filtergröße (`kernel_size`, meist 3 für 3 × 3):** Warum wählt man fast immer **ungerade** Zahlen (3 × 3 oder 5 × 5)? Weil nur ein ungerades Fenster ein eindeutiges Mittelpixel besitzt, um das die Nachbarpixel symmetrisch angeordnet sind. Seit **VGG** [@simonyan2015vgg] haben sich gestapelte 3 × 3-Filter als Goldstandard etabliert, weil zwei hintereinandergeschaltete 3 × 3-Schichten denselben 5 × 5-Umkreis überblicken, aber weniger Gewichte brauchen und eine zusätzliche `ReLU`-Nichtlinearität dazwischenschalten.
- **Rand-Auffüllung (`padding`):** Ohne Randbehandlung (`padding=0`, früher oft *valid* genannt) paßt ein 3 × 3-Filter auf ein 5 × 5-Bild nur dreimal nebeneinander: Das Bild schrumpft bei jeder Faltung an den Rändern um 2 Pixel (5 × 5 → 3 × 3), und Randpixel fließen viel seltener in Rechnungen ein als die Bildmitte. Legt man dagegen einen künstlichen Rahmen aus 1 Reihe Nullen um das Bild (**`padding=1`**, auch *same*-Prinzip bei 3 × 3 und `stride=1`), bleibt die Ausgabegröße exakt erhalten (5 × 5 → 5 × 5) und Randstrukturen gehen nicht verloren.
- **Schrittweite (`stride`):** Standardmäßig rückt der Filter um 1 Pixel weiter (`stride=1`). Setzt man `stride=2`, überspringt der Filter jede zweite Position und halbiert Höhe sowie Breite direkt während der Faltung (moderne Netze nutzen `Conv2d(..., stride=2)` oft sogar anstelle einer eigenen Pooling-Schicht).
- **Anzahl der Filter / Ausgangskanäle (`out_channels`):** Ein einzelner Filter erkennt nur *ein* Muster (z. B. eine vertikale Kante). Deshalb lernt eine Schicht z. B. **32 oder 64 verschiedene Filter parallel**! Besitzt das Eingangsbild 3 RGB-Farbkanäle (`in_channels=3`), ist jeder einzelne 3 × 3-Filter in Wahrheit ein kleiner 3 × 3 × 3-Würfel aus 27 Gewichten (plus 1 Bias), der alle drei Farben gleichzeitig verrechnet und daraus 1 Feature Map erzeugt. Bei 32 Filtern entstehen 32 gestapelte Feature Maps mit insgesamt nur $(3 \times 3 \times 3 + 1) \times 32 = \mathbf{896}$ Parametern, unabhängig davon, ob das Bild 128 × 128 oder 4.000 × 4.000 Pixel groß ist!

:::slides-only{minutes="2.5" subtitle="Die vier Steuerregler von nn.Conv2d"}
### Kernelgröße, Padding, Stride & Kanaltiefe sicher einstellen
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Räumliche Geometrie (<code>kernel_size</code>, <code>padding</code>, <code>stride</code>)</strong>
<ul>
<li><strong>Ungerade Kernel (3 × 3 Standard [@simonyan2015vgg]):</strong> Besitzen ein exaktes Zentrum für symmetrische Nachbarschaften.</li>
<li><strong><code>padding=1</code> (Null-Rand):</strong> Schützt Randinformationen und hält bei 3 × 3 &amp; <code>stride=1</code> die Bildgröße konstant (128 × 128 → 128 × 128).</li>
<li><strong><code>stride</code> (Schrittweite):</strong> <code>stride=1</code> tastet lückenlos ab; <code>stride=2</code> halbiert Höhe und Breite sofort.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Mehrere Farbkanäle &amp; Parameter-Ersparnis</strong>
<ul>
<li>Auf einem <strong>RGB-Bild (<em>C</em><sub>ein</sub> = 3)</strong> ist jeder 3 × 3-Filter ein kleiner <strong>3 × 3 × 3-Würfel</strong> (27 Gewichte + 1 Bias).</li>
<li><code>out_channels=32</code> lernt <strong>32 verschiedene Muster parallel</strong> (Kanten, Winkel, Farbkontraste).</li>
<li><strong>Gesamtgewichte Schicht 1:</strong> (27 + 1) × 32 = <strong>nur 896 Parameter</strong> (statt 150,5 Mio. im MLP)!</li>
</ul>
</div>
</div>
</div>

> **Wichtig:** Die Parameterzahl einer `Conv2d`-Schicht hängt **nur** von Filtergröße und Kanalanzahl ab, **nicht** von der Bildauflösung!
<!-- notes -->
Diesen Vergleich kurz sacken lassen: 896 Parameter für 32 parallele Bildfilter gegenüber 150.529.000 Parametern im vollvernetzten MLP! Das ist eine Reduktion um mehr als den Faktor 160.000 in der ersten Schicht.
:::

:::vertiefung{title="Mathematische & technische Vertiefung 1: Ausgabegrößen-Formel, Parameterrechnung und das wachsende Rezeptive Feld"}
Mit zwei kompakten Formeln (zusammengefaßt in **Anhang B**) können Sie jede CNN-Architektur auf dem Papier durchrechnen:

1. **Räumliche Ausgabegröße $(H_{\text{aus}}, W_{\text{aus}})$:** Für Eingabehöhe $H_{\text{ein}}$, Kernelgröße $k$, Padding $p$ und Stride $s$ gilt (mit Abrundungsklammer $\lfloor \cdot \rfloor$):

   $$H_{\text{aus}} = \left\lfloor \frac{H_{\text{ein}} + 2p - k}{s} \right\rfloor + 1$$

   *Kontrollbeispiele:*
   - 128 × 128-Bild mit `Conv2d(k=3, p=1, s=1)`: $\lfloor (128 + 2 - 3)/1 \rfloor + 1 = \mathbf{128}$ (Größe bleibt exakt gleich).
   - Anschließendes `MaxPool2d(k=2, p=0, s=2)`: $\lfloor (128 + 0 - 2)/2 \rfloor + 1 = \mathbf{64}$ (exakt halbiert).
   - Was passiert bei ungerader Bildgröße, z. B. 15 × 15 mit `MaxPool2d(k=2, p=0, s=2)`? $\lfloor (15 - 2)/2 \rfloor + 1 = \lfloor 6{,}5 \rfloor + 1 = \mathbf{7}$ (die letzte unvollständige Randspalte entfällt, sofern kein Padding ergänzt wird).

2. **Exakte Parameterzahl einer `Conv2d`-Schicht:** Mit $C_{\text{ein}}$ Eingangskanälen, $C_{\text{aus}}$ Ausgangsfiltern und $k \times k$-Kernel:

   $$N_{\text{Param}} = \bigl(C_{\text{ein}} \cdot k^2 + 1\bigr) \cdot C_{\text{aus}} \qquad (\text{ohne } +1\text{, falls } \texttt{bias=False} \text{ vor BatchNorm!})$$

   *Hinweis zu `bias=False` vor `BatchNorm2d`:* Weil eine direkt nachgeschaltete `BatchNorm2d`-Schicht ohnehin den Mittelwert jedes Kanals abzieht und einen eigenen lernbaren Verschiebungsparameter $\beta$ addiert [@ioffe2015batchnorm], wäre ein Bias in `Conv2d` komplett redundant und wird in modernen PyTorch-Modellen sauber mit `bias=False` weggelassen.

3. **Das effektive Rezeptive Feld (*Receptive Field*):** Ein einzelner 3 × 3-Filter in Schicht 1 überblickt nur 3 × 3 Originalpixel. Ein 3 × 3-Filter in Schicht 2 blickt auf 3 × 3 Einträge der ersten Feature Map, von denen jeder bereits aus 3 × 3 Originalpixeln stammt: Sein Blickfeld auf dem Originalbild beträgt damit schon **5 × 5 Pixel**! Kommt dazwischen ein 2 × 2-Max-Pooling hinzu, verdoppelt sich die Reichweite jedes nachfolgenden Schrittes. Nach nur drei `Conv + Pool`-Blöcken überblickt ein einziger Knoten je nach einfacher oder doppelter 3 × 3-Faltung pro Block exakt einen **22 × 22 bzw. 36 × 36 Pixel** großen Ausschnitt des Originalbildes: groß genug für eine halbe Blutzelle samt Parasit.
:::

### Interaktives Experiment: Dem 3×3-Filter und Max-Pooling live bei der Arbeit zusehen

Erproben Sie das Zusammenspiel aus **3×3-Filterkern**, **Stride**, **Padding**, **`ReLU`** und **2×2-Max-Pooling** jetzt direkt selbst am **Labrador-Originalfoto** sowie (als Vorschau auf die anschließende Case Study) an einer **echten infizierten NIH-Malariazelle**: Wählen Sie verschiedene Filter oder ändern Sie einzelne der 9 Zahlen in der 3 × 3-Matrix von Hand, schalten Sie `ReLU` ein und aus (ohne `ReLU` zeigt die zentrierte Farbskala Blau = negativ, Weiß = 0, Rot = positiv) und bewegen Sie die Maus als Lupe über das Eingabebild, um das exakte Skalarprodukt live abzulesen:

:::marimo{title="Interaktiver 3×3-Filter-, Faltungs- & Max-Pooling-Explorer" source="/notebooks/marimo/08_cnn_filter_explorer.py" description="Testen Sie 3×3-Kanten-, Umriß-, Schärfe-, Glättungs- und Identitätsfilter (oder eigene 9 Gewichte) samt Stride, Padding, ReLU (mit zentrierter Farbskala) und 2×2-Max-Pooling live auf dem Labrador-Foto und einer echten Malaria-Blutzelle."}
:::

:::slides-only{minutes="3.5" subtitle="Interaktives Live-Experiment"}
### Live-Demo: Interaktiver 3×3-Filter-, Faltungs- & Max-Pooling-Explorer
<iframe src="/marimo/08_cnn_filter_explorer/index.html?embed=slide" title="Interaktiver 3x3-Filter-, Faltungs- und Max-Pooling-Explorer auf Labradorfoto und echter Malariazelle" class="ml-demo-iframe"></iframe>

> **Im Hörsaal testen:** 1. Auf dem *Labrador-Foto* **Sobel X** vs. **Sobel Y** und den **Laplace-Umrißfilter** vergleichen → 2. Als Vorschau auf die Case Study auf die *Malaria-Blutzelle* wechseln (Zellrand + Parasiten-Fleck leuchten sofort auf!) → 3. `ReLU` kurz ausschalten (Blau = negative Gegenkanten!) und `stride=2` testen!
<!-- notes -->
Mit der Maus über den dunklen Parasiten-Fleck der Blutzelle fahren: Die Studierenden sehen oben links die 9 Gewichte (0, −1, 0; −1, +4, −1; 0, −1, 0), darunter live das berechnete Skalarprodukt und rechts daneben, wie selbst nach 75 % Datenreduktion durch das 2×2-Max-Pooling der helle Hotspot des Parasiten klar erhalten bleibt! Beim Wegklicken von ReLU springt die Farbskala sofort auf Blau (negativ) / Weiß (0) / Rot (positiv) um.
:::

### Vom einzelnen Block zum kompletten CNN und die `Flatten`-Parameter-Falle

Ein einzelner Faltungsblock erkennt erst lokale Kanten und Kontraste. Deshalb stapeln reale CNNs mehrere standardisierte Blöcke der Form **`Conv2d → BatchNorm2d → ReLU → MaxPool2d`** hintereinander (Abbildung 4, Mitte; `BatchNorm2d` hält die Zwischenwerte pro Kanal stabil um 0 [@ioffe2015batchnorm], vgl. Ausblick **Vorlesung 07** – in Block 1 ergeben sich damit $3 \times 3 \times 3 \times 32 = 864$ Faltungsgewichte bei `bias=False` plus $2 \times 32 = 64$ `BatchNorm2d`-Parameter, also exakt 928 Gewichte). Dabei folgt die Architektur einer klaren gegenläufigen Regel:
- **Die räumliche Fläche halbiert sich von Block zu Block** (128 × 128 → 64 × 64 → 32 × 32 → 16 × 16), was Rechenzeit und Speicher spart.
- **Die Kanaltiefe (Anzahl der Filter) verdoppelt sich gleichzeitig** (3 → 32 → 64 → 128; Zweierpotenzen nutzen GPU-Speicherbusse optimal aus), weil es zwar nur wenige Grundkanten gibt, daraus aber Dutzende verschiedene Texturen, Bögen, Ringe und Objektteile zusammengesetzt werden können.

Am Ende des letzten Faltungsblocks liegt ein kompakter Merkmalswürfel vor, in unserem Beispiel der Form **128 × 16 × 16** (128 abstrakte Merkmalskarten à 16 × 16 Positionen). Jetzt muß ein normaler **Klassifikationskopf** daraus die 2 Zielscores (*Gesund* vs. *Infiziert*) berechnen, und genau an dieser Schnittstelle steckt eine der größten Design-Fallen älterer Lehrbücher (Abbildung 4, rechts):
- **Die veraltete `Flatten`-Falle:** Klopft man den 128 × 16 × 16-Würfel direkt per `nn.Flatten()` zu einem Vektor der Länge 32.768 flach und hängt eine vollvernetzte Schicht mit 512 Knoten daran (`nn.Linear(32768, 512)`), erzeugt **allein diese eine Übergangsschicht 16.777.728 Parameter**, während sämtliche drei Faltungsblöcke davor zusammen nur rund 93.472 Gewichte brauchten! Über 99 % aller Parameter stecken dann starr im Kopf und begünstigen massives Overfitting.
- **Die moderne Lösung (`Global Average Pooling`, eingeführt von Lin, Chen & Yan [@lin2014nin]):** In ihrer wegweisenden Arbeit *Network In Network* (ICLR 2014) schlugen **Min Lin, Qiang Chen und Shuicheng Yan** vor, die fehler- und overfitting-anfälligen vollvernetzten Übergangsschichten komplett abzuschaffen [@lin2014nin]: Statt jede der 16 × 16 Positionen einzeln zu verdrahten, berechnet **`Global Average Pooling` (`nn.AdaptiveAvgPool2d(1)`)** für jede der 128 Merkmalskarten einfach **ihren räumlichen Durchschnittswert** (16 × 16 → 1 × 1). Übrig bleibt ein schlanker Vektor aus **128 Zahlen** (*„Wie stark war Merkmal $c$ insgesamt im Bild vorhanden?“*), auf den nach `Dropout` direkt `nn.Linear(128, 2)` mit **nur 258 Parametern** folgt! Alle modernen Architekturen von **ResNet** [@he2016resnet] über **MobileNetV2** [@sandler2018mobilenetv2] bis **EfficientNet** [@tan2019efficientnet] arbeiten nach diesem Prinzip.

:::slides-and-book{minutes="3.0" subtitle="Gesamtarchitektur & Vermeidung der Flatten-Parameter-Falle" title="Vom Pixel zur Diagnose: Hierarchische CNN-Blöcke & Global Average Pooling"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/08-cnn-architektur-pipeline.drawio.svg" alt="Vollständiges CNN-Architekturdiagramm von links nach rechts: Eingabebild (RGB 3x128x128 = 49.152 Zahlen) fließt durch drei Merkmalsblöcke inkl. BatchNorm (Block 1: 3->32, 928 Gewichte, Kanten & Farbkontraste; Block 2: 32->64, 18.560 Gewichte, Bögen & Zellränder; Block 3: 64->128, 73.984 Gewichte, Objektteile & Parasiten-Fleck auf 128x16x16); rechts verzweigt der Übergang zum Klassifikationskopf in den modernen grünen Pfad Global Average Pooling (mittelt jede Karte auf 128 Werte -> Linear(128, 2) = nur 258 Kopf-Parameter, Gesamtnetz 93.730) gegenüber der Warnbox Direktes Flatten + Dense(512) (32.768 -> 512 = 16.777.728 Parameter, >99 % der Gewichte im Kopf, Overfitting-Gefahr)" />
<span class="ml-caption"><strong>Abbildung 4:</strong> Vollständige CNN-Pipeline aus dreistufiger Merkmalsextraktion (links/Mitte) und Klassifikationskopf (rechts). Der Wechsel von <code>Flatten + Dense</code> auf <strong>Global Average Pooling (<code>nn.AdaptiveAvgPool2d(1)</code>)</strong> [@lin2014nin] senkt die Parameterzahl des Netzes von fast 17 Millionen auf exakt 93.730 [@he2016resnet; @sandler2018mobilenetv2].</span>
</div>

> **Praxis-Regel:** Nutzen Sie zwischen letzter Faltungsschicht und Klassifikationskopf stets **`Global Average Pooling` (`nn.AdaptiveAvgPool2d(1)`)**: Es spart Millionen überflüssiger Gewichte, schützt vor Overfitting und akzeptiert sogar wechselnde Eingabe-Bildgrößen!
<!-- notes -->
Der Kontrast rechts auf der Folie ist für viele ein echter Augenöffner: Im älteren Flatten + Dense(512)-Stil hatte dasselbe 128×128-CNN rund 16,9 Mio. Gewichte, also fast fünfmal so viele wie ein komplettes MobileNetV2! Mit Global Average Pooling schrumpft es um den Faktor 180 auf 93.730 Parameter, trainiert auf Ihrem Laptop viel schneller und generalisiert besser.
:::

Wie wirken sich Änderungen an den einzelnen Stellschrauben eines CNNs auf Genauigkeit, Trainingszeit und Overfitting aus? Die folgende Übersicht bündelt die wichtigsten Zusammenhänge für den Modellentwurf:

| Stellschraube im CNN | Hauptnutzen | Typischer Preis / Risiko bei Übertreibung |
|---|---|---|
| **Mehr Blöcke (Tiefe) & mehr Filter (Kanäle)** | Erfaßt feinere Details und komplexere Objektstrukturen | Mehr Parameter, höherer GPU-Speicherbedarf, mehr Overfitting bei kleinen Datensätzen (ab ~20+ Schichten Skip Connections nötig [@he2016resnet]) |
| **Größere Kernel (5&nbsp;×&nbsp;5, 7&nbsp;×&nbsp;7 statt 3&nbsp;×&nbsp;3)** | Größeres lokales Blickfeld schon in einer Schicht | Deutlich höhere Rechenlast ($5^2 = 25$ statt $3^2 = 9$ Multiplikationen je Kanal); meist sind zwei gestapelte 3&nbsp;×&nbsp;3-Schichten überlegen [@simonyan2015vgg] |
| **Größerer Stride (`stride=2`) / starkes Pooling** | Drastisch schnelleres Training durch frühe Kompression | Zu aggressives Verkleinern löscht winzige Strukturen (z. B. kleine frühe Parasiten-Ringe) unwiederbringlich aus |
| **Padding (`padding=1` bei 3&nbsp;×&nbsp;3)** | Bewahrt Informationen an Bildrändern & hält Kartengröße stabil | Minimal höherer Rechenaufwand an den Rändern (in der Praxis fast immer aktiviert) |
| **`BatchNorm2d` + `Dropout` + `GAP`** | Stabiler Gradientenfluß [@ioffe2015batchnorm] und starker Schutz vor Auswendiglernen | Leicht höherer Epochenbedarf bis zur Konvergenz bei hohem Dropout, dafür deutlich bessere Test-Genauigkeit |

:::slides-only{layout="section" minutes="0.5"}
# 2b. Data Augmentation & PyTorch-CNN
## Mehr Bildvielfalt ohne neue Fotos & 3-stufige Hardware-Beschleunigung
:::

### Datenaugmentierung (*Data Augmentation*): Mehr Vielfalt ohne neue Fotos

Tiefe Bildnetze benötigen Vielfalt, doch in Medizin, Biologie oder industrieller Qualitätskontrolle sind beschriftete Aufnahmen teuer und knapp. Hier hilft einer der wirksamsten Hebel der gesamten Computer Vision: **Datenaugmentierung (*Data Augmentation*)** [@ciresan2012mcdnn; @krizhevsky2012alexnet].

Das Prinzip: Während das Trainings-`DataLoader`-Paket im Arbeitsspeicher zusammengestellt wird, verändert PyTorch (`torchvision.transforms.v2` bzw. `transforms`) jedes Trainingsbild in jeder Epoche **zufällig leicht**, etwa durch horizontales Spiegeln, eine Drehung um $\pm 30^\circ$, minimale Helligkeits- und Kontrastschwankungen oder leichtes Einzoomen (Abbildung 5, Panel 1 bis 4). Das Netz sieht dadurch in 15 Epochen niemals zweimal exakt dasselbe Pixelgitter und wird gezwungen, die **zugrundeliegende Objektstruktur** statt zufälliger Belichtungs- oder Lage-Details zu lernen.

Doch auch bei Data Augmentation lauern **zwei schwere systematische Fehler**:
1. **Fachfremde / sinnentstellende Transformationen (Abbildung 5, Panel 5):** Jede Augmentierung muß zur **realen Physik Ihrer Domäne** passen! Eine Blutzelle unter dem Mikroskop hat kein „Oben“ oder „Unten“: Horizontales wie vertikales Spiegeln und Drehungen um bis zu $360^\circ$ erzeugen 100 % realistische Zellen. Spiegeln Sie dagegen Ziffern oder Verkehrszeichen vertikal auf den Kopf, wird aus einer 6 plötzlich eine 9 und aus einem Abbiegepfeil das falsche Gebot! Ebenso darf ein zufälliger Bildzuschnitt (`RandomResizedCrop`) bei Mikroskopzellen nicht zu eng gewählt werden (Panel 5): Schneidet das Fenster den am Zellrand liegenden Parasiten ab, bleibt das Label *„Infiziert“* stehen, obwohl auf dem Bildausschnitt nur noch gesundes Zellplasma zu sehen ist (**Label-Korruption**)!
2. **Die eiserne Anti-Leakage- und Prüfregel (Rückblick Vorlesung 06):** Data Augmentation darf **ausschließlich auf den Trainingsdaten** stattfinden! **Validierungs- und Testbilder werden niemals gedreht, gespiegelt oder verzerrt**, sondern durchlaufen einzig die deterministische Größenanpassung (`Resize`) und Kanal-Normierung (`Normalize`). Denn im Ernstfall wollen wir messen, wie verläßlich das eingefrorene Modell unverfälschte reale Aufnahmen beurteilt. *(Teilt man einen Datensatz vorab auf, muß die Aufteilung in `Train / Val / Test` außerdem zwingend **vor** jeder Offline-Augmentierung erfolgen: Erzeugt man erst gedrehte Kopien einer Zelle und teilt danach zufällig auf, landet das Original im Training und die um $15^\circ$ gedrehte Kopie derselben Zelle im Test, ein klassisches Duplikat-Datenleck [@kapoor2023leakage]!)*

:::slides-and-book{minutes="3.0" subtitle="Warum? Oft sind nicht genügend kuratierte, beschriftete Fachbilder vorhanden" title="Data Augmentation an einer echten Malaria-Zelle: Sinnvoll vs. schädlich"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/08-data-augmentation-malaria.png" alt="Fünfteilige Darstellung an einer echten infizierten NIH-Blutzelle (violetter Parasit am linken Rand): 1. Original (Train, 160x160 RGB), 2. Horizontal spiegeln (sinnvoll, Mikroskop-Lage egal), 3. Drehung +35 Grad (sinnvoll, Zelle frei drehbar), 4. Helligkeit +16 % (sinnvoll, Lampen-Schwankung), 5. Rote Warnbox Zu starker Zuschnitt & Farbverlust (GEFAHR: Parasit am Rand weggeschnitten, obwohl Label weiter Infiziert lautet!)" />
<span class="ml-caption"><strong>Abbildung 5:</strong> In Medizin und Industrie stehen oft zu wenige kuratierte Trainingsbilder zur Verfügung. <code>torchvision.transforms</code> erzeugt im Arbeitsspeicher realistische Varianten [@rajaraman2018malaria] (Panel 2–4), während ein zu enger Zuschnitt (Panel 5) das diagnostische Merkmal abschneidet.</span>
</div>

> **Motivation & Auswahlregel:** Wenn kuratierte Trainingsbilder knapp sind, erhöht Data Augmentation die Vielfalt im Arbeitsspeicher; erlaubt sind nur Transformationen, die real vorkommen, **ohne die wahre Zielklasse $y$ zu verändern**.
<!-- notes -->
Auf Panel 5 hinweisen: Das passiert in der Praxis erstaunlich oft, wenn jemand blind eine Standard-ImageNet-Pipeline (`RandomResizedCrop(scale=(0.08, 1.0))`) auf medizinische Bilder kopiert! Ein 8-%-Ausschnitt aus der gesunden Zellhälfte zeigt keinen Parasiten mehr, trägt aber weiter das Etikett „Infiziert“ und verwirrt das Netz massiv.
:::

:::slides-only{minutes="2.5" subtitle="Zwei Pflichtregeln für saubere Pipelines"}
### Zwei eiserne Regeln für Data Augmentation in PyTorch
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Regel 1: Domänen-Plausibilität prüfen!</strong>
<ul>
<li><strong>Mikroskopie / Satellit:</strong> <code>HorizontalFlip</code>, <code>VerticalFlip</code> &amp; 360°-Rotation sind physikalisch völlig korrekt.</li>
<li><strong>Straßenverkehr / Schrift / Röntgen-Thorax:</strong> Kein Kopfstand (<code>VerticalFlip</code> macht 6 → 9); bei Röntgenbildern würde <code>HorizontalFlip</code> das Herz auf die rechte Körperseite spiegeln!</li>
<li><strong>Farben:</strong> Bei Giemsa-Färbung keinen starken Farbton-Shift (<code>Hue</code>), da die violette Farbe das Hauptsignal trägt.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Regel 2: NIEMALS auf Val &amp; Test (VL 06)!</strong>
<ul>
<li><strong>Trainings-Pipeline:</strong> <code>Resize → RandomFlip → RandomRotation → ToTensor → Normalize</code> (on-the-fly im RAM).</li>
<li><strong>Val- &amp; Test-Pipeline:</strong> <strong>Nur</strong> <code>Resize → ToTensor → Normalize</code>!</li>
<li><strong>Anti-Leakage-Warnung [@kapoor2023leakage]:</strong> Erst Daten strikt in <code>Train / Val / Test</code> trennen, <em>danach</em> Trainingsdaten live augmentieren!</li>
</ul>
</div>
</div>
</div>

> Data Augmentation vergrößert die effektive Trainingsvielfalt im Arbeitsspeicher ohne zusätzlichen Speicherplatz auf der Festplatte, gehört aber **ausschließlich** in den `train_loader`.
<!-- notes -->
Das Röntgen-Beispiel rechts prägt sich sofort ein: Spiegelt man ein Thorax-Röntgenbild horizontal, erzeugt man eine seltene anatomische Spiegelbild-Anomalie (Dextrokardie), die im normalen Klinikbetrieb fast nie vorkommt! Domänenwissen aus Vorlesung 02 bleibt also auch im Deep Learning unverzichtbar.
:::

In **PyTorch** fügt sich ein komplettes, kompaktes CNN samt **dreistufiger Hardware-Beschleunigung** (`cuda` für NVIDIA-Grafikkarten auf Servern/Colab → `mps` für Apple-Silicon-M-Prozessoren → `cpu` als Fallback) nahtlos in das aus **Vorlesung 07** vertraute `nn.Module`-Gerüst ein:

```python
import torch
import torch.nn as nn

# Automatische Hardware-Wahl: NVIDIA-GPU (cuda) -> Apple Silicon (mps) -> CPU
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # Global Average Pooling: [B, 128, H, W] -> [B, 128, 1, 1]
            nn.Flatten(),             # -> [B, 128]
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),  # Rohscores (Logits) für CrossEntropyLoss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
```

Beachten Sie, wie nahtlos sich das Training mit `AdamW` [@loshchilov2019adamw] anschließt: Der gesamte **5-Schritte-Trainingszyklus** aus **Vorlesung 07** bleibt bis auf das Verschieben der Bild-Batches auf `device` (`cuda` oder Apple `mps`) um **keine einzige Zeile verändert**:

```python
model = CompactCNN(num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

for epoch in range(1, 16):
    model.train()                                       # Trainingsmodus: Gewichte offen, Dropout aktiv
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()                           # 1. Alte Gradienten auf 0 setzen!
        logits = model(X_batch)                         # 2. Forward Pass durch Conv-Blöcke + GAP
        loss = criterion(logits, y_batch)               # 3. Verlust messen
        loss.backward()                                 # 4. Backpropagation (alle 3x3-Filter!)
        optimizer.step()                                # 5. Filter- und Kopfgewichte anpassen

    model.eval()                                        # Prüfmodus: eingefroren (Dropout aus)
    with torch.no_grad():
        val_loss = sum(criterion(model(xb.to(device)), yb.to(device)).item() for xb, yb in val_loader) / len(val_loader)
```

:::slides-only{minutes="2.5" subtitle="Schritt 1 in PyTorch: Netzarchitektur & Hardware-Beschleunigung definieren"}
### Ein modernes CNN in PyTorch (`CUDA` / Apple `MPS` / `CPU`)

```python
# 3-stufige Hardware-Wahl: NVIDIA-GPU -> Apple Silicon M-Chip -> CPU
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x): return self.head(self.features(x))
```

> **Schritt 1 (Architektur):** `self.features` komprimiert das Pixelgitter über drei Faltungsblöcke; `self.head` mittelt jede Merkmalskarte per `AdaptiveAvgPool2d(1)` und gibt die Klassen-Logits aus.
<!-- notes -->
Auf zwei Zeilen besonders hinweisen: Oben die dreistufige Geräteabfrage (cuda für Colab/Linux-Server, mps für MacBooks mit Apple Silicon, cpu als Notfall-Fallback; auf CPU allein würde Bildtraining zehn- bis zwanzigmal länger dauern!). Unten AdaptiveAvgPool2d(1), das jede beliebig große Feature Map sauber auf ihren Mittelwert verdichtet. Und auf der nächsten Folie starten wir exakt dieses Modell in unserem vertrauten 5-Schritte-Loop!
:::

:::slides-only{minutes="2.5" subtitle="Schritt 2 in PyTorch: Bild-Batches auf GPU/MPS senden & die 5 Lernschritte ausführen"}
### Der Trainings- und Prüfzyklus für CNNs in PyTorch (`train()` vs. `eval()`)

```python {9-13}
model = CompactCNN(num_classes=2).to(device)        # Modell aus Schritt 1 auf CUDA / MPS!
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

for epoch in range(1, 16):
    model.train()                                   # Trainingsmodus: Gewichte offen (Dropout aktiv)
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()                       # 1. Alte Gradienten löschen!
        logits = model(X_batch)                     # 2. Forward Pass (Conv-Blöcke + GAP)
        loss = criterion(logits, y_batch)           # 3. Verlust berechnen
        loss.backward()                             # 4. Backpropagation für alle 3x3-Filter
        optimizer.step()                            # 5. Filter- & Kopfgewichte anpassen
    model.eval()                                    # Prüfmodus: eingefroren (Dropout aus)
    with torch.no_grad(): val_loss = eval_epoch(model, val_loader, criterion, device)
```

> **Exakt dieselben 5 Schritte wie in Vorlesung 07:** Neu ist bei Bildern nur `.to(device)` für `CUDA` / Apple `MPS`; `loss.backward()` berechnet die Ableitungen sämtlicher 3 × 3-Filter vollautomatisch!
<!-- notes -->
Direkter Wiedererkennungseffekt zu Vorlesung 07 Folie 26: Die 5 hervorgehobenen Zeilen sind Buchstabe für Buchstabe identisch! Das nimmt Studierenden jede Scheu vor Computer Vision in PyTorch: Hat man das Grundmuster einmal verstanden, trainiert man damit MLPs, eigene CNNs und gleich auch vortrainierte Transfer-Learning-Backbones.
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 3. Transfer Learning & typische Fehlerquellen
## Vortrainierte Backbones klug übernehmen statt bei Null zu starten
:::

### Transfer Learning: Warum fast niemand große Bildnetze bei Null trainiert

Wenn Sie ein System bauen sollen, das Hautveränderungen, Bauteilschäden oder seltene Wildtiere auf 800 eigenen Fotos erkennt, stünde ein Training von Null vor einem Dilemma: Ein tiefes Hochleistungsnetz mit 50 Schichten bräuchte Millionen Bilder und tagelange GPU-Rechenzeit, um überhaupt erst zu begreifen, was eine Kante, ein Schattenwurf, eine Krümmung oder eine Oberflächentextur ist.

Im Jahr **2014** wiesen **Jason Yosinski, Jeff Clune, Yoshua Bengio und Hod Lipson** in einer klassischen Experimentreihe nach, daß die frühen und mittleren Schichten tiefer CNNs auf nahezu allen Bilddatensätzen **bemerkenswert ähnliche, universelle Detektoren** ausbilden (Kantenfilter in allen Winkeln, Farbgegensätze, Gitter- und Bogenmuster) [@yosinski2014transferable]. Erst die allerletzten Schichten spezialisieren sich auf die konkreten 1.000 Zielklassen des Vortrainings (wie *Feuerwehrauto*, *Erdbeere* oder *Labrador* in **ImageNet** [@deng2009imagenet]).

Genau diese Beobachtung nutzt **Wissenstransfer (*Transfer Learning*)** aus (Abbildung 6):
1. **Phase 1: Merkmalsextraktion (*Feature Extraction* / eingefrorenes Backbone):** Wir laden ein auf Millionen Bildern fertig trainiertes Basisnetz (**Backbone**) samt seinen gelernten Gewichten, schneiden dessen letzte 1.000-Klassen-Ausgabeschicht ab und setzen einen neuen, winzigen Klassifikationskopf für unsere eigenen $K$ Zielklassen darauf. Anschließend **frieren wir alle Gewichte des Backbones ein** (`param.requires_grad = False`), so daß Backpropagation ausschließlich die wenigen Tausend Gewichte unseres neuen Kopfes mit einer normalen Lernrate ($\eta \approx 10^{-3}$) anpaßt. Vorteil: Das vortrainierte Wissen bleibt zu 100 % geschützt, das Training konvergiert oft in wenigen Minuten, und selbst bei wenigen Hundert Trainingsbildern ist die Overfitting-Gefahr gering.
2. **Phase 2: Gezieltes Nachtrainieren (*Fine-Tuning* bei *Domain Shift*):** Ähneln Ihre Zielbilder normalen Alltagsfotos (etwa Hunde, Autos, Möbel, Lebensmittel), reicht Phase 1 oft schon für Spitzenwerte aus. Weicht Ihr Anwendungsfall dagegen optisch stark von ImageNet-Alltagsfotos ab, etwa bei **Mikroskop-Blutzellen, Röntgenbildern, Satelliten-Radaraufnahmen oder Spektrogrammen** (**Domänenverschiebung / *Domain Shift***), passen die auf Hundeohren und Autoräder abgestimmten obersten Backbone-Filter noch nicht optimal zu Ihrer Fachaufgabe! Deshalb tauen wir in **Phase 2** die **oberen Merkmalsblöcke des Backbones wieder auf** (`requires_grad = True`) und trainieren sie gemeinsam mit dem bereits eingespielten Kopf über wenige Epochen mit einer **rund zehnmal kleineren Lernrate ($\eta \approx 10^{-4}$ bis $10^{-5}$)** behutsam nach.
   - *Warum nicht sofort in Epoche 1 alles mit großer Lernrate auftauen?* Weil der neu angehängte Klassifikationskopf in Epoche 1 noch rein zufällige Gewichte trägt! Seine anfangs riesigen Fehlergradienten würden ungebremst rückwärts in das Backbone schießen und die wertvollen vortrainierten Filter in wenigen Schritten zerstören (*Catastrophic Forgetting*).

:::slides-only{minutes="2.5" subtitle="Die wichtigste Praxis-Strategie im modernen Deep Learning"}
### Warum Transfer Learning? Wissen wiederverwenden statt neu erfinden
- **Daten- &amp; Kosten-Problem:** Training von Null erfordert Millionen Fotos [@deng2009imagenet] und hohe GPU-Rechenkosten.
- **Schlüsselbefund (Yosinski et al. [@yosinski2014transferable]):** Frühe &amp; mittlere Schichten lernen **universelle Seh-Bausteine** (Kanten, Farben, Texturen) für fast jede Bildaufgabe.
- **Prinzip:** Vortrainiertes **Backbone** übernehmen und nur die letzte Schicht durch eigenen Klassifikationskopf ersetzen.
- **Dreifacher Gewinn in der Praxis:**
  1. **Deutlich kürzere Trainingszeit** und geringere Hardware-Kosten.
  2. **Hohe Genauigkeit schon ab wenigen Hundert eigenen Bildern.**
  3. **Geringere Overfitting-Gefahr**, da Millionen Basisgewichte stabil bleiben.

> **Vorsicht bei Domain Shift:** Weichen Fachbilder stark von Alltagsfotos ab (Mikroskopie, Röntgen), folgt auf das Einfrieren gezieltes **Fine-Tuning**!
<!-- notes -->
Diese Nuance am Ende ist Gold wert und wird sich in unserer Malaria-Fallstudie exakt bestätigen: Wer ein auf Hunde, Katzen und Autos trainiertes ImageNet-Modell komplett eingefroren auf violette Mikroskop-Blutzellen losläßt, verliert anfangs sogar leicht gegen ein kleines eigenes CNN. Erst das Auftauen der oberen Blöcke in Phase 2 dreht das Duell zugunsten von Transfer Learning!
:::

:::slides-and-book{minutes="3.0" subtitle="Best Practice für eigene Projekte" title="Transfer Learning in zwei Phasen: Feature Extraction & gezieltes Fine-Tuning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/08-transfer-learning-phasen.drawio.svg" alt="Zweistufiges Ablaufdiagramm für Transfer Learning: Oben Phase 1 Merkmalsextraktion (Feature Extraction), bei der Ihre Fachbilder durch das komplett eingefrorene vortrainierte Backbone (requires_grad = False, blau gestrichelt: Frühe, Mittlere und Obere Blöcke) fließen und ausschließlich der neue grüne Klassifikationskopf (GAP -> Dropout -> Linear(1280, K), z. B. 2.562 Gewichte) mit normaler Lernrate eta = 10^-3 trainiert wird; Unten Phase 2 Gezieltes Nachtrainieren (Fine-Tuning bei Domain Shift), bei der die unteren universellen Kantenblöcke eingefroren bleiben, während die oberen Merkmalsblöcke samt Kopf aufgetaut werden (requires_grad = True, gelb) und mit 10x kleinerer Lernrate eta = 10^-4 bis 10^-5 behutsam an Zellstrukturen angepaßt werden" />
<span class="ml-caption"><strong>Abbildung 6:</strong> Der zweistufige Praxis-Standard für <strong>Transfer Learning</strong> [@yosinski2014transferable]. Erst wenn sich der neue Klassifikationskopf in Phase 1 eingependelt hat, werden in Phase 2 die oberen Merkmalsblöcke mit kleiner Lernrate feinjustiert.</span>
</div>

> **Goldene Reihenfolge:** Erst **Phase 1** (Backbone eingefroren, Kopf mit $\eta = 10^{-3}$ einspielen), danach **Phase 2** (obere Blöcke auftauen, Lernrate auf $\eta \approx 10^{-4}$ senken!).
<!-- notes -->
Die Intuition hinter der Reihenfolge kurz erklären: Stellen Sie sich ein eingespieltes Orchester (das Backbone) und einen völlig unerfahrenen neuen Dirigenten (den zufällig initialisierten Kopf) vor. Wenn sich in der ersten Probe sofort alle Musiker nach den wilden Zufallsbewegungen des Anfängers umgewöhnen würden, wäre das Orchester ruiniert. Erst lernt der Kopf auf das Orchester zu hören (Phase 1), danach stimmen sich beide fein aufeinander ab (Phase 2).
:::

### Bekannte vortrainierte Architekturen im Vergleich: Welches Backbone wofür?

In Bibliotheken wie `torchvision.models` oder `timm` (*PyTorch Image Models* [@wightman2019timm]) stehen Hunderte fertig vortrainierte Netze zum Ein-Zeilen-Download bereit. Um das passende Modell für Ihren Anwendungsfall auszuwählen, prüfen Sie stets **fünf Praxis-Metriken gemeinsam**:
1. **Top-1- & Top-5-Genauigkeit auf ImageNet (1.000 Klassen [@deng2009imagenet]):** *Top-1* mißt, wie oft der einzelne Spitzenkandidat des Modells exakt stimmt; *Top-5* mißt, wie oft die wahre Klasse unter den fünf wahrscheinlichsten Vorschlägen des Modells liegt.
2. **Parameteranzahl (in Mio.):** Je mehr Gewichte ein Modell besitzt, desto mehr Trainingszeit, GPU-Arbeitsspeicher (*VRAM*) und Regularisierung benötigt es.
3. **Tiefe (Anzahl gewichteter Schichten):** Tiefere Netze können abstraktere Musterkompositionen abbilden, verlangen ab ca. 20 Schichten aber zwingend `BatchNorm` und `Skip Connections` gegen verschwindende Gradienten.
4. **Speichergröße der Gewichtsdatei (in MB, `FP32`):** Entscheidend für mobile Apps, Browser-Anwendungen oder Mikroskope und Kameras mit begrenztem Flash- und Arbeitsspeicher.
5. **Inferenzzeit pro Bild (in ms auf CPU / GPU):** Wie lange dauert die reine Auswertung (*Forward Pass*) eines neuen Bildes im Live-Betrieb?

Die folgende Übersichtstabelle und **Abbildung 7** vergleichen die wichtigsten Referenz-Architekturen anhand dieser fünf Kriterien (`torchvision.models` / Referenz-Benchmarks auf 224 × 224-Eingaben [@simonyan2015vgg; @he2016resnet; @sandler2018mobilenetv2; @tan2019efficientnet; @dosovitskiy2021vit]):

| Modell (Erscheinungsjahr) | Top-1 / Top-5<br>ImageNet | Parameter | Tiefe<br>(Schichten) | Größe<br>(MB) | Inferenzzeit<br>(CPU / GPU) | Typischer Einsatzbereich |
|---|---:|---:|---:|---:|---:|---|
| **VGG16** (2015) [@simonyan2015vgg] | 71,6&nbsp;%&nbsp;/&nbsp;90,4&nbsp;% | 138,4&nbsp;Mio. | 16 | 528&nbsp;MB | ~70&nbsp;ms&nbsp;/&nbsp;~4,2&nbsp;ms | Historische Referenz (zu groß für moderne Praxis) |
| **ResNet50** (2016) [@he2016resnet] | 76,1&nbsp;%&nbsp;/&nbsp;92,9&nbsp;%<br>*(V2: 80,9&nbsp;%)* | 25,6&nbsp;Mio. | 50 | 98&nbsp;MB | ~58&nbsp;ms&nbsp;/&nbsp;~4,6&nbsp;ms | Robuste Standard-Baseline auf Server- & Cloud-GPUs |
| **MobileNetV2** (2018) [@sandler2018mobilenetv2] | 71,9&nbsp;%&nbsp;/&nbsp;90,3&nbsp;% | **3,5&nbsp;Mio.** | 53 | **14&nbsp;MB** | **~26&nbsp;ms**&nbsp;/&nbsp;**~3,8&nbsp;ms** | Smartphones, Edge-Geräte, Echtzeit-Kameras |
| **EfficientNet-B0** (2019) [@tan2019efficientnet] | **77,7&nbsp;%**&nbsp;/&nbsp;**93,5&nbsp;%** | 5,3&nbsp;Mio. | 82<br>*(7&nbsp;MBConv-Stufen)* | 20,5&nbsp;MB | ~46&nbsp;ms&nbsp;/&nbsp;~4,9&nbsp;ms | Bestes Verhältnis aus Genauigkeit & Modellgröße |
| **ViT-Base/16** (2021, *Ausblick*) [@dosovitskiy2021vit] | 81,1&nbsp;%&nbsp;/&nbsp;95,3&nbsp;% | 86,6&nbsp;Mio. | 12<br>*(Transformer-Blöcke)* | 330&nbsp;MB | ~145&nbsp;ms&nbsp;/&nbsp;~7,5&nbsp;ms | Große Server-Modelle & komplexe globale Bildszenen |

*Hinweis zu Dateigrößen und Inferenzzeiten: Die Speichergrößen geben die exakten PyTorch-`FP32`-Gewichtsdateien (`torchvision.models`) an; die Inferenzzeiten sind Richtwerte für ein Einzelbild (`Batch = 1`, 224 × 224 Pixel) auf einer typischen Laptop-CPU bzw. Mittelklasse-GPU und hängen von Hardware, Datentyp (`FP32` vs. `FP16`) und Batch-Größe ab.*

![Zweiteilige Vergleichsgrafik bekannter Bildarchitekturen: Links 1. Streudiagramm ImageNet-1K Top-1-Genauigkeit (%) gegen Gesamtanzahl Parameter in Millionen (AlexNet 2012: 61,1 Mio. / 56,5 %; VGG16 2015: 138,4 Mio. / 71,6 %; ResNet50 2016: 25,6 Mio. / 76,1 %; MobileNetV2 2018: 3,5 Mio. / 71,9 %; EfficientNet-B0 2019: 5,3 Mio. / 77,7 %; ViT-B/16 2021: 86,6 Mio. / 81,1 %); Rechts 2. Logarithmischer Balkenvergleich der im Training anzupassenden Gewichte von VGG16 komplett (138,36 Mio.) über ResNet50 (25,56 Mio.), EfficientNet-B0 Phase-2-Fine-Tuning (3,16 Mio.), MobileNetV2 Phase-2-Fine-Tuning (1,68 Mio.) und eigenes CNN (93.730) bis zu MobileNetV2 Phase 1 (nur 2.562 Kopf-Gewichte!)](/figures/08-backbone-effizienz-landkarte.png)

*Abbildung 7: Links die Entwicklung vortrainierter Bildarchitekturen auf ImageNet (`torchvision.models` [@deng2009imagenet]): `MobileNetV2` [@sandler2018mobilenetv2] und `EfficientNet-B0` [@tan2019efficientnet] liegen links oben im effizienten Idealbereich (hohe Genauigkeit bei wenigen Millionen Parametern). Rechts die drastische Reduktion trainierbarer Gewichte durch Transfer Learning (logarithmische Skala!).*

:::slides-only{minutes="2.0" subtitle="Die fünf Auswahl-Metriken für die Praxis"}
### Vortrainierte Vision-Modelle im Vergleich: Die 5 Praxis-Metriken

| Modell | Top-1 / Top-5 ImageNet | Parameter (MB, `FP32`) | Tiefe | Inferenz (CPU / GPU) | Praxis-Rolle |
|---|---:|---:|---:|---:|---|
| **VGG16** [@simonyan2015vgg] | 71,6&nbsp;%&nbsp;/&nbsp;90,4&nbsp;% | 138,4&nbsp;Mio. (528&nbsp;MB) | 16 | ~70&nbsp;ms&nbsp;/&nbsp;~4,2&nbsp;ms | Historisch (schwerer `Dense`-Kopf) |
| **ResNet50** [@he2016resnet] | 76,1&nbsp;%&nbsp;/&nbsp;92,9&nbsp;% | 25,6&nbsp;Mio. (98&nbsp;MB) | 50 | ~58&nbsp;ms&nbsp;/&nbsp;~4,6&nbsp;ms | Robuste Server- &amp; Cloud-Baseline |
| **MobileNetV2** [@sandler2018mobilenetv2] | 71,9&nbsp;%&nbsp;/&nbsp;90,3&nbsp;% | **3,5&nbsp;Mio. (14&nbsp;MB)** | 53 | **~26&nbsp;ms**&nbsp;/&nbsp;**~3,8&nbsp;ms** | **Smartphones, Edge &amp; Echtzeit** |
| **EfficientNet-B0** [@tan2019efficientnet] | **77,7&nbsp;%**&nbsp;/&nbsp;**93,5&nbsp;%** | 5,3&nbsp;Mio. (20,5&nbsp;MB) | 82 | ~46&nbsp;ms&nbsp;/&nbsp;~4,9&nbsp;ms | **Bestes Genauigkeits-Größen-Verhältnis** |
| **ViT-Base/16** [@dosovitskiy2021vit] | 81,1&nbsp;%&nbsp;/&nbsp;95,3&nbsp;% | 86,6&nbsp;Mio. (330&nbsp;MB) | 12 Blöcke | ~145&nbsp;ms&nbsp;/&nbsp;~7,5&nbsp;ms | Große Server- &amp; Foundation-Modelle |

> **Die 5 Metriken:** **Top-1 / Top-5** = Treffsicherheit · **Parameter &amp; Tiefe** = Trainingslast · **Größe (`FP32`)** = Gerätespeicher · **Inferenzzeit** = Live-Latenz.
<!-- notes -->
Die Tabelle zeigt den gewaltigen Effizienzsprung zwischen 2015 und 2019 auf einen Blick: EfficientNet-B0 ist auf ImageNet über 6 Prozentpunkte genauer als VGG16, belegt im PyTorch-FP32-Format aber nur rund 20,5 MB statt 528 MB Speicherplatz! Schauen wir uns auf den nächsten beiden Folien genau an, *welche* technischen Architektur-Tricks das möglich gemacht haben.
:::

Wie sehen diese vier Meilenstein-Architekturen im technischen Detail aus, und warum kommt `EfficientNet-B0` mit **26-mal weniger Parametern** aus als `VGG16`? Betrachten wir die exakten Schicht- und Tensor-Baupläne in zwei Schritten (Abbildung 8 und Abbildung 9):

#### Architektur-Generation 1: Vom starren Stapel (`VGG16`) zu Skip Connections (`ResNet50`)

1. **VGG16 (Simonyan & Zisserman [@simonyan2015vgg], Abbildung 8 oben):**
   - *Eingangs- & Kernphase (Blöcke 1 bis 5):* Ein 224 × 224 × 3-Bild durchläuft fünf strikt sequentielle Blöcke aus je zwei bis drei gestapelten 3 × 3-Faltungen (`padding=1` + `ReLU`) und einem anschließenden 2 × 2-Max-Pooling. Von Block zu Block halbiert sich die Kantenlänge (224 → 112 → 56 → 28 → 14 → 7), während die Kanaltiefe bis auf 512 anwächst (7 × 7 × 512). Sämtliche 13 Faltungsschichten zusammen benötigen lediglich 14,7 Mio. Gewichte.
   - *Der Flaschenhals in der Endphase:* Weil VGG16 den 7 × 7 × 512-Würfel per `Flatten` in 25.088 Einzelwerte ausrollt und zwei vollvernetzte Schichten mit je 4.096 Knoten anhängt, verschlingt allein dieser Kopf **123,6 Mio. Parameter** (89 % des gesamten Modells)! Zudem brechen ohne Abkürzungspfade ab rund 20 Schichten die Gradienten ein.
2. **ResNet50 (He, Zhang, Ren & Sun [@he2016resnet], Abbildung 8 unten):**
   - *Eingangsphase (Stage 1 / Stem):* Eine 7 × 7-Faltung (`stride=2`), gefolgt von `BatchNorm`, `ReLU` und 3 × 3-Max-Pooling (`stride=2`), komprimiert das Bild frühzeitig auf 56 × 56 × 64, um teure Rechnungen auf voller Auflösung zu sparen.
   - *Kernarchitektur (Stage 2 bis 5 mit Bottleneck- & Identity-Skip-Blöcken):* Jede Stufe besteht aus dreiteiligen Engpaß-Blöcken **1×1 Conv (verengt Kanäle) → 3×3 Conv (filtert räumlich) → 1×1 Conv (weitet Kanäle ×4 auf)**. Entscheidend ist die parallele **Kurzschluß-Leitung (*Skip / Residual Connection*, $y = F(x) + x$)**, aufbauend auf den **Highway Networks** von **Srivastava, Greff und Schmidhuber** [@srivastava2015highway]: Das unveränderte Eingangssignal $x$ wird direkt auf den Blockausgang $F(x)$ addiert, so daß die Faltungsschichten nur noch die **Differenz (*das Residuum*)** lernen müssen und Fehlergradienten in der Backpropagation ungehindert über 50 bis über 150 Schichten zurückfließen!
   - *Endphase:* **`Global Average Pooling`** [@lin2014nin] mittelt den finalen 7 × 7 × 2.048-Würfel auf 2.048 Zahlen, gefolgt von einer einzigen `Linear(2048, K)`-Schicht (**25,6 Mio. Parameter insgesamt**, über fünfmal schlanker als VGG16).

:::slides-and-book{minutes="3.0" subtitle="Vom sequentiellen 3×3-Stapel zur tiefen Residual-Architektur" title="Architektur im Detail (1/2): VGG16 vs. ResNet50"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/08-architektur-vgg-resnet.drawio.svg" alt="Zweistufiges technisches Architektur-Schaltbild mit allen Tensor-Dimensionen: Oben a) VGG16 (16 Schichten, 138,4 Mio. Parameter, 528 MB) von Input 224x224x3 über Block 1 bis Block 5 (je 2 bis 3 Conv 3x3 + ReLU + MaxPool bis auf 7x7x512, zusammen nur 14,7 Mio. Conv-Gewichte) in den schweren FC-Klassifikationskopf Flatten (25.088) -> Dense(4.096) -> Dense(4.096) mit allein 123,6 Mio. Kopf-Gewichten (89 % des Netzes); Unten b) ResNet50 (50 Schichten, 25,6 Mio. Parameter, 98 MB) von Input 224x224x3 über Stage 1 Stem (Conv 7x7 s=2 + BN + ReLU + Pool -> 56x56x64) und Stage 2 bis Stage 5 (je 3 bis 6 Bottleneck-Blöcke 1x1->3x3->1x1 mit gebogenen grünen Skip-Pfeilen +x bis auf 7x7x2048) in den schlanken Global-Average-Pooling-Kopf (2.048 Werte -> Linear)" />
<span class="ml-caption"><strong>Abbildung 8:</strong> Technischer Schichtaufbau von <strong>VGG16</strong> [@simonyan2015vgg] (oben) und <strong>ResNet50</strong> [@he2016resnet] (unten). Offene <strong>Skip Connections (<em>y</em> = <em>F</em>(<em>x</em>) + <em>x</em>)</strong> [@srivastava2015highway; @he2016resnet], 1 × 1-Bottlenecks und <strong>Global Average Pooling</strong> [@lin2014nin] ermöglichen dreimal tiefere Netze bei einem Fünftel der Parameter.</span>
</div>

> **Architektur-Lehre 1:** **ResNet50** löst beide Schwachstellen von **VGG16** gleichzeitig: **Skip Connections** verhindern verschwindende Gradienten in 50+ Schichten, und **`Global Average Pooling`** ersetzt den 123,6-Millionen-Parameter-Kopf!
<!-- notes -->
Oben bei VGG16 direkt auf den gelben Kasten rechts zeigen: Von 138,4 Millionen Gewichten stecken 123,6 Millionen einzig im Flatten-Dense-Kopf am Ende! Unten bei ResNet50 sieht man die zwei großen Durchbrüche von 2015/2016: Erstens überspringen die grünen +x-Bögen jeden Block, damit im Zweifel zumindest das unveränderte Signal durchkommt; zweitens schrumpft Global Average Pooling den Kopf am Ende von 123 Millionen auf rund 2 Millionen Parameter (bei 1.000 Klassen) bzw. auf nur 4.098 Parameter bei unseren 2 Malaria-Klassen!
:::

#### Architektur-Generation 2: Sparsame `MBConv`-Engpaßblöcke in `MobileNetV2` & `EfficientNet-B0`

Für Smartphones, tragbare Diagnosegeräte oder Echtzeit-Videos sind selbst die 98 MB von ResNet50 oft noch zu groß. **MobileNetV2 (Sandler et al. [@sandler2018mobilenetv2])** und **EfficientNet-B0 (Tan & Le [@tan2019efficientnet])** erreichen ihre hohe Effizienz durch denselben genialen Grundbaustein, den **umgekehrten Engpaß-Block (*Mobile Inverted Bottleneck Convolution*, `MBConv`, Abbildung 9 unten)**:

1. **Das Innenleben eines `MBConv`- / Inverted-Residual-Blocks (Abbildung 9b):** Während ein klassischer ResNet-Block außen breite Kanäle führt und innen verengt (*breit → schmal → breit*), hält `MBConv` die Verbindungsleitungen zwischen den Blöcken extrem **schmal** (z. B. nur $C = 40$ Kanäle) und weitet sie nur im Blockinneren kurz auf (*schmal → breit → schmal*):
   - **Schritt 1 (1 × 1 Expansion Conv):** Eine punktweise 1 × 1-Faltung (inkl. `BatchNorm` und `ReLU6` bei MobileNetV2 bzw. glatter `SiLU`-Aktivierung bei EfficientNet) verbreitert die Kanalzahl um den Faktor 6 ($C \to 6C$, z. B. 40 → 240 Kanäle), damit genügend Darstellungsraum für komplexe Muster entsteht.
   - **Schritt 2 (3 × 3 oder 5 × 5 Depthwise Conv):** Der entscheidende Rechentrick! Statt wie eine normale Faltung alle 240 Kanäle kreuz und quer miteinander zu verrechnen, filtert eine **kanalweise Faltung (*Depthwise Convolution*, in PyTorch `groups=240`)** jeden der 240 Kanäle **komplett einzeln** mit genau einem eigenen 3 × 3-Filter. Das senkt die Rechenarbeit sofort um den **Faktor 8 bis 9**!
   - **Schritt 3 (*Squeeze-and-Excitation* [@hu2018senet], in EfficientNet):** Ein winziges Nebennetz mißt per Global Average Pooling, welche der 240 Kanäle für das aktuelle Bild besonders aussagekräftig sind, und gewichtet wichtige Kanäle hoch.
   - **Schritt 4 (1 × 1 Linear Projection + Skip Connection):** Eine zweite 1 × 1-Faltung mischt die Kanäle und drückt sie wieder auf die schmale Ausgangsbreite $C$ zusammen, **bewußt ohne nachgeschaltete `ReLU`**, damit in dem schmalen 40-Kanal-Vektor keine Information auf 0 abgeschnitten wird (*Linear Bottleneck* [@sandler2018mobilenetv2]). Bleiben Größe und Kanalzahl gleich (`stride=1`), wird außen wieder das Eingangssignal $x$ per **Skip Connection** aufaddiert.
2. **Gesamtaufbau & Compound Scaling bei `EfficientNet-B0` (Abbildung 9a):** Nach einer einfachen 3 × 3-Eingangsfaltung (112 × 112 × 32) durchläuft das Bild **sieben aufeinanderfolgende `MBConv`-Stufen** (`MBConv1` ohne Aufweitung in Block 1, danach `MBConv6` mit 3 × 3- und 5 × 5-Fenstern in den Blöcken 2 bis 7 bis auf 7 × 7 × 320). Danach schließen eine 1 × 1-Faltung auf 1.280 Kanäle, `Global Average Pooling` und `Linear(1280, K)` die Klassifikation ab. Für größere Modellstufen (`B1` bis `B7`) skaliert **Compound Scaling** [@tan2019efficientnet] Netztiefe, Kanalbreite und Bildauflösung stets gleichzeitig nach einer festen Formel, statt nur eine Dimension isoliert aufzublähen.

:::slides-and-book{minutes="3.0" subtitle="Warum MobileNetV2 & EfficientNet mit 3,5 bis 5,3 Mio. Gewichten auskommen" title="Architektur im Detail (2/2): EfficientNet-B0 & MBConv"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/08-architektur-mobilenet-efficientnet.drawio.svg" alt="Zweigeteiltes technisches Architektur-Schaltbild: Oben a) Gesamtarchitektur EfficientNet-B0 (7 MBConv-Stufen, 5,3 Mio. Parameter, 20,5 MB, 77,7 % Top-1) von Input & Stem (224x224x3 -> Conv 3x3 s=2 -> 112x112x32) über Block 1 & 2 (MBConv1 3x3 und 2x MBConv6 3x3 -> 56x56x24), Block 3 & 4 (MBConv6 5x5 und 3x3 -> 14x14x80), Block 5 (3x MBConv6 5x5 -> 14x14x112) und die in Phase 2 feinjustierten Blöcke 6 & 7 (MBConv6 5x5 und 3x3 -> 7x7x320) in den 1x1-Mix- & GAP-Kopf (1.280 Werte -> Linear); Unten b) Großes Lupen-Schaltbild eines einzelnen MBConv6- / Inverted-Residual-Blocks (gemeinsames Herzstück von MobileNetV2 und EfficientNet): Schmaler Input C -> 1. Expansion Conv 1x1 (weitet auf 6*C) -> 2. Depthwise Conv 3x3/5x5 (filtert jeden Kanal einzeln, spart 8x bis 9x Rechenschritte!) -> 3. Squeeze & Excitation Kanalgewichtung -> 4. Linear Projection 1x1 zurück auf C ohne ReLU + äußere Skip Connection" />
<span class="ml-caption"><strong>Abbildung 9:</strong> Oben der siebenstufige Gesamtaufbau von <strong>EfficientNet-B0</strong> [@tan2019efficientnet]; unten das Innenleben des gemeinsamen <strong><code>MBConv</code>- / Inverted-Residual-Blocks</strong> von <strong>MobileNetV2</strong> [@sandler2018mobilenetv2] und <strong>EfficientNet</strong> (inkl. <em>Squeeze-and-Excitation</em> [@hu2018senet]): Die Trennung in 1 × 1-Kanalmischung und einzelkanalige <em>Depthwise</em>-Faltung spart rund 85–90 % der Multiplikationen.</span>
</div>

> **Architektur-Lehre 2:** **`MobileNetV2`** und **`EfficientNet`** zerlegen eine schwere 3D-Faltung in **kanalweises Filtern (*Depthwise Conv*)** plus **1 × 1-Mischen**: daher nahezu Server-Genauigkeit in nur 14 bis 21 MB!
<!-- notes -->
Unten auf Kasten 2 („Depthwise Conv“) zeigen: Das ist der wichtigste Effizienz-Trick moderner mobiler Bild-KI! Statt 240 Eingangskanäle mal 240 Ausgangskanäle mal 3×3 = über 518.000 Gewichte in einer einzigen Schicht zu verbrauchen, filtert Depthwise jeden der 240 Kanäle erst separat mit je 9 Zahlen (= nur 2.160 Gewichte!) und mischt sie danach schlank per 1×1-Faltung. Und oben bei Gelb („Block 6 & 7“) sieht man direkt, welche Blöcke wir beim Fine-Tuning in Phase 2 auftauen!
:::

### Vier systematische Fehlerquellen in Computer-Vision-Projekten und wie Sie sie verhindern

Bevor wir in unsere medizinische Fallstudie starten, sichern wir die vier tückischsten Fehlerquellen ab, an denen Bildprojekte in der Praxis scheitern:

1. **Vorverarbeitungs-Falle beim Backbone-Wechsel (*Preprocessing Mismatch*):** Jedes vortrainierte Netz erwartet seine Eingabepixel in **exakt demselben Zahlenbereich und derselben Farbkanal-Reihenfolge (`RGB` vs. `BGR`)**, mit denen es einst vortrainiert wurde! Ein klassischer Praxis-Bug (der in älteren Frameworks regelmäßig passierte): Übergibt man einem Modell, das auf [0, 1] bzw. [−1, +1] normierte RGB-Werte erwartet, versehentlich Bilder aus einer älteren `ResNet/Caffe`-Vorverarbeitung (die `RGB → BGR` vertauscht und unskalierte Mittelwerte um −120 bis +150 liefert), stürzt die Genauigkeit um viele Prozentpunkte ab, ohne jede Fehlermeldung! **Sichere Gegenmaßnahme in PyTorch:** Rufen Sie die exakt zum Gewichts-Objekt gehörende Transformation direkt per **`weights.transforms()`** ab.
2. **Domänenverschiebung (*Domain Shift*) bei blind eingefrorenem Backbone:** Ein auf Hunde, Autos und Kaffeetassen trainiertes ImageNet-Netz kennt in seinen obersten Schichten keine Giemsa-gefärbten Blutzellen und keine Röntgen-Schatten. Wer bei starkem Domain Shift nur Phase 1 (komplett eingefroren) ausführt, verschenkt erhebliche Genauigkeit. **Gegenmaßnahme:** Zweite Trainingsphase (**Fine-Tuning** der oberen Blöcke mit kleiner Lernrate $\eta \approx 10^{-4}$, Abbildung 6).
3. **Gruppen- und Patienten-Leakage beim Bild-Split (Rückblick Vorlesung 06 & 07):** In medizinischen, biologischen oder Video-Datensätzen stammen oft Dutzende Einzelbilder **vom selben Patienten, demselben Mikroskop-Objektträger oder derselben Videosequenz**. Ein naiver Zufalls-Split auf Dateiebene legt Zelle 14 von Patient `P61` ins Training und Zelle 15 desselben Blutausstrichs in den Test [@kapoor2023leakage]. Das Netz erkennt dann die individuelle Färbung und Kamerabeleuchtung dieses Objektträgers wieder und täuscht im Labor eine überhöhte Genauigkeit vor. **Gegenmaßnahme:** Strikter **Gruppen-Split auf Patienten- bzw. Aufnahmeserien-Ebene**!
4. **Hintergrund-Abkürzungen (*Shortcut Learning* / „Clever-Hans-Effekt“ [@geirhos2020shortcut; @zech2018pneumonia]):** Wenn in einem Klinik-Datensatz zufällig alle Schwerkranken mit einem mobilen Bett-Röntgengerät (erkennbar an einem Metall-Markierungsclip in der oberen Bildecke) und alle Gesunden im Standgerät aufgenommen wurden, lernt ein CNN blitzschnell, den **Metallclip** statt der Lunge zu klassifizieren! **Gegenmaßnahme:** Sorgfältige Datenkuratierung (**Vorlesung 02**), Prüfung auf unabhängigen Standorten sowie visuelle Erklärbarkeits-Checks (**Grad-CAM & Attention Maps**), die wir nächste Woche in **Vorlesung 09** detailliert auf unser heutiges Modell anwenden.

:::slides-only{minutes="2.5" subtitle="Systematische Schwächen & konkrete Gegenmaßnahmen"}
### Vier typische Praxis-Fallen in der Computer Vision

| Typische Fehlerquelle | Was geht schief? | Konkrete Gegenmaßnahme |
|---|---|---|
| **1. Falsche Kanal- / Werte-Skalierung** | Modell erhält 0..255 oder `BGR` statt normiertem `RGB` → stiller Genauigkeits-Absturz ohne Crash! | In PyTorch immer **`weights.transforms()`** passend zum gewählten Backbone verwenden |
| **2. Domain Shift (z. B. Mikroskopie)** | Eingefrorene ImageNet-Oberfilter passen nicht zu Blutzellen oder Röntgenbildern | **Phase 2 Fine-Tuning:** Obere Blöcke auftauen &amp; mit kleiner Lernrate (η ≈ 10⁻⁴) anpassen |
| **3. Patienten- / Serien-Leakage (VL 06)** | Zellen desselben Blutausstrichs landen in Train <em>und</em> Test [@kapoor2023leakage] → geschönte Laborwerte | Strikter **Gruppen-Split nach Patienten-ID / Objektträger** (0 % Überlappung!) |
| **4. Hintergrund-Abkürzungen (<em>Shortcuts</em>)** | Netz erkennt Klinik-Logo, Lineal oder Zellrand statt Krankheitssymptom [@geirhos2020shortcut] | Externe Testdaten + visuelle Fokus-Kontrolle mit **Grad-CAM (Vorlesung 09!)** |

> **Debugging-Regel:** Wenn ein vortrainiertes Top-Modell überraschend schwach abschneidet, liegt der Fehler in 9 von 10 Fällen an einer **unpassenden Pixel-Normierung (Falle 1)** oder fehlendem **Fine-Tuning bei Domain Shift (Falle 2)**.
<!-- notes -->
Falle 1 zeigen wir gleich im Malaria-Benchmark sogar mit echten Meßwerten: Füttert man MobileNetV2 versehentlich mit einer unpassenden BGR-Zentrierung (ein echter Klassiker aus älteren Keras-Pipelines!), verliert das Netz auf Anhieb mehrere Prozentpunkte Genauigkeit, obwohl das Training scheinbar fehlerfrei durchläuft!
:::

So kompakt und fehlerfrei sieht das komplette **2-Phasen-Transfer-Learning mit `MobileNetV2`** in aktuellem **PyTorch** aus:

```python
from torchvision import models
import torch.nn as nn
import torch

# 1. Vortrainiertes MobileNetV2 + exakt passende Vorverarbeitung laden
weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
preprocess = weights.transforms()  # Garantiert richtige Größe & RGB-Normierung!
model = models.mobilenet_v2(weights=weights)

# 2. PHASE 1 (Feature Extraction): Gesamtes Backbone einfrieren & neuen Kopf setzen
for param in model.features.parameters():
    param.requires_grad = False
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(model.last_channel, 2),  # 1.280 Merkmale -> 2 Zielklassen (2.562 Gewichte)
)
model = model.to(device)
opt_phase1 = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-2)

# ... (nach wenigen Epochen Phase 1) ...

# 3. PHASE 2 (Fine-Tuning): Oberste Blöcke auftauen & mit 10x kleinerer Lernrate verfeinern!
for param in model.features[14:].parameters():  # oberste 5 Blöcke (= features[-5:])
    param.requires_grad = True
opt_phase2 = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=1e-2
)
```

Wichtiger technischer Hinweis für **Phase 1**: Enthält ein eingefrorenes Backbone `BatchNorm2d`-Schichten, sollten diese während des reinen Kopf-Trainings im `eval()`-Modus bleiben, damit ihre auf ImageNet kalibrierten laufenden Mittelwerte und Varianzen nicht durch kleine eigene Batches verschoben werden (unser Notebook erledigt das automatisch).

:::slides-only{minutes="3.0" subtitle="Zweistufige Umsetzung mit torchvision.models am Beispiel MobileNetV2"}
### Transfer Learning in PyTorch: Einfrieren, Kopf tauschen & Fine-Tuning

```python
weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
preprocess = weights.transforms()            # 1. Exakt passende RGB-Normierung laden!
model = models.mobilenet_v2(weights=weights)

# 2. PHASE 1: Gesamtes Backbone einfrieren & neuen Klassifikationskopf (lr = 1e-3) setzen
for param in model.parameters():
    param.requires_grad = False
model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.last_channel, 2))
model = model.to(device)                     # Nutzt CUDA oder Apple Silicon MPS

# 3. PHASE 2 (Fine-Tuning): Obere Blöcke auftauen (je nach Modell z. B. features[-5:] oder layer4)
for param in model.features[-5:].parameters():
    param.requires_grad = True
opt_ft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-4)
```

> **Universelles 3-Schritte-Muster für jedes Backbone:** **(1)** Originale Vorverarbeitung per `weights.transforms()` laden, **(2)** Basisnetz einfrieren und Zielkopf einspielen, **(3)** bei *Domain Shift* die obersten Blöcke des jeweiligen Modells mit kleiner Lernrate feinjustieren [@paszke2019pytorch; @yosinski2014transferable].
<!-- notes -->
Zeile für Zeile zeigen, wie lesbar das ist: Kein verwirrendes include_top=False und manuelles Zusammenstecken mehr: Man lädt das fertige Modell, friert das Backbone in zwei Zeilen ein, überschreibt model.classifier mit einem neuen nn.Linear(1280, 2) und schickt alles auf device.
:::

---

## Case Study

*Stufe 2: Vollständige medizinische Praxis-Fallstudie mit PyTorch auf 27.558 echten Mikroskop-Blutzellen*

:::slides-only{layout="section" minutes="0.5"}
# 4. Case Study: Malaria-Mikroskopie
## Vom Mikroskop-Datensatz zum Modellvergleich & Klinik-Realitätscheck
:::

### Klinische Ausgangslage und der NIH-Malaria-Datensatz

**Malaria** wird durch einzellige Parasiten der Gattung *Plasmodium* (vor allem den lebensbedrohlichen Erreger *Plasmodium falciparum*) über den Stich weiblicher *Anopheles*-Mücken übertragen und verursacht weltweit jedes Jahr **über 200 Millionen Erkrankungen** sowie Hunderttausende Todesfälle [@who2016malaria]. Der klinische Goldstandard zur kostengünstigen Diagnose und Bestimmung der Parasitendichte ist bis heute die **manuelle Lichtmikroskopie Giemsa-gefärbter Blutausstriche** [@who2016malaria]: Geschulte Fachkräfte müssen dabei unter starker Vergrößerung Hunderte Gesichtsfelder mit Tausenden roter Blutkörperchen einzeln nach winzigen blau-violett angefärbten Parasiten-Ringen absuchen, eine zeitaufwendige, ermüdende Tätigkeit, für die in vielen ländlichen Endemiegebieten qualifiziertes Laborpersonal fehlt.

Genau an dieser Skalierungsfrage setzt der offizielle, frei verfügbare **NIH Malaria Cell Images Dataset** von **Sivaramakrishnan Rajaraman et al.** an der *U.S. National Library of Medicine* an [@rajaraman2018malaria] (Public Domain):
- **Umfang & Herkunft:** Am *Chittagong Medical College Hospital* in Bangladesch wurden dünne Giemsa-Blutausstriche von 150 mit *P. falciparum* infizierten und 50 gesunden Personen mit einem Smartphone am Mikroskop-Okular fotografiert und von Fachleuten Zelle für Zelle segmentiert und beschriftet. Insgesamt umfaßt der Datensatz exakt **27.558 Einzelzellbilder**: **13.779 infizierte Zellen (`Parasitized`, Klasse 1)** und **13.779 gesunde Zellen (`Uninfected`, Klasse 0)** (Mehrheits-Baseline = **50,0 %**).
- **Unser lecksicherer Patienten-Split (Schutz vor Falle 3):** Jede Bilddatei trägt im Namen die Kennung des Blutausstrichs bzw. Patienten (z. B. `C100P61ThinF_IMG_..._cell_163.png` für Ausstrich `C100` / Patient `P61`; insgesamt 200 eindeutige Ausstrich-Kennungen, wobei aus infizierten Ausstrichen sowohl befallene als auch unbefallene Nachbarzellen stammen). Statt alle 27.558 Dateien blind zu mischen, trennen wir **strikt nach Ausstrich-Kennung** in **140 Trainings-Ausstriche** (70 %, 19.649 Zellen), **30 Validierungs-Ausstriche** (15 %, 4.324 Zellen) und **30 völlig ungesehene Test-Ausstriche** (15 %, 3.585 Zellen)! Kein einziger Patient aus dem Testset taucht jemals im Training auf.

:::slides-only{minutes="2.5" subtitle="Medizinische Ausgangslage & lecksichere Versuchsplanung"}
### Case Study: Automatische Malaria-Erkennung im Blutausstrich
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Medizinischer Hintergrund &amp; Problemstellung [@who2016malaria]</strong>
<ul>
<li><strong>&gt; 200 Mio. Malaria-Fälle pro Jahr:</strong> Diagnose per Giemsa-Blutausstrich unter dem Mikroskop ist kostengünstiger Standard.</li>
<li><strong>Engpaß in der Praxis:</strong> Hunderte Blickfelder manuell zu prüfen kostet Zeit, führt zu Ermüdung und erfordert knappes Fachpersonal.</li>
<li><strong>Aufgabe für das Modell:</strong> Einzelzellen verläßlich in <strong>Infiziert (1)</strong> vs. <strong>Gesund (0)</strong> einteilen.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Offizieller NIH-Datensatz [@rajaraman2018malaria]</strong>
<ul>
<li><strong>27.558 echte Blutzellen</strong> von 200 Personen: exakt balanciert (13.779 infiziert / 13.779 gesund → Baseline 50,0 %).</li>
<li><strong>Strikter Patienten-Split (gegen Data Leakage!):</strong> Trennung nach Ausstrich-ID (<code>C100P61...</code>) statt Zufalls-Dateisplit (140 / 30 / 30 Ausstriche)!</li>
<li><strong>Unabhängige Testdaten:</strong> 30 komplett ungesehene Patienten-Ausstriche (3.585 Zellen) für die Abschlußprüfung.</li>
</ul>
</div>
</div>
</div>

> **Methodische Sorgfalt (VL 06):** Würde man die 27.558 Zellbilder zufällig mischen, lägen Nachbarzellen desselben Patienten in Training und Test; erst der **Patienten-Split** mißt echte klinische Generalisierung [@rajaraman2018malaria; @kapoor2023leakage]!
<!-- notes -->
Genau wie bei den 30 Smartphone-Probanden in Vorlesung 07 gilt auch in der medizinischen Bildgebung: Das Modell muß im Krankenhaus morgen bei einem neuen Patienten funktionieren, dessen Blutausstrich und Färbecharge es noch nie zuvor gesehen hat.
:::

### Schritt 3 des Workflows: Explorative Bild-Inspektion (Was fällt auf?)

Folgen wir unserem Data-Science-Workflow aus **Vorlesung 02** (*Explore the Data*, bevor wir auch nur eine Zeile Modellcode starten!) und betrachten echte Zellen aus verschiedenen Blutausstrichen (Abbildung 10), fallen sofort drei wichtige Eigenschaften ins Auge:
1. **Unterschiedliche Bildauflösungen:** Die ausgeschnittenen Einzelzellen sind keineswegs gleich groß (Breiten und Höhen schwanken zwischen unter 50 und über 380 Pixeln, im Median rund 130 × 130 Pixel). Unsere Vorverarbeitung muß daher jedes Bild zunächst sauber auf eine einheitliche Zielgröße (z. B. 128 × 128 bzw. 160 × 160 Pixel) skalieren (`Resize`).
2. **Starke Form- und Farbvarianz zwischen Ausstrichen:** Je nach Dicke des Ausstrichs und Giemsa-Färbung erscheinen gesunde rote Blutkörperchen mal zart lachsfarben, mal kräftig grau-violett, mal kreisrund und mal stark eingedellt. Ein einfacher Farb-Schwellenwert (*„Wenn Violettanteil > X, dann Malaria“*) würde den gesunden bläulichen Ausstrich oben Mitte sofort falsch-positiv als krank einstufen!
3. **Beliebige Lage und Form des Erregers:** Die tatsächliche Infektion zeigt sich als kleiner, scharf abgegrenzter dunkelvioletter Ring- oder Punkt-Einschluß, der mal ganz links am Rand, mal mittig, mal doppelt und mal oben unter der Zellmembran sitzt: die ideale Aufgabe für verschiebungsäquivariante 3 × 3-Faltungsfilter!

:::slides-and-book{minutes="2.5" subtitle="Explore the Data: Drei Beobachtungen an den Originalbildern" title="Echte NIH-Malaria-Zellen unter dem Mikroskop: Gesund vs. Infiziert"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/08-malaria-zellraster-original.png" alt="Zwei-mal-vier-Raster echter Mikroskop-Zellbilder aus acht verschiedenen Patienten-Ausstrichen der NIH National Library of Medicine: Obere Reihe vier gesunde Zellen (Uninfected, türkis umrahmt, Originalgrößen zwischen 121x145 und 139x124 Pixeln, teils rosa, teils kräftig bläulich-violett gefärbt, aber innen homogen); Untere Reihe vier infizierte Zellen (Parasitized, markant umrahmt, Originalgrößen zwischen 124x139 und 163x142 Pixeln, jeweils mit markanten violetten Ring- oder Punkt-Einschlüssen an völlig verschiedenen Stellen der Zelle)" />
<span class="ml-caption"><strong>Abbildung 10:</strong> Echte Einzelzell-Aufnahmen aus verschiedenen Blutausstrichen des NIH-Datensatzes (<em>U.S. National Library of Medicine</em>, Public Domain) [@rajaraman2018malaria]. Beachten Sie die wechselnden Bildgrößen, die stark schwankende Grundfärbung zwischen verschiedenen Objektträgern (oben Mitte vs. oben links) und die frei wechselnde Position des violetten Parasiten (untere Reihe).</span>
</div>

> **Warum Data Exploration auch bei Bildern Pflicht ist:** Erst der Blick auf echte Stichproben zeigt, daß **(1)** einheitliches `Resize` nötig ist, **(2)** die Grundfarbe allein täuscht und **(3)** der Erreger an jeder beliebigen Zellstelle liegen kann.
<!-- notes -->
Besonders auf das zweite Bild oben („Gesund“, Ausstrich C147P108) zeigen: Die gesamte gesunde Zelle schimmert violett! Ein naiver Farb-Klassifikator ohne räumliche Kanten- und Ringfilter würde hier sofort „Malaria!“ rufen. Ein CNN erkennt dagegen den lokalen Kontrast des kleinen scharfen Parasitenrings innerhalb der Zelle.
:::

### Systematischer PyTorch-Modellvergleich auf ungesehenen Patienten

Wir vergleichen nun auf exakt denselben **3.585 Zellen aus 30 ungesehenen Test-Ausstrichen** (berechnet in PyTorch mit Apple-Silicon-`MPS`-Beschleunigung, Early Stopping anhand der Validierungs-Ausstriche) sieben gezielt aufeinander aufbauende Experimente (Abbildung 11):

| Modell / Experiment in PyTorch | Trainierte /<br>Gesamte Parameter | Test-Accuracy | Recall Infiziert<br>(Sensitivität) | ROC-AUC | Zentrale Erkenntnis |
|---|---:|---:|---:|---:|---|
| **1. Vollvernetztes MLP** (64×64×3 flach → 256 → 128 → 2) | 3.179.138&nbsp;/&nbsp;3.179.138 | **67,9&nbsp;%** | 76,2&nbsp;% | 0,757 | Scheitert trotz 3,18&nbsp;Mio. Gewichten an wechselnden Parasiten-Positionen! |
| **2. MobileNetV2 Frozen (FALSCHE BGR-Skalierung)** | 2.562&nbsp;/&nbsp;2.226.434 | **88,6&nbsp;%** | 86,1&nbsp;% | 0,951 | **Falle 1 belegt:** Falsche Kanal-/Werte-Normierung kostet massiv Genauigkeit |
| **3. MobileNetV2 Phase 1** (Backbone eingefroren, korrekte Norm.) | **2.562**&nbsp;/&nbsp;2.226.434 | **92,8&nbsp;%** | 95,0&nbsp;% | 0,981 | Nur 2.562 gelernte Kopf-Gewichte, aber *Domain Shift* (ImageNet ≠ Blutzelle) bremst noch |
| **4. EfficientNet-B0 Phase 1** (Backbone eingefroren) | **2.562**&nbsp;/&nbsp;4.010.110 | **94,3&nbsp;%** | 95,2&nbsp;% | 0,983 | Gleicher Effekt: Eingefrorene Alltagsfoto-Oberfilter erreichen ~92–94&nbsp;% |
| **5. Eigenes kompaktes CNN** (3 Blöcke + `GAP` + Augmentation) | **93.730**&nbsp;/&nbsp;93.730 | **95,3&nbsp;%** | 93,5&nbsp;% | 0,987 | 34× kleiner als das MLP, zu 100&nbsp;% auf Blutzellen spezialisiert: sehr stark! |
| **6. MobileNetV2 Phase 2** (Fine-Tuning obere Blöcke, $\eta = 1{,}5\cdot 10^{-4}$) | 1.683.906&nbsp;/&nbsp;2.226.434 | **96,5&nbsp;%** | **95,1&nbsp;%** | 0,992 | **Domain Shift gelöst:** Behutsames Nachtrainieren hebt Genauigkeit & Sensitivität deutlich! |
| **7. EfficientNet-B0 Phase 2** (Fine-Tuning obere Blöcke, $\eta = 1{,}5\cdot 10^{-4}$) | 3.158.302&nbsp;/&nbsp;4.010.110 | **96,5&nbsp;%** | **94,9&nbsp;%** | 0,991 | Verbindet vortrainierte Kanten-/Texturfilter mit feinangepaßten Parasiten-Detektoren |

*(Hinweis zur Gesamt-Parameterzahl von `MobileNetV2`: Durch den Austausch des ursprünglichen 1.000-Klassen-ImageNet-Kopfes (1.280 × 1.000 + 1.000 ≈ 1,28 Mio. Gewichte) gegen unseren binären 2-Klassen-Kopf (2.562 Gewichte) sinkt die Gesamtgröße von 3,50 Mio. auf 2,23 Mio. Parameter; analog schrumpft `EfficientNet-B0` von 5,29 Mio. auf 4,01 Mio. Parameter.)*

*Zusatzbefund zum Patienten-Leakage (Falle 3):* Vergleicht man beim eigenen kompakten CNN (#5) die Validierungsprüfung, zeigt sich das Datenleck deutlich. Auf einem **naiven zufälligen Zell-Split** (Nachbarzellen desselben Patienten in Training und Validierung) täuscht das Netz **95,5 % Validierungs-Accuracy** bei einem Validierungsverlust von nur 0,151 vor. Auf **echten neuen Patienten-Ausstrichen** liegt die beste Validierungs-Accuracy dagegen bei **93,4 %** und der Validierungsverlust steigt auf 0,208 (ein um mehr als ein Drittel höherer realer Verlust!).

:::slides-and-book{minutes="3.0" subtitle="Sieben Experimente auf völlig ungesehenen Test-Patienten" title="PyTorch-Benchmark auf NIH Malaria: MLP vs. eigenes CNN vs. 2-Phasen-Transfer-Learning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/08-malaria-modellvergleich.png" alt="Zweiteilige Ergebnisgrafik auf den ungesehenen Test-Ausstrichen des NIH-Malaria-Datensatzes: Links 1. Gruppiertes Balkendiagramm von Test-Accuracy und Recall Infiziert (Sensitivität) über alle 7 Modelle (1. Vollvernetztes MLP 64x64 flach bricht trotz 3,18 Mio. Gewichten auf ~68 % ein; 2. MobileNetV2 mit falscher BGR-Skalierung fällt als Warnbeispiel ab; 3. & 4. Eingefrorene Phase-1-Backbones MobileNetV2 und EfficientNet-B0 erreichen mit nur 2.562 gelernten Kopf-Gewichten solide Werte, spüren aber den Domain Shift; 5. Eigenes kompaktes CNN mit GAP und nur 93.730 Gewichten sowie 6. & 7. Phase-2-Fine-Tuning von MobileNetV2 und EfficientNet-B0 erreichen Spitzenwerte um ~96 %); Rechts 2. 2x2-Konfusionsmatrix des besten Fine-Tuning-Modells auf den neuen Test-Ausstrichen mit TN, FP, FN (übersehene Infektionen) und TP" />
<span class="ml-caption"><strong>Abbildung 11:</strong> Reproduzierbarer PyTorch-Benchmark auf dem gesamten NIH-Malaria-Datensatz (27.558 Zellen [@rajaraman2018malaria], ausgewertet auf 30 ungesehenen Test-Ausstrichen; Hardware: Apple Silicon <code>MPS</code>). Rechts die klinische Konfusionsmatrix: In der Medizin zählt neben der Gesamtgenauigkeit vor allem eine niedrige Zahl übersehener Infektionen (FN, unten links; vgl. Schwellenwert-Steuerung in <strong>Vorlesung 06</strong>).</span>
</div>

> **Kernbefund:** Das **vollvernetzte MLP** scheitert trotz 3,18 Mio. Gewichten (67,9 %). Ein **kompaktes CNN mit `GAP` (93.730 Gewichte)** und **feinangepaßte Transfer-Learning-Backbones (Phase 2)** erreichen dagegen **96,5 % Genauigkeit** auf völlig neuen Personen!
<!-- notes -->
Diese eine Folie erzählt die gesamte Geschichte von Vorlesung 08 in echten Meßzahlen: 1. Oben der Beweis, warum MLPs keine Bildmodelle sind (67,9 % trotz über 3 Mio. Gewichten). 2. Der zweite Balken (violett-grau) belegt Falle 1 (falsche Bild-Skalierung). 3. Der Sprung von Phase 1 (gelb) zu Phase 2 (türkis) zeigt exakt, warum Fine-Tuning mit kleiner Lernrate bei medizinischem Domain Shift entscheidend ist!
:::

Fassen wir die **drei wichtigsten methodischen Lehren** aus diesem Vergleich zusammen:
1. **Räumliche Struktur schlägt rohe Parametergröße um Längen:** Unser kleines `CompactMalariaCNN` besitzt mit 93.730 Gewichten **34-mal weniger Parameter** als das Pixel-MLP (3.179.138 Gewichte) und **180-mal weniger Parameter** als dasselbe 128×128-CNN mit altem `Flatten + Dense(512)`-Kopf (16,9 Mio. Gewichte) und springt dennoch von 67,9 % auf **95,3 %** Test-Accuracy! Gute Kompression durch lokale, geteilte 3 × 3-Filter generalisiert, bloße Vollvernetzung nicht.
2. **Warum eingefrorene ImageNet-Modelle auf Mikroskopbildern zunächst hinter einem Spezial-CNN liegen, und wie Phase 2 das löst:** Auf 27.558 sauberen Einzelzellen hat ein eigenes kleines CNN genug Trainingsmaterial, um seine 93.730 Gewichte zu 100 % auf Blutzellen und violette Parasitenringe auszurichten. Ein **komplett eingefrorenes** `MobileNetV2` (92,8 %) oder `EfficientNet-B0` (94,3 %) darf seine obersten, auf Hunde, Autos und Alltagsgegenstände geeichten Filter in Phase 1 dagegen noch nicht verändern (*Domain Shift*). Sobald wir jedoch in **Phase 2** die oberen Blöcke mit kleiner Lernrate ($\eta = 1{,}5 \cdot 10^{-4}$) für nur 6 Epochen auftauen, klettert `MobileNetV2` auf **96,5 %** und `EfficientNet-B0` auf **96,5 %** (bei einem ROC-AUC von 0,992)! Haben Sie in einem eigenen Praxisprojekt statt 27.558 Bildern nur 400 Aufnahmen zur Verfügung, fällt der Vorsprung von Transfer Learning gegenüber dem Training von Null noch weitaus deutlicher aus.
3. **Klinische Fehlerkosten beachten (Rückblick [Vorlesung 06](/06-modell-evaluation/)):** In der Konfusionsmatrix (Abbildung 11, rechts) ist eine **übersehene Malaria-Infektion (FN, falsch-negativ)** medizinisch ungleich gefährlicher als ein Fehlalarm (FP), der von einer Fachkraft am Bildschirm in Sekunden überprüft wird. Durch Absenken des Entscheidungsschwellenwerts von $\tau = 0{,}50$ auf z. B. $\tau = 0{,}25$ (**[Vorlesung 06](/06-modell-evaluation/)**) läßt sich der Recall auf infizierten Zellen im Handumdrehen auf über 98 % anheben.

:::slides-only{minutes="2.5" subtitle="Einordnung der Meßergebnisse"}
### Drei zentrale Lehren aus dem Malaria-Benchmark
1. **Räumliche Kompression schlägt Parameter-Masse:** Das eigene `GAP`-CNN (93.730 Gewichte) ist **34× kleiner** als das Pixel-MLP (3,18 Mio.), steigert die Genauigkeit auf neuen Patienten aber von **67,9 % auf 95,3 %**!
2. **Domain Shift verstehen &amp; per Fine-Tuning lösen:**
   - **Phase 1 (eingefroren):** Nur 2.562 gelernte Kopf-Gewichte liefern in Minuten bereits **92,8 % bis 94,3 %**, werden aber noch durch Alltagsfoto-Oberfilter begrenzt.
   - **Phase 2 (Fine-Tuning mit $\eta = 1{,}5\cdot 10^{-4}$):** Paßt die oberen Blöcke an Mikroskopie an und hebt `MobileNetV2` sowie `EfficientNet-B0` auf **je 96,5 %** (ROC-AUC **bis 0,992**).
3. **Evaluation &amp; Schwellenwert (VL 06):** Zufälliger Zell-Split schönt die Validierung durch Patienten-Leakage (95,5 % statt 93,4 % auf neuen Ausstrichen); im Screening senkt man die Schwelle $\tau < 0{,}50$, um übersehene Infektionen (FN) zu minimieren.

> **Wichtige Nuance:** Bei 27.500 Bildern eines eng umgrenzten Spezialproblems kommt ein schlankes eigenes CNN erstaunlich weit; bei kleinen Datensätzen (< 2.000 Bilder) oder komplexen Alltagsszenen ist **2-Phasen-Transfer-Learning** klar überlegen.
<!-- notes -->
Genau diese differenzierte Bewertung unterscheidet erfahrene Praktiker von Rezept-Kopierern: Man versteht, *warum* eingefrorenes ImageNet-Vorwissen bei Mikroskopie erst nach Phase-2-Fine-Tuning seine volle Stärke ausspielt.
:::

### Interaktive Live-Demo: Eine Malariazelle reist Schicht für Schicht durch unser CNN

Wie gelingt es unserem kleinen **`CompactMalariaCNN`** (Modell 5, 93.730 Parameter) intern, selbst eine stark violett angefärbte gesunde Zelle von einem echten Rand-Parasiten zu unterscheiden? In der folgenden interaktiven Live-Demo verfolgen Sie echte PyTorch-Zwischenaktivierungen für **sechs völlig ungesehene Testzellen** aus unseren 30 unabhängigen Patienten-Ausstrichen Schritt für Schritt vom RGB-Eingabebild (3 × 128 × 128) über **Block 1** (32 × 64 × 64: Kanten & Zellkontur), **Block 2** (64 × 32 × 32: Texturen & Bögen), **Block 3** (128 × 16 × 16: Parasiten-Hotspots) und **Global Average Pooling** (128 Kanal-Stimmen) bis zur **Softmax-Diagnose**. Klicken Sie auf beliebige Feature Maps, um deren Aktivierung direkt auf die Originalzelle zu projizieren, oder starten Sie den automatischen Durchlauf (**▶ Durch das Netz**):

:::marimo{title="Röntgenblick ins CNN: Schicht-für-Schicht-Durchlauf echter Malariazellen" source="/notebooks/marimo/08_cnn_layer_xray.py" description="Verfolgen Sie live, wie 6 ungesehene NIH-Testzellen (etwa klarer Parasit, Rand-Parasit, stark violett gefärbte gesunde Täuschungszelle und Grenzfall) durch Block 1–3, Global Average Pooling und Softmax unseres trainierten CompactMalariaCNN fließen."}
:::

:::slides-only{minutes="3.5" subtitle="Case Study Live-Demo: Vorwärtsdurchlauf durch alle CNN-Schichten"}
### Live-Demo: Eine Malariazelle reist durch alle Schichten unseres CNNs
<iframe src="/marimo/08_cnn_layer_xray/index.html?embed=slide" title="Interaktiver Schicht-für-Schicht-Durchlauf durch CompactMalariaCNN auf sechs echten ungesehenen NIH-Malariazellen" class="ml-demo-iframe"></iframe>

> **Vom Pixel zur Diagnose:** Die Fläche schrumpft (128 → 64 → 32 → 16), aus Kanten werden Parasiten-Hotspots; `GAP` und `Softmax` bündeln alle 128 Stimmen.
<!-- notes -->
Diese Live-Demo zeigt echte PyTorch-Aktivierungen unseres 93.730-Parameter-CompactMalariaCNN auf völlig ungesehenen Testzellen. Besonders wirkungsvoll im Hörsaal: Erst einmal auf „▶ Durch das Netz“ klicken und beobachten, wie die Bildgröße von 128×128 auf 64×64, 32×32 und 16×16 schrumpft, während aus allgemeinen Kanten in Block 1 ein präziser Parasiten-Hotspot in Block 3 wird. Danach auf die stark violett gefärbte gesunde Zelle wechseln: Trotz der täuschenden Grundfarbe bleiben die roten Infiziert-Kanäle in Block 3 stumm und die grünen Gesund-Stimmen im GAP-Diagramm gewinnen! Zum Schluß den unsicheren Grenzfall zeigen als direkten Übergang zur nächsten Folie (Human-in-the-Loop).
:::

### Vom kuratierten Datensatz in den Klinikalltag: Realitätscheck & Arbeitsteilung

Bedeuten über 95 % Test-Genauigkeit auf Einzelzellen, daß unsere App morgen vollautomatisch Ärztinnen und Laborfachkräfte ersetzen kann? **Ein klares Nein**, und der Blick in aktuelle klinische Feldstudien zeigt genau, warum [@who2016malaria; @reeschanner2023malaria]:

- **Kuratiertes Einzelzell-Labor vs. echter Feldausstrich:** Im NIH-Datensatz wurden die Zellen vorab sauber einzeln ausgeschnitten. Auf realen Objektträgern im Klinikalltag überlappen sich Blutkörperchen, variieren Ausstrichdicke und Wasser-pH-Wert, und vor allem hinterlassen **Farbstoffniederschläge (*Stain Precipitates*), Blutplättchen (*Thrombozyten*) oder Zellkern-Reste (Howell-Jolly-Körperchen)** exakt solche kleinen violetten Punkte, die einem Parasiten zum Verwechseln ähneln!
- **Wo stehen zugelassene KI-Mikroskope heute?** Klinische Evaluierungen automatisierter KI-Mikroskope (etwa die Studie von **Roxanne Rees-Channer et al.** an Reiserückkehrern in Großbritannien [@reeschanner2023malaria]) liefern ein differenziertes Bild. Auf echten Feldausstrichen erreichen Komplettsysteme eine Sensitivität von rund **88 % bis 90 %**, was ungefähr einem **WHO-Level-2-Mikroskopiker** entspricht. Bei sehr niedriger Parasitendichte und der exakten Unterscheidung verschiedener *Plasmodium*-Arten bleiben sie jedoch noch hinter der höchsten Expertenstufe (**WHO Level 1**: > 90 % Sensitivität plus präzise Art- und Dichtebestimmung [@who2016malaria]) zurück.
- **Optimale Arbeitsteilung in der Praxis: Vorscreening durch das Modell, Prüfung der Fälle durch den Menschen (*Human-in-the-Loop*):** Während eine menschliche Fachkraft pro Stunde rund 5.000 Zellen konzentriert prüfen kann und danach ermüdet, scannt ein automatisiertes KI-Mikroskop ermüdungsfrei **Hunderttausende Zellen pro Stunde**! Die praxisbewährte Lösung ist daher **kein Entweder-oder, sondern Arbeitsteilung**: Das Modell übernimmt das schnelle **Massen-Vorscreening** des gesamten Objektträgers und legt der menschlichen Fachkraft die 20 bis 50 verdächtigsten Fälle sortiert zur fachlichen Endprüfung auf den Bildschirm.

**Selber ausprobieren (Lokal auf GPU / Apple Silicon `MPS` oder auf Google Colab):**
- **Übungs-Notebook:** [`notebooks/exercises/08_malaria_cnn_transfer_pytorch.ipynb`](/notebooks/exercises/08_malaria_cnn_transfer_pytorch.ipynb) ([Direkt in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/08_malaria_cnn_transfer_pytorch.ipynb))
- **Vollständiges Lösungs-Notebook:** [`notebooks/solutions/08_malaria_cnn_transfer_pytorch_loesung.ipynb`](/notebooks/solutions/08_malaria_cnn_transfer_pytorch_loesung.ipynb) ([Lösung in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/08_malaria_cnn_transfer_pytorch_loesung.ipynb))

:::slides-only{minutes="3.0" subtitle="Datenqualität im Klinikalltag, Artefakte und Human-in-the-Loop"}
### Wieso die 95 % im Labor nicht direkt in die Praxis übertragbar sind
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Hürden im echten Krankenhaus [@who2016malaria; @reeschanner2023malaria]</strong>
<ul>
<li><strong>Realitätslücke:</strong> Echte Ausstriche enthalten überlappende Zellen, Staub, Blutplättchen &amp; violette <strong>Farbstoffrückstände</strong> (sehen aus wie Parasiten!).</li>
<li><strong>Klinische Studien [@reeschanner2023malaria]:</strong> Automatisierte KI-Mikroskope erreichen im Feld <strong>~88–90 % Sensitivität</strong> (≈ WHO Level-2-Standard).</li>
<li><strong>WHO Level-1-Experten [@who2016malaria]:</strong> Fordern &gt; 90 % plus exakte <em>Plasmodium</em>-Artbestimmung &amp; Parasitenzählung.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Optimale Arbeitsteilung (Human-in-the-Loop)</strong>
<ul>
<li><strong>Mensch allein:</strong> Hohe Präzision bei Artefakten, aber nur ~5.000 Zellen/Stunde &amp; Ermüdung.</li>
<li><strong>Modell allein:</strong> Prüft <strong>Hunderttausende Zellen/Stunde</strong> ohne Ermüdung, stolpert aber über Färbe-Artefakte.</li>
<li><strong>Praxis-Workflow:</strong> <strong>Vorscreening durch das Modell</strong>, abschließende <strong>Prüfung der Verdachtsfälle durch den Menschen</strong>!</li>
</ul>
</div>
</div>
</div>

> **Praxis-Lehre:** Hohe Genauigkeit auf einem kuratierten Datensatz ersetzt keine klinische Validierung; den größten Nutzen stiftet das Modell im **Vorscreening mit anschließender Prüfung durch Fachleute (*Human-in-the-Loop*)**.
<!-- notes -->
Diese Einordnung schärft das kritische Urteilsvermögen der Studierenden für jede Fachdisziplin: Ein starkes Kaggle- oder Paper-Ergebnis auf vorsegmentierten Einzelbildern ist erst der Anfang der Produktentwicklung, nicht das Ende (Rückbezug zum 5-%-ML-Code-Bild aus Vorlesung 06!).
:::

---

## Zusammenfassung

*Stufe 2: Entscheidungs-Kompaß für eigene Computer-Vision-Projekte*

:::slides-only{layout="section" minutes="0.5"}
# 5. Zusammenfassung & Ausblick
## Entscheidungs-Kompaß, Vision Transformer (ViT), YOLO & SAM
:::

### Entscheidungs-Kompaß für eigene Computer-Vision-Projekte

Welche Strategie wählen Sie wann, wenn Sie im Studium, in der Forschung oder im Unternehmen ein neues Bildproblem lösen wollen?

| Ihre Ausgangslage | Empfohlene Strategie in PyTorch | Begründung |
|---|---|---|
| **Wenige Bilder (100 bis 2.000), Motive ähneln Alltagsfotos** (Produkte, Tiere, Fahrzeuge, Pflanzen) | **Transfer Learning Phase 1** (`EfficientNet-B0` oder `ResNet50` eingefroren + Data Augmentation) | Universelle ImageNet-Filter passen sofort; nur ~2.500 Kopf-Gewichte verhindern Overfitting [@yosinski2014transferable] |
| **Spezialdomäne mit *Domain Shift*** (Mikroskopie, Röntgen, Satellit, Oberflächendefekte) | **2-Phasen-Transfer-Learning** (erst Phase 1 mit $\eta = 10^{-3}$, dann **Phase 2 Fine-Tuning** oberer Blöcke mit $\eta \approx 10^{-4}$) | Verbindet stabile Kanten-/Texturfilter mit domänenspezifisch nachgeschärften Objektfiltern |
| **Einsatz auf Smartphone, Raspberry Pi, Drohne oder im Browser** (knapper Speicher, Echtzeit) | **`MobileNetV2` / `MobileNetV3`** (3,5&nbsp;Mio. Parameter, ~14&nbsp;MB) [@sandler2018mobilenetv2; @howard2019mobilenetv3] | Kanalweise zerlegte Faltungen liefern Echtzeit-Inferenz selbst ohne Server-GPU |
| **Großer Spezialdatensatz (> 20.000 kleine Bilder) oder unübliche Kanalzahl** (z. B. 5-Kanal-Multispektralsensor) | **Eigenes kompaktes CNN** (3–4 Blöcke `Conv2d + BatchNorm + ReLU + MaxPool` + **`GAP`**) | Unter 100.000 Parameter, exakt auf eigene Kanalzahl und Bildgröße zugeschnitten |

:::slides-only{minutes="2.5" subtitle="Welches Verfahren für welches Bildprojekt?"}
### Entscheidungs-Kompaß für die Computer-Vision-Praxis

| Projektsituation | Beste Wahl in PyTorch | Warum? |
|---|---|---|
| **Wenig Daten (< 2.000 Alltagsfotos)** | **Transfer Learning Phase 1** (`EfficientNet-B0` / `ResNet50` eingefroren) | Nur ~2.500 Kopf-Gewichte → kaum Overfitting, fertig in Minuten [@yosinski2014transferable] |
| **Medizin, Mikroskopie, Labor (*Domain Shift*)** | **2-Phasen-Transfer-Learning** (Phase 1 → **Phase 2 Fine-Tuning** mit η ≈ 10⁻⁴) | Paßt hohe Merkmalsschichten behutsam an Fachstrukturen an, ohne Kantenwissen zu löschen |
| **Smartphone, Edge-Kamera, Echtzeit** | **`MobileNetV2` / `MobileNetV3`** [@sandler2018mobilenetv2; @howard2019mobilenetv3] | Extrem kompakt (~14&nbsp;MB), läuft in Millisekunden auf Mobilchips |
| **Spezial-Sensoren (z. B. 5 Kanäle) &amp; viel Daten** | **Eigenes kompaktes CNN mit `GAP`** (niemals riesiges `Flatten`!) | Frei wählbare Eingangskanäle, < 100.000 Gewichte, volle Kontrolle |

> **Checkliste vor jedem Start:** 1. Strikter **Gruppen-/Patienten-Split** · 2. **`weights.transforms()`** nutzen · 3. **Data Augmentation nur auf Train** · 4. **`Global Average Pooling`** statt `Flatten`!
<!-- notes -->
Die vier Punkte in der Takeaway-Zeile sind die kompakte Prüfungs- und Projekt-Checkliste für Vorlesung 08.
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus: Vision Transformer (ViT), Objekterkennung (YOLO) & Segmentierung (SAM)*

Über drei Jahrzehnte lang galten lokale Faltungen (`Conv2d`) als unverzichtbares Grundgesetz der Computer Vision. Seit **2020/2021** hat sich das Feld in zwei spannende Richtungen weiterentwickelt:

1. **Vision Transformer (ViT): Bildkacheln als „Wörter“ ohne jede Faltung:** Auf der Konferenz ICLR 2021 zeigten **Alexey Dosovitskiy et al.** unter dem programmatischen Titel *„An Image is Worth 16x16 Words“* [@dosovitskiy2021vit], daß dieselbe **Transformer-Architektur**, die große Sprachmodelle antreibt (**[Vorlesung 10](/10-sequenzen-transformer-llm/)**), auch Bilder mit Spitzenwerten klassifizieren kann, ganz ohne gleitende 3 × 3-Faltungen! Dazu zerschneidet ein Vision Transformer ein 224 × 224-Bild in ein festes Schachbrett aus **14 × 14 = 196 quadratischen Kacheln (*Patches*) à 16 × 16 Pixel** (Abbildung 12), wandelt jede Kachel linear in einen Embedding-Vektor (**[Vorlesung 03](/03-unueberwachtes-lernen/)**) um und addiert eine **Positions-Markierung (*Positional Embedding*)**, damit das Netz weiß, welche Kachel oben links und welche in der Mitte lag. Über den Mechanismus der **Selbstaufmerksamkeit (*Self-Attention*, [Vorlesung 10](/10-sequenzen-transformer-llm/))** vergleicht anschließend **jede Kachel gleichzeitig mit allen 195 anderen Kacheln** im gesamten Bild!
   - *Wann gewinnt CNN, wann ViT?* Weil ein ViT keine eingebaute lokale Nachbarschafts-Annahme (*Inductive Bias*) besitzt, lernt er von Null auf kleinen Datensätzen deutlich schlechter als ein CNN. Wird er jedoch auf Millionen Bildern vortrainiert und per **2-Phasen-Transfer-Learning** eingesetzt (auf unseren exakt selben 30 ungesehenen NIH-Test-Ausstrichen erreicht `ViT-Tiny` aus `timm` [@wightman2019timm] nach nur 2 Fine-Tuning-Epochen **96,6 % Test-Accuracy**, **97,0 % Sensitivität** auf infizierten Zellen und einen **ROC-AUC von 0,994**!), spielt sein globaler Blick über das gesamte Bild seine volle Stärke aus [@dosovitskiy2021vit].

:::slides-and-book{minutes="2.5" subtitle="Ausblick 1: Brücke zu den Transformern in Vorlesung 10" title="Vision Transformer (ViT): 16×16-Bildkacheln statt gleitender 3×3-Filter"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/08-vit-patches-vergleich.png" alt="Gegenüberstellung der 14x14-Patch-Zerlegung eines Vision Transformers (je 16x16 Pixel = 196 Kacheln) an zwei echten NIH-Blutzellen: Links 1. Gesunde Zelle in 196 Kacheln (alle inneren rosa Zellkacheln ähneln einander ohne lokalen Kontrastbruch); Rechts 2. Infizierte Zelle in 196 Kacheln (wenige Kacheln am linken Rand enthalten den scharfen violetten Parasiten; über Self-Attention setzen alle Kacheln diese Auffälligkeit sofort global in Beziehung)" />
<span class="ml-caption"><strong>Abbildung 12:</strong> Grundprinzip des <strong>Vision Transformers (ViT)</strong> nach <strong>Dosovitskiy et al.</strong> [@dosovitskiy2021vit]: Statt mit einem 3 × 3-Filter Pixel für Pixel zu gleiten, zerlegt das Modell ein 224 × 224-Bild in 14 × 14 = 196 Kacheln (<em>Patches</em>) à 16 × 16 Pixel und vergleicht über <strong>Self-Attention</strong> jede Kachel direkt mit allen anderen Kacheln (Details zum Transformer folgen in <strong>Vorlesung 10</strong>).</span>
</div>

> **CNN vs. Vision Transformer:** CNNs glänzen durch eingebaute lokale Nachbarschaft auf kleinen bis mittleren Datensätzen & Mobilgeräten; **vortrainierte Vision Transformer** dominieren heute oft bei sehr großen Datenmengen durch ihren globalen Bildkontext [@dosovitskiy2021vit].
<!-- notes -->
Wunderbare visuelle Brücke zu Vorlesung 10: Rechts im Gitter sieht man sofort, wie der violette Parasit exakt in zwei der 196 kleinen 16×16-Quadrate fällt. Für einen Transformer sind diese 196 Kacheln buchstäblich wie ein Satz aus 196 Wörtern!
:::

:::vertiefung{title="Mathematische & technische Vertiefung 2: Wie ein Vision Transformer (ViT) aus 16×16-Pixelkacheln Token-Vektoren formt"}
Verfolgen wir die exakten Tensor-Dimensionen eines Standard-**Vision Transformers (`ViT-Base/16`)** [@dosovitskiy2021vit] von der Bilddatei bis zur Klassifikation:
1. **Patch-Zerlegung:** Ein RGB-Eingabebild $x \in \mathbb{R}^{3 \times 224 \times 224}$ wird in $N = \frac{224}{16} \times \frac{224}{16} = 14 \times 14 = \mathbf{196}$ nicht überlappende Kacheln der Größe $3 \times 16 \times 16$ zerschnitten.
2. **Lineare Patch-Einbettung (*Patch Embedding*):** Jede Kachel enthält $3 \times 16 \times 16 = \mathbf{768}$ Farbwerte und wird durch eine lernbare Matrix $E \in \mathbb{R}^{768 \times D}$ (bei `ViT-Base`: $D = 768$, bei `ViT-Tiny`: $D = 192$) in einen Token-Vektor projiziert. *(Technischer Trick in PyTorch: Das ist mathematisch exakt identisch zu einer einzigen Faltungsschicht `nn.Conv2d(3, D, kernel_size=16, stride=16)`!)*
3. **`[CLS]`-Sammeltoken & Positions-Vektoren:** Vor die 196 Bildkacheln wird ein künstlicher lernbarer Klassifikations-Vektor $x_{\text{cls}} \in \mathbb{R}^D$ gestellt (Gesamtlänge der Sequenz: **197 Tokens**). Da eine Menge aus Kacheln ohne Gitter ihre Ortsinformation verlöre, wird auf jede Position $i \in \{0, \dots, 196\}$ ein eigener lernbarer **Positions-Vektor (*Positional Embedding*)** $p_i \in \mathbb{R}^D$ addiert.
4. **Globale Self-Attention vs. quadratische Kosten $\mathcal{O}(N^2)$:** In jeder Transformer-Schicht befragt jedes der 197 Tokens sämtliche 197 Tokens ($197 \times 197 = 38.809$ Paarvergleiche). Steigt die Bildauflösung auf z. B. 1.024 × 1.024 Pixel (4.096 Patches), wächst diese Paar-Matrix quadratisch auf **16,8 Millionen Vergleiche pro Schicht** an, einer der Hauptgründe, warum auf hochauflösenden Mikroskopie- oder Echtzeit-Edge-Bildern CNNs und hybride Fenster-Architekturen weiterhin eine zentrale Rolle spielen.
:::

### Was geschieht Schicht für Schicht im Vision Transformer?

Anders als ein CNN, das die Bildfläche über `MaxPool2d` schrittweise halbiert (128 → 64 → 32 → 16) und erst in tiefen Schichten ein großes Blickfeld erreicht, behält ein Vision Transformer das **14 × 14-Kachelgitter über sämtliche 12 Blöcke unverändert** bei. Jeder einzelne Transformer-Block kombiniert dabei zwei Schritte mit Residual-Verbindung: Zuerst tauscht **Multi-Head Self-Attention** Informationen *zwischen* allen 197 Tokens über mehrere parallele „Blickwinkel“ (Köpfe) aus, danach verarbeitet ein kleines **MLP** jedes Token einzeln weiter. Über die Tiefe unseres `ViT-Tiny` (12 Blöcke, 3 Köpfe, $D = 192$) ergibt sich so eine klare Arbeitsteilung:

- **Station 0–1 (Patch-Embedding & Positions-Vektoren):** Jede 16 × 16-Kachel wird linear in einen 192-dimensionalen Vektor übersetzt und mit ihrem gelernten **Positions-Embedding** addiert. Erst durch diese Positionsvektoren erwirbt der Transformer überhaupt ein 2D-Raumgefühl: Nachbarkacheln weisen eine stark ähnliche Kodierung auf, ohne daß jemals eine feste Faltungsnachbarschaft programmiert wurde.
- **Station 2 (Frühe Blöcke, Block 1–4):** In den ersten Schichten arbeiten die drei Attention-Köpfe teils noch lokal an Zellrändern und Hell-Dunkel-Kontrasten, knüpfen aber gleichzeitig bereits erste **globale Querverbindungen** über das gesamte Bild. Eine Kachel am linken Zellrand kann schon in Block 2 direkt mit einer gegenüberliegenden Kachel kommunizieren – wofür ein CNN erst mehrere gestapelte Faltungs- und Pooling-Blöcke benötigt.
- **Station 3 (Mittlere Blöcke, Block 5–8):** In der Mitte des Netzes spezialisieren sich die Köpfe zunehmend auf semantische Bildbereiche: Ein Kopf trennt den dunklen Mikroskop-Hintergrund vom Zellkörper, ein weiterer verfolgt die Zellkontur, und ein dritter vergleicht verdächtige Farb- oder Texturabweichungen direkt mit der übrigen gesunden Zellfläche. Genau dieser globale Abgleich schützt vor Farb-Täuschungen: Färbt die Giemsa-Lösung eine gesunde Zelle insgesamt kräftig violett, ähneln sich alle inneren Kacheln gegenseitig, und das lokale Ausreißer-Signal bleibt aus.
- **Station 4–5 (Späte Blöcke, Rollout & `[CLS]`-Diagnose, Block 9–12):** In den obersten Schichten bündelt das vorangestellte **`[CLS]`-Sammeltoken** sämtliche diagnostischen Hinweise aus den 196 Kacheln. Der **12-Block-Attention-Rollout** verfolgt diesen Informationsfluß über alle Schichten zurück und hebt präzise die 2 bis 4 ausschlaggebenden Parasiten-Kacheln hervor. Zum Abschluß wertet ein einziger linearer Kopf (`Linear(192, 2)` + `Softmax`) diesen 192-dimensionalen `[CLS]`-Vektor aus – das direkte Gegenstück zum 128-Kanal-`GAP` unseres CNNs.

Wie „sieht“ der Vision Transformer damit exakt **dieselben sechs ungesehenen Malariazellen** wie unser CNN in der Case Study? In der folgenden interaktiven Live-Demo verfolgen Sie die echten PyTorch-Aktivierungen unseres feinangepaßten **`ViT-Tiny`** (96,6 % Test-Accuracy) Schritt für Schritt im Direktvergleich zum CNN – einschließlich aufschlußreicher Fälle, in denen der globale Blick schwache Parasiten deutlich sicherer erkennt (99,7 % gegenüber 83,0 %), am schwierigen Grenzfall aber auch überkonfident irren kann. Klicken Sie direkt auf beliebige 16 × 16-Kacheln im Zellbild, um deren Positions-Nachbarschaft oder globale Patch-zu-Patch-Attention live aufleuchten zu lassen:

:::marimo{title="Röntgenblick in den Vision Transformer: ViT-Tiny Schicht für Schicht auf echten Malariazellen" source="/notebooks/marimo/08_vit_layer_xray.py" description="Vergleichen Sie exakt dieselben 6 ungesehenen NIH-Malariazellen im Vision Transformer (ViT-Tiny): 14×14-Kacheln, gelernte Positions-Ähnlichkeit, Multi-Head Self-Attention in Block 2/6/12 (inkl. Klick auf jede Kachel!), 12-Block-Rollout und [CLS]-Diagnose im Direktvergleich zum CNN."}
:::

:::slides-only{minutes="3.5" subtitle="Ausblick Live-Demo: Dieselben 6 Malariazellen im Vision Transformer (ViT-Tiny)"}
### Live-Demo: Eine Malariazelle reist durch den Vision Transformer (ViT)
<iframe src="/marimo/08_vit_layer_xray/index.html?embed=slide" title="Interaktiver Schicht-für-Schicht-Durchlauf durch ViT-Tiny mit Multi-Head Self-Attention auf denselben sechs NIH-Malariazellen" class="ml-demo-iframe"></iframe>

> **Ohne Faltung zum Ziel:** Anders als beim CNN bleibt das 14 × 14-Kachelgitter durch alle 12 Blöcke konstant – Self-Attention verknüpft Kacheln ab Schicht 1 global und bündelt die Diagnose im `[CLS]`-Token.
<!-- notes -->
Direktvergleich zur CNN-Live-Demo auf Folie 33 mit exakt denselben sechs ungesehenen Malariazellen! Drei besonders eindrucksvolle Klicks im Hörsaal: (1) In Station 1 „Embed + Pos“ verschiedene Kacheln links anklicken: Sofort leuchtet rechts die gelernte 2D-Nachbarschaft der Positional Embeddings rot auf. (2) In Station 2 oder 4 direkt auf den Parasiten im Zellbild klicken: Patch-zu-Patch Self-Attention zeigt, mit welchen anderen Kacheln der gesamte Bildraum kommuniziert. (3) In Station 4 den „12-Block Rollout“ und in Station 5 den Direktvergleich CNN vs. ViT-Tiny (besonders beim schwachen Parasiten und beim Grenzfall) zeigen – optimale Brücke zu DINOv2-Attention in Vorlesung 09 und Self-Attention in Vorlesung 10!
:::

2. **Über die Einzelbild-Klassifikation hinaus: Objekterkennung (`YOLO`) & Segmentierung (`SAM`):** Unsere heutige Fallstudie beantwortete für ein bereits ausgeschnittenes Zellbild die Frage *„Was ist auf diesem Bild?“* (**Bildklassifikation**, Abbildung 13, links). Auf einem vollständigen Mikroskop-Blutausstrich mit 300 Zellen oder im Kamerabild eines Fahrzeugs im Stadtverkehr müssen jedoch zuerst alle Objekte überhaupt **gefunden und abgegrenzt** werden:
   - **Objekterkennung (*Object Detection*, z. B. `YOLO`, *You Only Look Once* [@redmon2016yolo], oder Transformer-basiert `DETR` [@carion2020detr]):** Sagt in einem einzigen schnellen Netzdurchlauf gleichzeitig beliebig viele **Begrenzungsrahmen (*Bounding Boxes* $[x, y, b, h]$)** samt Objektklasse und Konfidenz voraus (etwa alle 250 Blutzellen im Gesichtsfeld oder Fußgänger, Ampeln und Schilder in Echtzeit mit über 60 Bildern pro Sekunde).
   - **Bildsegmentierung (*Image Segmentation*, klassisch biomedizinisch mit `U-Net` [@ronneberger2015unet] sowie universell mit `Segment Anything / SAM` [@kirillov2023sam]):** Geht noch einen Schritt weiter und ordnet **jedem einzelnen Pixel** exakt zu, zu welchem Objektumriß er gehört, unverzichtbar, um etwa das exakte Volumen eines Tumors im MRT zu vermessen oder überlappende Blutzellen sauber voneinander zu trennen. Als modernes **Vision Foundation Model** (trainiert auf 11 Millionen Bildern mit über 1 Milliarde Masken) kann `SAM` selbst völlig unbekannte Objekte wie Zellen unter dem Mikroskop auf einen einzigen Mausklick hin (*Promptable Segmentation*) ohne Neutraining präzise freistellen [@kirillov2023sam].

:::slides-and-book{minutes="2.5" subtitle="Ausblick 2: Was kommt nach der Einzelbild-Klassifikation?" title="Drei Kernaufgaben der Computer Vision: Klassifikation, Detection (YOLO) & Segmentierung (SAM)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/08-vision-aufgaben-uebersicht.drawio.svg" alt="Dreiteilige Übersichtskarte der Computer-Vision-Aufgaben: 1. Bildklassifikation (VL 08, Frage: WAS ist auf dem Bild? Ausgabe: 1 Label je Gesamtbild wie Infiziert 99,1 %, ResNet/MobileNet/EfficientNet/ViT); 2. Objekterkennung / Object Detection (Frage: WAS befindet sich WO? Ausgabe: mehrere Rahmen (x, y, b, h) + Klasse im Blutausstrich oder Straßenverkehr in Echtzeit, YOLO & DETR); 3. Bildsegmentierung (Frage: WELCHES PIXEL gehört wozu? Ausgabe: pixelgenaue Konturmaske je Zelle oder Tumor, U-Net & Segment Anything SAM)" />
<span class="ml-caption"><strong>Abbildung 13:</strong> Einordnung der Bildklassifikation (links) gegenüber <strong>Objekterkennung</strong> (<code>YOLO</code> [@redmon2016yolo], <code>DETR</code> [@carion2020detr], Mitte) und <strong>pixelgenauer Segmentierung</strong> (<code>U-Net</code> [@ronneberger2015unet], <code>SAM</code> [@kirillov2023sam], rechts). Intern bauen auch Detektoren und Segmentierungsnetze auf denselben vortrainierten CNN- oder ViT-Backbones auf.</span>
</div>

> **Baukasten-Prinzip:** Haben Sie CNN- und ViT-Backbones verstanden, kennen Sie zugleich den Motor hinter modernen Echtzeit-Detektoren (`YOLO`) und universellen Segmentierungsmodellen (`SAM`)!
<!-- notes -->
Damit schließt sich auch der Kreis zur Praxisfrage „Woher stammen die 27.558 einzeln ausgeschnittenen Zellen im NIH-Datensatz?“: In einer vollständigen Mikroskop-Pipeline findet zuerst ein Detektor/Segmentierer alle einzelnen roten Blutkörperchen auf dem großen Ausstrichfoto, und danach prüft der Klassifikator jede Zelle!
:::

Damit bleibt zum Abschluß dieses achten Kapitels genau **eine kritische Frage** offen: Unser feinangepaßtes Netz meldet auf einer Blutzelle mit hoher Konfidenz *„99,4 % Wahrscheinlichkeit für Malaria“*. **Doch woher wissen wir, ob das Netz tatsächlich auf den violetten Parasiten im Zellinneren geschaut hat und nicht etwa auf eine zufällige Verformung des äußeren Zellrandes oder ein Färbe-Artefakt?** Genau dieses Röntgengerät für tiefe Black-Box-Modelle (**Explainable AI** mit **Grad-CAM**, **Attention-Heatmaps**, **SHAP**, **Fairness-Prüfung** und dem **EU AI Act**) öffnen wir nächste Woche in **[Vorlesung 09](/09-explainable-ai-fairness/)** direkt an unserem heutigen Malaria-Modell!

:::slides-only{minutes="2.0" subtitle="Zusammenfassung & Cliffhanger zu Vorlesung 09"}
### Fazit & Ausblick auf Vorlesung 09: Worauf schaut unser Netz tatsächlich?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Was Sie heute mitnehmen</strong>
<ul>
<li><strong>CNNs komprimieren räumlich:</strong> Kleine geteilte 3 × 3-Filter + Pooling + <code>GAP</code> schlagen Millionen-Parameter-MLPs mit einem Bruchteil der Gewichte.</li>
<li><strong>Data Augmentation:</strong> Zwingt zu echter Invarianz, aber domänengerecht und <strong>nur auf Trainingsdaten</strong>!</li>
<li><strong>2-Phasen-Transfer-Learning:</strong> Vortrainiertes Backbone erst einfrieren, bei <em>Domain Shift</em> mit kleiner Lernrate feinjustieren.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Nächste Woche: Vorlesung 09 (XAI, Fairness &amp; Recht)</strong>
<ul>
<li><strong>Offene Vertrauensfrage:</strong> Unser Netz erreicht ~96,5 %, aber schaut es <em>tatsächlich</em> auf den Parasiten oder heimlich auf den Zellrand?</li>
<li><strong>Bild- &amp; Tabellen-XAI:</strong> Mit <strong>Grad-CAM</strong>, <strong>Attention-Karten</strong> &amp; <strong>SHAP</strong> direkt ins Modell blicken!</li>
<li><strong>Verantwortung:</strong> Algorithmischer Bias, Fairness-Maße &amp; Pflichten nach dem <strong>EU AI Act</strong>.</li>
</ul>
</div>
</div>
</div>

> **Schlußgedanke:** Hohe Test-Genauigkeit sagt Ihnen, *wie oft* ein Modell richtig liegt; erst **Explainable AI (Vorlesung 09)** zeigt Ihnen, *aus welchen Gründen* es entscheidet.
<!-- notes -->
Spannender Cliffhanger für nächste Woche: Wir nehmen in Vorlesung 09 exakt unser heutiges MobileNetV2 auf derselben Malariazelle unter die Grad-CAM-Lupe und werden eine handfeste Überraschung erleben, wohin das eingefrorene Phase-1-Modell im Vergleich zum feinangepaßten Modell tatsächlich schaut!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

#### Stufe 1: Verständnisfragen (ohne Code beantwortbar)

1. Ein RGB-Foto der Größe 200 × 200 Pixel soll in die erste Schicht eines Netzes eingespeist werden. Vergleichen Sie die exakte Anzahl lernbarer Parameter (inkl. Biases) zwischen **(a)** einer vollvernetzten MLP-Schicht mit 64 Knoten (`nn.Linear`) und **(b)** einer Faltungsschicht `nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1, bias=True)`. Warum erkennt Schicht (b) ein Muster außerdem auch dann noch, wenn es im Bild um 50 Pixel verschoben wird?
2. Eine Kollegin aus Ihrem Projektteam wendet vor dem `train_test_split` eine Schleife an, die jedes der 2.000 Mikroskopbilder dreimal zufällig dreht, speichert alle 8.000 Bilder in einem Ordner ab und teilt diesen Ordner anschließend zufällig im Verhältnis 80 : 20 in Training und Test auf. Außerdem nutzt sie `VerticalFlip` für einen zweiten Datensatz mit Fotos von Straßenschildern. Welche **zwei methodischen Fehler** stecken in diesem Vorgehen?
3. Warum darf man beim **Transfer Learning** auf einem kleinen eigenen Datensatz **nicht** sofort in Epoche 1 das gesamte vortrainierte Backbone auftauen und gemeinsam mit dem neu initialisierten Klassifikationskopf bei einer großen Lernrate ($\eta = 10^{-2}$) trainieren?

#### Stufe 2: Anwendungs- und Rechenaufgaben

4. Ein Tensor der Form `(Batch = 16, Kanäle = 3, Höhe = 64, Breite = 64)` durchläuft nacheinander: **(1)** `nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)`, **(2)** `nn.MaxPool2d(kernel_size=2, stride=2)`, **(3)** `nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0)` *(ohne Padding!)* und **(4)** `nn.AdaptiveAvgPool2d(1)`. Bestimmen Sie die exakte Tensorform `(B, C, H, W)` nach jedem der vier Schritte!
5. Öffnen Sie den interaktiven **3×3-Filter- & Pooling-Explorer** auf der *Malaria-Blutzelle*: Wählen Sie den **diagonalen Kantenfilter** `[+2, +1, 0; +1, 0, -1; 0, -1, -2]` und schalten Sie `ReLU` einmal ein und einmal aus. Welche Teile der Zelle verschwinden durch `ReLU` (blau markiert ohne `ReLU`), und welche Information bleibt nach dem 2 × 2-Max-Pooling erhalten?

#### Stufe 3: Vertiefungs-Challenge (PyTorch-Experiment im Malaria-Notebook)

6. Öffnen Sie [`notebooks/exercises/08_malaria_cnn_transfer_pytorch.ipynb`](/notebooks/exercises/08_malaria_cnn_transfer_pytorch.ipynb): Vergleichen Sie auf den ungesehenen Test-Ausstrichen Ihr `MobileNetV2` nach **Phase 1** und **Phase 2** bei drei verschiedenen Entscheidungsschwellenwerten $\tau \in \{0{,}50;\; 0{,}30;\; 0{,}15\}$ für die Klasse *Infiziert*. Wie stark sinkt die Zahl übersehener Malaria-Zellen (FN), und wie viele zusätzliche Fehlalarme (FP) entstehen dafür (**[Vorlesung 06](/06-modell-evaluation/)**)?

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
- **Zu 1:** **(a) Vollvernetztes MLP:** Das Bild hat $3 \times 200 \times 200 = 120.000$ Eingänge; mit 64 Zielknoten entstehen $(120.000 + 1) \times 64 = \mathbf{7.680.064}$ Parameter. **(b) `Conv2d(3, 64, kernel_size=3)`:** Jeder der 64 Filter ist ein 3 × 3 × 3-Würfel (27 Gewichte + 1 Bias), zusammen also $(27 + 1) \times 64 = \mathbf{1.792}$ Parameter (**über 4.280-mal weniger!**). Durch *Weight Sharing* gleitet exakt derselbe 3 × 3 × 3-Filter auch über die um 50 Pixel verschobene Position und liefert dort denselben Ausschlag.
- **Zu 2:** **Fehler 1 (Duplikat-Data-Leakage + verfälschter Test):** Durch das Augmentieren *vor* dem Split landen Originalzelle und leicht gedrehte Kopie derselben Zelle gleichzeitig im Training und im Test; zudem enthält das Testset künstlich veränderte statt rein realer Bilder. **Fehler 2 (Domänen-Verletzung):** `VerticalFlip` stellt Straßenschilder auf den Kopf (erzeugt real nicht existierende oder inhaltlich falsche Verkehrszeichen).
- **Zu 3:** Der neu aufgesetzte Klassifikationskopf startet mit zufälligen Gewichten und erzeugt in den ersten Schritten hohe zufällige Fehlergradienten. Bei aufgetautem Backbone und großer Lernrate würden diese ungerichteten Gradienten die fein abgestimmten vortrainierten Filter in wenigen Updates überschreiben (*Catastrophic Forgetting*). Deshalb erst Phase 1 (Backbone eingefroren), dann Phase 2 mit rund 10× kleinerer Lernrate!
- **Zu 4:** Nach **(1)** `Conv2d(3→32, k=3, s=1, p=1)`: **`(16, 32, 64, 64)`** · Nach **(2)** `MaxPool2d(2, 2)`: **`(16, 32, 32, 32)`** · Nach **(3)** `Conv2d(32→64, k=3, s=1, p=0)`: $H_{\text{aus}} = \lfloor (32 + 0 - 3)/1 \rfloor + 1 = 30$, also **`(16, 64, 30, 30)`** · Nach **(4)** `AdaptiveAvgPool2d(1)`: **`(16, 64, 1, 1)`** (nach `Flatten`: `(16, 64)`).
- **Zu 5:** Ohne `ReLU` enthält die Faltungskarte sowohl stark positive Kanten (hell→dunkel entlang der Hauptdiagonale, rot) als auch stark negative Gegenkanten (dunkel→hell, blau). `ReLU` kappt alle negativen Werte auf 0, so daß nur eine klar gerichtete Kantenorientierung übrigbleibt; das 2 × 2-Max-Pooling komprimiert die Fläche auf ein Viertel, behält aber die hellsten Ausschläge an Zellwand und Parasit zuverlässig bei.
- **Zu 6:** Beim Absenken der Schwelle von 0,50 auf 0,20 bis 0,15 steigt der Recall (Sensitivität) auf infizierten Zellen typischerweise auf über 98 % bis 99 % (kaum noch übersehene Erreger), während die Zahl der Fehlalarme (FP) moderat zunimmt: für ein medizinisches Vor-Screening mit menschlicher Endkontrolle (*Human-in-the-Loop*) genau der gewünschte Betriebspunkt (vollständiger Code in [`notebooks/solutions/08_malaria_cnn_transfer_pytorch_loesung.ipynb`](/notebooks/solutions/08_malaria_cnn_transfer_pytorch_loesung.ipynb)).
:::

---

## Literatur und weitere Links

*Stufe 2/3: Verifizierte Primärquellen, Open-Access-Lehrbücher & interaktive Ressourcen*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **S. J. D. Prince (2023), *Understanding Deep Learning*, Kap. 10 (*Convolutional Networks*) [@prince2023udl] & A. Zhang et al. (2023), *Dive into Deep Learning*, Kap. 7 & 8 (*Modern CNNs*) [@zhang2023d2l]:** Beide frei im Browser verfügbaren Standardwerke erklären Faltungen, Pooling, ResNet und Transfer Learning mit hervorragenden Skizzen und direkt ausführbarem PyTorch-Code.
- **K. Fukushima (1980), *Neocognitron* [@fukushima1980neocognitron], Y. LeCun et al. (1998), *Gradient-based learning applied to document recognition* [@lecun1998lenet] & D. Cireșan, U. Meier, J. Schmidhuber (2012), *Multi-column deep neural networks for image classification* [@ciresan2012mcdnn]:** Die drei historischen Meilensteine von der ersten tiefen Faltungshierarchie über Backprop-CNNs bis zum ersten übermenschlichen GPU-CNN-Wettbewerbssieg.
- **J. Yosinski et al. (2014), *How transferable are features in deep neural networks?* [@yosinski2014transferable], K. He et al. (2016), *ResNet* [@he2016resnet], M. Sandler et al. (2018), *MobileNetV2* [@sandler2018mobilenetv2] & A. Dosovitskiy et al. (2021), *Vision Transformer* [@dosovitskiy2021vit]:** Die vier zentralen Architektur- und Transfer-Learning-Arbeiten, auf denen heutige Bildpipelines in Industrie und Forschung aufbauen.
- **S. Rajaraman et al. (2018), *PeerJ* [@rajaraman2018malaria] & R. R. Rees-Channer et al. (2023), *Frontiers in Malaria* [@reeschanner2023malaria]:** Das Originalpaper unseres NIH-Malaria-Datensatzes zusammen mit einer realistischen klinischen Evaluierung automatisierter KI-Mikroskopie.

### Weitere geprüfte Links

- **CNN Explainer (Polo Club of Data Science, Georgia Tech): Interaktive Live-Visualisierung eines kompletten CNNs im Browser:** [https://poloclub.github.io/cnn-explainer/](https://poloclub.github.io/cnn-explainer/)
- **Stanford CS231n (*Deep Learning for Computer Vision*): Frei zugängliche Kursnotizen zu CNNs & Transfer Learning:** [https://cs231n.github.io/convolutional-networks/](https://cs231n.github.io/convolutional-networks/)
- **PyTorch `torchvision.models` Dokumentation (Übersicht aller vortrainierten Gewichte, Top-1-Genauigkeiten & Parameterzahlen):** [https://pytorch.org/vision/stable/models.html](https://pytorch.org/vision/stable/models.html)
- **Offizieller NIH-Malaria-Datensatz (*U.S. National Library of Medicine*, Public Domain):** [https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html#malaria-datasets](https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html#malaria-datasets)
