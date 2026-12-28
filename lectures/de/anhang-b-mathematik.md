---
id: "B"
order: 15
act: 5
title: "Mathematischer Werkzeugkasten"
subtitle: "Einführung und optionale Vertiefung der nötigen Mathematik nach Vorlesungswoche"
leitfrage: "Welche mathematischen Grundbegriffe helfen beim Verständnis von Machine Learning, und in welcher Woche begegnen sie Ihnen zuerst?"
duration: "Referenz (~30 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Machine Learning läßt sich auf konzeptioneller Ebene ohne schwere Formelwände verstehen; genau darauf baut der Kernpfad dieses Kurses auf. Sobald Sie jedoch verstehen möchten, *warum* ein Gradient-Descent-Schritt bergab läuft, *wieso* fehlende Skalierung K-Means zerstört, *weshalb* seltene Krankheiten zu Fehlalarmen führen oder *wie* Attention-Matrizen, Landau-Komplexität und GRPO-Vorteile rechnerisch ineinandergreifen, werden einige wenige, wiederkehrende mathematische Bausteine zu einem enorm nützlichen Werkzeug.

Dieser Anhang ordnet sämtliche Formeln des Kurses strikt nach der **Vorlesungswoche ihrer ersten Verwendung**. Jede Formel steht zentriert für sich und wird direkt darunter stets nach demselben Schema erklärt: zuerst **Wie die Formel rechnet** (alle Symbole und Rechenschritte) und danach **Warum genau diese Form?** (die mathematische und fachliche Begründung sowie die Grenzen alternativer Ansätze). Alle Symbole folgen der verbindlichen Kurs-Notation: $t$ bezeichnet stets den Zeit- bzw. Sequenzschritt, $\tau$ den Entscheidungsschwellenwert, $\eta$ die Lernrate und $\theta$ die Modellgewichte.

| Erste Woche | Mathematisches Kernkonzept | Direkter Einsatz im Kurs |
|---|---|---|
| **[Woche&nbsp;02](/02-grundlagen-data-science/)** | Lage-, Streuungsmaße (IQR), Korrelation, Verteilungen & $p$-Wert | Explorative Datenanalyse (EDA), Ausreißer, *Anscombe's Quartet* |
| **[Woche&nbsp;03](/03-unueberwachtes-lernen/)** | Vektoren, Normen, Distanzen, Kosinus & Silhouette | `StandardScaler`, K-Means, PCA, Embeddings |
| **[Woche&nbsp;04](/04-ueberwachtes-lernen-regression/)** | Fehlermaße, $R^2$, Ableitungen, Gradienten & Matrizen | MAE/MSE/RMSE, Gradient Descent, Ridge ($L_2$) & Lasso ($L_1$) |
| **[Woche&nbsp;05](/05-ueberwachtes-lernen-klassifikation/)** | Sigmoid, Log-Loss, Logarithmen, Gini & Entropie | Logistische Regression, Entscheidungsbäume, Boosting |
| **[Woche&nbsp;06](/06-modell-evaluation/)** | Bedingte Wahrscheinlichkeit, Satz von Bayes & Kostenschwelle | Prävalenz-Falle, Konfusionsmatrix, optimales $\tau^*$ |
| **[Woche&nbsp;07](/07-neuronale-netze/)** | Kettenregel, Softmax & Kreuzentropie | Backpropagation, MLP-Schichten, Aktivierungen |
| **[Woche&nbsp;08](/08-computer-vision-cnn/)** | Diskrete 2D-Faltung & Tensor-Dimensionen | `nn.Conv2d`, Padding/Stride, Parameterbudgets |
| **[Woche&nbsp;09](/09-explainable-ai-fairness/)** | Shapley-Werte, Grad-CAM & Fairness-Identität | SHAP, visuelle Heatmaps, Unmöglichkeitstheorem |
| **[Woche&nbsp;10](/10-sequenzen-transformer-llm/)** | Informationstheorie, KL-Divergenz, Attention & Landau-Notation | Next-Token-Loss, Self-Attention, Temperatur, $\mathcal{O}(n^2)$ |
| **[Woche&nbsp;11](/11-generative-ai-praxis/)** | Hybrid-RAG (RRF), Diffusion (DDPM/CFG) & Flow Matching | BM25 + Vektorsuche, Bild-Diffusion, Rectified Flow |
| **[Woche&nbsp;12](/12-agentic-ai/)** | Unabhängige Erfolgswahrscheinlichkeiten (`pass@k` vs. `pass^k`) | Agenten-Evals, mehrstufige Zuverlässigkeit |
| **[Woche&nbsp;13](/13-reinforcement-learning/)** | MDP, Bellman-Gleichung, PPO-Clipping & GRPO-Vorteil | Q-Learning, Policy Gradients, DPO & RLVR |

---

## Woche 2: Deskriptive Statistik, Korrelation & Grundverteilungen

In [Vorlesung 02](/02-grundlagen-data-science/) verdichten wir rohe Tabellen zunächst zu wenigen Kennzahlen. Für $n$ Meßwerte $x_1, \dots, x_n$ gelten:

### Arithmetisches Mittel (Mean) vs. Median

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

**Wie die Formel rechnet:** Das Summenzeichen $\sum_{i=1}^{n}$ addiert alle $n$ Einzelwerte $x_1 + x_2 + \dots + x_n$ und teilt das Ergebnis durch die Stichprobengröße $n$. Geometrisch ist $\bar{x}$ der Schwerpunkt, auf dem die Datenpunkte im Gleichgewicht liegen.

**Warum genau diese Form?** Der Mittelwert nutzt jede einzelne Messung mit vollem Gewicht und ist Grundlage für Varianz, Regression und viele Tests. Genau das ist zugleich seine Schwäche: Ein einziger extremer Ausreißer (etwa ein Milliardär in einer Einkommensstichprobe) zieht $\bar{x}$ stark nach oben. Deshalb ergänzen wir ihn um den **Median** (mittlerer Wert der aufsteigend sortierten Reihe, 50-%-Quantil), der nur die Rangposition betrachtet und bei schiefen Verteilungen wie Einkommen oder Hauspreisen robust bleibt.

### Stichprobenvarianz und Standardabweichung

$$
s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}
$$

**Wie die Formeln rechnen:** Für jeden Punkt $x_i$ messen wir seine Abweichung vom Schwerpunkt $(x_i - \bar{x})$, quadrieren diese Differenz, summieren über alle $n$ Punkte und teilen durch $n - 1$ (für $n \ge 2$). Die Standardabweichung $s$ zieht anschließend die Quadratwurzel aus der Varianz $s^2$.

**Warum genau diese Form?**

1. **Quadrieren statt einfach addieren:** Die unquadrierten Abweichungen $\sum (x_i - \bar{x})$ ergeben per Definition immer exakt $0$, weil positive und negative Abweichungen einander auslöschen. Das Quadrat macht alle Terme nicht-negativ, gewichtet große Ausreißer stärker und ist im Gegensatz zum Betrag $|x_i - \bar{x}|$ überall glatt differenzierbar (entscheidend für die Optimierung in Woche 4).
2. **Nenner $n - 1$ (*Bessel-Korrektur*):** Weil wir den unbekannten wahren Populationsmittelwert $\mu$ durch den Stichprobenmittelwert $\bar{x}$ ersetzen, liegen die Datenpunkte im Schnitt etwas näher an $\bar{x}$ als an $\mu$. Eine Division durch $n$ würde die wahre Streuung systematisch unterschätzen; $n - 1$ korrigiert genau diesen Verlust eines *Freiheitsgrads* und macht $s^2$ erwartungstreu.
3. **Wurzel $s = \sqrt{s^2}$:** Durch das Quadrieren trägt $s^2$ eine unanschauliche Einheit (etwa $\text{Euro}^2$); die Wurzel führt zurück zur Originaleinheit (Euro).

### Interquartilsabstand (IQR)

$$
\text{IQR} = \text{Q75} - \text{Q25}
$$

**Wie die Formel rechnet:** Wir sortieren alle Meßwerte der Größe nach, bestimmen das untere Quartil $\text{Q25}$ (25-%-Marke) sowie das obere Quartil $\text{Q75}$ (75-%-Marke) und bilden ihre Differenz. Der Interquartilsabstand (*Interquartile Range*, IQR) mißt exakt die Breite der mittleren 50 % der Daten.

**Warum genau diese Form?** Genau wie der Median das robuste Gegenstück zum Mittelwert ist, bildet der IQR das **ausreißerrobuste Gegenstück** zu Standardabweichung $s$ und Spannweite ($\max - \min$). Weil die äußersten 25 % oben und unten vollständig unberücksichtigt bleiben, bleibt der IQR bei extremen Meßfehlern oder Gehaltsspitzen stabil und liefert im Boxplot direkt die klassische Ausreißer-Faustregel (Werte jenseits von $1{,}5 \cdot \text{IQR}$ außerhalb der Box).

### Pearson-Korrelationskoeffizient $r$

$$
r_{xy} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}} \in [-1, +1]
$$

**Wie die Formel rechnet:** Der **Zähler** multipliziert für jede Beobachtung $i$ die Abweichung in $x$ mit der Abweichung in $y$ (*Kovariation*): Liegen beide Werte gleichzeitig über ihrem Durchschnitt (plus mal plus) oder gleichzeitig darunter (minus mal minus), entsteht ein positiver Beitrag; weichen sie entgegengesetzt ab, ein negativer. Der **Nenner** bildet das Produkt der jeweiligen Gesamtstreuungen von $x$ und $y$.

**Warum genau diese Form?** Ohne den Nenner hinge das Ergebnis von den Maßeinheiten ab (ein Wechsel von Metern auf Zentimeter würde den Zähler verhundertfachen). Die Division durch beide Streuungen macht $r_{xy}$ **skaleninvariant und dimensionslos** im Bereich $[-1, +1]$ ($+1$ = perfekte positive Gerade, $-1$ = perfekte negative Gerade). Weil $r_{xy}$ ausschließlich **lineare** Gleichläufigkeit mißt, liefert eine perfekte Parabel $y = x^2$ (symmetrisch um $0$) dennoch $r_{xy} = 0$. Zudem beweist $r \approx 1$ niemals Kausalität, weil eine verborgene Drittvariable (*Confounder*) beide Größen gemeinsam treiben kann (vgl. [Anhang F](/anhang-f-forschungsfronten/)).

:::vertiefung{title="Grundlegende Wahrscheinlichkeitsverteilungen & p-Wert beim Hypothesentesten"}
In [Vorlesung 02](/02-grundlagen-data-science/) begegnen Ihnen drei zentrale Verteilungen, auf denen statistische Tests und ML-Verlustfunktionen aufbauen:

#### Normalverteilung $\mathcal{N}(\mu, \sigma^2)$ (stetig, Gauß-Glockenkurve)

$$
f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right), \qquad \mathbb{E}[X] = \mu, \qquad \text{Var}(X) = \sigma^2
$$

**Wie die Formel rechnet:** Für jeden Wert $x \in \mathbb{R}$ mißt $(x - \mu)^2$ den quadratischen Abstand zum Mittelwert $\mu$; das Minuszeichen davor bewirkt, daß die Dichte bei $x = \mu$ ihr Maximum erreicht und nach links und rechts symmetrisch glockenförmig abfällt. Die Standardabweichung $\sigma > 0$ im Nenner $2\sigma^2$ steuert die Breite der Glocke, und der Vorfaktor $\frac{1}{\sigma\sqrt{2\pi}}$ normiert die Gesamtfläche unter der Kurve exakt auf $1$ (100 %).

**Warum genau diese Form?** Nach dem *Zentralen Grenzwertsatz* nähert sich die Summe vieler kleiner, unabhängiger Zufallseinflüsse (Meßfehler, biologische Merkmale) automatisch genau dieser Kurve an. Im Machine Learning ist die Annahme normalverteilter Residuen mathematisch äquivalent zum Minimieren des MSE (Woche 4).

#### Poisson-Verteilung $\text{Poisson}(\lambda)$ (diskrete Zählwerte $k \in \{0, 1, 2, \dots\}$)

$$
P(X = k) = \frac{\lambda^k \, e^{-\lambda}}{k!}, \qquad \mathbb{E}[X] = \lambda, \qquad \text{Var}(X) = \lambda
$$

**Wie die Formel rechnet:** Der Parameter $\lambda > 0$ ist die mittlere Ereigniszahl in einem festen Zeit- oder Raumintervall (z. B. Hotline-Anrufe pro Minute). Für wachsendes $k$ steigt der Zähler $\lambda^k$, doch die Fakultät $k! = 1 \cdot 2 \cdots k$ im Nenner wächst schneller als jede Potenz und drückt extrem hohe Zählwerte rasch gegen Null; der Faktor $e^{-\lambda}$ normiert die Summe aller Wahrscheinlichkeiten über $k = 0, 1, 2, \dots$ exakt auf $1$.

**Warum genau diese Form?** Sie entsteht als exakter Grenzfall vieler seltener, voneinander unabhängiger Einzelereignisse bei konstanter Durchschnittsrate $\lambda$. Charakteristisch ist, daß Erwartungswert und Varianz identisch sind ($\lambda$).

#### Exponentialverteilung $\text{Exp}(\lambda)$ (stetige Wartezeiten $x \ge 0$)

$$
f(x) = \lambda \, e^{-\lambda x}, \qquad \mathbb{E}[X] = \frac{1}{\lambda}, \qquad \text{Var}(X) = \frac{1}{\lambda^2}
$$

**Wie die Formel rechnet:** Die Dichte startet bei Wartezeit $x = 0$ maximal beim Wert $\lambda > 0$ und fällt mit $e^{-\lambda x}$ monoton ab. Verdoppelt sich die Ereignisrate $\lambda$, halbiert sich die mittlere Wartezeit $\mathbb{E}[X] = 1/\lambda$.

**Warum genau diese Form?** Sie ist das stetige Gegenstück zur Poisson-Verteilung für die **Wartezeit bis zum nächsten Ereignis**. Durch die Exponentialfunktion ist sie *gedächtnislos*: Wie lange man bereits gewartet hat, verändert die Wahrscheinlichkeitsverteilung der verbleibenden Wartezeit nicht.

#### Hypothesentest und $p$-Wert

$$
p = P\bigl(|T| \ge |t_{\text{beob}}| \;\big|\; H_0\bigr)
$$

**Wie die Formel rechnet:** Unter der **Nullhypothese $H_0$** („Es besteht kein wahrer Effekt, z. B. $\rho = 0$“) berechnet man eine Prüfgröße $t_{\text{beob}}$ aus der Stichprobe und fragt nach der Wahrscheinlichkeit, daß eine Zufallsvariable $T$ unter $H_0$ einen mindestens so extremen Wert erzeugt wie unsere Beobachtung.

**Warum genau diese Form?** Der $p$-Wert quantifiziert, wie ungewöhnlich die Daten unter der Zufallsannahme $H_0$ wären, und schützt vor vorschnellen Schlüssen auf winzigen Stichproben. Zwei Grenzen sind dabei zentral [@spiegelhalter2019art]: Erstens gilt **nicht** $p = P(H_0 \mid \text{Daten})$ (die umgekehrte bedingte Wahrscheinlichkeit verlangt den Satz von Bayes aus Woche 6); zweitens wird bei sehr großem $n$ (z. B. 90.000 Songs in [Vorlesung 02](/02-grundlagen-data-science/)) selbst ein praktisch winziger Effekt hochsignifikant ($p < 0{,}001$). Prüfen Sie deshalb immer statistische Signifikanz **und** praktische Effektstärke.
:::

---

## Woche 3: Vektoren, Normen, Distanzen & Skalierung

In [Vorlesung 03](/03-unueberwachtes-lernen/) wird jede Beobachtung (Kunde, Song, Dokument) als **Vektor** $x = (x_1, \dots, x_p)^\top \in \mathbb{R}^p$ im $p$-dimensionalen Merkmalsraum dargestellt. Alle $n$ Beobachtungen bilden zeilenweise die **Datenmatrix** $X \in \mathbb{R}^{n \times p}$.

### Standardisierung (z-Score)

$$
z_{i,j} = \frac{x_{i,j} - \bar{x}_j}{s_j}
$$

**Wie die Formel rechnet:** Für jede Spalte $j$ ziehen wir zuerst den Spaltenmittelwert $\bar{x}_j$ ab (*Zentrierung* auf Mittelwert $0$) und teilen anschließend durch die Spalten-Standardabweichung $s_j$ (*Skalierung* auf Streuung $1$, vorausgesetzt $s_j > 0$). Ein Wert $z_{i,j} = +2{,}0$ bedeutet anschaulich: „Diese Beobachtung liegt exakt zwei Standardabweichungen über dem Durchschnitt.“

**Warum genau diese Form?** Distanzbasierte Algorithmen (K-Means, k-Nächste-Nachbarn, Hauptkomponentenanalyse) sowie regularisierte Modelle und neuronale Netze vergleichen Zahlenwerte direkt miteinander. Mißt Spalte 1 das Jahreseinkommen in Euro (Spanne 20.000 bis 120.000) und Spalte 2 das Alter in Jahren (20 bis 70), dominiert das Einkommen jede Abstandsrechnung zu über 99,9 % und macht das Alter unsichtbar. Durch den z-Score wiegen beide Merkmale gleich stark. Im überwachten Lernen werden $\bar{x}_j$ und $s_j$ strikt **nur auf den Trainingsdaten** geschätzt, damit keine Information aus dem Testset einfließt (*Data Leakage*).

### $L_1$- und $L_2$-Norm eines Vektors

$$
\|x\|_1 = \sum_{j=1}^{p} |x_j| \quad \text{(Manhattan-Länge)}, \qquad \|x\|_2 = \sqrt{\sum_{j=1}^{p} x_j^2} \quad \text{(euklidische Länge)}
$$

**Wie die Formeln rechnen:** Beide Normen ordnen einem Vektor $x \in \mathbb{R}^p$ eine nicht-negative Länge vom Ursprung aus zu. Die **$L_1$-Norm** summiert die Beträge aller Koordinaten; die **$L_2$-Norm** quadriert jede Koordinate, summiert sie und zieht die Wurzel.

**Warum genau diese Form?** Geometrisch mißt die $L_1$-Norm die Wegstrecke entlang eines rechtwinkligen Straßenrasters (wie ein Taxi in Manhattan), während die $L_2$-Norm den Satz des Pythagoras auf $p$ Dimensionen verallgemeinert und die direkte Luftlinie mißt. Derselbe Unterschied prägt in Woche 4 die Regularisierung: Weil $L_2$ große Einzelkomponenten quadratisch bestraft, dämpft es Ausreißer-Gewichte besonders stark; weil $L_1$ linear bis zur Null hinabzieht, setzt es unwichtige Gewichte exakt auf $0$.

### Euklidische Distanz

$$
d_2(x, y) = \|x - y\|_2 = \sqrt{\sum_{j=1}^{p} (x_j - y_j)^2}
$$

**Wie die Formel rechnet:** Wir bilden für jede Dimension $j$ die Differenz $(x_j - y_j)$ zwischen zwei Datenpunkten $x$ und $y$ und berechnen die $L_2$-Norm dieses Differenzvektors.

**Warum genau diese Form?** K-Means minimiert die Summe der quadrierten euklidischen Abstände zu den Clusterzentren (*Centroiden*). Genau für diese Abstandsmetrik ist der optimale Schwerpunkt eines Clusters mathematisch exakt das arithmetische Mittel seiner Punkte, so daß der Lloyd-Algorithmus schnell und garantiert monoton abwärts konvergiert.

### Skalarprodukt und Kosinus-Ähnlichkeit

$$
x^\top y = \sum_{j=1}^{p} x_j y_j, \qquad \cos(\varphi) = \frac{x^\top y}{\|x\|_2 \, \|y\|_2} \in [-1, +1]
$$

**Wie die Formeln rechnen:** Das **Skalarprodukt** $x^\top y$ multipliziert gleichliegende Koordinaten zweier Vektoren und summiert sie auf: Zeigen beide in eine ähnliche Richtung, entsteht ein großer positiver Wert; stehen sie senkrecht aufeinander, ergibt sich $0$; zeigen sie entgegengesetzt, ein negativer Wert. Die **Kosinus-Ähnlichkeit** teilt dieses Skalarprodukt durch das Produkt beider Längen (für $\|x\|_2, \|y\|_2 > 0$) und liefert exakt den Kosinus des eingeschlossenen Winkels $\varphi$ (in [Vorlesung 03](/03-unueberwachtes-lernen/) auch als $\theta$ notiert; hier verwenden wir $\varphi$, damit $\theta$ kursweit eindeutig für Modellgewichte reserviert bleibt).

**Warum genau diese Form?** Bei Text-Embeddings und Retrieval-Augmented Generation (RAG, [Vorlesung 11](/11-generative-ai-praxis/)) erzeugt ein langer Artikel über dasselbe Thema wie ein kurzer Absatz oft größere Vektor-Einträge und damit einen großen euklidischen Abstand. Weil die Division durch $\|x\|_2 \|y\|_2$ beide Vektoren auf Länge $1$ normiert, zählt ausschließlich die **thematische Richtung** (der Winkel $\varphi$), unabhängig von der Dokumentlänge. *(Hinweis: In [Vorlesung 03](/03-unueberwachtes-lernen/) und [11](/11-generative-ai-praxis/) steht für diesen Winkel traditionell $\theta$; hier nutzen wir $\varphi$, damit $\theta$ im Werkzeugkasten eindeutig für Modellgewichte reserviert bleibt.)*

### Silhouetten-Koeffizient $s(i)$

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \in [-1, +1]
$$

**Wie die Formel rechnet:** Für jeden Datenpunkt $i$ berechnet man zwei mittlere Abstände (Rousseeuw [@rousseeuw1987silhouettes]): die **Innendistanz $a(i)$** als mittleren Abstand zu allen anderen Punkten im eigenen Cluster sowie die **Nachbardistanz $b(i)$** als kleinsten mittleren Abstand zu den Punkten eines fremden Clusters. Anschließend teilt man die Differenz $b(i) - a(i)$ durch das größere der beiden Maße $\max\{a(i), b(i)\}$.

**Warum genau diese Form?** Die Summe quadrierter Abstände (SSE) sinkt mechanisch mit jedem zusätzlichen Cluster $k$ und belohnt übermäßiges Zersplittern. Der Silhouetten-Koeffizient vergleicht hingegen **innere Kompaktheit** ($a(i)$ klein) direkt gegen **äußere Trennung** ($b(i)$ groß) und normiert skalenfrei in das Intervall $[-1, +1]$: Werte nahe $+1$ zeigen sauber getrennte Cluster an, Werte nahe $0$ liegen auf der Grenze, und negative Werte verraten wahrscheinlich falsch zugeordnete Punkte. *(Grenze: Bevorzugt kompakte, kugelförmige Cluster wie bei K-Means gegenüber gebogenen Formen wie bei DBSCAN.)*

:::vertiefung{title="Kovarianzmatrix und Hauptkomponentenanalyse (PCA)"}
Die spaltenweise zentrierte Datenmatrix $\tilde{X} \in \mathbb{R}^{n \times p}$ besitzt die empirische **Kovarianzmatrix**:

$$
\Sigma = \frac{1}{n - 1} \tilde{X}^\top \tilde{X} \in \mathbb{R}^{p \times p}
$$

**Wie die Formel rechnet:** Jeder Eintrag $\Sigma_{j,l}$ mißt die gemeinsame Streuung der Merkmale $j$ und $l$; auf der Hauptdiagonalen stehen die Einzelvarianzen. Projiziert man alle Daten auf einen normierten Richtungsvektor $w_k$ ($\|w_k\|_2 = 1$), beträgt die dort verbleibende Varianz exakt $w_k^\top \Sigma w_k$.

**Warum genau diese Form?** Die **Hauptkomponentenanalyse (PCA)** (Pearson [@pearson1901pca]) will die $p$ ursprünglichen Achsen so drehen, daß bereits wenige neue Achsen möglichst viel Information (Streuung) der Punktwolke bewahren. Maximiert man $w_k^\top \Sigma w_k$ unter paarweiser Rechtwinkligkeit der Achsen, ergeben sich als exakte Lösung die **Eigenvektoren** von $\Sigma$, geordnet nach absteigenden **Eigenwerten** $\lambda_1 \ge \lambda_2 \ge \dots \ge 0$; der Anteil erklärter Gesamtvarianz der $k$-ten Achse beträgt $\lambda_k / \sum_j \lambda_j$. Eine ausführliche Herleitung bietet *Mathematics for Machine Learning* [@deisenroth2020mml].
:::

---

## Woche 4: Fehlermaße, $R^2$, Matrizen, Gradienten & Regularisierung

In [Vorlesung 04](/04-ueberwachtes-lernen-regression/) sagt ein lineares Modell für einen einzelnen Datenpunkt $\hat{y} = w^\top x + b$ bzw. für alle $n$ Zeilen gleichzeitig als Matrix-Vektor-Produkt $\hat{y} = Xw + b\mathbf{1}$ vorher. Dabei enthält $w \in \mathbb{R}^p$ die Merkmalsgewichte und $b \in \mathbb{R}$ den Achsenabschnitt (*Bias*).

### Fehlermaße (MAE, MSE, RMSE) und Bestimmtheitsmaß ($R^2$, $R^2_{\text{adj}}$)

Für wahre Werte $y_i$, Vorhersagen $\hat{y}_i$ und Residuen $e_i = y_i - \hat{y}_i$ gelten:

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|, \qquad \text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}
$$

$$
R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}_{\text{Modell}}}{\text{MSE}_{\text{Baseline}}}, \qquad R^2_{\text{adj}} = 1 - (1 - R^2) \cdot \frac{n - 1}{n - p - 1}
$$

**Wie die Formeln rechnen:**

- Der **Mean Absolute Error (MAE)** mittelt die absoluten Abstände und beantwortet direkt: „Um wie viele Euro oder Stück liegt das Modell im Schnitt daneben?“
- Der **Mean Squared Error (MSE)** quadriert jeden Einzelfehler und mittelt ihn; der **Root Mean Squared Error (RMSE)** zieht daraus die Wurzel, um zur Originaleinheit zurückzukehren.
- Das **Bestimmtheitsmaß $R^2$** teilt die quadrierte Fehlersumme unseres Modells durch die quadrierte Fehlersumme der einfachsten Durchschnitts-Baseline ($\hat{y}_i = \bar{y}$) und zieht diesen Quotienten von $1$ ab. Das korrigierte $R^2_{\text{adj}}$ (für $n > p + 1$) multipliziert den Restfehler $(1 - R^2)$ zusätzlich mit $\frac{n - 1}{n - p - 1}$.

**Warum genau diese Form?**

1. **MAE vs. MSE/RMSE:** Ein Fehler von 100 zählt im MAE zehnmal so viel wie ein Fehler von 10, im MSE hingegen **hundertmal** so viel ($100^2 = 10.000$ vs. $10^2 = 100$). Deshalb bleibt MAE robust gegenüber Ausreißern, während MSE/RMSE große Fehlprognosen hart abstrafen und zugleich überall glatt differenzierbar sind (ideal als Verlustfunktion im Training).
2. **Dimensionsloses $R^2$:** Ein RMSE von 500 kann bei Hauspreisen hervorragend und bei Tagesumsätzen katastrophal sein. Durch die Normierung auf die Durchschnitts-Baseline wird die Güte skalenfrei vergleichbar: $R^2 = 1{,}00$ bedeutet perfekte Treffer, $R^2 = 0{,}00$ heißt nicht besser als konstantes Raten von $\bar{y}$, und auf Testdaten warnt $R^2 < 0$ vor einem Modell, das schlechter ist als der einfache Durchschnitt.
3. **Freiheitsgrad-Strafe in $R^2_{\text{adj}}$:** Auf Trainingsdaten kann das gewöhnliche $R^2$ beim Hinzufügen beliebiger Zufallsspalten niemals sinken. Der Faktor $\frac{n - 1}{n - p - 1}$ wächst mit jeder neuen Spalte $p$ und senkt $R^2_{\text{adj}}$, sobald ein zusätzliches Merkmal keinen echten Erklärungsgewinn bringt.

### Partielle Ableitung und Gradient

Um Gewichte automatisch zu verbessern, mißt eine **Verlustfunktion** $\mathcal{L}(w, b)$ den Gesamtfehler (etwa $\mathcal{L}_{\text{MSE}}$). Die partielle Ableitung $\frac{\partial \mathcal{L}}{\partial w_j}$ mißt die Steigung entlang genau eines Gewichts $w_j$, während alle übrigen Gewichte festgehalten werden. Der **Gradient** sammelt alle $p$ partiellen Ableitungen in einem Vektor:

$$
\nabla_w \mathcal{L}(w, b) = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial w_1} \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial w_p} \end{pmatrix}
$$

**Wie die Formel rechnet:** Jede Komponente $j$ gibt an, wie stark und in welches Vorzeichen der Gesamtfehler reagiert, wenn wir genau Gewicht $w_j$ winzig erhöhen. Zusammengenommen bilden die $p$ Einträge einen Richtungsvektor im $p$-dimensionalen Parameterraum.

**Warum genau diese Form?** Bei Millionen Parametern ist blindes Ausprobieren chancenlos. Der Gradient liefert in einem einzigen lokalen Rechendurchgang exakt zwei Informationen: Seine **Richtung** zeigt zum **steilsten Anstieg** der Fehlerlandschaft, und seine **Länge** mißt die aktuelle Steilheit des Hangs.

### Gradient Descent (Gradientenabstieg)

$$
w_{\text{neu}} = w_{\text{alt}} - \eta \, \nabla_w \mathcal{L}(w_{\text{alt}}, b_{\text{alt}})
$$

**Wie die Formel rechnet:** Wir starten beim bisherigen Gewichtsvektor $w_{\text{alt}}$ und ziehen das $\eta$-fache des Gradienten ab (Cauchy [@cauchy1847gradient]; analog für den Bias: $b_{\text{neu}} = b_{\text{alt}} - \eta \frac{\partial \mathcal{L}}{\partial b}$).

**Warum genau diese Form?** Weil $\nabla_w \mathcal{L}$ stets **bergauf** zeigt, wir den Fehler aber **minimieren** wollen, dreht das Minuszeichen den Schritt gezielt ins Tal um. Die Lernrate $\eta > 0$ regelt die Schrittweite: Am steilen Hang macht der Algorithmus große Fortschritte, nahe am Talboden schrumpft der Gradient gegen Null und die Bewegung kommt sanft zur Ruhe. Ein zu kleines $\eta$ bremst die Konvergenz, ein zu großes $\eta$ überschießt das Minimum und läßt den Verlust explodieren.

### Regularisierung: Ridge ($L_2$) vs. Lasso ($L_1$)

$$
\mathcal{L}_{\text{Ridge}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_2^2, \qquad \mathcal{L}_{\text{Lasso}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_1
$$

**Wie die Formeln rechnen:** Zur Fehlerfunktion $\mathcal{L}_{\text{MSE}}$ addieren wir eine Strafe auf die Größe der Merkmalsgewichte $w$ (Ridge nach Hoerl & Kennard [@hoerl1970ridge], Lasso nach Tibshirani [@tibshirani1996lasso]). Der Hyperparameter $\alpha \ge 0$ steuert die Bremsstärke ($\alpha = 0$ entspricht unregularisierter Regression).

**Warum genau diese Form?**

- Beim *Overfitting* schaukeln sich Gewichte oft zu extremen gegenläufigen Werten auf, um zufälliges Rauschen zu treffen. Die Strafe erzwingt kleine, stabile Gewichte. Der Bias $b$ wird bewußt **nicht** bestraft, weil er nur das Gesamtniveau verschiebt und keine Überanpassung erzeugt.
- Bei **Ridge** ($\sum w_j^2$) schrumpft die Ableitung $2\alpha w_j$ nahe bei $0$ immer weiter ab: Sehr große Gewichte werden stark gedämpft, kleine Gewichte jedoch kaum noch auf exakt $0$ gedrückt.
- Bei **Lasso** ($\sum |w_j|$) bleibt die Zugkraft Richtung Null konstant ($\pm \alpha$), egal wie klein ein Gewicht schon ist (geometrisch: eine Raute mit scharfen Ecken auf den Koordinatenachsen). Unwichtige Merkmale landen dadurch exakt auf $w_j = 0$ (*Sparsity*, automatische Merkmalsauswahl).

:::vertiefung{title="Matrixmultiplikation & Normalengleichung auf einen Blick (VL 04, 07 & 10)"}
#### Matrixmultiplikation

Das Produkt zweier Matrizen $A \in \mathbb{R}^{m \times k}$ und $B \in \mathbb{R}^{k \times n}$ ist genau dann definiert, wenn die **innere Dimension $k$ übereinstimmt**; das Ergebnis $C = AB$ hat die Form $(m \times n)$:

$$
C_{i, j} = \sum_{r=1}^{k} A_{i, r} \, B_{r, j}
$$

**Wie die Formel rechnet:** Jeder Eintrag $C_{i,j}$ ist das Skalarprodukt aus der $i$-ten Zeile von $A$ und der $j$-ten Spalte von $B$.

**Warum genau diese Form?** Moderne Grafikkarten (GPUs) berechnen Millionen solcher Skalarprodukte hochgradig parallel. Mit der einzigen Dimensionsregel $(m \times k) \cdot (k \times n) \to (m \times n)$ lassen sich lineare Schichten (`X @ W.T + b`) und Transformer-Attention (`Q @ K.T`) formfehlerfrei verfolgen.

#### Geschlossene Normalengleichung (OLS & Ridge)

Für die lineare Regression mit erweiterter Designmatrix $X$ (erste Spalte aus Einsen für den Bias) ergibt das Nullsetzen des Gradienten $\nabla_w \mathcal{L} = 0$ (links ohne Strafe, rechts für Ridge aus [Vorlesung 04](/04-ueberwachtes-lernen-regression/)):

$$
\hat{w}_{\text{OLS}} = (X^\top X)^{-1} X^\top y, \qquad \hat{w}_{\text{Ridge}} = \bigl(X^\top X + n\alpha \tilde{I}\bigr)^{-1} X^\top y, \quad \tilde{I} = \mathrm{diag}(0, 1, \dots, 1)
$$

**Wie die Formeln rechnen:** $X^\top X$ bündelt alle paarweisen Merkmals-Skalarprodukte und $X^\top y$ deren Zusammenhang zur Zielgröße $y$. Der Faktor $n\alpha$ entsteht exakt aus dem Vorfaktor $\frac{1}{n}$ im MSE ($\mathcal{L}_{\text{MSE}} = \frac{1}{n}\|y - Xw\|_2^2$), und die erste $0$ auf der Diagonalen von $\tilde{I}$ läßt den Bias unbestraft.

**Warum genau diese Form?** Sie liefert das globale Optimum in einem Schritt ohne Lernrate. Bei stark korrelierten Spalten (*Multikollinearität*) wird $X^\top X$ jedoch beinahe singulär und $\hat{w}_{\text{OLS}}$ explodiert; das Addieren von $n\alpha\tilde{I}$ macht die Matrix wieder sicher invertierbar. Da das Bilden und Invertieren von $X^\top X$ jedoch Rechenaufwand $\mathcal{O}(np^2 + p^3)$ verursacht, wechseln wir bei sehr vielen Merkmalen auf Gradient Descent ($\mathcal{O}(np)$ je Epoche).
:::

---

## Woche 5: Sigmoid, Log-Loss, Logarithmen, Gini & Entropie

In [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) sagen wir keine beliebigen Zahlen mehr voraus, sondern Klassenwahrscheinlichkeiten $\hat{p} \in (0, 1)$ und diskrete Kategorien.

### Sigmoid-Funktion und Log-Odds (Logistische Regression)

$$
\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = w^\top x + b = \ln\!\left(\frac{\hat{p}}{1 - \hat{p}}\right) \quad \text{(Log-Odds)}
$$

**Wie die Formeln rechnen:** Ein linearer Score (*Logit*) $z = w^\top x + b \in (-\infty, +\infty)$ wird in die Sigmoid-Funktion eingesetzt (Cox [@cox1958logistic]):

- Für stark positives $z \to +\infty$ geht $e^{-z} \to 0$, also $\sigma(z) \to \frac{1}{1 + 0} = 1$.
- Für $z = 0$ gilt $e^0 = 1$, also exakt $\sigma(0) = \frac{1}{1 + 1} = 0{,}50$ (die 50/50-Grenze).
- Für stark negatives $z \to -\infty$ wächst $e^{-z} \to +\infty$, also $\sigma(z) \to 0$.

**Warum genau diese Form?** Eine normale Regressionsgerade $\hat{y} = w^\top x + b$ liefert für extreme Eingaben ungültige Wahrscheinlichkeiten wie $-0{,}4$ oder $+1{,}8$. Die glatte S-Kurve preßt jeden reellen Wert streng monoton und differenzierbar in das offene Intervall $(0, 1)$. Die Umkehrformel $z = \ln(\frac{\hat{p}}{1-\hat{p}})$ macht die Gewichte zugleich direkt interpretierbar: Jedes Gewicht $w_j$ verschiebt die logarithmierten Chancen (*Odds* = Trefferwahrscheinlichkeit geteilt durch Gegenwahrscheinlichkeit) additiv.

### Binäre Kreuzentropie (Log-Loss)

$$
\mathcal{L}_{\text{BCE}}(y, \hat{p}) = \mathcal{L}_{\text{Log}}(y, \hat{p}) = -\Bigl[y \ln(\hat{p}) + (1 - y)\ln(1 - \hat{p})\Bigr]
$$

**Wie die Formel rechnet:** Weil das wahre Label $y$ nur $1$ oder $0$ ist, wirkt die Gleichung wie ein **binärer Schalter**:

- Ist der Fall positiv ($y = 1$), entfällt $(1-y)\ln(1-\hat{p})$ komplett und es bleibt $-\ln(\hat{p})$. Sagt das Modell sicher $\hat{p} = 0{,}99$, beträgt der Verlust fast Null ($-\ln(0{,}99) \approx 0{,}01$); behauptet es fälschlich $\hat{p} = 0{,}01$, schnellt die Strafe auf $-\ln(0{,}01) \approx 4{,}61$ hoch (für $\hat{p} \to 0$ gegen $+\infty$).
- Ist der Fall negativ ($y = 0$), greift spiegelbildlich nur $-\ln(1 - \hat{p})$ und bestraft zuversichtliche Fehlalarme.

**Warum genau diese Form?** Erstens erzeugt MSE auf der S-Kurve $\sigma(z)$ eine nicht-konvexe Fehlerlandschaft mit flachen Plateaus, auf denen Gradient Descent steckenbleibt; mit Log-Loss bleibt $\mathcal{L}(w, b)$ bei der logistischen Regression hingegen eine **glatte, konvexe Schüssel** mit eindeutigem globalem Optimum. Zweitens straft der Logarithmus zuversichtliche Fehlurteile (99 % sicher, aber falsch) massiv härter ab als unentschlossene 50/50-Schätzungen und erzwingt gut kalibrierte Wahrscheinlichkeiten.

### Kurze Logarithmus-Merkhilfe (für Log-Loss & Entropie)

$$
\ln(a \cdot b) = \ln(a) + \ln(b), \qquad \ln\!\left(\frac{a}{b}\right) = \ln(a) - \ln(b), \qquad \log_2(x) = \frac{\ln(x)}{\ln(2)}, \qquad \ln(1) = 0
$$

**Wie die Formeln rechnen:** Der Logarithmus macht aus Multiplikationen Additionen und aus Divisionen Subtraktionen. Der konstante Faktor $\ln(2) \approx 0{,}693$ rechnet zwischen natürlichem Logarithmus $\ln$ (*Nat*) und Zweierlogarithmus $\log_2$ (*Bit*) um, und für den sicheren Fall $p = 1$ gilt $\ln(1) = 0$.

**Warum genau diese Form?** Die Gesamtwahrscheinlichkeit vieler unabhängiger Beobachtungen ist ein Produkt $p_1 \cdot p_2 \cdots p_n$. Multipliziert man schon 1.100 Wahrscheinlichkeiten wie $0{,}5$, entsteht selbst in 64-Bit-Gleitkomma-Arithmetik ein numerischer Unterlauf ($0{,}5^{1100} \approx 10^{-331} \to 0{,}0$). Der Logarithmus verwandelt das fragile Produkt in eine numerisch stabile **Summe**, ohne wegen seiner strengen Monotonie die Lage des Optimums zu verändern.

### Unreinheitsmaße für Entscheidungsbäume (Gini & Entropie)

Für einen Baumknoten (*Classification and Regression Trees*, CART [@breiman1984cart]) mit Klassenanteilen $p_1, \dots, p_K$ ($\sum_{k=1}^{K} p_k = 1$) definieren wir **Gini-Unreinheit** und **Shannon-Entropie** [@shannon1948entropy] (mit der Konvention $0 \log_2 0 = 0$):

$$
G(p) = 1 - \sum_{k=1}^{K} p_k^2, \qquad H(p) = -\sum_{k=1}^{K} p_k \log_2(p_k)
$$

**Wie die Formeln rechnen:**

- Bei **Gini** gibt $\sum p_k^2$ die Wahrscheinlichkeit an, daß zwei zufällig (mit Zurücklegen) aus dem Knoten gezogene Punkte zur **selben** Klasse gehören; $1 - \sum p_k^2$ ist also direkt die **Fehlklassifikations-Chance** bei zufälliger Zuordnung gemäß der Knotenverteilung. Bei zwei Klassen gilt $G = 0$ bei völliger Reinheit (100 % / 0 %) und maximal $G = 0{,}50$ bei maximaler Durchmischung (50 % / 50 %).
- Bei der **Entropie** mißt $-\log_2(p_k)$ die Überraschung der Klasse $k$ in Bit; gewichtet gemittelt ergibt $H(p)$ die durchschnittliche Anzahl an Ja/Nein-Fragen, um die Klasse eines Punktes zu bestimmen ($0$ Bit bei Reinheit, maximal $1$ Bit bei 50 % / 50 %).

**Warum genau diese Form?** Würde man Splits allein nach Mehrheits-Trefferquote (*Accuracy*) bewerten, blieben wertvolle Zwischen-Splits unsichtbar (wenn beide Kindknoten zunächst dieselbe Mehrheitsklasse behalten, einer aber deutlich reiner wird). Weil Gini und Entropie streng gekrümmte (konkave) Kurven bilden, belohnen sie **jeden** Schritt Richtung reinerer Teilmengen. In der Praxis liefern beide fast identische Bäume; Gini rechnet etwas schneller, weil kein Logarithmus anfällt.

---

## Woche 6: Bedingte Wahrscheinlichkeit, Satz von Bayes & Kostenschwelle $\tau^*$

In [Vorlesung 06](/06-modell-evaluation/) klären wir, warum selbst ein präziser Test bei seltenen Ereignissen überraschend viele Fehlalarme liefert und wie asymmetrische Geschäftskosten den optimalen Schwellenwert bestimmen.

### Bedingte Wahrscheinlichkeit

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)} \qquad \bigl(P(B) > 0\bigr)
$$

**Wie die Formel rechnet:** Statt alle denkbaren Fälle zu betrachten, schränken wir den Raum auf genau jene Teilmenge ein, in der $B$ bereits eingetreten ist (Division durch $P(B)$), und messen darin den Anteil, bei dem zusätzlich $A$ gilt ($P(A \cap B)$).

**Warum genau diese Form?** Sie normiert die eingeschränkte Teilmenge $B$ wieder auf 100 % und erzwingt die entscheidende Unterscheidung der Bedingungsrichtung: Im Allgemeinen gilt $P(A \mid B) \neq P(B \mid A)$! Die Chance für einen positiven Test bei Krankheit $P(+ \mid K)$ ist etwas völlig anderes als die Chance, bei positivem Test tatsächlich krank zu sein $P(K \mid +)$.

### Satz von Bayes

$$
P(K \mid +) = \frac{P(+ \mid K) \cdot P(K)}{P(+ \mid K)\cdot P(K) + P(+ \mid \neg K)\cdot \bigl(1 - P(K)\bigr)}
$$

**Wie die Formel rechnet:** Sie dreht die bedingte Wahrscheinlichkeit sauber um (Bayes [@bayes1763essay]):

- Im **Zähler** steht der Anteil aller Personen, die sowohl krank ($P(K)$, *Prior / Prävalenz*) als auch positiv getestet (*Sensitivität* $P(+ \mid K)$) sind (*Richtig-Positive*).
- Im **Nenner** steht die Gesamtwahrscheinlichkeit $P(+)$ für überhaupt einen positiven Test: echte Treffer plus Fehlalarme (*Falsch-Positiv-Rate* $P(+ \mid \neg K)$ mal Anteil der Gesunden $1 - P(K)$).

**Warum genau diese Form?** Erst die Gewichtung mit der Basisrate $P(K)$ verhindert die **Prävalenz-Falle (*Base-Rate Fallacy*)**. Bei einem Test mit 99 % Sensitivität und 5 % Falsch-Positiv-Rate auf einer seltenen Krankheit mit 1 % Prävalenz ($P(K) = 0{,}01$) sind 99 % aller Getesteten gesund ($1 - P(K) = 0{,}99$). Die 5 % Fehlalarme treffen diese riesige Mehrheit ($0{,}05 \cdot 0{,}99 = 0{,}0495$) und erzeugen fünfmal so viele Fehlalarme wie echte Treffer ($0{,}99 \cdot 0{,}01 = 0{,}0099$). Der positive Vorhersagewert (*Precision*) $P(K \mid +)$ sinkt daher auf $0{,}0099 / 0{,}0594 = 16{,}7\text{ \%}$.

### Optimale Entscheidungsschwelle $\tau^*$ unter asymmetrischen Fehlerkosten

$$
\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}
$$

**Wie die Formel rechnet:** Wir teilen die Kosten eines Fehlalarms ($C_{\text{FP}}$) durch die Summe aus Fehlalarmkosten und den Kosten eines übersehenen positiven Falls ($C_{\text{FN}}$). Für eine gut kalibrierte Modellwahrscheinlichkeit $\hat{p} = P(Y = 1 \mid x)$ lösen wir genau ab $\hat{p} \ge \tau^*$ Alarm aus.

**Warum genau diese Form?** Sie folgt direkt aus dem **Kosten-Gleichgewicht** beider Handlungsoptionen:

- **Alarm auslösen ($\hat{y} = 1$):** Mit Wahrscheinlichkeit $1 - \hat{p}$ war der Fall negativ; die erwarteten Fehlalarmkosten betragen $(1 - \hat{p}) \cdot C_{\text{FP}}$.
- **Keinen Alarm auslösen ($\hat{y} = 0$):** Mit Wahrscheinlichkeit $\hat{p}$ übersehen Sie einen echten positiven Fall; die erwarteten Kosten betragen $\hat{p} \cdot C_{\text{FN}}$.

Ein Alarm ist genau dann günstiger als Wegsehen, wenn $(1 - \hat{p}) \cdot C_{\text{FP}} \le \hat{p} \cdot C_{\text{FN}}$ gilt; nach $\hat{p}$ aufgelöst entsteht exakt $\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$. Der Standardwert $\tau = 0{,}50$ ist nur im symmetrischen Sonderfall $C_{\text{FP}} = C_{\text{FN}}$ optimal. Im Kursbeispiel `examples/tabular_autoresearch/` wiegt ein übersehener Kreditausfall fünfmal schwerer als eine fälschliche Prüfung ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$), woraus sofort $\tau^* = \frac{1}{1 + 5} = \frac{1}{6} \approx 0{,}1667$ folgt.

---

## Woche 7: Kettenregel, Backpropagation & Softmax

### Kettenregel und Backpropagation

Hängt eine Ausgangsgröße $y = f(g(x))$ über eine Zwischenstufe $u = g(x)$ von einer Eingangsgröße $x$ ab, notierte bereits **Gottfried Wilhelm Leibniz (1676)** die **Kettenregel** [@leibniz1676chainrule]:

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx} \qquad \text{bzw. in Funktionsschreibweise} \qquad \bigl(f(g(x))\bigr)' = f'(g(x)) \cdot g'(x)
$$

**Wie die Formel rechnet:** Ändert eine kleine Bewegung von $x$ die Zwischenstufe $u$ um den Faktor $\frac{du}{dx}$ und verstärkt die äußere Funktion diese Änderung nochmals um den Faktor $\frac{dy}{du}$, dann ist die Gesamtempfindlichkeit exakt das **Produkt** beider Faktoren (wie bei gekoppelten Zahnrädern einer Gangschaltung).

**Warum genau diese Form?** Ein neuronales Netz ist eine tiefe Verkettung vieler solcher Stufen. **Backpropagation** (Linnainmaa, Masterarbeit 1970, publiziert [@linnainmaa1976autodiff]; Werbos [@werbos1974backprop]; Rumelhart et al. [@rumelhart1986backprop]) wendet diese Multiplikation systematisch **von hinten nach vorne** an und speichert Zwischenableitungen wiederverwendbar ab. So berechnet ein einziger Rückwärtsdurchlauf Millionen Gewichtsgradienten gleichzeitig, statt das Netz für jedes Gewicht getrennt auszuwerten.

### Elementare Ableitungen und das Problem der *Vanishing Gradients*

$$
\text{Linear } (z = wx + b)\text{: } \frac{\partial z}{\partial w} = x,\; \frac{\partial z}{\partial b} = 1,\; \frac{\partial z}{\partial x} = w
$$

$$
\text{ReLU } \bigl(a = \max(0, z)\bigr)\text{: } \frac{da}{dz} = \begin{cases} 1 & \text{für } z > 0 \\ 0 & \text{für } z < 0 \end{cases}, \qquad \text{Sigmoid } \bigl(a = \sigma(z)\bigr)\text{: } \frac{da}{dz} = \sigma(z)\bigl(1 - \sigma(z)\bigr) \in (0,\, 0{,}25]
$$

**Wie die Formeln rechnen:** In einer linearen Schicht ist der Gradient für Gewicht $w$ direkt proportional zu seinem Eingang $x$, für den Bias $b$ gleich $1$ und für die Weitergabe an die vorherige Schicht gleich $w$. Bei ReLU fließt der Gradient für positive Werte ($z > 0$) mit Faktor $1$ ungedämpft durch und wird für negative Werte ($z < 0$) gesperrt (bei $z = 0$ setzen Frameworks den Subgradienten $0$). Bei Sigmoid erreicht $\sigma(z)(1 - \sigma(z))$ sein Maximum von $0{,}25$ genau bei $z = 0$ und fällt in den Sättigungsbereichen gegen Null ab.

**Warum genau diese Form?** Weil die Kettenregel die Ableitungen aller Schichten miteinander **multipliziert**, schrumpft das Gradientenprodukt bei Sigmoid über 20 Schichten auf höchstens $0{,}25^{20} \approx 10^{-12}$ (**Vanishing Gradients**): Frühe Schichten lernen nicht mehr. Genau deshalb hat **ReLU** (mit konstanter Steigung $1$ für $z > 0$) Sigmoid in den verdeckten Schichten tiefer Netze abgelöst.

### Softmax für $K$ Klassen (und Next-Token Prediction)

$$
\text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

**Wie die Formel rechnet:** Jeder Eintrag $z_k$ des rohen Ausgabescores (*Logit-Vektor* $z \in \mathbb{R}^K$) wird zuerst in die Exponentialfunktion $e^{z_k}$ eingesetzt und anschließend durch die Summe aller $K$ potenzierten Scores geteilt.

**Warum genau diese Form?** Rohscores $z_k$ können negativ sein; eine einfache Teilung $z_k / \sum z_j$ ergäbe negative „Wahrscheinlichkeiten“ oder eine Division durch Null. Die Exponentialfunktion $e^{z_k}$ macht jeden Eintrag garantiert strikt positiv ($> 0$), erhält die Rangfolge streng monoton, hebt den stärksten Kandidaten weich hervor (*Soft-Max*) und bleibt überall glatt differenzierbar. Die Division durch die Gesamtsumme garantiert exakt $\sum_{k=1}^K \text{Softmax}(z)_k = 1$.

---

## Woche 8: Diskrete 2D-Faltung und Ausgabegrößen im CNN

### Diskrete 2D-Faltung (`nn.Conv2d`)

Für ein Einkanal-Bild $I \in \mathbb{R}^{H_{\text{ein}} \times W_{\text{ein}}}$ (bei Padding $p > 0$ zuvor mit $p$ Nullzeilen/-spalten umrandet) und einen quadratischen Filterkern $K \in \mathbb{R}^{k \times k}$ berechnet eine `nn.Conv2d`-Schicht in einem **Convolutional Neural Network (CNN)** ([Vorlesung 08](/08-computer-vision-cnn/)) an jeder Zielposition $(r, c)$ das verschobene Skalarprodukt (in Deep-Learning-Bibliotheken ohne Spiegelung des Kerns, formal also die **2D-Kreuzkorrelation**):

$$
Z_{r, c} = b + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I_{\,r \cdot s + u,\, c \cdot s + v} \cdot K_{u, v}
$$

**Wie die Formel rechnet:** Der $k \times k$-Filterkern $K$ (lokale Indizes $u, v \in \{0, \dots, k-1\}$) wird mit Schrittweite (*Stride*) $s$ an die Bildposition $(r \cdot s,\, c \cdot s)$ gelegt, pixelweise mit dem dortigen Bildausschnitt multipliziert, aufsummiert und um den lernbaren Versatz (*Bias*) $b$ ergänzt. Stimmt das lokale Bildmuster mit dem Filter (z. B. einer Kante) überein, wird $Z_{r,c}$ groß.

**Warum genau diese Form?** Ein vollvernetztes MLP bräuchte für ein $224 \times 224$-Farbbild allein in der ersten Schicht über 150 Millionen Gewichte und müßte eine Kante oben links völlig neu lernen, wenn sie unten rechts erscheint. Weil derselbe kleine $3 \times 3$-Filter über das ganze Bild wandert (*Weight Sharing*), schrumpft das Parameterbudget um Größenordnungen, und das Netz erkennt Muster unabhängig von ihrer Position (*Translationsäquivarianz*).

### Räumliche Ausgabegröße und Parameterbudget

Bei Eingabegröße $H_{\text{ein}} \times W_{\text{ein}}$, Kernelgröße $k$, Null-Rand (*Padding*) $p$, Schrittweite $s$ sowie $C_{\text{ein}}$ Eingabe- und $C_{\text{aus}}$ Ausgabekanälen gelten (mit `bias=True`):

$$
H_{\text{aus}} = \left\lfloor \frac{H_{\text{ein}} + 2p - k}{s} \right\rfloor + 1, \qquad \text{Parameterzahl (}\texttt{nn.Conv2d}\text{): } \bigl(C_{\text{ein}} \cdot k^2 + 1\bigr) \cdot C_{\text{aus}}
$$

**Wie die Formeln rechnen:**

- **Ausgabegröße $H_{\text{aus}}$:** Ein Rand aus $p$ Nullzeilen oben und unten vergrößert die Höhe auf $H_{\text{ein}} + 2p$. Da der Filter selbst $k$ Pixel hoch ist, bleiben nach dem ersten Auflegen $H_{\text{ein}} + 2p - k$ freie Pixel zum Weiterrücken; bei Schrittweite $s$ passen $\lfloor (H_{\text{ein}} + 2p - k)/s \rfloor$ Sprünge hinein, plus $1$ für die Startposition (identisch für $W_{\text{aus}}$).
- **Parameterzahl:** Jeder der $C_{\text{aus}}$ Ausgabefilter blickt gleichzeitig durch alle $C_{\text{ein}}$ Eingabekanäle (z. B. Rot, Grün, Blau) und hat daher $C_{\text{ein}} \cdot k^2$ Gewichte plus $1$ Bias-Wert.

**Warum genau diese Form?** Mit $H_{\text{aus}}$ läßt sich jede CNN-Architektur vorab fehlerfrei dimensionieren (z. B. erhält ein $3 \times 3$-Filter mit $p = 1, s = 1$ exakt die Eingabegröße, weil $2 \cdot 1 - 3 = -1$ sich mit $+1$ aufhebt). Die Parameterformel zeigt zugleich das Geheimnis der CNN-Effizienz: Die Bildauflösung $H_{\text{ein}} \times W_{\text{ein}}$ kommt in ihr gar nicht vor!

---

## Woche 9: Shapley-Formel, Grad-CAM und Fairness-Unmöglichkeitstheorem

### Shapley-Wert (SHAP)

Für eine Menge $P = \{1, \dots, p\}$ von Merkmalen berechnet der **Shapley-Wert** (Shapley [@shapley1953value]; *SHapley Additive exPlanations*, SHAP, Lundberg & Lee [@lundberg2017shap]) den fairen Beitrag $\phi_j(x)$ von Merkmal $j$:

$$
\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\Bigl(v\bigl(S \cup \{j\}\bigr) - v(S)\Bigr), \qquad f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)
$$

**Wie die Formeln rechnen:** Die Differenz $v(S \cup \{j\}) - v(S)$ mißt den reinen **Grenzbeitrag**, den Merkmal $j$ beim Hinzutreten zur bereits vorhandenen Merkmalsgruppe (*Koalition*) $S$ auslöst ($v(S)$ ist die erwartete Modellausgabe auf Basis von $S$). Das Gewicht $\frac{|S|!\,(p - |S| - 1)!}{p!}$ ist exakt der Anteil unter allen $p!$ möglichen Eintrittsreihenfolgen, bei denen zuerst die $|S|$ Merkmale aus $S$ (auf $|S|!$ Arten), dann $j$ und schließlich die übrigen $p - |S| - 1$ Merkmale erscheinen.

**Warum genau diese Form?** Bei korrelierten Merkmalen hängt der scheinbare Beitrag eines Merkmals stark von der Reihenfolge ab, in der man Merkmale prüft. Nur der exakte Durchschnitt über alle $p!$ Reihenfolgen erfüllt gleichzeitig sämtliche vier Fairness-Axiome der Spieltheorie, insbesondere die **lokale Summengarantie** rechts: Ausgehend vom Basiswert $\phi_0 = \mathbb{E}[f(X)]$ (mittlere Vorhersage) zerlegen die $\phi_j(x)$ die konkrete Einzelvorhersage $f(x)$ lückenlos ohne Rest. Da die Summe je Merkmal $2^{p-1}$ Teilmengen durchläuft (insgesamt $2^p$ Koalitionen), nutzt die Praxis schnelle baumspezifische Verfahren wie `TreeSHAP` ([Vorlesung 09](/09-explainable-ai-fairness/)).

### Grad-CAM (*Gradient-weighted Class Activation Mapping*)

Für eine Zielklasse $c$ (Logit $y^c$ vor Softmax) und die $K$ räumlichen Merkmalskarten $A^k \in \mathbb{R}^{U \times V}$ der letzten Faltungsschicht gilt (Selvaraju et al. [@selvaraju2017gradcam]):

$$
\alpha_k^c = \frac{1}{U \cdot V} \sum_{u=1}^{U} \sum_{v=1}^{V} \frac{\partial y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)
$$

**Wie die Formeln rechnen:** Links mittelt $\alpha_k^c$ den Gradienten der Zielklasse $c$ über alle $U \cdot V$ Positionen von Merkmalskarte $A^k$ (*Global Average Pooling* der Gradienten): Ein großes positives $\alpha_k^c$ zeigt an, daß Karte $k$ stark für Klasse $c$ spricht. Rechts werden alle $K$ Karten mit ihren Gewichten $\alpha_k^c$ überlagert und durch $\text{ReLU}(\cdot) = \max(0, \cdot)$ gefiltert.

**Warum genau diese Form?** Frühe CNN-Schichten kennen nur Kanten ohne Objektbedeutung, während vollvernetzte Schichten jede Ortsinformation zerstören; die letzte Faltungsschicht vereint als einziger Ort hohe Semantik (z. B. „Parasit“) mit erhaltener 2D-Geometrie. Die `ReLU`-Kappung blendet gezielt negative Bereiche aus, die für *andere* Klassen sprechen, so daß eine Heatmap ausschließlich der positiven Evidenz *für* Klasse $c$ entsteht.

### Identität hinter dem Fairness-Unmöglichkeitstheorem

Zwischen Basisrate $\pi = P(Y = 1) \in (0, 1)$, Falsch-Positiv-Rate $\text{FPR}$, Richtig-Positiv-Rate $\text{TPR}$ und positivem Vorhersagewert $\text{PPV} = P(Y = 1 \mid \hat{Y} = 1) > 0$ (bei Schwelle $\tau$) gilt algebraisch exakt (Chouldechova [@chouldechova2017fair]):

$$
\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}
$$

**Wie die Formel rechnet:** Sie folgt durch reines Umstellen der Definitionen aus der Konfusionsmatrix ($\text{FP}/\text{TP} = (1-\text{PPV})/\text{PPV}$). Die Falsch-Positiv-Rate ist zwingend das Produkt dreier Faktoren: der **Gruppen-Basisraten-Odds** $\frac{\pi}{1-\pi}$, des **Fehler-zu-Treffer-Verhältnisses** positiver Alarme $\frac{1-\text{PPV}}{\text{PPV}}$ und der **Entdeckungsquote** $\text{TPR}$.

**Warum genau diese Form?** Diese eine Zeile beweist das Fairness-Unmöglichkeitstheorem: Haben zwei Gruppen $A$ und $B$ unterschiedliche reale Basisraten ($\pi_A \neq \pi_B$) und ist der Klassifikator nicht fehlerfrei ($\text{PPV} < 1$), führt das gleichzeitige Erzwingen gleicher Kalibrierung ($\text{PPV}_A = \text{PPV}_B$) und gleicher Entdeckungsquote ($\text{TPR}_A = \text{TPR}_B$) wegen $\frac{\pi_A}{1-\pi_A} \neq \frac{\pi_B}{1-\pi_B}$ zwingend zu ungleichen Falsch-Positiv-Raten ($\text{FPR}_A \neq \text{FPR}_B$). Fairness-Zielkonflikte lassen sich also nicht „wegprogrammieren“, sondern verlangen eine bewußte fachliche und gesellschaftliche Abwägung.

---

## Woche 10: Informationstheorie, Attention & Landau-Notation

In [Vorlesung 10](/10-sequenzen-transformer-llm/) verbinden drei mathematische Werkzeuge große Sprachmodelle (**Large Language Models, LLMs**) direkt mit der Kernthese des Kurses (Kompression) sowie mit ihren realen Rechengrenzen.

### Entropie, Kreuzentropie und KL-Divergenz

Für eine wahre diskrete Verteilung $P$ und eine Modellverteilung $Q$ über das Vokabular $\mathcal{V}$ gelten (Shannon [@shannon1948entropy]; Kullback & Leibler [@kullback1951kl]):

$$
H(P) = -\sum_{v \in \mathcal{V}} P(v) \log P(v)
$$

$$
H(P, Q) = -\sum_{v \in \mathcal{V}} P(v) \log Q(v) = H(P) + D_{\text{KL}}(P \,\|\, Q)
$$

$$
D_{\text{KL}}(P \,\|\, Q) = \sum_{v \in \mathcal{V}} P(v) \log \frac{P(v)}{Q(v)} \ge 0
$$

**Wie die Formeln rechnen:**

- **Entropie $H(P)$:** Der Term $-\log P(v)$ ist der **Überraschungsgehalt** eines Tokens $v$ ($\log_2$ liefert Bit wie in [Vorlesung 10](/10-sequenzen-transformer-llm/), der natürliche Logarithmus $\ln$ liefert Nat wie in PyTorch). Ein fast sicheres Wort ($P(v) = 0{,}99$) braucht einen winzigen Code, ein seltenes Wort ($P(v) = 0{,}001$) viele Bits. $H(P)$ mittelt diese minimal nötigen Codelängen gewichtet mit $P(v)$.
- **Kreuzentropie $H(P, Q)$:** Die Gewichte $P(v)$ stammen aus der wahren Welt, doch die Codelängen $-\log Q(v)$ kommen aus den geschätzten Wahrscheinlichkeiten unseres Modells $Q$.
- **Kullback-Leibler-Divergenz $D_{\text{KL}}(P \| Q)$:** Sie ist exakt die Differenz $H(P, Q) - H(P)$, also die **zusätzlich verschwendeten Bits** durch Abweichungen zwischen $Q$ und $P$. Nur bei perfekter Übereinstimmung ($Q = P$) gilt $\log(P(v)/Q(v)) = \log(1) = 0$ und damit $D_{\text{KL}} = 0$. Sie ist asymmetrisch ($D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$).

**Warum genau diese Form?** Weil die wahre Sprach-Entropie $H(P)$ eine feste Konstante der Welt ist, minimiert das **Next-Token-Pre-Training** (Kreuzentropie-Verlust) mathematisch exakt die KL-Divergenz $D_{\text{KL}}(P \| Q)$ und nähert das Sprachmodell bestmöglich an die reale Sprache an (Kompression = Generalisierung). In [Vorlesung 13](/13-reinforcement-learning/) kehrt dieselbe Formel als „Gummiband“ $\beta \cdot D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ zurück, damit ein Modell beim **Reinforcement Learning from Human Feedback (RLHF)** oder GRPO nicht sein Sprachwissen verliert.

### Scaled Dot-Product Self-Attention & Temperatur

Für eine Eingabesequenz aus $n$ Token-Vektoren $X \in \mathbb{R}^{n \times d_{\text{model}}}$ erzeugt jeder Attention-Kopf drei lineare Projektionen $Q = X W_Q$ (*Query*), $K = X W_K$ (*Key*) und $V = X W_V$ (*Value*, jeweils $\in \mathbb{R}^{n \times d_k}$) und berechnet (Vaswani et al. [@vaswani2017attention]):

$$
\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

**Wie die Formel rechnet:**

1. **Ähnlichkeitsmatrix $Q K^\top \in \mathbb{R}^{n \times n}$:** Jede Zeile von $Q$ (Suchfrage eines Tokens) bildet das Skalarprodukt mit jeder Spalte von $K^\top$ (Angebot aller anderen Tokens). Der Eintrag $(i, j)$ mißt, wie stark Token $i$ auf Token $j$ achtet.
2. **Skalierung $/\,\sqrt{d_k}$:** Teilt alle Rohscores durch die Wurzel der Kopfdimension $d_k$.
3. **Kausale Maske $+ M$:** Addiert die $n \times n$-Maskenmatrix $M$, um in Decoder-LLMs Blicke in die Zukunft zu sperren.
4. **$\text{Softmax}(\dots) \cdot V$:** Softmax normiert jede Zeile auf positive Prozentgewichte mit Summe $1$; die Multiplikation mit $V$ mischt die passenden Inhaltsvektoren zusammen.

**Warum genau diese Form?** Würde man $X X^\top$ direkt bilden, wäre die Ähnlichkeit zwingend symmetrisch und jedes Wort würde meist am stärksten auf sich selbst achten. Erst die drei getrennten gelernten Projektionen $Q, K, V$ ermöglichen asymmetrische Bezüge (etwa sucht ein Pronomen per Query nach einem passenden Substantiv per Key und holt dessen Kontextbedeutung per Value).

:::vertiefung{title="Warum die Skalierung durch √dₖ, die kausale Maske M und die Temperatur T nötig sind"}
- **Skalierung durch $\sqrt{d_k}$:** Sind die Komponenten von $q$ und $k$ unabhängig mit Mittelwert $0$ und Varianz $1$, wächst die Varianz des Skalarprodukts $q^\top k = \sum_{r=1}^{d_k} q_r k_r$ linear auf $d_k$ (die Standardabweichung auf $\sqrt{d_k}$). Bei großer Kopfdimension (z. B. $d_k = 128$) würden große Rohscores Softmax in gesättigte $0/1$-Bereiche ohne Gradienten treiben; die Teilung durch $\sqrt{d_k}$ bringt die Varianz exakt zurück auf $1$.
- **Kausale Maske $M_{i,j} = -\infty$ für $j > i$:** Im Training sieht der Decoder den ganzen Satz parallel, darf an Position $i$ aber niemals auf spätere Positionen $j > i$ spicken. Wegen $e^{-\infty} = 0$ setzt das Addieren von $-\infty$ vor dem Softmax jedes Zukunftsgewicht exakt auf $0$.
- **Temperatur-Skalierung $T > 0$ beim Sampling:** Vor dem Softmax teilt das LLM alle Logits durch $T$: $P_T(v) = \text{Softmax}(z / T)_v$. Für $T \to 0^+$ spreizt $z/T$ selbst kleine Vorsprünge extrem, so daß alle Masse auf das wahrscheinlichste Token fällt (*Greedy Decoding*); für $T > 1$ schrumpfen die Abstände und die Verteilung wird flacher und kreativer.
:::

### Landau-Notation (Asymptotische Komplexität)

Um Rechenzeit und Speicherbedarf von Algorithmen unabhängig von konkreter Hardware zu vergleichen, nutzt die Informatik die **Landau-Notation** (Groß-$\mathcal{O}$, nach Bachmann und Landau in der modernen Informatik-Konvention von Knuth [@knuth1976bigomicron]):

$$
f(n) = \mathcal{O}\bigl(g(n)\bigr) \quad \Longleftrightarrow \quad \exists\, c > 0,\; n_0 \in \mathbb{N} \text{ mit } 0 \le f(n) \le c \cdot g(n) \text{ für alle } n \ge n_0
$$

**Wie die Formel rechnet:** Eine Funktion $f(n)$ (etwa die genaue Zahl der Rechenschritte bei Eingabelänge $n$) liegt in $\mathcal{O}(g(n))$, wenn es eine Konstante $c > 0$ und eine Startgröße $n_0$ gibt, so daß $f(n)$ ab $n_0$ **niemals schneller wächst** als $c \cdot g(n)$. Beispiel: Ein Verfahren mit exakt $3n^2 + 50n + 12$ Operationen fällt kompakt in $\mathcal{O}(n^2)$, weil ab großem $n$ allein der quadratische Term $n^2$ den Aufwand dominiert.

**Warum genau diese Form?** Ein schnellerer Rechner halbiert vielleicht den Vorfaktor $c$, ändert aber nichts daran, **wie stark der Aufwand beim Skalieren explodiert**. Wer ein Kontextfenster von 1.000 auf 100.000 Tokens verhundertfacht, zahlt bei $\mathcal{O}(n)$ das 100-fache, bei $\mathcal{O}(n^2)$ jedoch das **10.000-fache**; keine Hardware-Konstante gleicht auf Dauer eine schlechtere Wachstumsordnung aus. Gleichzeitig verbirgt $\mathcal{O}(\cdot)$ konstante Faktoren und **Hardware-Parallelität**: Beim Training schlägt der Transformer trotz $\mathcal{O}(n^2)$ Rechenoperationen das serielle $\mathcal{O}(n)$-RNN, weil er alle $n$ Positionen parallel auf GPUs verarbeitet (sequentielle Tiefe $\mathcal{O}(1)$); bei der **Inferenz** sehr langer Texte zahlt aber auch er den vollen quadratischen Preis $\mathcal{O}(n^2)$ ([Vorlesung 10](/10-sequenzen-transformer-llm/)).

| Komplexitätsklasse | Bedeutung | Effekt bei Verdopplung ($n \to 2n$) | Konkreter Einsatz im Kurs |
|---|---|---|---|
| **$\mathcal{O}(1)$** | Konstant (unabhängig von $n$) | $1\times$ (bleibt gleich) | Inferenz-Zustandsspeicher eines RNN/LSTM; sequentielle Trainingstiefe eines Transformers ([VL&nbsp;10](/10-sequenzen-transformer-llm/)) |
| **$\mathcal{O}(\log n)$** | Logarithmisch | $+1$ Zusatzschritt | Binärsuche; Pfadlänge in einem balancierten Entscheidungsbaum ([VL&nbsp;05](/05-ueberwachtes-lernen-klassifikation/)) |
| **$\mathcal{O}(n)$** | Linear | $2\times$ (doppelt so viel) | RNN-/LSTM-Inferenzlaufzeit; wachsender KV-Cache-Speicher im Transformer ([VL&nbsp;10](/10-sequenzen-transformer-llm/)); eine Gradient-Descent-Epoche ($\mathcal{O}(np)$, [VL&nbsp;04](/04-ueberwachtes-lernen-regression/)) |
| **$\mathcal{O}(n \log n)$** | Quasilinear | knapp über $2\times$ | Sortieren von Merkmalswerten beim Bau klassischer Entscheidungsbäume |
| **$\mathcal{O}(n^2)$** | Quadratisch | **$4\times$** (viermal so viel) | Self-Attention-Matrix $Q K^\top$ bei Sequenzlänge $n$ ([VL&nbsp;10](/10-sequenzen-transformer-llm/)); ungekürzte Multi-Turn-Tokenkosten eines Agenten ($\propto k^2$, [VL&nbsp;12](/12-agentic-ai/)) |
| **$\mathcal{O}(2^p)$** | Exponentiell | verdoppelt sich schon bei **$p \to p + 1$** | Exakte Shapley-Werte über alle $2^p$ Merkmalsteilmengen ([VL&nbsp;09](/09-explainable-ai-fairness/)); motiviert schnelle Approximationen wie `TreeSHAP` |

---

## Woche 11: Hybrid-RAG (RRF), Diffusion & Flow Matching

In [Vorlesung 11](/11-generative-ai-praxis/) kommen zu Text-Sprachmodellen drei kompakte mathematische Bausteine hinzu: die Rang-Fusion im Hybrid-Retrieval sowie die Gleichungen hinter modernen Diffusions- und Flow-Matching-Bildgeneratoren.

### Reciprocal Rank Fusion (RRF)

$$
\text{RRF}(d) = \frac{1}{k + r_{\text{BM25}}(d)} + \frac{1}{k + r_{\text{Vektor}}(d)} \qquad (\text{typisch } k = 60)
$$

**Wie die Formel rechnet:** Ein Dokument oder Textabschnitt $d$ erhält in der lexikalischen Stichwortsuche (BM25 [@robertson2009bm25]) den Rang $r_{\text{BM25}}(d) \in \{1, 2, \dots\}$ und in der semantischen Vektorsuche den Rang $r_{\text{Vektor}}(d)$. Beide Kehrwerte $\frac{1}{k + r}$ werden addiert (Cormack et al. [@cormack2009rrf]); Dokumente, die in *beiden* Verfahren weit vorne stehen, sammeln den höchsten Gesamtscore.

**Warum genau diese Form?** BM25-Scores (unbegrenzte positive Zahlen) und Kosinus-Ähnlichkeiten (in $[-1, +1]$) leben auf völlig inkompatiblen Skalen und lassen sich nicht einfach addieren. Indem RRF ausschließlich **Ränge** statt Rohscores nutzt, wird die Fusion sofort skalenfrei und robust. Die Glättungskonstante $k = 60$ verhindert, daß ein einzelner Rang-1-Ausreißer das Gesamtergebnis allein dominiert ($1/61$ vs. $1/62$ statt $1/1$ vs. $1/2$).

### Diffusions-Vorwärtsprozeß (DDPM) und Classifier-Free Guidance (CFG)

$$
z_t = \sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
$$

$$
\hat{\varepsilon}_{\text{CFG}} = \hat{\varepsilon}_{\varnothing} + w \cdot \bigl(\hat{\varepsilon}_c - \hat{\varepsilon}_{\varnothing}\bigr)
$$

**Wie die Formeln rechnen:**

- **Vorwärtsprozeß (DDPM, Ho et al. [@ho2020ddpm]):** Aus einem sauberen Bild-Latent $z_0$ und Standard-Gauß-Rauschen $\varepsilon$ entsteht über den kumulativen Signalanteil $\bar{\alpha}_t \in (0, 1]$ zu jedem beliebigen Zeitschritt $t$ direkt der verrauschte Zustand $z_t$. Für $t \to 0$ gilt $\bar{\alpha}_t \to 1$ ($z_t \approx z_0$); für großes $t$ gilt $\bar{\alpha}_t \to 0$ ($z_t \approx \varepsilon$, reines Rauschen). Das Entrauscher-Netz $\varepsilon_\theta(z_t, t)$ lernt, das eingemischte $\varepsilon$ per MSE $\|\varepsilon - \hat{\varepsilon}_\theta\|_2^2$ vorherzusagen.
- **Classifier-Free Guidance (CFG, Ho & Salimans [@ho2022cfg]):** Bei der Bildgenerierung berechnet das Netz pro Schritt zweimal eine Rauschschätzung: einmal *ohne* Prompt ($\hat{\varepsilon}_{\varnothing}$) und einmal *mit* Text-Bedingung $c$ ($\hat{\varepsilon}_c$). Die Differenz $(\hat{\varepsilon}_c - \hat{\varepsilon}_{\varnothing})$ zeigt genau in Prompt-Richtung und wird mit dem Faktor $w > 1$ (typisch $w \approx 5\text{–}7$ bei Bild-Diffusion) verstärkt.

**Warum genau diese Form?** Weil die Summe unabhängiger Gauß-Verteilungen wieder gaußisch ist, erlaubt die geschlossene Formel $z_t$ ein **Training in einem einzigen Direkt-Sprung** zu beliebigem $t$ (ohne erst 1.000 Schritte sequentiell zu verrauschen); die Wurzeln $\sqrt{\bar{\alpha}_t}$ und $\sqrt{1 - \bar{\alpha}_t}$ sorgen dafür, daß die Gesamtvarianz konstant bleibt ($(\sqrt{\bar{\alpha}_t})^2 + (\sqrt{1-\bar{\alpha}_t})^2 = 1$). CFG verstärkt die Prompt-Treue ohne separates Klassifikator-Netz; bei zu großem $w$ (z. B. $w > 12$) überschießt die Extrapolation jedoch und führt zu übersättigten Artefakten.

### Flow Matching und Rectified Flow

$$
z_t = (1 - t)\,z_0 + t\,\varepsilon \quad \Longrightarrow \quad v = \frac{\mathrm{d}z_t}{\mathrm{d}t} = \varepsilon - z_0
$$

**Wie die Formel rechnet:** Statt gekrümmter Wurzel-Schedules verbindet **Flow Matching / Rectified Flow** (Lipman et al. [@lipman2023flow]; Liu et al. [@liu2023rectifiedflow]) das saubere Bild $z_0$ (bei $t = 0$) und reines Rauschen $\varepsilon$ (bei $t = 1$) entlang einer **geraden Linie** $(1 - t)z_0 + t\varepsilon$. Die Ableitung nach $t$ ergibt das konstante Ziel-Geschwindigkeitsfeld $v = \varepsilon - z_0$, das das Netz direkt vorhersagen lernt.

**Warum genau diese Form?** Gekrümmte DDPM-Pfade erfordern bei der Generierung viele kleine Korrekturschritte, damit die Kurve nicht verfehlt wird. Entlang möglichst gerader Bahnen bleibt die Richtung $v$ über den gesamten Weg nahezu konstant, so daß moderne Bildmodelle (wie Flux oder Stable Diffusion 3) bereits mit sehr wenigen Inferenz-Schritten scharfe Bilder erzeugen.

---

## Woche 12: Zuverlässigkeit mehrstufiger Agenten (`pass@k` vs. `pass^k`)

In [Vorlesung 12](/12-agentic-ai/) (sowie vertieft in [Anhang E2](/anhang-e2-productionalizing-agents/)) bewerten wir stochastische Agenten über $k$ unabhängige Wiederholungen derselben Aufgabe [@anthropic2026evals].

### Erfolgswahrscheinlichkeit: `pass@k` vs. `pass^k`

Besitzt ein einzelner Lauf die Erfolgswahrscheinlichkeit $p \in [0, 1]$, unterscheiden wir zwei komplementäre Zuverlässigkeitsmaße:

$$
\text{pass@}k = 1 - (1 - p)^k \quad \text{(mindestens 1 Erfolg in } k \text{ Versuchen)}, \qquad \text{pass}^k = p^k \quad \text{(alle } k \text{ Versuche fehlerfrei)}
$$

**Wie die Formeln rechnen:**

- **`pass@k` (Gegenereignis-Logik):** Ein einzelner Lauf scheitert mit Wahrscheinlichkeit $1 - p$. Bei $k$ unabhängigen Läufen scheitern *alle* $k$ Versuche zusammen mit Wahrscheinlichkeit $(1 - p)^k$. Das Gegenereignis $1 - (1 - p)^k$ ist genau die Chance auf mindestens einen Treffer (bei $p = 0{,}85$ und $k = 3$ bereits $1 - 0{,}15^3 = 99{,}7\text{ \%}$).
- **`pass^k` (Produktregel):** Sollen alle $k$ Ausführungen hintereinander ohne einzigen Ausfall gelingen, multiplizieren sich die Einzelchancen direkt zu $p \cdot p \cdots p = p^k$ (bei $p = 0{,}85$ sinkt `pass^3` auf 61,4 % und `pass^5` auf 44,4 %).

**Warum genau diese Form?** `pass@k` paßt nur dort, wo ein Mensch oder ein automatischer Compiler aus mehreren Versuchen das eine funktionierende Ergebnis auswählt (etwa bei Code-Vorschlägen). Im produktiven Kundenbetrieb oder bei autonomen Workflows zählt hingegen, daß der Agent **jedes Mal** verläßlich arbeitet: Erst `pass^k` macht sichtbar, warum selbst ein 85-%-Agent ohne harte Code-Leitplanken produktiv unbrauchbar ist.

---

## Woche 13: Markov-Entscheidungsprozesse, Bellman-Gleichung, PPO & GRPO

In [Vorlesung 13](/13-reinforcement-learning/) lernt ein Agent durch Interaktion mit einer Umwelt in einem **Markov-Entscheidungsprozeß (MDP)** $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ (Bellman [@bellman1957dp]; Sutton & Barto [@sutton2018rl]), bestehend aus Zustandsraum $\mathcal{S}$, Aktionsraum $\mathcal{A}$, Übergangswahrscheinlichkeiten $P$, Belohnungsfunktion $R$ und Diskontierungsfaktor $\gamma$.

### Diskontierte Rückkehr (Return $G_t$)

$$
G_t = \sum_{k=0}^{\infty} \gamma^k \, R_{t+k+1} \qquad \Bigl(\text{bei endlichen Episoden bis Schritt } T\text{: } G_t = \sum_{k=0}^{T - t - 1} \gamma^k \, R_{t+k+1}\Bigr)
$$

**Wie die Formel rechnet:** Ab Zeitschritt $t$ addieren wir die sofortige nächste Belohnung $R_{t+1}$ (mit Gewicht $\gamma^0 = 1$), die übernächste mit $\gamma^1$, die darauffolgende mit $\gamma^2$ und so weiter.

**Warum genau diese Form?** Erstens verhindert $\gamma \in [0, 1)$ bei unendlichen Aufgaben, daß die Summe ins Unendliche divergiert (die geometrische Reihe bleibt endlich). Zweitens steuert $\gamma$ den Planungshorizont: Bei $\gamma = 0$ zählt nur die sofortige Belohnung (*kurzsichtig*); nahe bei $\gamma = 0{,}99$ nimmt der Agent auch kurzfristige Umwege in Kauf (z. B. Anlauf vor einem Hindernis), um langfristig höher belohnt zu werden.

### Bellman-Optimalitätsgleichung und Q-Learning

$$
Q^*(s, a) = \mathbb{E}\!\left[R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q^*(S_{t+1}, a') \,\middle|\, S_t = s, A_t = a\right]
$$

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \underbrace{\Bigl(r + \gamma \max_{a'} Q(s', a') - Q(s, a)\Bigr)}_{\text{TD-Fehler } \delta_t}
$$

**Wie die Formeln rechnen:** Die obere **Bellman-Gleichung** zerlegt den optimalen Langzeitwert $Q^*(s, a)$ einer Aktion $a$ im Zustand $s$ rekursiv in zwei Teile: die erwartete sofortige Belohnung $R_{t+1}$ plus den mit $\gamma$ abdiskontierten Bestwert $\max_{a'} Q^*(S_{t+1}, a')$ ab dem Folgezustand $S_{t+1}$. Das untere **Q-Learning-Update** (Watkins & Dayan [@watkins1992qlearning]) vergleicht nach einem realen Schritt $(s, a \to r, s')$ den bisherigen Schätzwert $Q(s, a)$ mit der neuen Zielschätzung $r + \gamma \max_{a'} Q(s', a')$ (*Temporal-Difference-Fehler* $\delta_t$) und verschiebt $Q(s, a)$ mit Schrittweite $\alpha \in (0, 1]$ in Richtung der Realität.

**Warum genau diese Form?** Statt alle möglichen Zukunftsverläufe bis zum Spielende vorauszuberechnen oder die Übergangsphysik $P$ der Welt zu kennen, reicht durch die rekursive Bellman-Zerlegung ein einziger echter Erfahrungsschritt für eine sinnvolle Korrektur: War das Erlebnis besser als erwartet ($\delta_t > 0$), steigt $Q(s, a)$; war es schlechter ($\delta_t < 0$), sinkt es.

### Proximal Policy Optimization (PPO-Clipping)

$$
L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \Bigl[\min\!\bigl(r_t(\theta)\hat{A}_t,\; \text{clip}\bigl(r_t(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon\bigr)\hat{A}_t\bigr)\Bigr], \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{alt}}}(a_t \mid s_t)}
$$

**Wie die Formel rechnet:** Statt eine Wertetabelle zu pflegen, optimiert **PPO** (Schulman et al. [@schulman2017ppo]) die Strategie $\pi_\theta(a \mid s)$ direkt. Das Wahrscheinlichkeitsverhältnis $r_t(\theta)$ mißt, um welchen Faktor die neue Politik Aktion $a_t$ wahrscheinlicher ($r_t > 1$) oder unwahrscheinlicher ($r_t < 1$) macht als die alte. Der Vorteil (*Advantage*) $\hat{A}_t$ zeigt an, ob die Aktion besser ($\hat{A}_t > 0$) oder schlechter ($\hat{A}_t < 0$) als der Durchschnitt war. Die Funktion $\text{clip}(\cdot, 1 - \varepsilon, 1 + \varepsilon)$ (typisch $\varepsilon = 0{,}2$) begrenzt $r_t(\theta)$ auf den Korridor $[0{,}8,\, 1{,}2]$.

**Warum genau diese Form?** Im Reinforcement Learning sammelt die Politik ihre eigenen Trainingsdaten selbst. Ein einziger zu großer Optimierungsschritt kann sie in einen katastrophalen Zustand stürzen, aus dem sie nur noch schlechte Daten erlebt und sich nicht mehr erholt. Das konservative $\min(\cdot)$ kappt jeden Anreiz, die Politik in einem Update über $[1 - \varepsilon, 1 + \varepsilon]$ hinaus zu verschieben, läßt aber schädliche Bewegungen in die falsche Richtung ungedämpft sichtbar, damit der Optimierer sie sofort korrigiert.

### Group Relative Policy Optimization (GRPO-Gruppenvorteil)

$$
A_i = \frac{r_i - \mu_r}{\sigma_r + \varepsilon} \qquad \text{mit } \quad \mu_r = \text{mean}(r_1, \dots, r_G), \quad \sigma_r = \text{std}(r_1, \dots, r_G)
$$

**Wie die Formel rechnet:** Für denselben Prompt läßt **GRPO** (Shao et al. [@shao2024deepseekmath]) das Sprachmodell eine Gruppe aus $G$ vollständigen Antworten $\{o_1, \dots, o_G\}$ erzeugen, bewertet jede Antwort per deterministischem Verifier mit $\{r_1, \dots, r_G\}$ und berechnet exakt den **z-Score aus Woche 3** innerhalb dieser Gruppe. Antworten über dem Gruppenmittel $\mu_r$ erhalten $A_i > 0$ (werden verstärkt), schwächere Antworten $A_i < 0$ (werden gedämpft), stets gebremst durch den KL-Strafterm zur Referenz-Policy $\pi_{\text{ref}}$. Die winzige Konstante $\varepsilon > 0$ (z. B. $10^{-8}$, klar zu unterscheiden vom PPO-Clipping-$\varepsilon \approx 0{,}2$) verhindert eine Division durch Null.

**Warum genau diese Form?** Klassisches PPO benötigt neben dem Sprachmodell ein zweites, fast ebenso großes neuronales Netz (den *Critic*), nur um den erwarteten Basiswert eines Zustands zu schätzen. GRPO ersetzt dieses gesamte Critic-Netz durch den empirischen Gruppendurchschnitt $\mu_r$ über $G$ parallele Antworten und halbiert so den GPU-Speicherbedarf. Zugleich offenbart die Formel die **GRPO-Null-Varianz-Falle**: Sind für einen zu leichten oder zu schweren Prompt alle $G$ Antworten gleichzeitig richtig oder gleichzeitig falsch, gilt $r_i = \mu_r$ und $\sigma_r = 0$, also $A_i = 0$ für alle $i$; die Gruppe liefert dann keinerlei Lernsignal.

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Geprüfte Open-Access-Lernressourcen für Mathematik im ML

- **Deisenroth, Faisal & Ong: *Mathematics for Machine Learning* (Open-Access-PDF):** Der weltweit bewährte Begleiter für Lineare Algebra, Analysis, Wahrscheinlichkeitsrechnung und Optimierung mit direktem Bezug zu ML-Algorithmen: [mml-book.com](https://mml-book.com/) [@deisenroth2020mml].
- **3Blue1Brown: *Essence of Linear Algebra* & *Essence of Calculus* (YouTube / Webseite):** Visuell herausragende Intuition zu Vektoren, Matrizen, Eigenwerten, Ableitungen und dem Satz von Bayes: [3blue1brown.com](https://www.3blue1brown.com/).
- **Seeing Theory (Brown University):** Interaktive Web-Visualisierungen zu bedingter Wahrscheinlichkeit, Verteilungen und statistischer Inferenz: [seeing-theory.brown.edu](https://seeing-theory.brown.edu/).
- **Khan Academy (Statistik & Lineare Algebra):** Kostenfreie, kleinschrittige Übungsaufgaben zum gezielten Auffrischen einzelner Lücken: [khanacademy.org](https://www.khanacademy.org/).
