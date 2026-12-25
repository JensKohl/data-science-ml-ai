---
id: "B"
order: 15
act: 5
title: "Mathematischer Werkzeugkasten"
subtitle: "Einführung und optionale Vertiefung der nötigen Mathematik nach Vorlesungswoche"
leitfrage: "Welche mathematischen Grundbegriffe helfen wirklich beim Verständnis von Machine Learning, und in welcher Woche begegnen sie Ihnen zuerst?"
duration: "Referenz (~20 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Machine Learning läßt sich auf konzeptioneller Ebene ohne schwere Formelwände verstehen; genau darauf baut der Kernpfad dieses Kurses auf. Sobald Sie jedoch verstehen möchten, *warum* ein Gradient-Descent-Schritt funktioniert, *wieso* fehlende Skalierung K-Means zerstört, *weshalb* seltene Krankheiten zu Fehlalarmen führen oder *wie* Attention-Matrizen und GRPO-Vorteile rechnerisch ineinandergreifen, werden einige wenige, wiederkehrende mathematische Bausteine zu einem enorm nützlichen Werkzeug.

Dieser Anhang ordnet sämtliche Formeln des Kurses strikt nach der **Vorlesungswoche ihrer ersten Verwendung** und trennt konsequent zwischen **kompakter Grundidee** (für alle Fachrichtungen) und **aufklappbaren Vertiefungen** (für technisch oder mathematisch Interessierte). Alle Symbole entsprechen der verbindlichen Kurs-Notation: $t$ bezeichnet stets den Zeit- bzw. Sequenzschritt, $\tau$ den Entscheidungsschwellenwert, $\eta$ die Lernrate und $\theta$ die Modellgewichte.

| Erste Woche | Mathematisches Kernkonzept | Direkter Einsatz im Kurs |
|---|---|---|
| **[Woche 02](/02-grundlagen-data-science/)** | Lage-, Streuungsmaße & Korrelation | EDA, Ausreißer, *Anscombe's Quartet* |
| **[Woche 03](/03-unueberwachtes-lernen/)** | Vektoren, Normen, Distanzen & Kosinus-Ähnlichkeit | `StandardScaler`, K-Means, PCA, Embeddings |
| **[Woche 04](/04-ueberwachtes-lernen-regression/)** | Ableitungen, Gradienten & Matrizen | MSE/MAE, Gradient Descent, Ridge ($L_2$) & Lasso ($L_1$) |
| **[Woche 05](/05-ueberwachtes-lernen-klassifikation/)** | Sigmoid, Log-Loss, Gini-Unreinheit & Entropie | Logistische Regression, Entscheidungsbäume, Boosting |
| **[Woche 06](/06-modell-evaluation/)** | Bedingte Wahrscheinlichkeit, Satz von Bayes & Kostenschwelle | Prävalenz-Falle, Konfusionsmatrix, optimales $\tau^*$ |
| **[Woche 07](/07-neuronale-netze/)** | Kettenregel, Softmax & Kreuzentropie | Backpropagation, MLP-Schichten, Aktivierungen |
| **[Woche 08](/08-computer-vision-cnn/)** | Diskrete 2D-Faltung & Tensor-Dimensionen | `nn.Conv2d`, Padding/Stride, Parameterbudgets |
| **[Woche 09](/09-explainable-ai-fairness/)** | Shapley-Werte, Grad-CAM & Fairness-Identität | SHAP, visuelle Heatmaps, Unmöglichkeitstheorem |
| **[Woche 10–11](/10-sequenzen-transformer-llm/)** | Informationstheorie, KL-Divergenz & Scaled Dot-Product Attention | Next-Token-Loss, Self-Attention, Temperatur-Sampling |
| **[Woche 12](/12-agentic-ai/)** | Unabhängige Erfolgswahrscheinlichkeiten (`pass@k` vs. `pass^k`) | Agenten-Evals, mehrstufige Zuverlässigkeit |
| **[Woche 13](/13-reinforcement-learning/)** | MDP, Bellman-Gleichung, PPO-Clipping & GRPO-Vorteil | Q-Learning, Policy Gradients, DPO & RLVR |

---

## Woche 2: Deskriptive Statistik & Korrelation

In [Vorlesung 02](/02-grundlagen-data-science/) fassen wir Datenverteilungen zunächst mit wenigen Kennzahlen zusammen. Für $n$ Meßwerte $x_1, \dots, x_n$:

- **Arithmetisches Mittel (Mean):** $\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$. Empfindlich gegenüber einzelnen extremen Ausreißern.
- **Median:** Der mittlere Wert der sortierten Reihe (50-%-Quantil). Robust gegenüber Ausreißern (z. B. bei Einkommen oder Hauspreisen).
- **Stichprobenvarianz und Standardabweichung:**
  $$s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}$$
  Die Standardabweichung $s$ trägt wieder dieselbe Einheit wie die Meßwerte selbst. Der Nenner $n - 1$ (*Bessel-Korrektur*) sorgt für eine erwartungstreue Schätzung aus einer Stichprobe.
- **Pearson-Korrelationskoeffizient $r \in [-1, +1]$:** Mißt die Stärke des **linearen** Zusammenhangs zweier Merkmale $x$ und $y$:
  $$r_{xy} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}}$$
  Ein Wert nahe $0$ bedeutet nur *keinen linearen* Zusammenhang, nicht zwingend Unabhängigkeit (z. B. bei einer Parabel). Und $r \approx 1$ beweist niemals Kausalität (vgl. *Confounder* und [Anhang F](/anhang-f-forschungsfronten/)).

---

## Woche 3: Vektoren, Normen, Distanzen & Skalierung

In [Vorlesung 03](/03-unueberwachtes-lernen/) wird jede Beobachtung (Kunde, Song, Wort) als **Vektor** $x = (x_1, \dots, x_p)^\top \in \mathbb{R}^p$ im $p$-dimensionalen Merkmalsraum dargestellt. Alle $n$ Beobachtungen bilden zusammen die **Datenmatrix** $X \in \mathbb{R}^{n \times p}$.

- **Standardisierung (z-Score):** Vor jeder distanzbasierten Methode (K-Means, k-NN, PCA, Ridge/Lasso, Neuronale Netze) bringen wir Merkmale auf Mittelwert $0$ und Standardabweichung $1$:
  $$z_{i,j} = \frac{x_{i,j} - \bar{x}_j}{s_j}$$
  Im überwachten Lernen werden $\bar{x}_j$ und $s_j$ strikt **nur auf den Trainingsdaten** berechnet.
- **$L_1$- und $L_2$-Norm eines Vektors:**
  $$\|x\|_1 = \sum_{j=1}^{p} |x_j| \quad \text{(Manhattan-Länge)}, \qquad \|x\|_2 = \sqrt{\sum_{j=1}^{p} x_j^2} \quad \text{(euklidische Länge)}$$
- **Euklidische Distanz** (Standard bei K-Means):
  $$d_2(x, y) = \|x - y\|_2 = \sqrt{\sum_{j=1}^{p} (x_j - y_j)^2}$$
- **Skalarprodukt und Kosinus-Ähnlichkeit** (Standard bei Text- und Song-Embeddings sowie RAG in [Vorlesung 11](/11-generative-ai-praxis/)):
  $$x^\top y = \sum_{j=1}^{p} x_j y_j, \qquad \cos(\varphi) = \frac{x^\top y}{\|x\|_2 \, \|y\|_2} \in [-1, +1]$$
  Die Kosinus-Ähnlichkeit mißt ausschließlich den **Winkel $\varphi$** zwischen zwei Vektoren, unabhängig von ihrer Länge (z. B. Dokumentlänge).

:::vertiefung{title="Kovarianzmatrix und Hauptkomponentenanalyse (PCA)"}
Die zentrierte Datenmatrix $\tilde{X} \in \mathbb{R}^{n \times p}$ besitzt die empirische **Kovarianzmatrix** $\Sigma = \frac{1}{n-1}\tilde{X}^\top \tilde{X} \in \mathbb{R}^{p \times p}$. Die Hauptkomponentenanalyse (Pearson, 1901 [@pearson1901pca]) sucht Einheitsvektoren $w_1, w_2, \dots$ ($\|w_k\|_2 = 1$, paarweise orthogonal), welche die projizierte Varianz $w_k^\top \Sigma w_k$ maximieren. Die Lösung sind exakt die **Eigenvektoren** von $\Sigma$ geordnet nach absteigenden **Eigenwerten** $\lambda_1 \ge \lambda_2 \ge \dots \ge 0$; der Anteil erklärter Varianz der $k$-ten Achse beträgt $\lambda_k / \sum_j \lambda_j$. Eine ausführliche Herleitung bietet das freie Lehrbuch *Mathematics for Machine Learning* [@deisenroth2020mml].
:::

---

## Woche 4: Matrizen, Ableitungen, Gradienten & Regularisierung

In [Vorlesung 04](/04-ueberwachtes-lernen-regression/) sagt ein lineares Modell $\hat{y} = w^\top x + b$ bzw. für alle $n$ Zeilen gleichzeitig als Matrix-Vektor-Produkt $\hat{y} = Xw + b\mathbf{1}$ vorher. Um die Gewichte $w$ automatisch zu verbessern, mißt eine **Verlustfunktion** $\mathcal{L}(w, b)$ den Gesamtfehler (etwa den MSE $\mathcal{L}_{\text{MSE}} = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2$).

- **Partielle Ableitung und Gradient:** Die partielle Ableitung $\frac{\partial \mathcal{L}}{\partial w_j}$ gibt an, wie stark der Fehler steigt, wenn wir genau ein einzelnes Gewicht $w_j$ winzig erhöhen und alle übrigen festhalten. Der **Gradient** sammelt alle partiellen Ableitungen in einem Vektor:
  $$\nabla_w \mathcal{L}(w, b) = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial w_1} \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial w_p} \end{pmatrix}$$
  Geometrisch zeigt $\nabla_w \mathcal{L}$ immer in die Richtung des **steilsten Anstiegs** der Fehlerlandschaft.
- **Gradient Descent (Cauchy, 1847 [@cauchy1847gradient]):** Um den Fehler zu *minimieren*, gehen wir einen Schritt der Größe $\eta$ (Lernrate) in die **entgegengesetzte** Richtung:
  $$w_{\text{neu}} = w_{\text{alt}} - \eta \, \nabla_w \mathcal{L}(w_{\text{alt}}, b_{\text{alt}})$$
- **Regularisierung (Ridge $L_2$ nach Hoerl & Kennard, 1970 [@hoerl1970ridge] vs. Lasso $L_1$ nach Tibshirani, 1996 [@tibshirani1996lasso]):** Um Overfitting zu bremsen, addieren wir eine Strafe auf die Größe der Gewichte ($\alpha \ge 0$):
  $$\mathcal{L}_{\text{Ridge}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_2^2, \qquad \mathcal{L}_{\text{Lasso}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_1$$
  Ridge schrumpft große Gewichte glatt in Richtung null; Lasso besitzt an den Koordinatenachsen scharfe Ecken und setzt unwichtige Gewichte exakt auf $0$ (*Sparsity*).

:::vertiefung{title="Matrixmultiplikation auf einen Blick (Voraussetzung für VL 04, 07 & 10)"}
Das Produkt zweier Matrizen $A \in \mathbb{R}^{m \times k}$ und $B \in \mathbb{R}^{k \times n}$ ist genau dann definiert, wenn die **innere Dimension $k$ übereinstimmt**; das Ergebnis $C = AB$ hat die Form $(m \times n)$ mit den Einträgen:
$$C_{i, j} = \sum_{r=1}^{k} A_{i, r} \, B_{r, j}$$
Jeder Eintrag $C_{i,j}$ ist also einfach das Skalarprodukt aus der $i$-ten Zeile von $A$ und der $j$-ten Spalte von $B$. Diese einzige Regel genügt, um lineare Schichten (`X @ W.T + b`), Normalengleichungen $\hat{w} = (X^\top X)^{-1} X^\top y$ und Transformer-Attention (`Q @ K.T`) formfehlerfrei zu verfolgen.
:::

---

## Woche 5: Sigmoid, Log-Loss, Gini & Entropie

In [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) wechseln wir von stetigen Zahlen zu Wahrscheinlichkeiten $\hat{p} \in (0, 1)$ und diskreten Klassen:

- **Sigmoid-Funktion (Logistische Regression, Cox, 1958 [@cox1958logistic]):** Bildet jeden beliebigen reellen Score (*Logit*) $z = w^\top x + b \in (-\infty, +\infty)$ monoton auf eine Wahrscheinlichkeit ab:
  $$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \ln\!\left(\frac{\hat{p}}{1 - \hat{p}}\right) \quad \text{(Log-Odds)}$$
- **Binäre Kreuzentropie (Log-Loss):** Bestraft zuversichtliche Fehlvorhersagen logarithmisch stark:
  $$\mathcal{L}_{\text{BCE}}(y, \hat{p}) = -\Bigl[y \ln(\hat{p}) + (1 - y)\ln(1 - \hat{p})\Bigr]$$
- **Unreinheitsmaße für Entscheidungsbäume (CART [@breiman1984cart]):** Für einen Knoten mit Klassenanteilen $p_1, \dots, p_K$ messen **Gini-Unreinheit** und **Shannon-Entropie** [@shannon1948entropy], wie stark die Klassen noch durchmischt sind ($0$ = völlig rein):
  $$G(p) = 1 - \sum_{k=1}^{K} p_k^2, \qquad H(p) = -\sum_{k=1}^{K} p_k \log_2(p_k)$$

---

## Woche 6: Bedingte Wahrscheinlichkeit, Satz von Bayes & Kostenschwelle $\tau^*$

In [Vorlesung 06](/06-modell-evaluation/) klären wir, warum selbst ein sehr guter Test bei seltenen Ereignissen überraschend viele Fehlalarme erzeugt:

- **Bedingte Wahrscheinlichkeit:** $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ gibt an, wie wahrscheinlich Ereignis $A$ ist, *unter der Bedingung*, daß $B$ bereits eingetreten ist. Achtung: Im Allgemeinen gilt $P(A \mid B) \neq P(B \mid A)$!
- **Satz von Bayes (Bayes, 1763 [@bayes1763essay]):** Verknüpft die Vorab-Wahrscheinlichkeit (*Prior / Prävalenz*) $P(K)$ mit der Testgüte (*Sensitivität* $P(+ \mid K)$ und *Falsch-Positiv-Rate* $P(+ \mid \neg K)$) zur gesuchten A-posteriori-Wahrscheinlichkeit (*Positiver Vorhersagewert / Precision*):
  $$P(K \mid +) = \frac{P(+ \mid K) \cdot P(K)}{P(+ \mid K)\cdot P(K) + P(+ \mid \neg K)\cdot \bigl(1 - P(K)\bigr)}$$
- **Optimale Entscheidungsschwelle $\tau^*$ unter asymmetrischen Fehlerkosten:** Kostet ein Fehlalarm $C_{\text{FP}}$ und ein übersehener positiver Fall $C_{\text{FN}}$, minimiert bei gut kalibrierten Wahrscheinlichkeiten $\hat{p} = P(Y = 1 \mid x)$ genau folgende Schwelle die erwarteten Gesamtkosten:
  $$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
  Beispiel aus `examples/tabular_autoresearch/`: Wiegt ein übersehener Kreditausfall fünfmal schwerer als eine fälschliche Prüfung ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$), folgt direkt $\tau^* = \frac{1}{1 + 5} = \frac{1}{6} \approx 0{,}1667$ statt des naiven Standardwerts $\tau = 0{,}50$.

---

## Woche 7: Kettenregel, Backpropagation & Softmax

Hängt eine Ausgangsgröße $y = f(g(x))$ über eine Zwischenstufe $u = g(x)$ von einer Eingangsgröße $x$ ab, beschreibt die **Kettenregel**, wie empfindlich $y$ auf eine kleine Änderung von $x$ reagiert. Das Prinzip wurde bereits **1676** in einem Manuskript von **Gottfried Wilhelm Leibniz** notiert [@leibniz1676chainrule] und besagt, daß die Einzelsteigungen der Stufen miteinander **multipliziert** werden:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx} \qquad \text{bzw. in Funktionsschreibweise} \qquad \bigl(f(g(x))\bigr)' = f'(g(x)) \cdot g'(x)$$

Genau diese Multiplikation (in der mehrdimensionalen Fassung über alle Pfade summiert) wendet **Backpropagation** (Linnainmaa, 1970/1976 [@linnainmaa1976autodiff]; Werbos, 1974 [@werbos1974backprop]; Rumelhart et al., 1986 [@rumelhart1986backprop]) rückwärts durch alle Schichten eines neuronalen Netzes an:

- **Elementare Ableitungen für [Vorlesung 07](/07-neuronale-netze/):**
  - **Lineare Schicht ($z = w \cdot x + b$):** $\frac{\partial z}{\partial w} = x$, $\quad \frac{\partial z}{\partial b} = 1$, $\quad \frac{\partial z}{\partial x} = w$.
  - **ReLU-Aktivierung ($a = \max(0, z)$):** $\frac{da}{dz} = 1$ für $z > 0$ und $\frac{da}{dz} = 0$ für $z < 0$.
  - **Sigmoid-Aktivierung ($a = \sigma(z) = \frac{1}{1 + e^{-z}}$):** $\frac{da}{dz} = \sigma(z)\cdot\bigl(1 - \sigma(z)\bigr) \in (0,\, 0{,}25]$. Multipliziert man viele Faktoren $\le 0{,}25$ über tiefe Schichten hinweg, schrumpft der Gradient exponentiell gegen null (**Vanishing Gradients**).
- **Softmax für $K$ Klassen (und Next-Token Prediction):** Wandelt einen beliebigen Logit-Vektor $z \in \mathbb{R}^K$ in eine gültige Wahrscheinlichkeitsverteilung ($\sum_{k=1}^K \hat{p}_k = 1$, $\hat{p}_k > 0$) um:
  $$\text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

---

## Woche 8: Diskrete 2D-Faltung und Ausgabegrößen im CNN

Für ein Einkanal-Bild $I \in \mathbb{R}^{H \times W}$ und einen Filterkern $K \in \mathbb{R}^{k \times k}$ berechnet eine `Conv2d`-Schicht aus [Vorlesung 08](/08-computer-vision-cnn/) an jeder Zielposition $(r, c)$ das verschobene Skalarprodukt (in Deep-Learning-Bibliotheken ohne Spiegelung des Kerns, formal also die **2D-Kreuzkorrelation**):

$$Z_{r, c} = b + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I_{\,r \cdot s + u,\, c \cdot s + v} \cdot K_{u, v}$$

Bei Eingabegröße $H_{\text{ein}} \times W_{\text{ein}}$, Kernelgröße $k$, Null-Rand (*Padding*) $p$ und Schrittweite (*Stride*) $s$ beträgt die räumliche Ausgabegröße:

$$H_{\text{aus}} = \left\lfloor \frac{H_{\text{ein}} + 2p - k}{s} \right\rfloor + 1, \qquad \text{Parameterzahl (}\texttt{Conv2d}\text{): } \bigl(C_{\text{ein}} \cdot k^2 + 1\bigr) \cdot C_{\text{aus}}$$

---

## Woche 9: Shapley-Formel, Grad-CAM und Fairness-Unmöglichkeitstheorem

1. **Shapley-Wert (Shapley, 1953 [@shapley1953value]; SHAP, Lundberg & Lee, 2017 [@lundberg2017shap]):** Für eine Menge $P = \{1, \dots, p\}$ von Merkmalen mißt $\phi_j(x)$ den gewichteten durchschnittlichen Grenzbeitrag des Merkmals $j$ über alle Teilmengen (*Koalitionen*) $S \subseteq P \setminus \{j\}$:

$$
\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\Bigl(v\bigl(S \cup \{j\}\bigr) - v(S)\Bigr), \qquad \text{mit } \quad f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)
$$

Dabei bezeichnet $v(S)$ die erwartete Modellausgabe auf Basis der Merkmalsteilmenge $S$ und $\phi_0 = \mathbb{E}[f(X)]$ den Basiswert (mittlere Vorhersage über den Datensatz).

2. **Grad-CAM (Selvaraju et al., 2017 [@selvaraju2017gradcam]):** Für Zielklasse $c$ (Logit $y^c$ vor Softmax) und die $K$ Merkmalskarten $A^k \in \mathbb{R}^{U \times V}$ der letzten Faltungsschicht:

$$
\alpha_k^c = \frac{1}{U \cdot V} \sum_{u=1}^{U} \sum_{v=1}^{V} \frac{\partial y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)
$$

3. **Identität hinter dem Unmöglichkeitstheorem (Chouldechova, 2017 [@chouldechova2017fair]):** Zwischen Basisrate $\pi = P(Y = 1)$, Falsch-Positiv-Rate $\text{FPR}$, Richtig-Positiv-Rate $\text{TPR}$ und positivem Vorhersagewert $\text{PPV} = P(Y = 1 \mid \hat{Y} = 1)$ (bei Entscheidungsschwelle $\tau$) gilt exakt:

$$
\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}
$$

Unterscheiden sich die Basisraten zweier Gruppen ($\pi_A \neq \pi_B$) bei einem nicht-perfekten Klassifikator, können gleiche Kalibrierung ($\text{PPV}_A = \text{PPV}_B$) und gleiche Fehlerraten ($\text{TPR}_A = \text{TPR}_B$ sowie $\text{FPR}_A = \text{FPR}_B$) algebraisch nicht gleichzeitig gelten.

---

## Woche 10–11: Informationstheorie, KL-Divergenz & Attention-Matrixrechnung

In [Vorlesung 10](/10-sequenzen-transformer-llm/) und [11](/11-generative-ai-praxis/) verbinden zwei mathematische Grundkonzepte Sprachmodelle direkt mit der Kernthese des Kurses (Kompression):

### 1. Entropie, Kreuzentropie und KL-Divergenz

Für eine wahre diskrete Verteilung $P$ und eine Modellverteilung $Q$ über das Vokabular $\mathcal{V}$ gelten (Shannon, 1948 [@shannon1948entropy]; Kullback & Leibler, 1951 [@kullback1951kl]):

- **Entropie $H(P)$:** Minimal nötige durchschnittliche Bit- bzw. Nat-Zahl, um Ereignisse aus $P$ verlustfrei zu kodieren:
  $$H(P) = -\sum_{v \in \mathcal{V}} P(v) \log P(v)$$
- **Kreuzentropie $H(P, Q)$:** Tatsächlicher mittlerer Kode-Aufwand, wenn wir Daten aus $P$ mit dem Modell $Q$ kodieren:
  $$H(P, Q) = -\sum_{v \in \mathcal{V}} P(v) \log Q(v) = H(P) + D_{\text{KL}}(P \,\|\, Q)$$
- **Kullback-Leibler-Divergenz (KL-Divergenz):** Der *Mehr-Aufwand* (die Asymmetrie beachten: $D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$), der entsteht, weil $Q$ von $P$ abweicht:
  $$D_{\text{KL}}(P \,\|\, Q) = \sum_{v \in \mathcal{V}} P(v) \log \frac{P(v)}{Q(v)} \ge 0$$
  Da $H(P)$ fest durch die Welt vorgegeben ist, minimiert das **Next-Token-Pre-Training** (Kreuzentropie-Verlust) exakt die KL-Divergenz zwischen Sprachmodell und wahrer Textverteilung. In [Vorlesung 13](/13-reinforcement-learning/) taucht dieselbe KL-Divergenz erneut auf: als „Gummiband“ $\beta \cdot D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$, damit sich ein Sprachmodell beim RLHF- oder GRPO-Training nicht zu weit von seinem Sprachwissen entfernt.

### 2. Scaled Dot-Product Self-Attention & Temperatur

Für eine Eingabesequenz aus $n$ Token-Vektoren $X \in \mathbb{R}^{n \times d_{\text{model}}}$ erzeugt jeder Attention-Kopf drei Projektionen $Q = X W_Q$, $K = X W_K$, $V = X W_V \in \mathbb{R}^{n \times d_k}$ und berechnet (Vaswani et al., 2017 [@vaswani2017attention]):

$$\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

:::vertiefung{title="Warum der Faktor 1 / sqrt(d_k) und die kausale Maske M nötig sind"}
- **Skalierung $\frac{1}{\sqrt{d_k}}$:** Sind die Komponenten von $q$ und $k$ unabhängig mit Mittelwert $0$ und Varianz $1$, wächst die Varianz des Skalarprodukts $q^\top k = \sum_{r=1}^{d_k} q_r k_r$ linear mit $d_k$. Ohne Teilung durch $\sqrt{d_k}$ treiben große Werte die Softmax-Funktion in gesättigte Bereiche nahe $0$ und $1$, in denen die Gradienten verschwinden.
- **Kausale Maske $M \in \mathbb{R}^{n \times n}$:** Für Decoder-LLMs gilt $M_{i,j} = 0$ für $j \le i$ (Vergangenheit und Gegenwart) und $M_{i,j} = -\infty$ für $j > i$ (Zukunft), so daß $e^{-\infty} = 0$ jedes „Spicken“ auf künftige Tokens verhindert.
- **Temperatur-Skalierung beim Sampling:** Vor dem Softmax teilt das LLM die Logits durch $T > 0$: $P_T(v) = \text{Softmax}(z / T)_v$. Für $T \to 0^+$ konzentriert sich alle Masse auf das wahrscheinlichste Token (*Greedy Decoding*); für $T > 1$ flacht die Verteilung ab.
:::

---

## Woche 12: Zuverlässigkeit mehrstufiger Agenten (`pass@k` vs. `pass^k`)

In [Vorlesung 12](/12-agentic-ai/) (sowie vertieft in [Anhang E2](/anhang-e2-productionalizing-agents/)) bewerten wir stochastische Agenten über $k$ unabhängige Wiederholungen derselben Aufgabe. Besitzt ein einzelner Lauf die Erfolgswahrscheinlichkeit $p \in [0, 1]$, unterscheiden wir zwei komplementäre Zuverlässigkeitsmaße:

$$\text{pass@}k = 1 - (1 - p)^k \quad \text{(mindestens 1 Erfolg in } k \text{ Versuchen)}, \qquad \text{pass}^k = p^k \quad \text{(alle } k \text{ Versuche fehlerfrei)}$$

- **`pass@k`** wächst mit $k$ rasch gegen $1$ (bei $p = 0{,}85$ und $k = 3$ bereits `99,7 %`) und paßt zu Szenarien, in denen ein Mensch oder ein Compiler das beste Ergebnis auswählt.
- **`pass^k`** fällt dagegen exponentiell ab (bei $p = 0{,}85$ und $k = 3$ auf `61,4 %`, bei $k = 5$ auf `44,4 %`) und ist das maßgebliche Kriterium für verläßliche produktive Workflows.

---

## Woche 13: Markov-Entscheidungsprozesse, Bellman-Gleichung & GRPO-Vorteil

In [Vorlesung 13](/13-reinforcement-learning/) lernt ein Agent durch Interaktion in einem **Markov-Entscheidungsprozeß (MDP)** $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ (Bellman, 1957 [@bellman1957dp]; Sutton & Barto, 2018 [@sutton2018rl]):

- **Diskontierte Rückkehr (Return):** Summe aller künftigen Belohnungen ab Zeitschritt $t$, abdiskontiert mit $\gamma \in [0, 1)$:
  $$G_t = \sum_{k=0}^{\infty} \gamma^k \, R_{t+k+1}$$
- **Bellman-Optimalitätsgleichung für den Aktionswert $Q^*(s, a)$:** Der optimale Gesamtwert einer Aktion $a$ im Zustand $s$ ist die erwartete unmittelbare Belohnung plus der abdiskontierte Bestwert des Folgezustands:
  $$Q^*(s, a) = \mathbb{E}\!\left[R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q^*(S_{t+1}, a') \,\middle|\, S_t = s, A_t = a\right]$$
  **Q-Learning** (Watkins & Dayan, 1992 [@watkins1992qlearning]) nähert genau diese Gleichung iterativ mit Schrittweite/Lernrate $\alpha \in (0, 1]$ über den *Temporal-Difference-Fehler* $\delta_t = r + \gamma \max_{a'} Q(s', a') - Q(s, a)$ an: $Q(s, a) \leftarrow Q(s, a) + \alpha \, \delta_t$.
- **PPO-Clipping und GRPO-Gruppenvorteil:** Bei Policy-Gradient-Verfahren wie **PPO** (Schulman et al., 2017 [@schulman2017ppo]) begrenzt das Wahrscheinlichkeitsverhältnis $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{alt}}}(a_t \mid s_t)}$ auf das Intervall $[1 - \varepsilon, 1 + \varepsilon]$ zu große, destabilisierende Politiksprünge. Bei **GRPO** (Shao et al., 2024 [@shao2024deepseekmath]) entfällt das eigene Critic-Netz: Für denselben Prompt werden $G$ vollständige Antworten $\{o_1, \dots, o_G\}$ mit Verifier-Belohnungen $\{r_1, \dots, r_G\}$ erzeugt und relativ zur Gruppe normiert:
  $$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$
  Dabei verhindert die kleine Stabilitätskonstante $\epsilon > 0$ eine Division durch null. Antworten über dem Gruppendurchschnitt erhalten $A_i > 0$ (werden verstärkt), schwächere Antworten $A_i < 0$ (werden gedämpft), stets gebremst durch den KL-Strafterm zur Referenz-Policy $\pi_{\text{ref}}$.

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Geprüfte Open-Access-Lernressourcen für Mathematik im ML

- **Deisenroth, Faisal & Ong: *Mathematics for Machine Learning* (Open-Access-PDF):** Der weltweit bewährte Begleiter für Lineare Algebra, Analysis, Wahrscheinlichkeitsrechnung und Optimierung mit direktem Bezug zu ML-Algorithmen: [mml-book.com](https://mml-book.com/) [@deisenroth2020mml].
- **3Blue1Brown: *Essence of Linear Algebra* & *Essence of Calculus* (YouTube / Webseite):** Visuell herausragende Intuition zu Vektoren, Matrizen, Eigenwerten, Ableitungen und dem Satz von Bayes: [3blue1brown.com](https://www.3blue1brown.com/).
- **Seeing Theory (Brown University):** Interaktive Web-Visualisierungen zu bedingter Wahrscheinlichkeit, Verteilungen und statistischer Inferenz: [seeing-theory.brown.edu](https://seeing-theory.brown.edu/).
- **Khan Academy (Statistik & Lineare Algebra):** Kostenfreie, kleinschrittige Übungsaufgaben zum gezielten Auffrischen einzelner Lücken: [khanacademy.org](https://www.khanacademy.org/).
