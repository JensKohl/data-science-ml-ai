---
id: "B"
order: 15
act: 5
title: "Mathematischer Werkzeugkasten"
subtitle: "Einführung und optionale Vertiefung der nötigen Mathematik nach Vorlesungswoche"
leitfrage: "Welche mathematischen Grundbegriffe helfen beim Verständnis von Machine Learning, und in welcher Woche begegnen sie Ihnen zuerst?"
duration: "Referenz (~25 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Machine Learning läßt sich auf konzeptioneller Ebene ohne schwere Formelwände verstehen; genau darauf baut der Kernpfad dieses Kurses auf. Sobald Sie jedoch verstehen möchten, *warum* ein Gradient-Descent-Schritt funktioniert, *wieso* fehlende Skalierung K-Means zerstört, *weshalb* seltene Krankheiten zu Fehlalarmen führen oder *wie* Attention-Matrizen, Landau-Komplexität und GRPO-Vorteile rechnerisch ineinandergreifen, werden einige wenige, wiederkehrende mathematische Bausteine zu einem enorm nützlichen Werkzeug.

Dieser Anhang ordnet sämtliche Formeln des Kurses strikt nach der **Vorlesungswoche ihrer ersten Verwendung**, erklärt zu jeder Gleichung sowohl die Bedeutung aller Symbole als auch die dahinterliegende Rechenintuition und trennt konsequent zwischen **kompakter Grundidee** (für alle Fachrichtungen) und **aufklappbaren Vertiefungen**. Alle Symbole entsprechen der verbindlichen Kurs-Notation: $t$ bezeichnet stets den Zeit- bzw. Sequenzschritt, $\tau$ den Entscheidungsschwellenwert, $\eta$ die Lernrate und $\theta$ die Modellgewichte.

| Erste Woche | Mathematisches Kernkonzept | Direkter Einsatz im Kurs |
|---|---|---|
| **[Woche&nbsp;02](/02-grundlagen-data-science/)** | Lage-, Streuungsmaße, Korrelation & Grundverteilungen | Explorative Datenanalyse (EDA), Ausreißer, *Anscombe's Quartet* |
| **[Woche&nbsp;03](/03-unueberwachtes-lernen/)** | Vektoren, Normen, Distanzen & Kosinus-Ähnlichkeit | `StandardScaler`, K-Means, PCA, Embeddings |
| **[Woche&nbsp;04](/04-ueberwachtes-lernen-regression/)** | Fehlermaße, $R^2$, Ableitungen, Gradienten & Matrizen | MAE/MSE/RMSE, Gradient Descent, Ridge ($L_2$) & Lasso ($L_1$) |
| **[Woche&nbsp;05](/05-ueberwachtes-lernen-klassifikation/)** | Sigmoid, Log-Loss, Logarithmen, Gini & Entropie | Logistische Regression, Entscheidungsbäume, Boosting |
| **[Woche&nbsp;06](/06-modell-evaluation/)** | Bedingte Wahrscheinlichkeit, Satz von Bayes & Kostenschwelle | Prävalenz-Falle, Konfusionsmatrix, optimales $\tau^*$ |
| **[Woche&nbsp;07](/07-neuronale-netze/)** | Kettenregel, Softmax & Kreuzentropie | Backpropagation, MLP-Schichten, Aktivierungen |
| **[Woche&nbsp;08](/08-computer-vision-cnn/)** | Diskrete 2D-Faltung & Tensor-Dimensionen | `nn.Conv2d`, Padding/Stride, Parameterbudgets |
| **[Woche&nbsp;09](/09-explainable-ai-fairness/)** | Shapley-Werte, Grad-CAM & Fairness-Identität | SHAP, visuelle Heatmaps, Unmöglichkeitstheorem |
| **[Woche&nbsp;10–11](/10-sequenzen-transformer-llm/)** | Informationstheorie, KL-Divergenz, Attention & Landau-Notation | Next-Token-Loss, Self-Attention, Temperatur, $\mathcal{O}(n^2)$ |
| **[Woche&nbsp;12](/12-agentic-ai/)** | Unabhängige Erfolgswahrscheinlichkeiten (`pass@k` vs. `pass^k`) | Agenten-Evals, mehrstufige Zuverlässigkeit |
| **[Woche&nbsp;13](/13-reinforcement-learning/)** | MDP, Bellman-Gleichung, PPO-Clipping & GRPO-Vorteil | Q-Learning, Policy Gradients, DPO & RLVR |

---

## Woche 2: Deskriptive Statistik, Korrelation & Grundverteilungen

In [Vorlesung 02](/02-grundlagen-data-science/) fassen wir Datenverteilungen zunächst mit wenigen Kennzahlen zusammen. Für $n$ Meßwerte $x_1, \dots, x_n$:

- **Arithmetisches Mittel (Mean):**
  $$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$$
  *So liest sich die Formel:* Alle $n$ Beobachtungen werden aufsummiert und gleichmäßig durch ihre Anzahl $n$ geteilt. Weil jeder Wert direkt mit seiner vollen Größe eingeht, zieht ein einziger extremer Ausreißer $\bar{x}$ stark mit sich.

- **Median:** Der mittlere Wert der aufsteigend sortierten Reihe (das 50-%-Quantil). Weil nur die Rangposition zählt und nicht der Abstand nach außen, bleibt der Median gegenüber extremen Einkommen oder Hauspreisen robust.

- **Stichprobenvarianz und Standardabweichung:**
  $$s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}$$
  *So liest sich die Formel:* Jeder Abstand zum Mittelwert $(x_i - \bar{x})$ wird **quadriert**, damit sich positive und negative Abweichungen nicht gegenseitig aufheben und große Ausreißer stärker ins Gewicht fallen. Der Nenner $n - 1$ (*Bessel-Korrektur*) gleicht aus, daß $\bar{x}$ selbst aus derselben Stichprobe geschätzt wurde, und macht $s^2$ erwartungstreu. Durch das Ziehen der Wurzel trägt die Standardabweichung $s$ wieder exakt dieselbe Einheit wie die ursprünglichen Meßwerte (z. B. Euro oder Jahre).

- **Pearson-Korrelationskoeffizient $r \in [-1, +1]$:** Mißt Richtung und Stärke des **linearen** Zusammenhangs zweier Merkmale $x$ und $y$:
  $$r_{xy} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}}$$
  *So liest sich die Formel:* Im **Zähler** steht die gemeinsame Abweichung (*Kovariation*): Liegen $x_i$ und $y_i$ meist gleichzeitig über oder unter ihrem Mittelwert, ist das Produkt $(x_i - \bar{x})(y_i - \bar{y})$ positiv; bewegen sie sich gegenläufig, ist es negativ. Der **Nenner** teilt durch das Produkt beider Eigenstreuungen und normiert das Ergebnis dimensionslos in das Intervall $[-1, +1]$. Ein Wert nahe $0$ bedeutet nur *keinen linearen* Zusammenhang, nicht zwingend Unabhängigkeit (z. B. bei einer Parabel). Und $r \approx 1$ beweist niemals Kausalität (vgl. *Confounder* und [Anhang F](/anhang-f-forschungsfronten/)).

:::vertiefung{title="Grundlegende Wahrscheinlichkeitsverteilungen (Normal-, Poisson- & Exponentialverteilung)"}
In [Vorlesung 02](/02-grundlagen-data-science/) begegnen Ihnen drei zentrale Verteilungen, auf denen viele statistische Tests und ML-Verlustfunktionen aufbauen:

1. **Normalverteilung $\mathcal{N}(\mu, \sigma^2)$ (stetig, Gauß-Glockenkurve):**
   $$f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right), \qquad \mathbb{E}[X] = \mu, \qquad \text{Var}(X) = \sigma^2$$
   *Erklärung:* Der quadratische Abstand $(x - \mu)^2$ im negativen Exponenten bewirkt, daß die Wahrscheinlichkeitsdichte symmetrisch um den Mittelwert $\mu$ am höchsten ist und nach beiden Seiten glockenförmig abfällt. Je größer die Standardabweichung $\sigma$, desto breiter und flacher wird die Glocke; der Vorfaktor $\frac{1}{\sigma\sqrt{2\pi}}$ normiert die Gesamtfläche unter der Kurve exakt auf $1$.

2. **Poisson-Verteilung $\text{Poisson}(\lambda)$ (diskrete Zählwerte $k \in \{0, 1, 2, \dots\}$):**
   $$P(X = k) = \frac{\lambda^k \, e^{-\lambda}}{k!}, \qquad \mathbb{E}[X] = \lambda, \qquad \text{Var}(X) = \lambda$$
   *Erklärung:* Modelliert die Anzahl seltener, voneinander unabhängiger Ereignisse in einem festen Zeit- oder Raumintervall (z. B. Hotline-Anrufe pro Minute). Der Parameter $\lambda > 0$ ist die mittlere Ereignisrate pro Intervall; $k!$ im Nenner sorgt dafür, daß sehr hohe Zählwerte rasch unwahrscheinlich werden, während $e^{-\lambda}$ die Summe aller Wahrscheinlichkeiten auf $1$ normiert.

3. **Exponentialverteilung $\text{Exp}(\lambda)$ (stetige Wartezeiten $x \ge 0$):**
   $$f(x) = \lambda \, e^{-\lambda x}, \qquad \mathbb{E}[X] = \frac{1}{\lambda}, \qquad \text{Var}(X) = \frac{1}{\lambda^2}$$
   *Erklärung:* Gegenstück zur Poisson-Verteilung für die **Wartezeit** bis zum nächsten Ereignis bei konstanter Rate $\lambda > 0$. Kurze Wartezeiten sind am wahrscheinlichsten; die Dichte fällt mit $e^{-\lambda x}$ gedächtnislos ab. Verdoppelt sich die Ereignisrate $\lambda$, halbiert sich die mittlere Wartezeit $1/\lambda$.
:::

---

## Woche 3: Vektoren, Normen, Distanzen & Skalierung

In [Vorlesung 03](/03-unueberwachtes-lernen/) wird jede Beobachtung (Kunde, Song, Wort) als **Vektor** $x = (x_1, \dots, x_p)^\top \in \mathbb{R}^p$ im $p$-dimensionalen Merkmalsraum dargestellt. Alle $n$ Beobachtungen bilden zeilenweise die **Datenmatrix** $X \in \mathbb{R}^{n \times p}$.

- **Standardisierung (z-Score):** Vor jeder distanzbasierten Methode (K-Means, k-Nächste-Nachbarn, Hauptkomponentenanalyse, Ridge/Lasso, Neuronale Netze) bringen wir jedes Merkmal $j$ auf Mittelwert $0$ und Standardabweichung $1$:
  $$z_{i,j} = \frac{x_{i,j} - \bar{x}_j}{s_j}$$
  *So liest sich die Formel:* Das Abziehen von $\bar{x}_j$ verschiebt die Verteilung auf den Nullpunkt (*Zentrierung*); das Teilen durch $s_j$ rechnet den Abstand in Einheiten der Standardabweichung um. Dadurch wiegen Einkommen in Euro und Alter in Jahren gleich viel. Im überwachten Lernen werden $\bar{x}_j$ und $s_j$ strikt **nur auf den Trainingsdaten** geschätzt.

- **$L_1$- und $L_2$-Norm eines Vektors:** Messen die Länge eines Vektors vom Ursprung aus:
  $$\|x\|_1 = \sum_{j=1}^{p} |x_j| \quad \text{(Manhattan-Länge)}, \qquad \|x\|_2 = \sqrt{\sum_{j=1}^{p} x_j^2} \quad \text{(euklidische Länge)}$$
  *So liest sich die Formel:* Die $L_1$-Norm addiert die Beträge aller Achsenabschnitte (wie ein Taxi in einem rechtwinkligen Straßennetz); die $L_2$-Norm verallgemeinert den Satz des Pythagoras auf $p$ Dimensionen und mißt die direkte Luftlinie.

- **Euklidische Distanz** (Standard bei K-Means):
  $$d_2(x, y) = \|x - y\|_2 = \sqrt{\sum_{j=1}^{p} (x_j - y_j)^2}$$
  *So liest sich die Formel:* Sie ist die $L_2$-Norm des Differenzvektors $x - y$, also der direkte gerade Abstand zwischen zwei Datenpunkten $x$ und $y$ im Merkmalsraum.

- **Skalarprodukt und Kosinus-Ähnlichkeit** (Standard bei Text- und Song-Embeddings sowie Retrieval-Augmented Generation, RAG, in [Vorlesung 11](/11-generative-ai-praxis/)):
  $$x^\top y = \sum_{j=1}^{p} x_j y_j, \qquad \cos(\varphi) = \frac{x^\top y}{\|x\|_2 \, \|y\|_2} \in [-1, +1]$$
  *So liest sich die Formel:* Das Skalarprodukt $x^\top y$ multipliziert gleichliegende Koordinaten und summiert sie auf: Es ist positiv, wenn beide Vektoren in eine ähnliche Richtung zeigen, gleich $0$, wenn sie senkrecht aufeinander stehen, und negativ bei entgegengesetzter Richtung. Die Division durch beide Längen $\|x\|_2 \|y\|_2$ normiert beide Vektoren auf Länge $1$, so daß $\cos(\varphi)$ ausschließlich den **Winkel $\varphi$** mißt (unabhängig von der reinen Dokument- oder Vektorlänge).

:::vertiefung{title="Kovarianzmatrix und Hauptkomponentenanalyse (PCA)"}
Die spaltenweise zentrierte Datenmatrix $\tilde{X} \in \mathbb{R}^{n \times p}$ besitzt die empirische **Kovarianzmatrix** $\Sigma = \frac{1}{n-1}\tilde{X}^\top \tilde{X} \in \mathbb{R}^{p \times p}$, deren Einträge $\Sigma_{j,l}$ die gemeinsame Streuung der Merkmale $j$ und $l$ angeben (auf der Diagonalen stehen die Einzelvarianzen). Die **Hauptkomponentenanalyse (PCA)** (Pearson [@pearson1901pca]) sucht normierte Richtungsvektoren $w_1, w_2, \dots$ ($\|w_k\|_2 = 1$, paarweise senkrecht zueinander), so daß die projizierte Streuung $w_k^\top \Sigma w_k$ der Daten entlang dieser neuen Achsen maximal wird. Die Lösung sind exakt die **Eigenvektoren** von $\Sigma$, geordnet nach absteigenden **Eigenwerten** $\lambda_1 \ge \lambda_2 \ge \dots \ge 0$; der Anteil erklärter Gesamtvarianz der $k$-ten Hauptkomponente beträgt $\lambda_k / \sum_j \lambda_j$. Eine ausführliche Herleitung bietet das freie Lehrbuch *Mathematics for Machine Learning* [@deisenroth2020mml].
:::

---

## Woche 4: Fehlermaße, $R^2$, Matrizen, Gradienten & Regularisierung

In [Vorlesung 04](/04-ueberwachtes-lernen-regression/) sagt ein lineares Modell für einen einzelnen Datenpunkt $\hat{y} = w^\top x + b$ bzw. für alle $n$ Zeilen gleichzeitig als Matrix-Vektor-Produkt $\hat{y} = Xw + b\mathbf{1}$ vorher. Dabei enthält $w \in \mathbb{R}^p$ die Merkmalsgewichte und $b \in \mathbb{R}$ den Achsenabschnitt (*Bias*).

- **Fehlermaße (MAE, MSE, RMSE) und Bestimmtheitsmaß ($R^2$, $R^2_{\text{adj}}$):** Für wahre Werte $y_i$, Vorhersagen $\hat{y}_i$ und Residuen $e_i = y_i - \hat{y}_i$ gelten:
  $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|, \qquad \text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}$$
  $$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}_{\text{Modell}}}{\text{MSE}_{\text{Baseline}}}, \qquad R^2_{\text{adj}} = 1 - (1 - R^2) \cdot \frac{n - 1}{n - p - 1}$$
  *So lesen sich die Formeln:* Der **Mean Absolute Error (MAE)** mittelt die absoluten Abstände und bleibt robust gegenüber Ausreißern. Der **Mean Squared Error (MSE)** quadriert jeden Fehler, bestraft starke Ausreißer überproportional und ist überall glatt differenzierbar; der **Root Mean Squared Error (RMSE)** holt durch die Wurzel die ursprüngliche Einheit zurück. Das **Bestimmtheitsmaß $R^2$** vergleicht den Modellfehler dimensionslos mit der einfachsten Durchschnitts-Baseline $\bar{y}$: $R^2 = 1$ heißt perfekte Treffer, $R^2 = 0$ heißt nicht besser als der Durchschnitt, und auf Testdaten signalisiert $R^2 < 0$ ein Modell, das schlechter rät als der einfache Mittelwert. Das **korrigierte $R^2_{\text{adj}}$** bestraft auf Trainingsdaten über den Faktor $\frac{n - 1}{n - p - 1}$ jedes zusätzliche Merkmal $p$, das keinen echten Erklärungsgewinn liefert.

- **Partielle Ableitung und Gradient:** Um Gewichte automatisch zu verbessern, mißt eine **Verlustfunktion** $\mathcal{L}(w, b)$ den Gesamtfehler (etwa $\mathcal{L}_{\text{MSE}}$). Die partielle Ableitung $\frac{\partial \mathcal{L}}{\partial w_j}$ gibt an, wie stark der Fehler steigt, wenn wir genau ein einzelnes Gewicht $w_j$ winzig erhöhen und alle übrigen festhalten. Der **Gradient** sammelt alle $p$ partiellen Ableitungen in einem Vektor:
  $$\nabla_w \mathcal{L}(w, b) = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial w_1} \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial w_p} \end{pmatrix}$$
  *So liest sich die Formel:* Geometrisch zeigt der Pfeil $\nabla_w \mathcal{L}$ an jedem Punkt der Fehlerlandschaft exakt in Richtung des **steilsten Anstiegs**; seine Länge gibt an, wie steil der Hang dort ist.

- **Gradient Descent (Cauchy [@cauchy1847gradient]):** Um den Fehler zu *minimieren*, gehen wir einen Schritt der Größe $\eta > 0$ (Lernrate) in die **entgegengesetzte** Richtung (daher das Minuszeichen):
  $$w_{\text{neu}} = w_{\text{alt}} - \eta \, \nabla_w \mathcal{L}(w_{\text{alt}}, b_{\text{alt}})$$
  *So liest sich die Formel:* Ist der Hang steil, fällt der Schritt groß aus; nahe am Talboden schrumpft der Gradient gegen Null und die Bewegung kommt zur Ruhe. Ein zu kleines $\eta$ bremst die Konvergenz, ein zu großes $\eta$ überschießt das Minimum.

- **Regularisierung (Ridge $L_2$ nach Hoerl & Kennard [@hoerl1970ridge] vs. Lasso $L_1$ nach Tibshirani [@tibshirani1996lasso]):** Um Overfitting zu bremsen, addieren wir eine Strafe auf die Größe der Merkmalsgewichte $w$ (der Achsenabschnitt $b$ bleibt unbestraft, damit das mittlere Vorhersageniveau unverzerrt bleibt):
  $$\mathcal{L}_{\text{Ridge}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_2^2, \qquad \mathcal{L}_{\text{Lasso}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_1$$
  *So lesen sich die Formeln:* Der Hyperparameter $\alpha \ge 0$ steuert die Stärke der Bremse ($\alpha = 0$ entspricht der unregularisierten Regression). Bei **Ridge** wächst die Strafe quadratisch ($\sum w_j^2$), so daß besonders große Gewichte glatt in Richtung Null geschrumpft werden. Bei **Lasso** erzeugt der Betrag ($\sum |w_j|$) scharfe Ecken auf den Koordinatenachsen und setzt unwichtige Gewichte exakt auf $0$ (*Sparsity*, automatische Merkmalsauswahl).

:::vertiefung{title="Matrixmultiplikation & Normalengleichung auf einen Blick (VL 04, 07 & 10)"}
Das Produkt zweier Matrizen $A \in \mathbb{R}^{m \times k}$ und $B \in \mathbb{R}^{k \times n}$ ist genau dann definiert, wenn die **innere Dimension $k$ übereinstimmt**; das Ergebnis $C = AB$ hat die Form $(m \times n)$ mit den Einträgen:
$$C_{i, j} = \sum_{r=1}^{k} A_{i, r} \, B_{r, j}$$
*Erklärung:* Jeder Eintrag $C_{i,j}$ ist das Skalarprodukt aus der $i$-ten Zeile von $A$ und der $j$-ten Spalte von $B$. Diese einzige Regel genügt, um lineare Schichten (`X @ W.T + b`) und Transformer-Attention (`Q @ K.T`) formfehlerfrei zu verfolgen.

Für die lineare Regression mit erweiterter Designmatrix $X$ (erste Spalte aus Einsen für den Bias) ergibt das Nullsetzen des Gradienten die geschlossene **Normalengleichung** (links ohne Strafe, rechts für Ridge aus [Vorlesung 04](/04-ueberwachtes-lernen-regression/)):
$$\hat{w}_{\text{OLS}} = (X^\top X)^{-1} X^\top y, \qquad \hat{w}_{\text{Ridge}} = \bigl(X^\top X + n\alpha \tilde{I}\bigr)^{-1} X^\top y, \quad \tilde{I} = \mathrm{diag}(0, 1, \dots, 1)$$
*Erklärung:* $X^\top X$ bündelt die paarweisen Merkmals-Skalarprodukte und $X^\top y$ den Zusammenhang zwischen Merkmalen und Zielgröße. Das Addieren von $n\alpha \tilde{I}$ auf der Diagonalen stabilisiert die Matrixinversion bei stark korrelierten Spalten (Multikollinearität); die erste $0$ in $\tilde{I}$ sorgt dafür, daß der Bias nicht geschrumpft wird.
:::

---

## Woche 5: Sigmoid, Log-Loss, Logarithmen, Gini & Entropie

In [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) wechseln wir von stetigen Zahlen zu Wahrscheinlichkeiten $\hat{p} \in (0, 1)$ und diskreten Klassen:

- **Sigmoid-Funktion (Logistische Regression, Cox [@cox1958logistic]):** Bildet jeden beliebigen reellen Score (*Logit*) $z = w^\top x + b \in (-\infty, +\infty)$ streng monoton auf eine Wahrscheinlichkeit ab:
  $$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \ln\!\left(\frac{\hat{p}}{1 - \hat{p}}\right) \quad \text{(Log-Odds)}$$
  *So lesen sich die Formeln:* Für stark positive Scores $z \to +\infty$ verschwindet $e^{-z} \to 0$, so daß $\sigma(z) \to 1$ strebt. Bei $z = 0$ gilt $e^0 = 1$, also genau $\sigma(0) = 0{,}50$. Für stark negative Scores $z \to -\infty$ wächst $e^{-z}$ ins Unendliche und drückt $\sigma(z) \to 0$. Die Umkehrung $z = \ln(\frac{\hat{p}}{1-\hat{p}})$ zeigt, daß die logistische Regression die logarithmierten Chancen (*Odds* = Trefferwahrscheinlichkeit geteilt durch Gegenwahrscheinlichkeit) linear modelliert.

- **Binäre Kreuzentropie (Log-Loss):**
  $$\mathcal{L}_{\text{BCE}}(y, \hat{p}) = \mathcal{L}_{\text{Log}}(y, \hat{p}) = -\Bigl[y \ln(\hat{p}) + (1 - y)\ln(1 - \hat{p})\Bigr]$$
  *So liest sich die Formel:* Da das wahre Label $y$ nur $1$ oder $0$ annimmt, wirkt die Formel wie ein **Schalter**, bei dem stets genau ein Term aktiv ist: Für $y = 1$ bleibt nur $-\ln(\hat{p})$ übrig (Fehler $0$ bei $\hat{p} = 1$, aber Strafe gegen $+\infty$, wenn das Modell fälschlich $\hat{p} \to 0$ behauptet); für $y = 0$ greift spiegelbildlich $-\ln(1 - \hat{p})$. Das Minuszeichen dreht die stets negativen Logarithmen von Zahlen aus $(0, 1)$ in positive Verlustwerte um.

  *Kurze Logarithmus-Merkhilfe (für Log-Loss & Entropie):* Der Logarithmus verwandelt Produkte in Summen ($\ln(a \cdot b) = \ln a + \ln b$) und Quotienten in Differenzen ($\ln(a / b) = \ln a - \ln b$); zudem gilt $\ln(1) = 0$, und zwischen natürlichem Logarithmus $\ln$ und Zweierlogarithmus $\log_2$ vermittelt der konstante Umrechnungsfaktor $\log_2(x) = \frac{\ln(x)}{\ln(2)}$. Genau deshalb lassen sich winzige Produkt-Wahrscheinlichkeiten über tausende Datenpunkte numerisch stabil als Summen addieren.

- **Unreinheitsmaße für Entscheidungsbäume (*Classification and Regression Trees*, CART [@breiman1984cart]):** Für einen Baumknoten mit Klassenanteilen $p_1, \dots, p_K$ ($\sum_{k=1}^K p_k = 1$) messen **Gini-Unreinheit** und **Shannon-Entropie** [@shannon1948entropy], wie stark die Klassen durchmischt sind:
  $$G(p) = 1 - \sum_{k=1}^{K} p_k^2, \qquad H(p) = -\sum_{k=1}^{K} p_k \log_2(p_k)$$
  *So lesen sich die Formeln:* Der Ausdruck $\sum p_k^2$ ist die Wahrscheinlichkeit, daß zwei zufällig aus dem Knoten gezogene Beispiele derselben Klasse angehören; $G(p) = 1 - \sum p_k^2$ mißt also direkt die **Fehlklassifikations-Chance** bei zufälliger Zuordnung ($0$ bei völlig reinem Knoten mit $p_1 = 1$, maximal $0{,}50$ bei $50/50$-Mischung zweier Klassen). Die **Entropie** $H(p)$ mißt die mittlere Zahl an Ja/Nein-Fragen (in Bit), die nötig sind, um die Klasse eines zufälligen Punktes zu bestimmen ($0$ Bit bei Reinheit, maximal $1$ Bit bei $50/50$-Mischung). Jeder Split sucht jene Trennregel, welche die gewichtete Unreinheit der beiden Kindknoten maximal senkt.

---

## Woche 6: Bedingte Wahrscheinlichkeit, Satz von Bayes & Kostenschwelle $\tau^*$

In [Vorlesung 06](/06-modell-evaluation/) klären wir, warum selbst ein sehr guter Test bei seltenen Ereignissen überraschend viele Fehlalarme erzeugt und wie Fehlerkosten die Entscheidungsschwelle bestimmen:

- **Bedingte Wahrscheinlichkeit:**
  $$P(A \mid B) = \frac{P(A \cap B)}{P(B)} \qquad \bigl(P(B) > 0\bigr)$$
  *So liest sich die Formel:* Sie schränkt den Raum aller Möglichkeiten auf jene Fälle ein, in denen $B$ bereits eingetreten ist (Division durch $P(B)$), und fragt nach dem Anteil der Fälle, in denen zusätzlich $A$ gilt ($P(A \cap B)$). Achtung: Im Allgemeinen gilt $P(A \mid B) \neq P(B \mid A)$!

- **Satz von Bayes (Bayes [@bayes1763essay]):** Verknüpft die Vorab-Wahrscheinlichkeit (*Prior / Prävalenz*) $P(K)$ mit der Testgüte (*Sensitivität* $P(+ \mid K)$ und *Falsch-Positiv-Rate* $P(+ \mid \neg K)$) zur gesuchten A-posteriori-Wahrscheinlichkeit (*Positiver Vorhersagewert / Precision*):
  $$P(K \mid +) = \frac{P(+ \mid K) \cdot P(K)}{P(+ \mid K)\cdot P(K) + P(+ \mid \neg K)\cdot \bigl(1 - P(K)\bigr)}$$
  *So liest sich die Formel:* Der **Zähler** ist der Anteil aller tatsächlich positiven Personen, die ein positives Testergebnis erhalten (*Richtig-Positive*). Der **Nenner** ist die Gesamtwahrscheinlichkeit für ein positives Ergebnis $P(+)$, zusammengesetzt aus echten Treffern plus Fehlalarmen unter den Gesunden ($1 - P(K)$). Ist die Prävalenz $P(K)$ sehr klein, wird $1 - P(K) \approx 1$: Selbst eine winzige Falsch-Positiv-Rate überwiegt dann im Nenner, so daß $P(K \mid +)$ überraschend klein bleibt (*Prävalenz-Falle*).

- **Optimale Entscheidungsschwelle $\tau^*$ unter asymmetrischen Fehlerkosten:** Kostet ein Fehlalarm $C_{\text{FP}}$ und ein übersehener positiver Fall $C_{\text{FN}}$, minimiert bei gut kalibrierten Wahrscheinlichkeiten $\hat{p} = P(Y = 1 \mid x)$ genau folgende Schwelle die erwarteten Gesamtkosten:
  $$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
  *So entsteht die Formel:* Entscheiden Sie sich für „positiv“ (Alarm), drohen erwartete Fehlalarmkosten von $(1 - \hat{p}) \cdot C_{\text{FP}}$; entscheiden Sie sich für „negativ“, drohen erwartete Kosten eines übersehenen Falls von $\hat{p} \cdot C_{\text{FN}}$. Ein Alarm lohnt sich exakt ab dem Gleichgewichtspunkt $\hat{p} \cdot C_{\text{FN}} = (1 - \hat{p}) \cdot C_{\text{FP}}$; nach $\hat{p}$ aufgelöst ergibt das unmittelbar $\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$.
  *Beispiel aus `examples/tabular_autoresearch/`:* Wiegt ein übersehener Kreditausfall fünfmal schwerer als eine fälschliche Prüfung ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$), folgt direkt $\tau^* = \frac{1}{1 + 5} = \frac{1}{6} \approx 0{,}1667$ statt des naiven Standardwerts $\tau = 0{,}50$.

---

## Woche 7: Kettenregel, Backpropagation & Softmax

Hängt eine Ausgangsgröße $y = f(g(x))$ über eine Zwischenstufe $u = g(x)$ von einer Eingangsgröße $x$ ab, beschreibt die **Kettenregel**, wie empfindlich $y$ auf eine kleine Änderung von $x$ reagiert. Das Prinzip wurde bereits **1676** in einem Manuskript von **Gottfried Wilhelm Leibniz** notiert [@leibniz1676chainrule] und besagt, daß die Einzelsteigungen der Stufen miteinander **multipliziert** werden:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx} \qquad \text{bzw. in Funktionsschreibweise} \qquad \bigl(f(g(x))\bigr)' = f'(g(x)) \cdot g'(x)$$

*So liest sich die Formel:* Ändert eine kleine Bewegung von $x$ die Zwischenstufe $u$ um den Faktor $\frac{du}{dx}$ und verstärkt die äußere Funktion diese Änderung nochmals um den Faktor $\frac{dy}{du}$, dann ist die Gesamtwirkung exakt das Produkt beider Faktoren (wie zwei gekoppelte Zahnräder einer Gangschaltung). Genau diese Multiplikation (in der mehrdimensionalen Fassung über alle Pfade summiert) wendet **Backpropagation** (Linnainmaa, Masterarbeit 1970, publiziert [@linnainmaa1976autodiff]; Werbos [@werbos1974backprop]; Rumelhart et al. [@rumelhart1986backprop]) rückwärts durch alle Schichten eines neuronalen Netzes an:

- **Elementare Ableitungen für [Vorlesung 07](/07-neuronale-netze/):**
  - **Lineare Schicht ($z = w \cdot x + b$):** $\frac{\partial z}{\partial w} = x$, $\quad \frac{\partial z}{\partial b} = 1$, $\quad \frac{\partial z}{\partial x} = w$. *(Das Fehlersignal für Gewicht $w$ ist also direkt proportional zur Stärke seines Eingangs $x$; der Bias $b$ erhält das unskalierte Signal.)*
  - **ReLU-Aktivierung ($a = \max(0, z)$):** $\frac{da}{dz} = 1$ für $z > 0$ und $\frac{da}{dz} = 0$ für $z < 0$. *(Aktive Neuronen reichen den Gradienten ungedämpft durch; negative Neuronen sperren ihn ab.)*
  - **Sigmoid-Aktivierung ($a = \sigma(z) = \frac{1}{1 + e^{-z}}$):** $\frac{da}{dz} = \sigma(z)\cdot\bigl(1 - \sigma(z)\bigr) \in (0,\, 0{,}25]$. *(Weil der Maximalwert nur $0{,}25$ beträgt, schrumpft das Produkt über viele Schichten exponentiell gegen Null: **Vanishing Gradients**.)*

- **Softmax für $K$ Klassen (und Next-Token Prediction):** Wandelt einen beliebigen Logit-Vektor $z \in \mathbb{R}^K$ in eine gültige Wahrscheinlichkeitsverteilung ($\sum_{k=1}^K \hat{p}_k = 1$, $\hat{p}_k > 0$) um:
  $$\text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$
  *So liest sich die Formel:* Die Exponentialfunktion $e^{z_k}$ macht jeden (auch negativen) Rohwert strikt positiv und vergrößert Abstände zwischen starken und schwachen Scores deutlich. Die anschließende Division durch die Summe über alle $K$ Klassen normiert die Werte so, daß sie sich exakt zu $1$ (100 %) addieren.

---

## Woche 8: Diskrete 2D-Faltung und Ausgabegrößen im CNN

Für ein Einkanal-Bild $I \in \mathbb{R}^{H_{\text{ein}} \times W_{\text{ein}}}$ und einen quadratischen Filterkern $K \in \mathbb{R}^{k \times k}$ berechnet eine `nn.Conv2d`-Schicht in einem **Convolutional Neural Network (CNN)** aus [Vorlesung 08](/08-computer-vision-cnn/) an jeder Zielposition $(r, c)$ das verschobene Skalarprodukt (in Deep-Learning-Bibliotheken ohne Spiegelung des Kerns, formal also die **2D-Kreuzkorrelation**):

$$Z_{r, c} = b + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I_{\,r \cdot s + u,\, c \cdot s + v} \cdot K_{u, v}$$

*So liest sich die Formel:* Der $k \times k$-Filterkern $K$ (Indizes $u, v$) wird mit Schrittweite (*Stride*) $s$ an die Bildstelle $(r \cdot s,\, c \cdot s)$ geschoben, dort pixelweise mit dem Bildausschnitt multipliziert, aufsummiert und um einen lernbaren Versatz (*Bias*) $b$ ergänzt. Hohe Werte $Z_{r,c}$ entstehen genau dort, wo das Bildmuster zum Filter (z. B. einer Kante) paßt.

Bei Eingabegröße $H_{\text{ein}} \times W_{\text{ein}}$, Kernelgröße $k$, Null-Rand (*Padding*) $p$, Schrittweite $s$ sowie $C_{\text{ein}}$ Eingabe- und $C_{\text{aus}}$ Ausgabekanälen gelten:

$$H_{\text{aus}} = \left\lfloor \frac{H_{\text{ein}} + 2p - k}{s} \right\rfloor + 1, \qquad \text{Parameterzahl (}\texttt{nn.Conv2d}\text{): } \bigl(C_{\text{ein}} \cdot k^2 + 1\bigr) \cdot C_{\text{aus}}$$

*So lesen sich die Formeln:* Der Rand $p$ vergrößert die Bildhöhe auf beiden Seiten um insgesamt $2p$; da der Filter $k$ Pixel breit ist, bleiben $H_{\text{ein}} + 2p - k$ Verschiebeschritte übrig, geteilt durch die Sprungweite $s$ (abgerundet mit $\lfloor \cdot \rfloor$) plus $1$ für die Startposition (analog für $W_{\text{aus}}$). Jeder der $C_{\text{aus}}$ Ausgabefilter blickt durch alle $C_{\text{ein}}$ Eingabekanäle hindurch und besitzt daher $C_{\text{ein}} \cdot k^2$ Gewichte plus $1$ Bias-Wert.

---

## Woche 9: Shapley-Formel, Grad-CAM und Fairness-Unmöglichkeitstheorem

1. **Shapley-Wert (Shapley [@shapley1953value]; *SHapley Additive exPlanations*, SHAP, Lundberg & Lee [@lundberg2017shap]):** Für eine Menge $P = \{1, \dots, p\}$ von Merkmalen mißt $\phi_j(x)$ den fairen, gewichteten mittleren Grenzbeitrag des Merkmals $j$ über alle Teilmengen (*Koalitionen*) $S \subseteq P \setminus \{j\}$:

$$
\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\Bigl(v\bigl(S \cup \{j\}\bigr) - v(S)\Bigr), \qquad \text{mit } \quad f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)
$$

*So liest sich die Formel:* Die Differenz $v(S \cup \{j\}) - v(S)$ mißt den reinen **Grenzbeitrag**, den Merkmal $j$ beim Hinzutreten zur bereits vorhandenen Merkmalsgruppe $S$ zur erwarteten Modellausgabe $v(\cdot)$ beiträgt. Der Bruch $\frac{|S|!\,(p - |S| - 1)!}{p!}$ ist der exakte Anteil unter allen $p!$ möglichen Eintrittsreihenfolgen, bei denen zuerst die $|S|$ Merkmale aus $S$, dann $j$ und schließlich die übrigen $p - |S| - 1$ Merkmale erscheinen. Durch diese spieltheoretische Gewichtung garantiert die rechte Gleichung, daß die Einzelbeiträge $\phi_j(x)$ ausgehend vom Basiswert $\phi_0 = \mathbb{E}[f(X)]$ (mittlere Vorhersage über den Datensatz) lückenlos die konkrete Einzelvorhersage $f(x)$ ergeben.

2. **Grad-CAM (*Gradient-weighted Class Activation Mapping*, Selvaraju et al. [@selvaraju2017gradcam]):** Für eine Zielklasse $c$ (Logit $y^c$ vor Softmax) und die $K$ Merkmalskarten $A^k \in \mathbb{R}^{U \times V}$ der letzten Faltungsschicht:

$$
\alpha_k^c = \frac{1}{U \cdot V} \sum_{u=1}^{U} \sum_{v=1}^{V} \frac{\partial y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)
$$

*So lesen sich die Formeln:* Links mittelt $\alpha_k^c$ den Gradienten der Zielklasse $c$ über alle $U \cdot V$ räumlichen Positionen von Merkmalskarte $A^k$; ein großes positives $\alpha_k^c$ bedeutet, daß Karte $k$ stark für Klasse $c$ spricht. Rechts werden alle $K$ Merkmalskarten mit ihren Wichtigkeitsgewichten $\alpha_k^c$ überlagert, und $\text{ReLU}(\cdot) = \max(0, \cdot)$ blendet negative Anteile aus, so daß eine grobe räumliche Heatmap ausschließlich jener Bildregionen entsteht, die *für* Klasse $c$ sprechen.

3. **Identität hinter dem Unmöglichkeitstheorem (Chouldechova [@chouldechova2017fair]):** Zwischen Basisrate $\pi = P(Y = 1)$, Falsch-Positiv-Rate $\text{FPR}$, Richtig-Positiv-Rate $\text{TPR}$ und positivem Vorhersagewert $\text{PPV} = P(Y = 1 \mid \hat{Y} = 1)$ (bei Entscheidungsschwelle $\tau$) gilt algebraisch exakt:

$$
\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}
$$

*So liest sich die Formel:* Die Falsch-Positiv-Rate ist zwingend das Produkt dreier Größen: der **Gruppen-Basisraten-Odds** $\frac{\pi}{1-\pi}$, dem **Fehler-zu-Treffer-Verhältnis** unter den positiven Vorhersagen $\frac{1-\text{PPV}}{\text{PPV}}$ und der **Entdeckungsquote** $\text{TPR}$. Unterscheiden sich die Basisraten zweier Gruppen ($\pi_A \neq \pi_B$) bei einem nicht-perfekten Klassifikator, zwingt diese Gleichung dazu, daß gleiche Kalibrierung ($\text{PPV}_A = \text{PPV}_B$) und gleiche Fehlerraten ($\text{TPR}_A = \text{TPR}_B$ sowie $\text{FPR}_A = \text{FPR}_B$) nicht gleichzeitig gelten können.

---

## Woche 10–11: Informationstheorie, Attention & Landau-Notation

In [Vorlesung 10](/10-sequenzen-transformer-llm/) und [11](/11-generative-ai-praxis/) verbinden drei mathematische Werkzeuge große Sprachmodelle (**Large Language Models, LLMs**) direkt mit der Kernthese des Kurses (Kompression) sowie mit ihren realen Rechengrenzen:

### 1. Entropie, Kreuzentropie und KL-Divergenz

Für eine wahre diskrete Verteilung $P$ und eine Modellverteilung $Q$ über das Vokabular $\mathcal{V}$ gelten (Shannon [@shannon1948entropy]; Kullback & Leibler [@kullback1951kl]):

- **Entropie $H(P)$:** Minimal nötige durchschnittliche Bit- bzw. Nat-Zahl ($\log_2$ liefert Bit wie in [Vorlesung 10](/10-sequenzen-transformer-llm/), der natürliche Logarithmus $\ln$ liefert Nat wie in PyTorch), um Ereignisse aus $P$ verlustfrei zu kodieren:
  $$H(P) = -\sum_{v \in \mathcal{V}} P(v) \log P(v)$$
  *So liest sich die Formel:* Der Term $-\log P(v)$ ist der **Überraschungsgehalt** eines Ereignisses (seltene Wörter haben kleines $P(v)$, also großes $-\log P(v)$ und benötigen längere Codes). Die Entropie mittelt diesen Überraschungsgehalt gewichtet mit der tatsächlichen Häufigkeit $P(v)$.

- **Kreuzentropie $H(P, Q)$:** Tatsächlicher mittlerer Kodierungsaufwand, wenn Daten aus der wahren Welt $P$ mit den geschätzten Wahrscheinlichkeiten des Modells $Q$ kodiert werden:
  $$H(P, Q) = -\sum_{v \in \mathcal{V}} P(v) \log Q(v) = H(P) + D_{\text{KL}}(P \,\|\, Q)$$
  *So liest sich die Formel:* Im Vergleich zur Entropie bleibt die wahre Häufigkeit $P(v)$ als Gewicht erhalten, doch die Codelänge $-\log Q(v)$ stammt nun aus dem Modell $Q$. Die Zerlegung rechts zeigt, daß dieser Aufwand stets aus der unvermeidbaren Grundunsicherheit $H(P)$ plus dem Modellfehler $D_{\text{KL}}(P \| Q)$ besteht.

- **Kullback-Leibler-Divergenz (KL-Divergenz):** Der *Mehr-Aufwand* (die Asymmetrie beachten: $D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$), der entsteht, weil $Q$ von $P$ abweicht:
  $$D_{\text{KL}}(P \,\|\, Q) = \sum_{v \in \mathcal{V}} P(v) \log \frac{P(v)}{Q(v)} \ge 0$$
  *So liest sich die Formel:* Das Verhältnis $\frac{P(v)}{Q(v)}$ vergleicht wahre und geschätzte Wahrscheinlichkeit je Token; stimmen beide Verteilungen überall exakt überein ($Q = P$), wird $\log(1) = 0$ und damit $D_{\text{KL}}(P \| Q) = 0$. Da $H(P)$ fest durch die Sprache vorgegeben ist, minimiert das **Next-Token-Pre-Training** (Kreuzentropie-Verlust) exakt die KL-Divergenz zwischen Sprachmodell und wahrer Textverteilung. In [Vorlesung 13](/13-reinforcement-learning/) taucht dieselbe KL-Divergenz erneut auf: als „Gummiband“ $\beta \cdot D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$, damit sich ein Sprachmodell beim **Reinforcement Learning from Human Feedback (RLHF)** oder GRPO-Training nicht zu weit von seinem Sprachwissen entfernt.

### 2. Scaled Dot-Product Self-Attention & Temperatur

Für eine Eingabesequenz aus $n$ Token-Vektoren $X \in \mathbb{R}^{n \times d_{\text{model}}}$ erzeugt jeder Attention-Kopf drei Projektionen $Q = X W_Q$ (*Query*), $K = X W_K$ (*Key*) und $V = X W_V$ (*Value*, jeweils $\in \mathbb{R}^{n \times d_k}$) und berechnet (Vaswani et al. [@vaswani2017attention]):

$$\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

*So liest sich die Formel Schritt für Schritt von innen nach außen:*

1. **$Q K^\top \in \mathbb{R}^{n \times n}$:** Bildet das Skalarprodukt jedes Suchvektors (*Query*) mit jedem Schlüssel (*Key*) und liefert eine $n \times n$-Ähnlichkeitsmatrix aller Token-Paare.
2. **$/\,\sqrt{d_k}$:** Hält die Streuung der Rohscores stabil, unabhängig von der Kopfdimension $d_k$.
3. **$+ M$:** Addiert die kausale Maske, die künftige Positionen mit $-\infty$ unzugänglich macht.
4. **$\text{Softmax}(\dots) \cdot V$:** Normiert jede Zeile auf positive Aufmerksamkeitsgewichte mit Summe $1$ und bildet damit eine gewichtete Mischung der zugehörigen Inhaltsvektoren $V$.

:::vertiefung{title="Warum die Skalierung durch √dₖ, die kausale Maske M und die Temperatur T nötig sind"}
- **Skalierung $\frac{1}{\sqrt{d_k}}$:** Sind die Komponenten von $q$ und $k$ unabhängig mit Mittelwert $0$ und Varianz $1$, wächst die Varianz des Skalarprodukts $q^\top k = \sum_{r=1}^{d_k} q_r k_r$ linear mit $d_k$ (die Standardabweichung also mit $\sqrt{d_k}$). Ohne Teilung durch $\sqrt{d_k}$ treiben große Zahlen die Softmax-Funktion in gesättigte Bereiche nahe $0$ und $1$, in denen die Gradienten verschwinden.
- **Kausale Maske $M \in \mathbb{R}^{n \times n}$:** Für Decoder-LLMs gilt $M_{i,j} = 0$ für $j \le i$ (Vergangenheit und Gegenwart) und $M_{i,j} = -\infty$ für $j > i$ (Zukunft), so daß $e^{-\infty} = 0$ jedes „Spicken“ auf künftige Tokens verhindert.
- **Temperatur-Skalierung beim Sampling:** Vor dem Softmax teilt das LLM die Logits durch $T > 0$: $P_T(v) = \text{Softmax}(z / T)_v$. Für $T \to 0^+$ spreizt $z/T$ die Abstände extrem, so daß alle Masse auf das wahrscheinlichste Token fällt (*Greedy Decoding*); für $T > 1$ schrumpfen die Abstände und die Verteilung wird flacher und kreativer.
:::

### 3. Landau-Notation (Asymptotische Komplexität)

Um Rechenzeit und Speicherbedarf von Algorithmen unabhängig von konkreter Hardware zu vergleichen, nutzt die Informatik die **Landau-Notation** (Groß-$\mathcal{O}$, nach Bachmann und Landau in der modernen Informatik-Konvention von Knuth [@knuth1976bigomicron]):

$$f(n) = \mathcal{O}\bigl(g(n)\bigr) \quad \Longleftrightarrow \quad \exists\, c > 0,\; n_0 \in \mathbb{N} \text{ mit } 0 \le f(n) \le c \cdot g(n) \text{ für alle } n \ge n_0$$

*So liest sich die Formel:* Eine Funktion $f(n)$ wächst für große Eingaben $n$ (ab einer Grenze $n_0$) **höchstens so schnell** wie ein konstantes Vielfaches $c$ der Vergleichsfunktion $g(n)$. Bewußt weggelassen werden **konstante Vorfaktoren** und **kleinere Terme** (so fällt etwa $3n^2 + 50n + 12$ kompakt in $\mathcal{O}(n^2)$), weil bei wachsendem $n$ allein der dominierende Wachstumsterm über die Skalierbarkeit entscheidet.

| Komplexitätsklasse | Bedeutung | Effekt bei Verdopplung ($n \to 2n$) | Konkreter Einsatz im Kurs |
|---|---|---|---|
| **$\mathcal{O}(1)$** | Konstant (unabhängig von $n$) | $1\times$ (bleibt gleich) | Inferenz-Zustandsspeicher eines RNN/LSTM; sequentielle Trainingstiefe eines Transformers ([VL&nbsp;10](/10-sequenzen-transformer-llm/)) |
| **$\mathcal{O}(\log n)$** | Logarithmisch | $+1$ Zusatzschritt | Binärsuche; Pfadlänge in einem balancierten Entscheidungsbaum ([VL&nbsp;05](/05-ueberwachtes-lernen-klassifikation/)) |
| **$\mathcal{O}(n)$** | Linear | $2\times$ (doppelt so viel) | RNN-/LSTM-Inferenzlaufzeit; wachsender KV-Cache-Speicher im Transformer ([VL&nbsp;10](/10-sequenzen-transformer-llm/)); eine Gradient-Descent-Epoche ($\mathcal{O}(np)$, [VL&nbsp;04](/04-ueberwachtes-lernen-regression/)) |
| **$\mathcal{O}(n \log n)$** | Quasilinear | knapp über $2\times$ | Sortieren von Merkmalswerten beim Bau klassischer Entscheidungsbäume |
| **$\mathcal{O}(n^2)$** | Quadratisch | **$4\times$** (viermal so viel) | Self-Attention-Matrix $Q K^\top$ bei Sequenzlänge $n$ ([VL&nbsp;10](/10-sequenzen-transformer-llm/)); ungekürzte Multi-Turn-Tokenkosten eines Agenten ($\propto k^2$, [VL&nbsp;12](/12-agentic-ai/)) |
| **$\mathcal{O}(2^p)$** | Exponentiell | verdoppelt sich schon bei **$p \to p + 1$** | Exakte Shapley-Werte über alle $2^p$ Merkmalsteilmengen ([VL&nbsp;09](/09-explainable-ai-fairness/)); deshalb braucht die Praxis schnelle Verfahren wie `TreeSHAP` |

*Wichtige Praxis-Warnung:* Weil $\mathcal{O}(\cdot)$ konstante Faktoren und **Hardware-Parallelität** ausblendet, ist ein Verfahren mit kleinerer $\mathcal{O}$-Klasse nicht in jeder Situation schneller. Genau deshalb schlägt der Transformer beim Training das serielle $\mathcal{O}(n)$-RNN (er rechnet alle $n$ Positionen parallel auf tausenden GPU-Kernen in Tiefe $\mathcal{O}(1)$), zahlt aber bei sehr langen Texten während der Inferenz dennoch den vollen quadratischen Preis $\mathcal{O}(n^2)$ ([Vorlesung 10](/10-sequenzen-transformer-llm/)).

---

## Woche 12: Zuverlässigkeit mehrstufiger Agenten (`pass@k` vs. `pass^k`)

In [Vorlesung 12](/12-agentic-ai/) (sowie vertieft in [Anhang E2](/anhang-e2-productionalizing-agents/)) bewerten wir stochastische Agenten über $k$ unabhängige Wiederholungen derselben Aufgabe [@anthropic2026evals]. Besitzt ein einzelner Lauf die Erfolgswahrscheinlichkeit $p \in [0, 1]$, unterscheiden wir zwei komplementäre Zuverlässigkeitsmaße:

$$\text{pass@}k = 1 - (1 - p)^k \quad \text{(mindestens 1 Erfolg in } k \text{ Versuchen)}, \qquad \text{pass}^k = p^k \quad \text{(alle } k \text{ Versuche fehlerfrei)}$$

*So entstehen beide Formeln:*

- **`pass@k` (Gegenereignis-Logik):** Ein einzelner Lauf scheitert mit Wahrscheinlichkeit $1 - p$. Bei $k$ unabhängigen Läufen scheitern *alle* $k$ Versuche gleichzeitig mit Wahrscheinlichkeit $(1 - p)^k$. Das Gegenereignis $1 - (1 - p)^k$ ist genau die Chance auf mindestens einen Treffer. Sie wächst mit $k$ rasch gegen $1$ (bei $p = 0{,}85$ und $k = 3$ bereits 99,7 %) und paßt zu Szenarien, in denen ein Mensch oder ein Compiler das beste Ergebnis auswählt.
- **`pass^k` (Produktregel):** Sollen alle $k$ Läufe hintereinander fehlerfrei bleiben, multiplizieren sich die Einzelchancen direkt zu $p \cdot p \cdots p = p^k$. Diese Kurve fällt exponentiell ab (bei $p = 0{,}85$ und $k = 3$ auf 61,4 %, bei $k = 5$ auf 44,4 %) und ist das maßgebliche Kriterium für verläßliche produktive Workflows.

---

## Woche 13: Markov-Entscheidungsprozesse, Bellman-Gleichung, PPO & GRPO

In [Vorlesung 13](/13-reinforcement-learning/) lernt ein Agent durch Interaktion in einem **Markov-Entscheidungsprozeß (MDP)** $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ (Bellman [@bellman1957dp]; Sutton & Barto [@sutton2018rl]), bestehend aus Zustandsraum $\mathcal{S}$, Aktionsraum $\mathcal{A}$, Übergangswahrscheinlichkeiten $P$, Belohnungsfunktion $R$ und Diskontierungsfaktor $\gamma$:

- **Diskontierte Rückkehr (Return):** Summe aller künftigen Belohnungen ab Zeitschritt $t$:
  $$G_t = \sum_{k=0}^{\infty} \gamma^k \, R_{t+k+1} \qquad \Bigl(\text{bei endlichen Episoden bis Schritt } T\text{: } G_t = \sum_{k=0}^{T - t - 1} \gamma^k \, R_{t+k+1}\Bigr)$$
  *So liest sich die Formel:* Der Faktor $\gamma \in [0, 1)$ (bzw. $\gamma \in [0, 1]$ bei endlichen Episoden) gewichtet künftige Belohnungen mit jedem Schritt exponentiell schwächer ($\gamma^0 = 1$, $\gamma^1 = \gamma$, $\gamma^2, \dots$). Bei $\gamma = 0$ zählt nur der sofortige Gewinn (*kurzsichtig*); für $\gamma \to 1$ berücksichtigt der Agent auch weit entfernte Folgen.

- **Bellman-Optimalitätsgleichung für den Aktionswert $Q^*(s, a)$ und Q-Learning:**
  $$Q^*(s, a) = \mathbb{E}\!\left[R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q^*(S_{t+1}, a') \,\middle|\, S_t = s, A_t = a\right]$$
  *So liest sich die Formel:* Der optimale Gesamtwert einer Aktion $a$ im Zustand $s$ zerlegt sich rekursiv in zwei Teile: die erwartete sofortige Belohnung $R_{t+1}$ plus den mit $\gamma$ abdiskontierten Bestwert $\max_{a'} Q^*(S_{t+1}, a')$, den der Agent ab dem Folgezustand $S_{t+1}$ erzielen kann.
  **Q-Learning** (Watkins & Dayan [@watkins1992qlearning]) nähert genau diese Gleichung iterativ mit Schrittweite/Lernrate $\alpha \in (0, 1]$ an:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \underbrace{\Bigl(r + \gamma \max_{a'} Q(s', a') - Q(s, a)\Bigr)}_{\text{TD-Fehler } \delta_t}$$
  *Erklärung:* Der *Temporal-Difference-Fehler* $\delta_t$ vergleicht die neu beobachtete Zielschätzung $r + \gamma \max_{a'} Q(s', a')$ mit dem bisherigen Tabellenwert $Q(s, a)$. War das Ergebnis besser als erwartet ($\delta_t > 0$), wird $Q(s, a)$ um den Anteil $\alpha$ nach oben korrigiert; war es schlechter ($\delta_t < 0$), sinkt der Wert.

- **Proximal Policy Optimization (PPO-Clipping, Schulman et al. [@schulman2017ppo]):** Statt über eine Wertetabelle optimieren Policy-Gradient-Verfahren die Politik $\pi_\theta(a \mid s)$ direkt:
  $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \Bigl[\min\!\bigl(r_t(\theta)\hat{A}_t,\; \text{clip}\bigl(r_t(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon\bigr)\hat{A}_t\bigr)\Bigr], \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{alt}}}(a_t \mid s_t)}$$
  *So liest sich die Formel:* Das Wahrscheinlichkeitsverhältnis $r_t(\theta)$ mißt, wie stark die neue Politik eine Aktion häufiger ($r_t > 1$) oder seltener ($r_t < 1$) wählt als die alte. Der geschätzte Vorteil $\hat{A}_t$ zeigt an, ob die Aktion besser ($\hat{A}_t > 0$) oder schlechter ($\hat{A}_t < 0$) als der Durchschnitt war. Die Funktion $\text{clip}(\cdot, 1-\varepsilon, 1+\varepsilon)$ (typisch $\varepsilon = 0{,}2$) kappt zu große Politiksprünge, und das äußere $\min(\cdot)$ wählt konservativ stets die pessimistischere Schranke, damit das Training nicht durch zu große Updates kollabiert.

- **Group Relative Policy Optimization (GRPO-Gruppenvorteil, Shao et al. [@shao2024deepseekmath]):** Bei GRPO entfällt das speicherintensive Critic-Netz. Für denselben Prompt werden $G$ vollständige Antworten $\{o_1, \dots, o_G\}$ mit Verifier-Belohnungen $\{r_1, \dots, r_G\}$ erzeugt und relativ zur Gruppe normiert:
  $$A_i = \frac{r_i - \mu_r}{\sigma_r + \varepsilon} \qquad \text{mit } \quad \mu_r = \text{mean}(r_1, \dots, r_G), \quad \sigma_r = \text{std}(r_1, \dots, r_G)$$
  *So liest sich die Formel:* Es handelt sich exakt um den **z-Score aus Woche 3**, angewendet auf die $G$ Belohnungen derselben Antwortgruppe. Antworten über dem Gruppendurchschnitt erhalten $A_i > 0$ (ihre Token-Wahrscheinlichkeiten werden verstärkt), schwächere Antworten $A_i < 0$ (sie werden gedämpft), stets gebremst durch den KL-Strafterm zur Referenz-Policy $\pi_{\text{ref}}$. Die winzige Stabilitätskonstante $\varepsilon > 0$ (z. B. $10^{-8}$, klar zu unterscheiden vom PPO-Clipping-$\varepsilon \approx 0{,}2$) verhindert eine Division durch Null. Zugleich erklärt die Formel die **GRPO-Null-Varianz-Falle**: Sind alle $G$ Antworten gleichzeitig richtig oder gleichzeitig falsch, gilt $r_i = \mu_r$ und $\sigma_r = 0$, also $A_i = 0$ für alle $i$ (kein Lernsignal).

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Geprüfte Open-Access-Lernressourcen für Mathematik im ML

- **Deisenroth, Faisal & Ong: *Mathematics for Machine Learning* (Open-Access-PDF):** Der weltweit bewährte Begleiter für Lineare Algebra, Analysis, Wahrscheinlichkeitsrechnung und Optimierung mit direktem Bezug zu ML-Algorithmen: [mml-book.com](https://mml-book.com/) [@deisenroth2020mml].
- **3Blue1Brown: *Essence of Linear Algebra* & *Essence of Calculus* (YouTube / Webseite):** Visuell herausragende Intuition zu Vektoren, Matrizen, Eigenwerten, Ableitungen und dem Satz von Bayes: [3blue1brown.com](https://www.3blue1brown.com/).
- **Seeing Theory (Brown University):** Interaktive Web-Visualisierungen zu bedingter Wahrscheinlichkeit, Verteilungen und statistischer Inferenz: [seeing-theory.brown.edu](https://seeing-theory.brown.edu/).
- **Khan Academy (Statistik & Lineare Algebra):** Kostenfreie, kleinschrittige Übungsaufgaben zum gezielten Auffrischen einzelner Lücken: [khanacademy.org](https://www.khanacademy.org/).
