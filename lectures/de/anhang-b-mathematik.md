---
id: "B"
order: 15
act: 5
title: "Mathematischer Werkzeugkasten"
subtitle: "Einführung & Vertiefung der nötigen Mathematik nach Vorlesungswoche"
leitfrage: "Welche mathematischen Grundbegriffe helfen wirklich beim Verständnis von Machine Learning, und wo werden sie zuerst gebraucht?"
duration: "Referenz"
hasSlides: false
status: "planned"
---

## Übersicht und Relevanz

> *Dieser Anhang befindet sich im Aufbau. Er enthält sowohl eine kompakte Einführung als auch optionale Vertiefungen zu den mathematischen Grundlagen des Kurses, geordnet nach der Woche ihrer ersten Verwendung, plus Links zu weiterführendem Material.*

## Kompakt-Einstieg (nach Vorlesungswoche)

- **Woche 2:** Lage- und Streuungsparameter (Mittelwert, Median, Varianz, Standardabweichung, Korrelation)
- **Woche 3:** Vektoren, Distanzen (Euklidische Distanz, Kosinus-Ähnlichkeit)
- **Woche 4:** Funktionen, Ableitungen, Gradienten und Verlustfunktionen
- **Woche 6:** Bedingte Wahrscheinlichkeit und Satz von Bayes
- **Woche 7–10:** Matrizenmultiplikation, Kettenregel, Softmax und Skalarprodukt-Attention
- **Woche 9:** Kooperative Spieltheorie (Shapley-Werte) und Satz der bedingten Fairness-Unvereinbarkeit

## Vertiefung & Weiterführende Links

### Woche 7: Die Kettenregel der Differentialrechnung (Grundlage der Backpropagation)

Wenn eine Ausgangsgröße $y = f(g(x))$ über eine Zwischenstufe $u = g(x)$ von einer Eingangsgröße $x$ abhängt, beschreibt die **Kettenregel** (erstmals **1676** von **Gottfried Wilhelm Leibniz** formuliert [@leibniz1676chainrule]), wie empfindlich $y$ auf eine kleine Änderung von $x$ reagiert: Die Einzelsteigungen der Stufen werden miteinander **multipliziert**:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx} \qquad \text{bzw. in Funktionsschreibweise} \qquad \bigl(f(g(x))\bigr)' = f'(g(x)) \cdot g'(x)$$

- **Elementare Ableitungen für Vorlesung 07:**
  - **Lineare Schicht ($z = w \cdot x + b$):** $\frac{\partial z}{\partial w} = x$, $\quad \frac{\partial z}{\partial b} = 1$, $\quad \frac{\partial z}{\partial x} = w$.
  - **ReLU-Aktivierung ($a = \max(0, z)$):** $\frac{da}{dz} = 1$ für $z > 0$ und $\frac{da}{dz} = 0$ für $z < 0$.
  - **Sigmoid-Aktivierung ($a = \sigma(z) = \frac{1}{1 + e^{-z}}$):** $\frac{da}{dz} = \sigma(z)\cdot\bigl(1 - \sigma(z)\bigr) \in (0,\, 0{,}25]$.

### Woche 8: Diskrete 2D-Faltung (Kreuzkorrelation) und Ausgabegrößen im CNN

Für ein Einkanal-Bild $I \in \mathbb{R}^{H \times W}$ und einen Filterkern $K \in \mathbb{R}^{k \times k}$ berechnet eine `Conv2d`-Schicht an jeder Zielposition $(r, c)$ das verschobene Skalarprodukt (in Deep-Learning-Bibliotheken ohne Spiegelung des Kerns, formal also die **2D-Kreuzkorrelation**):

$$Z_{r, c} = b + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I_{\,r \cdot s + u,\, c \cdot s + v} \cdot K_{u, v}$$

Bei Eingabegröße $H_{\text{ein}} \times W_{\text{ein}}$, Kernelgröße $k$, Null-Rand (*Padding*) $p$ und Schrittweite (*Stride*) $s$ beträgt die räumliche Ausgabegröße:

$$H_{\text{aus}} = \left\lfloor \frac{H_{\text{ein}} + 2p - k}{s} \right\rfloor + 1, \qquad \text{Parameterzahl (`Conv2d`): } \bigl(C_{\text{ein}} \cdot k^2 + 1\bigr) \cdot C_{\text{aus}}$$

### Woche 9: Shapley-Formel, Grad-CAM und das Unmöglichkeitstheorem der Gruppen-Fairness

1. **Shapley-Wert (Shapley, 1953 [@shapley1953value]; SHAP, Lundberg & Lee, 2017 [@lundberg2017shap]):** Für eine Menge $P = \{1, \dots, p\}$ von Merkmalen mißt $\phi_j(x)$ den gewichteten durchschnittlichen Grenzbeitrag des Merkmals $j$ über alle Teilmengen (*Koalitionen*) $S \subseteq P \setminus \{j\}$:

$$
\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\Bigl(v\bigl(S \cup \{j\}\bigr) - v(S)\Bigr), \qquad \text{mit } \quad f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)
$$

2. **Grad-CAM (Selvaraju et al., 2017 [@selvaraju2017gradcam]):** Für Zielklasse $c$ (Logit $y^c$ vor Softmax) und die $K$ Merkmalskarten $A^k \in \mathbb{R}^{U \times V}$ der letzten Faltungsschicht:

$$
\alpha_k^c = \frac{1}{U \cdot V} \sum_{u=1}^{U} \sum_{v=1}^{V} \frac{\partial y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)
$$

3. **Identität hinter dem Unmöglichkeitstheorem (Chouldechova, 2017 [@chouldechova2017fair]):** Zwischen Basisrate $\pi = P(Y = 1)$, Falsch-Positiv-Rate $\text{FPR}$, Richtig-Positiv-Rate $\text{TPR}$ und positivem Vorhersagewert $\text{PPV} = P(Y = 1 \mid \hat{Y} = 1)$ (bei Entscheidungsschwelle $\tau$) gilt exakt:

$$
\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}
$$

Unterscheiden sich die Basisraten zweier Gruppen ($\pi_A \neq \pi_B$) bei einem nicht-perfekten Klassifikator, können gleiche Kalibrierung ($\text{PPV}_A = \text{PPV}_B$) und gleiche Fehlerraten ($\text{TPR}_A = \text{TPR}_B$ sowie $\text{FPR}_A = \text{FPR}_B$) algebraisch nicht gleichzeitig gelten.

*(Wird parallel zu den weiteren Vorlesungen ausgebaut.)*
