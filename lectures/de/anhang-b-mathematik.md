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

*(Wird parallel zu den weiteren Vorlesungen ausgebaut.)*
