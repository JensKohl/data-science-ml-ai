# Bestandsaufnahme, Kritik & Primärquellen: Vorlesung 07 (Neuronale Netze & Deep Learning Grundlagen)

## 1. Gesichertes Ausgangsmaterial (`original_material/`)
- `Vorlesung 08 - Grundlagen überwachtes Lernen (Bilddaten)-v2.pptx` (77 Folien):
  - **Folien 05–09:** Motivation Neuronale Netze vs. klassisches ML, Regression vs. Klassifikation, grafische Darstellung Input / Hidden / Output Layer, Universal Approximation Theorem (Lippmann 1987 & Cybenko 1989), Detailaufbau eines Neurons/Perzeptrons mit Gewichten $w_i$, Bias $b$ und Aktivierungsfunktionen ReLU (Nair & Hinton 2010), Sigmoid, Softmax sowie explizite Abgrenzung zum biologischen Gehirn.
  - **Folie 13–14:** 4-Schritte-Trainingszyklus (Forward Pass → Verlustberechnung → Backpropagation → Gewichts-Update), Definition von Batch & Epoche sowie Browser-Demos (`playground.tensorflow.org`).
  - **Folien 49–55:** Fully-Connected / Dense Layers und Ausgabeschicht (Sigmoid für binäre vs. Softmax für Mehrklassen-Klassifikation).
  - **Folien 58–69:** Hyperparameter des Trainings (Batch Size, Epochen, Optimizer [Adam / RMSprop], Learning Rate & Learning Rate Decay, Verlustfunktionen, Early Stopping & Model Checkpointing, Visualisierung von Trainings- vs. Validierungskurve).
  - **Folien 75–77 (Backup):** Trainingsablauf mit historischen Quellen zu Gradient Descent & Backpropagation (Linnainmaa 1970, Werbos 1981), Gradient-Descent-Skizze sowie Skalierungsvergleich.
- **Strikte Trennung VL 07 vs. VL 08 (0 % CNN in VL 07!):** Sämtliche Bild-/CNN-Inhalte (Folien 04, 10–12, 15–48, `V08_CNN_mit_Fashion_MNIST.ipynb`, `V08_und_V09_CNN_and_Transfer_Learning_Malaria.ipynb`) bleiben zu 100 % in **Vorlesung 08**. Vorlesung 07 behandelt ausschließlich allgemeine Neuronale Netze (Multi-Layer Perceptrons / Feedforward-Netze) und Deep-Learning-Grundlagen in **PyTorch**.

## 2. Kritik & fachliche Bewertung des Ausgangsmaterials (1–5)

| Kriterium | Bewertung | Konkreter Befund & Verbesserungshebel für VL 07 |
|---|---:|---|
| **Korrektheit** | 3,0 / 5 | (1) `image8.png` auf Folie 09 & 55 zeigt $\tanh(z) \in (-1, 1)$, stand aber bei *Sigmoid* bzw. *Softmax*. (2) Folie 09 nennt „begrenzte Wertemenge (0 bis 1)" als allgemeine Regel (widerspricht ReLU). (3) Folie 60 schreibt „Testen" statt „Training". (4) Backup-Folie 76 zieht $\eta \cdot w$ statt $\eta \cdot \frac{\partial \mathcal{L}}{\partial w}$ ab. (5) Historische Priorität aller Kernverfahren wird gegen Jürgen Schmidhubers *Annotated History* (2022) geprüft (Ivakhnenko & Lapa 1965, Fukushima 1969, Linnainmaa 1970 / Werbos 1974 / Rumelhart et al. 1986, Hanson 1990 / Hinton et al. 2012 / Srivastava et al. 2014, Srivastava/Greff/Schmidhuber 2015 Highway Networks / He et al. 2016 ResNet). |
| **Aktualität** | 3,0 / 5 | Umstellung von TensorFlow/Keras auf **PyTorch** (`nn.Module`, `DataLoader`, 5-Schritte-Training-Loop, `AdamW`); Ergänzung von **Dropout**, **GELU**, **Weight Decay** und systematischen Deep-Learning-Fallstricken (Vanishing Gradients, Dead ReLUs, fehlende Eingabeskalierung). Michael Nielsens Online-Buch (vom Autor im Nov. 2026 offline genommen) wird durch **Simon Prince (2023, `udlbook.com`)** und **Zhang et al. (2023, `d2l.ai`)** ersetzt. |
| **Didaktische Klarheit** | 3,5 / 5 | Explizite Brücke aus VL 05 (*Ein Neuron mit Sigmoid = Logistische Regression!*), XOR-Problem (Minsky & Papert 1969) als anschaulicher Beweis für die Notwendigkeit von Schichten + Nicht-Linearität sowie klare Differenzierung *Wann Baum-Ensemble (VL 05) vs. Neuronales Netz (VL 07)?* nach Grinsztajn et al. (2022) und McElfresh et al. (2023). |
| **Niveau-Passung** | 4,0 / 5 | Gehirn-Realitätscheck beibehalten; Kettenregel-Zahlenbeispiel und He-/Xavier-Initialisierung sauber in `:::vertiefung`-Boxen ausgelagert. |
| **Visuelle Qualität** | 3,5 / 5 | Alle Diagramme und Plots werden im einheitlichen deutschen Kursstil (Draw.io SVG + reproduzierbare PyTorch/Matplotlib-Grafiken) neu erstellt. |

## 3. Verifizierte Primärquellen für `references.bib` (inkl. Schmidhuber-Prioritätsprüfung)
1. **McCulloch & Pitts (1943):** *A logical calculus of the ideas immanent in nervous activity*, Bulletin of Mathematical Biophysics 5(4), S. 115–133, DOI `10.1007/BF02459570`.
2. **Rosenblatt (1958):** *The perceptron: A probabilistic model for information storage and organization in the brain*, Psychological Review 65(6), S. 386–408, DOI `10.1037/h0042519`.
3. **Ivakhnenko & Lapa (1965):** *Kiberneticheskie predskazyvayushchie ustroistva (Cybernetic Predicting Devices)*, Naukova Dumka, Kiew (engl. *Cybernetics and Forecasting Techniques*, American Elsevier, 1967) — erste tiefe mehrschichtige Lernarchitekturen (GMDH).
4. **Minsky & Papert (1969):** *Perceptrons: An Introduction to Computational Geometry*, MIT Press, ISBN `978-0-262-63111-2`.
5. **Fukushima (1969):** *Visual feature extraction by a multilayered network of analog threshold elements*, IEEE Trans. Systems Science and Cybernetics SSC-5(4), S. 322–333, DOI `10.1109/TSSC.1969.300225` (Erstverwendung von ReLU $\max(0, x)$).
6. **Linnainmaa (1976 / 1970):** *Taylor expansion of the accumulated rounding error*, BIT Numerical Mathematics 16(2), S. 146–160, DOI `10.1007/BF01931367` (Reverse-Mode Autodiff, basierend auf der Masterarbeit Univ. Helsinki 1970).
7. **Werbos (1974 / 1982):** *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*, PhD Thesis, Harvard University, 1974 (erste Anwendung von Backpropagation auf Neuronale Netze).
8. **Rumelhart, Hinton & Williams (1986):** *Learning representations by back-propagating errors*, Nature 323(6088), S. 533–536, DOI `10.1038/323533a0`.
9. **Cybenko (1989):** *Approximation by superpositions of a sigmoidal function*, Mathematics of Control, Signals, and Systems 2(4), S. 303–314, DOI `10.1007/BF02551274`.
10. **Hanson (1990):** *A stochastic version of the delta rule*, Physica D 42(1–3), S. 265–272, DOI `10.1016/0167-2789(90)90081-Y` (konzeptioneller Vorläufer von Dropout).
11. **Nair & Hinton (2010):** *Rectified Linear Units Improve Restricted Boltzmann Machines*, ICML 2010, S. 807–814.
12. **Hinton et al. (2012):** *Improving neural networks by preventing co-adaptation of feature detectors*, `arXiv:1207.0580`.
13. **Anguita, Ghio, Oneto, Parra & Reyes-Ortiz (2013):** *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013, S. 437–442, ISBN `978-2-87419-081-0` + UCI Dataset DOI `10.24432/C54S4K` (CC BY 4.0).
14. **Srivastava, Hinton, Krizhevsky, Sutskever & Salakhutdinov (2014):** *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR 15(56), S. 1929–1958.
15. **Ioffe & Szegedy (2015):** *Batch Normalization*, ICML 2015, `arXiv:1502.03167`.
16. **He, Zhang, Ren & Sun (2015):** *Delving Deep into Rectifiers*, ICCV 2015, `arXiv:1502.01852` (He-Initialisierung).
17. **Srivastava, Greff & Schmidhuber (2015):** *Highway Networks*, `arXiv:1505.00387` (erste tiefe Skip-Connection-Netze > 100 Schichten).
18. **He, Zhang, Ren & Sun (2016):** *Deep Residual Learning for Image Recognition*, CVPR 2016, S. 770–778, DOI `10.1109/CVPR.2016.90`, `arXiv:1512.03385`.
19. **Hendrycks & Gimpel (2016):** *Gaussian Error Linear Units (GELUs)*, `arXiv:1606.08415`.
20. **Goodfellow, Bengio & Courville (2016):** *Deep Learning*, MIT Press, ISBN `978-0-262-03561-3`, `deeplearningbook.org`.
21. **Loshchilov & Hutter (2019):** *Decoupled Weight Decay Regularization (AdamW)*, ICLR 2019, `arXiv:1711.05101`.
22. **Paszke et al. (2019):** *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019, `arXiv:1912.01703`.
23. **Schmidhuber (2022):** *Annotated History of Modern AI and Deep Learning*, `arXiv:2212.11279`.
24. **Raschka, Liu & Mirjalili (2022):** *Machine Learning with PyTorch and Scikit-Learn*, Packt, ISBN `978-1-80181-931-2`.
25. **McElfresh et al. (2023):** *When Do Neural Nets Outperform Boosted Trees on Tabular Data?*, NeurIPS 2023, `arXiv:2305.02997`.
26. **Prince (2023):** *Understanding Deep Learning*, MIT Press, ISBN `978-0-262-04864-4`, `udlbook.com`.
27. **Zhang, Lipton, Li & Smola (2023):** *Dive into Deep Learning*, Cambridge Univ. Press, ISBN `978-1-009-38943-3`, `d2l.ai`.
