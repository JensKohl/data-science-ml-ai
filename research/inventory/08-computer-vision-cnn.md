# Bestandsaufnahme, Kritik & Primärquellen: Vorlesung 08 (Computer Vision: CNNs, Data Augmentation & Transfer Learning)

## 1. Gesichertes Ausgangsmaterial (`original_material/`)
- **`Vorlesung 08 - Grundlagen überwachtes Lernen (Bilddaten)-v2.pptx` (77 Folien, 95 Medien):**
  - *Übersprungen (bereits vollständig in VL 07 abgedeckt):* Folien 05–09 (allgemeines Neuron/MLP), 13 (4-Schritte-Training), 53 (Dense-Knoten), 58–66 (Hyperparameter, Batch Size, Epochen, Learning Rate, Optimizer, Early Stopping).
  - *Relevante CV/CNN-Kerninhalte für VL 08:*
    - **Folie 04 & 10–12:** Motivation Bilddaten (48 Megapixel = 48 Mio. Pixel, Position/Drehung/Beleuchtung/Skalierung am Labrador- & Zellbeispiel) und 2-Phasen-Prinzip eines CNNs (Merkmalsextraktion + Klassifikation).
    - **Folie 14:** Interaktive Browser-Demos (`poloclub.github.io/cnn-explainer/`, `cs231n.stanford.edu`).
    - **Folien 15–24:** Einstieg Case Study **Malaria** (NIH National Library of Medicine, 27.558 Zellbilder: 13.779 infiziert / 13.779 gesund; Dateninspektion: unterschiedliche Bildgrößen, Zellformen, violetter Parasiteneinschluß).
    - **Folien 25–30:** **Data Augmentation** (Operatoren: Rotation, Verschiebung, Helligkeit, Zoom, Flip, Shear; entscheidende Regel: *Augmentation ausschließlich auf Trainingsdaten, Testdaten nur normalisieren!*).
    - **Folien 32–57:** Schrittweiser Aufbau eines **Simples CNN** (`Input → Conv2D [Sobel-Kantenfilter, Kernel, Stride, Padding, ReLU] → Max-Pooling → Dropout → Flatten → Dense → Output`), Kombination mehrerer Blöcke (Hierarchie Kanten → Formen → Objekte nach CNN Explainer) sowie Parameter-Trade-off-Übersicht (Folie 48).
- **`Vorlesung 09 - Case Study Transfer Learning (Bilddaten).pptx` (42 Folien, 44 Medien):**
  - **Folien 04–12:** Motivation & Ablauf von **Transfer Learning** (vortrainiertes Backbone einfrieren, eigenen Klassifikationskopf aufsetzen).
  - **Folien 13–17:** Vergleichsmetriken (Top-1/Top-5 ImageNet, Parameterzahl, Tiefe, Modellgröße, Inferenzzeit) und Architektur-Steckbriefe (**VGG16**, **ResNet50**, **EfficientNetB0**, **MobileNetV2**).
  - **Folien 18–29:** Schritt-für-Schritt-Aufbau (Freezing, Global Average Pooling, Dropout, Training & Modellvergleich zwischen Simple CNN und Transfer Learning inkl. Domain-Shift-Diskussion).
  - **Folien 30–35:** Explainable AI (Feature Maps & Grad-CAM auf MobileNetV2) → **bewußt für Vorlesung 09 reserviert** (wie in `course_outline.md` verankert; in VL 08 nur kurzer Vorwärtsverweis als Appetizer!).
  - **Folien 36–38:** **Ausblick Vision Transformer (ViT)** (`16×16`-Patches, Positional Embedding, Self-Attention) und **DINOv2** (Multi-Head Self-Attention auf der infizierten Maleriazelle).
  - **Folie 39:** Klinischer Realitätscheck (WHO Level-1 vs. Level-2 Mikroskopie, Durchsatz vs. Artefakt-Fehler, Human-in-the-Loop).
- **Notebooks:**
  - `V08_und_V09_CNN_and_Transfer_Learning_Malaria.ipynb` (96 Zellen, TensorFlow/Keras): NIH-Malaria-Datensatz (`Simples CNN` `95,07 %`, `ResNet50` `93,58 %`, `EfficientNetB0 Base` `92,98 %`, `EfficientNetB0 Fine-Tuning` `94,90 %`, `MobileNetV2` `89,75 %`).
  - `V09_Ausblick_Transfomer_basierte_visuelle_Modelle.ipynb` (47 Zellen, bereits **PyTorch + `timm`**!): `ViT-Tiny` (`97,35 %` Test-Acc nach 2 Epochen) und `DINOv2-Small` (`96,26 %` Test-Acc, eingefrorenes Backbone + Attention-Head-Visualisierung).
  - `V08_CNN_mit_Fashion_MNIST.ipynb` (40 Zellen, TensorFlow/Keras): Fashion-MNIST (vom Nutzer bereits in VL 07 als zu einfach eingestuft → bleibt optionaler Mini-Verweis oder entfällt zugunsten des stärkeren Malaria- & Filter-Programms).

---

## 2. Kritik & fachliche Bewertung des Ausgangsmaterials (1–5)

| Kriterium | Bewertung | Konkreter Befund & Verbesserungshebel für VL 08 |
|---|---:|---|
| **Korrektheit** | 3,0 / 5 | **(1) Kritischer Preprocessing-Bug im alten Malaria-Notebook (Zelle 73):** `MobileNetV2` wurde mit `train_generator_ResNet50` / `test_generator_ResNet50` trainiert und ausgewertet! `resnet50.preprocess_input` wandelt RGB→BGR und zentriert um ca. `[-123, +151]`, während `MobileNetV2` Werte in `[-1, +1]` erwartet. Dadurch schnitt `MobileNetV2` künstlich schlecht ab (`89,75 %`). In **PyTorch (`torchvision`)** nutzen alle ImageNet-Backbones einheitliche `weights.transforms()` (`[0, 1]` + ImageNet-Mean/Std) — dieser Fallstrick wird im Kapitel explizit als systematische Fehlerquelle behandelt! **(2) Patient-Level Group Leakage:** `splitfolders.ratio` / `random_split` verteilt Zellen desselben Blutausstrichs/Patienten (`C100P61...` → Patient `P61`) zufällig auf Train und Test (Rückbezug zu VL 06 & VL 07!). **(3) Folienfehler in V08-v2:** Folie 43 nennt „Max-Pooling mit 2×2 Filter und **Stride = 0**“ (korrekt: **Stride = 2**); Folie 26 vertauscht `width_shift_range` („Vert. Schieben“) und `heigth_shift_range` (Tippfehler + „Horiz. Schieben“); Folie 28 nennt Maximalwert „256“ statt **255** (bei 0-basierter 8-Bit-Zählung `0..255`). **(4) Jahreszahl:** Tan & Le (*EfficientNet*) erschien auf der **ICML 2019** (`arXiv:1905.11946`), nicht 2020. **(5) Parameter-Falle `Flatten` vs. `GAP`:** Das alte „Simple CNN“ hatte durch `Flatten → Dense(512)` volle **21,59 Mio. Parameter** (mehr als MobileNetV2 mit 2,2 Mio. oder EfficientNetB0 mit 4,0 Mio.!). |
| **Aktualität** | 3,5 / 5 | Durchgängige Migration von veraltetem Keras `ImageDataGenerator` (in Keras 3 deprecated) auf **PyTorch (`torchvision.transforms.v2` / `transforms`, `torchvision.models`, `timm`)**, konsistent mit VL 07 und dem modernen ViT/DINOv2-Notebook aus V09. Ergänzung von **Batch Normalization** im Conv-Block, **Global Average Pooling** statt `Flatten`, **2-Phasen-Transfer-Learning** (Phase 1: Feature Extraction mit eingefrorenem Backbone → Phase 2: gezieltes Fine-Tuning mit kleiner Lernrate $\eta = 10^{-4}$ bis $10^{-5}$). |
| **Didaktische Klarheit** | 4,0 / 5 | Sehr starke Dramaturgie im Originalmaterial (Labrador-Invarianz, Sobel-Kantenfilter, Malaria-Diagnose, Klinik-Realitätscheck, ViT-Ausblick). Durch saubere Trennung von VL 07 (reine MLPs) und VL 09 (XAI / Grad-CAM / Bias / EU AI Act) entsteht ein gestochen scharfer 90-Minuten-Bogen ohne Doppelungen. |
| **Historische Priorität (Schmidhuber-Check)** | 2,5 / 5 | Originalfolien nennen keine CNN-Historie. In VL 08 sauber nach Schmidhuber (`@schmidhuber2022history`) verankert: **Hubel & Wiesel (1959/1962)** (rezeptive Felder im visuellen Kortex) → **Kunihiko Fukushima (1979/1980)** (*Neocognitron*, erste hierarchische Faltungs-/Downsampling-Architektur) → **Alex Waibel (1987)** (*TDNN*, Weight Sharing + Backprop) → **Yann LeCun et al. (1989/1998)** (*LeNet-5*, End-to-End-Backprop für 2D-Bilder) → **Juyang Weng et al. (1992/1993)** (*Cresceptron*, Max-Pooling) → **Dan Cireșan, Ueli Meier & Jürgen Schmidhuber (2011/2012)** (*DanNet / MCDNN*, erste tiefe GPU-CNNs gewinnen internationale Bildwettbewerbe wie GTSRB mit übermenschlicher Genauigkeit) → **Alex Krizhevsky, Ilya Sutskever & Geoffrey Hinton (2012)** (*AlexNet* auf ImageNet) → **ResNet (2016)** (aufbauend auf Highway Networks 2015) → **ViT (2021)** & **DINOv2 (2024)**. |
| **Visuelle Qualität** | 4,0 / 5 | Reale NIH-Malaria-Zellbilder, Blutausstrich, Labrador-Fotos und die ViT/DINOv2-Visualisierungen aus den Originalfolien sind hochgradig anschaulich und werden im Kursstil weiterverwendet bzw. um eigene Draw.io-Diagramme (Faltung + Max-Pooling, CNN-Pipeline, Transfer-Learning-2-Phasen) und reproduzierbare Python-Grafiken ergänzt. |

---

## 3. Verifizierte Primärquellen für `references.bib`
*(Bereits in `references.bib` vorhanden: `@he2016resnet`, `@srivastava2015highway`, `@ioffe2015batchnorm`, `@fukushima1969relu`, `@schmidhuber2022history`, `@paszke2019pytorch`, `@prince2023udl`, `@zhang2023d2l`, `@raschka2022pytorch`, `@goodfellow2016deeplearning`.)*

Neu hinzuzufügen und verifiziert:
1. **Hubel & Wiesel (1962):** *Receptive fields, binocular interaction and functional architecture in the cat's visual cortex*, Journal of Physiology 160(1), S. 106–154, DOI `10.1113/jphysiol.1962.sp006837`.
2. **Fukushima (1980):** *Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position*, Biological Cybernetics 36(4), S. 193–202, DOI `10.1007/BF00344251`.
3. **Waibel et al. (1989 / 1987):** *Phoneme recognition using time-delay neural networks*, IEEE Trans. Acoustics, Speech, and Signal Processing 37(3), S. 328–339, DOI `10.1109/29.21701`.
4. **Weng, Ahuja & Huang (1993 / 1992):** *Learning recognition and segmentation of 3-D objects from 2-D images (Cresceptron)*, ICCV 1993, S. 121–128, DOI `10.1109/ICCV.1993.378228`.
5. **LeCun, Bottou, Bengio & Haffner (1998):** *Gradient-based learning applied to document recognition (LeNet-5)*, Proceedings of the IEEE 86(11), S. 2278–2324, DOI `10.1109/5.726791`.
6. **Deng et al. (2009):** *ImageNet: A large-scale hierarchical image database*, CVPR 2009, S. 248–255, DOI `10.1109/CVPR.2009.5206848`.
7. **Cireșan, Meier & Schmidhuber (2012):** *Multi-column deep neural networks for image classification*, CVPR 2012, S. 3642–3649, `arXiv:1202.2745`, DOI `10.1109/CVPR.2012.6248110`.
8. **Krizhevsky, Sutskever & Hinton (2012):** *ImageNet Classification with Deep Convolutional Neural Networks (AlexNet)*, NeurIPS 2012, S. 1097–1105.
9. **Yosinski, Clune, Bengio & Lipson (2014):** *How transferable are features in deep neural networks?*, NeurIPS 2014, `arXiv:1411.1792`.
10. **Simonyan & Zisserman (2015):** *Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG)*, ICLR 2015, `arXiv:1409.1556`.
11. **Redmon et al. (2016):** *You Only Look Once: Unified, Real-Time Object Detection (YOLO)*, CVPR 2016, `arXiv:1506.02640`.
12. **WHO (2016):** *Malaria microscopy quality assurance manual – Version 2*, World Health Organization, ISBN `978-92-4-154939-4`.
13. **Rajaraman et al. (2018):** *Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images*, PeerJ 6:e4568, DOI `10.7717/peerj.4568` (Originalquelle & Datensatz der NIH National Library of Medicine).
14. **Sandler et al. (2018):** *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018, S. 4510–4520, `arXiv:1801.04381`.
15. **Tan & Le (2019):** *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019, PMLR 97, S. 6105–6114, `arXiv:1905.11946`.
16. **Dosovitskiy et al. (2021):** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)*, ICLR 2021, `arXiv:2010.11929`.
17. **Rees-Channer et al. (2023):** *Evaluation of an automated microscope using machine learning for the detection of malaria in travelers returned to the UK*, Frontiers in Malaria 1:1148115, DOI `10.3389/fmala.2023.1148115`.
18. **Kirillov et al. (2023):** *Segment Anything (SAM)*, ICCV 2023, `arXiv:2304.02643`.
19. **Oquab et al. (2024):** *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024, `arXiv:2304.07193`.
