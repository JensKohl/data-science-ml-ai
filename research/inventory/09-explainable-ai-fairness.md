# Bestandsaufnahme & Quellen-Audit: Vorlesung 09 (Explainable AI, Bias, Fairness & KI-Regulierung)

## 1. Inventar des Altmaterials (`original_material/`)

| Quelle | Relevante Inhalte | Bewertung & Verwendung in VL 09 |
|---|---|---|
| `Vorlesung 09 - Case Study Transfer Learning (Bilddaten).pptx` (Folien 30–35, 38) | **Folie 30–31:** Motivation XAI (Black-Box, Scheinkorrelationen, Vertrauen, Debugging, EU AI Act). **Folie 32:** Übersicht XAI-Verfahren (LIME, SHAP vs. Saliency, Feature Maps, Grad-CAM). **Folie 33:** Feature-Map-Visualisierung früher vs. tiefer CNN-Schichten (`image25..30.png`). **Folie 34:** Grad-CAM auf eingefrorenem `MobileNetV2` (`image31.png`: Fokus wandert an oberen Zellrand statt auf den Parasiten). **Folie 35:** Zukunft XAI (Concept-based XAI, Human-in-the-Loop, Monitoring/Drift). **Folie 38:** DINOv2 Multi-Head Self-Attention (`image34.png`: Heads 1, 3, 5, 6 auf Parasit; Heads 2, 4 auf Zellkontur). | **Kernfundament für Bild-XAI und Fallstudie Teil 1.** Inhaltlich komplett neu strukturiert, von Keras/TensorFlow auf PyTorch umgestellt (3-Stufen-Gerätewahl `cuda` → `mps` → `cpu`), um den echten Vorher/Nachher-Vergleich **Phase 1 eingefroren vs. Phase 2 Fine-Tuning** erweitert. |
| `V08_und_V09_CNN_and_Transfer_Learning_Malaria.ipynb` (Zellen 87–95) | Keras-Code für Feature-Map-Plots (`conv2d`) und Grad-CAM (`make_gradcam_heatmap`, `out_relu`). | **Übersetzt in sauberes PyTorch** (Forward/Backward Hooks auf `features[-1]`) direkt auf unserem VL-08-Malaria-Datensatz (`datasets/nih_malaria_patients_mini.npz`). |
| `V09_Ausblick_Transfomer_basierte_visuelle_Modelle.ipynb` (Zellen 32–43) | DINOv2-Small (`dinov2_vits14`) Multi-Head Self-Attention auf der infizierten Malaria-Zelle (`image34.png`). | **Direkte Übernahme des realen Originalplots (`image34.png`)** im Abschnitt Bild-XAI / Fallstudie Teil 1 als Kontrast CNN-Grad-CAM vs. Transformer-Self-Attention (Brücke zu VL 10). |
| `Vorlesung 02` (Folie 14, 77), `Vorlesung 05` (Xandr-Leak), `Vorlesung 06` (Krankenhaus / Evaluation) | Einzelhinweise auf Datenschutz/DSGVO, Xandr-Profilbildung und unbalancierte Fehlerkosten. | **Konsistente Rückverweise** auf VL 02 (Daten-Biases), VL 03 (Xandr-Leak), VL 05 (Gini-Importance-Falle) und VL 06 (FPR/TPR, Schwellenwerte, Prävalenz). |
| *Neu aufgebaut gemäß `course_outline.md` (Woche 09)* | Tabellarisches XAI im Detail (**Permutation Importance, LIME, SHAP + Shapley-Vertiefung, SHAP ≠ Kausalität, Rudin 2019**), **Bias & Fairness** (Amazon Recruiting, Gender Shades, Obermeyer Gesundheitskosten, COMPAS, Proxy-Variablen, **Unmöglichkeitstheorem der Fairness**), **EU AI Act (VO 2024/1689 + Digital Omnibus VO 2026/1744, Stand Ende 2026) & DSGVO Art. 22**, tabellarische **SHAP-&-Fairness-Fallstudie** sowie interaktiver **Fairness- & Threshold-Explorer**. | Schließt die inhaltliche Lücke des Altmaterials zu einer vollwertigen, interdisziplinären Woche „Vertrauenswürdige KI“ als Abschluß von Part III. |

---

## 2. Verifizierte Primärquellen & Prioritäts-Check (Schmidhuber-/Wissenschaftshistorik-Standard)

### 2.1 Explainable AI (XAI) & Interpretierbarkeit
- **Ribeiro, Singh & Guestrin (2016):** *„Why Should I Trust You?“: Explaining the Predictions of Any Classifier* (LIME), ACM SIGKDD 2016, DOI `10.1145/2939672.2939778`, arXiv:1602.04938 (inkl. Husky-vs.-Wolf-Schnee-Shortcut).
- **Shapley (1953):** *A Value for n-Person Games*, Contributions to the Theory of Games, Vol. II, Annals of Mathematics Studies 28, Princeton University Press (spieltheoretisches Fundament).
- **Štrumbelj & Kononenko (2010 / 2014):** *An Efficient Explanation of Individual Classifications using Game Theory*, JMLR 11 (2010) / *Explaining prediction models and individual predictions with feature contributions*, Knowledge and Information Systems 41 (2014) — **historische Erstübertragung von Shapley-Werten auf ML-Vorhersagen vor SHAP!**
- **Lundberg & Lee (2017):** *A Unified Approach to Interpreting Model Predictions* (SHAP), NeurIPS 2017, arXiv:1705.07874.
- **Breiman (2001)** (bereits in `references.bib`) & **Fisher, Rudin & Dominici (2019):** *All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously*, JMLR 20(177), arXiv:1801.01489 (modellagnostische Permutation Feature Importance).
- **Rudin (2019):** *Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead*, *Nature Machine Intelligence* 1, 206–215, DOI `10.1038/s42256-019-0048-x`.
- **Molnar (2025):** *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable*, 3. Aufl., frei online (`christophm.github.io/interpretable-ml-book/`), ISBN `978-3-911578-03-5`.
- **Simonyan, Vedaldi & Zisserman (2014):** *Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps*, ICLR Workshop 2014, arXiv:1312.6034.
- **Zhou et al. (2016):** *Learning Deep Features for Discriminative Localization* (CAM mit GAP), CVPR 2016, arXiv:1512.04150.
- **Selvaraju et al. (2017):** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, ICCV 2017, DOI `10.1109/ICCV.2017.74`, arXiv:1610.02391.
- **Adebayo et al. (2018):** *Sanity Checks for Saliency Maps*, NeurIPS 2018, arXiv:1810.03292 (wichtige Kritik: visuelle Plausibilität garantiert keine Modelltreue!).
- **Lapuschkin et al. (2019):** *Unmasking Clever Hans Predictors and Assessing What Machines Really Learn*, *Nature Communications* 10, 1096, DOI `10.1038/s41467-019-08987-4`.
- **Oquab et al. (2024):** *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024, arXiv:2304.07193.
- **Kim et al. (2018):** *Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)*, ICML 2018, arXiv:1711.11279.

### 2.2 Bias, Fairness & Proxy-Diskriminierung
- **Angwin, Larson, Mattu & Kirchner (2016):** *Machine Bias*, ProPublica, 23. Mai 2016 (COMPAS-Analyse).
- **Chouldechova (2017):** *Fair Prediction with Disparate Impact: A Study of Bias in Recidivism Prediction Instruments*, *Big Data* 5(2), 153–163, arXiv:1703.00056.
- **Kleinberg, Mullainathan & Raghavan (2017):** *Inherent Trade-Offs in the Fair Determination of Risk Scores*, ITCS 2017, arXiv:1609.05807.
- **Buolamwini & Gebru (2018):** *Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification*, PMLR 81 (FAT* / FAccT 2018), S. 77–91.
- **Obermeyer, Powers, Vogeli & Mullainathan (2019):** *Dissecting racial bias in an algorithm used to manage the health of populations*, *Science* 366(6464), 447–453, DOI `10.1126/science.aax2342`.
- **Barocas, Hardt & Narayanan (2023):** *Fairness and Machine Learning: Limitations and Opportunities*, MIT Press, frei online (`fairmlbook.org`).
- **O'Neil (2016):** *Weapons of Math Destruction*, Crown Books.
- **Hofmann (1994):** *Statlog (German Credit Data)*, UCI Machine Learning Repository (ID 144), DOI `10.24432/C5NC77`, Lizenz **CC BY 4.0**.

### 2.3 Regulierung, Datenschutz & Ausblick
- **Europäisches Parlament & Rat (2024):** *Verordnung (EU) 2024/1689 (EU AI Act)*, Amtsblatt OJ L, 12. Juli 2024 (in Kraft seit 1. August 2024).
- **Europäisches Parlament & Rat (2026):** *Verordnung (EU) 2026/1744 (Digital Omnibus on AI)*, Amtsblatt OJ L, 24. Juli 2026 (CELEX `32026R1744`) — verschiebt Anwendbarkeit eigenständiger Hochrisiko-Systeme nach Anhang III auf **2. Dezember 2027** und regulierter Produkt-KI nach Anhang I auf **2. August 2028**; Art. 4/5 gelten seit 2. Feb. 2025, GPAI seit 2. Aug. 2025, Transparenz Art. 50 seit 2. Aug. 2026.
- **Europäisches Parlament & Rat (2016):** *Verordnung (EU) 2016/679 (DSGVO / GDPR)*, insb. **Artikel 22** (automatisierte Entscheidungen im Einzelfall einschließlich Profiling).
- **Dwork, McSherry, Nissim & Smith (2006):** *Calibrating Noise to Sensitivity in Private Data Analysis* (Differential Privacy), TCC 2006.
- **Templeton et al. / Anthropic (2024):** *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*, Transformer Circuits Thread, Mai 2024 (Mechanistische Interpretierbarkeit als Brücke zu Part IV / VL 10).
