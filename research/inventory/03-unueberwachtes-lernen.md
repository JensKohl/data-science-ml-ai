# Bestandsaufnahme & Mapping: Vorlesung 03 (Unüberwachtes Lernen)

## 1. Gesichertes Ausgangsmaterial (`original_material/`)
- `Vorlesung 05 - Grundlagen unüberwachtes Lernen.pptx` (60 Folien: 36 Hauptteil, 24 Backup)
- `V05_Unsupervised_Learning_Anomalieerkennung_und_Clustering.ipynb` (43 Zellen, `Loan_Data.csv`, $n = 614$)
- `V05_Market_Basket_Analysis.ipynb` (37 Zellen, UCI *Online Retail*, $n = 541.909$)

## 2. Übernommen, geschärft & ergänzt in `lectures/de/03-unueberwachtes-lernen.md`
- **Originalgrafiken übernommen (`assets/figures/03-orig-*`):**
  - `03-orig-xandr-segmente.png` (Xandr-Segmentliste, *The Markup* 2023) + verifiziertes Originalzitat von Eric Schmidt (CNBC 2009)
  - `03-orig-kmeans.gif` (iterative K-Means-Animation nach Andrey Shabalin)
  - `03-orig-amazon-kunden.png` (Amazon Co-Occurrence-Empfehlungen)
  - `03-orig-regeln-tabelle.png` (echte Pandas-Ausgabe der deutschen Online-Retail-Regeln mit `POSTAGE`-Confidence-Falle vs. `Lift = 3,40`)
  - `03-orig-spotify-schritt1.png` bis `03-orig-spotify-schritt4.png` (4-stufige Spotify-Empfehlungspipeline)
- **Fachliche Korrekturen & Ergänzungen gegenüber Altfolien:**
  - **Pflichtschritt Skalierung (`03-skalierung-vergleich.png`):** Direktes Vorher/Nachher auf den 583 bereinigten `Loan_Data`-Anträgen (unskaliert 99,94 % Einkommensdominanz & senkrechte Streifen; mit `StandardScaler` wechseln 160 Anträge = 27,4 % das Cluster).
  - **Korrekte SSE-Definition & Silhouette (`03-elbow-silhouette.png`):** SSE (`inertia_`) sauber als Summe quadrierter Abstände zum eigenen Clusterzentrum definiert (fehlerhafte Backup-Formulierung entfernt) und um den Silhouetten-Koeffizienten (Rousseeuw 1987) ergänzt.
  - **Grenzen von K-Means & DBSCAN (`03-kmeans-vs-dbscan.png`):** Nicht-konvexe Formen und Rauschpunkte (`-1`) gegenübergestellt.
  - **Dimensionsreduktion & Embeddings (`03-dimensionsreduktion-ziffern.png`):** PCA (Pearson 1901), t-SNE (van der Maaten & Hinton 2008) und UMAP (McInnes et al. 2018) mit ausdrücklicher Lesewarnung zu Inselgrößen und globalen Abständen sowie Brücke über Word2Vec / Item2Vec zur Spotify-Pipeline.
  - **Echtdaten-Fallstudie UCI Online Retail (`03-retail-rfm.png`, `03-retail-anomalien.png`, `03-retail-regeln.png`):** 4.338 Kunden in 4 RFM-Segmenten (714 Stammkunden = 65 % Umsatz), 44 B2B-Großbesteller via Isolation Forest und 76 UK-Warenkorbregeln.
  - **Kritische Bilanz:** Einseitiges „einfach anwendbar“ ersetzt durch ausgewogene Gegenüberstellung *Entdecken, nicht beweisen*.
