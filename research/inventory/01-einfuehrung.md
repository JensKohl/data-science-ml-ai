# Material-Analyse: Vorlesung 01 (Einführung & Übersicht)

**Quellen in `original_material/`:**
- `Vorlesung 01 - Einführung und Übersicht.pptx` (48 Folien, 0 Notizen, 79 Medien)
- `Vorlesung 13 - Ausblick, Machine Learning in der Cloud und Reinforcement Learning.pptx` (Folien 5–8: ML in der Cloud)
- Keine bestehenden `.ipynb`-Notebooks direkt für Woche 1.

## Inhaltliche Bestandsaufnahme (in Lehrreihenfolge)
1. **Kurs-Einordnung & Prüfungsleistung** (Folien 1–5): Motivation, Gruppenarbeit (3 Use Cases + Präsentation → zieht nach *Anhang D: Projektarbeit*), Roadmap.
2. **Fallbeispiele Data Science** (Folien 6–10): Leonardo DiCaprio Dating-Chart, California Housing, Diego Maradona / StatsBomb Sportanalyse.
3. **Fallbeispiele KI & ML** (Folien 11–20): Produktempfehlung, Kunden-Clustering, Deep Blue (1997), Atari RL, AlphaGo & „Move 37“, AlphaStar (Vinyals et al. 2019), AlphaFold, Autonomes Fahren.
4. **Fallbeispiele Generative AI** (Folien 21–26): Text-/Bild-/Videogenerierung, BMW GenAI-Assistent, AlphaEvolve (4×4-Matrixmultiplikation in 48 statt 64 Multiplikationen), Claude Code.
5. **Übersicht KI & 4 Grundvoraussetzungen** (Folien 27–41): Meilensteine, Algorithmen (Gröner/Heinecke), Rechenleistung (1926 Lilienfeld → 1947 Transistor → Moore's Law → Apple M4 ~30 Mrd. → NVIDIA Blackwell ~208 Mrd. Transistoren), Menschen (Kulturwandel, interdisziplinäre Teams), Daten (Domingos 2012, Banko & Brill 2001, Goodwin 2015 Uber/Airbnb, Google Dataflow/ETL, Business Model Canvas).
6. **Case Study Instagram** (Folien 42–48): Data-intensive distributed system, Anforderungen, Lastabschätzung, POST/GET APIs, Grob-Design vs. skalierbares Design (Load Balancer, CDN, Queue, Cache, NoSQL + Read Replicas).
7. **Cloud-Brücke aus VL 13** (Folien 5–8): Trainings-Rechenspitzen vs. laufende Inferenz, AWS/Azure/GCP, AutoML.

## Kritische Bewertung (1–5) & konkrete Befunde
- **Korrektheit (3.5/5):** Zwei konkrete Fehler gefunden, die wir beheben:
  1. *Folie 14* ordnet **Deep Blue (1997)** als „Überwachtes Lernen“ ein. Deep Blue war jedoch klassische regel- und suchbasierte KI (Alpha-Beta-Suche + handgefertigte Bewertungsfunktion) — der perfekte Kontrast zu AlphaGo (2016)!
  2. *Folie 45* enthält einen Rechenfehler um Faktor 1000 bei der Schreiblast: `1 Mrd. * 3 Fotos * 300 KB` sind **900 TB/Tag** (~10 GB/s), nicht 900 GB/Tag (~10 MB/s). *(Realistischer: z. B. 100 Mio. hochgeladene Fotos/Tag × 300 KB ≈ 30 TB/Tag ≈ 350 MB/s; Leselast 1 Mrd. × 10 Bilder × 300 KB = 3 PB/Tag ≈ 35 GB/s.)*
- **Aktualität (4.5/5):** Sehr modern (Apple M4, NVIDIA Blackwell, AlphaEvolve, Claude Code).
- **Didaktische Klarheit (4.0/5):** Sehr motivierende Beispiele, aber 20 Showcase-Folien am Stück ohne klaren roten Faden („Regeln vs. Lernen“ & Kompression/Generalisierung); fehlender Ausblick, fehlende Literatur/Links am Ende.
- **Interdisziplinäre Passung (4.0/5):** Starke Alltagsbeispiele; Business Model Canvas & Prüfungsleistung passen besser in den Anhang bzw. als kurzen Webbook-Exkurs.
- **Visuelle Qualität (4.0/5):** Konsistentes dunkles 16:9-Design; einige Folien mit Screenshot-Textwänden (z. B. Folie 41, 46).
