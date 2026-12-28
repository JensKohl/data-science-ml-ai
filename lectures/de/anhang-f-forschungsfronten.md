---
id: "F"
order: 20
act: 5
title: "Zukunftsthemen"
subtitle: "Fünf tiefe Forschungs- und Entwicklungslinien jenseits des 13-Wochen-Kernstoffs"
leitfrage: "Welche grundlegenden wissenschaftlichen Engpässe heutiger KI-Systeme sind noch ungelöst, warum sind diese fünf Themen strategisch wichtig, und woran scheitern sie derzeit noch?"
duration: "Vertiefung (~20–25 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Die dreizehn Vorlesungen dieses Kurses vermitteln das stabile Fundament: von explorativer Datenanalyse und Gradient Boosting über CNNs, XAI und Transformer bis zu Agenten und Reinforcement Learning. Gleichzeitig verändert sich die aktive KI-Forschung rasant. Um kurzlebigen Produkt-Hype von echten wissenschaftlichen Durchbrüchen unterscheiden zu können, lohnt sich ein Blick auf jene **strukturellen Engpässe**, an denen selbst die stärksten Systeme der Gegenwart noch stoßen.

Für diesen Anhang haben wir bewußt **fünf tiefe Zukunftsthemen** ausgewählt, weil jedes von ihnen exakt eine zentrale Grenze aus unseren 13 Kurswochen direkt angreift. Bei jedem Thema klären wir vier Fragen: **Warum haben wir es ausgewählt? Wie funktioniert die Kernidee (mit Grafik)? Welchen konkreten Nutzen bringt es? Und was ist heute noch das größte Hindernis?**

| Zukunftsthema | Welcher konkrete Engpaß aus dem Kurs wird adressiert? | Brücke im Kurs |
|---|---|---|
| **1. Recursive / Looped Transformers & latentes Test-Time Compute** | Feste Rechentiefe pro Token; teure, starre Text-Gedankenketten | [VL 10](/10-sequenzen-transformer-llm/) & [VL 13](/13-reinforcement-learning/) |
| **2. Causal Machine Learning** | Korrelation und SHAP beantworten keine Interventionsfragen (*Was passiert, wenn wir handeln?*) | [VL 02](/02-grundlagen-data-science/) & [VL 09](/09-explainable-ai-fairness/) |
| **3. World Models & Physical / Embodied AI** | Reine Sprachmodelle kennen keine Physik und keinen Körper; Pixel-Vorhersage verschwendet Kapazität | [VL 08](/08-computer-vision-cnn/), [VL 11](/11-generative-ai-praxis/) & [VL 13](/13-reinforcement-learning/) |
| **4. Mechanistische Interpretierbarkeit & Scalable Oversight** | Post-hoc-XAI bleibt an der Oberfläche; wie kontrollieren wir Systeme, die uns in Teilaufgaben übertreffen? | [VL 09](/09-explainable-ai-fairness/) & [VL 13](/13-reinforcement-learning/) |
| **5. On-Device- & Post-Transformer-Effizienz** | Quadratische Attention $\mathcal{O}(n^2)$, KV-Cache-Speicher und Rechenzentrums-Energiebedarf | [VL 10](/10-sequenzen-transformer-llm/) & [Anhang E2](/anhang-e2-productionalizing-agents/) |

---

## 1. Recursive / Looped Transformers & latentes Test-Time Compute

### Warum haben wir dieses Thema gewählt?
In [Vorlesung 10](/10-sequenzen-transformer-llm/) haben Sie gesehen, daß ein klassischer Decoder-Transformer eine starre Architektur besitzt: Jedes einzelne Token durchläuft exakt dieselbe Anzahl von Schichten $L$ (z. B. 28 Blöcke in `Qwen3-0.6B`), ganz gleich ob das Modell ein triviales Füllwort (*„und“*) vorhersagt oder einen verschachtelten logischen Schluß zieht. In [Vorlesung 13](/13-reinforcement-learning/) haben Reasoning-Modelle (*DeepSeek-R1* [@guo2025deepseekr1]) diese Starrheit erstmals aufgebrochen, indem sie zur Laufzeit (*Test-Time Compute*) lange, explizite **Gedankenketten in Textform** (*Chain-of-Thought*) ausgeben. Das wirft sofort eine fundamentale Frage auf: *Muß ein neuronales Netz jeden einzelnen Zwischenschritt durch den engen Flaschenhals einzelner Text-Tokens pressen, oder kann es flexibel im kontinuierlichen Vektorraum „nachdenken“?*

### Kernidee und Architekturvergleich
Statt für mehr Denktiefe immer mehr einzigartige Schichten zu stapeln (Parameter-Explosion) oder tausende Text-Tokens zu generieren, entkoppeln **rekursive bzw. geloopte Transformer** die **Parameterzahl** von der **Rechentiefe** (Abbildung 1):

- **Universal Transformers & Looped Transformers:** Bereits Dehghani et al. [@dehghani2019universal] schlugen vor, denselben Transformer-Block mit geteilten Gewichten adaptiv mehrfach hintereinander anzuwenden (*Weight Sharing über die Tiefe*). Giannou et al. [@giannou2023looped] bewiesen formal, daß ein wiederholt durchlaufener (*Looped*) Transformer wie ein programmierbarer Rechner iterative Algorithmen ausführen kann.
- **Latentes Reasoning (z. B. *Huginn*):** Geiping et al. [@geiping2025huginn] skalierten dieses Prinzip auf große Sprachmodelle mit **rekurrenter Tiefe** (*Recurrent Depth*). Ein kompakter Kernblock verarbeitet die Eingabe je nach Schwierigkeitsgrad in $r = 2$, $r = 8$ oder $r = 32$ internen Schleifen im kontinuierlichen Vektorraum, bevor am Ende ein einziges Ausgabetoken erzeugt wird.

![Vergleich Standard-Transformer vs. Chain-of-Thought vs. Recursive/Looped Transformer](/figures/anhang-f-01-recursive-depth.png)

*Abbildung 1: Drei Wege zur Skalierung von Rechenleistung: (A) feste Tiefe für jedes Token, (B) explizite Text-Gedankenketten mit diskretem Token-Engpaß und (C) wiederholtes Durchlaufen desselben Kernblocks im kontinuierlichen Vektorraum. Eigene Darstellung nach Dehghani et al. [@dehghani2019universal], Giannou et al. [@giannou2023looped] und Geiping et al. [@geiping2025huginn].*

### Konkreter Nutzen
- **Mehr Intelligenz pro Parameter:** Ein kompaktes Modell (geeignet für lokale Hardware) kann bei kniffligen Mathematik-, Planungs- oder Code-Aufgaben dynamisch mehr Rechenschleifen investieren, ohne gigantische Gewichtsdateien im Speicher zu halten.
- **Parallelität im Vektorraum:** Während ein Text-Token immer nur einen einzelnen Pfad festlegt, kann ein hochdimensionaler latenter Zustand mehrere Hypothesen gleichzeitig repräsentieren und schrittweise verfeinern.

### Aktuelle Hindernisse & offene Fragen
- **Verlust an Nachvollziehbarkeit:** Bei explizitem Chain-of-Thought kann ein Mensch (oder ein Guardrail) den Zwischenweg mitlesen; bei rein latentem Reasoning im Vektorraum verschwindet dieser sichtbare Gedankengang vollständig.
- **Schwieriges Training & Stopp-Kriterium:** Wann weiß das Modell zuverlässig, ob $r = 4$ Schleifen genügen oder $r = 32$ nötig sind (*Adaptive Computation Time*)? Zudem sind Training und Gradientenfluß durch sehr tiefe Schleifen numerisch anspruchsvoller als bei flachen Netzen.

---

## 2. Causal Machine Learning: Von Vorhersage zu Intervention

### Warum haben wir dieses Thema gewählt?
Durch den gesamten Kurs zog sich eine nüchterne Warnung: In [Vorlesung 02](/02-grundlagen-data-science/) täuschten Störvariablen (*Confounder*) bei *Eiscreme vs. Ertrinken* und *Simpson's Paradox* falsche Zusammenhänge vor; in [Vorlesung 09](/09-explainable-ai-fairness/) sahen wir, daß selbst **SHAP** ausschließlich das Vorhersagemodell erklärt, niemals die kausale Ursache. In Medizin, Wirtschaft, Psychologie und Politik sind die teuersten Entscheidungen jedoch fast immer **Interventionsfragen**: *Senkt ein 10-%-Rabatt tatsächlich die Kündigungsrate, oder nehmen ihn vor allem Kunden mit, die ohnehin geblieben wären? Verbessert eine neue Therapie die Überlebenschance, oder wurden ihr bloß gesündere Patienten zugewiesen?* Klassisches Supervised ML optimiert $P(Y \mid X)$ und liefert auf diese Fragen systematisch falsche Antworten.

### Kernidee: Pearls Kausalitäts-Leiter & Double/Debiased ML
Die moderne Kausale Inferenz verbindet graphische Fachmodelle mit der Stärke flexibler ML-Verfahren (Abbildung 2):

1. **Pearls *Ladder of Causation* & DAGs [@pearl2009causality]:** Judea Pearl trennt strikt drei Ebenen: (1) **Assoziation** ($P(Y \mid X)$, Beobachten = klassisches ML), (2) **Intervention** ($P(Y \mid do(T = t))$, aktives Eingreifen) und (3) **Kontrafaktische Aussagen** (*Was wäre für genau diese Patientin geschehen, hätte sie Medikament A statt B erhalten?*). Mit gerichteten azyklischen Graphen (**DAGs**) halten Fachleute explizit fest, welche Variablen **Confounder** sind (müssen kontrolliert werden) und welche **Collider** (gemeinsame Folgen von Behandlung und Ergebnis: Wer sie fälschlich in das Modell aufnimmt, erzeugt erst recht eine Scheinkorrelation!).
2. **Double / Debiased Machine Learning (DML) [@chernozhukov2018dml]:** Wo randomisierte Experimente (A/B-Tests, klinische Doppelblindstudien) unmöglich, zu teuer oder unethisch sind, trennt **DML** das Problem sauber in zwei Schritte mit *Cross-Fitting*: Ein flexibles ML-Modell (z. B. Random Forest oder Gradient Boosting) rechnet den Einfluß hochdimensionaler Störfaktoren $Z$ aus der Behandlung $T$ heraus ($\tilde{T} = T - \hat{T}(Z)$), ein zweites ML-Modell rechnet $Z$ aus dem Ergebnis $Y$ heraus ($\tilde{Y} = Y - \hat{Y}(Z)$). Erst die Beziehung zwischen beiden bereinigten Residuen liefert den unverzerrten kausalen Behandlungseffekt $\hat{\theta}$.

![Kausaler Graph (DAG) und Double/Debiased Machine Learning (DML)](/figures/anhang-f-02-causal-ml-dag.png)

*Abbildung 2: Links: Ein kausaler Graph (DAG) zeigt, wie ein Confounder $Z$ den Zusammenhang zwischen Behandlung $T$ und Ergebnis $Y$ verzerrt, während ein Collider $C$ niemals kontrolliert werden darf. Rechts: Double/Debiased Machine Learning (DML) nutzt zwei kreuzvalidierte ML-Modelle, um den Einfluß von $Z$ aus beiden Seiten herauszurechnen und den kausalen Effekt $\hat{\theta}$ sauber zu schätzen. Eigene Darstellung nach Pearl [@pearl2009causality] und Chernozhukov et al. [@chernozhukov2018dml].*

### Konkreter Nutzen
- **Uplift- & Therapie-Steuerung:** Statt Budgets für Kunden auszugeben, die ohnehin kaufen (*Sure Things*), identifiziert kausales ML jene Teilgruppen, bei denen eine Maßnahme tatsächlich einen positiven Zusatzeffekt auslöst (*Heterogeneous Treatment Effects*).
- **Robuste Modelle unter Distribution Shift:** Kausale Zusammenhänge bleiben bei Umweltveränderungen stabil, während bloße Korrelations-Shortcuts (*Clever Hans*, [Vorlesung 09](/09-explainable-ai-fairness/)) beim ersten Umfeldwechsel zusammenbrechen.

### Aktuelle Hindernisse & offene Fragen
- **Unbeobachtete Confounder:** Kein Algorithmus der Welt kann allein aus Beobachtungsdaten garantieren, daß keine entscheidende, ungemessene Störvariable fehlt. Fachwissen und saubere Kausalannahmen (DAGs, Instrumentalvariablen, natürliche Experimente) bleiben unverzichtbar.
- **Schwierige Evaluation:** Anders als im klassischen ML existiert im Einzelfall kein direkt beobachtbares Gegenstück (*Fundamental Problem of Causal Inference*: Derselbe Patient kann zur selben Zeit nicht zugleich behandelt und unbehandelt sein), weshalb Validierung deutlich anspruchsvoller ist.

---

## 3. World Models & Physical / Embodied AI

### Warum haben wir dieses Thema gewählt?
Sprachmodelle aus [Vorlesung 10](/10-sequenzen-transformer-llm/) und [11](/11-generative-ai-praxis/) beherrschen beeindruckend flüssige Texte, besitzen aber kein eigenes physikalisches Verständnis von Schwerkraft, Reibung, Verdeckung oder den Folgen eigener Handlungen im dreidimensionalen Raum. Gleichzeitig zeigte [Vorlesung 13](/13-reinforcement-learning/), wie datenhungrig klassisches modellfreies Reinforcement Learning (PPO auf *Sonic 2*: ~10 Mio. Schritte) ist. Wenn KI den Bildschirm verlassen und zuverlässige Assistenzroboter, Industrie-Manipulatoren oder sichere autonome Fahrzeuge steuern soll (**Physical / Embodied AI**), braucht sie interne **Weltmodelle (*World Models*)**, die vorhersagen, wie sich die physikalische Welt auf eine Aktion hin verändert.

### Kernidee & historische Linie: Von Schmidhubers World Models & PMAX (1990–1993) zu JEPA und VLA
Hier lohnt sich ein sauberer historischer Blick, weil moderne Architekturen auf über dreißig Jahre Grundlagenforschung aufbauen (Abbildung 3):

1. **Neuronale Weltmodelle (Schmidhuber → Ha & Schmidhuber):** Die Grundidee, daß ein lernender Agent ein differenzierbares, inneres Vorhersagemodell seiner Umwelt aufbaut und darin Handlungsfolgen im Voraus plant, geht auf **Jürgen Schmidhuber** (*Making the World Differentiable* [@schmidhuber1990worldmodels]) zurück. **Ha & Schmidhuber** (*World Models* [@ha2018worldmodels]) kombinierten später einen Variational Autoencoder (VAE) mit einem rekurrenten Dynamikmodell, so daß ein Agent eine komplette Fahr-Policy im komprimierten „Traumraum“ seines Weltmodells trainieren konnte (ähnlich dem Planungsansatz von *MuZero* [@schrittwieser2020muzero]).
2. **Vorhersage im abstrakten Repräsentationsraum statt Rohpixeln (Schmidhuber & Prelinger PMAX → LeCuns JEPA / V-JEPA 2):** Generative Videomodelle verschwenden einen Großteil ihrer Rechenkapazität auf unvorhersagbare Details wie das Zittern einzelner Blätter im Wind oder Kamerarauschen. Die Alternative besteht darin, **nicht künftige Rohpixel**, sondern **abstrakte interne Repräsentationen** vorherzusagen:
   - Dieses nicht-generative Prinzip formulierte bereits **Jürgen Schmidhuber zusammen mit Daniel Prelinger** in ***Discovering Predictable Classifications* (PMAX)** [@schmidhuber1993pmax] (komplementär zu Schmidhubers *Predictability Minimization* [@schmidhuber1992predictability]): Zwei neuronale Encoder verarbeiten unterschiedliche Eingabe-Ausschnitte ohne externe Labels und lernen abstrakte interne Codes, die einander zuverlässig vorhersagen, während gezielte Anti-Kollaps-Beschränkungen verhindern, daß beide Encoder trivialerweise immer dieselbe Konstante ausgeben.
   - **Yann LeCun** (*A Path Towards Autonomous Machine Intelligence* [@lecun2022jepa]) griff genau dieses Prinzip nicht-generativer, latenter Vorhersage unter dem Namen **JEPA** (*Joint-Embedding Predictive Architecture*) wieder auf und positionierte es als Gegenentwurf zur reinen Next-Token- und Pixel-Vorhersage. Mit **V-JEPA** (Bardes et al. [@bardes2024vjepa]) und **V-JEPA 2** (Assran et al. [@assran2025vjepa2]) wurde der Ansatz auf über eine Million Stunden Video plus Roboter-Trajektorien skaliert, so daß das Modell im abstrakten *Latent Space* physikalische Konsequenzen von Greif- und Schiebeaktionen über einen Planer (*Model Predictive Control*, MPC) vorausplanen kann.
3. **Vision-Language-Action-Modelle (VLA) für geschickte Robotik:** Parallel dazu koppeln **VLA-Modelle** wie **$\pi_0$** (Black et al. [@black2024pi0]) ein vortrainiertes *Vision-Language Model* (VLM-Backbone für semantisches Weltwissen und Sprachbefehle) mit einem **Flow-Matching-Aktionskopf** (mathematisch direkt verwandt mit der Bild-Diffusion aus [Vorlesung 11](/11-generative-ai-praxis/) [@lipman2023flow]). So erzeugen sie hochfrequente, glatte Motor-Trajektorien für reale Haushalts- und Industrieaufgaben (Wäsche falten, Tische abräumen, Kartons montieren) über unterschiedliche Roboter-Bauformen hinweg.

![World Models: Pixel-Rekonstruktion vs. Latente Vorhersage (PMAX → JEPA / V-JEPA 2 mit MPC-Planer) sowie paralleler VLA-Pfad](/figures/anhang-f-03-world-models-jepa.png)

*Abbildung 3: Oben: Generative Pixel-Vorhersage verschwendet Kapazität auf irrelevante Details. Mitte: Nicht-generative Vorhersage im abstrakten Repräsentationsraum (historisch angelegt in Schmidhuber & Prelingers PMAX, modern skaliert als JEPA / V-JEPA 2) prognostiziert aktionsabhängige Zielzustände direkt im Latent Space für einen MPC-Planer (*Model Predictive Control*). Unten: Als paralleler Pfad koppeln VLA-Modelle ($\pi_0$) ein VLM-Backbone (*Vision-Language Model*) über Flow Matching direkt an glatte Roboter-Trajektorien. Eigene Darstellung nach Schmidhuber & Prelinger [@schmidhuber1993pmax], LeCun [@lecun2022jepa], Assran et al. [@assran2025vjepa2] und Black et al. [@black2024pi0].*

### Konkreter Nutzen
- **Drastisch höhere Sample-Effizienz:** Wer Konsequenzen im inneren Weltmodell durchspielt, muß in der realen Welt nicht tausende Male kollidieren oder Gegenstände fallen lassen.
- **Generalisierung auf neue Aufgaben und Umgebungen:** Ein Roboter mit vortrainiertem semantischem und physikalischem Weltverständnis soll mit wenigen Demonstrationen neue Handgriffe erlernen, statt für jede Schraube neu programmiert zu werden.

### Aktuelle Hindernisse & offene Fragen
- **Datenknappheit in der physischen Welt:** Das Internet enthält Billionen Text-Tokens und Millionen Videos, aber nur winzige Mengen realer, vielfältiger Roboter-Kraft-, Tast- und Greifdaten.
- **Sim-to-Real-Lücke & Sicherheit:** Verformbare Objekte (Textilien, Flüssigkeiten, Kabel), unerwartete Reibung und sichere Interaktion direkt neben Menschen (Haftung, Not-Aus, garantierte Kraftgrenzen) bleiben extrem anspruchsvoll.

---

## 4. Mechanistische Interpretierbarkeit & Scalable Oversight

### Warum haben wir dieses Thema gewählt?
In [Vorlesung 09](/09-explainable-ai-fairness/) lernten Sie Post-hoc-XAI-Werkzeuge wie **SHAP** und **Grad-CAM** kennen, die zeigen, *welche Eingabe* ein Modell beeinflußt hat, aber nicht, *welcher interne Rechenmechanismus* abläuft. Gleichzeitig machen [Vorlesung 12](/12-agentic-ai/) (autonome Agenten) und [Vorlesung 13](/13-reinforcement-learning/) (RLHF / RLVR) deutlich: Je länger und komplexer Modell-Outputs werden (z. B. tausendzeilige Sicherheits-Audits oder neuartige mathematische Beweise), desto schwerer können Menschen zuverlässig prüfen, ob das System sicher und ehrlich handelt. Daraus ergeben sich die beiden wichtigsten Sicherheitsfronten der kommenden Jahre: **ins Innere der Netze schauen** (*Mechanistische Interpretierbarkeit*) und **Aufsicht skalieren** (*Scalable Oversight*).

### Kernidee: Von polysemantischen Neuronen zu Schaltkreisen & Weak-to-Strong
Beide Forschungsrichtungen greifen komplementär ineinander (Abbildung 4):

1. **Mechanistische Interpretierbarkeit (Sparse Autoencoders & Attribution Graphs):** Ein einzelnes Neuron in einem LLM feuert meist auf dutzende völlig unzusammenhängende Konzepte gleichzeitig (*Polysemantizität*), weil ein Netz mehr Konzepte in Superposition speichert, als es Neuronen besitzt. Durch **Sparse Autoencoders (SAEs)** (*Scaling Monosemanticity*, Templeton et al. [@templeton2024monosemanticity]) lassen sich diese überlagerten Aktivierungen in Millionen deutlich saubererer Einzelmerkmale (*Features*) zerlegen. In *On the Biology of a Large Language Model* (Lindsey et al. [@lindsey2025biology]) gingen Forschende mithilfe von **Attribution Graphs** und *Cross-Layer Transcoders* noch einen Schritt weiter und verfolgten konkrete interne Rechenpfade (**Circuits**) durch ein produktives Frontier-Sprachmodell. So wiesen sie direkt nach, wie das Modell mehrstufige Fakten intern verknüpft (*„Dallas“ → „Texas“ → „Austin“*), Reimwörter vorab plant oder durch fehlzündende Bekanntheits-Schaltkreise Halluzinationen auslöst.
2. **Scalable Oversight & *Weak-to-Strong Generalization*:** Klassisches RLHF setzt voraus, daß menschliche Bewerter das Modell fachlich überblicken. Was aber, wenn ein Modell eines Tages komplexeren Code oder feinere Strategien erzeugt, als ein menschlicher Prüfer in kurzer Zeit überblicken kann? **Burns et al.** [@burns2023weaktostrong] untersuchten diese Frage empirisch durch eine Analogie: Ein schwaches Modell (z. B. GPT-2-Klasse) liefert fehlerbehaftete Trainings-Labels für ein deutlich stärkeres vortrainiertes Modell (z. B. GPT-4-Klasse). Ergebnis: Das starke Modell kopiert keineswegs blind alle Fehler des schwachen Lehrers, sondern übertrifft ihn deutlich (**Weak-to-Strong Generalization**), schließt aber ohne zusätzliche Techniken (wie einen Konfidenz-Verlust (*Auxiliary Confidence Loss*), Debatten-Protokolle oder formale Verifier) nicht die gesamte verbleibende Lücke zur echten Obergrenze.

![Mechanistische Interpretierbarkeit (SAE / Attribution Graphs) und Weak-to-Strong Generalization](/figures/anhang-f-04-mech-interp-oversight.png)

*Abbildung 4: Links: Mechanistische Interpretierbarkeit zerlegt polysemantische Neuronen über Sparse Autoencoders / Transcoder in nachverfolgbare interne Schaltkreise. Rechts: Schematische Illustration der Weak-to-Strong-Aufsichtslücke (starkes Modell trainiert nur auf Labels eines schwachen Aufsehers). Eigene Darstellung nach Templeton et al. [@templeton2024monosemanticity], Lindsey et al. [@lindsey2025biology] und Burns et al. [@burns2023weaktostrong].*

### Konkreter Nutzen
- **Echte Fehler- und Sicherheits-Diagnostik:** Statt Halluzinationen, Jailbreaks oder verdeckte Täuschung nur symptomatisch an der Oberfläche zu testen, lassen sich die auslösenden internen Mechanismen gezielt inspizieren und kausal überprüfen.
- **Zukunftsfähige KI-Governance:** *Scalable Oversight* liefert konkrete Werkzeuge (KI-gestützte Prüfer, Debatten, Verifier-Ketten), damit menschliche Aufsicht auch bei immer komplexeren Agenten-Aufgaben wirksam bleibt.

### Aktuelle Hindernisse & offene Fragen
- **Rekonstruktions- und Vollständigkeitslücke:** Heutige Attribution Graphs erfassen oft nur einen Teil der gesamten Modellberechnung; ob sie gezielte, sehr seltene Fehlverhalten (*Worst-Case-Risiken*) lückenlos aufdecken können, ist noch offen.
- **Kein Ersatz für harte Außen-Prüfer:** Wo immer formale Verifier existieren (Unit-Tests, Typprüfer, Beweisassistenten, vgl. RLVR in [Vorlesung 13](/13-reinforcement-learning/)), bleiben diese die verläßlichste Sicherung; für offene, ethisch komplexe Werturteile fehlt jedoch nach wie vor ein universelles Prüfverfahren.

---

## 5. On-Device- & Post-Transformer-Effizienz

### Warum haben wir dieses Thema gewählt?
In [Vorlesung 01](/01-einfuehrung-und-uebersicht/) und [10](/10-sequenzen-transformer-llm/) sahen Sie die Kehrseite der Skalierung: Moderne Frontier-Modelle verschlingen gigantische Mengen Strom, Kühlwasser und Rechenzentrums-GPUs, und Standard-Self-Attention skaliert sowohl in der Rechenzeit als auch im Speicherverbrauch ungünstig mit langen Kontexten ($\mathcal{O}(n^2)$ bzw. linear wachsender KV-Cache). Gleichzeitig wachsen in Europa und weltweit die Anforderungen an **Datensouveränität, Offline-Fähigkeit, niedrige Latenz und tragbare Kosten** (vgl. die Betriebs-Entscheidung in [Anhang E2](/anhang-e2-productionalizing-agents/)). Deshalb gehört die Effizienz-Revolution zu den wirtschaftlich folgenreichsten Forschungslinien der nächsten Jahre.

### Kernidee: Subquadratische Architekturen & native 1,58-Bit-Gewichte
Zwei komplementäre Durchbrüche greifen gleichzeitig den Rechen- und den Speicherengpaß an (Abbildung 5):

1. **Subquadratische Sequenzmodelle und Hybride ($\mathcal{O}(n)$ statt $\mathcal{O}(n^2)$):** Moderne Zustandsraummodelle wie **Mamba** (Gu & Dao [@gu2024mamba]) und neu gedachte rekurrente Netze wie **xLSTM** (Beck et al. [@beck2024xlstm]) komprimieren die Vergangenheit in einen laufend aktualisierten Zustand fester Größe. Dadurch skaliert die Verarbeitung langer Sequenzen (Bücher, Genom-Daten, lange Audio-/Video-Ströme) linear in $\mathcal{O}(n)$ mit konstantem Zustandsspeicher. Da reine Zustandsmodelle bei exaktem wörtlichem Rückgriff über sehr lange Distanzen (*Needle-in-a-Haystack*) mitunter schwächer sind als volle Attention, setzen sich in der Praxis zunehmend **Hybrid-Architekturen** durch, die viele günstige lineare Schichten mit wenigen globalen Attention-Schichten mischen.
2. **Native 1,58-Bit-Modelle (*BitNet b1.58*, Ma et al. [@ma2024bitnet]):** Bisher wurden Modelle in 16-Bit-Gleitkommazahlen (FP16) trainiert und erst danach verlustbehaftet auf 4 Bit gequetscht (*Post-Training Quantization*). **BitNet b1.58** trainiert dagegen jedes Gewicht von Grund auf mit exakt **drei ternären Zuständen $\{-1, 0, +1\}$** ($\log_2(3) \approx 1{,}585$ Bit pro Parameter). Das Ergebnis ist doppelt dramatisch: Erstens schrumpft der reine Gewichtsspeicher eines 70-Milliarden-Parameter-Modells von **140,0 GB** (FP16) auf nur **13,9 GB** (mehr als Faktor 10× kleiner; es paßt inklusive Kontextspeicher auf einen gewöhnlichen 24-GB-Laptop oder eine einzelne Consumer-GPU!). Zweitens verwandelt sich fast jede teure Gleitkomma-Multiplikation in eine extrem energiearme **Addition oder Subtraktion**.

![Kontext-Skalierung O(n^2) vs. O(n) und Gewichtsspeicher eines 70-Milliarden-Parameter-Modells bis BitNet b1.58](/figures/anhang-f-05-efficiency-scaling.png)

*Abbildung 5: Links: Normierter Rechenaufwand der Attention-Matrix bei wachsender Kontextlänge von 1k bis 128k Tokens ($\mathcal{O}(n^2)$ wächst um Faktor 16.384×, lineare Modelle nur um 128×). Rechts: Exakt berechneter Gewichtsspeicher eines 70-Milliarden-Parameter-Modells nach Bitbreite ($70\text{ Mrd.} \times \text{Bit} / 8$); mit nativen ternären Gewichten ($\log_2(3) \approx 1{,}585$ Bit) fällt der Speicherbedarf unter die 24-GB-Grenze eines Laptops. Eigene Berechnung nach Gu & Dao [@gu2024mamba], Beck et al. [@beck2024xlstm] und Ma et al. [@ma2024bitnet].*

### Konkreter Nutzen
- **Datensouveräne KI direkt auf Endgeräten:** Smartphones, Notebooks, Autos, Klinikgeräte und Industriemaschinen können starke Assistenten direkt lokal ausführen, ganz ohne Cloud-Latenz, laufende Token-Gebühren und Datenabfluß.
- **Drastisch geringerer Energie- und Kosten-Fußabdruck:** Wenn Inferenz pro Anfrage um Größenordnungen sparsamer wird, werden auch komplexe Agenten-Schleifen und lokales Test-Time Compute wirtschaftlich breit einsetzbar.

### Aktuelle Hindernisse & offene Fragen
- **Hardware- und Software-Ökosystem:** Bestehende GPUs sind seit einem Jahrzehnt hochgradig auf 16-Bit- und 8-Bit-Matrixmultiplikationen optimiert. Um das volle Energie- und Tempopotential von 1,58-Bit-Additionen auszuschöpfen, braucht es spezialisierte Kernel und künftige Low-Bit-Beschleunigerchips.
- **Qualitäts-Trade-off bei exaktem Erinnern:** Reine lineare Zustandsmodelle erreichen noch nicht bei jeder Langkontext-Suchaufgabe die Präzision voller Attention; die optimale Mischung in Hybrid-Architekturen ist Gegenstand aktiver Forschung.

---

## Ein kritischer Kompaß für neue KI-Meldungen

Ganz gleich, welche neuen Schlagzeilen Sie nach diesem Kurs lesen, vier zeitlose Prüffragen aus unseren dreizehn Wochen schützen Sie zuverlässig vor Hype:

1. **Kompression oder Auswendiglernen?** Wurde auf sauber getrennten, ungesehenen Testdaten (ohne Leakage oder Benchmark-Kontamination) gemessen?
2. **Welche Baseline wurde tatsächlich geschlagen?** Vergleicht die Arbeit gegen starke, einfachere Alternativen (z. B. Gradient Boosting auf Tabellen, Seasonal Naïve bei Zeitreihen, deterministischer Workflow vor autonomem Agenten)?
3. **Welche Kosten und Fehlermodi bleiben?** Wie stehen Rechenaufwand, Speicher, Latenz, `pass^k`-Verläßlichkeit, Bias-Risiken und Datenschutz im Verhältnis zum realen Nutzen?
4. **Wo liegt der objektive Realitätsanker?** Beruht das System auf überprüfbaren Quellen, harten Verifiern oder kausaler Identifikation, oder bloß auf plausibel klingender Extrapolation?

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->
