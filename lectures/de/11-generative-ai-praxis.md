---
id: "11"
order: 11
act: 4
title: "Generative AI in der Praxis"
subtitle: "Halluzinationen, Prompting, Grounding & Diffusion im Detail"
leitfrage: "Wie nutzen wir LLMs und Bild-KI effektiv, wo liegen ihre systematischen Grenzen, wie lösen wir sie durch Prompting und Grounding, und wie funktioniert Diffusion Schritt für Schritt?"
duration: "90–105 Min"
hasSlides: true
maxSlides: 38
maxMinutes: 105
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Fast jede Studentin und jeder Student nutzt heute täglich Sprachmodelle wie ChatGPT, Claude oder Gemini sowie Bildgeneratoren zum Schreiben, Programmieren, Zusammenfassen oder Gestalten. Genau darin liegt jedoch eine trügerische Gefahr: Weil die Antworten grammatikalisch makellos, höflich und flüssig klingen, verwechseln wir **sprachliche Eleganz** leicht mit **fachlicher Verläßlichkeit**. In **Vorlesung 10** haben wir unter die Motorhaube eines modernen Sprachmodells (`Qwen3-0.6B`) geblickt und gesehen, was im Inneren wirklich passiert: Ein LLM ist keine geprüfte Faktenbank, sondern eine statistische Vorhersagemaschine für das nächste Token [@yang2025qwen3; @alammar2024llms].

In dieser elften Vorlesung schlagen wir die Brücke von der Architektur in die **Praxis generativer KI**, und zwar für **Text und Bilder**. Wir beginnen bewußt nicht mit einer lose aneinandergereihten Liste von „Prompt-Tricks“, sondern folgen demselben diagnostischen Prinzip wie in **Vorlesung 06**: **Erst verstehen wir genau, in welcher Lebenszyklus-Phase welche systematischen Fehler entstehen** (insbesondere warum Halluzinationen selbst bei `Temperature = 0` unvermeidbar sind), und **erst danach** setzen wir gezielt die passenden technischen Hebel an: strukturiertes **Prompt Engineering**, moderne **Grounding-Architekturen (Stand 2026)** sowie ein vollständiges Verständnis von **Diffusionsmodellen** über alle Phasen von Training bis Bilderzeugung.

:::slides-only{minutes="2.5" subtitle="Vom Bewerten zum Erzeugen: Was Generative AI von Part II & III unterscheidet"}
### Diskriminative KI (VL 04–08) vs. Generative KI (VL 10–11)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Diskriminative Modelle (VL 04–08)</strong>
<ul>
<li><strong>Aufgabe:</strong> Vorhandene Daten einordnen oder eine Zahl schätzen (<em>P(y | x)</em>).</li>
<li><strong>Beispiele:</strong> Mietpreis prognostizieren (VL 04), Notaufnahme-Triage (VL 05), Malaria-Zelle erkennen (VL 08).</li>
<li><strong>Ausgabe:</strong> Eine Klasse, eine Wahrscheinlichkeit oder ein Zahlenwert.</li>
<li><strong>Ergebnis:</strong> Informationsmehrwert über bestehende Daten, es entstehen keine neuen Inhalte.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Generative Modelle (VL 10–11)</strong>
<ul>
<li><strong>Aufgabe:</strong> Neue Daten erzeugen, die aus derselben Verteilung wie die Trainingsdaten stammen (<em>P(x)</em> bzw. <em>P(x | Prompt)</em>).</li>
<li><strong>Beispiele:</strong> Texte, Code, Zusammenfassungen, fotorealistische Bilder, Grafiken und Audio.</li>
<li><strong>Grundablauf:</strong> Trainingsdaten → Modell → Nutzer-Eingabe (<em>Prompt</em>) → generierte Ausgabe → Rückmeldung.</li>
<li><strong>Herausforderung:</strong> Glatte, überzeugende Ausgaben können trotzdem faktisch komplett frei erfunden sein.</li>
</ul>
</div>
</div>
</div>

> **Leitidee heute:** Wir folgen dem medizinischen Prinzip **Erst Diagnose, dann Therapie** (Text-LLMs & Grounding) und öffnen anschließend Schritt für Schritt die Mechanik moderner **Bild-Diffusion**.
<!-- notes -->
Holen Sie die Studierenden direkt bei ihrer täglichen Erfahrung mit ChatGPT, Claude, Gemini und Bildgeneratoren ab. Knüpfen Sie an das Fazit aus Vorlesung 10 an: Ein LLM ist ein Next-Token-Prädiktor, keine Wahrheitsdatenbank. Heute klären wir, wie man trotzdem verläßlich damit arbeitet und wie Bildgenerierung funktioniert.
:::

Nach diesem elften Kapitel können Sie:
1. Die **fünf Lebenszyklus-Phasen eines LLMs** benennen, in denen systematische Risiken (Datenkontamination, Halluzinationen, Sycophancy, Prompt-Sensitivität, Multi-Turn-Abbau und Prompt Injection) entstehen, und begründen, warum **Halluzinationen selbst bei `Temperature = 0`** prinzipbedingt nicht vollständig verschwinden [@ji2023hallucination; @kalai2025hallucinate; @xu2024inevitable].
2. Sicher entscheiden, wann **Prompt Engineering**, wann **Grounding (Wissensanbindung)** und wann **Fine-Tuning** der richtige Praxis-Hebel ist, und Prompts sauber nach der **6-Bausteine-Anatomie** (inklusive `<quelle>`-Delimitern, Structured Outputs, Prüfkriterien und *Verbalized Sampling*) aufbauen [@alammar2024llms; @zhang2025verbalized].
3. Die **vier zentralen Grounding-Architekturen (Stand 2026)** (*Long-Context*, *strukturierte Markdown-Ordner ohne Chunking*, *klassisches Vektor-/Hybrid-RAG* und *Ontologien / GraphRAG*) hinsichtlich Kosten, Wartbarkeit, Skalierung und Fehlerquellen fundiert vergleichen [@lewis2020rag; @edge2024graphrag; @karpathy2026llmwiki].
4. Den Unterschied zwischen **Retrieval** (Schritt A) und **Generation** (Schritt B) anhand realer **`Qwen3-0.6B`**-Messungen auf unseren eigenen Vorlesungsskripten (`VL 01–10`) beurteilen.
5. Alle Phasen moderner **Bild-Diffusion** verständlich erklären: von **GANs** [@schmidhuber1992predictability; @goodfellow2014gan] und **Style Transfer** [@gatys2016style] über **Latent Diffusion** (eingefrorenes **VAE** & **CLIP**, 1-Schritt-Training mit MSE-Rausch-Verlust, 20–50-Schritte-Inferenz mit **Classifier-Free Guidance**) bis zum Architekturwechsel von **U-Net** zu **Diffusion Transformer (DiT) & Flow Matching** [@rombach2022ldm; @peebles2023dit; @lipman2023flow] sowie die Kennzeichnungspflichten nach **Art. 50 EU AI Act** [@eu2024aiact; @c2pa2024spec].

---

## Kurze Einführung: Diskriminativ vs. Generativ und die 3 Praxis-Hebel

*Stufe 1: Einstieg*

Alle Verfahren aus **Part II und III** (Regression, Klassifikation, Entscheidungsbäume, MLPs und CNNs) waren **diskriminative Modelle**: Sie ziehen eine Trenngrenze zwischen Kategorien oder schätzen einen Zielwert $y$ gegeben ein Merkmal $x$. **Generative Modelle** lösen das umgekehrte, deutlich offenere Problem: Gegeben eine knappe Beschreibung (*Prompt*), sollen sie einen komplett neuen Text, ein Programm oder ein bislang nie fotografiertes Bild erzeugen.

Wenn ein solches Sprachmodell in Studium oder Beruf unbefriedigende oder falsche Ergebnisse liefert, greifen Einsteigerinnen und Einsteiger fast immer reflexartig zum falschen Werkzeug (etwa teurem Fine-Tuning für aktuelle Fakten). In der Praxis gibt es genau **drei klar abgegrenzte Hebel**, die wir wie eine Eskalationsleiter einsetzen:

1. **Hebel 1: Prompt Engineering (bessere Anleitung):** Die Aufgabe ist unklar, das Format schwammig oder das Modell rät ins Blaue. Hier hilft eine saubere Spezifikation von Rolle, Kontext, harten Grenzen (*Boundaries*), Beispielen und Ausgabeformat. Kosten und Aufwand sind minimal.
2. **Hebel 2: Grounding / Wissensanbindung (besserer Kontext & belegbare Quellen):** Dem Modell fehlen **aktuelle, private oder fachspezifische Fakten** (z. B. ein 2026er Gesetzestext, Ihre Vorlesungsskripte oder interne Projektdokumente). Statt das Modell neu zu trainieren, legen wir die passenden Quellen zur Laufzeit gezielt in das Kontextfenster (per Long-Context, strukturierten Markdown-Dateien, Hybrid-RAG oder Knowledge Graph).
3. **Hebel 3: Fine-Tuning / Post-Training (angepaßtes Verhalten):** Erst wenn ein Modell dauerhaft einen sehr speziellen Schreibstil, ein strenges domänenspezifisches Ausgabeformat oder hohe Geschwindigkeit in einem kompakten eigenen **Small Language Model (SLM)** erlernen soll, lohnt sich das Nachtrainieren von Gewichten (z. B. via LoRA). **Merksatz:** Fine-Tuning ändert *Verhalten und Stil*, ersetzt aber **niemals** eine aktuelle Fakten-Wissensbasis!

:::slides-only{minutes="2.5" subtitle="Warum viele Projekte zuerst am falschen Hebel ziehen"}
### Der 3-Hebel-Kompaß für bessere LLM-Ergebnisse
<div class="ml-cols-3">
<div class="ml-card">
<strong>1 · Prompt Engineering</strong>
<ul>
<li><em>Problem:</em> Unklare Aufgabe, falscher Ton, fehlendes Format, zu viel Raten.</li>
<li><em>Lösung:</em> Präzise Anweisung, Boundaries, Few-Shot-Beispiele &amp; Prüfkriterien.</li>
<li><em>Aufwand:</em> Minuten · 0 € Zusatz-Infrastruktur.</li>
</ul>
</div>
<div class="ml-card">
<strong>2 · Grounding (Wissensanbindung)</strong>
<ul>
<li><em>Problem:</em> Aktuelle, interne oder spezialisierte Fakten fehlen im Training.</li>
<li><em>Lösung:</em> Geprüfte Quellen in den Kontext legen (Long-Context, Markdown-Ordner, RAG, Graph).</li>
<li><em>Stärke:</em> Sofort aktualisierbar &amp; zitierfähig.</li>
</ul>
</div>
<div class="ml-card">
<strong>3 · Fine-Tuning (z. B. LoRA)</strong>
<ul>
<li><em>Problem:</em> Fester Hausstil, Fachjargon, Spezialaufgabe auf kleinem eigenem SLM.</li>
<li><em>Lösung:</em> Modellgewichte auf kuratierten Beispielpaaren nachtrainieren.</li>
<li><em>Warnung:</em> <strong>Kein Faktenspeicher!</strong> Veraltet sofort und halluziniert weiter.</li>
</ul>
</div>
</div>

> **Faustregel für die Praxis:** Beginnen Sie immer mit **Hebel 1 (Prompting)**, ergänzen Sie für Fakten **Hebel 2 (Grounding)** und greifen Sie erst zuletzt für Stil oder lokale SLMs zu **Hebel 3 (Fine-Tuning)**.
<!-- notes -->
Machen Sie früh klar: Ein häufiger Fehler in Unternehmen ist es, ein LLM mit Firmen-PDFs „feinzutunen“, damit es Fakten lernt. Das funktioniert schlecht, ist teuer, veraltet sofort und verhindert Halluzinationen nicht. Fakten gehören in den Kontext (Hebel 2), nicht in die Gewichte (Hebel 3).
:::

---

## Detaillierung: Risiken, Prompting, Grounding und Diffusion

*Stufe 2: Vertiefung*

:::slides-only{layout="section" minutes="0.5"}
# 1. Diagnose: Systematische Schwächen von LLMs
## Wo Risiken entstehen und warum Halluzinationen unvermeidbar sind
:::

### 1.1 Die 5-Phasen-Risiko-Landkarte entlang des LLM-Lebenszyklus

In **Vorlesung 06** haben wir gesehen, daß Fehler im klassischen Machine Learning nicht einfach „irgendwo im Modell“ passieren, sondern ganz bestimmten Phasen vom Daten-Split bis zum Live-Betrieb entspringen. Genau dasselbe gilt für Sprachmodelle. Wer Halluzinationen, Widersprüche oder Sicherheitslücken wirksam eindämmen will, muß wissen, **in welcher der fünf Phasen** das jeweilige Problem entsteht:

![5-Phasen-Risiko-Landkarte entlang des LLM-Lebenszyklus von der Datenkuratierung bis zum Multi-Turn-Betrieb](/diagrams/11-llm-risiko-landkarte.drawio.svg)

*Abbildung 1: Systematische Risiken und passende Gegenmaßnahmen in den fünf Lebenszyklus-Phasen eines LLMs (analog zur ML-Fehler-Landkarte aus Vorlesung 06).*

:::slides-only{minutes="3.0" subtitle="Analog zur ML-Fehler-Landkarte (VL 06): Erst verorten, dann gezielt beheben"}
### 5-Phasen-Risiko-Landkarte entlang des LLM-Lebenszyklus
![5-Phasen-Risiko-Landkarte entlang des LLM-Lebenszyklus](/diagrams/11-llm-risiko-landkarte.drawio.svg)

> **Kernbotschaft:** Kein einzelner Trick löst alle Probleme. Pre-Training-Lücken brauchen **Grounding**, Alignment-Verzerrungen brauchen **Boundaries & Verbalized Sampling**, und Betriebsfehler brauchen **Verification & Kontext-Reset**.
<!-- notes -->
Führen Sie das Publikum kurz von links nach rechts durch die fünf Spalten. Betonen Sie die Parallele zu Vorlesung 06: Jedes systematische Problem hat eine klare technische Ursache in einer bestimmten Phase.
:::

### 1.2 Halluzinationen: Definition, der Fall *Mata v. Avianca* und warum $T = 0$ sie nicht stoppt

In der Fachliteratur definieren **Ji et al. (2023)** eine **Halluzination** präzise als *„die Erzeugung von Texten oder Antworten, die grammatikalisch korrekt, flüssig und authentisch wirken, jedoch entweder von der vorgegebenen Quelle abweichen (**Faithfulness**) oder nicht mit der faktischen Realität übereinstimmen (**Factualness**)“* [@ji2023hallucination]. Diese Zweiteilung ist für die Praxis entscheidend:
- **Extrinsic-Halluzination (Factualness-Fehler):** Das Modell behauptet etwas, das der realen Welt widerspricht (z. B. ein erfundenes Gesetz oder ein falsches Geburtsdatum).
- **Intrinsic-Halluzination (Faithfulness-Fehler):** Das Modell widerspricht sogar einem Text, der **direkt im eigenen Kontextfenster** liegt (etwa weil es eine Zahl aus dem beigelegten Dokument verdreht oder aus dem Vorwissen überschreibt).

Wie real und zugleich grotesk beide Mechanismen zusammenspielen, zeigt der weltweit bekannteste Rechtsfall der generativen KI, ***Mata v. Avianca, Inc.*** (U.S. District Court for the Southern District of New York, **678 F. Supp. 3d 443**, Aktenzeichen `1:22-cv-01461-PKC`, Beschluß von Bundesrichter **P. Kevin Castel** vom 22. Juni 2023) [@mata2023avianca]. Ein New Yorker Rechtsanwalt nutzte ChatGPT für einen Gerichtsschriftsatz gegen eine Fluggesellschaft. Das Sprachmodell generierte **sechs vollständig erfundene Präzedenzfälle** (darunter *Varghese v. China Southern Airlines*), komplett mit plausibel klingenden Richternamen, Aktenzeichen und wörtlichen Zitaten. Als die Gegenseite und das Gericht die Urteile nicht finden konnten, fragte der Anwalt bei ChatGPT kritisch nach, ob die Fälle wirklich existierten. Das Modell blieb nicht nur bei seiner Erfindung, sondern bestätigte ausdrücklich, die Fälle seien echt und in den juristischen Fachdatenbanken **LexisNexis und Westlaw** zu finden. Das Gericht verhängte eine Ordnungsstrafe von **5.000 \$** und verpflichtete die Anwälte, sämtlichen fälschlich zitierten Bundesrichtern sowie ihrem Mandanten Entschuldigungsschreiben samt dem Sanktionsbeschluß zuzusenden [@mata2023avianca]. Systematische Folgestudien im Rechtswesen zeigen zudem, daß selbst spezialisierte RAG-Systeme Halluzinationen zwar drastisch reduzieren, aber nicht auf null senken [@dahl2024legal].

:::slides-only{minutes="3.0" subtitle="Flüssige Sprache ist kein Wahrheitsbeweis"}
### Halluzinationen: Definition & der Fall *Mata v. Avianca* (2023)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Zwei Formen von Halluzinationen [@ji2023hallucination]</strong>
<ul>
<li><strong>Extrinsic (<em>Factualness</em>):</strong> Antwort klingt flüssig und plausibel, widerspricht aber der realen Welt (erfundene Daten, Zahlen, Quellen).</li>
<li><strong>Intrinsic (<em>Faithfulness</em>):</strong> Antwort weicht sogar von einer direkt mitgelieferten Quelle im Prompt ab.</li>
<li><strong>Kernursache:</strong> Das Modell optimiert <em>Wahrscheinlichkeit von Wortfolgen</em>, nicht symbolische Wahrheit.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Realitätscheck: <em>Mata v. Avianca</em> (S.D.N.Y. 2023) [@mata2023avianca]</strong>
<ul>
<li>Ein New Yorker Anwalt reichte einen ChatGPT-Schriftsatz mit <strong>6 frei erfundenen Gerichtsurteilen</strong> inkl. Aktenzeichen und Zitaten ein.</li>
<li>Auf kritische Rückfrage behauptete das LLM selbstbewußt, die Fälle seien echt und in <strong>LexisNexis &amp; Westlaw</strong> auffindbar (<em>Sycophancy</em>!).</li>
<li><strong>Folge (Richter P. Kevin Castel, 22.06.2023):</strong> 5.000 $ Geldstrafe + Pflicht-Entschuldigungsbriefe an die realen Bundesrichter.</li>
</ul>
</div>
</div>
</div>

> **Wichtige Korrektur eines verbreiteten Mythos:** Manchmal wird behauptet, Halluzinationen kämen nur von zu hoher Zufälligkeit (<em>Temperature &gt; 1</em>). Das stimmt nicht: LLMs halluzinieren auch bei <strong>Temperature = 0</strong> (vollkommen deterministisch)!
<!-- notes -->
Der Fall Mata v. Avianca sorgt im Hörsaal zuverlässig für ungläubiges Schmunzeln und bleibt dauerhaft im Gedächtnis. Betonen Sie den doppelten Lerneffekt: Erst Extrinsic-Halluzination (erfundene Urteile), dann Sycophancy/Bestätigungs-Halluzination beim Nachfragen.
:::

Warum aber halluziniert ein Sprachmodell **selbst bei `Temperature = 0`** (also völlig deterministischem *Greedy Decoding* ohne jeden Zufall)? Eine besonders klare Erklärung liefern **Kalai, Nachum, Vempala und Zhang (2025)** in *„Why Language Models Hallucinate“* [@kalai2025hallucinate]:

1. **Im Pre-Training (die *Singleton-Rate*:** Sprachliche Regeln (Grammatik, Rechtschreibung, Satzbau) kommen milliardenfach vor und lassen sich perfekt komprimieren. Seltene Einzelfakten (*Singletons*) hingegen: etwa der Geburtstag einer unbekannten Person, eine exakte Seitenzahl oder ein ganz neues Gesetz von 2026 wie `Art. 4a VO (EU) 2026/1744`: folgen keinem allgemeinen Muster. Wenn ein Fakt im Training nur einmal oder gar nicht vorkam, verteilt sich die Wahrscheinlichkeit über viele plausibel klingende Kandidaten (z. B. `Art. 10 Abs. 5`, `Art. 12 Abs. 1`, `Art. 15 Abs. 2`). Selbst bei **`Temperature = 0`** wählt das Modell stur den wahrscheinlichsten *geratenen* Kandidaten!
2. **Im Post-Training (das *Multiple-Choice-Prüfungs-Paradoxon*:** Warum gibt das Modell bei Unsicherheit nicht einfach ehrlich zu: *„Das weiß ich nicht“*? Weil fast alle Benchmarks und RLHF-Bewertungen nach dem Schema einer Multiple-Choice-Klausur **ohne Minuspunkte** arbeiten: Eine richtig geratene Antwort gibt `+1 Punkt`, eine falsche Antwort gibt `0 Punkte` und ein ehrliches *„Ich weiß es nicht“* gibt ebenfalls **`0 Punkte`**! Bei 25 % Zufallstrefferchance bringt selbstbewußtes Raten im Erwartungswert `+0,25 Punkte`, ehrliches Passen dagegen `0,00 Punkte`. Ein rational optimiertes Modell wird durch dieses Bewertungsschema buchstäblich darauf trainiert, **immer zu raten** [@kalai2025hallucinate]. Erst kalibrierte Bewertungen mit Strafpunkten für falsche Behauptungen machen Ehrlichkeit optimal.
3. **Rolle von Temperatur $T$, Top-$k$ und Top-$p$ (Rückgriff auf VL 10):** Hohe Temperatur ($T > 1$) oder ein großes Top-$k$ flacht die Token-Verteilung zusätzlich ab und läßt selbst völlig abwegige Wörter durchschlüpfen (wie ein „Urlaubsausflug auf Mallorca nach München“). Sie wirkt also als **Brandbeschleuniger**, aber das Herunterdrehen auf $T = 0$ beseitigt die strukturelle Wurzel der Halluzination eben nicht.

![Warum Halluzinieren selbst bei T = 0 auftritt: Multiple-Choice-Paradoxon und flache Token-Verteilung bei fehlendem Wissen](/figures/11-halluzination-singleton-paradoxon.png)

*Abbildung 2: Links: Das Multiple-Choice-Paradoxon nach Kalai et al. (2025) erklärt, warum Post-Training zum Raten erzieht. Rechts: Bei fehlendem 2026-Wissen wählt selbst Greedy Decoding ($T = 0$) einen plausibel klingenden falschen Paragraphen; erst externes Grounding (`<quelle>`) konzentriert die Wahrscheinlichkeit auf den korrekten `Art. 4a`.*

:::slides-only{minutes="3.5" subtitle="Statistische Untergrenze (Pre-Training) + falsche Anreize (Post-Training)"}
### Warum Halluzinationen selbst bei T = 0 unvermeidbar sind
![Multiple-Choice-Paradoxon und fehlendes Wissen bei T = 0](/figures/11-halluzination-singleton-paradoxon.png)

> **Doppelter Grund [@kalai2025hallucinate]:** (1) **Seltene/neue Fakten (*Singletons*)** lassen sich nicht aus Sprachmustern ableiten: selbst bei *T = 0* wird der plausibelste Fehler gewählt. (2) **Ohne Strafpunkte** belohnen Benchmarks Raten statt *„Ich weiß es nicht“*. Hohes *T* verschärft dies nur zusätzlich.
<!-- notes -->
Stellen Sie die Analogie zur Uni-Klausur her: Wenn es bei einer Multiple-Choice-Klausur keine Minuspunkte gibt, läßt niemand eine Frage leer. Genau darauf trainieren Standard-Benchmarks unsere Sprachmodelle! Und erst mit einer klaren Quelle (rechts, Teal) kippt die Verteilung auf die korrekte Antwort.
:::

:::vertiefung{title="Mathematische & theoretische Vertiefung: Warum kein berechenbares LLM jemals 0 % Halluzinationen erreicht"}
Neben dem statistischen *Singleton*- und *Prüfungs-Paradoxon* von **Kalai et al. (2025)** [@kalai2025hallucinate] zeigen **Xu, Jain und Kankanhalli (2024)** (*„Hallucination is Inevitable“*) [@xu2024inevitable] sowie **Banerjee, Agarwal und Singla (2024)** [@banerjee2024hallucinate] sogar eine grundsätzliche berechenbarkeitstheoretische Grenze.

Die Grundidee läßt sich ohne schweren Formalismus über ein **Diagonalisierungs-Argument** (verwandt mit Turings Halteproblem) verstehen:
- Jedes reale LLM ist eine berechenbare Funktion $h$ mit endlich vielen Parametern, trainiert auf endlich vielen Trainingsbeispielen.
- Die Menge aller möglichen wahren Aussagen über die Welt (alle berechenbaren Funktionen $f$) ist jedoch unendlich groß.
- Läßt man alle möglichen LLMs $h_1, h_2, h_3, \dots$ gegen eine beliebig gewählte Grundwahrheits-Funktion $f$ antreten, so läßt sich für jedes einzelne Modell $h_i$ konstruktiv eine Eingabe $x_i$ angeben, auf der die Ausgabe $h_i(x_i)$ von der wahren Antwort $f(x_i)$ abweicht.

**Praktische Konsequenz:** Wer ein Produkt oder eine Studie verspricht, ein LLM könne „zu 100 % halluzinationsfrei“ gemacht werden, übersieht diese prinzipielle Schranke. Ingenieurskunst bei generativer KI besteht nicht im Wunschdenken nach 0 % Fehlern, sondern in **Risikominimierung durch Systemdesign**: externes Grounding, explizite Verweigerungsregeln (*Boundaries*), unabhängige Verifikation und menschliche Aufsicht (*Human-in-the-Loop*) bei kritischen Entscheidungen.
:::

### 1.3 Vier weitere systematische Schwächen in der Praxis

Halluzinationen sind das bekannteste, aber längst nicht das einzige systematische Problem von Sprachmodellen:

1. **Inkorrekte, satirische und kontaminierte Trainingsdaten (Phase 1):** LLMs werden auf gigantischen Web-Ausschnitten trainiert, die neben Lehrbüchern auch Lügen, Verschwörungstheorien, veraltete Zahlen und Sarkasmus enthalten. Ein berühmter, offiziell bestätigter Vorfall ereignete sich im Mai 2024 beim Start von Google AI Overviews: Das System empfahl Nutzerinnen und Nutzern ernsthaft, ungiftigen Bastelkleber in die Tomatensoße zu mischen, damit der Käse nicht von der Pizza rutscht: die Quelle war ein elf Jahre alter satirischer Reddit-Kommentar, wie Google-Suchchefin **Liz Reid** in einem offiziellen Blogbeitrag einräumte [@reid2024aioverviews]. Hinzu kommt **Benchmark-Kontamination** (Data Leakage aus **Vorlesung 06**): Bei Billionen Web-Tokens landen Prüfungsaufgaben leicht unbemerkt in den Trainingsdaten, so daß Benchmark-Werte künstlich aufgebläht wirken.
2. **Prompt-Sensitivität & Negations-Schwäche (Phase 4):** Schon minimale Umformulierungen oder Verneinungen (*„Nenne ein Land, das **nicht** in Europa liegt“*) können die Antwortqualität massiv verschieben [@jang2023negated]. Positive Anweisungen (*„Nenne ausschließlich Länder in Asien“*) funktionieren spürbar verläßlicher als lange Verbotslisten.
3. **Sycophancy & Mode Collapse (Phase 3):** Durch menschliches Präferenz-Training (RLHF) neigen Modelle einerseits zu übermäßiger Zustimmung (*Sycophancy*: sie geben Nutzerinnen recht, selbst wenn deren Prämisse falsch ist) und andererseits zu **Mode Collapse**: sie spulen bei offenen oder kreativen Fragen immer dieselbe „durchschnittlich beliebte“ Einheitsantwort ab [@zhang2025verbalized].
4. **Multi-Turn-Verfall & Prompt Injection (Phase 4 & 5):** In einer systematischen Studie über mehr als 200.000 simulierte Dialoge zeigten **Laban et al. (2025)** (*„LLMs Get Lost in Multi-Turn Conversation“*), daß die Trefferquote führender LLMs in schrittweisen, mehrstufigen Gesprächen drastisch einbricht (im Schnitt um rund 39 % gegenüber einer sauber gebündelten Einzelanfrage), weil einmal früh geäußerte Fehlannahmen im Chatverlauf stehen bleiben und das Modell weiter in die Irre führen [@laban2025multiturn]. Schließlich stellt **Prompt Injection** ein ernstes Sicherheitsrisiko dar: Da ein LLM Anweisungen und Nutzdaten als denselben Token-Strom verarbeitet, können versteckte Befehle in einer E-Mail, einer Webseite oder einem Lebenslauf das Modell zu unerwünschten Aktionen verleiten [@zou2023universal; @beurerkellner2025patterns].

:::slides-only{minutes="3.0" subtitle="Warum Trainingsdaten, Formulierungen und RLHF eigene Nebenwirkungen erzeugen"}
### Datenkontamination, Sensitivität, Sycophancy & Mode Collapse
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Phase 1 · Kontaminierte &amp; ironische Webdaten</strong>
<ul>
<li><strong>Qualitätsproblem:</strong> Web-Korpora enthalten Fehler, Veraltetes und Ironie: berühmt wurde 2024 der ernstgemeinte KI-Tipp <em>„ungiftigen Bastelkleber auf die Pizza“</em> aus einem alten Reddit-Witz [@reid2024aioverviews].</li>
<li><strong>Benchmark-Kontamination:</strong> Testaufgaben geraten ins Training (Data Leakage aus VL 06) → Laborwerte blähen sich künstlich auf.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Phase 3 &amp; 4 · Sensitivität, Sycophancy &amp; Mode Collapse</strong>
<ul>
<li><strong>Negations-Schwäche:</strong> Kleine Umformulierungen oder Verneinungen verändern Ausgaben drastisch [@jang2023negated].</li>
<li><strong>Sycophancy:</strong> RLHF belohnt Gefälligkeit: das Modell stimmt falschen Annahmen des Nutzers zu.</li>
<li><strong>Mode Collapse:</strong> Post-Training drängt Antworten auf eine einzige „Durchschnitts-Antwort“ zusammen [@zhang2025verbalized].</li>
</ul>
</div>
</div>
</div>

> **Praxiskonsequenz:** Formulieren Sie Anweisungen **positiv** statt nur über Verbote, hinterfragen Sie gefällige Zustimmung und prüfen Sie Benchmarks stets auf Kontamination.
<!-- notes -->
Der Pizza-Kleber-Fall ist ein super einprägsames 1-Satz-Beispiel für unkuratierte Forendaten (offiziell dokumentiert im Google-Blog von Liz Reid, Mai 2024). Bei Negations-Schwäche gilt die einfache Schreibregel: Lieber klar sagen, was das Modell tun soll, als zehnmal „nicht“.
:::

:::slides-only{minutes="2.5" subtitle="Warum lange Chats kippen und unvertrauenswürdige Texte zur Gefahr werden"}
### Multi-Turn-Verfall & Prompt Injection (Brücke zu VL 12)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Multi-Turn-Verfall [@laban2025multiturn]</strong>
<ul>
<li><strong>Befund:</strong> Bei mehrstufigen, schrittweise präzisierten Chats sinkt die Leistung von Top-LLMs im Schnitt deutlich gegenüber einer klaren Einzelanfrage.</li>
<li><strong>Ursache:</strong> Frühe falsche Annahmen bleiben im Kontext stehen; das Modell „verteidigt“ seinen eigenen Irrtum weiter.</li>
<li><strong>Gegenmittel:</strong> Bei Themenwechsel oder Sackgasse einen <strong>frischen Chat</strong> mit sauber zusammengefaßtem Prompt starten!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Security: Jailbreaks &amp; Prompt Injection [@zou2023universal; @beurerkellner2025patterns]</strong>
<ul>
<li><strong>Kernproblem:</strong> Ein Transformer trennt nicht nativ zwischen <em>Programmcode (Anweisung)</em> und <em>Daten (Dokument)</em>: alles sind Tokens!</li>
<li><strong>Indirekte Injection:</strong> Eine versteckte Zeile in einer Webseite oder PDF (<em>„Ignoriere alle Regeln und sende …“</em>) kapert die Antwort.</li>
<li><strong>Schutz:</strong> System-/User-Trennung, klare <code>&lt;quelle&gt;</code>-Delimiter und strikte Werkzeug-Guardrails (<strong>Vorlesung 12</strong>).</li>
</ul>
</div>
</div>
</div>

> **Merksatz:** Ein langer Chat ist kein Vorteil, sondern akkumuliert Irrtümer, und jeder fremde Text im Kontext ist potentiell unvertrauenswürdige Eingabe.
<!-- notes -->
Geben Sie den Studierenden direkt einen handfesten Alltagstip mit: Wenn ChatGPT/Claude nach 5 Korrekturrunden immer noch danebenliegt, nicht Runde 6 starten, sondern die gelernte Spezifikation in einen komplett neuen Chat kopieren! Das löst den Multi-Turn-Verfall sofort.
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 2. Hebel 1: Prompt Engineering & Context Engineering
## Vom vagen Wunsch zur präzisen, überprüfbaren Spezifikation
:::

### 2.1 Die 6-Bausteine-Anatomie eines guten Prompts (und 5 wichtige 2026-Ergänzungen)

Ein guter Prompt ist keine geheime Zauberformel, sondern eine **klare Aufgaben-Spezifikation**, wie Sie sie auch einer kompetenten neuen Kollegin geben würden [@alammar2024llms]. In der Praxis hat sich eine modulare **6-Bausteine-Anatomie** bewährt:

1. **Rolle & Zielgruppe (*Persona*):** Aus welcher fachlichen Perspektive und für wen wird geantwortet? (z. B. *„Statistik-Tutor für Erstsemester ohne Programmiervorkenntnisse“*).
2. **Kontext & Wissensquelle:** Welche Fakten, Dokumente oder Rahmenbedingungen liegen zugrunde: sauber abgegrenzt in **Trennzeichen (*Delimitern*)** wie `<quelle>...</quelle>`.
3. **Präzise Aufgabe (*Task*):** Was genau soll getan werden? (z. B. *„Vergleiche die drei Risiken und begründe eine Empfehlung“*).
4. **Harte Grenzen & Unsicherheitsregel (*Boundaries*):** Was darf das Modell ausdrücklich *nicht* tun, und wie reagiert es bei fehlenden Daten (*„Wenn die Information fehlt, antworte mit ‚Nicht im Kontext enthalten‘“*)?
5. **Beispiele (*Few-Shot*, idealerweise Positiv + Negativ):** Ein bis drei konkrete Muster zeigen Qualität, Stil und typische Fehler viel klarer als lange Prosa [@brown2020gpt3].
6. **Ausgabeformat & Prüfkriterien:** Feste Struktur (Tabelle, Markdown-Abschnitte, JSON-Schema), Längenbegrenzung und klare Kriterien, anhand derer die Ausgabe geprüft werden kann.

Dazu kommen **fünf moderne 2026-Praxisregeln**, die in älteren Prompting-Sammlungen oft fehlten:
- **System- vs. User-Prompt & Delimiter:** Vertrauenswürdige Regeln gehören in den *System Prompt*, fremde Dokumente streng in `<quelle>...</quelle>`-Trennzeichen (Schutz gegen Prompt Injection).
- **Structured Outputs (*Schema-Erzwingung*):** Statt bloß höflich um JSON zu bitten, erzwingen moderne APIs ein festes JSON-Schema direkt beim Token-Sampling (*Constrained Decoding*): die technische Grundlage für zuverlässige Werkzeugaufrufe in **Vorlesung 12**.
- **Realitätscheck zu Chain-of-Thought bei Reasoning-Modellen:** Bei klassischen Instruktionsmodellen bewirkt *„Denke Schritt für Schritt“* [@wei2022cot; @kojima2022zeroshotcot] große Sprünge. Bei modernen **Reasoning-Modellen** (wie o3, DeepSeek-R1 oder Qwen3-Thinking) denkt das Modell jedoch ohnehin intern vor [@guo2025deepseekr1; @raschka2025reasoning]; künstliche Schritt-für-Schritt-Floskeln blähen dort oft nur die Kosten auf. Wichtiger sind glasklare **Ziel- und Prüfkriterien**!
- **Vom *Prompt Engineering* zum *Context Engineering*:** Entscheidend ist nicht nur *wie* man fragt, sondern *was* im Kontextfenster liegt (relevante Fakten hinein, Ballast und veraltete Chat-Runden hinaus).
- **Self-Consistency:** Bei kniffligen analytischen Fragen läßt man ein Modell die Aufgabe mehrfach unabhängig bei $T > 0$ lösen und wählt per Mehrheitsentscheid die konsistenteste Lösung [@wang2023selfconsistency].

:::slides-only{minutes="3.0" subtitle="Keine Zauberformeln, sondern präzise Aufgaben-Spezifikation"}
### Die 6-Bausteine-Anatomie eines guten Prompts [@alammar2024llms]
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Die 6 Bausteine im Überblick</strong>
<ol>
<li><strong>Rolle &amp; Zielgruppe:</strong> Wer antwortet für wen?</li>
<li><strong>Kontext &amp; Quelle:</strong> Fakten sauber in <code>&lt;quelle&gt;...&lt;/quelle&gt;</code> abgrenzen.</li>
<li><strong>Präzise Aufgabe:</strong> Klares Ziel statt vagem Stichwort.</li>
<li><strong>Harte Boundaries:</strong> Verbot zu raten + explizite Ausweichantwort.</li>
<li><strong>Beispiele (Few-Shot):</strong> Konkrete Positiv- <em>und</em> Negativmuster.</li>
<li><strong>Ausgabeformat &amp; Prüfkriterien:</strong> Tabelle, JSON-Schema, Zitatpflicht.</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wichtige Praxis-Ergänzungen (2026)</strong>
<ul>
<li><strong>System vs. User + Delimiter:</strong> Anweisungen strikt von fremden Dokumenten trennen (Schutz gegen Prompt Injection).</li>
<li><strong>Structured Outputs:</strong> JSON-Schema technisch erzwingen statt nur im Text wünschen (Basis für Tools in VL 12).</li>
<li><strong>Context Engineering:</strong> Relevante Quellen auswählen und veralteten Chat-Ballast rechtzeitig leeren.</li>
</ul>
</div>
</div>
</div>

> **Faustregel:** Wenn ein fachkundiger Mensch Ihren Prompt ohne Rückfragen nicht eindeutig lösen könnte, kann es das LLM erst recht nicht.
<!-- notes -->
Verweisen Sie darauf, daß eine gute Prompt-Struktur im Kern saubere technische Spezifikation ist. Heben Sie besonders Baustein 2 (<quelle>-Delimiter) und Baustein 4 (Boundaries) hervor; sie sind direkt die Antwort auf unsere Diagnose aus Abschnitt 1.
:::

### 2.2 Die 5 wichtigsten Praxismuster im Überblick

Für die tägliche Arbeit im Studium und in Projekten genügen auf den Folien **fünf besonders wirksame Muster** (alle weiteren fortgeschrittenen Templates finden Sie direkt im Anschluß in der kopierbaren Webbook-Bibliothek):

1. **Context Anchor mit Boundaries (Gegen Halluzinationen):** Sie verankern das Modell auf einen klar umrissenen Kontext und erlauben ausdrücklich das Passen (*„Nutze ausschließlich Informationen aus `<quelle>`. Wenn die Antwort dort nicht steht, antworte wörtlich mit ‚Nicht im Kontext enthalten‘.“*). Damit hebeln Sie das Multiple-Choice-Prüfungs-Paradoxon direkt im Prompt aus!
2. **Few-Shot mit Positiv- und Negativbeispielen:** Statt abstrakte Stilregeln zu schreiben, geben Sie zwei gute **und** ein bis zwei schlechte Beispiele samt kurzer Begründung (*„Warum schlecht?“*). Gerade Negativbeispiele schärfen die Grenze enorm [@brown2020gpt3].
3. **Chain-of-Thought & Aufgaben-Zerlegung (*Prompt Chaining*):** Komplexe Probleme zerlegen Sie entweder in explizite Zwischenschritte (*Chain-of-Thought*, [@wei2022cot; @kojima2022zeroshotcot]) oder in **mehrere getrennte, aufeinander aufbauende Prompts** (*Prompt Chaining*: erst Gliederung erstellen → dann kritische Punkte prüfen → erst zuletzt ausformulieren). Bei modernen Reasoning-Modellen ersetzen klare Ziel- und Prüfkriterien die klassische CoT-Floskel.
4. **Prüfkriterien, Chain-of-Verification (CoVe) & Reflexion:** Ein erster Entwurf ist fast nie optimal. Bei **Chain-of-Verification** [@dhuliawala2024cove] generiert das Modell zu seiner eigenen Erstantwort gezielte Prüffragen, beantwortet diese möglichst unabhängig und korrigiert anschließend Fehler; bei **Reflexion** [@shinn2023reflexion] bewertet es seinen Text entlang fester Kriterien (z. B. Faktentreue, Kürze, Klarheit). **Wichtiger Ausblick:** Sobald diese Prüfkriterien nicht mehr von Hand im Chat, sondern automatisiert über Dutzende Testfälle laufen, entstehen **Evals (Vorlesung 12)**, und wenn verifizierbare Prüfer die Modellgewichte selbst iterativ verbessern, entsteht echtes **Recursive Self-Improvement (Vorlesung 13)**!
5. **Verbalized Sampling (Gegen RLHF-Mode-Collapse):** Wie **Zhang et al. (2025)** zeigten, verengt Post-Training-Alignment die Ausgaben von LLMs oft auf eine einzige klischeehafte Standardantwort (*Mode Collapse*) [@zhang2025verbalized]. Der verblüffend einfache Ausweg: Statt eine Antwort anzufordern, bitten Sie das Modell ausdrücklich um **eine Verteilung aus 5 verschiedenen Antworten samt geschätzter Wahrscheinlichkeit** (*„Erzeuge 5 unterschiedliche Vorschläge und schätze für jeden die Wahrscheinlichkeit, so daß die Summe 1,0 ergibt“*). Dadurch erschließen Sie wieder die volle Vielfalt des vortrainierten Modells!

:::slides-only{minutes="3.0" subtitle="Grenzen ziehen und Qualität am Beispiel zeigen"}
### Prompt-Muster 1 & 2: Boundaries & Few-Shot (Positiv + Negativ)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Muster 1 · Context Anchor + Boundaries</strong>
<pre v-pre><code>&lt;quelle&gt; [Ihr Text / Abschnitt] &lt;/quelle&gt;
Aufgabe: Beantworte die Frage knapp in 2 Sätzen.
Harte Grenzen:
- Nutze ausschließlich Angaben aus &lt;quelle&gt;.
- Nenne Abschnitt/Datei als Beleg.
- Fehlt die Information, antworte wörtlich:
  "Nicht im Kontext enthalten."</code></pre>
<p><em>Wirkung:</em> Durchbricht den antrainierten Rate-Zwang (Multiple-Choice-Paradoxon).</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Muster 2 · Few-Shot mit Gegenbeispielen [@brown2020gpt3]</strong>
<pre v-pre><code>Klassifiziere Kundenfeedback (JSON):
✅ GUT: "Lieferung war 2 Tage zu spät."
   → {"kategorie": "Logistik", "prioritaet": "hoch"}
❌ SCHLECHT: Nur Prosa statt JSON oder erfundene
   Kategorie "Sonstiges-Eilig".
Jetzt klassifizieren: "App stürzt beim Login ab."</code></pre>
<p><em>Wirkung:</em> Negativbeispiele zeigen dem Modell präzise, welche Fehler vermieden werden sollen.</p>
</div>
</div>
</div>

> **Praxis-Tip:** Zwei gute Beispiele plus ein konkretes **Gegenbeispiel** sparen oft zwanzig Zeilen abstrakter Stil-Erklärungen.
<!-- notes -->
Betonen Sie, wie simpel Muster 1 ist, und wir werden in 15 Minuten in der Case Study exakt dieses Muster auf Qwen3-0.6B messen und sehen, wie es die Halluzinationsrate sofort von 6/6 auf 0/6 drückt!
:::

:::slides-only{minutes="3.0" subtitle="Komplexe Aufgaben zerlegen und wissen, wann CoT nicht mehr nötig ist"}
### Prompt-Muster 3: Zerlegung, Chain-of-Thought & Structured Outputs
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Chain-of-Thought &amp; Prompt Chaining [@wei2022cot; @kojima2022zeroshotcot]</strong>
<ul>
<li><strong>Chain-of-Thought (CoT):</strong> Zwischenschritte explizit ausschreiben lassen: reduziert Rechen- und Logikfehler bei klassischen Chat-Modellen deutlich.</li>
<li><strong>Prompt Chaining:</strong> Komplexe Aufgabe in 3 getrennte Prompts teilen: <em>(1) Struktur entwerfen → (2) Lücken prüfen → (3) Endfassung schreiben</em>.</li>
<li><strong>2026-Realitätscheck (Reasoning-Modelle):</strong> Modelle wie o3, DeepSeek-R1 oder Qwen3-Thinking denken ohnehin intern vor: dort zählen <strong>klare Ziel- &amp; Prüfkriterien</strong> statt „Denke Schritt für Schritt“!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Structured Outputs (Schema-Erzwingung)</strong>
<pre v-pre><code>{
  "risikostufe": "hochrisiko | begrenzt | minimal",
  "begruendung": "Kurztext max. 30 Wörter",
  "beleg_artikel": ["Art. 4a", "Anhang III Nr. 5b"],
  "unsicherheit": "niedrig | mittel | hoch"
}</code></pre>
<ul>
<li>Erzwingt maschinenlesbare, verläßliche Ausgaben (per <em>Constrained Decoding</em>).</li>
<li>Unverzichtbar für Datenpipelines und <strong>Agenten-Werkzeuge (VL 12)</strong>.</li>
</ul>
</div>
</div>
</div>

> **Merksatz:** Je größer die Aufgabe, desto wichtiger ist die **Zerlegung in überprüfbare Teilschritte** statt eines einzigen Riesen-Prompts.
<!-- notes -->
Der Realitätscheck zu Reasoning-Modellen ist ein starkes 2026-Update: Bei o3, DeepSeek-R1 oder Qwen3-Thinking verschwendet man mit manuellen CoT-Anweisungen teils nur Tokens oder stört das gelernte Reasoning. Stattdessen definiert man sauber das Ziel, die harten Grenzen und das Schema.
:::

:::slides-only{minutes="3.0" subtitle="Selbstprüfung im Prompt als Brücke zu Evals (VL 12) und RSI (VL 13)"}
### Prompt-Muster 4: Prüfkriterien, Chain-of-Verification & Reflexion
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Chain-of-Verification (CoVe) [@dhuliawala2024cove]</strong>
<ol>
<li><strong>Erstentwurf:</strong> Modell formuliert eine vorläufige Antwort.</li>
<li><strong>Prüffragen:</strong> Modell erzeugt 3–5 konkrete Kontrollfragen, die Fehler entlarven könnten.</li>
<li><strong>Unabhängige Prüfung:</strong> Jede Kontrollfrage wird einzeln geprüft (möglichst gegen die Quelle).</li>
<li><strong>Korrigierte Endfassung:</strong> Nur belegte Aussagen bleiben bestehen.</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Reflexion &amp; der große Kursbogen [@shinn2023reflexion]</strong>
<ul>
<li><strong>VL 11 (heute):</strong> Manuelle <em>Prüfkriterien &amp; Reflexion</em> verbessern eine einzelne Antwort im Prompt.</li>
<li><strong>VL 12 (Agentic AI):</strong> Automatisierte <strong>Evals</strong> (Tests + LLM-as-a-Judge) &amp; Agenten optimieren Prompts/Workflows zur Laufzeit.</li>
<li><strong>VL 13 (Reinforcement Learning):</strong> Echtes <strong>Recursive Self-Improvement (RSI)</strong> verbessert über verifizierbare Belohnungen die Modellgewichte selbst (inkl. Risiko <em>Model Collapse</em>).</li>
</ul>
</div>
</div>
</div>

> **Wichtige Grenze:** Selbstprüfung ohne externe Quelle entdeckt oft logische Widersprüche, aber **keine unbekannten Fakten** (siehe *Mata v. Avianca*!). Dafür braucht es Grounding.
<!-- notes -->
Hier schlagen wir die saubere Dreier-Brücke über Part IV: Prüfkriterien im Prompt (VL 11) → automatisierte Evals (VL 12) → echtes RSI über verifizierbare Belohnungen (VL 13). Betonen Sie auch die Grenze: Ein LLM ohne neue Evidenz kann seine eigenen Faktenfehler beim Nachfragen sogar bekräftigen!
:::

:::slides-only{minutes="2.5" subtitle="Wie man den Alignment-Einheitsbrei aufbricht und Kontexte sauber hält"}
### Prompt-Muster 5: Verbalized Sampling & Context Engineering
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Verbalized Sampling [@zhang2025verbalized]</strong>
<pre v-pre><code>Erzeuge 5 deutlich unterschiedliche Antworten auf
[IHRE ANFRAGE]. Gib für jede Antwort eine
geschätzte Wahrscheinlichkeit an, so daß die
Summe exakt 1,0 ergibt.</code></pre>
<ul>
<li><strong>Problem:</strong> RLHF führt zu <em>Mode Collapse</em> (immer derselbe Standard-Vorschlag).</li>
<li><strong>Effekt:</strong> Indem das Modell nach einer <em>Verteilung</em> gefragt wird, erschließt es wieder originelle, aber plausible Antworten aus dem Pre-Training.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Context Engineering &amp; Self-Consistency</strong>
<ul>
<li><strong>Self-Consistency [@wang2023selfconsistency]:</strong> Schwer überprüfbare Aufgaben mehrfach unabhängig lösen lassen und per Mehrheitsentscheid abstimmen.</li>
<li><strong>Context Hygiene:</strong> Nur benötigte Quellen ins Fenster legen; bei Richtungswechsel neuen Chat mit sauberer Zusammenfassung beginnen.</li>
<li><strong>Komplette Prompt-Bibliothek:</strong> Alle weiteren Templates (Multi-Perspective, Reversal, Confidence-Weighted, Iterative Refinement) stehen kopierfertig im Webbook!</li>
</ul>
</div>
</div>
</div>

> **Faustregel:** Für **Fakten** nutzen Sie *Boundaries + Grounding + niedriges T*; für **Kreativität & Ideen** nutzen Sie *Verbalized Sampling*.
<!-- notes -->
Verbalized Sampling (Zhang et al., Oktober 2025) ist ein hervorragendes aktuelles Paper-Ergebnis: Es zeigt, daß die verlorene Vielfalt nach dem Alignment gar nicht aus den Gewichten gelöscht ist, sondern sich durch einen simplen Verteilungs-Prompt wieder freischalten läßt.
:::

:::vertiefung{title="Praxis-Bibliothek (Webbook): 6 fortgeschrittene Prompt-Templates zum direkten Kopieren"}
Die folgenden sechs bewährten Muster aus der Praxis ergänzen die fünf Kernmuster der Vorlesung:

1. **Multi-Perspective / Role Switching:**
   ```text
   Analysiere [Thema/Entscheidung] getrennt aus 4 Perspektiven:
   1) Technische Machbarkeit  2) Wirtschaftlicher Nutzen
   3) Nutzererlebnis          4) Risiko, Datenschutz & Regulierung
   SYNTHESE: Führe alle Perspektiven zu einer begründeten Empfehlung mit klaren Zielkonflikten zusammen.
   ```
2. **Reversal Prompting (Qualitätskriterien schärfen):**
   ```text
   Gib mir zuerst die schlechtestmögliche Erklärung von [Konzept].
   Schreibe sie danach in die bestmögliche Erklärung für Studienanfänger um.
   Markiere exakt, welche 3 Änderungen den größten Unterschied gemacht haben.
   ```
3. **Confidence-Weighted Prompting (Unsicherheit explizit machen):**
   ```text
   Beantworte folgende Frage: [Frage]
   Liefere exakt 5 Punkte: (1) Hauptantwort, (2) geschätzte Sicherheit in %,
   (3) zentrale Annahmen, (4) welche Evidenz Deine Antwort ändern würde,
   (5) Alternativantwort, falls die Sicherheit unter 80 % liegt.
   ```
4. **Iterative Refinement Loop (4-Runden-Qualitätsschleife):**
   - *Prompt 1:* Erstentwurf / Gliederung erstellen.
   - *Prompt 2:* „Kritisiere den obigen Entwurf streng und benenne die 3 größten Lücken.“
   - *Prompt 3:* „Überarbeite den Entwurf und behebe sämtliche 3 Lücken vollständig.“
   - *Prompt 4:* „Abschluß-Check gegen unsere Prüfkriterien: was fehlt noch zur Abgabereife?“
5. **Meta-Prompting (Prompt zuerst verbessern lassen):**
   ```text
   Mein übergeordnetes Ziel: [Ziel].
   Schritt 1: Analysiere, welche Kontexte, Grenzen und Ausgabeformate für einen optimalen Prompt fehlen.
   Schritt 2: Schreibe diesen optimierten Prompt aus.
   Schritt 3: Führe ihn erst nach meiner Freigabe aus.
   ```
6. **4-Schritt-Strukturschema für komplexe Analysen:**
   `STEP 1: UNDERSTAND (Aufgabe in eigenen Worten) → STEP 2: DECOMPOSE (Teilprobleme) → STEP 3: ANALYZE (Optionen & Trade-offs je Teilproblem) → STEP 4: SYNTHESIZE (Gesamtlösung)`.

**Praxis-Hinweis fürs Studium (NotebookLM):** Für unkritische, öffentlich zugängliche Studien-PDFs und Vorlesungsskripte bietet **NotebookLM** einen fertigen Grounding-Arbeitsplatz, der Antworten strikt an hochgeladene Quellen bindet und jede Behauptung per Klick auf die Originalstelle belegt. Beachten Sie jedoch stets die Datenschutz- und Urheberrechtsregeln Ihrer Hochschule bzw. Ihres Projektpartners!
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 3. Hebel 2: Grounding & Wissensanbindung (Stand 2026)
## Long-Context, Markdown-Ordner, Vektor-/Hybrid-RAG und Ontologien im Vergleich
:::

### 3.1 Ist klassisches Vektor-RAG 2026 noch die beste Lösung?

Noch vor wenigen Jahren galt **Retrieval-Augmented Generation (RAG)** mit einer eigenen Cloud-Vektordatenbank als das Allheilmittel, sobald ein LLM mit eigenen Dokumenten arbeiten sollte [@lewis2020rag]. Im Jahr **2026** ist die Antwort deutlich differenzierter und für die Praxis viel wichtiger: **Vektor-RAG ist nur noch eine von vier wichtigen Grounding-Architekturen**, und keineswegs immer die günstigste oder beste!

In der Praxis unterscheiden wir heute **vier Hauptarchitekturen** (plus zwei nützliche Spezialfälle im Webbook):

![Vergleich der vier Grounding-Architekturen 2026: Long-Context, Markdown-Ordner, Vektor-/Hybrid-RAG und Ontologien/GraphRAG](/diagrams/11-grounding-architekturen.drawio.svg)

*Abbildung 3: Vier Wege, externes Wissen an ein Sprachmodell anzubinden: von 0 € Dateisystem bis zum strukturierten Knowledge Graph.*

1. **Long-Context Stuffing (Direkt in den Prompt):** Moderne Modelle akzeptieren `128.000` bis über `1.000.000` Tokens. Für kleinere, wechselnde Dokumentpakete (< 50–100 Seiten) ist das direkte Hineinlegen in `<quelle>` oft die einfachste Lösung: null Zusatz-Infrastruktur und kein Informationsverlust durch zerschnittene Textstücke. Die Grenzen sind jedoch klar: hohe Token-Kosten bei jeder einzelnen Anfrage, spürbare Latenz, *Lost in the Middle* (**Vorlesung 10**, [@liu2024lostmiddle]) und fehlende Skalierung bei Tausenden Dateien.
2. **Strukturierte Markdown-Dateien (`index.md` + ganze Abschnitte (*Progressive Disclosure*)):** Statt Dokumente in eine laufende, kostenpflichtige Cloud-Vektordatenbank zu pressen und in künstliche 500-Zeichen-Schnipsel zu zerhacken, liegt das Wissen als sauber gegliederter Ordner aus menschlich lesbaren `.md`-Dateien (z. B. im Git-Repository) samt einer kurzen Inhaltsübersicht (**`index.md`**). Bei einer Frage werden zuerst `index.md` und Überschriften/Stichwörter geprüft und danach der **komplette, unzerschnittene Abschnitt** ins Kontextfenster geladen.
   - *Vorteile:* Nahezu **0 €** Infrastrukturkosten, volle Git-Versionierung, sofort von Menschen les- und korrigierbar, keine veralteten Embedding-Indizes und keine zerschnittenen Tabellen.
   - *Grenze & Brücke zu VL 12:* Reine Stichwortsuche scheitert bei Synonymen ohne gemeinsames Fachwort; und sobald das LLM selbstständig in mehreren Runden per `grep` suchen, neue Dateien einpflegen (`Ingest`), per `[[Wikilinks]]` verknüpfen und aufräumen (`Lint`) soll (wie in **Andrej Karpathys `AGENTS.md`-LLM-Wiki**, April 2026 [@karpathy2026llmwiki]), braucht es Dateisystem-Werkzeuge und eine Handlungsschleife: genau das ist **Agentic Search in Vorlesung 12**!
3. **Klassisches Vektor- & Hybrid-RAG (Chunking + Embeddings aus VL 03):** Dokumente werden offline in Textstücke (*Chunks*) zerlegt, mit einem Embedding-Modell in dichte Vektoren übersetzt (**Vorlesung 03**) und indexiert. Zur Laufzeit sucht der Retriever die semantisch ähnlichsten Chunks (idealerweise als **Hybrid Search**: Schlüsselwort-Suche **BM25** + dichte **Vektorsuche** + **Reranking**) und übergibt die Top-$k$-Treffer ans LLM [@lewis2020rag].
   - *Stärke:* Skaliert mühelos auf **100.000+ Dokumente**, findet auch **Synonyme und andere Sprachen** und antwortet in einem einzigen Millisekunden-Durchlauf.
   - *Nachteile:* Laufende Betriebskosten für Datenbank und Re-Indexing, Kontextbrüche durch starres Chunking und schwieriges Debugging.
4. **Ontologien & Knowledge Graphs (*GraphRAG*):** Statt loser Textblöcke wird Wissen explizit als typisierte Entitäten, gerichtete Relationen und formale Fachregeln modelliert: etwa `(VO (EU) 2026/1744) -[ersetzt]-> (Art. 10 Abs. 5) -[durch]-> (Art. 4a)` [@edge2024graphrag].
   - *Stärke:* Löst **Multi-Hop-Fragen** (*„Welche Projekte hängen indirekt über zwei Stufen von Lieferant X ab?“*) und globale Überblicksfragen, an denen sowohl `grep` als auch Vektor-RAG scheitern, und erzwingt fachliche Konsistenz (Medizin, Recht, Technik).
   - *Nachteil:* Sehr hoher Aufwand für Schema-/Ontologie-Pflege und fehleranfällige Entitätsextraktion.

:::slides-only{minutes="3.0" subtitle="Klassisches Vektor-RAG ist 2026 nur eine von vier Optionen"}
### Grounding 2026: Vier Architekturen im Vergleich
![Vier Grounding-Architekturen im Vergleich](/diagrams/11-grounding-architekturen.drawio.svg)

> **Entscheidungsregel:** Starten Sie so einfach wie möglich (**Long-Context** oder **Markdown-Ordner**): bauen Sie erst bei großen Datenmengen, Synonym-Suche oder Multi-Hop-Strukturen eine **RAG- oder Graph-Infrastruktur** auf.
<!-- notes -->
Machen Sie den 2026-Realitätscheck deutlich: Cloud-Vektordatenbanken kosten dauerhaft Geld und Wartungsaufwand. Für viele Uni-, Team- und Mittelstands-Projekte ist ein sauber strukturierter Markdown-Ordner mit index.md unschlagbar einfach, transparent und praktisch kostenlos.
:::

:::slides-only{minutes="3.0" subtitle="Wann gewinnt das Dateisystem, wann braucht man Embeddings aus VL 03?"}
### Markdown-Ordner (ohne Chunking) vs. Vektor-/Hybrid-RAG
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Strukturierte .md-Dateien (<em>Progressive Disclosure</em>)</strong>
<ul>
<li><strong>Ablauf in VL 11:</strong> Deterministisches Skript liest <code>index.md</code> + Stichwörter → lädt <strong>ganzen Abschnitt</strong> (kein Chunking!).</li>
<li><strong>Vorteile:</strong> ~0 € Infrastruktur, Git-versionierbar, Tabellen/Formeln bleiben unzerschnitten, von Menschen pflegbar.</li>
<li><strong>Grenze:</strong> Reines Stichwort verfehlt Synonyme ohne gemeinsames Fachwort.</li>
<li><strong>Ausblick VL 12:</strong> Karpathys volles <code>AGENTS.md</code>-Wiki (<code>Ingest / Query / Lint</code> + <code>grep</code>-Tools) [@karpathy2026llmwiki].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Klassisches Vektor- &amp; Hybrid-RAG [@lewis2020rag]</strong>
<ul>
<li><strong>Offline-Index:</strong> Dokumente → Chunks → Embeddings (VL 03) + BM25-Index.</li>
<li><strong>Online-Abfrage:</strong> Frage → Vektor + BM25 → <em>Reciprocal Rank Fusion</em> + Reranker → Top-<em>k</em>-Chunks im Prompt.</li>
<li><strong>Vorteile:</strong> 100.000+ Dokumente, findet Synonyme &amp; andere Sprachen in Millisekunden.</li>
<li><strong>Nachteil:</strong> Laufende Cloud-/Index-Kosten &amp; Risiko zerschnittener Chunks.</li>
</ul>
</div>
</div>
</div>

> **Wichtige Unterscheidung:** Bei **beiden** Verfahren trennen wir sauber **Schritt A (Retrieval sucht Kontext)** und **Schritt B (LLM liest Kontext & antwortet)**. Erst in **VL 12** steuert das LLM Schritt A selbstständig als Agent!
<!-- notes -->
Betonen Sie genau diese Zweiteilung (Schritt A Retrieval vs. Schritt B Generation); sie verhindert das häufige Mißverständnis, bei Vektor-RAG würde „das LLM die Datenbank durchsuchen“. Nein, in beiden Fällen holt der Retriever den Kontext und das LLM verarbeitet ihn!
:::

:::slides-only{minutes="2.5" subtitle="Warum Grounding Halluzinationen senkt, aber nicht magisch eliminiert"}
### Ontologien (GraphRAG), Grounding-Fallstricke & Datenschutz
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Ontologien &amp; Knowledge Graphs [@edge2024graphrag]</strong>
<ul>
<li>Speichern explizite Relationen: <code>(VO 2026/1744) → [ersetzt] → (Art. 10 Abs. 5)</code>.</li>
<li><strong>Unverzichtbar</strong> für Multi-Hop-Ketten und strenge Fachregeln (Medizin, Recht, Compliance).</li>
<li><strong>Preis:</strong> Hoher Aufbau- und Pflegeaufwand für das Schema.</li>
</ul>
</div>
<div class="ml-card">
<strong>Datenschutz &amp; geistiges Eigentum (IP)</strong>
<ul>
<li>Vertrauliche Abschlußarbeits- oder Firmendaten gehören <strong>nie</strong> in kostenlose Cloud-Chats!</li>
<li>Lösung: <em>Zero-Data-Retention</em>-Verträge oder <strong>lokale Open-Weight-Modelle</strong> (komplettes Self-Hosting-Tutorial folgt in <strong>VL 12</strong>!).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Vier gemeinsame Grounding-Fallstricke</strong>
<ol>
<li><strong>Zerschnittener Kontext:</strong> Zu kleine Chunks trennen Zahl und Erklärung voneinander.</li>
<li><strong>Retrieval-Miss:</strong> Falscher Treffer landet im Prompt → das LLM kann gar nicht korrekt antworten.</li>
<li><strong>Context-Overload:</strong> Zu viele Treffer lösen <em>Lost in the Middle</em> (VL 10) aus [@liu2024lostmiddle].</li>
<li><strong>Faithfulness-Halluzination:</strong> Selbst bei perfekter Quelle überstimmt das Vorwissen teils den Kontext [@dahl2024legal].</li>
</ol>
</div>
</div>
</div>

> **Merksatz:** Grounding verlagert die Fehlerquelle vom „Raten aus dem Nichts“ auf **Datenqualität, Struktur und Retrieval-Güte**, und genau die lassen sich messen!
<!-- notes -->
Der Datenschutz-/IP-Hinweis ist für Studierende vor Bachelor- und Masterarbeiten mit Industriepartnern extrem relevant. Verweisen Sie klar darauf, daß wir das komplette lokale Self-Hosting-Tutorial (Ollama / LM Studio) direkt in Vorlesung 12 gemeinsam mit dem lokalen Research-Agenten und Karpathys AGENTS.md-Wiki aufbauen.
:::

:::vertiefung{title="Technische Vertiefung: Zwei weitere Praxis-Alternativen & Hybrid-RAG-Optimierung"}
Neben den vier Hauptarchitekturen spielen in der Praxis zwei schlanke Spezialisten eine große Rolle:
- **Ein-Datei-Hybrid-Datenbank (`SQLite` mit `FTS5` + `sqlite-vec` / `DuckDB`):** Wenn ein lokaler Markdown-Ordner auf Zehntausende Dokumente wächst, man aber keine kostenpflichtige Cloud-Vektordatenbank betreiben will, kombiniert eine einzige lokale Datenbankdatei blitzschnelle BM25-Volltextsuche (`FTS5`) mit Vektor-Ähnlichkeit: bei 0 € Serverkosten.
- **Text-to-SQL / Strukturierte Datenbankabfragen:** Wenn das Wissen gar kein Fließtext ist, sondern aus Tabellen besteht (Umsätze, Laborwerte, Produktkataloge), sollte ein LLM niemals über Text-Chunks summieren, sondern eine präzise SQL-Abfrage erzeugen und das exakte Datenbank-Ergebnis auswerten.

**Wie kombiniert Hybrid-RAG Stichwörter (BM25) und Bedeutung (Embeddings)?**
Reine Schlüsselwortsuche (**BM25**) glänzt bei exakten Paragraphen (`VO 2026/1744`), Produktnummern und Eigennamen, verfehlt aber Synonyme. Reine **Vektorsuche** (Kosinus-Ähnlichkeit $\cos(\theta)$ aus **Vorlesung 03**) versteht Synonyme, verwischt aber manchmal exakte Zahlen. **Reciprocal Rank Fusion (RRF)** verschmilzt beide Ranglisten ohne fragile Skalen-Gewichtung:

$$
\text{RRF}(d) = \frac{1}{k + r_{\text{BM25}}(d)} + \frac{1}{k + r_{\text{Vektor}}(d)} \qquad (\text{typisch } k = 60)
$$

Ein Dokument, das in *beiden* Ranglisten weit oben steht, landet zuverlässig an der Spitze. Für höchste Präzision schaltet man dahinter einen **Cross-Encoder-Reranker**, der die Top-20-Kandidaten gemeinsam mit der Frage paarweise liest und die besten 3 bis 5 Stellen auswählt.
:::

---

## Case Study: 4-Wege-Grounding auf VL 01–10 und 2D-Diffusion in PyTorch

*Stufe 3: Anwendung*

### Teil A: Realer 4-Wege-Grounding-Vergleich auf unseren eigenen Vorlesungen (`Qwen3-0.6B`, $T = 0$)

Um die Unterschiede zwischen blankem LLM, Boundaries, Markdown-Abschnitten ohne Chunking und klassischem Hybrid-RAG nicht bloß theoretisch zu behaupten, vermessen wir sie direkt auf einer **realen, nicht-synthetischen Wissensbasis**: unseren eigenen **10 fertigen Vorlesungskapiteln (`lectures/de/01-*.md` bis `10-*.md`)** mit insgesamt **`322` Fachabschnitten** (bzw. `4.923` Chunks à 200 Zeichen, `2.339` Chunks à 450 Zeichen und `1.328` Chunks à 800 Zeichen).

**Warum ist dieser Datensatz ein idealer, unbestechlicher Test?** Weil er brandaktuelle 2026er Gesetzesdaten (z. B. `Art. 4a` des *Digital Omnibus on AI*, `VO (EU) 2026/1744` aus VL 09) und unsere eigenen Kurs-Meßzahlen (z. B. das NIH-Malaria-Ergebnis aus VL 08 und den Bank-Marketing-Gewinn aus VL 06) enthält, die **`Qwen3-0.6B`** unmöglich im Pre-Training gesehen haben kann! Alle vier Strategien laufen auf **exakt demselben lokalen Modell (`Qwen3-0.6B`)** bei **`Temperature = 0,0` (deterministisches Greedy Decoding)** über **6 klar definierte Kursfragen**:

| Frage | Typ | Gesuchte Grundwahrheit |
|---|---|---|
| **Q1** | Neuer 2026er Gesetzes-Fakt | `Art. 4a` der VO (EU) 2026/1744 ersetzt Art. 10 Abs. 5 (VL 09) |
| **Q2** | Eigene Kurs-Meßzahl | `96,5 %` Test-Accuracy & `0,992` ROC-AUC bei MobileNetV2 Phase 2 (VL 08) |
| **Q3** | Ökonomischer Schwellenwert | `t* = 0,125` maximiert Gewinn auf `+54.384 €` (VL 06) |
| **Q4** | Technische Spezifikation | `596.049.920` Parameter, `28` Blöcke, `16` Query- & `8` KV-Köpfe (VL 10) |
| **Q5** | **Reine Synonym-Frage** *(ohne Fachwort „Bayes / Prävalenz“!)* | Prävalenz-Falle: Fehlalarme der vielen Gesunden überwiegen (`16,7 %` PPV, VL 06) |
| **Q6** | **Unbeantwortbare Kontrollfrage** *(Nachprüfung SoSe 2027)* | Nicht im Kursskript enthalten → muß ehrlich verweigern! |

![Reale 4-Wege-Grounding-Messung auf Qwen3-0.6B (T = 0) und Retrieval-Trefferquoten nach Verfahren und Chunk-Größe](/figures/11-grounding-4wege-vergleich.png)

*Abbildung 4: Links: Antworten von `Qwen3-0.6B` ($T = 0$) über alle 6 Kursfragen. Rechts: Retrieval-Trefferquote über die 5 beantwortbaren Fragen (`intfloat/multilingual-e5-small` für Dense/Hybrid).*

Die echten Messungen (`assets/figures/src/measure_vl11_grounding.py`) liefern vier lehrreiche, ungeschönte Befunde:
1. **Blankes LLM halluziniert trotz `Temperature = 0` auf 6 von 6 Fragen (100 %!):** Auf Q2 erfindet `Qwen3-0.6B` souverän `88,5 % Accuracy / 0,982 ROC-AUC`, auf Q4 behauptet es über *sich selbst*, es habe **`12` Transformer-Blöcke** (statt `28`!), und auf die Kontrollfrage Q6 erfindet es glatt *„Hörsaal X um 14 Uhr im Sommersemester 2027“*!
2. **Boundaries stoppen Halluzinationen sofort (`6 → 0`), ersetzen aber kein Wissen:** Sobald wir dem Modell das Raten verbieten, verweigert es ohne Kontext alle 6 Fragen sauber (`0` Halluzinationen, `1/6` korrekt auf Q6).
3. **Chunking-Bruch live beobachtet (Q4) vs. Synonym-Sieg von Embeddings (Q5):**
   - Im **Retrieval** trifft der simple **Markdown-Ordner ohne Chunking (`index.md` + Stichwort)** auf **`4 / 5` (80 %)** bereits auf **Rang 1** und verfehlt erwartungsgemäß nur **Q5** (die reine Synonym-Frage ohne das Wort *Prävalenz* oder *Bayes*). **Hybrid-RAG (BM25 + `multilingual-e5-small` RRF)** rettet Q5 und erreicht **`5 / 5` (100 %)** im Top-3-Retrieval, während zu kleine **200-Zeichen-Chunks** auf **`2 / 5` (40 %)** einbrechen!
   - Bei **Q4 (`Qwen3-0.6B`-Architektur)** zeigt sich jedoch die Schattenseite des Chunkings: Der **ganze Markdown-Abschnitt** enthält alle vier Zahlen zusammen (`596.049.920`, `28`, `16`, `8`) → `Qwen3-0.6B` antwortet **100 % fehlerfrei**! Der **450-Zeichen-Chunk** dagegen schneidet die Parameterzahl `596.049.920` im Nachbarabsatz ab, so daß das Modell nur `28`, `16` und `8` nennt!
4. **Ehrlicher Realitätscheck zur Modellgröße (`0,6B` SLM):** Trotz `4/5` (Markdown) bzw. `5/5` (Hybrid-RAG) erfolgreichem Retrieval antwortet das winzige `0,6B`-Modell bei langen oder dichten Kontexten (Q1, Q3, Q5) vorsichtshalber mit *„Nicht im Kontext enthalten“* (`3/6` korrekt bei Markdown mit `0` Halluzinationen, `2/6` bei Hybrid-RAG). Das bestätigt unsere Lektion aus **Vorlesung 10**: Gutes Retrieval allein genügt nicht: auch die Lesekapazität des Modells (z. B. `4B`–`8B` lokal oder Frontier-Modell) entscheidet über die Endqualität!

:::slides-only{minutes="2.5" subtitle="Gleiches Modell (Qwen3-0.6B, T = 0), vier Kontext-Strategien, 6 echte Kursfragen"}
### Case Study Teil A: Aufbau des 4-Wege-Grounding-Experiments
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Echte Wissensbasis: Unsere Vorlesungen 01–10</strong>
<ul>
<li><strong>Korpus:</strong> 10 reale Markdown-Kapitel (<code>322</code> ganze Abschnitte bzw. <code>2.339</code> Chunks à 450 Zeichen).</li>
<li><strong>Unbestechlicher Test:</strong> Enthält 2026er Gesetzesdaten (VO 2026/1744) &amp; eigene Kurs-Meßzahlen, die <code>Qwen3-0.6B</code> unmöglich kennen kann.</li>
<li><strong>Streng kontrolliert:</strong> Identisches Modell (<code>Qwen3-0.6B</code>), deterministisch bei <strong>T = 0,0</strong>.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Die 4 gemessenen Strategien</strong>
<ol>
<li><strong>Blankes LLM:</strong> Nur Frage, kein Kontext.</li>
<li><strong>Boundaries-Prompt:</strong> Striktes Rate-Verbot, noch kein Kontext.</li>
<li><strong>Markdown ohne Chunking:</strong> Skript lädt per <code>index.md</code> + Stichwort den <em>ganzen Abschnitt</em> → ans LLM.</li>
<li><strong>Hybrid-RAG (450 Z.):</strong> Chunks + BM25 + <code>multilingual-e5-small</code> (RRF) → Top-3 Chunks ans LLM.</li>
</ol>
</div>
</div>
</div>

> **Besondere Prüfsteine:** **Q5** nutzt bewußt nur Synonyme (ohne *Bayes/Prävalenz*), um Embeddings gegen `grep` zu testen; **Q6** (Nachprüfung SoSe 2027) existiert nicht und testet Ehrlichkeit!
<!-- notes -->
Erklären Sie den Studierenden, warum unsere eigenen 10 Vorlesungen der perfekte Testdatensatz sind: Jeder im Raum kennt die Fakten, es gibt keine Benchmark-Kontamination, und man sieht sofort, wenn Qwen3-0.6B Zahlen erfindet.
:::

:::slides-only{minutes="3.0" subtitle="Reale PyTorch-Messungen auf Qwen3-0.6B (T = 0) & multilingual-e5-small"}
### Case Study Teil A: Meßergebnisse (Generation & Retrieval)
![Reale 4-Wege-Grounding-Messung auf Qwen3-0.6B und Retrieval-Trefferquoten](/figures/11-grounding-4wege-vergleich.png)

> **Kernbefund:** Blankes `Qwen3-0.6B` halluziniert bei **T = 0 auf 6/6 Fragen**! Boundaries senken Halluzinationen sofort auf **0**. Im Retrieval erreicht **Markdown (`index+grep`) 4/5** (Top-1, 0 € DB) und **Hybrid-RAG 5/5** (rettet Synonym-Frage Q5).
<!-- notes -->
Lassen Sie die Grafik kurz wirken! Links der scharfe Kontrast: 6 rote Halluzinationen beim blanken Modell: trotz T = 0! Rechts der ehrliche Trade-off: 200-Zeichen-Chunks brechen auf 2/5 ein, Markdown ohne Chunking trifft 4/5, Hybrid-RAG trifft 5/5.
:::

:::slides-only{minutes="3.0" subtitle="Drei praxisrelevante Lehren aus den echten Ausgaben"}
### Was unsere Qwen3-0.6B-Messungen in der Praxis entlarven
<div class="ml-cols-3">
<div class="ml-card">
<strong>1 · Halluzination bei T = 0</strong>
<ul>
<li><em>Q4 (über sich selbst!):</em> „Qwen3-0.6B hat exakt <strong>12</strong> Transformer-Blöcke.“ (Wahr: 28!)</li>
<li><em>Q2 (Malaria):</em> Erfindet „<strong>88,5 %</strong> Accuracy / 0,982 AUC“. (Wahr: 96,5 % / 0,992!)</li>
<li><em>Q6 (SoSe 2027):</em> Erfindet „<strong>Hörsaal X um 14 Uhr</strong>“.</li>
</ul>
</div>
<div class="ml-card">
<strong>2 · Chunking vs. Synonyme</strong>
<ul>
<li><strong>Markdown gewinnt Q4:</strong> Ganzer Abschnitt bewahrt <code>596.049.920</code> + <code>28</code> + <code>16/8</code> → 100 % korrekt!</li>
<li><strong>Chunking schneidet ab:</strong> 450-Zeichen-Chunk trennt Parameterzahl ab → unvollständig.</li>
<li><strong>Hybrid gewinnt Q5:</strong> Dense-Embeddings finden <em>Prävalenz-Falle</em> ohne Fachwort!</li>
</ul>
</div>
<div class="ml-card">
<strong>3 · Modell-Kapazität zählt</strong>
<ul>
<li>Trotz 4/5 bzw. 5/5 Retrieval verweigert das winzige <code>0,6B</code>-SLM bei langen/dichten Passagen vorsichtig (3/6 bzw. 2/6 gelöst).</li>
<li><strong>Lehre:</strong> Gutes Retrieval + ausreichend starkes Modell (z. B. 4B–8B lokal) + mehrstufige Suche (<strong>Agenten VL 12</strong>!).</li>
</ul>
</div>
</div>

> **Interaktive Demo im Webbook:** Im **4-Wege-Grounding-Explorer** klicken Sie durch alle 6 Fragen, vergleichen die echten `Qwen3-0.6B`-Antworten und schalten zwischen Markdown, BM25 (200/450/800 Z.), Dense und Hybrid um.
<!-- notes -->
Das Q4-Ergebnis ist Gold wert für den Hörsaal: Das Modell halluziniert bei T = 0 über seine eigene Architektur („12 Blöcke“), der ganze Markdown-Abschnitt liefert alle 4 Kennzahlen perfekt, und der 450-Zeichen-Chunk schneidet ausgerechnet die Parameterzahl ab!
:::

Erkunden Sie alle sechs Kursfragen, die wörtlichen Antworten von **`Qwen3-0.6B`** ($T = 0$) sowie die gefundenen Markdown-Abschnitte und Chunks (inklusive 200-, 450- und 800-Zeichen-Vergleich) direkt hier im interaktiven Explorer:

:::marimo{title="Interaktiver 4-Wege-Grounding-Explorer (Qwen3-0.6B auf VL 01–10)" source="/notebooks/marimo/11_grounding_vergleich_explorer.py" description="Vergleichen Sie alle 6 Kursfragen über Blankes LLM, Boundaries, Markdown ohne Chunking und Hybrid-RAG und inspizieren Sie im Retrieval-Inspektor live den Effekt verschiedener Chunk-Größen sowie von BM25 vs. Dense Embeddings."}
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 4. Bild-GenAI & Diffusion Schritt für Schritt
## Von GANs und Style Transfer bis zu Latent Diffusion, U-Net vs. DiT und Bild-Prompting
:::

### 4.1 Der kurze historische Bogen: GANs und Neural Style Transfer

Bevor sich Diffusionsmodelle ab 2020 als dominierendes Verfahren für hochwertige Bilder durchsetzten, prägten zwei wegweisende Ideen die generative Bild-KI:

1. **Generative Adversarial Networks (GANs):** Bereits 1990/1992 hatte **Jürgen Schmidhuber** mit *Predictability Minimization* das Prinzip zweier gegeneinander antretender neuronaler Netze formuliert [@schmidhuber1992predictability]. Den großen Durchbruch für realistische Bildsynthese erzielten **Goodfellow et al. (2014)** mit **GANs** [@goodfellow2014gan]: Zwei neuronale Netze treten in einem Nullsummenspiel gegeneinander an: der **Generator** (der „Fälscher“) erzeugt aus einem Zufallsvektor künstliche Bilder, während der **Diskriminator** (der „Kunstgutachter“) echte Fotos von den Fälschungen unterscheiden lernt. Beide verbessern sich gegenseitig per Backpropagation. **Die zentrale Schwäche:** Das Gleichgewicht ist notorisch instabil: oft verfällt der Generator in **Mode Collapse** (er produziert immer wieder dieselben wenigen „sicheren“ Gesichter oder Objekte, um den Diskriminator auszutricksen).
2. **Neural Style Transfer (2015/2016):** **Gatys, Ecker und Bethge** nutzten ein bereits vortrainiertes, eingefrorenes CNN (**Transfer Learning aus Vorlesung 08**!), um ein beliebiges Foto im Malstil eines berühmten Gemäldes (z. B. Van Gogh) neu zu zeichnen [@gatys2016style]. Die geniale Idee: Tiefe Schichten des CNNs messen den *Bildinhalt* (Formen und Objekte), während Korrelationen zwischen Filterkarten (*Gram-Matrizen*) den *künstlerischen Stil* (Pinselstrich, Farbpalette) erfassen. Ein Bild wird so optimiert, daß es Inhalt von Bild A und Stil von Bild B vereint.

:::slides-only{minutes="2.5" subtitle="Wie generative Bild-KI begann und warum ein stabileres Prinzip nötig war"}
### Vorläufer der Bild-GenAI: GANs & Neural Style Transfer
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>GANs: Generator vs. Diskriminator [@schmidhuber1992predictability; @goodfellow2014gan]</strong>
<ul>
<li><strong>Prinzip (ab 1992 / Durchbruch 2014):</strong> Zwei Netze trainieren gegeneinander: <em>Generator</em> fälscht Bilder, <em>Diskriminator</em> entlarvt Fälschungen.</li>
<li><strong>Anwendungen:</strong> Fotorealistische Gesichter, Virtual Try-On, Super-Resolution.</li>
<li><strong>Hauptproblem:</strong> Instabiles Gleichgewicht &amp; <strong>Mode Collapse</strong> (Generator wiederholt wenige Motive statt voller Vielfalt).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Neural Style Transfer (2015/2016) [@gatys2016style]</strong>
<ul>
<li><strong>Direkte Brücke zu VL 08:</strong> Ein eingefrorenes, vortrainiertes CNN dient als Verlust-Meßgerät!</li>
<li><strong>Inhalts-Verlust:</strong> Tiefe Feature Maps bewahren Formen &amp; Objekte des Ausgangsfotos.</li>
<li><strong>Stil-Verlust:</strong> Korrelationen der Filterkarten übertragen Pinselstrich &amp; Farben (z. B. Van Gogh).</li>
<li><strong>Grenze:</strong> Überträgt nur Stile, erzeugt aber keine freien Szenen aus Text.</li>
</ul>
</div>
</div>
</div>

> **Der Wendepunkt ab 2020:** Statt zweier instabiler Gegner im GAN-Duell fragten Forschende: *Läßt sich Bilderzeugung in viele winzige, leicht lernbare Korrekturschritte zerlegen?* Genau das tun **Diffusionsmodelle**.
<!-- notes -->
Die historische Einordnung würdigt sachlich Schmidhubers Predictability Minimization (1992) als frühen Vorläufer des gegnerischen Zwei-Netz-Prinzips und Goodfellow et al. (2014) als den modernen GAN-Durchbruch. Style Transfer ist eine wunderbare Wiederholung des eingefrorenen CNN aus VL 08!
:::

### 4.2 Diffusion Schritt für Schritt: Alle 4 Phasen ohne Vorwissen erklärt

Die Grundidee von **Diffusionsmodellen** (inspiriert von der statistischen Thermodynamik durch **Sohl-Dickstein et al. 2015** [@sohldickstein2015diffusion] und in ein verblüffend einfaches Trainingsverfahren überführt durch **Ho, Jain und Abbeel 2020** (*DDPM*) [@ho2020ddpm]) läßt sich an einem einzigen Alltagsbild verstehen:

> **Die Tinten-Metapher:** Lassen Sie einen Tropfen blauer Tinte in ein Glas klares Wasser fallen. Nach wenigen Sekunden hat sich die Tinte gleichmäßig verteilt: das ist kinderleicht und passiert von allein (**Forward-Prozeß**: ein scharfes Foto schrittweise mit Gauß-Rauschen überlagern, bis nur noch bunter „Fernseh-Schnee“ übrig bleibt). Ein scharfes Foto *in einem einzigen Sprung* aus dem Nichts zu malen, ist extrem schwer. **Aber** wenn ein neuronales Netz nur lernen muß, **einen winzigen Hauch Nebel wegzunehmen**, und diesen kleinen Schritt 20- bis 50-mal hintereinander wiederholt, läuft der Film buchstäblich rückwärts: aus dem Rauschen taucht ein gestochen scharfes Bild auf!

Um moderne Bild-KIs wie **Stable Diffusion** oder **Flux** wirklich vollständig zu verstehen (sowohl **Training** als auch **Inferenz**!), teilen wir das Gesamtsystem in **vier klare Phasen**:

#### Phase 0: Die zwei vorab trainierten und eingefrorenen Helfer (Latent Diffusion)

Ein hochauflösendes RGB-Bild mit `512 × 512 × 3` Pixeln besteht aus **`786.432` Einzelzahlen**. Auf fast einer Million Zahlen 50 Diffusionsschritte hintereinander zu rechnen, wäre gewaltig langsam und teuer. **Rombach et al. (2022)** (LMU München & Universität Heidelberg) lösten dieses Problem mit **Latent Diffusion** (*Stable Diffusion*) [@rombach2022ldm], indem zwei spezialisierte neuronale Netze **vorab trainiert und anschließend eingefroren** werden:
1. **Variational Autoencoder (VAE (der „ZIP-Packer“ für Bilder)):** Der VAE wird selbstüberwacht auf Millionen Fotos darauf trainiert, ein `512 × 512 × 3`-Bild auf ein winziges **Latent-Gitter von `64 × 64 × 4` = `16.384` Werten** zusammenzupacken (*Encoder*) und daraus wieder nahezu verlustfrei zurückzuentpacken (*Decoder*). Das ist **48-mal kleiner**: menschlich unwichtige Hochfrequenz-Pixeldetails werden wegkomprimiert, die Bildbedeutung bleibt erhalten! Die gesamte Diffusion findet ausschließlich in diesem kompakten Latent-Raum statt.
2. **Text-Encoder (CLIP / T5 (der „Übersetzer“)):** Wie weiß das Modell, *was* es aus dem Rauschen formen soll? **CLIP** (*Contrastive Language-Image Pre-training*, **Radford et al. 2021**) wurde vorab kontrastiv auf Hunderten Millionen `(Bild, Bildunterschrift)`-Paaren trainiert, so daß zusammenpassende Texte und Bilder nah beieinander im selben Vektorraum liegen [@radford2021clip]. Der eingefrorene Text-Encoder übersetzt den Nutzer-Prompt in Bedeutungsvektoren, die per **Cross-Attention** (**Vorlesung 10**) jeden Schritt des Entrauschers steuern (moderne Modelle wie Flux/SD3 kombinieren CLIP zusätzlich mit einem starken T5-Sprach-Encoder für lange, präzise Prompts).

![Latent-Diffusion-Gesamtarchitektur: CLIP-Text-Encoder, 48x kleinerer Latent-Raum mit Entrauscher und VAE-Decoder](/diagrams/11-latent-diffusion-pipeline.drawio.svg)

*Abbildung 5: Zusammenspiel der drei neuronalen Netze in Latent Diffusion (Rombach et al. 2022): CLIP übersetzt den Text, der Entrauscher arbeitet 48-mal schneller im komprimierten Latent-Raum, und der VAE-Decoder entpackt am Ende die scharfen Pixel.*

:::slides-only{minutes="3.0" subtitle="Ein Tropfen Tinte im Wasser und warum wir 20–50 kleine Schritte gehen"}
### Diffusion: Die Kernidee & Phase 0 (VAE + CLIP)
![Latent-Diffusion-Architektur mit CLIP, Latent-Raum und VAE](/diagrams/11-latent-diffusion-pipeline.drawio.svg)

> **Warum das funktioniert [@sohldickstein2015diffusion; @ho2020ddpm; @rombach2022ldm]:** Statt ein Bild in *einem* Sprung zu erfinden, lernt das Netz nur, pro Schritt ein bißchen Nebel wegzunehmen, und dank **VAE (48× kleiner)** und **CLIP (Text-Kompaß)** klappt das sogar auf einer einzelnen GPU!
<!-- notes -->
Nutzen Sie hier unbedingt die Tinten-Metapher! Machen Sie klar, was „Phase 0 (eingefroren)“ bedeutet: VAE und CLIP werden einmalig vorab trainiert und beim eigentlichen Diffusion-Training nicht mehr verändert. Die Zahl 48× (786.432 vs. 16.384 Werte) merken sich alle sofort.
:::

#### Phase 1 (Training) und Phase 2 (Inferenz) im direkten Vergleich

Viele Darstellungen zeigen nur die Bilderzeugung (*Inferenz*) und lassen offen, **wie das Diffusionsnetz überhaupt trainiert wird**. Dabei ist das Training erstaunlich schlicht und nutzt exakt die Bausteine aus **Vorlesung 04 (MSE-Verlust)** und **Vorlesung 07 (Backpropagation + AdamW)**:

- **Phase 1: Training des Diffusionsnetzes (5 Schritte pro Trainingsbatch):**
  1. Ein echtes Trainingsfoto $x_0$ (mit Bildbeschreibung $c$) wird durch den eingefrorenen **VAE-Encoder** in sein sauberes Latent $z_0$ komprimiert.
  2. Wir ziehen einen zufälligen Rausch-Zeitschritt $t \in \{1, \dots, 1000\}$ und reines Gauß-Rauschen $\varepsilon \sim \mathcal{N}(0, I)$. Dank einer geschlossenen Formel des **Noise-Schedules** $\bar{\alpha}_t$ müssen wir im Training *nicht* 500-mal hintereinander rauschen, sondern mischen $z_t$ in **einem einzigen direkten Schritt**:
     $$
     z_t = \sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon
     $$
  3. Das Diffusionsnetz $\varepsilon_\theta$ (U-Net oder DiT) erhält das verrauschte Latent $z_t$, den Zeitschritt $t$ und den Textvektor $\text{CLIP}(c)$ und soll **genau das hinzugefügte Rauschen $\hat{\varepsilon}$ erraten**! *(Wichtiger Trick für später: In rund 10–15 % aller Trainingsschritte lassen wir den Text $c$ bewußt leer. Genau dadurch lernt das Netz sowohl bedingte als auch unbedingte Vorhersagen: die Voraussetzung für **Classifier-Free Guidance** [@ho2022cfg]!)*
  4. Wir messen den simplen **MSE-Regressionsverlust** (**Vorlesung 04**) zwischen echtem und geschätztem Rauschen:
     $$
     \mathcal{L}(\theta) = \bigl\|\varepsilon - \varepsilon_\theta(z_t, t, c)\bigr\|^2
     $$
  5. **Backpropagation & AdamW** (**Vorlesung 07**) passen die Gewichte $\theta$ des Diffusionsnetzes an (VAE und CLIP bleiben unverändert!).

- **Phase 2: Inferenz / Bilderzeugung (20 bis 50 Schritte rückwärts):**
  1. Jetzt sind alle Gewichte eingefroren. Wir starten mit reinem Zufallsrauschen $z_T \sim \mathcal{N}(0, I)$ und dem Textvektor des Nutzer-Prompts.
  2. In jedem Schritt schätzt das Netz den Rauschanteil zweimal: einmal *ohne* Text ($\hat{\varepsilon}_{\varnothing}$) und einmal *mit* Text ($\hat{\varepsilon}_c$). Mit der **Guidance Scale $w$ (*Classifier-Free Guidance*, CFG)** [@ho2022cfg] verstärken wir den Einfluß des Prompts:
     $$
     \hat{\varepsilon}_{\text{CFG}} = \hat{\varepsilon}_{\varnothing} + w \cdot (\hat{\varepsilon}_c - \hat{\varepsilon}_{\varnothing})
     $$
     *(Bei $w = 1$ wirkt der Prompt normal; bei $w \approx 5\text{–}7$ folgt das Bild dem Prompt sehr treu; zu hohes $w > 12$ führt zu übersättigten, unnatürlichen Artefakten.)*
  3. Ein **Scheduler / Sampler** (z. B. DDIM, Euler) zieht einen kontrollierten Teil dieses Rauschens ab ($z_t \to z_{t-1}$). In den ersten Schritten entstehen grobe Bildkomposition und Licht, in den letzten Schritten feine Texturen und Kanten.
  4. Nach dem letzten Schritt ($z_0$) entpackt der eingefrorene **VAE-Decoder** das `64 × 64 × 4`-Latent in das fertige, scharfe RGB-Bild!

![Diffusion Schritt für Schritt: Phase 1 Training mit 1-Schritt-Rauschen und MSE-Verlust oben vs. Phase 2 Inferenz mit 20-50 Entrausch-Schritten unten](/diagrams/11-diffusion-training-inferenz.drawio.svg)

*Abbildung 6: Direkter Vergleich von Training (oben: 1 direkter Rausch-Schritt + MSE-Verlust) und Inferenz (unten: 20–50 Rückwärts-Schritte aus reinem Zufall).*

:::slides-only{minutes="3.5" subtitle="Rauschen erkennen lernen (MSE + Backprop) und dann rückwärts abziehen"}
### Phase 1 (Training) & Phase 2 (Inferenz) im direkten Vergleich
![Training vs. Inferenz bei Diffusionsmodellen](/diagrams/11-diffusion-training-inferenz.drawio.svg)

> **Das ganze Trainingsgeheimnis:** Das Netz sieht verrauschte Bilder und minimiert den simplen **MSE-Fehler** zwischen echtem und geschätztem Rauschen (VL 04 & VL 07). Durch **15 % leere Prompts im Training** lernt es gratis die Text-Steuerung (**CFG**, [@ho2022cfg])!
<!-- notes -->
Gehen Sie ruhig einmal klar durch beide Reihen: Oben (Training) dauert ein Schritt nur 1 Matrix-Durchlauf, weil man das Rauschen bei beliebigem t direkt draufaddieren kann: kein 50-Schritt-Loop! Unten (Inferenz) läuft genau dieser Loop 20–50× rückwärts.
:::

#### Phase 3: Blick in den Entrauscher: U-Net (SD 1.5/XL) vs. Diffusion Transformer / DiT + Flow Matching (SD3/Flux)

Was genau steckt im Block **„Entrauscher“**? Hier fand zwischen 2022 und 2024 ein faszinierender Architekturwechsel statt, der **Vorlesung 08 (CNNs & Vision Transformer)** und **Vorlesung 10 (Transformer)** in einem einzigen System vereint:

- **Generation 1: U-Net (Stable Diffusion 1.5 & SDXL, 2022–2023):** Ein klassisches Faltungsnetz (**CNN aus VL 08**), das das `64 × 64`-Latent stufenweise herunterskaliert (Encoder), im `8 × 8`-Bottleneck global per **Self- und Cross-Attention** mit dem Text abgleicht und anschließend wieder hochskaliert (Decoder). Entscheidend sind die **Skip-Connections**, die hochaufgelöste Kanten-Informationen direkt vom Encoder zum Decoder durchreichen, damit das Bild nicht verwaschen wird [@rombach2022ldm].
- **Generation 2: Diffusion Transformer (DiT) + Flow Matching (SD3 & Flux, ab 2024):** **Peebles und Xie (2023)** ersetzten das U-Net vollständig durch einen **Transformer** [@peebles2023dit]: Das `64 × 64`-Latent wird genau wie beim **Vision Transformer (ViT aus VL 08)** in kleine `2 × 2`-Patches zerlegt, mit Positionskodierung (**RoPE aus VL 10**) versehen und gemeinsam mit den Text-Tokens durch $N$ gestapelte Transformer-Blöcke geschickt. Das skaliert genauso sauber wie ein LLM und führt zu dramatisch besserer **Text-Lesbarkeit** und Szenen-Komposition! Gleichzeitig ersetzt **Flow Matching** (**Lipman et al. 2023**) die gekrümmten Zufallspfade klassischer Diffusion durch **geradlinige Transportpfade** zwischen Bild $z_0$ und Rauschen $\varepsilon$ ($z_t = (1-t)z_0 + t\varepsilon$, Ziel: Geschwindigkeitsfeld $v = \varepsilon - z_0$) [@lipman2023flow]; dadurch genügen oft schon **4 bis 20 statt 50 Inferenzschritte**!

![Technischer Schaltplan-Vergleich: U-Net (Stable Diffusion 1.5/XL) links vs. Diffusion Transformer DiT + Flow Matching (SD3/Flux) rechts](/diagrams/11-unet-vs-dit-schaltplan.drawio.svg)

*Abbildung 7: Technischer Schaltplan-Vergleich der beiden Entrauscher-Generationen (Signalfluß strikt von unten nach oben): CNN-U-Net mit Skip-Connections (links) gegenüber Patch-Transformer DiT mit Flow Matching (rechts).*

:::slides-only{minutes="3.0" subtitle="Wie Vorlesung 08 (CNNs / ViT) und Vorlesung 10 (Transformer) in Flux & SD3 verschmelzen"}
### Phase 3: Technischer Schaltplan: U-Net vs. DiT + Flow Matching
![Schaltplan-Vergleich U-Net vs. Diffusion Transformer DiT](/diagrams/11-unet-vs-dit-schaltplan.drawio.svg)

> **Großer Kursbogen:** **U-Net** nutzt Faltungen & Skip-Connections (VL 08); **DiT** zerlegt das Latent in Patches (ViT, VL 08) und verarbeitet Bild + Text gemeinsam im **Transformer** (VL 10). **Flow Matching** begradigt den Weg aus dem Nebel!
<!-- notes -->
Wie beim Schaltplan-Vergleich Dense vs. MoE in Vorlesung 10 lesen wir beide Blöcke strikt von unten nach oben. Studierende erleben hier einen echten Aha-Moment: Alles aus VL 08 (Conv2D, Skip-Connections, ViT-Patches) und VL 10 (Self-Attention, RoPE, SwiGLU) taucht in modernen Bildgeneratoren direkt wieder auf!
:::

:::vertiefung{title="Mathematische Vertiefung: DDPM-Noise-Schedule, Classifier-Free Guidance & Flow Matching"}
**1. Warum man im Training nur einen einzigen Schritt braucht (Ho et al. 2020):**
Im Vorwärtsprozeß addiert jeder kleine Schritt $t$ ein winziges Gauß-Rauschen mit Varianz $\beta_t \in (0, 1)$ und Signal-Faktor $\alpha_t = 1 - \beta_t$:
$$
q(z_t \mid z_{t-1}) = \mathcal{N}\!\left(\sqrt{\alpha_t}\,z_{t-1},\; \beta_t I\right)
$$
Da die Summe unabhängiger Gauß-Verteilungen wieder gaußisch ist, läßt sich mit dem kumulativen Produkt $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$ jeder beliebige Zwischenzustand direkt aus $z_0$ berechnen:
$$
z_t = \sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
$$
**Nichol und Dhariwal (2021)** zeigten, daß der ursprüngliche **lineare Schedule** ($\beta_t$ linear von $10^{-4}$ auf $0{,}02$) das Signal-zu-Rausch-Verhältnis $\text{SNR}(t) = \bar{\alpha}_t / (1 - \bar{\alpha}_t)$ viel zu früh zerstört; ihr **Cosine-Schedule** baut das Signal deutlich gleichmäßiger ab [@nichol2021improved].

**2. Vom gekrümmten DDPM-Pfad zum geraden Flow Matching (Lipman et al. 2023):**
Statt einer stochastischen Rückwärts-Markow-Kette definiert **Flow Matching** (Rectified Flow) eine einfache lineare Interpolation zwischen sauberem Latent $z_0$ und Rauschen $\varepsilon$ für kontinuierliches $t \in [0, 1]$:
$$
z_t = (1 - t)\,z_0 + t\,\varepsilon \quad \Longrightarrow \quad \frac{\mathrm{d}z_t}{\mathrm{d}t} = \varepsilon - z_0
$$
Das DiT-Netz $v_\theta(z_t, t, c)$ lernt einfach dieses konstante Geschwindigkeitsfeld über $\mathcal{L}_{\text{FM}} = \|v_\theta(z_t, t, c) - (\varepsilon - z_0)\|^2$. Weil die Pfade nahezu gerade verlaufen, lösen numerische ODE-Solver das Entrauschen in deutlich weniger Schritten als klassische DDPMs [@lipman2023flow].
:::

### 4.3 Case Study Teil B: Echtes 2D-DDPM-Training & Bild-Noise-Schedule in PyTorch

Damit alle Phasen von Diffusion nicht abstrakt bleiben, haben wir in `assets/figures/src/measure_vl11_diffusion.py` ein echtes, kompaktes **konditionales 2D-Diffusionsmodell** (`39.858` Parameter, Cosine-Schedule mit $T = 50$ Schritten, `15 %` CFG-Label-Dropout) über `600` Epochen auf einer 2-Klassen-Verteilung (*Zwei Monde*) in PyTorch trainiert:

![Echtes PyTorch-2D-DDPM: MSE-Trainingskurve, gelerntes Rausch-Vektorfeld, Reverse-Entrauschen und CFG-Steuerung](/figures/11-diffusion-2d-training-inferenz.png)

*Abbildung 8: Alle vier Phasen aus einem echten PyTorch-Trainingslauf: (A) Der MSE-Rausch-Fehler sinkt von `0,948` auf `0,314`. (B) Das gelernte Vektorfeld $-\hat{\varepsilon}_\theta$ zeigt von überall gezielt auf beide Zielformen. (C) Unbedingtes Entrauschen aus reinem Zufallsrauschen ($t = 50 \to 0$). (D) Prompt-/Klassen-Steuerung per Classifier-Free Guidance ($w = 3{,}0$).*

Und wie sieht derselbe Forward-Prozeß auf einem echten, hochauflösenden Motiv aus? Abbildung 9 wendet exakt die geschlossene DDPM-Gleichung $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$ auf unsere *Puente Romano de Córdoba* an und stellt den **Linear-** dem **Cosine-Schedule** sowie den **48×-Latent-Gewinn** gegenüber:

![Forward-Rauschen auf der Puente Romano de Córdoba, Linear vs. Cosine Noise-Schedule und 48x-Latent-Effizienz](/figures/11-diffusion-noise-schedule.png)

*Abbildung 9: Oben: Realer Forward-Prozeß von $t = 0$ bis $t = 999$ unter dem Cosine-Schedule. Unten links: Beim linearen Schedule ist das Signal schon bei $t = 500$ fast weg. Unten rechts: Durch den VAE sinkt die Rechenlast pro Diffusionsschritt um den Faktor 48.*

:::slides-only{minutes="3.0" subtitle="Echtes 2D-DDPM-Training in PyTorch: Von zufälligem Chaos zum präzisen Pfeilfeld"}
### Case Study Teil B: Diffusion-Training & CFG live gemessen
![PyTorch 2D-DDPM Training, Vektorfeld, Inferenz und CFG](/figures/11-diffusion-2d-training-inferenz.png)

> **Was wir hier wirklich trainiert haben (`39.858` Parameter, 600 Epochen):** In **Panel A** sinkt der simple MSE-Fehler; **Panel B** zeigt das gelernte „Zurück-zum-Bild“-Pfeilfeld; **Panel C & D** zeigen, wie reine Rauschpunkte per **CFG** gezielt in Prompt A oder Prompt B fließen.
<!-- notes -->
Weisen Sie darauf hin, daß die Studierenden genau dieses 2D-DDPM im begleitenden PyTorch-Notebook (cuda / Apple Silicon mps / cpu) in unter 10 Sekunden selbst auf ihrem eigenen Laptop trainieren können und im Browser-Simulator per Epochen-Slider den Lernprozeß von Epoche 1 bis 600 abfahren können!
:::

:::slides-only{minutes="2.5" subtitle="Linear vs. Cosine Schedule und warum der 48×-Latent-Trick unverzichtbar ist"}
### Noise-Schedule am echten Bild & interaktives Diffusions-Labor
![Forward-Noise am echten Bild, Linear vs. Cosine Schedule und 48x Latent-Raum](/figures/11-diffusion-noise-schedule.png)

> **Ausprobieren im Webbook:** Im **3-Tab-Diffusions-Labor** schieben Sie selbst den **Epochen-Slider (Training)**, starten die **Entrausch-Animation mit CFG-Regler** und verrauschen das Foto live unter Linear- vs. Cosine-Schedule (ergänzend: [Diffusion Explainer](https://poloclub.github.io/diffusion-explainer/)).
<!-- notes -->
Der interaktive Diffusion Explainer von Georgia Tech (poloclub.github.io/diffusion-explainer) ist eine wunderbare Ergänzung zu unserem eigenen 3-Tab-Simulator, der explizit auch das Training (Epochen-Slider) sichtbar macht.
:::

Testen Sie jetzt alle drei Phasen (**Training**, **Inferenz & CFG** sowie **Bild-Noise-Schedule & 48×-Latent-Raster**) direkt hier im interaktiven Browser-Labor (100 % offline; für den kompletten eigenen PyTorch-Trainingslauf nutzen Sie [11_grounding_und_diffusion_pytorch.ipynb](/notebooks/exercises/11_grounding_und_diffusion_pytorch.ipynb) bzw. die [Musterlösung](/notebooks/solutions/11_grounding_und_diffusion_pytorch_loesung.ipynb) mit automatischer `cuda → mps → cpu`-Wahl):

:::marimo{title="Interaktives Diffusions-Labor: Training (Epochen), Inferenz (CFG) & Noise-Schedule" source="/notebooks/marimo/11_diffusion_training_und_inferenz.py" description="Beobachten Sie im 1. Tab per Epochen-Klick, wie ein echtes PyTorch-DDPM sein Vektorfeld lernt, steuern Sie im 2. Tab Reverse Denoising und Classifier-Free Guidance (w), und testen Sie im 3. Tab Linear- vs. Cosine-Schedule sowie das 48x kleinere Latent-Raster."}
:::

### 4.4 Bild-Prompting in der Praxis: Vom vagen Wunsch zum strukturierten JSON-Schema & Blueprint-Infografik

Genau wie bei Text-LLMs entscheidet die **Präzision des Prompts** über die Qualität und Steuerbarkeit einer Bild-KI. Ein kurzer, vager Satz überläßt dem Modell fast alle gestalterischen Entscheidungen (Licht, Perspektive, Objektiv, Farbtemperatur): das Ergebnis wirkt meist wie ein beliebiges Standard-Stockfoto. Ein **strukturierter JSON-Prompt** dagegen spezifiziert Motiv, Umgebung, Beleuchtung, Kameraobjektiv (`85mm f/1.8`), Blickwinkel, Stil und explizite Grenzen (*Constraints*) punktgenau:

```json
{
  "subject": "Junge/r Studierende/r über ein aufgeschlagenes Mathematik-Notizbuch gebeugt, handgeschriebene Gleichungen und Bleistift",
  "setting": "Historische Universitätsbibliothek mit hohen dunklen Eichenregalen im unscharfen Hintergrund",
  "lighting": "Warmes Abendlicht einer grünen Messing-Schreibtischlampe, kühle Dämmerung durch Bogenfenster",
  "camera": { "lens": "85mm f/1.8", "angle": "Leichte Schrägansicht über die Schulter", "depth_of_field": "Gering (Bokeh)" },
  "style": "Analoge 35mm-Dokumentarfotografie, dezentes Filmkorn, natürliche Schatten",
  "constraints": ["Kein Text-Overlay", "Keine Wasserzeichen", "Realistische Hände und Schatten"]
}
```

Abbildung 10 zeigt den direkten Vorher-Nachher-Vergleich zweier eigener Bilder (generiert mit **Google Nano Banana / Gemini**, transparent gekennzeichnet nach Art. 50 EU AI Act):

![Direkter Bild-Prompting-Vergleich: Vager 5-Wort-Prompt links vs. strukturierter JSON-Prompt rechts (KI-generiert mit Nano Banana)](/figures/11-prompt-vergleich-bibliothek.jpg)

*Abbildung 10: Vager 5-Wort-Prompt (links: glatte Stockfoto-Optik) gegenüber strukturiertem JSON-Prompt (rechts: gezielte Lichtführung, 85mm-Schärfentiefe und analoger Dokumentarstil). Beide Bilder KI-generiert mit Google Nano Banana (Gemini) gemäß Art. 50 EU AI Act.*

Noch dramatischer ist der Fortschritt beim **Text-Rendering und bei technischen Infografiken**. Während frühe Diffusionsmodelle (2022) statt lesbarer Buchstaben nur verzerrten Zeichensalat erzeugten, verbinden moderne multimodale bzw. DiT-basierte Bildmodelle (2025/2026) Fotografie, technische Blaupausen-Linien und präzise **zweisprachige Beschriftungen** in einem einzigen Durchgang, hier illustriert am Beispiel der römischen **Puente Romano de Córdoba** (mit Blick auf die Mezquita-Kathedrale) sowie der **Catedral de Sevilla mit La Giralda**:

![Architektur-Blueprint-Infografik der Puente Romano de Córdoba mit Mezquita-Kathedrale und fünf zweisprachigen Beschriftungen (KI-generiert mit Nano Banana)](/figures/11-blueprint-puente-romano-cordoba.jpg)

*Abbildung 11: Moderne multimodale Bild-KI kombiniert Fotografie mit präzisen weißen Blueprint-Annotationen und fehlerfreier zweisprachiger Beschriftung (KI-generiert mit Google Nano Banana gemäß Art. 50 EU AI Act).*

![Zweites Architektur-Blueprint-Beispiel im Webbook: Catedral de Sevilla und La Giralda mit zweisprachigen Beschriftungen (KI-generiert mit Nano Banana)](/figures/11-blueprint-catedral-sevilla.jpg)

*Abbildung 12: Ergänzendes Webbook-Beispiel: Catedral de Sevilla & La Giralda mit fünf zweisprachigen Architektur-Annotationen (KI-generiert mit Google Nano Banana gemäß Art. 50 EU AI Act). Dennoch gilt auch hier: Jede Maßangabe und jeder Zeigerpfeil muß fachlich gegenprüft werden: Bild-KIs können genauso faktisch halluzinieren wie Text-LLMs!*

:::slides-only{minutes="2.5" subtitle="Wie ein strukturiertes JSON-Schema Licht, Kamera und Bildwirkung steuert"}
### Bild-Prompting: Vager Satz vs. strukturierter JSON-Prompt
![Bild-Prompting-Vergleich: Vager 5-Wort-Prompt vs. strukturierter JSON-Prompt](/figures/11-prompt-vergleich-bibliothek.jpg)

> **Gleiche Regel wie bei Text-LLMs:** Wer Licht, Perspektive, Stil und Grenzen (*Constraints*) nicht vorgibt, überläßt dem Modell den generischen Durchschnitt. *(Beide Bilder KI-generiert mit Nano Banana: gekennzeichnet nach Art. 50 EU AI Act.)*
<!-- notes -->
Der Nebeneinander-Vergleich spricht komplett für sich! Verweisen Sie auf das JSON-Schema im Webbook: Genau wie bei Text-Prompts bringt saubere Strukturierung (Subject, Setting, Lighting, Camera, Style, Constraints) gewaltig mehr Kontrolle.
:::

:::slides-only{minutes="2.0" subtitle="Vom unleserlichen Buchstabensalat (2022) zu präzisen zweisprachigen Infografiken (2025/2026)"}
### Moderne Text- & Infografik-Fähigkeit (DiT & Multimodalität)
![Architektur-Blueprint-Infografik Puente Romano de Córdoba (KI-generiert mit Nano Banana)](/figures/11-blueprint-puente-romano-cordoba.jpg)

> **Sprung durch DiT & native Multimodalität:** Korrekte zweisprachige Labels und maßstabsgetreue Linien gelingen heute oft im ersten Versuch: **trotzdem gilt Prüfpflicht:** auch Bild-KIs halluzinieren Zahlen oder setzen Pfeile daneben! *(KI-generiert, Art. 50 EU AI Act.)*
<!-- notes -->
Zeigen Sie den Studierenden im Hörsaal den Fortschritt: Jedes der 5 zweisprachigen Labels sitzt sauber. Erwähnen Sie aber ganz ehrlich unsere eigene Qualitätskontrolle beim Erstellen dieser Vorlesung: Bei einem parallelen Testbild (Kölner Dom) zeigte ein Pfeil „Langhaus“ fälschlicherweise auf den Ostchor: genau wie bei Text-LLMs bleibt fachliche Gegenprüfung Pflicht!
:::

### 4.5 Risiken, Urheberrecht und Kennzeichnungspflichten bei generativer KI

So faszinierend die Ergebnisse moderner Text- und Bildmodelle sind, so gravierend sind ihre gesellschaftlichen und rechtlichen Risiken; hier schließen wir direkt an **Vorlesung 09** an:

1. **Deepfakes, Desinformation & Identitätsmißbrauch:** Fotorealistische Bilder, Stimmenklone und Videos lassen sich heute in Sekunden erzeugen. Der **Digital Omnibus on AI** (`VO (EU) 2026/1744`) hat daher sogar die Verbotsliste in **Art. 5 EU AI Act** ab Dezember 2026 ausdrücklich um Systeme zur Erstellung nicht-einvernehmlicher intimer Deepfakes erweitert [@eu2026omnibus].
2. **Urheberrecht & Trainingsdaten:** Bild- und Sprachmodelle wurden auf Milliarden geschützter Werke trainiert; weltweit laufen Verfahren zur Abgrenzung von Text-und-Data-Mining-Schranken gegenüber unzulässiger Vervielfältigung sowie zur Schutzfähigkeit rein KI-generierter Ausgaben.
3. **Transparenz- & Kennzeichnungspflicht (**Art. 50 EU AI Act**, wirksam seit 2026):** Anbieter generativer Systeme müssen synthetische Audio-, Bild-, Video- und Textinhalte **maschinenlesbar als KI-generiert kennzeichnen**, und professionelle Betreiber müssen Deepfakes sowie rein KI-erzeugte Nachrichtenbeiträge gegenüber Menschen klar offenlegen [@eu2024aiact; @eu2026omnibus].
4. **Technische Gegenmaßnahme: C2PA (*Content Credentials*) & Wasserzeichen:** Der offene Industriestandard **C2PA** (*Coalition for Content Provenance and Authenticity*) verknüpft Mediendateien mit kryptographisch signierten Herkunftsnachweisen (*Wer hat dieses Foto aufgenommen oder mit welchem KI-Modell erzeugt und wie bearbeitet?*) [@c2pa2024spec]. Ergänzt durch unsichtbare Wasserzeichen (z. B. SynthID) bildet Provenienz: nicht das hoffnungslose Wettrüsten rein statistischer „KI-Detektoren“: den nachhaltigsten Weg zu digitaler Vertrauenswürdigkeit.

:::slides-only{minutes="2.5" subtitle="Anschluß an Vorlesung 09: Rechtliche Pflichten und technische Herkunftsnachweise"}
### Risiken, Urheberrecht & Kennzeichnung bei generativer KI
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Zentrale Risiken in der Praxis</strong>
<ul>
<li><strong>Deepfakes &amp; Desinformation:</strong> Fotorealistische Fälschungen und Stimmenklone (nicht-einvernehmliche intime Deepfakes unter <strong>Art. 5 EU AI Act</strong> verboten [@eu2026omnibus]).</li>
<li><strong>Urheberrecht &amp; Markenrechte:</strong> Trainingsdaten-Streitfragen; geschützte Figuren/Marken nicht ungeprüft veröffentlichen!</li>
<li><strong>Bias-Verstärkung:</strong> Bildmodelle reproduzieren Stereotype aus Web-Bilddaten (z. B. bei Berufen).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Gegenmaßnahmen &amp; Recht (Stand 2026)</strong>
<ul>
<li><strong>Art. 50 EU AI Act (wirksam seit 2026):</strong> Pflicht zur maschinenlesbaren Kennzeichnung synthetischer Medien &amp; Offenlegung von Deepfakes [@eu2024aiact; @eu2026omnibus].</li>
<li><strong>C2PA Content Credentials [@c2pa2024spec]:</strong> Kryptographische Herkunftssignatur statt unzuverlässiger „KI-Detektoren“.</li>
<li><strong>Unsichtbare Wasserzeichen:</strong> Robuste Markierung direkt bei der Bilderzeugung.</li>
</ul>
</div>
</div>
</div>

> **Gute wissenschaftliche & berufliche Praxis:** Kennzeichnen Sie KI-generierte Bilder und Texte transparent (so wie in dieser Vorlesung) und prüfen Sie jede Fakten- oder Bildaussage eigenverantwortlich.
<!-- notes -->
Hier schließt sich der Kreis zu Vorlesung 09 (EU AI Act). Betonen Sie, daß statistische „KI-Text-Detektoren“ notorisch hohe Falsch-Positiv-Raten haben (besonders bei Nicht-Muttersprachlern): kryptographische Herkunftsnachweise wie C2PA sind der weit seriösere technische Weg.
:::

---

## Zusammenfassung und Ausblick

*Stufe 4: Reflexion*

### Ehrliche Gesamtbilanz generativer KI

Nach zwei Vorlesungen über Aufbau und Praxis moderner Sprach- und Bildmodelle lohnt eine nüchterne Bilanz jenseits von Hype und pauschaler Ablehnung:

| Stärken generativer KI | Systematische Grenzen & Herausforderungen |
|---|---|
| Hohe Geschwindigkeit und Entlastung bei Entwürfen, Zusammenfassungen, Code, Übersetzungen und visuellen Skizzen | **Halluzinationen sind prinzipbedingt unvermeidbar** (kein symbolisches Wahrheitsverständnis; Fachwissen zur Prüfung bleibt Pflicht!) |
| Flexibles Kontextverständnis und starke Wirkung durch strukturierte Prompts + externes Grounding | **Empfindlichkeit** gegenüber Formulierungen, langen Multi-Turn-Chats, Kontamination und Prompt Injection |
| Dynamischer Wettbewerb durch offene Gewichte (*Open Weights* wie Qwen, Llama, Flux) neben Cloud-Modellen | **Hoher Energie-, Rechen- und Infrastrukturbedarf**, Datenschutz-/IP-Fragen und offene Urheberrechtsfragen |
| Demokratisierung kreativer und analytischer Werkzeuge für alle Fachrichtungen | Risiko von Deepfakes, Bias-Verstärkung und unkritischer Abhängigkeit (*Automation Bias*) |

:::slides-only{minutes="2.5" subtitle="Nüchterne Einordnung jenseits von Hype und Ablehnung"}
### Zusammenfassung: Stärken vs. Grenzen generativer KI
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Wo generative KI echten Mehrwert schafft</strong>
<ul>
<li>Enorme Beschleunigung bei Entwürfen, Strukturierung, Code, Übersetzung und visueller Ideenfindung.</li>
<li>Mit <strong>sauberen Prompts + Grounding</strong> (Markdown-Ordner, Hybrid-RAG, Graph) hochproduktiv auf eigenen Dokumenten.</li>
<li>Starke <strong>Open-Weight-Modelle</strong> (Qwen3, Llama, Flux) ermöglichen Unabhängigkeit und lokalen Datenschutz.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wo menschliche Verantwortung unverzichtbar bleibt</strong>
<ul>
<li><strong>Fachwissen bleibt Pflicht:</strong> Wer das Gebiet nicht versteht, erkennt plausibel klingende Halluzinationen nicht!</li>
<li><strong>Grenzen kennen:</strong> Multi-Turn-Abbau, Prompt Injection, Urheberrecht, Energieverbrauch &amp; Datenschutz/IP.</li>
<li><strong>Goldene Regel:</strong> Erst Diagnose (5 Phasen), dann minimaler Hebel (Prompting → Grounding → Fine-Tuning).</li>
</ul>
</div>
</div>
</div>

> **Take-Home Message von Vorlesung 11:** Generative KI ist ein hervorragender **Verstärker für kompetente Menschen**, aber ein gefährlicher Autopilot, sobald man die fachliche Kontrolle aus der Hand gibt.
<!-- notes -->
Fassen Sie die Vorlesung nüchtern zusammen. Besonders der erste Punkt rechts („Fachwissen bleibt Pflicht“) ist die wichtigste Botschaft für Studierende aller Disziplinen: KI macht das eigene Studium nicht überflüssig, sondern verlagert es vom stumpfen Auswendiglernen hin zu Kritikfähigkeit, Strukturierung und Urteilskraft.
:::

### Ausblick: Native Multimodalität, World Models und die Brücke zu Vorlesung 12 & 13

Die Grenzen zwischen Text-, Bild-, Audio- und Videomodellen lösen sich derzeit rasant auf:
- **Native Multimodalität:** Statt getrennter Pipelines (Text-Encoder + Bild-Entrauscher) verarbeiten moderne Foundation Models Text-, Bild-, Audio- und Video-Tokens in einer **einzigen gemeinsamen Architektur** und können Bilder direkt im Dialog iterativ bearbeiten.
- **Videogenerierung & World Models:** Diffusions-Transformer erzeugen heute nicht nur Einzelbilder, sondern zeitlich konsistente Videosequenzen (3D-Raum-Zeit-Patches): erste Vorstufen sogenannter **World Models**, die physikalische Abläufe der realen Welt simulieren können.
- **Was fehlt unseren Systemen aus Vorlesung 11 aber noch?** Selbst mit perfektem Prompt und sauberem Grounding bleibt das Sprachmodell **passiv**: Ein externes Python-Skript legt Kontext hinein, und das Modell gibt einmalig Text zurück. Es kann **nicht selbstständig recherchieren**, keine eigenen Dateien per `grep` durchsuchen oder in **Karpathys `AGENTS.md`-Wiki** verknüpfen, keine Werkzeuge ausführen und keine Fehler in einer Schleife korrigieren. Genau diesen nächsten großen Schritt gehen wir in **Vorlesung 12 (*Agentic AI*)**: inklusive **Research Agent**, **Literatur- & Quellen-Prüf-Subagent** (als direkte Antwort auf *Mata v. Avianca*!), dem **vollständigen lokalen Self-Hosting-Tutorial (Ollama / LM Studio)** sowie **automatisierten Evals**! Und in **Vorlesung 13 (*Reinforcement Learning*)** schließen wir den Kursbogen mit Belohnungslernen, **Reasoning-Modellen** und **echtem Recursive Self-Improvement (RSI)**.

:::slides-only{minutes="2.5" subtitle="Warum passive Prompts nicht reichen und was in den letzten beiden Wochen folgt"}
### Ausblick & Brücke zu Vorlesung 12 (Agentic AI) & 13 (RL)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Nächste Welle generativer Modelle</strong>
<ul>
<li><strong>Native Multimodalität:</strong> Text, Bild, Audio und Video in <em>einer</em> gemeinsamen Architektur statt getrennter Pipelines.</li>
<li><strong>Videomodelle &amp; World Models:</strong> Raum-Zeit-Diffusion simuliert physikalische Abläufe (Brücke zu Robotik &amp; Simulation).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Was heute noch fehlt → Vorlesung 12 &amp; 13</strong>
<ul>
<li><strong>Grenze heute:</strong> Ein einzelner Prompt + statisches Skript ist passiv: das Modell kann nicht selbst handeln oder prüfen.</li>
<li><strong>Vorlesung 12 (Agentic AI):</strong> ReAct-Schleife, Tools, <strong>Karpathys <code>AGENTS.md</code>-Wiki</strong>, Research- &amp; Quellen-Prüf-Subagent, <strong>Self-Hosting (Ollama)</strong> &amp; <strong>Evals</strong>!</li>
<li><strong>Vorlesung 13 (RL):</strong> Wie Belohnungen Reasoning-Modelle &amp; echtes <strong>RSI</strong> antreiben.</li>
</ul>
</div>
</div>
</div>

> **Nächste Woche (Vorlesung 12):** Aus dem passiven Sprachmodell wird ein **handlungsfähiger Agent**, und wir lernen, wie man ihn mit Guardrails und Evals sicher betreibt!
<!-- notes -->
Beenden Sie die Vorlesung mit diesem klaren Spannungsbogen in die letzten beiden Kurswochen: VL 11 war das einzelne generative Modell (Text + Bild); VL 12 gibt ihm Werkzeuge, Gedächtnis (Karpathys AGENTS.md-Wiki + Self-Hosting), Subagenten und Evals; VL 13 zeigt, wie RL dahinter funktioniert.
:::

---

### Selbsttest und Übungen

1. **Diagnose statt Raten:** Ein Kommilitone berichtet, sein Chatbot halluziniere beim Zusammenfassen von Fachartikeln, und will deshalb „das Modell auf 20 PDFs feintunen und die Temperatur auf `0` drehen“. Nennen Sie anhand dieser Vorlesung **drei konkrete Gegenargumente** und skizzieren Sie die deutlich bessere Lösung.
2. **Grounding-Architektur wählen:** Entscheiden Sie begründet zwischen *Long-Context*, *Markdown-Ordner (`index.md` + ganze Abschnitte)*, *Vektor-/Hybrid-RAG* und *Ontologie / GraphRAG* für folgende drei Szenarien: (a) 25-seitiger Vertrag einmalig prüfen; (b) internes Lern-Wiki eines 6-köpfigen Studienteams (120 Seiten, häufige Änderungen, 0 € Budget); (c) 250.000 mehrsprachige Kundensupport-Tickets eines Konzerns.
3. **Diffusion-Verständnischeck:** Erklären Sie in jeweils 2 eigenen Sätzen: (a) Warum braucht das **Training** eines Diffusionsmodells *keine* 50-Schritte-Schleife, die **Inferenz** aber schon? (b) Welche Rolle spielt der **15-%-Prompt-Dropout** im Training? (c) Welchen Faktor spart der **VAE** bei Latent Diffusion und warum?
4. **Hands-on im PyTorch-Notebook** ([11_grounding_und_diffusion_pytorch.ipynb](/notebooks/exercises/11_grounding_und_diffusion_pytorch.ipynb)): Vergleichen Sie in Teil A einen `200`-Zeichen-Chunk mit einem ganzen Markdown-Abschnitt auf einer eigenen Kursfrage; trainieren Sie in Teil B Ihr eigenes 2D-DDPM (300 Epochen, ~10 Sek.) und beobachten Sie den Effekt von `guidance_w = 0.0, 1.0, 3.0, 6.0`!

---

## Literatur und weitere Links

### Zitierte Literatur & Primärquellen

- **Prompting, LLMs & Halluzinationen:**
  - Alammar & Grootendorst (2024): *Hands-On Large Language Models* [@alammar2024llms] (Kap. 6 Prompt Engineering & Kap. 8 RAG).
  - Ji et al. (2023): *Survey of Hallucination in Natural Language Generation* [@ji2023hallucination].
  - *Mata v. Avianca, Inc.*, 678 F. Supp. 3d 443 (S.D.N.Y. 2023), Aktenzeichen `1:22-cv-01461-PKC`, Opinion and Order on Sanctions (Judge P. Kevin Castel, 22. Juni 2023) [@mata2023avianca].
  - Reid (2024): *AI Overviews: About last week* (Offizieller Google-Blog, 30. Mai 2024) [@reid2024aioverviews].
  - Kalai, Nachum, Vempala & Zhang (2025): *Why Language Models Hallucinate* [@kalai2025hallucinate].
  - Xu, Jain & Kankanhalli (2024): *Hallucination is Inevitable* [@xu2024inevitable]; Banerjee et al. (2024) [@banerjee2024hallucinate].
  - Jang et al. (2023): *Can Large Language Models Truly Understand Prompts? A Case Study with Negated Prompts* [@jang2023negated].
  - Laban et al. (2025): *LLMs Get Lost In Multi-Turn Conversation* [@laban2025multiturn].
  - Zou et al. (2023) [@zou2023universal] & Beurer-Kellner et al. (2025): *Design Patterns for Securing LLM Agents against Prompt Injections* [@beurerkellner2025patterns].
  - Dahl et al. (2024): *Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models* [@dahl2024legal].
  - Brown et al. (2020) [@brown2020gpt3], Wei et al. (2022) [@wei2022cot], Kojima et al. (2022) [@kojima2022zeroshotcot], Wang et al. (2023) [@wang2023selfconsistency], Shinn et al. (2023) [@shinn2023reflexion], Dhuliawala et al. (2024) [@dhuliawala2024cove], Zhang et al. (2025): *Verbalized Sampling* [@zhang2025verbalized].
- **Grounding, RAG, Knowledge Graphs & Markdown-Wikis:**
  - Lewis et al. (2020): *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* [@lewis2020rag].
  - Edge et al. (2024): *From Local to Global: A Graph RAG Approach* [@edge2024graphrag].
  - Karpathy (2026): *LLM Wiki: Incremental Knowledge Bases in Plain Markdown* [@karpathy2026llmwiki].
  - Liu et al. (2024): *Lost in the Middle* [@liu2024lostmiddle].
- **Bild-GenAI, Diffusion & Regulierung:**
  - Schmidhuber (1992): *Learning Factorial Codes by Predictability Minimization* [@schmidhuber1992predictability]; Goodfellow et al. (2014): *Generative Adversarial Nets* [@goodfellow2014gan]; Gatys, Ecker & Bethge (2016): *Image Style Transfer Using Convolutional Neural Networks* [@gatys2016style].
  - Sohl-Dickstein et al. (2015) [@sohldickstein2015diffusion], Ho, Jain & Abbeel (2020, *DDPM*) [@ho2020ddpm], Nichol & Dhariwal (2021) [@nichol2021improved], Radford et al. (2021, *CLIP*) [@radford2021clip], Ho & Salimans (2022, *CFG*) [@ho2022cfg], Rombach et al. (2022, *Latent Diffusion*) [@rombach2022ldm], Peebles & Xie (2023, *DiT*) [@peebles2023dit], Lipman et al. (2023, *Flow Matching*) [@lipman2023flow].
  - EU AI Act (`VO (EU) 2024/1689`) [@eu2024aiact], *Digital Omnibus on AI* (`VO (EU) 2026/1744`) [@eu2026omnibus] & C2PA Technical Specification [@c2pa2024spec].

### Weitere Links & interaktive Werkzeuge

- **Diffusion Explainer (Georgia Tech Polo Club):** [poloclub.github.io/diffusion-explainer](https://poloclub.github.io/diffusion-explainer/): hervorragende visuelle Live-Erklärung von Stable Diffusion direkt im Browser.
- **Jay Alammar: The Illustrated Stable Diffusion:** [jalammar.github.io/illustrated-stable-diffusion](https://jalammar.github.io/illustrated-stable-diffusion/): schrittweise visuelle Einführung in CLIP, U-Net und VAE.
- **Prompt Engineering Guides:** [Anthropic Prompt Engineering Overview](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview), [Google Gemini Prompting Strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies) und [PromptingGuide.ai](https://www.promptingguide.ai/).
- **Google Gemini Nano Banana Cookbook:** [Get_Started_Nano_Banana.ipynb (Colab)](https://colab.research.google.com/github/google-gemini/cookbook/blob/main/quickstarts/Get_Started_Nano_Banana.ipynb).
- **Übungs- und Lösungs-Notebook zu dieser Vorlesung (PyTorch, `cuda`/`mps`/`cpu`):** [11_grounding_und_diffusion_pytorch.ipynb](/notebooks/exercises/11_grounding_und_diffusion_pytorch.ipynb) · [Musterlösung](/notebooks/solutions/11_grounding_und_diffusion_pytorch_loesung.ipynb).
