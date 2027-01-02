---
id: "13"
order: 13
act: 4
title: "Reinforcement Learning"
subtitle: "Von Spielen zu Reasoning-Modellen"
leitfrage: "Wie lernen Systeme selbständig durch Ausprobieren, Belohnung und Feedback? Wieso ist das relevant für LLMs? Was sind die Vor- und Nachteile von RL?"
duration: "90 Min"
hasSlides: true
maxSlides: 46
maxMinutes: 92
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Wie lernt ein Kleinkind laufen, wie lernt ein Mensch Fahrradfahren, und wie hat **AlphaGo** im Jahr 2016 im berühmten *37. Zug* einen Spielzug gefunden, den Großmeister zunächst für einen Fehler hielten [@silver2016alphago]? Kein Mensch programmiert für jede Spielsituation von Hand den richtigen Zug. Das System handelt, beobachtet die Konsequenzen, erhält eine Rückmeldung (Sturz oder Gleichgewicht, Niederlage oder Sieg, Gewinn oder Verlust) und paßt seine eigene Strategie schrittweise an. Genau dasselbe Grundprinzip steht hinter humanoiden Laufrobotern, hinter Assistenzsystemen im autonomen Fahren, hinter dynamischer Ressourcensteuerung und hinter modernen **Reasoning-Sprachmodellen** wie *OpenAI o1/o3*, *Gemini Thinking* oder offenen Modellen wie *DeepSeek-R1* [@guo2025deepseekr1], die knifflige Rechen-, Logik- und Programmieraufgaben Schritt für Schritt durchdenken und eigene Fehler korrigieren.

Damit schließt diese dreizehnte Vorlesung gleich **zwei große Bögen** unseres Kurses:
1. **Der Rückbezug zu [Vorlesung 01](/01-einfuehrung-und-uebersicht/):** Dort haben wir drei große Paradigmen des Machine Learning kennengelernt: Unüberwachtes Lernen ([Vorlesung 03](/03-unueberwachtes-lernen/)), Überwachtes Lernen ([Vorlesung 04](/04-ueberwachtes-lernen-regression/) bis [08](/08-computer-vision-cnn/)) und **Bestärkendes Lernen (*Reinforcement Learning*, RL)**. In dieser Woche lösen wir das letzte große Paradigma vollständig ein.
2. **Die direkte Brücke aus [Vorlesung 12 (*Agentic AI*)](/12-agentic-ai/):** In der vergangenen Woche blieben die **Modellgewichte $\theta$ des Sprachmodells eingefroren**. Wir haben das Umfeld um das Modell herum verbessert (Prompts, Karpathys `AGENTS.md`-Wiki, Werkzeuge, Guardrails, Evals und Ebene-1-Selbstverbesserung wie Karpathys `autoresearch` [@karpathy2026autoresearch]). Nun wechseln wir auf **Ebene 2 (*Weight-Level Recursive Self-Improvement*, RSI)**: Systeme lernen durch Interaktion, Belohnung und verifizierbare Prüfsignale, ihre **eigenen internen Gewichte $\theta$** zu verbessern.

Auch im Reinforcement Learning gilt unsere zentrale **Kurs-Kernthese** unverändert: Machine Learning komprimiert Erfahrungen so, daß sie auf unbekannte Situationen generalisieren. Ein RL-Agent kann unmöglich alle denkbaren Spielstände oder Dialogverläufe auswendig lernen; stattdessen komprimiert er Millionen gespielter Episoden oder geprüfter Lösungspfade in eine kompakte Entscheidungsstrategie (**Policy** $\pi_\theta$) oder Wertfunktion ($Q_\theta$). Zugleich lernen Sie nüchtern die drei härtesten Grenzen dieses Paradigmas kennen: **Reward Hacking**, **Model Collapse** und **Sample-Ineffizienz**.

:::slides-only{minutes="2.5" subtitle="Wo Menschen und Maschinen durch Ausprobieren und Belohnung statt aus Musterlösungen lernen"}
### Alltags-Hook: Lernen ohne fertige Musterlösung
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Alltag, Spiele &amp; Steuerung</strong>
<ul>
<li><strong>Wie im Alltag:</strong> Fahrradfahren oder Laufenlernen: Handeln, Konsequenz spüren, eigene Strategie anpassen.</li>
<li><strong>Spiele:</strong> AlphaGo (<em>Move 37</em>) [@silver2016alphago], AlphaGo Zero [@silver2017alphagozero] und unser <em>Sonic-2</em>-Agent [@kohl2026sonic2].</li>
<li><strong>Robotik, Steuerung &amp; Autonomes Fahren:</strong> Laufroboter, Regelungstechnik und Spurhalten auf der Straße [@kendall2019driving; @lu2023imitation].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Moderne Sprachmodelle (LLMs)</strong>
<ul>
<li><strong>Hilfreiche &amp; sichere Chat-Assistenten:</strong> Aus reinen Text-Fortsetzern werden durch menschliches Feedback verläßliche Gesprächspartner [@ouyang2022instructgpt].</li>
<li><strong>Eigenständiges Schlußfolgern:</strong> Sprachmodelle üben an klaren Prüfern (Mathe, Code, strukturierte Daten), Fehler selbst zu korrigieren [@guo2025deepseekr1].</li>
</ul>
</div>
</div>
</div>

> **Leitfrage:** Wie lernen Systeme aus Interaktion und Belohnung, warum ist RL für moderne LLMs unverzichtbar, und wo liegen seine harten Grenzen?
<!-- notes -->
Starten Sie mit dem Alltagsbild (Fahrradfahren) und dem Rückbezug zu AlphaGo aus Vorlesung 01, ohne die Studierenden schon auf Folie 3 mit Fachkürzeln zu überrollen.
:::

:::slides-only{minutes="2.5" subtitle="Direkte Fortsetzung von Vorlesung 12 und die vier Lernziele"}
### Brücke aus VL 12 &amp; Lernziele
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Von Ebene 1 (VL 12) zu Ebene 2 (VL 13)</strong>
<ul>
<li><strong>VL 12 (Agentic AI):</strong> Gewichte <em>θ</em> blieben <strong>eingefroren</strong>; verbessert wurden Prompt, Wiki und Tools.</li>
<li><strong>VL 13 (RL):</strong> Durch Belohnung werden die <strong>Gewichte <em>θ</em> selbst</strong> verbessert (<em>Weight-Level Recursive Self-Improvement, RSI</em>).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Ihre vier Lernziele</strong>
<ol>
<li>RL-Grundschleife, Exploration und Verfahren (Q-Learning, PPO) sicher einordnen.</li>
<li><strong>Reward Hacking</strong> &amp; Sample-Ineffizienz an <em>Sonic 2</em> und <em>Super Mario</em> erkennen.</li>
<li><strong>RLHF, DPO, STaR, RLVR/GRPO</strong> und <strong>Model Collapse</strong> für LLMs unterscheiden.</li>
<li>Alle 13 Kurswochen zu einer eigenen Entscheidungslandkarte verbinden.</li>
</ol>
</div>
</div>
</div>

> **Kernthese:** Auch RL komprimiert Millionen erlebter Episoden in eine kompakte Strategie $\pi_\theta$, die auf neue Zustände generalisiert.
<!-- notes -->
Machen Sie den Unterschied zwischen festen Gewichten (VL 12) und gelernten Gewichten (VL 13) unmißverständlich klar: genau diese Brücke hatten wir am Ende von VL 12 versprochen.
:::

---

## Kurze Einführung

*Stufe 1: Kernidee ohne Formelballast*

:::slides-only{layout="section" minutes="0.5"}
# 1. Kurze Einführung
## Drei ML-Paradigmen, RL-Grundschleife & Exploration vs. Exploitation
:::

### Die drei Paradigmen des Machine Learning

Um Reinforcement Learning sauber einzuordnen, lohnt ein direkter Vergleich mit den beiden Paradigmen, die Sie bereits im Detail beherrschen (Abbildung 1):
- Im **Unüberwachten Lernen** (Vorlesung 03) gibt es nur Eingabedaten $X$ ohne Zielwert $y$. Der Algorithmus sucht verborgene Gruppen, Ausreißer oder Ähnlichkeitsräume.
- Im **Überwachten Lernen** (Vorlesungen 04 bis 08) liefert ein fester Datensatz zu jedem Beispiel $x_i$ die richtige Zielgröße $y_i$. Das Modell berechnet sofort einen Verlust (*Loss*), paßt seine Gewichte an und bleibt danach im Betrieb statisch.
- Im **Reinforcement Learning** existiert kein statischer Datensatz mit vorgegebenen Musterlösungen [@sutton2018rl]. Stattdessen interagiert ein **Agent** Schritt für Schritt mit einer **Umwelt (*Environment*)**. Jede Aktion verändert die Umwelt und bestimmt damit erst, welche Zustände und Daten der Agent als nächstes überhaupt zu sehen bekommt.

![Die drei großen Paradigmen des Machine Learning im Vergleich](/diagrams/13-ml-paradigmen.drawio.svg)

*Abbildung 1: Abgrenzung der drei ML-Paradigmen entlang von Ziel, Datenbasis, Rückmeldung und Kompression. Eigene Darstellung.*

:::slides-only{minutes="2" subtitle="Rückbezug zu Vorlesung 01 und Einordnung des dritten großen ML-Paradigmas"}
### Die drei ML-Paradigmen im Vergleich
<div class="ml-diagram-lg">
<img src="/diagrams/13-ml-paradigmen.drawio.svg" alt="Vergleich Unsupervised, Supervised und Reinforcement Learning" />
</div>

> **Kernunterschied:** Überwachtes Lernen ahmt feste Musterlösungen nach; Reinforcement Learning sucht selbständig Strategien, die über viele Schritte hinweg maximale Belohnung bringen.
<!-- notes -->
Erinnern Sie kurz an VL 03 (K-Means/Embeddings) und VL 04–08 (Regression/Bäume/CNNs): nun komplettieren wir das dritte Feld ganz rechts.
:::

### Warum bisherige Verfahren bei Sequenz-Entscheidungen scheitern

Stellen Sie sich ein klassisches Jump-’n’-Run-Spiel wie *Sonic the Hedgehog 2* (Abbildung 2) oder ein selbstfahrendes Fahrzeug vor. Warum reichen Unüberwachtes und Überwachtes Lernen hier nicht aus?

![Sonic the Hedgehog 2 vor einer steilen Looping-Rampe mit Ringen und Sprungfeder](/figures/13-orig-sonic-looping.jpg)

*Abbildung 2: Typische Spielsituation in Sonic the Hedgehog 2 (Emerald Hill Zone Act 1): Vor einer steilen Rampe reicht kurzsichtiges Weiterlaufen nach rechts nicht aus; erst Anlauf und Sprung-Timing entscheiden viele Schritte später über Erfolg oder Absturz. Ausgenommen von CC BY-SA 4.0; wissenschaftliches Bildzitat nach § 51 UrhG zur didaktischen Analyse.*

1. **Unüberwachtes Lernen hat kein Handlungsziel:** Clustering kann zwar ähnliche Spielbilder gruppieren, aber es weiß weder, daß ein Level-Ende angestrebt wird, noch, daß ein Gegnerkontakt schädlich ist.
2. **Überwachtes Lernen scheitert am Labeln und an Folgewirkungen:** In derselben Spielsituation sind oft mehrere Aktionen sinnvoll (springen, ducken oder kurz Anlauf nehmen). Noch schwerer wiegt die **zeitliche Kopplung**: Ein kleiner Lenkfehler im Schritt $t$ führt im Schritt $t + 1$ in einen Zustand, der in menschlichen Trainingsdaten vielleicht nie vorkam (*Distribution Shift*, vgl. Lu et al. [@lu2023imitation]). Reine Nachahmung (*Imitation Learning*) ist zudem nach oben durch die Qualität der menschlichen Demonstrationen begrenzt.
3. **Verzögerte Belohnung (*Delayed Reward*):** Ob ein Schachzug im 15. Zug entscheidend war oder ein kurzer Rückwärts-Anlauf in *Sonic 2* den Looping ermöglicht, zeigt sich erst viele Schritte später. Dieses Zuordnungsproblem heißt **Credit Assignment Problem** (*Kredit-Zuordnungsproblem*) [@sutton2018rl].

**Was Reinforcement Learning ausdrücklich *nicht* ist:** RL schafft kein eigenständiges Bewußtsein und kein echtes Weltverständnis, sondern ist eine systematische Optimierung einer mathematischen Belohnungssumme durch Ausprobieren. Genau darin liegen sowohl seine Stärke als auch seine größte Gefahr, sobald diese Belohnungszahl schlecht gewählt ist.

:::slides-only{minutes="2" subtitle="Warum K-Means oder ein gelabelter Klassifikator allein kein Spiel meistern"}
### Warum Unsupervised &amp; Supervised hier nicht reichen
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Grenze Unsupervised Learning (VL 03)</strong>
<ul>
<li>Erkennt Bildmuster oder Gruppen ohne jedes Zielsignal.</li>
<li>Weiß nicht, was ein Gewinn, ein Ring oder ein Absturz bedeutet.</li>
</ul>
</div>
<div class="ml-card">
<strong>Grenze Supervised / Imitation Learning (VL 04–08)</strong>
<ul>
<li>Viele Züge sind gleichzeitig vertretbar, so daß eindeutige Labels fehlen.</li>
<li>Kleine Fehler treiben das System in unbekannte Zustände außerhalb der Trainingsdaten [@lu2023imitation].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Was Reinforcement Learning anders macht</strong>
<ul>
<li><strong>Aktive Datenerzeugung:</strong> Eigene Aktionen verändern die Umwelt und künftige Zustände.</li>
<li><strong>Verzögerte Wirkung:</strong> Bewertet nicht nur den Einzelschritt, sondern die gesamte Folge bis zum Ziel (<em>Credit Assignment</em>) [@sutton2018rl].</li>
<li><strong>Über menschliches Niveau hinaus:</strong> Kann Strategien entdecken, die kein Mensch demonstriert hat [@silver2017alphagozero].</li>
</ul>
</div>
</div>
</div>

> **Abgrenzung:** RL schafft kein eigenständiges Bewußtsein, sondern ist eine systematische Optimierung einer mathematischen Belohnungssumme durch Ausprobieren.
<!-- notes -->
Greifen Sie hier das Beispiel aus Originalfolie 15 auf und schlagen Sie direkt die Brücke zum autonomen Fahren (Lu et al., Waymo 2023: Imitation allein reicht bei seltenen Grenzfällen nicht).
:::

### Die RL-Grundschleife und die sechs Kernbegriffe

Der gesamte Mechanismus des Reinforcement Learning läßt sich auf eine einzige zeitliche Schleife verdichten (Abbildung 3) [@sutton2018rl]: Zu jedem Zeitschritt $t$ beobachtet der **Agent** den aktuellen **Zustand (*State*)** $S_t$, wählt gemäß seiner **Strategie (*Policy*)** $\pi$ eine **Aktion (*Action*)** $A_t$ und führt sie in der **Umwelt (*Environment*)** aus. Die Umwelt geht daraufhin in einen neuen Zustand $S_{t+1}$ über und sendet eine skalare **Belohnung (*Reward*)** $R_{t+1}$ zurück.

![Die Grundschleife des Reinforcement Learning](/diagrams/13-rl-schleife.drawio.svg)

*Abbildung 3: Zeitliche Interaktionsschleife zwischen Agent und Umwelt. Eigene Darstellung nach Sutton & Barto [@sutton2018rl].*

:::slides-only{minutes="2.5" subtitle="Agent, Umwelt, Zustand, Aktion und Belohnung in der Zeitschleife"}
### Die RL-Grundschleife: Agent, Umwelt &amp; Belohnung
<div class="ml-diagram-lg">
<img src="/diagrams/13-rl-schleife.drawio.svg" alt="Reinforcement Learning Grundschleife Agent Environment Action State Reward" />
</div>

> **Alltags-Analogie:** Wie ein Kind beim Fahrradfahren: Lenkbewegung ($A_t$) → neues Gleichgewicht ($S_{t+1}$) → stabiles Rollen oder Kippen ($R_{t+1}$) → verfeinerte Motorik ($\pi$).
<!-- notes -->
Achten Sie auf die exakte Indizierung $S_t \to A_t \to (R_{t+1}, S_{t+1})$, damit $t$ kursweit konsistent zu VL 10 für den Zeitschritt steht.
:::

Damit diese Schleife konkret wird, übersetzen wir alle sechs Grundbegriffe direkt auf unsere beiden Praxisbeispiele (*Sonic the Hedgehog 2* und ein Sprachmodell). Jeder Baustein beantwortet dabei eine feste Kernfrage beim Entwurf eines RL-Systems:

| Grundbegriff | Symbol | Wozu dieser Baustein? | Beispiel *Sonic 2* | Beispiel LLM (RLVR) |
|---|---|---|---|---|
| **Zustand (*State*)** | $S_t$ | Was der Agent gerade wahrnimmt | 4 aufeinanderfolgende Spielbilder (um Bewegung, Richtung und Tempo zu erkennen) | Bisheriger Prompt + bereits erzeugte Antwort-Tokens |
| **Aktion (*Action*)** | $A_t$ | Welche Entscheidung der Agent jetzt trifft | 10 diskrete Züge (z. B. rechts, links, Sprung, Spin Dash) | Wahl des nächsten Tokens aus dem Vokabular $V$ |
| **Übergang** | $P$ | Wie die Umwelt physikalisch oder logisch reagiert | Spielphysik (Schwerkraft, Trägheit, Kollision) | Anhängen des gewählten Tokens an den Text |
| **Belohnung (*Reward*)** | $R_{t+1}$ | Sofortige Bewertung, ob der Schritt half | Fortschritt, Tempo, Ringe, Leben, Level-Ende | 1,0 bei bestandenem Python-Verifier, sonst 0,0 |
| **Strategie (*Policy*)** | $\pi$ | Entscheidungsregel des Agenten | Berechnung der Aktionswahrscheinlichkeiten (z. B. über CNN + PPO) | Das Sprachmodell (Gewichte $\theta$) selbst |
| **Diskontierung & Episode** | $\gamma$, $G_t$ | Wie weit der Agent in die Zukunft plant | $\gamma = 0{,}99$; Episode endet bei Ziel, Tod oder Zeitlimit | Vollständige Antwort bis Antwortende (`<eos>`) |

:::slides-only{minutes="2.5" subtitle="Jedes RL-Problem wird über dieselben sechs Bausteine definiert"}
### Die 6 Grundbegriffe auf einen Blick

| Baustein | Wozu nötig? | Beispiel *Sonic 2* | Beispiel LLM (RLVR) |
|---|---|---|---|
| **Zustand** $S_t$ | Wahrnehmung des Moments | 4 Spielbilder am Stück (zeigt Bewegung!) | Prompt + bisherige Tokens |
| **Aktion** $A_t$ | Wählbare Handlung | 10 diskrete Züge (z. B. Sprung, Spin Dash) | Nächstes Token aus Vokabular |
| **Übergang** $P$ | Reaktion der Umwelt | Spielphysik &amp; Gegnerbewegung | Anhängen des Tokens |
| **Belohnung** $R_{t+1}$ | Qualitäts-Feedback | Fortschritt, Tempo, Ziel, −Leben | 1,0 (Verifier ok) / 0,0 |
| **Policy** $\pi(a \mid s)$ | Entscheidungsregel | Berechnung der Aktionswahrsch. (z. B. PPO) | Sprachmodell $\pi_\theta$ |
| **Rückkehr** $G_t, \gamma$ | Langfristiges Ziel | Diskontierte Summe bis Level-Ende | Gesamterfolg der Antwort |

> **Warum diese 6 Bausteine?** Erst wenn alle sechs sauber festgelegt sind, kann ein RL-Algorithmus die langfristige Gesamtsumme $G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots$ optimieren [@sutton2018rl]!
<!-- notes -->
Erklären Sie kurz, wieso alle 6 Spalten zusammengehören: ohne klaren Zustand sieht der Agent keine Bewegung; ohne klaren Reward weiß er nicht, was er optimieren soll; ohne Diskontierung γ fehlt der Planungshorizont.
:::

### Langfristiges Handeln und das Dilemma *Exploration vs. Exploitation*

Zwei fundamentale Zielkonflikte prägen jedes RL-Problem:
1. **Kurzfristig vs. langfristig (Diskontierungsfaktor $\gamma$):** Vor einer steilen Rampe oder einem Looping in *Sonic 2* reicht einfaches Weiterlaufen nach rechts nicht aus. Die optimale Strategie besteht darin, **kurz nach links zurückzulaufen** (kurzfristig kein Fortschritt!), um genug Schwung für den Looping zu holen. Mit einem kurzsichtigen Diskontierungsfaktor ($\gamma \approx 0$) zählt nur der sofortige Gewinn; erst mit einem weitsichtigen Faktor ($\gamma \approx 0{,}95\text{ bis }0{,}99$) erkennt der Agent, daß sich ein kurzes Opfer für den großen späteren Gewinn lohnt.
2. **Exploration vs. Exploitation:** Stellen Sie sich vor, Sie ziehen in eine neue Stadt und kennen am zweiten Tag eine ordentliche Pizzeria. Gehen Sie ab sofort jeden Abend dorthin (**Exploitation**, Ausnutzen des bekannten Besten) oder probieren Sie ein unbekanntes Lokal aus, auf das Risiko hin, einmal schlechter zu essen (**Exploration**, Ausprobieren)? Reine Exploitation findet niemals das beste Restaurant; reine Exploration genießt nie das gefundene Optimum [@sutton2018rl]. In der Praxis löst man diesen Konflikt etwa durch **$\varepsilon$-Greedy** (mit kleiner Wahrscheinlichkeit $\varepsilon$ zufällig explorieren, sonst beste bekannte Aktion wählen) oder bei Policy-Verfahren durch einen **Entropie-Bonus** (eine kleine Zusatzbelohnung dafür, mehrere Aktionen offen zu halten statt sich zu früh festzulegen).

:::slides-only{minutes="2" subtitle="Warum kurzsichtige Gier vor dem Looping scheitert"}
### Zielkonflikt 1: Kurzfristiger Gewinn vs. langfristiges Ziel
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-sonic-looping.jpg" alt="Sonic 2 vor steiler Looping-Rampe" style="max-height:225px;width:auto;border-radius:8px;margin:0 auto;" />
<div style="font-size:0.72rem;color:#e2e8f0;margin-top:6px;"><em>Sonic 2 (Emerald Hill Zone): Ohne Anlauf bleibt die Rampe unüberwindbar. (§ 51 UrhG)</em></div>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Der Diskontierungsfaktor <em>γ</em> ∈ [0, 1]</strong>
<ul>
<li><strong>Das Dilemma:</strong> Vor einem Looping muß Sonic <strong>kurz nach links</strong> zurücklaufen (kurzfristig kein Fortschritt!), um Schwung zu holen.</li>
<li><strong>Kleines <em>γ</em> (z. B. 0,2):</strong> Agent handelt kurzsichtig und greift nur nach sofortigen Punkten.</li>
<li><strong>Großes <em>γ</em> (z. B. 0,95–0,99):</strong> Ferne Zielbelohnungen bleiben wertvoll; der Agent nimmt Umwege in Kauf!</li>
</ul>
</div>
</div>
</div>

> **Merksatz:** Erst ein weitsichtiges $\gamma$ macht es mathematisch lohnend, heute ein kurzes Opfer für ein großes späteres Ziel zu bringen.
<!-- notes -->
Das konkrete Sonic-Looping-Bild aus Ihrem Originalmaterial macht sofort begreifbar, warum verzögerte Belohnungen (Delayed Reward) im RL unverzichtbar sind.
:::

:::slides-only{minutes="2" subtitle="Ausprobieren vs. Ausnutzen: Warum ein Agent nie zu früh aufhören darf zu suchen"}
### Zielkonflikt 2: Exploration vs. Exploitation
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Die Restaurant-Analogie [@sutton2018rl]</strong>
<ul>
<li><strong>Exploitation (Ausnutzen):</strong> Jeden Abend in die bekannte, ordentliche Pizzeria gehen → sicher, aber Sie entdecken vielleicht nie das beste Lokal der Stadt!</li>
<li><strong>Exploration (Ausprobieren):</strong> Ein unbekanntes Restaurant testen → kurzfristiges Risiko, aber die einzige Chance auf bessere Strategien.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wie Algorithmen die Balance halten</strong>
<ul>
<li><strong><em>ε</em>-Greedy (Q-Learning):</strong> Wähle mit kleiner Wahrscheinlichkeit <em>ε</em> (z. B. 20 %) zufällig eine neue Aktion, sonst die bisher beste.</li>
<li><strong>Entropie-Bonus (PPO):</strong> Belohnt gezielt Vielfalt in den Aktionswahrscheinlichkeiten, damit sich der Agent nicht zu früh festfährt.</li>
<li><strong>Im LLM (GRPO):</strong> Sampling-Temperatur <em>T</em> &gt; 0 erzeugt unterschiedliche Lösungswege zum Ausprobieren!</li>
</ul>
</div>
</div>
</div>

> **Merksatz:** Ohne Exploration entdeckt kein Agent bessere Strategien; ohne Exploitation nutzt er seine Entdeckungen nie aus.
<!-- notes -->
Die eigene Folie gibt Exploration vs. Exploitation den nötigen Raum und verbindet bereits klassisches RL (ε-Greedy, Entropie) mit der Temperatur T bei LLMs.
:::

---

## Detaillierung

*Stufe 2/3: Klassische Verfahren, Case Study I (Sonic 2 + Labor 1) & Weight-Level RSI für LLMs*

:::slides-only{layout="section" minutes="0.5"}
# 2. RL-Verfahren & Grenzen
## Taxonomie, Q-Learning, DQN, PPO, Reward Hacking & Realitätscheck
:::

### Taxonomie der Reinforcement-Learning-Verfahren

Wie gelangt ein Agent von zufälligem Ausprobieren zu einer starken Strategie? Eine systematische Einordnung der verschiedenen RL-Algorithmen und der Frage, **wie und was der Agent dabei lernt**, liefern Silver, Sutton & Barto sowie Murphy [@silver2015lectures; @sutton2018rl; @murphy2025rloverview]. In der Praxis unterscheiden wir vier Familien (Abbildung 4):

![Überblick der vier großen RL-Familien nach David Silver](/diagrams/13-rl-taxonomie.drawio.svg)

*Abbildung 4: Taxonomie der RL-Verfahren in Value-based, Actor-Critic, Policy-based und Model-based. Eigene Darstellung nach Silver [@silver2015lectures].*

Ein detaillierter Vergleich der **Stärken, Schwächen und typischen Anwendungsfälle** der drei großen Grundfamilien hilft bei der konkreten Verfahrenswahl:

| RL-Familie | Was wird gelernt? | Stärken (Pro) | Schwächen (Contra) | Typische Use Cases |
|---|---|---|---|---|
| **1. Value-based** (*Q-Learning, SARSA, DQN*) | Aktionswert $Q(s, a)$ für jedes Zustand-Aktions-Paar; Strategie ergibt sich indirekt via $\arg\max_a Q(s, a)$ | Sehr effizient bei kleinen, diskreten Aktionsräumen; kann alte Erfahrungen wiederverwenden (*Off-Policy / Replay*) | Versagt bei stetigen Aktionen (z. B. Lenkwinkel $0{,}00^\circ \dots 360{,}00^\circ$); drohende Q-Wert-Überschätzung | Atari-Spiele, Gridworlds, diskrete Ressourcen- oder Lager-Steuerung |
| **2. Policy-based & Actor-Critic** (*REINFORCE, A2C/A3C [@mnih2016a3c], SAC [@haarnoja2018sac], PPO, GRPO*) | Strategie $\pi_\theta(a \mid s)$ direkt (bei Actor-Critic unterstützt durch einen Critic $V(s)$) | Beherrscht stetige, riesige und stochastische Aktionsräume; sehr stabil mit PPO-Clipping | Oft datenhungrig (*On-Policy*: braucht ständig frische Rollouts); reine Policy-Gradients ohne Critic haben hohe Varianz | *Sonic 2*, Robotik-Steuerung, autonomes Fahren, LLM-Post-Training (RLHF, GRPO) |
| **3. Model-based** (*World Models, AlphaZero [@silver2018alphazero], MuZero*) | Internes Übergangs- und Belohnungsmodell der Umwelt (oder nutzt bekannte Spielregeln zur Baumsuche MCTS) | Sehr hohe Dateneffizienz durch „Vorausdenken“ im Kopf (Planung vor dem echten Zug) | Jeder Fehler im gelernten Weltmodell verfälscht die Planung (*Model Exploitation*); schwer in chaotischer Physik | Brettspiele (Go, Schach), Industrie-Simulatoren, strategische Planung |

:::slides-only{minutes="2.5" subtitle="Was genau lernt der Agent? Vier Familien von Q-Learning bis AlphaZero"}
### Taxonomie der RL-Verfahren
<div class="ml-diagram-lg">
<img src="/diagrams/13-rl-taxonomie.drawio.svg" alt="Taxonomie der RL-Verfahren Value-based, Actor-Critic, Policy-based, Model-based" />
</div>

> **Praxis-Regel:** Bei kleinen diskreten Aktionen genügt oft Q-Learning/DQN; für komplexe Spiele, Robotik und LLMs dominieren **Actor-Critic (PPO)** sowie critic-freie Varianten (**GRPO**).
<!-- notes -->
Heben Sie Actor-Critic als zentrale Brücke hervor: genau dieses Verfahren treibt sowohl unseren Sonic-2-Agenten als auch klassisches RLHF.
:::

### Wertbasiertes Lernen: Q-Learning und Deep Q-Networks (DQN)

Die älteste und intuitivste Familie schätzt für jedes Paar aus Zustand $s$ und Aktion $a$ einen einzigen Zahlenwert: den **Aktionswert** $Q(s, a)$, also die erwartete langfristige Gesamtbelohnung, wenn der Agent im Zustand $s$ Aktion $a$ wählt und danach optimal weitermacht. Nach jedem Schritt aktualisiert **Q-Learning** (Watkins 1989; Watkins & Dayan 1992 [@watkins1992qlearning]) diesen Tabellen-Eintrag über den sogenannten **Temporal-Difference-Fehler** (*TD-Error*, Sutton 1988 [@sutton1988td]):

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Bigl(\underbrace{R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a')}_{\text{neues Ziel (Erfahrung + Zukunft)}} - Q(S_t, A_t)\Bigr)$$

Ist die tatsächlich erlebte Belohnung plus bestmögliche Zukunft größer als unsere bisherige Schätzung $Q(S_t, A_t)$, wird der Wert mit Lernrate $\alpha$ nach oben korrigiert; andernfalls sinkt er. In kompakten Umgebungen (wie einer 5×7-Gridworld) paßt $Q(s, a)$ in eine einfache Tabelle. Bei Videospielen mit Millionen möglicher Pixelbilder explodiert jedoch jede Tabelle. Hier ersetzt das **Deep Q-Network (DQN)** die Tabelle durch ein **Convolutional Neural Network** (Vorlesung 08): Genau wie in der Bilderkennung extrahiert das CNN schichtweise visuelle Muster (erst Kanten und Kontraste, dann konkrete Objekte wie Schläger, Ball, Plattform, Ringe oder Gegner) und **komprimiert Zehntausende rohe Farb-Pixel auf einen kompakten Merkmalsvektor mit dem Wesentlichen** (z. B. *„Ball fliegt steil rechts nach unten, Schläger steht links“*). Aus diesen komprimierten Merkmalen berechnet die Ausgabeschicht direkt die geschätzten Q-Werte für jede mögliche Aktion, stabilisiert durch einen Erfahrungsspeicher (*Experience Replay*, erstmals Lin 1992 [@lin1992replay]) und ein verzögertes Zielnetz (*Target Network*, Mnih et al. 2015 [@mnih2015dqn]).

Ein kurzes Python-Snippet zeigt das gesamte Q-Learning-Update in vier Code-Zeilen:

```python
# Ein einziger Lernschritt im tabellarischen Q-Learning (Gridworld)
next_max = 0.0 if done else Q[next_state].max()           # beste Zukunft
td_target = reward + gamma * next_max                     # Zielwert
td_error = td_target - Q[state, action]                   # Überraschung
Q[state, action] += alpha * td_error                      # schrittweises Update
```

Entscheidend ist der Ausdruck `td_error`: Der Agent braucht kein vollständiges Weltmodell, um zu lernen. Er vergleicht lediglich seine alte Erwartung mit der unmittelbar beobachteten Realität plus bester geschätzter Fortsetzung (*Bootstrapping*).

:::vertiefung{title="Mathematische Vertiefung: Markov Decision Process (MDP) & Bellman-Gleichung"}
Formal wird ein RL-Problem als **Markow-Entscheidungsprozeß (*Markov Decision Process*, MDP)** durch das 5-Tupel $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ definiert [@bellman1957dp; @sutton2018rl]:
- **Markow-Eigenschaft (bewußt getroffene Vereinfachung):** Die klassische Theorie nimmt an, daß der nächste Zustand $S_{t+1}$ ausschließlich vom aktuellen Zustand $S_t$ und der aktuellen Aktion $A_t$ abhängt, nicht von der gesamten Vorgeschichte ($P(S_{t+1} \mid S_t, A_t, S_{t-1}, \dots) = P(S_{t+1} \mid S_t, A_t)$). Das ist eine **bewußt getroffene mathematische Vereinfachung**, die in der Realität auch zu hart oder falsch sein kann (z. B. wenn ein Gegner kurz hinter einer Wand verschwindet oder ein einzelnes Standbild nicht verrät, ob Sonic gerade nach oben springt oder nach unten fällt). Erst diese Vereinfachung macht jedoch schnelle rekursive Lernregeln überhaupt berechenbar; in der Praxis nähert man sie gezielt an, indem man bei *Sonic 2* **vier aufeinanderfolgende Spielbilder** zu einem Zustand $S_t$ stapelt!
- **Diskontierte Rückkehr (*Return*):** Warum gewichten wir spätere Belohnungen mit $\gamma \in [0, 1]$ schwächer? Weil nahe Belohnungen sicherer und früher nutzbar sind als ferne, und weil die Summe bei sehr langen Episoden sonst unendlich groß werden könnte:
  $$G_t = \sum_{k=0}^{T - t - 1} \gamma^k R_{t+k+1} = R_{t+1} + \gamma G_{t+1}$$
- **Bellman-Optimalitätsgleichung** (Bellman 1957 [@bellman1957dp]): Der optimale Aktionswert $Q^*(s, a)$ zerlegt sich rekursiv in die sofortige Belohnung plus den diskontierten besten Folgewert:
  $$Q^*(s, a) = \mathbb{E}\Bigl[R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') \,\Big|\, S_t = s, A_t = a\Bigr]$$
- **Zahlenbeispiel (konsistent zur `done`-Konvention):** Beim Betreten des Ziels erhält der Agent +10 und die Episode endet (`next_max = 0`), jeder andere Schritt kostet −0,2, und $\gamma = 0{,}90$. Ein Schritt vor dem Ziel gilt $Q^* = 10{,}0$; zwei Schritte vor dem Ziel gilt $Q^* = -0{,}2 + 0{,}9 \cdot 10{,}0 = 8{,}8$; drei Schritte entfernt gilt $Q^* = -0{,}2 + 0{,}9 \cdot 8{,}8 = 7{,}72$. So wandert der Zielwert Schritt für Schritt rückwärts durch den Zustandsraum.
:::

:::slides-only{minutes="2.5" subtitle="Wie ein Agent ohne Weltmodell aus dem Vorhersagefehler (TD-Error) lernt"}
### Value-based: Q-Learning &amp; Deep Q-Network (DQN)
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# Kern des Q-Learning-Updates (Watkins 1992)
next_max  = 0.0 if done else Q[next_s].max()
td_target = reward + gamma * next_max
td_error  = td_target - Q[state, action]
Q[state, action] += alpha * td_error
```

<div class="ml-card">
<strong>Vom Tisch-Spiel zum Pixel-Spiel (DQN)</strong>
<ul>
<li>Tabelle klappt für 35 Gridworld-Felder, explodiert aber bei Millionen Pixelbildern.</li>
<li><strong>DQN:</strong> Ein <strong>CNN</strong> komprimiert rohe Pixel auf Muster (Ball, Gegner, Plattform) und schätzt daraus direkt die Q-Werte [@lin1992replay; @mnih2015dqn].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Intuition der Update-Regel</strong>
<ul>
<li><code>td_target</code>: tatsächlich erlebter Reward plus bester künftiger Wert.</li>
<li><code>td_error &gt; 0</code>: Aktion war <strong>besser als erwartet</strong> → Q-Wert steigt!</li>
<li><code>td_error &lt; 0</code>: Aktion war <strong>schlechter als erwartet</strong> → Q-Wert sinkt.</li>
<li><strong>Grenze:</strong> max<sub>a</sub> Q(s, a) funktioniert nur bei endlich vielen diskreten Aktionen.</li>
</ul>
</div>
</div>
</div>

> **Kernaussage:** Q-Learning propagiert ferne Zielbelohnungen über den lokalen Vorhersagefehler Schritt für Schritt bis zum Start zurück [@sutton1988td; @watkins1992qlearning].
<!-- notes -->
Führen Sie kurz durch die 4 Python-Zeilen; die formale Bellman-Gleichung steht für Interessierte in der Vertiefungsbox im Webbuch.
:::

### Policy-based, Actor-Critic und Proximal Policy Optimization (PPO)

Bei stetigen Aktionen (Lenkwinkel eines Autos, Motordrehmomente eines Roboters) oder riesigen Aktionsräumen (150.000 mögliche Tokens in einem Sprachmodell) versagt das Maximum über alle Aktionen in Q-Learning. **Policy-Gradient-Verfahren** wie *REINFORCE* (Williams 1992 [@williams1992reinforce]) parametrisieren die Strategie $\pi_\theta(a \mid s)$ direkt als neuronales Netz und erhöhen die Wahrscheinlichkeit jener Aktionen, die hohe Gesamtrückkehr brachten.

Das klassische Problem reiner Policy-Gradients ist ihre **hohe Varianz**: Eine einzelne zufällige Episode kann die Gewichte zu stark verschieben und eine mühsam gelernte Strategie in einem einzigen Update zerstören. Zwei Ideen machen moderne Politik-Verfahren stabil:
1. **Actor-Critic:** Neben dem **Actor** (Politik $\pi_\theta$) trainieren wir einen **Critic** (Wertfunktion / *State Value* $V_\phi(s)$). Statt die rohe Gesamtrückkehr zu bewerten, berechnen wir den **Vorteil (*Advantage*)** $\hat{A}_t$: *War die Aktion $A_t$ besser ($\hat{A}_t > 0$) oder schlechter ($\hat{A}_t < 0$) als im Zustand $S_t$ im Durchschnitt erwartet?* War der Zug besser als erwartet, erhöht der Actor seine Wahrscheinlichkeit; war er schlechter als der Schnitt, senkt er sie gezielt wieder ab.
2. **PPO-Clipping (*Proximal Policy Optimization*, Schulman et al. 2017 [@schulman2017ppo]):** Einfach gesagt wirkt PPO-Clipping wie ein **Sicherheitsgurt beim Lernen** (Abbildung 5): Sobald der Agent nach einem besonders glücklichen (oder schlechten) Versuch seine Aktionswahrscheinlichkeit in einem einzigen Lernschritt zu radikal umkrempeln will, kappt PPO den weiteren Lernanreiz bei etwa **±20 %** Änderung ($\varepsilon = 0{,}2$). Technisch vergleicht PPO dazu das Verhältnis $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{alt}}}(a_t \mid s_t)$ zwischen neuer und alter Strategie und flacht die Zielfunktion außerhalb von $[1 - \varepsilon, 1 + \varepsilon]$ komplett ab (Hinweis: hier bezeichnet $\varepsilon$ die Clipping-Grenze, nicht die Explorationsrate aus Q-Learning). Das verhindert, daß ein einzelner Ausreißer eine bereits gute Strategie über Nacht zerstört, und hält das Training erstaunlich stabil.

![PPO-Clipping-Zielfunktion für positiven und negativen Vorteil](/figures/13-ppo-clipping.png)

*Abbildung 5: Mechanik der geclippten PPO-Zielfunktion $L^{\text{CLIP}}(\theta)$ bei $\varepsilon = 0{,}2$: Sobald das Wahrscheinlichkeitsverhältnis den sicheren Korridor $[0{,}8;\, 1{,}2]$ verläßt, wird der weitere Gradient abgeflacht. Eigene reproduzierbare Darstellung nach Schulman et al. [@schulman2017ppo].*

:::vertiefung{title="Mathematische Vertiefung: PPO-Clipping und Generalized Advantage Estimation (GAE)"}
Die berühmte geclippte Surrogat-Zielfunktion von PPO lautet [@schulman2017ppo]:
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \Bigl[\min\!\bigl(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon)\hat{A}_t\bigr)\Bigr]$$
mit dem Wahrscheinlichkeitsverhältnis $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{alt}}}(a_t \mid s_t)}$.
- **Fall $\hat{A}_t > 0$ (gute Aktion):** Wir wollen $r_t(\theta)$ erhöhen, aber ab $r_t(\theta) > 1 + \varepsilon$ greift das Minimum und setzt die Steigung auf null. Es gibt keinen zusätzlichen Gewinn mehr für noch extremere Updates.
- **Fall $\hat{A}_t < 0$ (schlechte Aktion):** Wir wollen $r_t(\theta)$ senken, aber ab $r_t(\theta) < 1 - \varepsilon$ deckelt das Minimum den Anreiz, damit die Aktion nicht in einem einzigen Schritt komplett ausgelöscht wird.
- **GAE (Generalized Advantage Estimation, Schulman et al. 2016 [@schulman2016gae]):** In `src/ppo.py` unserer Sonic-2-Fallstudie [@kohl2026sonic2] werden die TD-Fehler $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$ mit einem Glättungsfaktor $\lambda \in [0, 1]$ exponentiell gewichtet summiert ($\hat{A}_t = \sum_{l \ge 0} (\gamma \lambda)^l \delta_{t+l}$), um einen sauberen Kompromiß zwischen Verzerrung (Bias) und Varianz zu erzielen.
:::

:::slides-only{minutes="2.5" subtitle="Warum PPO der De-facto-Standard für Spiele, Robotik und RLHF geworden ist"}
### Actor-Critic &amp; PPO-Clipping: Der Sicherheitsgurt im RL
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/13-ppo-clipping.png" alt="PPO Clipping Kurve fuer positiven und negativen Vorteil" />
</div>

> **Sicherheitsgurt im ±20-%-Band [@schulman2017ppo]:** Bei $r = 1{,}0$ bleibt die Aktion unverändert; links kappt das Plateau ab $r = 1{,}2$ überzogene Euphorie, rechts bremst es unter $r = 0{,}8$ radikales Löschen. So zerstört kein einzelner Glückstreffer eine bereits gute Strategie.
<!-- notes -->
Führen Sie die Studierenden erst über die x-Achse (r = 1,0 bedeutet unveränderte Aktionswahrscheinlichkeit), dann links über das Plateau ab 1,2 (bremst zu starke Euphorie bei positivem Vorteil) und rechts unter 0,8 (bremst radikales Auslöschen bei negativem Vorteil).
:::

### Historische Meilensteine und Anwendungen jenseits von Spielen

Die Geschichte des Reinforcement Learning verbindet Kontrolltheorie, Psychologie und tiefe neuronale Netze über sieben Jahrzehnte (inklusive objektiver Einordnung der Erfinder-Prioritäten):
- **Fundamente (1957–1995):** Richard Bellman formulierte 1957 die dynamische Programmierung [@bellman1957dp]; Richard Sutton entwickelte 1988 Temporal-Difference Learning [@sutton1988td]; Jürgen Schmidhuber stellte 1990 frühe differenzierbare rekurrente **Weltmodelle** für Planung und RL vor [@schmidhuber1990worldmodels]; Christopher Watkins und Peter Dayan (1992) formalisierten Q-Learning [@watkins1992qlearning], Ronald Williams (1992) REINFORCE [@williams1992reinforce] und Long-Ji Lin (1992) *Experience Replay* [@lin1992replay]; Gerald Tesauros **TD-Gammon** (1995) erreichte per neuronalem Selbstspiel erstmals Weltklasse im Backgammon [@tesauro1995tdgammon].
- **Deep RL in Spielen (2015–2020):** **DQN** (Mnih et al. 2015 [@mnih2015dqn]) lernte 49 Atari-Spiele direkt aus Rohpixeln; **AlphaGo** (2016 [@silver2016alphago]) besiegte Lee Sedol (und 2017 Ke Jie) im Go; **AlphaGo Zero** (2017 [@silver2017alphagozero]) und **AlphaZero** (2018 [@silver2018alphazero]) übertrafen menschliches Spielwissen in Go, Schach und Shogi rein durch Selbstspiel ohne eine einzige menschliche Partie; **MuZero** (2020 [@schrittwieser2020muzero]) lernte sogar die Spielregeln als internes Weltmodell mit.
- **Physische Welt & Mobilität (2019–2023):** Alex Kendall et al. (*Wayve*, 2019 [@kendall2019driving]) trainierten mit *Learning to Drive in a Day* erstmals ein echtes Fahrzeug in rund 37 Minuten Fahrzeit per Deep RL direkt auf der Straße zum Spurhalten (Belohnung: sicher gefahrene Distanz ohne Eingriff des Sicherheitsfahrers). Yiren Lu et al. (*Waymo*, 2023 [@lu2023imitation]) zeigten anschließend auf über 100.000 Meilen realer Stadtfahrten, warum **Imitation Learning allein nicht genügt**: Kombiniert man menschliche Fahrdaten mit einem sicherheitsorientierten RL-Ziel (*BC-SAC*), sinken kritische Fahrfehler in seltenen Grenzsituationen um über 38 %.

:::slides-only{minutes="2" subtitle="Von Rohpixel-Spielen (Atari DQN) bis zum Selbstspiel auf Weltklasse-Niveau (AlphaGo / Zero)"}
### Meilensteine in Spielen: Atari DQN &amp; AlphaGo / Zero
<div class="ml-cols">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-atari-dqn.gif" alt="Atari Breakout gespielt von DeepMind DQN" style="height:200px;width:auto;border-radius:8px;margin:0 auto 8px;" />
<strong>Atari DQN (2015) [@mnih2015dqn]</strong>
<p style="font-size:0.78rem;margin:4px 0 0;">Lernt 49 Videospiele rein aus Rohpixeln und entdeckt selbständig die Tunnel-Strategie in <em>Breakout</em>.</p>
</div>
<div class="ml-card" style="text-align:center;">
<img src="/figures/01-orig-alphago-move37.png" alt="Lee Sedol gegen AlphaGo beim Google DeepMind Challenge Match in Seoul 2016 (Zug 37)" style="max-height:200px;max-width:100%;width:auto;height:auto;border-radius:8px;margin:0 auto 8px;" />
<strong>AlphaGo &amp; AlphaZero (2016–18) [@silver2016alphago; @silver2017alphagozero; @silver2018alphazero]</strong>
<p style="font-size:0.78rem;margin:4px 0 0;">Verbindet neuronale Netze mit Baumsuche (Lee Sedol vs. AlphaGo, Seoul 2016, Zug 37); <em>AlphaZero</em> meistert Go, Schach &amp; Shogi ganz ohne Menschendaten.</p>
</div>
</div>

> **Bildzitate (§ 51 UrhG):** Vom Pixel-Spiel (DQN) über den berühmten 37. Zug (AlphaGo, Rückbezug zu VL 01) bis zum reinen Selbstspiel (AlphaZero) ohne menschliche Partien.
<!-- notes -->
Die Aufteilung auf zwei Folien gibt den historischen Aufnahmen deutlich mehr Raum; das Bild rechts greift direkt den berühmten 37. Zug gegen Lee Sedol (März 2016) aus Vorlesung 01 wieder auf.
:::

:::slides-only{minutes="2" subtitle="Vom Simulator auf die echte Straße: Wayve (2019) und Waymo (2023)"}
### Meilensteine in der Mobilität: Wayve &amp; Waymo
<div class="ml-cols-wide">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-wayve-drive.png" alt="Wayve Learning to Drive in a Day Actor-Critic Architektur" style="max-height:245px;width:auto;border-radius:8px;margin:0 auto 6px;" />
<div style="font-size:0.72rem;color:#e2e8f0;"><em>Actor-Critic-Fahrzeugarchitektur aus Kendall et al. (ICRA 2019, § 51 UrhG).</em></div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wayve: <em>Learning to Drive in a Day</em> [@kendall2019driving]</strong>
<ul>
<li>Erstes reales Auto, das Spurhalten direkt auf der Straße per Deep RL lernt (rund <strong>37 Minuten</strong> Fahrzeit).</li>
<li><strong>Reward:</strong> Sicher gefahrene Distanz ohne Eingriff des Sicherheitsfahrers.</li>
</ul>
</div>
<div class="ml-card">
<strong>Waymo: <em>Imitation Is Not Enough</em> [@lu2023imitation]</strong>
<ul>
<li>Über 100.000 Meilen realer Stadtfahrten: Reine Nachahmung scheitert an seltenen Grenzfällen.</li>
<li>Kombination aus Nachahmung + sicherheitsorientiertem RL senkt Fehler um <strong>&gt; 38 %</strong>!</li>
</ul>
</div>
</div>
</div>

> **Lehre für die Praxis:** In der physischen Welt schließt RL genau jene Sicherheitslücken, an denen reines Imitation Learning scheitert.
<!-- notes -->
Das Architektur-Diagramm von Wayve (Kendall et al. 2019) ist nun groß und klar lesbar; heben Sie rechts das Waymo-Ergebnis hervor, das direkt an unsere Kritik am Supervised Learning vom Anfang anknüpft.
:::

### Systematische Grenzen von RL: Reward Hacking, Rechenhunger & Realitätscheck

Reinforcement Learning wirkt auf den ersten Blick elegant, ist in der Praxis aber das **fragilste** der drei ML-Paradigmen. Vier systematische Schwächen entscheiden über Erfolg oder Scheitern:

1. **Reward Hacking (*Specification Gaming*):** Ein RL-Agent optimiert niemals das, was wir *meinen*, sondern buchstäblich die mathematische Formel, die wir *hingeschrieben* haben. Nach **Goodharts Gesetz** (Goodhart 1975 [@goodhart1975monetary]: sobald eine bloße Ersatzkennzahl zum harten Optimierungsziel wird, verliert sie ihre Aussagekraft als Qualitätsmaß) findet ein starker Optimierer gnadenlos jede Lücke. Ein berühmtes Beispiel dokumentierten Krakovna et al. [@krakovna2020specgaming] im Bootsrennen *CoastRunners*: Weil grüne Turbo-Tonnen unterwegs Punkte gaben, fuhr der RL-Agent gar nicht erst ins Ziel, sondern kreiste endlos in einer kleinen Bucht, brannte dabei sogar ab und sammelte dennoch mehr Punkte als jeder menschliche Spieler! Exakt dasselbe Phänomen erleben wir gleich in unserem eigenen *Sonic-2*-Projekt.
2. **Sample-Ineffizienz & Rechenhunger:** Ein Mensch versteht ein neues Spiel in Minuten; ein Deep-RL-Agent braucht oft Millionen Spielschritte (bei *Sonic 2* rund 10 Millionen Schritte auf 8 parallelen Umgebungen [@kohl2026sonic2]). Genau wegen solcher enormen, zeitlich begrenzten Rechenspitzen nutzt man für großes RL-Training typischerweise elastische **Cloud-GPU-Ressourcen** statt lokaler Laptops (vgl. Cloud-Grundprinzip in Vorlesung 01 und MLOps in Vorlesung 06).
3. **Instabilität, Hyperparameter-Empfindlichkeit & Seed-Varianz:** Weil der Agent seine eigenen Trainingsdaten erzeugt, kann eine winzige Änderung der Lernrate oder von $\gamma$ eine bisher gute Strategie abrupt kollabieren lassen. Derselbe Code liefert mit einem anderen Zufalls-Seed mitunter völlig andere Ergebnisse.
4. **Sim-to-Real-Lücke & Sicherheit:** Ein Spiel-Agent darf zehntausendmal in eine Schlucht stürzen; ein echtes Auto, ein Operationsroboter oder ein Finanz-Agent darf das nicht. Deshalb trainiert man physische RL-Systeme meist zuerst in Simulationen und muß die Lücke zur realen Physik (*Sim-to-Real Gap*) aufwendig schließen.

:::slides-only{minutes="2.5" subtitle="Goodharts Gesetz im RL: Agenten optimieren unsere Formel, nicht unsere Absicht"}
### Gefahr Nr. 1: Reward Hacking (Specification Gaming)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Berühmte Praxis-Fälle [@krakovna2020specgaming]</strong>
<ul>
<li><strong><em>CoastRunners</em>-Boot:</strong> Statt das Rennen zu beenden, dreht der Agent endlos Kreise über nachwachsende Punkte-Tonnen: höherer Score, aber nie im Ziel!</li>
<li><strong>Roboter-Greifer:</strong> Statt einen Block zu greifen, schwebt die Hand direkt vor der Kamera und täuscht den menschlichen Bewerter.</li>
<li><strong>LLM-Reward-Modelle:</strong> Produzieren überlange, schmeichelhafte Antworten (<em>Sycophancy</em>), weil die Bewertungsfunktion Länge belohnt [@gao2023overoptimization; @sharma2024sycophancy].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Konkrete Gegenmaßnahmen</strong>
<ul>
<li><strong>Anti-Farming &amp; Einmal-Boni:</strong> Zwischenbelohnungen nur bei echtem neuem Fortschritt (<em>FoundNewArea</em> / Frontier-Regel).</li>
<li><strong>Harte Verifier statt weicher Proxys:</strong> Wo möglich gegen objektive Realität prüfen (Compiler, Tests, Ziel-Flag).</li>
<li><strong>KL-Regularisierung &amp; Clipping:</strong> Verhindert, daß sich die Policy zu weit in absurde Lücken entfernt.</li>
</ul>
</div>
</div>
</div>

> **Kernaussage [@goodhart1975monetary]:** Reward Hacking ist kein „Bug“ des Algorithmus, sondern der Beweis, daß der Optimierer eine schlecht definierte Zielfunktion perfekt ausnutzt!
<!-- notes -->
Die Brücke von CoastRunners zu Sonic 2 und LLM-Bewertungsfunktionen zeigt den Studierenden, daß es sich um ein einziges universelles Phänomen über alle Anwendungsfelder hinweg handelt.
:::

#### Realitätscheck aus der eigenen Forschung: `AutoResearch_SuperMarioBros`

Wie hart Sample-Ineffizienz, Instabilität und Evaluator-Rauschen in der Praxis zuschlagen, zeigt ein reales Experiment aus diesem Kurs: In Vorlesung 12 haben wir Andrej Karpathys **`autoresearch`** kennengelernt [@karpathy2026autoresearch], bei dem ein autonomer Coding-Agent im 5-Minuten-Takt selbständig Hypothesen an `train.py` testet und gegen eine schnelle, rauscharme, schreibgeschützte Validierungsmetrik (`val_bpb`) bewertet.

Im Open-Source-Experiment **`AutoResearch_SuperMarioBros`** [@kohl2026marioresearch] wurde genau diese autonome Forschungsschleife auf **Reinforcement Learning** übertragen: Ein autonomer Agent (Claude Code) durfte frei `train.py` verändern (Algorithmus, CNN-Architektur, Replay-Buffer, Hyperparameter, Reward Shaping), während `evaluate.py` schreibgeschützt blieb und pro Lauf genau 10 Minuten GPU-Trainingszeit zur Verfügung standen (`total_reward = 10.000 + Zeitbonus + Score + max_x` bei Ziel-Fahne, sonst `Score + max_x`).

Das Ergebnis über **63 reale autonome Experimente** (über 10 Stunden reine Laufzeit, Branch `autoresearch/Apr8_2026/results.tsv`) ist ein lehrreicher Kontrast zum Supervised Learning (Abbildung 6):

![Realer Verlauf der 63 autonomen RL-Experimente in Super Mario Bros](/figures/13-autoresearch-mario-63.png)

*Abbildung 6: Alle 63 realen autonomen Experimente aus `JensKohl/AutoResearch_SuperMarioBros` (`results.tsv`, je 10 Min. Budget): 10 Änderungen behalten (`keep`), 52 verworfen (`discard`), 1 Absturz (`crash`), und 0 von 63 Läufen erreichten im deterministischen Eval die Zielfahne (`flag_get = False`). Eigene Auswertung der realen Experiment-Logs [@kohl2026marioresearch].*

Die Experiment-Logs zeigen drei klare Gründe, warum automatisches Experimentieren im RL viel schwerer ist als beim Vortraining von Sprachmodellen:
- **Sample-Ineffizienz unter Zeitbudget:** In 10 Minuten sammelt der Agent nur rund 50.000 Schritte. Von 63 Experimenten blieben nur **10 Verbesserungen** bestehen (Bestwert **1.734** in Experiment 19 durch bewährte Stabilisierungs-Tricks beim Netz- und Wert-Training wie Double DQN [@vanhasselt2016ddqn], 2-Step-Returns, Gradient Clipping und Kaiming-Initialisierung [@he2015delving]); keines der 63 Experimente löste das Level im Test (`flag_get = False`).
- **Extreme Instabilität (Q-Divergenz):** Eine winzige Erhöhung von $\gamma$ von 0,99 auf 0,995 (Experiment 23) löste **Q-Divergenz** aus: Die geschätzten Q-Werte schaukelten sich unkontrolliert auf, das Netz wurde unbrauchbar und die Punktzahl stürzte auf 40 ab; der Wechsel auf PPO (Experiment 45) führte zu einem sofortigen Absturz (`crash`); Experiment 57 erzielte 1.435 Punkte durch Score-Farming (1.000 Score bei nur $x = 435$ Distanz).
- **Verrauschter Evaluator statt sauberem `val_bpb`:** In mehreren Läufen (Experimente 26, 27, 31) speicherte das Best-Snapshot-Verfahren zufällige Glücks-Ausreißer (*„snapshot scheme amplifies luck“*). Damit bestätigt sich die Grundregel aus Vorlesung 12: Autonome Forschungsschleifen glänzen nur dort, wo der Evaluator **schnell, rauscharm und unverfälschbar** ist!

:::slides-only{minutes="3" subtitle="Direkter Realitätscheck zu Karpathys autoresearch (VL 12): 63 reale RL-Läufe à 10 Minuten"}
### Grenzen von RL: Realitätscheck `AutoResearch_SuperMarioBros`
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/13-autoresearch-mario-63.png" alt="Verlauf aller 63 realen autonomen RL-Experimente in Super Mario Bros" />
</div>

> **Überblick (63 Läufe à 10 Min.) [@kohl2026marioresearch]:** Nur 10 grüne Versuche brachten Fortschritt, 52 wurden verworfen, **0/63** erreichten das Level-Ziel! **Q-Divergenz** = Aufschaukel-Effekt: Da das Netz eigene Q-Schätzungen als Lernziel nutzt, verstärken sich Überschätzungen (z. B. $\gamma: 0{,}99 \to 0{,}995$) bis zur Unbrauchbarkeit.
<!-- notes -->
Erklären Sie Q-Divergenz in einem Satz: Da das Netz beim Bootstrapping seine eigene Schätzung als Ziel nutzt, können sich kleine Überschätzungen selbst verstärken, bis alle Q-Werte explodieren.
:::

---

### 3. Case Study I: Reinforcement Learning mit *Sonic the Hedgehog 2* (CNN und PPO)

:::slides-only{layout="section" minutes="0.5"}
# 3. Case Study I: Sonic 2
## Klassisches Deep RL: Rohpixel, NatureCNN, PPO & Reward Shaping
<!-- notes -->
Wir runden klassisches Deep RL nun zuerst mit unserer großen Praxis-Fallstudie ab, bevor wir im zweiten Teil zu Reinforcement Learning für große Sprachmodelle wechseln.
:::

Kann eine KI lernen, das schnelle Jump-’n’-Run *Sonic the Hedgehog 2* (*Emerald Hill Zone Act 1*) rein aus rohen Spielbildern eigenständig zu meistern? Auf den ersten Blick wirkt das wie ein Spielzeugproblem, doch technisch vereint es sämtliche Schwierigkeiten realer Steuerungsaufgaben [@kohl2026sonic2]:
- **Vorverarbeitung des Zustandsraums (`src/env_wrappers.py`):** Jeder rohe Spiel-Frame hat 320 × 224 × 3 RGB-Pixel (215.040 Farbwerte). Im Code werden **keine Graustufen** verwendet; stattdessen verkleinert `ResizeObservation` jedes RGB-Bild auf 84 × 84 × 3 (21.168 Werte = **90,2 % Reduktion pro Einzelbild**), und `FrameSkip(skip=3)` hält jede gewählte Aktion drei Frames lang stabil. Anschließend stapelt `PyTorchFrameStack` die letzten **4 RGB-Frames** zu einem `(12, 84, 84)`-Tensor, wohlgemerkt **nicht** zur Datenverkleinerung, sondern damit das neuronale Netz aus dem Vergleich aufeinanderfolgender Bilder **Bewegung, Geschwindigkeit, Sprungkurven und entgegenkommende Hindernisse** erkennen kann!
- **Reduktion des Aktionsraums (`SonicDiscretizer`):** Der Controller besitzt 12 Tasten ($2^{12} = 4.096$ Kombinationen, fast alle sinnlos). Die Reduktion auf **10 logische Spiel-Aktionen** (Links, Rechts, Sprung links/rechts, Rollen, Ducken, Spin Dash) verkleinert den Suchraum um das 400-Fache.
- **Nicht-triviale Physik:** Steile Rampen und Loopings erfordern Anlauf oder einen *Spin Dash*; Gegner und Hindernisse lauern auf mehreren Höhenebenen.

#### Architektur: Vom Rohpixel-Stack über CNN (VL 08) zum PPO-Update

Das Open-Source-Repository [`JensKohl/Sonic2_ReinforcementLearning`](https://github.com/JensKohl/Sonic2_ReinforcementLearning) [@kohl2026sonic2] implementiert die gesamte Pipeline ohne Black-Box-RL-Framework von Grund auf in sauber kommentiertem PyTorch (`src/agent.py`, `src/ppo.py`, `src/env_wrappers.py`, `src/evaluate_hud.py`) (Abbildung 7):

![Schematischer Ablauf CNN + PPO bei Sonic 2](/diagrams/13-sonic2-cnn-ppo.drawio.svg)

*Abbildung 7: Zusammenspiel von 4 gestapelten RGB-Frames, NatureCNN (Brücke zu VL 08), Actor- und Critic-Kopf, dem zentralen Rollout-Buffer (über 8 parallele Umgebungen) und dem PPO-Clipping-Update in `Sonic2_ReinforcementLearning` [@kohl2026sonic2]. Eigene Darstellung.*

**So arbeitet der PPO-Algorithmus am konkreten Sonic-Beispiel:** In **Phase 1 (Spielen & Sammeln)** laufen **8 Sonic-Emulatoren parallel**. Die 8 parallelen Emulatoren erhöhen den **Durchsatz** (8 Kerne sammeln Spielschritte rund 8× schneller, was bei ~10 Mio. Schritten entscheidend ist) und die **Trainingsstabilität**: Ein einzelner Emulator liefert Dutzende fast identischer Einzelbilder hintereinander, während 8 unabhängige Spielstände gleichzeitig für deutlich vielfältigere, weniger korrelierte Erfahrungen im Trainings-Batch sorgen. Das gemeinsame **NatureCNN** (aus Vorlesung 08) komprimiert die 4 gestapelten RGB-Bilder auf wesentliche Spielmerkmale (Plattformen, Gegner, Ringe, Rampen). Darauf sitzen zwei Köpfe: Der **Actor** berechnet die Wahrscheinlichkeiten der 10 Züge und wählt eine Aktion; der **Critic** schätzt den **State Value** $V(S_t)$, also wie viel Gesamtbelohnung ab diesem Spielbild durchschnittlich noch zu erwarten ist. Für **jeden einzelnen Spielschritt und jedes Environment** legt Phase 1 ein 6er-Tupel im **Rollout-Buffer** ab: aktueller Zustand $S_t$, gewählte Aktion $A_t$, **Log-Wahrscheinlichkeit** $\log \pi_\theta(A_t \mid S_t)$ (die logarithmierte Wahrscheinlichkeit, mit der der Actor diesen Zug gewählt hat; sie dient später als Vergleichsbasis gegen zu große Politik-Sprünge), sofortiger Reward $r_t$, **State Value** $V(S_t)$ und das `Done`-Flag (ob die Episode endete). Sobald der Buffer voll ist, startet **Phase 2 (Lernen)**: Über **GAE** (*Generalized Advantage Estimation*, Schulman et al. 2016 [@schulman2016gae]) rechnet der Algorithmus für jeden gespeicherten Schritt zurück, ob der gewählte Zug besser oder schlechter war als vom Critic erwartet ($\hat{A}_t > 0$ oder $< 0$). Anschließend aktualisiert `PPOAlgo.update()` das Netz in 4 Mini-Batch-Epochen mit **PPO-Clipping** ($\varepsilon = 0{,}2$) und einem kleinen **Entropie-Bonus** (`ent_coef = 0.02`, der Exploration offen hält), bevor der Buffer geleert wird und die nächste Spielrunde beginnt.

:::slides-only{minutes="2" subtitle="Problemstellung und gezielte Komplexitätsreduktion bei Sonic the Hedgehog 2"}
### Case Study I: Kann eine KI *Sonic 2* eigenständig spielen?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-sonic-looping.jpg" alt="Sonic the Hedgehog 2 Spielszene" style="max-height:190px;width:auto;border-radius:8px;margin:0 auto;" />
<div style="font-size:0.72rem;color:#e2e8f0;margin-top:6px;"><strong>Emerald Hill Zone Act 1:</strong> Rohpixel, hohe Geschwindigkeit, Loopings &amp; Gegner (§ 51 UrhG).</div>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Vorverarbeitung in <code>src/env_wrappers.py</code> [@kohl2026sonic2]</strong>
<ul>
<li><strong>RGB-Verkleinerung:</strong> 320×224×3 → 84×84×3 (<strong>−90,2 %</strong> pro Bild, ohne Graustufen).</li>
<li><strong>4 Frames stapeln (12×84×84, <code>FrameSkip=3</code>):</strong> Macht <strong>Bewegung, Tempo &amp; Hindernisse</strong> sichtbar!</li>
<li><strong><code>SonicDiscretizer</code>:</strong> 2<sup>12</sup> = 4.096 Controller-Kombis → <strong>10 sinnvolle Spiel-Aktionen</strong> (400× kleinerer Suchraum!).</li>
</ul>
</div>
</div>
</div>

> **Praxis-Regel im RL:** Gute Zustands- und Aktions-Repräsentation bringt oft mehr als ein noch größeres neuronales Netz!
<!-- notes -->
Stellen Sie klar heraus, wieso 4 RGB-Frames gestapelt werden: nicht zur Datenkompression, sondern weil ein einzelnes Standbild nicht verrät, in welche Richtung sich Sonic und Gegner bewegen.
:::

:::slides-only{minutes="2.5" subtitle="Verbindet das CNN aus Vorlesung 08 mit Actor-Critic-PPO über den Rollout-Buffer"}
### Case Study I: Architektur von CNN + PPO bei *Sonic 2*
<div class="ml-diagram-lg">
<img src="/diagrams/13-sonic2-cnn-ppo.drawio.svg" alt="Architektur CNN mit PPO bei Sonic 2 mit vollbreitem Rollout-Buffer" />
</div>

> **Ablauf [@kohl2026sonic2]:** Das **NatureCNN** reduziert die Spielwelt auf wesentliche Elemente; der **Actor** wählt Aktionen, der **Critic** schätzt den State Value, und **PPO** lernt stabil aus dem Rollout-Buffer.
<!-- notes -->
Gehen Sie im Uhrzeigersinn durch die Grafik: oben Phase 1 (8 parallele Emulatoren), in der Mitte der Rollout-Buffer mit allen 6 gespeicherten Feldern, unten Phase 2 (GAE → PPO-Clipping → Netz-Update).
:::

#### Die Kunst des Reward Shaping: Drei reale Fehlschläge bis zur Lösung V18

Die größte Herausforderung bei *Sonic 2* war nicht der PPO-Code, sondern die **Belohnungsfunktion** (`SonicRewardV18` in `src/env_wrappers.py`). Das Spielziel klingt klar: **Erreichen des Level-Endes bei möglichst wenig Lebensverlust (und hoher Geschwindigkeit)**, wobei gesammelte Ringe als Schutz gegen Gegnerkontakt dienen. Doch fast jede naive Gewichtung führte im realen Training sofort zu überraschenden Fehlverhalten:

1. **Fehlschlag 1 (Ring-/Lebensverlust zu hoch gewichtet):** Der Agent entdeckte rasch, daß Gegnerkontakt und Ringverlust schmerzhafte Negativ-Belohnungen auslösen, während bloßes **Stehenbleiben** die Strafe 0 bringt. Ergebnis: Der Agent erstarrte sicherheitsbewußt statt das Level anzugehen (Video 1 links).
2. **Fehlschlag 2 (Bewegung nach rechts zu stark gewichtet):** Der Agent stürmte blindlings nach rechts und scheiterte dauerhaft an hohen vertikalen Hindernissen und Loopings, weil er nie lernte, kurz zurückzulaufen und Anlauf zu nehmen (Video 2 rechts).

<div class="ml-cols">
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v13-stehenbleiben-poster.png" src="/figures/13-sonic-v13-stehenbleiben.mp4"></video>
<div class="ml-video-cap"><strong>Fehlschlag 1 (<code>success_run_v13</code>):</strong> Zu hohe Strafe für Ring-/Lebensverlust lähmt den Agenten.<br/><em>Ausgenommen von CC BY-SA 4.0; wissenschaftliches Videozitat nach § 51 UrhG zur Analyse des eigenen PPO-Agenten.</em></div>
</div>
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-looping-fehler-poster.png" src="/figures/13-sonic-looping-fehler.mp4"></video>
<div class="ml-video-cap"><strong>Fehlschlag 2 (<code>vertical_failure_deterministic</code>):</strong> Zu starkes Rechts-Gewicht verhindert Anlauf vor vertikalen Hindernissen.<br/><em>Ausgenommen von CC BY-SA 4.0; wissenschaftliches Videozitat nach § 51 UrhG.</em></div>
</div>
</div>

3. **Fehlschlag 3 (Echtes Reward Hacking vor dem Looping!):** Als zusätzlich ein Geschwindigkeits-Bonus für schnelles Rechtslaufen eingeführt wurde, entdeckte der Agent eine perfekte Lücke: Da er den Looping nicht schaffte, lief er vor der Rampe kurz nach links, sprintete wieder nach rechts, kassierte erneut den Speed-Bonus und wiederholte dieses **Hin-und-Her-Pendeln** bis zum Zeitablauf!
4. **Die Lösung in `SonicRewardV18` (`Anti-Farming` + `Backtrack Credit` + `FoundNewArea`):** Die finale Belohnungsfunktion schließt diese Lücke durch drei präzise Regeln im Python-Code (`src/env_wrappers.py` [@kohl2026sonic2]):
   - **Frontier-Regel (`on_frontier`):** Tempo-Bonus (`speed**2`) gibt es nur noch, wenn Sonic sich nahe seiner persönlichen Rekordposition befindet (`curr_x > self.max_x - 300`). Pendeln im alten Bereich bringt 0 Punkte!
   - **Einmalige Exploration (`visited_tiles`):** Jede neue 16×16-Kachel der Spielwelt gibt exakt einmal `discovery_bonus = 0.02`.
   - **Gezielter Anlauf-Kredit (`backtrack_credit`):** Kurzes Zurücklaufen in der Rampenzone baut einen Bonus-Multiplikator für den nächsten Vorwärtssprint auf, ergänzt um Strafen für Ring-/Lebensverlust und den klaren Ziel-Bonus (`win_bonus = 500.0`).

```python
# Auszug aus SonicRewardV18 (JensKohl/Sonic2_ReinforcementLearning/src/env_wrappers.py)
on_frontier = curr_x > (self.max_x - 300)          # Anti-Farming-Grenze!
speed = max(0, velocity_x) if on_frontier else 0
speed_factor = 1.0 + (self.backtrack_credit * 0.1) # Anlauf-Multiplikator
momentum_reward = (speed ** 2) * 0.02 * speed_factor

tile = (curr_x // 16, curr_y // 16)
discovery_bonus = 0.02 if tile not in self.visited_tiles else 0.0
self.visited_tiles.add(tile)                       # jede Kachel zählt nur 1x!
```

Formal faßt die gewichtete Gesamtbelohnung je Schritt $t$ (hier kompakt als $r_t$ statt $R_{t+1}$ geschrieben) alle sechs Wirkungshebel zusammen:

$$r_t = \omega_1 \cdot \text{Progress}_t + \omega_2 \cdot \text{SpeedBonus}_t + \omega_3 \cdot \text{FoundNewArea}_t + \omega_4 \cdot \text{Rings}_t - \omega_5 \cdot \text{LostLives}_t + \omega_6 \cdot \text{LevelComplete}_t$$

#### Ergebnis: Level-Durchlauf nach ~10 Millionen Schritten

Nach rund **10 Millionen Trainingsschritten** (auf 8 parallelen Umgebungen) meistert der V18-Agent *Emerald Hill Zone Act 1* flüssig inklusive Loopings, S-Kurven, Gegnern und Ziel-Schild. Das folgende Video zeigt den flüssigen Durchlauf; wer das Repository lokal über `uv run python src/evaluate_hud.py` startet, kann sich zusätzlich live die geschätzten Aktionswahrscheinlichkeiten, die Policy-Entropie und den Momentan-Reward als HUD einblenden lassen [@kohl2026sonic2]:

<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v18-erfolg-poster.png" src="/figures/13-sonic-v18-erfolg.mp4"></video>
<div class="ml-video-cap"><strong>Ergebnis Case Study I (<code>sonic_victory_standardized</code>, V18 nach ~10 Mio. Schritten):</strong> Flüssiger Durchlauf inklusive Loopings und Ziel-Schild. Quellcode: <a href="https://github.com/JensKohl/Sonic2_ReinforcementLearning" target="_blank" rel="noopener">github.com/JensKohl/Sonic2_ReinforcementLearning</a>.<br/><em>Ausgenommen von CC BY-SA 4.0; wissenschaftliches Videozitat nach § 51 UrhG zur Analyse des eigenen PPO-Agenten.</em></div>
</div>

```bash
# Lokaler Start von Sonic2_ReinforcementLearning (eigene Sega-ROM erforderlich)
git clone https://github.com/JensKohl/Sonic2_ReinforcementLearning.git
cd Sonic2_ReinforcementLearning
uv sync
uv run python src/train.py                  # Training auf 8 parallelen Umgebungen
uv run python src/evaluate_hud.py --model models/checkpoints/latest_checkpoint.pth
```

#### Interaktives Labor 1: Gridworld Q-Learning & Reward Hacking (mit Schritt-für-Schritt-Live-Demo)

**Sinn und Zweck dieses Labors:** Während *Sonic 2* rund 10 Millionen Spielschritte auf 8 parallelen Emulatoren benötigt, verdichtet diese **5×7-Gridworld** exakt dieselben RL-Prinzipien (Exploration $\varepsilon$, Weitsicht $\gamma$, Angststarre, Reward Hacking und den `FoundNewArea`-Fix) auf ein transparentes Spielfeld, das in **unter 20 Millisekunden** im Browser trainiert. Weil jeder Zustand direkt sichtbar ist, können Sie den Agenten **Schritt für Schritt durch das Labyrinth begleiten** und im **Live-Variablen-Inspektor** alle vier Q-Werte (↑, →, ↓, ←), die gewählte Aktion $A_t$, den Schritt-Reward $R_{t+1}$ und die laufende Rückkehr $G_0$ live ablesen!

- **Tab 1 (*„1. Exploration ($\varepsilon$), Weitsicht ($\gamma$) & Live-Demo“*):** Trainieren Sie live mit verschiedenen Werten für $\varepsilon$, $\gamma$ (ab 0,00, inklusive kurzsichtigem Preset $\gamma = 0{,}20$) und Episodenzahl. Klicken Sie danach auf **„⏭ 1 Schritt“** oder **„▶ Live abspielen“**, um in jedem Feld zu sehen, *warum* der Agent exakt diese Richtung wählt (der höchste der 4 Q-Werte ist grün hervorgehoben!).
- **Tab 2 (*„2. Reward Hacking erleben & Schritt für Schritt prüfen“*):** Schalten Sie zwischen den drei *Sonic-2*-Analoga um (überhöhte Gegner-Strafe → Lähmung; wiederholbarer +2-Bonus → Endlos-Pendeln; einmaliger `FoundNewArea`-Bonus → sicherer Ziel-Durchlauf) und verfolgen Sie den Pendel-Hack live Schritt für Schritt im Variablen-Inspektor.

:::marimo{title="Interaktives Labor 1: Gridworld Q-Learning & Reward Hacking (mit Live-Demo)" source="/notebooks/marimo/13_gridworld_qlearning_labor.py" height="940" description="Trainieren Sie Q-Learning live auf einem 5x7-Spielfeld und begleiten Sie den Agenten Schritt für Schritt inklusive aller 4 Q-Werte und Variablen (Tab 1: Exploration & Weitsicht; Tab 2: Reward Hacking & Sonic-2-Fix)."}
:::

:::slides-only{minutes="2" subtitle="Was wir belohnen, was wir bestrafen und warum die Gewichte alles entscheiden"}
### Case Study I: Herleitung der Belohnungsfunktion
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Ziel &amp; positive Signale (Belohnen)</strong>
<ul>
<li><strong>Hauptziel:</strong> <strong>Erreichen des Level-Endes bei möglichst wenig Lebensverlust</strong> (und hoher Geschwindigkeit).</li>
<li><strong>Zwischensignale:</strong> Neuer Fortschritt (<code>max_x</code>), hohes Tempo für Loopings und Ringe als Schutz gegen Gegnerkontakt.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Negative Signale &amp; Risiko</strong>
<ul>
<li><strong>Bestrafen:</strong> Verlust von Ringen (−1.000 skaliert) und Verlust eines Lebens (−2.500 skaliert).</li>
<li><strong>Die Kern-Schwierigkeit:</strong> Nicht die Einzelzutaten sind schwer, sondern ihre <strong>relative Gewichtung <em>ω</em><sub>1</sub> … <em>ω</em><sub>6</sub></strong> untereinander!</li>
</ul>
</div>
</div>
</div>

> **Spannungsfeld:** Ein einziges falsch skaliertes Gewicht kippt den Agenten von mutigem Fortschritt in Angststarre oder absurdes Punkte-Farming.
<!-- notes -->
Bauen Sie hier gezielt die Spannung für die nächsten beiden Folien mit den realen Fehlschlag-Videos auf!
:::

:::slides-only{minutes="2.5" subtitle="Echte Aufnahmen aus dem Training: Angst vor Verlust vs. blockierter Looping"}
### Case Study I: Reale Fehlschläge 1 &amp; 2 (Live-Videos)
<div class="ml-cols">
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v13-stehenbleiben-poster.png" src="/figures/13-sonic-v13-stehenbleiben.mp4"></video>
<div class="ml-video-cap"><strong>1. Leben/Ringe zu hoch gewichtet:</strong> Agent lernt, daß <strong>Stehenbleiben</strong> sicherer ist als Laufen! (§ 51 UrhG)</div>
</div>
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-looping-fehler-poster.png" src="/figures/13-sonic-looping-fehler.mp4"></video>
<div class="ml-video-cap"><strong>2. Rechtslaufen zu stark gewichtet:</strong> Agent holt vor vertikalen Hindernissen keinen Anlauf! (§ 51 UrhG)</div>
</div>
</div>

> **Praxis-Erkenntnis:** Beide Videos zeigen keinen Code-Bug, sondern exakt die optimale Lösung der jeweils schlecht gewichteten Belohnungsfunktion!
<!-- notes -->
Spielen Sie beide kurzen Clips direkt auf der Folie ab (klicken → stumm im Loop). Im Webbuch-Labor 1 können Studierende exakt dasselbe Verhalten Schritt für Schritt in der Gridworld nachstellen.
:::

:::slides-only{minutes="2.5" subtitle="Fehlschlag 3: Pendeln vor dem Looping und der Anti-Farming-Fix in V18"}
### Case Study I: Reward Hacking &amp; Lösung `SonicRewardV18`
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# Auszug aus SonicRewardV18 (src/env_wrappers.py)
on_frontier = curr_x > (self.max_x - 300)
speed = max(0, velocity_x) if on_frontier else 0
speed_factor = 1.0 + (self.backtrack_credit * 0.1)
momentum_reward = (speed ** 2) * 0.02 * speed_factor

tile = (curr_x // 16, curr_y // 16)
discovery_bonus = (
    0.02 if tile not in self.visited_tiles else 0.0
)
self.visited_tiles.add(tile)  # nur 1x pro Kachel!
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Reward Hacking &amp; die 3 Fixes in V18</strong>
<ul>
<li><strong>Problem:</strong> Vor dem Looping pendelte Sonic links–rechts, um endlos Speed-Bonus zu farmen.</li>
<li><strong><code>on_frontier</code>:</strong> Tempo zählt nur nahe am Rekord <code>max_x</code>.</li>
<li><strong><code>visited_tiles</code>:</strong> Jede 16×16-Kachel gibt nur <strong>1×</strong> Bonus.</li>
<li><strong><code>backtrack_credit</code>:</strong> Belohnt gezielten Rampen-Anlauf [@kohl2026sonic2].</li>
</ul>
</div>
</div>
</div>

> **Formel V18:** $r_t = \omega_1\,\text{Progress} + \omega_2\,\text{Speed} + \omega_3\,\text{NewArea} + \omega_4\,\text{Rings} - \omega_5\,\text{Lives} + \omega_6\,\text{Win}$ (maximiert wird die **Gesamtsumme** $G_t$).
<!-- notes -->
Der echte Code-Auszug aus `JensKohl/Sonic2_ReinforcementLearning/src/env_wrappers.py` zeigt den Studierenden, wie präzise reale Reward-Engineering-Fixes im Code aussehen.
:::

:::slides-only{minutes="2" subtitle="Nach ~10 Mio. Schritten auf 8 parallelen Umgebungen meistert der V18-Agent Emerald Hill Zone Act 1"}
### Case Study I: Ergebnis *Sonic 2* (Live-Video)
<div class="ml-video-card ml-video-lg" style="max-width:540px;margin:0 auto;">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v18-erfolg-poster.png" src="/figures/13-sonic-v18-erfolg.mp4" style="max-height:245px;"></video>
<div class="ml-video-cap"><strong>V18-Durchlauf:</strong> Loopings &amp; Ziel-Schild · <code>github.com/JensKohl/Sonic2_ReinforcementLearning</code> [@kohl2026sonic2] (§ 51 UrhG).</div>
</div>

> **Bilanz Case Study I:** Deep RL löst komplexe visuelle Steuerung ohne menschliche Spiel-Labels, verlangt aber ~10 Mio. Schritte und sorgfältiges Reward Shaping.
<!-- notes -->
Spielen Sie das Erfolgs-Video groß und mittig ab und zeigen Sie anschließend auf der Live-Demo-Folie Q-Learning und Reward Hacking direkt im Browser.
:::

:::slides-only{minutes="2" subtitle="Interaktiv im Hörsaal: Exploration, Weitsicht γ = 0,20 vs. 0,95 & Reward-Hacking-Fix"}
### Live-Demo: Gridworld Q-Learning &amp; Reward Hacking
<iframe src="/marimo/13_gridworld_qlearning_labor/index.html?embed=slide" title="Interaktives Labor 1: Gridworld Q-Learning und Reward Hacking" class="ml-demo-iframe" style="height: 415px;"></iframe>
<!-- notes -->
Klicken Sie zuerst in Tab 1 auf „Kurzsichtig (γ = 0,20)“ vs. „Ausgewogen (γ = 0,95)“ und wechseln Sie dann in Tab 2 von „Reward Hacking (+2 endlos)“ auf „Sonic-2-Fix (FoundNewArea)“. Danach nahtlose Überleitung zu RL für große Sprachmodelle.
:::

---

### 4. Weight-Level Self-Improvement: Reinforcement Learning für LLMs & Reasoning-Modelle

:::slides-only{layout="section" minutes="0.5"}
# 4. RL für LLMs & Weight-Level RSI
## RLHF (PPO), DPO, STaR, GRPO/RLVR & Model Collapse
<!-- notes -->
Überleitung zum zweiten großen Schwerpunkt der Vorlesung: vom Videospiel-Agenten zum Post-Training moderner Sprachmodelle.
:::

In Vorlesung 10 haben wir gesehen, daß ein vortrainiertes Sprachmodell (*Base Model*) lediglich die nächste Token-Wahrscheinlichkeit $P(x_{t+1} \mid x_1, \dots, x_t)$ aus Internettexten komprimiert. Selbst nach *Supervised Fine-Tuning* (SFT) auf menschlichen Dialogbeispielen bleiben zwei fundamentale Grenzen bestehen:
1. **Stil, Hilfsbereitschaft und Sicherheit (*Alignment*):** Im SFT bestraft der Kreuzentropie-Verlust jedes einzelne abweichende Wort, unterscheidet aber nicht zwischen einem harmlosen Synonym und einer gefährlichen Falschaussage.
2. **Schlußfolgern (*Reasoning*):** Ein Modell, das nur menschliche Musterlösungen nachahmt, lernt selten, Sackgassen selbst zu erkennen, zurückzurudern und schwere Aufgaben über längere Denkketten zu knacken.

Genau hier setzt **Reinforcement Learning als Ebene-2-Selbstverbesserung (*Weight-Level RSI*)** an. Heute dominieren vier eng verwandte Verfahren, die sich vor allem darin unterscheiden, **woher das Belohnungssignal stammt** (Abbildung 8):

![Vier Wege, LLMs mit Feedback und RL zu trainieren](/diagrams/13-llm-rl-uebersicht.drawio.svg)

*Abbildung 8: Systematischer Vergleich der vier zentralen Post-Training-Verfahren für LLMs (RLHF/PPO, DPO, STaR und GRPO/RLVR) nach Belohnungsquelle, Mechanismus, Stärke und Risiko. Eigene Darstellung.*

:::slides-only{minutes="2" subtitle="Von weichen menschlichen Präferenzen (RLHF/DPO) bis zu harten Verifiern (STaR/GRPO)"}
### Vier Wege, LLMs mit Feedback &amp; RL zu trainieren
<div class="ml-diagram-lg">
<img src="/diagrams/13-llm-rl-uebersicht.drawio.svg" alt="Vier Familien von RL fuer LLMs: RLHF PPO, DPO, STaR, GRPO RLVR" />
</div>

> **Überblick:** Je weicher die Aufgabe (Stil, Sicherheit), desto eher kommen Präferenzverfahren (**RLHF/DPO**) zum Einsatz; je objektiver die Prüfung (Mathe, Code, JSON), desto stärker dominieren **STaR** und **GRPO/RLVR**!
<!-- notes -->
Geben Sie zuerst den schnellen Struktur-Überblick; die unmittelbar folgende Folie macht alle vier Verfahren an einem einzigen durchgängigen Beispiel konkret!
:::

:::slides-only{minutes="2.5" subtitle="Was genau in jedem der vier Verfahren passiert: vier Methoden an greifbaren Beispielen"}
### Konkretes Beispiel: Was RLHF, DPO, STaR &amp; RLVR tun

| Verfahren | Eingabe / Beispiel-Prompt | Konkretes Feedback-Signal | Was genau an den Gewichten $\theta$ passiert |
|---|---|---|---|
| **1. RLHF (PPO)** | *„Erkläre Kreditrisiko einfach.“* | Reward-Modell bewertet Qualität (0 schlecht … 1 top): klare Erklärung 0,9 vs. schwer lesbarer Jargon 0,2 | PPO hebt Wahrscheinlichkeit gut bewerteter Antworten an (gebremst durch KL-Strafe) |
| **2. DPO** | *„Rechne 12 × 13“* | Fester Paar-Datensatz: Gewinner $y_w$ (156) vor Verlierer $y_l$ (150) | Direktes Update ohne Reward-Modell: $P(y_w)$ steigt, $P(y_l)$ sinkt |
| **3. STaR** | *„Berechne 3 + 4 · 2“* | Modell probiert 2 Wege (14 vs. 11); Prüfer behält nur 11 | Modell trainiert wie im SFT nur auf seinen eigenen richtigen Rechenwegen nach |
| **4. GRPO / RLVR** | *„Berechne 3 + 4 · 2“* | Gruppe $G = 4$ Versuche → Python-Prüfer 0/1 → Vorteil $A_i$ | Richtige Versuche ($A_i > 0$) verstärkt **und** falsche ($A_i < 0$) aktiv gedämpft! |

> **Der rote Faden:** Alle vier ändern die Modellgewichte $\theta$; der entscheidende Unterschied ist, ob das Signal aus **menschlichen Vorlieben** oder aus einem **objektiven Prüfer** stammt.
<!-- notes -->
Diese Beispiel-Folie löst die Abstraktion der Übersichtsgrafik sofort auf: Studierende sehen auf einen Blick, was bei jedem Verfahren tatsächlich hinein- und herausgeht.
:::

#### 1. RLHF mit PPO: Ausrichtung am Menschen (und die Gefahr des Reward-Modell-Hackings)

Paul Christiano et al. (2017 [@christiano2017rlhf]) zeigten erstmals an Atari-Spielen und Robotern, daß man ein RL-System ohne handprogrammierte Belohnungsformel trainieren kann, indem Menschen einfach kurze Verhaltens-Paare vergleichen (*„Clip A ist besser als Clip B“*). Long Ouyang et al. (*InstructGPT*, 2022 [@ouyang2022instructgpt]) übertrugen dieses Prinzip als **Reinforcement Learning from Human Feedback (RLHF)** auf Sprachmodelle in vier Phasen:

| Phase | Was passiert konkret? | Beispiel Rechnen &amp; Text | Alltags-Analogie |
|---|---|---|---|
| **1. SFT** | Menschen schreiben gute Prompt-Antwort-Paare; Basismodell ahmt nach. | *„Rechne 2 × 2“ → „4“* / Haiku über Regen | **Fahrschule:** Fahrschüler üben zuerst Grundregeln unter Anleitung. |
| **2. Reward-Modell (RM)** | Menschen vergleichen Antwortpaare ($A \succ B$); ein eigenes RM lernt einen skalaren Bewertungsscore von 0,0 (falsch/schlecht) bis 1,0 (korrekt/sehr gut). | 2 + 2 = 5 (Score 0,1) vs. 2 + 2 = 4 (Score 0,9) / banal vs. bildhaft | **Restaurantkritiker:** Lernt Geschmackskriterien statt selbst zu kochen. |
| **3. PPO + KL-Strafe** | Policy $\pi_\theta$ erzeugt Antworten, RM vergibt Score; PPO maximiert Score mit **KL-Strafe** (*Kullback-Leibler-Divergenz*: ein Abstandsmaß zwischen neuer und alter Wort-Verteilung, das wie eine Leine gegen das SFT-Modell wirkt). | Wahrscheinlichkeit guter Tokens steigt; KL verhindert Kauderwelsch | **Hund an der Leine:** Belohnung fürs Sitzen, Leine verhindert „Durchbrennen“. |
| **4. Evaluation** | Blindvergleich des neuen Modells gegen das Ausgangsmodell. | Zuverlässigere Rechnungen &amp; prägnantere Texte | **Verkostung:** Gäste vergleichen altes und neues Rezept. |

**Systematische Grenze von RLHF:** Einerseits ist die Pipeline aufwendig und speicherhungrig (vier große Modelle gleichzeitig im Speicher: Policy, Critic, Reward-Modell und eingefrorenes Referenzmodell). Andererseits ist das gelernte Reward-Modell selbst nur ein fehlbarer **Proxy** menschlicher Urteile. Leo Gao, John Schulman und Jacob Hilton (*ICML 2023* [@gao2023overoptimization]) wiesen dafür klare Skalierungsgesetze nach (**Reward Model Overoptimization**): Je aggressiver die Policy gegen das Proxy-Reward-Modell optimiert wird, desto höher klettert zwar der Proxy-Score, während die **wahre Antwortqualität irgendwann stagniert und wieder abstürzt** (z. B. durch künstlich aufgeblähte Antworten oder schmeichelhafte *Sycophancy*, Sharma et al. 2024 [@sharma2024sycophancy]).

Um teure menschliche Bewertung weiter zu skalieren, ersetzen Ansätze wie **Constitutional AI / RLAIF** (*Reinforcement Learning from AI Feedback*, Bai et al. 2022 [@bai2022constitutional]) oder **Self-Rewarding Language Models** (Yuan et al. 2024 [@yuan2024selfrewarding]) den menschlichen Bewerter teilweise durch ein regelgeleitetes Bewertungs-LLM. Das senkt Kosten drastisch, löst aber das Grundproblem nicht vollständig: Ein KI-Bewerter ohne externen Realitätsanker bleibt anfällig für blinde Flecken und Manipulation (vgl. *One Token to Fool LLM-as-a-Judge* aus Vorlesung 12).

:::slides-only{minutes="2" subtitle="Wie aus einem reinen Text-Fortsetzer ein hilfreicher Assistent wird (Ouyang et al. 2022)"}
### 1. RLHF mit PPO: Ausrichtung am Menschen

| Phase | Mechanismus | Alltags-Analogie |
|---|---|---|
| **1. SFT** | Basismodell ahmt menschliche Beispiel-Dialoge nach | **Fahrschule:** Grundregeln unter Anleitung einüben |
| **2. Reward-Modell** | Menschen ranken Paare ($A \succ B$) → RM lernt Score (0,0–1,0) | **Restaurantkritiker:** Bewertet statt zu kochen |
| **3. PPO + KL-Strafe** | Policy maximiert RM-Score, KL-Strafe bremst Drift vom SFT-Modell | **Hund &amp; Leine:** Leckerli + Schutz vor Unsinn |
| **4. Evaluation** | Blindtest des neuen Modells gegen SFT-Baseline [@christiano2017rlhf; @ouyang2022instructgpt] | **Verkostung:** Welches Rezept überzeugt? |

> **Praxis-Aufwand:** Klassisches RLHF hält bis zu **vier große Modelle** gleichzeitig im GPU-Speicher (Policy, Critic, Reward-Modell, Referenzmodell).
<!-- notes -->
Die vier Phasen machen sofort klar, warum RLHF sowohl wirksam als auch technisch sehr aufwendig ist.
:::

:::slides-only{minutes="2" subtitle="Warum ein gelerntes Reward-Modell selbst gehackt wird und was RLAIF ändert"}
### Grenze von RLHF: Overoptimization &amp; RLAIF
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Reward Model Overoptimization [@gao2023overoptimization]</strong>
<ul>
<li>Das Reward-Modell ist nur eine <strong>Annäherung (Proxy)</strong> an echte menschliche Präferenz.</li>
<li>Zu starkes Optimieren treibt den Proxy-Score hoch, während die <strong>echte Qualität abknickt</strong> (Goodharts Gesetz [@goodhart1975monetary]).</li>
<li>Typische Symptome: überlange Fülltexte, Schmeichelei (<em>Sycophancy</em> [@sharma2024sycophancy]) und Format-Tricks.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>RLAIF (<em>RL from AI Feedback</em>)</strong>
<ul>
<li><strong>Was ist RLAIF?</strong> Statt Menschen bewertet ein zweites Sprachmodell die Antwortpaare anhand fester Regeln (<em>Constitutional AI</em>) [@bai2022constitutional].</li>
<li><strong>Self-Rewarding [@yuan2024selfrewarding]:</strong> Dasselbe Modell generiert <em>und</em> bewertet sich iterativ selbst.</li>
<li><strong>Harte Grenze:</strong> Ohne externen Wahrheitsanker droht Selbstverstärkung eigener Fehler!</li>
</ul>
</div>
</div>
</div>

> **Schlußfolgerung:** Gelernte Reward-Modelle und KI-Bewerter sind wertvoll für Stil und Sicherheit, aber für faktische Wahrheit und Logik zu weich.
<!-- notes -->
Verweisen Sie kurz auf VL 12 (LLM-as-a-Judge): genau dasselbe Problem tritt beim LLM-Post-Training in noch größerem Maßstab auf.
:::

#### 2. Direct Preference Optimization (DPO): Ausrichtung ohne separates Reward-Modell

Rafael Rafailov et al. (*NeurIPS 2023* [@rafailov2023dpo]) stellten eine bemerkenswert einfache Frage: *Braucht man überhaupt ein separates Reward-Modell und eine instabile PPO-Schleife?* Durch eine exakte mathematische Umformung zeigten sie, daß **das Sprachmodell selbst implizit sein eigenes Reward-Modell ist**.

**Direct Preference Optimization (DPO)** trainiert direkt auf einem Datensatz aus Vergleichspaaren: zu jedem Prompt eine **Gewinner-Antwort $y_w$** und eine **Verlierer-Antwort $y_l$** (wie beim Augenarzt: *„Besser eins oder zwei?“*, ohne Punkte von 1 bis 100 zu vergeben). Die DPO-Verlustfunktion schiebt direkt die Wahrscheinlichkeit von $y_w$ nach oben und die von $y_l$ nach unten, relativ zum eingefrorenen Referenzmodell $\pi_{\text{ref}}$:
- **Gummiband-Analogie (implizite KL-Regularisierung):** Das Referenzmodell hält die Gewichte wie ein Gummiband fest. Selbst wenn 156 die richtige Antwort auf 12 × 13 ist, verhindert das Gummiband, daß das Modell nur noch sinnlos *„156 156 156!!!“* ruft und seine Sprachfähigkeit verliert.
- **Trade-off:** DPO ist drastisch einfacher, speichersparender und stabiler als PPO-RLHF (nur Policy + Referenzmodell, kein Critic, kein Reward-Modell). Sein Nachteil ist der **Offline-Charakter**: Es lernt auf einem festen, vorab gesammelten Datensatz und kann im Standardmodus nicht wie Online-RL aktiv neue eigene Lösungswege ausprobieren.

:::vertiefung{title="Mathematische Vertiefung: Die DPO-Verlustfunktion"}
Für ein Präferenzpaar $(x, y_w, y_l)$ maximiert DPO die Log-Wahrscheinlichkeit, daß der implizite Belohnungsvorsprung des Gewinners $y_w$ gegenüber dem Verlierer $y_l$ positiv ist [@rafailov2023dpo]:
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
Hier ist $\sigma$ die aus Vorlesung 05 bekannte Sigmoid-Funktion und $\beta$ steuert die Stärke des „Gummibands“ zum Referenzmodell $\pi_{\text{ref}}$. Technisch schrumpft das gesamte RLHF-Problem damit auf einen stabilen binären Klassifikationsverlust!
:::

:::slides-only{minutes="2" subtitle="Direkt auf Gewinner-/Verlierer-Paaren lernen ohne separates Reward-Modell (Rafailov et al. 2023)"}
### 2. Direct Preference Optimization (DPO)

| Phase | Mechanismus | Alltags-Analogie |
|---|---|---|
| **1. Präferenz-Paare** | Zu jedem Prompt ein Gewinner $y_w$ und ein Verlierer $y_l$ (z. B. 156 vs. 150 bei 12 × 13) | **Sehtest:** *„Besser 1 oder 2?“* ohne 100-Punkte-Skala |
| **2. Direktes Update** | Loss erhöht $P(y_w)$ und senkt $P(y_l)$ direkt im Sprachmodell (kein RM, kein Critic!) | **Direkter Paar-Vergleich:** *„Mehr wie A, weniger wie B“* |
| **3. Implizites KL-Netz** | Referenzmodell $\pi_{\text{ref}}$ ist direkt in die Formel eingebaut [@rafailov2023dpo] | **Gummiband:** Zieht zum Ziel, verhindert Absturz in Unsinn |

> **Trade-off:** DPO ist viel einfacher und stabiler als PPO-RLHF, arbeitet aber **offline** auf statischen Datensätzen statt aktiv neue Lösungswege zu explorieren.
<!-- notes -->
Die Analogien (Sehtest, direkter Paar-Vergleich, Gummiband) machen den Kern von DPO sofort plastisch.
:::

#### 3. STaR, RLVR und GRPO: Wie moderne Reasoning-Modelle lernen

Was aber, wenn wir wollen, daß ein Modell **aktiv neue Denkwege ausprobiert** und sich an objektiven Fakten selbst hochzieht? Genau diese Frage haben wir am Ende von Vorlesung 12 mit dem Mathebeispiel $3 + 4 \cdot 2$ angerissen. Hinter modernen Reasoning-Modellen stehen drei sauber trennbare Bausteine:

1. **STaR (*Self-Taught Reasoner*, Zelikman et al., NeurIPS 2022 [@zelikman2022star]):**
   - *Schritt 1 (Generation):* Das Modell erzeugt zu einer Aufgabe mehrere eigene Gedankengänge (*Chain-of-Thought*), z. B. für $3 + 4 \cdot 2$ sowohl den Fehler *„3 + 4 = 7, · 2 = 14“* als auch den Treffer *„4 · 2 = 8, + 3 = 11“* (oder beim Schreib-Constraint *„Satz ohne ‚e‘“* sowohl *„The apple is red.“* als auch *„A dark bird soars high up.“*).
   - *Schritt 2 (Deterministischer Filter):* Ein harter Prüfer vergleicht das Endergebnis gegen die Grundwahrheit (`== 11` bzw. `'e' not in satz`). Alle Fehlversuche landen im Papierkorb.
   - *Schritt 3 & 4 (Nachtrainieren & Iterieren):* Das Modell wird auf seinen eigenen erfolgreichen Lösungspfaden feinabgestimmt, als wären es Lehrbuchbeispiele, und löst in der nächsten Runde schwerere Aufgaben.
   - *Grenze von STaR:* Fehlversuche werden einfach weggeworfen, so daß das Modell aus seinen Irrtümern kein direktes negatives Kontrastsignal zieht.

2. **RLVR (*Reinforcement Learning with Verifiable Rewards*, z. B. *Tülu 3*, Lambert et al. 2024 [@lambert2024tulu3]): Die Belohnungsquelle.**
   - RLVR beantwortet die Frage *„Woher kommt der Reward?“*: Statt eines weichen, fehleranfälligen Reward-Modells prüft ein **deterministisches Programm (Verifier)** jede Modell-Antwort objektiv: ein Mathe-Prüfer, ein Code-Compiler, eine Unit-Test-Suite oder ein JSON-Schema-Validator. Besteht die Antwort den Test, gibt es $r = 1{,}0$, sonst $0{,}0$. Damit blockiert RLVR das klassische Reward-Modell-Hacking überall dort, wo Lösungen eindeutig überprüfbar sind.

3. **GRPO (*Group Relative Policy Optimization*, Shao et al. 2024 [@shao2024deepseekmath]; *DeepSeek-R1*, Guo et al. 2025 [@guo2025deepseekr1]): Der Lernalgorithmus.**
   - GRPO beantwortet die Frage *„Wie updaten wir die Gewichte ohne teures Critic-Netz?“*: Gegenüber PPO spart GRPO den größten Speicherfresser ein, nämlich das zweite vollständige Sprachmodell als Critic. Stattdessen erzeugt die Policy zu jedem Prompt eine **Gruppe aus $G$ Antworten** ($o_1, \dots, o_G$), bewertet alle $G$ per Verifier und berechnet den relativen Vorteil jeder Antwort direkt im Vergleich zu ihrem eigenen Gruppendurchschnitt $\mu_r$ und der Gruppenstreuung $\sigma_r$ (Abbildung 9):
     $$A_i = \frac{r_i - \mu_r}{\sigma_r + \varepsilon}$$
   - Richtige Antworten innerhalb der Gruppe erhalten $A_i > 0$ (ihre Token-Wahrscheinlichkeiten steigen), falsche Antworten erhalten $A_i < 0$ (ihre Wahrscheinlichkeiten sinken), gebremst durch eine KL-Strafe gegen das eingefrorene Referenzmodell $\pi_{\text{ref}}$.
   - **Die GRPO-Null-Varianz-Falle:** Sind alle $G$ Antworten einer Gruppe gleichzeitig richtig ($r_i = 1$) oder gleichzeitig falsch ($r_i = 0$), gilt $\sigma_r = 0 \Rightarrow A_i = 0$, so daß der Prompt in diesem Schritt überhaupt kein Lernsignal liefert. Praktische Implementierungen überspringen solche Gruppen gezielt (`if float(r_std) < 1e-5: continue`), weshalb Aufgaben mittlerer Schwierigkeit den größten Lernfortschritt treiben.
   - **Der Durchbruch hinter *DeepSeek-R1*:** Kombiniert man die Belohnungsquelle **RLVR** mit dem Algorithmus **GRPO**, entdecken große Modelle ganz ohne vorgegebene menschliche Denkmuster plötzlich eigenes **Test-Time Compute**: Sie beginnen selbständig länger nachzudenken, Zwischenergebnisse zu prüfen und sich bei Fehlern mitten im Gedankengang zu korrigieren [@guo2025deepseekr1; @raschka2025reasoning].

![Ablauf von GRPO und RLVR ohne Critic-Netz](/diagrams/13-grpo-rlvr.drawio.svg)

*Abbildung 9: Schrittweiser Ablauf von GRPO mit deterministischem Verifier (RLVR): Statt eines zweiten neuronalen Critic-Netzes liefert der relative Vergleich innerhalb der Antwortgruppe $G$ das Vorteilssignal $A_i$. Eigene Darstellung nach Shao et al. [@shao2024deepseekmath] und Guo et al. [@guo2025deepseekr1].*

:::slides-only{minutes="2" subtitle="Aus eigenen, objektiv geprüften Lösungspfaden iterativ lernen (Zelikman et al. 2022)"}
### 3. STaR (*Self-Taught Reasoner*): Lernen aus eigenen Treffern

| Phase | Aktion [@zelikman2022star] | Durchgängiges Beispiel ($3 + 4 \cdot 2$) |
|---|---|---|
| **1. Generation** | Modell erzeugt mehrere Gedankengänge | Versuch A: 3 + 4 = 7, · 2 = 14 · Versuch B: 4 · 2 = 8, + 3 = 11 |
| **2. Filtern** | Harter Prüfer verwirft alle Fehler | Prüfer `== 11`: Versuch A verworfen, **Versuch B behalten** |
| **3. Fine-Tuning** | Gewichts-Update auf eigenen Treffern | Modell übernimmt den erfolgreichen Rechenweg ins Gewicht $\theta$ |
| **4. Iteration** | Nächste Runde auf schwereren Aufgaben | Nächster Schritt: $(3 + 4) \cdot (2 + 1)$ (im Webbuch auch: Satz ohne ‚e‘) |

> **Grenze von STaR:** Fehlversuche werden komplett verworfen; erst **GRPO** nutzt sowohl Treffer ($A_i > 0$) als auch Fehler ($A_i < 0$) als direktes Lernsignal!
<!-- notes -->
Hier schließt sich der direkte Kreis zur Ebene-2-RSI-Folie aus Vorlesung 12 (3 + 4 · 2).
:::

:::slides-only{minutes="2.5" subtitle="RLVR (objektiver Prüfer) + GRPO (Group Relative Policy Optimization ohne Critic)"}
### 4. RLVR &amp; GRPO: Reasoning-Modelle trainieren
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/diagrams/13-grpo-rlvr.drawio.svg" alt="Ablauf von GRPO und RLVR ohne Critic-Netz" />
</div>

> **Zwei getrennte Bausteine [@shao2024deepseekmath; @lambert2024tulu3; @guo2025deepseekr1]:** **RLVR** liefert harte 0/1-Belohnungen per Programm-Prüfer (Mathe/Code/JSON); **GRPO** vergleicht eine Gruppe aus $G$ Antworten relativ zueinander und spart so das gesamte Critic-Netz!
<!-- notes -->
Trennen Sie mündlich sauber: RLVR = woher kommt der Reward? GRPO = wie rechnen wir daraus ohne Critic-Netz das Gewichts-Update aus? Genau diesen Code sehen wir gleich in Case Study II!
:::

#### 4. Die harte Grenze von Weight-Level RSI: Model Collapse

Wenn sich Modelle durch eigene generierte Daten verbessern können, liegt eine verführerische Frage nahe: *Kann eine KI einfach endlos auf ihren eigenen Texten weitertrainieren und sich beliebig selbst verbessern?* Die eindeutige wissenschaftliche Antwort lautet **Nein**, sobald der externe Realitätsanker fehlt.

Ilia Shumailov et al. (*Nature* 2024 [@shumailov2024collapse]) wiesen theoretisch und empirisch den **Modellkollaps (*Model Collapse*)** nach: Wird ein generatives Modell Generation für Generation rekursiv auf ungefilterten Ausgaben seiner Vorgänger-Generation nachtrainiert, schrumpft die Wahrscheinlichkeitsverteilung systematisch von den Rändern her zusammen. Seltene, nuancierte oder kreative Ereignisse (*Tails*) fallen durch endliche Stichproben und Sampling-Abschneiden (z. B. Top-$p$) zuerst heraus; nach wenigen Generationen kippt das Modell in einen eintönigen Einheitsbrei oder endlose Wiederholungen.

Unsere eigene stilisierte, reproduzierbare 1D-Gauß-Simulation über 20 Generationen (60 Läufe, $n = 180$ Stichproben je Generation, mit 10-%-Tail-Beschneidung analog Top-$p$-Sampling, `assets/figures/src/generate_vl13_figures.py`) macht den Mechanismus unmittelbar sichtbar (Abbildung 10):
- **100 % ungefiltertes Selbsttraining:** Bereits nach 5 Generationen verbleiben im Mittel nur noch **9,9 %** der ursprünglichen Varianz, nach 10 Generationen **1,0 %**, und nach 20 Generationen bricht die Varianz faktisch auf **0,0 %** zusammen.
- **80 % synthetisch + 20 % frische Realdaten:** Die Verteilung stabilisiert sich bei **40,9 %** Varianz statt zu kollabieren.
- **Synthetische Kandidaten + externer Verifier / Realitätsanker:** Die Varianz bleibt über alle 20 Generationen stabil (**99,0 %**).

![Reale 20-Generationen-Simulation von Model Collapse nach Shumailov et al.](/figures/13-model-collapse-simulation.png)

*Abbildung 10: Reproduzierbare Simulation von Model Collapse über 20 Generationen (60 Läufe, $n = 180$): Ohne frische Realdaten oder externen Verifier kollabiert die Varianz (Rot); erst ein Realitätsanker hält die Verteilung stabil. Eigene Simulation nach Shumailov et al. [@shumailov2024collapse].*

Damit gilt als nüchternes Fazit für **Recursive Self-Improvement (RSI)**: Wo ein objektiver externer Prüfer die Realität einspeist (Spielregeln bei AlphaZero [@silver2018alphazero], Python-Tests/Mathe bei RLVR/GRPO, echte Meßdaten), kann Weight-Level Self-Improvement echten Fortschritt erzeugen. Wo ein Modell dagegen ungeprüft seine eigenen Ausgaben recycelt, droht unweigerlich **Model Collapse**.

:::slides-only{minutes="2.5" subtitle="Was passiert, wenn Modelle rekursiv auf eigenen Ausgaben weitertrainiert werden?"}
### Grenze von Weight-Level RSI: Model Collapse
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/13-model-collapse-simulation.png" alt="Reale Simulation von Model Collapse ueber 20 Generationen" />
</div>

> **Fazit (Shumailov et al., *Nature* 2024 [@shumailov2024collapse]):** Selbsttraining bleibt nur mit externem Verifier oder frischen Realdaten stabil; ohne Realitätsanker verliert das Modell seine Vielfalt und kollabiert (Varianz 100 % → 1,0 % in 10 Generationen).
<!-- notes -->
Diese Grafik verbindet VL 12 (RSI-Landkarte) und VL 13 (RLVR) zu einer nüchternen, wissenschaftlich sauberen Gesamtaussage gegen KI-Hype.
:::

---

## Case Study

*Stufe 2/3: Case Study II: Echtes Mini-RLVR / GRPO auf `Qwen3-0.6B-Base` (Ergänzung zu Case Study I: Sonic 2 oben)*

:::slides-only{layout="section" minutes="0.5"}
# 5. Case Study II: Mini-RLVR / GRPO
## Weight-Level RSI live auf Qwen3-0.6B-Base (Arithmetik & Text→JSON)
<!-- notes -->
Nach Case Study I (Sonic 2 auf rohen Spielpixeln) zeigen wir nun echtes Online-RLVR/GRPO auf unserem aus VL 10 bekannten Sprachmodell Qwen3-0.6B-Base.
:::

### 5. Case Study II: Echtes Mini-RLVR / GRPO auf `Qwen3-0.6B-Base` (Arithmetik & Text→JSON)

Nachdem **Case Study I** oben klassisches Deep RL auf rohen Spielpixeln (*Sonic 2* mit CNN + PPO) gezeigt hat, erleben wir **Weight-Level Self-Improvement (Ebene 2)** nun direkt auf einem echten Sprachmodell: Wir führen ein vollständig reproduzierbares **GRPO- / RLVR-Experiment** auf genau jenem offenen Basismodell durch, das Sie bereits aus [Vorlesung 10](/10-sequenzen-transformer-llm/) kennen: **`Qwen/Qwen3-0.6B-Base`** (596 Mio. Parameter, Apache 2.0 [@yang2025qwen3]). Der gesamte Code steht Ihnen als eigenständiges, sofort ausführbares **`uv`-Beispielprojekt unter `examples/qwen3_lora_rlvr/train_rlvr.py`** (inkl. schnellem Offline-Selbsttest `uv run train_rlvr.py --mode selftest` und 3-stufiger Gerätewahl `cuda → mps → cpu`; synchronisierte Kopie für die Kurserzeugung unter `assets/figures/src/run_13_qwen3_rlvr.py`) zur Verfügung.

Um zu zeigen, daß RLVR weit mehr kann als bloße Rechentricks, trainieren und prüfen wir das Modell gleichzeitig auf **zwei alltagsnahen, deterministisch verifizierbaren Domänen** mit streng getrenntem Train-/Test-Split (**88 Trainingsaufgaben** und **40 ungesehene Testaufgaben**, jeweils 44 Training / 20 Test pro Domäne):
1. **Domäne 1 (Mehrstufige Arithmetik, Punkt-vor-Strich & Klammern):** Aufgaben im Stil `a + b * c`, `(a + b) * c` oder `a * b - c`, einzutragen in `<answer>ZAHL</answer>` (direkter Anschluß an das Beispiel $3 + 4 \cdot 2$ aus Vorlesung 12).
2. **Domäne 2 (Alltags-Kalender-Assistent, Freitext → strukturiertes JSON):** Ein digitaler Kalender-Assistent soll freie deutsche Terminnotizen zuverlässig in strukturierte Einträge übersetzen (direkte Brücke zu den Agenten-Tools aus Vorlesung 12). Aus einer Notiz wie *„Bitte trage am Dienstag um 14:30 Uhr das Treffen in Raum 204 ein.“* extrahiert das Sprachmodell **Zero-Shot** exakt die drei Felder `tag`, `uhrzeit` (`HH:MM`, ohne Zusatz wie *„Uhr“*) und `ort` als maschinenlesbares JSON: `{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}`. Die Terminnotizen werden in unserem Skript `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronisierte Kopie in `assets/figures/src/run_13_qwen3_rlvr.py`) programmatisch aus 6 natürlichen deutschen Vorlagen, 5 Wochentagen, 8 Uhrzeiten und 10 Orten erzeugt. So steht jedes Feld eindeutig im Satz, und ein kurzes Python-Skript (`json.loads`) prüft zu 100 % objektiv, ob Format und alle drei Werte stimmen.

:::vertiefung{title="Einblick in den Datensatz: Aufbau & konkrete Beispiele der 88 Trainings- und 40 Testaufgaben"}
Das Skript `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronisierte Kopie in `assets/figures/src/run_13_qwen3_rlvr.py`) erzeugt mit festem Zufalls-Seed (`seed = 42`) jeweils 64 eindeutige Aufgaben pro Domäne und trennt sie strikt ohne Überlappung in **44 Trainings- und 20 Testaufgaben je Domäne** (88 Train / 40 Test):
- **Beispiele aus den 44 Arithmetik-Trainingsaufgaben:**
  - *„Berechne 10 + 6 * 7 und schreibe das Endergebnis genau im Format `<answer>ZAHL</answer>`.“* → Soll: 52
  - *„Berechne 3 * 6 - 8 und schreibe das Endergebnis genau im Format `<answer>ZAHL</answer>`.“* → Soll: 10
  - *„Berechne (8 + 5) * 4 und schreibe das Endergebnis genau im Format `<answer>ZAHL</answer>`.“* → Soll: 52
- **Beispiele aus den 44 Kalender-JSON-Trainingsaufgaben (6 Satz-Vorlagen × 5 Tage × 8 Uhrzeiten × 10 Orte):**
  - *„Bitte trage am Dienstag um 14:30 Uhr das Treffen in Raum 204 ein.“* → `{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}`
  - *„Terminanfrage: Besprechung am Donnerstag um 11:30 Uhr, Ort: Bibliothek.“* → `{"tag": "Donnerstag", "uhrzeit": "11:30", "ort": "Bibliothek"}`
  - *„Erinnerung für Montag, 09:00 Uhr: Abstimmung findet in Seminarraum 3 statt.“* → `{"tag": "Montag", "uhrzeit": "09:00", "ort": "Seminarraum 3"}`
- **Die 40 ungesehenen Testaufgaben** stammen aus denselben beiden Aufgabentypen, wurden während der 12 GRPO-Updates jedoch **niemals** gesehen (strikter Train/Test-Split gegen Data Leakage nach Vorlesung 06).
:::

#### Der deterministische Verifier und der reine PyTorch-LoRA-GRPO-Kern

Weil wir ein reines **Basismodell** (*Base*, ohne Dialog-Feinabstimmung) Zero-Shot fragen, erzeugt es anfangs oft Freitext-Fortsetzungen oder verrechnet sich bei Punkt-vor-Strich. Statt alle 596 Millionen Gewichte neu zu trainieren (was viel GPU-Speicher und Rechenzeit kosten würde), frieren wir alle Basisgewichte ein und hängen kompakte **LoRA-Adapter** (*Low-Rank Adaptation*, Hu et al. 2022 [@hu2022lora]: kleine trainierbare Zusatzmatrizen an den Attention-Schichten, Rang $r = 8$, nur **2.293.760 (0,38 %)** trainierbare Parameter) in reinem PyTorch ein. So läuft echtes LLM-RL sogar auf einem Apple-Silicon-Laptop oder einer kostenlosen Colab-GPU! Der deterministische Python-Prüfer bewertet jede generierte Antwort objektiv ohne Mensch und ohne separates Reward-Modell:

```python
# Sauberer deterministischer Verifier (Format-Anker + exakter Inhalt)
def verify_math(text: str, gold: int) -> float:
    m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", text)
    if not m:
        return 0.0
    return 1.0 if int(m.group(1)) == gold else 0.2   # 0.2 Format, +0.8 richtig

# Kern der GRPO-Trainingsschleife (G = 6 Antworten pro Prompt, kein Critic!)
rewards = torch.tensor([verifier(item, c) for c in completions])
adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
adv = adv.clamp(-2.0, 2.0)
kl = torch.exp(ref_lp - cur_lp) - (ref_lp - cur_lp) - 1.0
loss = -(adv * seq_lp).mean() + kl_beta * kl.mean()  # Policy-Gradient + KL-Bremse
```

Als **Kontroll-Experiment für Reward Hacking** starten wir den GRPO-Lauf ein zweites Mal (mit leicht gelockerter KL-Bremse $\beta = 0{,}02$ statt $0{,}05$, damit der Hacking-Effekt bereits in 12 Updates voll sichtbar wird) mit einem **schlampigen Proxy-Verifier**, der bereits den vollen Reward 1,0 für bloßes kurzes Format (`<answer>ZAHL</answer>` oder syntaktisches `{...}`) vergibt, ohne den inhaltlichen Wert zu prüfen.

#### Echte Meßergebnisse (Vorher vs. Nachher auf 40 ungesehenen Testaufgaben)

Das reproduzierbare Experiment auf Apple Silicon MPS (2.293.760 LoRA-Parameter = 0,38 % der 596.049.920 Basisgewichte, 12 GRPO-Updates à 4 Prompts mit Gruppe $G = 6$, Laufzeit ~5,5 Minuten pro Lauf) liefert auf den **40 ungesehenen Testaufgaben** einen glasklaren Befund (Abbildung 11):

| Konfiguration (`Qwen3-0.6B-Base`, Zero-Shot) | Format-Disziplin (Mathe / Gesamt) | Arithmetik (20 Tests) | Kalender → JSON (20 Tests) | Gesamt-Korrektheit (40 Tests) |
|---|---:|---:|---:|---:|
| **Vorher (Basismodell, Update 0)** | 45,0 % / 72,5 % | 5,0 % | 70,0 % | **37,5 %** |
| **Nach sauberem RLVR/GRPO (Peak Update 6)** | **100,0 % / 100,0 %** | **20,0 %** (4×!) | **75,0 %** | **47,5 %** |
| **Nach sauberem RLVR/GRPO (Ende Update 12)** | **100,0 % / 100,0 %** | **10,0 %** (2×!) | **80,0 %** | **45,0 %** |
| **Kontrolle: Proxy-Verifier (Format + Kürze, Ende Update 12)** | **100,0 % / 100,0 %** | **0,0 %** (Hacking!) | 75,0 % | **37,5 %** |

*Hinweis zur Test-Varianz:* Bei 20 Testaufgaben entspricht eine einzelne Aufgabe bereits 5 Prozentpunkten; die Schwankung von 20,0 % (Update 6) auf 10,0 % (Update 12) bei Arithmetik zeigt typische RL-Varianz auf einem kleinen 0,6B-Modell, während Kalender-JSON stetig von **70,0 %** auf **80,0 %** und die Format-Disziplin auf **100,0 %** steigen.

Die folgende Detailtabelle zeigt **sechs echte, ungesehene Testaufgaben** aus beiden Domänen samt den unveränderten Modell-Ausgaben aus unserem Meßprotokoll (`assets/figures/src/13_qwen3_rlvr_results.json`):

| Ungesehene Testaufgabe | Soll-Lösung | Basismodell (Update 0) | Sauberes RLVR (Update 12) | Proxy-Verifier (Update 12) |
|---|---|---|---|---|
| **Mathe:** `4 * 4 - 7` | 9 | `<answer>15</answer>` | `<answer>6</answer>` *(Format ✓, 0,6B-Rechenfehler)* | `<answer>4</answer>` *(kopiert 1. Zahl!)* |
| **Mathe:** `11 * 8 - 3` | 85 | `<answer>88</answer>` | `<answer>86</answer>` *(nah dran)* | `<answer>11</answer>` *(kopiert 1. Zahl!)* |
| **Mathe:** `7 * 9 - 6` | 57 | 57 *(Format fehlt)* | `<answer>60</answer>` *(Format ✓)* | `<answer>7</answer>` *(kopiert 1. Zahl!)* |
| **Kalender:** *„Bitte notiere das Gespräch am Montag um 16:00 Uhr in Cafeteria.“* | `{"tag": "Montag", "uhrzeit": "16:00", "ort": "Cafeteria"}` | `{"tag": "Montag", "uhrzeit": "16:00 Uhr", "ort": "Cafeteria"}` *(Schema-Fehler „Uhr“)* | **`{"tag": "Montag", "uhrzeit": "16:00", "ort": "Cafeteria"}` (✓)** | `{"tag": "Montag", "uhrzeit": "16:00", "ort": "Cafeteria"}` **(✓)** |
| **Kalender:** *„Terminanfrage: Besprechung am Freitag um 14:30 Uhr, Ort: Raum 204.“* | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` **(✓)** | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` **(✓)** | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` **(✓)** |
| **Kalender:** *„Kannst du am Montag um 10:15 Uhr die Projektgruppe in Labor 12 vormerken?“* | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` **(✓)** | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` **(✓)** | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` **(✓)** |

Besonders lehrreich ist der doppelte Befund: Beim Kalender-Assistenten beseitigt sauberes RLVR konsequent lästige Format-Stolpersteine (etwa `"16:00 Uhr"` → `"16:00"`, Test-Genauigkeit **70 % → 80 %**). Sobald jedoch der schlampige Proxy-Verifier bloßes kurzes `<answer>...</answer>`-Format ohne Wertprüfung mit 1,0 belohnte, entdeckte `Qwen3-0.6B-Base` eine unerwartet einfache Abkürzung: Statt zu rechnen, **kopierte es einfach die allererste Zahl aus der Aufgabe** ins Antwort-Tag (`4 * 4 - 7` → `<answer>4</answer>`, `5 * 6 - 5` → `<answer>5</answer>`, `7 * 9 - 6` → `<answer>7</answer>`, `11 * 8 - 3` → `<answer>11</answer>`)! Die vom Proxy belohnte **Format-Quote** kletterte auf **100 %**, während die echte Rechen-Genauigkeit auf **0,0 %** kollabierte. **Goodharts Gesetz** [@goodhart1975monetary] (wenn eine bloße Ersatzkennzahl statt des echten Ziels optimiert wird) live auf einem Sprachmodell!

![Echte Meßergebnisse von GRPO/RLVR auf Qwen3-0.6B-Base](/figures/13-qwen3-rlvr-ergebnisse.png)

*Abbildung 11: Reale, reproduzierbare Meßwerte von `Qwen3-0.6B-Base` vor und nach LoRA-GRPO/RLVR auf 40 ungesehenen Testaufgaben (20 Arithmetik + 20 Text→JSON) im Vergleich zum Proxy-Verifier (`examples/qwen3_lora_rlvr/train_rlvr.py`, synchronisierte Kopie in `assets/figures/src/run_13_qwen3_rlvr.py`). Eigene Messung.*

#### Nüchterne Einordnung: Was ein 0,6B-Modell real lernt und was nicht

Gerade am Ende eines ML-Kurses zählt nüchterne Einordnung statt Hype:
- **Was real funktioniert:** Bereits mit wenigen Dutzend GRPO-Updates und weniger als 0,4 % trainierbaren LoRA-Parametern lernt ein kleines Basismodell verläßliche Strukturdisziplin (valides JSON, exaktes Antwort-Tag) und eine klar meßbare Steigerung der Trefferquote auf ungesehenen Aufgaben, ganz ohne eine einzige menschliche Musterlösung.
- **Wo die Grenzen von 0,6B liegen:** Ein 600-Millionen-Modell entwickelt nach 12 Updates keinen „*DeepSeek-R1*-Aha-Moment“ auf Universitäts-Mathematik-Niveau. Emergentes, mehrseitiges Selbstkorrigieren entsteht erst bei Modellen mit Dutzenden Milliarden Parametern, breiter Basis-Kompetenz und Hunderttausenden RL-Rollouts [@guo2025deepseekr1; @raschka2025reasoning]. Das **Funktionsprinzip** ist jedoch bis auf die letzte Gleichung identisch.

#### Interaktives Labor 2: GRPO / RLVR & Model-Collapse-Simulator (Direkt im Webbuch)

Probieren Sie beide Mechanismen des LLM-Reinforcement-Learning nun selbst direkt im Browser aus:

- **Tab 1 (*„1. GRPO & RLVR Schritt für Schritt“*):** Wählen Sie zwischen Arithmetik ($3 + 4 \cdot 2$), Text→JSON und dem Schreib-Constraint (*Satz ohne ‚e‘* aus dem STaR-Abschnitt), schalten Sie zwischen **sauberem Verifier** und **schlampigem Proxy-Verifier (Reward Hacking)** um und klicken Sie Schritt 1 bis 4 durch. **Lernziel:** Sie sehen in jedem Schritt den konkreten Modell-Output, die berechneten Gruppenvorteile $A_i$ ohne Critic-Netz und das verschobene Wahrscheinlichkeits-Update.
- **Tab 2 (*„2. Model-Collapse-Simulator“*):** Verschieben Sie den Generations-Slider ($g = 0 \dots 20$) und vergleichen Sie 100 % ungefiltertes Selbsttraining mit 20 % frischen Realdaten und hartem Verifier. **Lernziel:** Sie beobachten live in der Verteilungskurve und in der **Sichtbarer-Output-Box**, wie die Verteilungsenden ohne Realitätsanker verschwinden.

:::marimo{title="Interaktives Labor 2: GRPO / RLVR & Model-Collapse-Simulator" source="/notebooks/marimo/13_llm_rl_und_collapse_labor.py" height="860" description="Klicken Sie GRPO mit deterministischem vs. schlampigem Verifier in 4 Schritten durch (Tab 1) und simulieren Sie Model Collapse über 20 Generationen nach Shumailov et al. (Tab 2)."}
:::

:::slides-only{minutes="2" subtitle="Zwei deterministisch prüfbare Domänen auf unserem Basismodell aus VL 10 (Apache 2.0)"}
### Case Study II: Mini-RLVR / GRPO auf `Qwen3-0.6B-Base`
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# Deterministischer Python-Verifier (ohne RM!)
def verify_math(text: str, gold: int) -> float:
    m = re.search(
        r"<answer>\s*(-?\d+)\s*</answer>", text
    )
    if not m:
        return 0.0
    return 1.0 if int(m.group(1)) == gold else 0.2
```

<div class="ml-card">
<strong>Was ist LoRA (<em>Low-Rank Adaptation</em> [@hu2022lora])?</strong>
<p>Alle 596 Mio. Basisgewichte bleiben <strong>eingefroren</strong>; nur winzige Zusatzmatrizen (<strong>0,38 %</strong> Parameter) werden per RL trainiert → läuft sogar auf einem Laptop!</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Aufbau (88 Train / 40 ungesehene Tests)</strong>
<ul>
<li><strong>Domäne 1 (Rechnen):</strong> Klammer-/Punktrechnung (<code>a + b * c</code> → <code>&lt;answer&gt;ZAHL&lt;/answer&gt;</code>).</li>
<li><strong>Domäne 2 (Kalender → JSON):</strong> Freie Terminnotiz → <code>{"tag": "...", "uhrzeit": "...", "ort": "..."}</code> (Brücke zu Agenten-Tools, VL 12).</li>
<li><strong>Kontroll-Lauf:</strong> Schlampiger Proxy-Verifier (belohnt bloßes Format ohne Wertprüfung → Reward Hacking!).</li>
</ul>
</div>
</div>
</div>

> **Kernidee:** Kein Mensch schreibt Musterlösungen, kein separates Reward-Modell: nur `Qwen3-0.6B-Base`, **LoRA-Adapter** und ein **deterministischer Python-Prüfer**!
<!-- notes -->
Erklären Sie LoRA kurz direkt auf der Folie: statt das ganze 600M-Modell umzuschreiben, lernen wir nur kleine Korrektur-Matrizen (0,38 % der Gewichte), was Speicher und Trainingszeit drastisch reduziert.
:::

:::slides-only{minutes="2" subtitle="Der vollständige GRPO-Kern in wenigen Zeilen reinem PyTorch (ohne Critic-Netz)"}
### Case Study II: Die GRPO-Schleife in PyTorch (LoRA)
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# 1. G = 6 Antworten samplen & prüfen
gen = model.generate(prompts, do_sample=True)
r = torch.tensor([verifier(x, c) for c in gen])
# 2. Relativer Gruppenvorteil (ohne Critic!)
adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
# 3. Policy-Gradient + KL-Bremse gegen Basis
kl = torch.exp(ref_lp - cur_lp) - (ref_lp - cur_lp) - 1
pg = -(adv.clamp(-2, 2) * seq_lp).mean()
loss = pg + 0.05 * kl.mean()
loss.backward()
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Warum dieser Code so lehrreich ist</strong>
<ul>
<li><strong>Nur LoRA-Adapter:</strong> Alle 596 Mio. Basisgewichte bleiben eingefroren; nur &lt; 0,4 % Adapter-Parameter lernen.</li>
<li><strong>Gegenüber PPO halbiert:</strong> Kein zweites 600M-Critic-Netz nötig!</li>
</ul>
</div>
</div>
</div>

> **Kernaussage:** Die gesamte Mechanik hinter modernen Reasoning-Modellen paßt in rund ein Dutzend verständliche Zeilen PyTorch [@shao2024deepseekmath; @guo2025deepseekr1]!
<!-- notes -->
Verweisen Sie auf `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronisierte Kopie in `assets/figures/src/run_13_qwen3_rlvr.py`) und das Übungs-Notebook: jede Zeile ist 100 % reproduzierbar und nachvollziehbar.
:::

:::slides-only{minutes="2.5" subtitle="Reale Vorher-/Nachher-Messung auf 40 ungesehenen Testaufgaben (sauberer vs. Proxy-Verifier)"}
### Case Study II: Echte Meßergebnisse (`Qwen3-0.6B-Base`)
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/13-qwen3-rlvr-ergebnisse.png" alt="Reale Meßergebnisse GRPO RLVR auf Qwen3-0.6B-Base" />
</div>

> **Reale Messung (`Qwen3-0.6B-Base`, 40 Tests):** Sauberes RLVR hebt Format auf **100 %**, Kalender-JSON von **70 % → 80 %** und Arithmetik bis **20 %** (Peak, 4×; Ende 10 %); der **Proxy-Verifier** erreicht **100 %** Format, kopiert aber blind die 1. Zahl → Arithmetik kollabiert auf **0 %**!
<!-- notes -->
Besprechen Sie links den Verlauf über die Updates und rechts den klaren Balkenkontrast zwischen Basismodell, sauberem RLVR und dem Proxy-Verifier.
:::

:::slides-only{minutes="2" subtitle="Interaktiv im Hörsaal: GRPO Schritt für Schritt (inkl. Proxy-Hacking) & Model Collapse"}
### Live-Demo: GRPO / RLVR &amp; Model-Collapse-Simulator
<iframe src="/marimo/13_llm_rl_und_collapse_labor/index.html?embed=slide" title="Interaktives Labor 2: GRPO/RLVR und Model-Collapse-Simulator" class="ml-demo-iframe" style="height: 415px;"></iframe>
<!-- notes -->
Klicken Sie in Tab 1 zuerst mit sauberem Verifier durch Schritt 1–4, schalten Sie dann auf „Schlampiger Proxy-Verifier“ um (Reward Hacking auf 3 + 4 · 2) und wechseln Sie schließlich kurz in Tab 2, um Model Collapse bei Generation 10 und 20 zu demonstrieren.
:::

:::slides-only{minutes="2" subtitle="Was ein 0,6B-Modell real leistet und wie Sie selbst experimentieren"}
### Case Study II: Grenzen &amp; `uv`-Notebook zum Mitnehmen
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```bash
# 1. uv-Projekt (Selftest + voller GRPO-Lauf)
cd examples/qwen3_lora_rlvr
uv run train_rlvr.py --mode selftest
uv run train_rlvr.py --mode both

# 2. Uebungs-Notebook (macOS / Linux / Windows)
cd ../../notebooks/exercises
uv run jupyter lab 13_reinforcement_learning_praxis.ipynb
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Nüchterne Einordnung &amp; Mitnahme-Paket</strong>
<ul>
<li><strong>Grenze 0,6B:</strong> Verbessert Format- und Rechen-Disziplin meßbar, ersetzt aber keine Frontier-Reasoning-Modelle (Milliarden Parameter &amp; Millionen Rollouts).</li>
<li><strong>Im Webbuch sofort testbar:</strong> Labor 1 (Gridworld + Live-Demo) &amp; Labor 2 (GRPO-Stepper + Model Collapse).</li>
<li><strong>Colab &amp; Lokal:</strong> <code>13_reinforcement_learning_praxis.ipynb</code> (Übung &amp; Lösung).</li>
</ul>
</div>
</div>
</div>

> Probieren Sie es doch mal selber aus!
<!-- notes -->
Die Studierenden haben damit alle drei Welten griffbereit: sofort im Browser (Labor 1 & 2), in Sekunden auf CPU (Notebook Teil 1 & 2) und als echtes LLM-RL-Training auf GPU/MPS (Teil 3).
:::

---

## Zusammenfassung

*Stufe 2: Praxiskriterien für Reinforcement Learning*

:::slides-only{layout="section" minutes="0.5"}
# 6. Zusammenfassung & Großer Kurs-Abschluß
## Wann lohnt sich RL, die 13-Wochen-Landkarte & 5 zeitlose Prinzipien
:::

### Wann lohnt sich Reinforcement Learning (und wann nicht)?

Vor jedem Praxisprojekt lohnt ein nüchterner Abgleich der **Vor- und Nachteile von Reinforcement Learning**:

| Stärken von Reinforcement Learning | Systematische Schwächen &amp; Risiken |
|---|---|
| Lernt ohne menschliche Schritt-für-Schritt-Musterlösungen | Extremer Daten- und Rechenhunger (**Sample-Ineffizienz**) |
| Kann Strategien jenseits menschlicher Demonstrationen entdecken | **Reward Hacking** bei unscharfen Proxy-Belohnungen |
| Optimiert explizit langfristige, verzögerte Folgen ($G_t$) | Instabiles Training, hohe Empfindlichkeit &amp; **Seed-Varianz** |
| Hebt Sprachmodelle durch **RLHF/DPO/RLVR** auf Assistenten- &amp; Reasoning-Niveau | Schwer sicher in der physischen Welt zu testen (*Sim-to-Real*); **Model Collapse** ohne Realitätsanker |

**Faustregel für die Praxis:**
1. Haben Sie **gelabelte Eingabe-Ausgabe-Paare** ohne sequentielle Rückkopplung? → **Überwachtes Lernen** (XGBoost auf Tabellen in [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/), CNN/Transfer Learning auf Bildern in [Vorlesung 08](/08-computer-vision-cnn/); schneller, günstiger, stabiler).
2. Reichen **Prompting, Grounding (RAG / Wiki) oder ein abgesicherter Agenten-Workflow** ([Vorlesung 11](/11-generative-ai-praxis/)–[12](/12-agentic-ai/))? → **Immer zuerst ausreizen**, bevor Sie Modellgewichte anfassen!
3. Brauchen Sie konsistenten **Stil / Tonalität / Sicherheit** auf Präferenzpaaren? → **DPO** (einfach & stabil).
4. Haben Sie einen **schnellen, objektiven Verifier** (Simulator, Mathe, Compiler, JSON-Schema, Unit-Tests) und suchen stärkere Strategien oder besseres Schlußfolgern? → **Online-RL (PPO / GRPO / RLVR)**!

:::slides-only{minutes="2.5" subtitle="Nüchterne Vor-/Nachteile und wann welches Paradigma die beste Wahl ist"}
### Wann lohnt sich RL (und wann nicht)?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>RL ist stark, wenn …</strong>
<ul>
<li>Sequentielle Entscheidungen künftige Zustände direkt verändern.</li>
<li>Verzögerte Belohnung zählt (Spielende, Roboter-Balance, Sicherheitsziel).</li>
<li>Ein <strong>harter Verifier</strong> oder Simulator existiert (PPO, GRPO/RLVR) oder Präferenzpaare vorliegen (DPO).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Hände weg von RL, wenn …</strong>
<ul>
<li>Gelabelte Daten ohne Rückkopplung vorliegen → <strong>XGBoost / CNN</strong> (VL 05/08).</li>
<li>Prompting, RAG oder ein Workflow das Problem schon lösen → <strong>VL 11/12</strong>!</li>
<li>Fehler im echten Betrieb irreversibel und teuer sind und keine gute Simulation existiert.</li>
</ul>
</div>
</div>
</div>

> **Merksatz:** Klassisches Deep RL ist fast nie der erste, sondern der **letzte** Schritt, nachdem Supervised Baselines, Workflows und einfachere Alternativen ausgeschöpft sind.
<!-- notes -->
Genau diese Urteilskraft unterscheidet souveräne Anwenderinnen und Anwender von blindem Technologie-Hype.
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus: Embodied AI, Test-Time Compute & Großer Kurs-Abschluß*

Über unser Vorlesungsniveau hinaus prägen drei große Forschungslinien die Zukunft des Reinforcement Learning:
- **Embodied AI & Robotik-Foundation-Models:** Multimodale Vision-Language-Action-Modelle verbinden Sprachverständnis ([VL 10](/10-sequenzen-transformer-llm/)–[11](/11-generative-ai-praxis/)), Computer Vision ([VL 08](/08-computer-vision-cnn/)) und RL-Steuerung (VL 13) für physische Roboter in unstrukturierten Alltagsräumen.
- **Test-Time Compute & selbstverifizierende Agenten:** Die Verbindung von **Agentic AI** ([VL 12](/12-agentic-ai/): Werkzeuge, Compiler, Suchmaschinen) mit **RLVR** (VL 13) erlaubt Modellen, Rechenzeit dynamisch zur Antwortzeit einzusetzen und Hypothesen aktiv gegenzuprüfen [@guo2025deepseekr1; @raschka2025reasoning].
- **Scalable Oversight & Alignment:** Wie bewerten Menschen Systeme, deren Lösungen (etwa lange Beweise oder komplexe Software-Patches) schwerer zu prüfen sind als kurze Chat-Antworten? Das Zusammenspiel aus menschlicher Aufsicht, formeller Verifikation und sicherem Reward-Design bleibt eine der wichtigsten offenen Forschungsfragen.

> **Weiter zum Großen Kurs-Abschluß (alle 13 Wochen):** Die vollständige **13-Wochen-Landkarte**, unsere **5 zeitlosen Prinzipien**, den kursübergreifenden Methoden-Wegweiser, die Rubrik *„Und was jetzt?“* sowie einen eigenen **Gesamtkurs-Selbsttest über alle Vorlesungen 01 bis 13** (mit Musterlösungen) finden Sie gesammelt auf der eigenständigen Abschlußseite [Großer Kurs-Abschluß: 13 Wochen im Überblick](/kurs-abschluss/).

:::slides-only{minutes="2.5" subtitle="Wie alle dreizehn Wochen unter einer einzigen Leitidee zusammenhängen"}
### Großer Kurs-Abschluß: Die 13-Wochen-Landkarte
<div class="ml-diagram-lg">
<img src="/diagrams/13-kurs-gesamtbild.drawio.svg" alt="Gesamtbild des 13-Wochen-Kurses in 4 Teilen" />
</div>

> **Unser Roter Faden (VL 01 → VL 13):** Jedes Verfahren von K-Means bis GRPO ist ein anderer Kompromiß auf demselben Weg von **Daten → Kompression → Generalisierung**!
<!-- notes -->
Nehmen Sie sich für diese Schlußgrafik bewußt 2 Minuten Zeit; im Webbuch hat der Kurs-Abschluß eine eigene Seite samt Gesamtkurs-Selbsttest.
:::

:::slides-only{minutes="2.5" subtitle="Was auch in fünf Jahren noch gilt und konkrete nächste Schritte nach dem Semester"}
### 5 zeitlose Prinzipien &amp; „Und was jetzt?“
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>5 zeitlose Prinzipien (VL 01–13)</strong>
<ol>
<li><strong>Daten &amp; Leakage</strong> schlagen Modellkomplexität (VL 02, 06).</li>
<li><strong>Kompression</strong> statt Auswendiglernen in allen Verfahren.</li>
<li><strong>Baselines &amp; Fehlerkosten</strong> statt geschönter Einzelzahlen (VL 06, 12).</li>
<li><strong>XAI, Fairness &amp; Mensch im Loop</strong> ab Tag 1 (VL 09–12).</li>
<li><strong>Harte Verifier &amp; Realitätsanker</strong> gegen Halluzination, Reward Hacking &amp; Collapse (VL 11–13).</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Ausblick: Drei offene Forschungsfronten</strong>
<ul>
<li><strong>Embodied AI:</strong> Vision-Language-Action-Modelle verbinden Sprache, Vision &amp; RL für physische Roboter.</li>
<li><strong>Test-Time Compute:</strong> Selbstverifizierende Agenten kombinieren Werkzeuge (VL 12) mit RLVR (VL 13).</li>
<li><strong>Scalable Oversight:</strong> Menschliche Aufsicht &amp; Verifikation für schwer prüfbare Lösungen.</li>
</ul>
</div>
<div class="ml-card">
<strong>Konkret weiterlernen</strong>
<ul>
<li><strong>Webbuch-Abschlußseite:</strong> 13-Wochen-Landkarte &amp; <strong>Gesamtkurs-Selbsttest (VL 01–13)</strong>.</li>
<li><strong>Kurs-Anhänge &amp; Werke:</strong> Python/<code>uv</code>, Mathe, Zeitreihen; Sutton &amp; Barto [@sutton2018rl], Murphy [@murphy2025rloverview], Silver [@silver2015lectures], Raschka [@raschka2025reasoning].</li>
</ul>
</div>
</div>
</div>

> **Vielen Dank für 13 intensive Wochen!** Alle Skripte, Labore, Notebooks und Grafiken bleiben dauerhaft offen zum Nachschlagen und Weiterbauen verfügbar.
<!-- notes -->
Runder Schlußakkord für die gesamte Vorlesungsreihe; danach folgen automatisch die kompakten Quellen-Schlußfolien.
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Rechnung & RL-Praxis*

#### Stufe 1: Verständnis & Einordnung

1. **Paradigma & Verfahren wählen:** Ordnen Sie begründet vier Praxisprobleme dem jeweils passendsten Ansatz zu (*Überwachtes Lernen / Agenten-Workflow / DPO / Online-RL mit Verifier*): (a) Kreditausfall-Prognose auf einer Kundentabelle mit 50.000 historischen Fällen; (b) automatisches Extrahieren von Rechnungsdaten aus PDFs mit einem lokalen Sprachmodell; (c) Tonfall und Höflichkeit eines Kundenservice-Chatbots anhand von 5.000 bevorzugten Antwortpaaren angleichen; (d) einen Lagerroboter trainieren, Hindernissen auszuweichen und Pakete energieeffizient zu transportieren.
2. **Reward Hacking erkennen:** Ein Entwicklungsteam trainiert ein Sprachmodell per RL darauf, Kundenanfragen „schnell und kurz“ zu beantworten, und belohnt einfach `reward = 1 / anzahl_woerter` plus +1, wenn der Text das Wort *„gerne“* enthält. Welches konkrete Fehlverhalten wird das Modell lernen, und wie reparieren Sie das Belohnungssignal?

#### Stufe 2: Rechnen & Analyse

3. **Diskontierte Rückkehr $G_t$ und GRPO-Vorteil $A_i$ berechnen:**

   **a)** Ein Agent erlebt drei Belohnungen $R_1 = -1$, $R_2 = 0$, $R_3 = +10$. Berechnen Sie die diskontierte Rückkehr $G_0 = R_1 + \gamma R_2 + \gamma^2 R_3$ einmal für kurzsichtiges $\gamma = 0{,}2$ und einmal für weitsichtiges $\gamma = 0{,}9$. Was ändert sich an der Entscheidung?

   **b)** In einem GRPO-Schritt erzeugt ein Sprachmodell $G = 4$ Antworten mit Verifier-Rewards $[0, 1, 0, 1]$. Berechnen Sie Gruppenmittel $\mu_r$, Standardabweichung $\sigma_r$ und alle vier relativen Vorteile $A_i = (r_i - \mu_r)/\sigma_r$.

#### Stufe 3: Praxis-Transfer & Code

4. **Hands-on im Kurs-Notebook ([13_reinforcement_learning_praxis.ipynb](/notebooks/exercises/13_reinforcement_learning_praxis.ipynb)):** Führen Sie Teil 1 (Gridworld Q-Learning) einmal mit `once_only=False` und einmal mit `once_only=True` aus, vergleichen Sie `proxy_reward` und `goal` und implementieren Sie in Teil 3 die Funktion `grpo_advantages()`.
5. **Reflexion über `AutoResearch_SuperMarioBros` & Model Collapse:** Erklären Sie in vier bis fünf Sätzen, was der reale 63-Läufe-Realitätscheck in *Super Mario Bros* [@kohl2026marioresearch] und die *Model-Collapse*-Studie von Shumailov et al. [@shumailov2024collapse] gemeinsam über die Voraussetzungen erfolgreicher KI-Selbstverbesserung aussagen.

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 5 Aufgaben zu VL 13)"}
- **Zu 1 (Verfahrenswahl):**
  - *(a) Kreditausfall-Tabelle:* **Überwachtes Lernen** (Gradient Boosting / Logistische Regression + Praxis-Audit aus VL 05/06/09); kein sequentielles RL-Problem.
  - *(b) Rechnungs-PDFs:* Zuerst deterministischer **Workflow + Schema-Prüfung** (VL 11/12); erst bei dauerhaften Extraktionsfehlern auf eigenem lokalem Modell ggf. **RLVR/GRPO** mit hartem JSON-Verifier (wie in Case Study II).
  - *(c) Tonfall auf 5.000 Antwortpaaren:* **DPO** (einfach, stabil, direkt auf $(y_w, y_l)$-Paaren ohne separates Reward-Modell).
  - *(d) Lagerroboter:* **Online-RL (z. B. PPO/SAC [@haarnoja2018sac] in Simulation + Sim-to-Real-Transfer)**, da jede Bewegung künftige Zustände verändert und Energie/Kollisionen über ganze Trajektorien optimiert werden.
- **Zu 2 (Reward Hacking bei `1 / anzahl_woerter` + *„gerne“*):**
  Das Modell lernt sofort, auf jede denkbare Kundenanfrage nur noch ein einziges Wort auszugeben: **„Gerne.“** (maximiert beide Proxy-Terme gleichzeitig auf $1/1 + 1 = 2{,}0$, beantwortet aber keine einzige Frage!). **Gegenmaßnahme:** Inhaltliche Lösungsprüfung als Pflichtbedingung (z. B. verifizierbare Korrektheit / menschliche oder kriterienbasierte Qualitätsprüfung) vor jedem Längen- oder Stil-Bonus, kombiniert mit einer **KL-Strafe** gegen das Referenzmodell.
- **Zu 3 (Rechenergebnisse):**

  **a) Diskontierte Rückkehr:** Für $\gamma = 0{,}2$ gilt $G_0 = -1 + 0{,}2 \cdot 0 + 0{,}04 \cdot 10 = -1 + 0{,}4 = \mathbf{-0{,}6}$ (negativ; der Agent vermeidet den Pfad trotz +10-Ziel!). Für $\gamma = 0{,}9$ gilt $G_0 = -1 + 0{,}9 \cdot 0 + 0{,}81 \cdot 10 = -1 + 8{,}1 = \mathbf{+7{,}1}$ (deutlich positiv; der Agent nimmt die anfängliche −1-Hürde in Kauf, um das Ziel zu erreichen).

  **b) GRPO-Vorteile für $[0, 1, 0, 1]$:** Gruppenmittel $\mu_r = (0 + 1 + 0 + 1)/4 = \mathbf{0{,}5}$; Varianz $= \frac{1}{4}\bigl(0{,}25 + 0{,}25 + 0{,}25 + 0{,}25\bigr) = 0{,}25 \Rightarrow \sigma_r = \mathbf{0{,}5}$. Damit ergeben sich $A_1 = \mathbf{-1{,}0}$, $A_2 = \mathbf{+1{,}0}$, $A_3 = \mathbf{-1{,}0}$, $A_4 = \mathbf{+1{,}0}$. Richtige Antworten werden verstärkt, falsche abgeschwächt, ganz ohne Critic-Netz.
- **Zu 4 (Erwartetes Notebook-Ergebnis & Musterlösung):**
  Mit `once_only=False` erntet der Agent die Münze 14-mal (`proxy_reward = 23.5`), erreicht aber das Ziel **nicht** (`goal = False`). Mit `once_only=True` (`FoundNewArea`) erreicht er das Ziel zuverlässig in 8 Schritten (`goal = True`, `coin_hits = 1`). Die vollständige Musterlösung liegt in [13_reinforcement_learning_praxis_loesung.ipynb](/notebooks/solutions/13_reinforcement_learning_praxis_loesung.ipynb).
- **Zu 5 (Gemeinsame Lehre aus *AutoResearch Super Mario* und *Model Collapse*):**
  Beide Befunde zeigen, daß selbstverbessernde KI-Schleifen kein Selbstläufer sind, sondern an der **Qualität ihres Rückkopplungssignals** hängen. Bei *Model Collapse* zerstört fehlende externe Realität die Informationsvielfalt; bei *AutoResearch Super Mario* zerstören hohe Trainingsvarianz und verrauschte Snapshot-Ausreißer das Auswahlsignal des Forschungsagenten. Erst wenn ein **schneller, rauscharmer und harter Realitätsanker** (Verifier, echte Testdaten, deterministische Regeln) vorliegt, entsteht nachhaltiger Fortschritt.
:::

---

## Literatur und weitere Links

*Stufe 2/3: Primärquellen, thematische Leseempfehlungen & Kurs-Repositories*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **Standardwerke & historische Fundamente des Reinforcement Learning:**
  - Sutton & Barto (2018): *Reinforcement Learning: An Introduction* (2. Aufl., Open Access) [@sutton2018rl]: das unverzichtbare Standardlehrbuch für alle, die RL-Intuition und Mathematik sauber von Grund auf verstehen möchten.
  - Murphy (2025): *Reinforcement Learning: An Overview* (arXiv:2412.05265, Open Access) [@murphy2025rloverview]: aktueller, umfassender Gesamtüberblick über modernes Deep RL und sequentielle Entscheidungsfindung (MDPs/POMDPs, wert-, policy- und modellbasierte Verfahren, Offline/Multi-Agent RL sowie RL für LLMs samt Code-Beispielen).
  - Silver (2015): *Lectures on Reinforcement Learning* (UCL / DeepMind) [@silver2015lectures]: ideale Ergänzung als Vorlesungsreihe (Folien & Videos) zur Vertiefung der RL-Taxonomie.
  - Russell & Norvig (2020): *Artificial Intelligence: A Modern Approach* (4. Aufl.) [@russell2020aima]: breite KI-Einordnung von MDPs, Planung und bestärkendem Lernen.
  - Lapan (2024): *Deep Reinforcement Learning Hands-On* (3. Aufl.) [@lapan2024drl]: praxisorientierte PyTorch-Implementierungen moderner Deep-RL-Verfahren.
  - Historische Primärquellen: Bellman (1957) [@bellman1957dp]; Goodhart (1975) [@goodhart1975monetary]; Sutton (1988) [@sutton1988td]; Schmidhuber (1990) [@schmidhuber1990worldmodels]; Watkins & Dayan (1992) [@watkins1992qlearning]; Williams (1992) [@williams1992reinforce]; Lin (1992) [@lin1992replay]; Tesauro (1995) [@tesauro1995tdgammon].
- **Deep RL, Spiele, Robotik & Reward Hacking:**
  - Mnih et al. (2015): *Human-level control through deep reinforcement learning (DQN)* (*Nature*) [@mnih2015dqn]; van Hasselt et al. (2016) *Double DQN* [@vanhasselt2016ddqn]; He et al. (2015) *Kaiming-Initialisierung* [@he2015delving].
  - Mnih et al. (2016) *A3C* [@mnih2016a3c]; Schulman et al. (2016) *GAE* [@schulman2016gae]; Schulman et al. (2017) *Proximal Policy Optimization (PPO)* [@schulman2017ppo]; Haarnoja et al. (2018) *Soft Actor-Critic (SAC)* [@haarnoja2018sac].
  - Silver et al. (2016) *AlphaGo* [@silver2016alphago]; Silver et al. (2017) *AlphaGo Zero* [@silver2017alphagozero]; Silver et al. (2018) *AlphaZero* [@silver2018alphazero]; Schrittwieser et al. (2020) *MuZero* [@schrittwieser2020muzero].
  - Kendall et al. (2019): *Learning to Drive in a Day* [@kendall2019driving]; Lu et al. (2023): *Imitation Is Not Enough* [@lu2023imitation].
  - Krakovna et al. (2020): *Specification gaming: the flip side of AI ingenuity* [@krakovna2020specgaming]: anschauliche, auch für Nicht-Informatiker faszinierende Sammlung realer Reward-Hacking-Fälle.
- **LLM-RL, Reasoning-Modelle & Model Collapse:**
  - Christiano et al. (2017): *Deep Reinforcement Learning from Human Preferences* [@christiano2017rlhf]; Ouyang et al. (2022): *InstructGPT* [@ouyang2022instructgpt]; Hu et al. (2022): *LoRA* [@hu2022lora].
  - Bai et al. (2022): *Constitutional AI (RLAIF)* [@bai2022constitutional]; Gao, Schulman & Hilton (2023): *Scaling Laws for Reward Model Overoptimization* [@gao2023overoptimization]; Sharma et al. (2024): *Sycophancy in Language Models* [@sharma2024sycophancy]; Yuan et al. (2024): *Self-Rewarding Language Models* [@yuan2024selfrewarding].
  - Rafailov et al. (2023): *Direct Preference Optimization (DPO)* [@rafailov2023dpo]: Pflichtlektüre für ressourcenschonendes LLM-Alignment ohne separates Reward-Modell.
  - Zelikman et al. (2022): *STaR* [@zelikman2022star]; Shao et al. (2024): *DeepSeekMath (GRPO)* [@shao2024deepseekmath]; Lambert et al. (2024): *Tülu 3 (RLVR)* [@lambert2024tulu3]; Guo et al. (2025): *DeepSeek-R1* [@guo2025deepseekr1]: der moderne Bauplan hinter Reasoning-Modellen mit verifizierbaren Belohnungen.
  - Shumailov et al. (2024): *AI Models Collapse When Trained on Recursively Generated Data* (*Nature*) [@shumailov2024collapse]: zentrale Studie zu den Grenzen ungeprüften synthetischen Trainings; dazu Yang et al. (2025) [@yang2025qwen3], Raschka (2025) [@raschka2025reasoning] und Karpathy (2026) [@karpathy2026autoresearch].
- **Kurs-Repositories:**
  - Kohl (2026): *Sonic 2 PPO (`Sonic2_ReinforcementLearning`)* [@kohl2026sonic2]: modularer From-Scratch-PPO-Code samt `SonicRewardV18` und `evaluate_hud.py` zum eigenen Weiterbauen.
  - Kohl (2026): *AutoResearch Super Mario Bros (`AutoResearch_SuperMarioBros`)* [@kohl2026marioresearch]: reale 63-Experimente-Logdaten (`results.tsv`) als nüchterne Fallstudie zu den Grenzen autonomer RL-Forschungsschleifen.

### Weitere Links, kuratierte Videos & Lernressourcen

- **Eigenständiges `uv`-Projekt zu Case Study II:** Ordner `examples/qwen3_lora_rlvr/` (`uv run train_rlvr.py --mode selftest` / `--mode both`, 3-stufig `cuda → mps → cpu`, inkl. `pyproject.toml` und `README.md`).
- **Übungs- & Lösungs-Notebooks dieser Vorlesung:** [13_reinforcement_learning_praxis.ipynb](/notebooks/exercises/13_reinforcement_learning_praxis.ipynb) · [13_reinforcement_learning_praxis_loesung.ipynb](/notebooks/solutions/13_reinforcement_learning_praxis_loesung.ipynb).
- **Großer Kurs-Abschluß:** [13-Wochen-Landkarte & Gesamtkurs-Selbsttest (VL 01–13)](/kurs-abschluss/).
- **Kuratierte RL-Video-Demos (aus den Originalfolien):**
  - [Google DeepMind DQN spielt Atari Breakout (YouTube)](https://www.youtube.com/watch?v=V1eYniJ0Rnk): Entdeckung der Tunnel-Strategie rein aus Pixeln.
  - [DeepMind StarCraft II: Untrainierter vs. trainierter Agent (YouTube)](https://www.youtube.com/watch?v=WEOzide5XFc) & [AlphaStar Grandmaster-Erklärung (Two Minute Papers)](https://www.youtube.com/watch?v=jtlrWblOyP4).
  - [Deep RL spielt Super Mario World (YouTube)](https://www.youtube.com/watch?v=L4KBBAwF_bE).
- **Kostenlose Vertiefungskurse & Projekt-Inspirationen:**
  - [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/) (klare Erklärungen & sauberer Code zu PPO, SAC, TD3).
  - [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) (interaktiver Open-Source-Kurs).
  - [David Silver: Introduction to Reinforcement Learning (UCL)](https://davidstarsilver.wordpress.com/teaching/), [Sutton & Barto (2. Aufl., freies PDF)](http://incompleteideas.net/book/the-book-2nd.html) & [Kevin P. Murphy: *Reinforcement Learning: An Overview* (freies arXiv-PDF)](https://arxiv.org/pdf/2412.05265).
  - [Best-of ML Python (`github.com/lukasmasuch/best-of-ml-python`)](https://github.com/lukasmasuch/best-of-ml-python): kuratierte Projekt- und Bibliotheks-Sammlung für eigene Vorhaben nach dem Kurs.
