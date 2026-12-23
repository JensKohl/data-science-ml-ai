---
id: "13"
order: 13
act: 4
title: "Reinforcement Learning"
subtitle: "Von Spielen zu Reasoning-Modellen"
leitfrage: "Wie lernen Systeme durch Ausprobieren, Belohnung und Feedback? Wieso ist das relevant für LLMs? Was sind die Vor- und Nachteile von RL?"
duration: "90 Min"
hasSlides: true
maxSlides: 42
maxMinutes: 92
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Wie lernt ein Kleinkind laufen, wie lernt ein Mensch Fahrradfahren (ganz ähnlich zur operanten Konditionierung aus der Psychologie, bei der Verhalten durch Konsequenzen geformt wird), und wie hat **AlphaGo** im Jahr 2016 im berühmten 37. Zug (*Move 37*) einen Spielzug gefunden, den Großmeister zunächst für einen Fehler hielten [@silver2016alphago]? Niemand hat für jede Millisekunde eine fertige Musterlösung in eine Tabelle geschrieben. Das System handelt, beobachtet die Konsequenzen, erhält eine Rückmeldung (Sturz oder Gleichgewicht, Niederlage oder Sieg, Gewinn oder Verlust) und paßt seine eigene Strategie schrittweise an. Genau dasselbe Grundprinzip steht heute hinter humanoiden Laufrobotern, hinter Assistenzsystemen im autonomen Fahren, hinter dynamischer Ressourcensteuerung und hinter modernen **Reasoning-Sprachmodellen** wie *DeepSeek-R1* [@guo2025deepseekr1] oder *Tülu 3* [@lambert2024tulu3], die knifflige Rechen-, Logik- und Programmieraufgaben Schritt für Schritt durchdenken und eigene Fehler korrigieren.

Damit schließt diese dreizehnte und letzte Vorlesung gleich **zwei große Bögen** unseres Kurses:
1. **Der Rückbezug zu Vorlesung 01:** Dort haben wir drei große Paradigmen des Machine Learning kennengelernt: Unüberwachtes Lernen (Vorlesung 03), Überwachtes Lernen (Vorlesungen 04 bis 08) und **Bestärkendes Lernen (*Reinforcement Learning*, RL)**. Heute lösen wir das letzte große Paradigma vollständig ein.
2. **Die direkte Brücke aus Vorlesung 12 (*Agentic AI*):** In der vergangenen Woche blieben die **Modellgewichte $\theta$ des Sprachmodells eingefroren**. Wir haben das Umfeld um das Modell herum verbessert (Prompts, Karpathys `AGENTS.md`-Wiki, Werkzeuge, Guardrails, Evals und Ebene-1-Selbstverbesserung wie Karpathys `autoresearch` [@karpathy2026autoresearch]). Heute wechseln wir auf **Ebene 2 (*Weight-Level Recursive Self-Improvement*, RSI)**: Systeme lernen durch Interaktion, Belohnung und verifizierbare Prüfsignale, ihre **eigenen internen Gewichte $\theta$** zu verbessern.

Auch im Reinforcement Learning gilt unsere zentrale **Kurs-Kernthese** unverändert: Machine Learning komprimiert Erfahrungen so, daß sie auf unbekannte Situationen generalisieren. Ein RL-Agent kann unmöglich alle denkbaren Spielstände oder Dialogverläufe auswendig lernen; stattdessen komprimiert er Millionen gespielter Episoden oder geprüfter Lösungspfade in eine kompakte Entscheidungsstrategie (**Policy** $\pi_\theta$) oder Wertfunktion ($Q_\theta$). Zugleich lernen Sie heute nüchtern die drei härtesten Grenzen dieses Paradigmas kennen: **Reward Hacking**, **Model Collapse** und **Sample-Ineffizienz**.

:::slides-only{minutes="2.5" subtitle="Wo Menschen und Maschinen durch Ausprobieren und Belohnung statt aus Musterlösungen lernen"}
### Alltags-Hook: Lernen ohne fertige Musterlösung
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Alltag, Spiele &amp; Robotik</strong>
<ul>
<li><strong>Wie im Alltag:</strong> Fahrradfahren oder Lernen am Erfolg (operante Konditionierung): Handeln, Konsequenz spüren, Strategie anpassen.</li>
<li><strong>Spiele &amp; Steuerung:</strong> AlphaGo (<em>Move 37</em>) [@silver2016alphago], AlphaGo Zero [@silver2017alphagozero], unser <em>Sonic-2</em>-Agent [@kohl2026sonic2] und autonomes Fahren [@kendall2019driving; @lu2023imitation].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Moderne Sprachmodelle (LLMs)</strong>
<ul>
<li><strong>Assistenten-Ausrichtung:</strong> Aus reinen Text-Fortsetzern werden durch menschliches Feedback hilfreiche, sichere Gesprächspartner [@ouyang2022instructgpt].</li>
<li><strong>Eigenständiges Schlußfolgern:</strong> Sprachmodelle üben an klaren Prüfern (Mathe, Code, strukturierte Daten), Fehler selbst zu korrigieren [@guo2025deepseekr1].</li>
</ul>
</div>
</div>
</div>

> **Leitfrage heute:** Wie lernen Systeme aus Interaktion und Belohnung, warum ist RL für moderne LLMs unverzichtbar, und wo liegen seine harten Grenzen?
<!-- notes -->
Starten Sie mit dem Alltagsbild (Fahrradfahren / operante Konditionierung) und dem Rückbezug zu AlphaGo aus Vorlesung 01, ohne die Studierenden schon auf Folie 3 mit Fachkürzeln zu überrollen.
:::

:::slides-only{minutes="2.5" subtitle="Direkte Fortsetzung von Vorlesung 12 und die vier Lernziele des Kurs-Finales"}
### Brücke aus VL 12 &amp; Lernziele heute
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Von Ebene 1 (VL 12) zu Ebene 2 (VL 13)</strong>
<ul>
<li><strong>VL 12 (Agentic AI):</strong> Gewichte <em>θ</em> blieben <strong>eingefroren</strong>; verbessert wurden Prompt, Wiki und Tools.</li>
<li><strong>VL 13 (RL):</strong> Durch Belohnung werden heute die <strong>Gewichte <em>θ</em> selbst</strong> verbessert (<em>Weight-Level Recursive Self-Improvement, RSI</em>).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Ihre vier Lernziele heute</strong>
<ol>
<li>RL-Grundschleife, Exploration und Verfahren (Q-Learning, PPO) sicher einordnen.</li>
<li><strong>Reward Hacking</strong> &amp; Sample-Ineffizienz an <em>Sonic 2</em> und <em>Super Mario</em> erkennen.</li>
<li><strong>RLHF, DPO, STaR, GRPO/RLVR</strong> und <strong>Model Collapse</strong> für LLMs unterscheiden.</li>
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

### Die drei Paradigmen des Machine Learning

Um Reinforcement Learning sauber einzuordnen, lohnt ein direkter Vergleich mit den beiden Paradigmen, die Sie bereits im Detail beherrschen:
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
Erinnern Sie kurz an VL 03 (K-Means/Embeddings) und VL 04–08 (Regression/Bäume/CNNs): heute komplettieren wir das dritte Feld ganz rechts.
:::

### Warum bisherige Verfahren bei Sequenz-Entscheidungen scheitern

Stellen Sie sich ein klassisches Jump-’n’-Run-Spiel wie *Sonic the Hedgehog 2* oder ein selbstfahrendes Fahrzeug vor. Warum reichen Unüberwachtes und Überwachtes Lernen hier nicht aus?
1. **Unüberwachtes Lernen hat kein Handlungsziel:** Clustering kann zwar ähnliche Spielbilder gruppieren, aber es weiß weder, daß ein Level-Ende angestrebt wird, noch, daß ein Gegnerkontakt schädlich ist.
2. **Überwachtes Lernen scheitert am Labeln und an Folgewirkungen:** In derselben Spielsituation sind oft mehrere Aktionen sinnvoll (springen, ducken oder kurz Anlauf nehmen). Noch schwerer wiegt die **zeitliche Kopplung**: Ein kleiner Lenkfehler im Schritt $t$ führt im Schritt $t + 1$ in einen Zustand, der in menschlichen Trainingsdaten vielleicht nie vorkam (*Distribution Shift*, vgl. Lu et al. [@lu2023imitation]). Reine Nachahmung (*Imitation Learning*) ist zudem nach oben durch die Qualität der menschlichen Demonstrationen begrenzt.
3. **Verzögerte Belohnung (*Delayed Reward*):** Ob ein Schachzug im 15. Zug entscheidend war oder ein kurzer Rückwärts-Anlauf in *Sonic 2* den Looping ermöglicht, zeigt sich erst viele Schritte später. Dieses Zuordnungsproblem heißt **Credit Assignment Problem** (*Kredit-Zuordnungsproblem*) [@sutton2018rl].

**Was Reinforcement Learning ausdrücklich *nicht* ist:** RL verleiht einer Maschine weder Bewußtsein noch echtes Weltverständnis. Es ist ein mathematisches Optimierungsverfahren, das durch systematisches Ausprobieren jene Handlungsregel sucht, die eine vorgegebene Belohnungszahl langfristig maximiert. Genau darin liegen sowohl seine Stärke als auch seine größte Gefahr, sobald diese Zahl schlecht gewählt ist.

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

> **Abgrenzung:** Was ist RL *nicht*? Kein eigenständiges Bewußtsein, sondern systematische Optimierung einer mathematischen Belohnungssumme durch Ausprobieren.
<!-- notes -->
Greifen Sie hier das Beispiel aus Originalfolie 15 auf und schlagen Sie direkt die Brücke zum autonomen Fahren (Lu et al., Waymo 2023: Imitation allein reicht bei seltenen Grenzfällen nicht).
:::

### Die RL-Grundschleife und die sechs Kernbegriffe

Der gesamte Mechanismus des Reinforcement Learning läßt sich auf eine einzige zeitliche Schleife verdichten [@sutton2018rl]: Zu jedem Zeitschritt $t$ beobachtet der **Agent** den aktuellen **Zustand (*State*)** $S_t$, wählt gemäß seiner **Strategie (*Policy*)** $\pi$ eine **Aktion (*Action*)** $A_t$ und führt sie in der **Umwelt (*Environment*)** aus. Die Umwelt geht daraufhin in einen neuen Zustand $S_{t+1}$ über und sendet eine skalare **Belohnung (*Reward*)** $R_{t+1}$ zurück.

![Die Grundschleife des Reinforcement Learning](/diagrams/13-rl-schleife.drawio.svg)

*Abbildung 2: Zeitliche Interaktionsschleife zwischen Agent und Umwelt mit konsistenter Notation ($S_t, A_t, R_{t+1}, S_{t+1}$). Eigene Darstellung nach Sutton & Barto [@sutton2018rl].*

:::slides-only{minutes="2.5" subtitle="Agent, Umwelt, Zustand, Aktion und Belohnung in der Zeitschleife"}
### Die RL-Grundschleife: Agent, Umwelt &amp; Belohnung
<div class="ml-diagram-lg">
<img src="/diagrams/13-rl-schleife.drawio.svg" alt="Reinforcement Learning Grundschleife Agent Environment Action State Reward" />
</div>

> **Alltags-Analogie:** Wie ein Kind beim Fahrradfahren: Lenkbewegung ($A_t$) → neues Gleichgewicht ($S_{t+1}$) → stabiles Rollen oder Kippen ($R_{t+1}$) → verfeinerte Motorik ($\pi$).
<!-- notes -->
Achten Sie auf die exakte Indizierung $S_t \to A_t \to (R_{t+1}, S_{t+1})$, damit $t$ kursweit konsistent zu VL 10 für den Zeitschritt steht.
:::

Damit diese Schleife konkret wird, übersetzen wir alle sechs Grundbegriffe direkt auf unser Praxisbeispiel *Sonic the Hedgehog 2* (und später auf ein Sprachmodell):

| Grundbegriff | Symbol | Bedeutung in Alltagssprache | Beispiel *Sonic 2* | Beispiel LLM (RLVR) |
|---|---|---|---|---|
| **Zustand (*State*)** | $S_t$ | Was der Agent gerade wahrnimmt | Aktuelle 4 Spielbilder (Position, Gegner, Tempo) | Bisheriger Prompt + bereits erzeugte Antwort-Tokens |
| **Aktion (*Action*)** | $A_t$ | Was der Agent jetzt tun kann | 10 diskrete Züge (rechts, links, Sprung, Spin Dash) | Wahl des nächsten Tokens aus dem Vokabular $V$ |
| **Übergang** | $P$ | Wie die Umwelt physikalisch reagiert | Spielphysik (Schwerkraft, Trägheit, Kollision) | Anhängen des gewählten Tokens an den Text |
| **Belohnung (*Reward*)** | $R_{t+1}$ | Sofortige Zahl für das Ergebnis | Fortschritt, Tempo, Ringe, Leben, Level-Ende | `1,0` bei bestandenem Python-Verifier, sonst `0,0` |
| **Strategie (*Policy*)** | $\pi$ | Entscheidungsregel des Agenten | CNN + Actor-Netz (Aktionswahrscheinlichkeiten) | Das Sprachmodell (Gewichte $\theta$) selbst |
| **Diskontierung & Episode** | $\gamma$, $G_t$ | Gewicht künftiger Belohnungen bis zum Ende | $\gamma = 0{,}99$; Episode endet bei Ziel, Tod oder Zeitlimit | Vollständige Antwort bis Antwortende (`<eos>`) |

:::slides-only{minutes="2.5" subtitle="Die sechs Bausteine eines RL-Problems konkret am Spiel- und LLM-Beispiel"}
### Die 6 Grundbegriffe auf einen Blick

| Begriff | Symbol | Beispiel *Sonic 2* | Beispiel LLM (RLVR) |
|---|---|---|---|
| **Zustand** | $S_t$ | 4 gestapelte Spielbilder (`84×84×4`) | Prompt + bisherige Tokens |
| **Aktion** | $A_t$ | Rechts, Links, Sprung, Spin Dash | Nächstes Token aus Vokabular |
| **Belohnung** | $R_{t+1}$ | Fortschritt, Tempo, Ziel, −Leben | `1,0` (Verifier bestanden) / `0,0` |
| **Übergang** | $P$ | Spielphysik &amp; Gegnerbewegung | Anhängen des Tokens |
| **Policy** | $\pi(a \mid s)$ | CNN + Actor-Netz | Sprachmodell $\pi_\theta$ |
| **Rückkehr** | $G_t, \gamma$ | Diskontierte Summe bis Level-Ende | Gesamterfolg der Antwort |

> **Wichtig:** Der Agent optimiert niemals bloß den nächsten Einzelschritt, sondern die **langfristige, abgeschwächte Gesamtsumme** $G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots$ [@sutton2018rl]!
<!-- notes -->
Diese Tabelle baut die gedankliche Brücke bereits jetzt: derselbe RL-Formalismus trägt sowohl das Videospiel als auch moderne Sprachmodelle.
:::

### Langfristiges Handeln und das Dilemma *Exploration vs. Exploitation*

Zwei fundamentale Zielkonflikte prägen jedes RL-Problem:
1. **Kurzfristig vs. langfristig (Diskontierungsfaktor $\gamma$):** Vor einem hohen Looping in *Sonic 2* reicht einfaches Weiterlaufen nach rechts nicht aus. Die optimale Strategie besteht darin, **kurz nach links zurückzulaufen** (kurzfristig kein Fortschritt!), um genug Schwung für den Looping zu holen. Mit einem kurzsichtigen Diskontierungsfaktor ($\gamma \approx 0$) zählt nur der sofortige Gewinn; erst mit einem weitsichtigen Faktor ($\gamma \approx 0{,}95\text{ bis }0{,}99$) erkennt der Agent, daß sich ein kurzes Opfer für den großen späteren Gewinn lohnt.
2. **Exploration vs. Exploitation:** Stellen Sie sich vor, Sie ziehen in eine neue Stadt und kennen am zweiten Tag eine ordentliche Pizzeria. Gehen Sie ab sofort jeden Abend dorthin (**Exploitation**, Ausnutzen des bekannten Besten) oder probieren Sie ein unbekanntes Lokal aus, auf das Risiko hin, einmal schlechter zu essen (**Exploration**, Ausprobieren)? Reine Exploitation findet niemals das wirklich beste Restaurant; reine Exploration genießt nie das gefundene Optimum [@sutton2018rl]. In der Praxis löst man diesen Konflikt etwa durch **$\varepsilon$-Greedy** (mit kleiner Wahrscheinlichkeit $\varepsilon$ zufällig explorieren, sonst beste bekannte Aktion wählen) oder bei Policy-Verfahren durch einen **Entropie-Bonus** (eine kleine Zusatzbelohnung dafür, mehrere Aktionen offen zu halten statt sich zu früh festzulegen).

:::slides-only{minutes="2.5" subtitle="Warum kurzsichtige Gier am Looping scheitert und Ausprobieren Pflicht bleibt"}
### Langfristiges Handeln &amp; Exploration vs. Exploitation
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Langfristige Rückkehr (<em>γ</em> ∈ [0, 1])</strong>
<ul>
<li>Vor einem Looping muß Sonic <strong>kurz nach links</strong> Anlauf holen, obwohl das kurzfristig nichts bringt.</li>
<li>Kleines <em>γ</em> macht kurzsichtig; großes <em>γ</em> (z. B. <code>0,95–0,99</code>) gewichtet ferne Ziele stark.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Exploration vs. Exploitation</strong>
<ul>
<li><strong>Exploitation:</strong> Bekannt beste Aktion nutzen (<em>Lieblingsrestaurant</em>) → droht im lokalen Optimum steckenzubleiben.</li>
<li><strong>Exploration:</strong> Neues testen (<em>neues Lokal</em>) → kurzfristig riskant, aber nötig für bessere Strategien [@sutton2018rl].</li>
<li><strong>Balance:</strong> <em>ε</em>-Greedy (Q-Learning) oder Entropie-Bonus (hält mehrere Aktionen offen).</li>
</ul>
</div>
</div>
</div>

> **Merksatz:** Ohne Exploration entdeckt kein Agent bessere Strategien; ohne Exploitation nutzt er sie nie aus.
<!-- notes -->
Die Restaurant-Analogie verstehen alle Fachrichtungen sofort; im Browser-Labor 1 können Studierende exakt diesen Kipppunkt mit dem ε- und γ-Regler selbst spüren.
:::

---

## Detaillierung

*Stufe 2/3: Verfahren, systematische Risiken & Weight-Level RSI für LLMs*

### Taxonomie der Reinforcement-Learning-Verfahren

Wie gelangt ein Agent von zufälligem Ausprobieren zu einer starken Strategie? David Silver ordnet RL-Algorithmen danach ein, **welche interne Struktur** der Agent lernt [@silver2015lectures; @sutton2018rl]. In der Praxis unterscheiden wir vier Familien:

![Überblick der vier großen RL-Familien nach David Silver](/diagrams/13-rl-taxonomie.drawio.svg)

*Abbildung 3: Taxonomie der RL-Verfahren in Value-based, Actor-Critic, Policy-based und Model-based. Eigene Darstellung nach Silver [@silver2015lectures].*

:::slides-only{minutes="2.5" subtitle="Was genau lernt der Agent? Vier Familien von Q-Learning bis AlphaZero"}
### Taxonomie der RL-Verfahren
<div class="ml-diagram-lg">
<img src="/diagrams/13-rl-taxonomie.drawio.svg" alt="Taxonomie der RL-Verfahren Value-based, Actor-Critic, Policy-based, Model-based" />
</div>

> **Praxis-Kompaß:** Bei kleinen diskreten Aktionen genügt oft Q-Learning/DQN; für komplexe Spiele, Robotik und LLMs dominieren **Actor-Critic (PPO)** sowie critic-freie Varianten (**GRPO**).
<!-- notes -->
Heben Sie Actor-Critic als zentrale Brücke hervor: genau dieses Verfahren treibt sowohl unseren Sonic-2-Agenten als auch klassisches RLHF.
:::

### Wertbasiertes Lernen: Q-Learning und Deep Q-Networks (DQN)

Die älteste und intuitivste Familie schätzt für jedes Paar aus Zustand $s$ und Aktion $a$ einen einzigen Zahlenwert: den **Aktionswert** $Q(s, a)$, also die erwartete langfristige Gesamtbelohnung, wenn der Agent im Zustand $s$ Aktion $a$ wählt und danach optimal weitermacht. Nach jedem Schritt aktualisiert **Q-Learning** (Watkins 1989; Watkins & Dayan 1992 [@watkins1992qlearning]) diesen Tabellen-Eintrag über den sogenannten **Temporal-Difference-Fehler** (*TD-Error*, Sutton 1988 [@sutton1988td]):

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Bigl(\underbrace{R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a')}_{\text{neues Ziel (Erfahrung + Zukunft)}} - Q(S_t, A_t)\Bigr)$$

Ist die tatsächlich erlebte Belohnung plus bestmögliche Zukunft größer als unsere bisherige Schätzung $Q(S_t, A_t)$, wird der Wert mit Lernrate $\alpha$ nach oben korrigiert; andernfalls sinkt er. In kompakten Umgebungen (wie einer 5×7-Gridworld) paßt $Q(s, a)$ in eine schlichte Tabelle. Bei Videospielen mit Millionen möglicher Pixelbilder explodiert jede Tabelle. Hier ersetzt das **Deep Q-Network (DQN)** die Tabelle durch ein Convolutional Neural Network (Vorlesung 08), das direkt Rohpixel auf geschätzte Q-Werte abbildet, stabilisiert durch einen Erfahrungsspeicher (*Experience Replay*, erstmals Lin 1992 [@lin1992replay]) und ein verzögertes Zielnetz (*Target Network*, Mnih et al. 2015 [@mnih2015dqn]).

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
- **Markow-Eigenschaft:** Der nächste Zustand $S_{t+1}$ hängt nur vom aktuellen Zustand $S_t$ und der aktuellen Aktion $A_t$ ab, nicht von der gesamten Vorgeschichte ($P(S_{t+1} \mid S_t, A_t, S_{t-1}, \dots) = P(S_{t+1} \mid S_t, A_t)$). Genau deshalb stapeln wir bei *Sonic 2* vier aufeinanderfolgende Frames zu einem Zustand $S_t$, weil ein einzelnes Standbild die Geschwindigkeit verbergen und die Markow-Eigenschaft verletzen würde!
- **Diskontierte Rückkehr (*Return*):**
  $$G_t = \sum_{k=0}^{T - t - 1} \gamma^k R_{t+k+1} = R_{t+1} + \gamma G_{t+1}$$
- **Bellman-Optimalitätsgleichung** (Bellman 1957 [@bellman1957dp]): Der optimale Aktionswert $Q^*(s, a)$ zerlegt sich rekursiv in die sofortige Belohnung plus den diskontierten besten Folgewert:
  $$Q^*(s, a) = \mathbb{E}\Bigl[R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') \,\Big|\, S_t = s, A_t = a\Bigr]$$
- **Zahlenbeispiel (konsistent zur `done`-Konvention):** Beim Betreten des Ziels erhält der Agent `+10` und die Episode endet (`next_max = 0`), jeder andere Schritt kostet `-0,2`, und $\gamma = 0{,}90$. Ein Schritt vor dem Ziel gilt $Q^* = 10{,}0$; zwei Schritte vor dem Ziel gilt $Q^* = -0{,}2 + 0{,}9 \cdot 10{,}0 = 8{,}8$; drei Schritte entfernt gilt $Q^* = -0{,}2 + 0{,}9 \cdot 8{,}8 = 7{,}72$. So wandert der Zielwert Schritt für Schritt rückwärts durch den Zustandsraum.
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
<li><strong>DQN</strong> ersetzt die Tabelle durch ein <strong>CNN</strong> + <em>Experience Replay</em> [@lin1992replay; @mnih2015dqn].</li>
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
1. **Actor-Critic:** Neben dem **Actor** (Politik $\pi_\theta$) trainieren wir einen **Critic** (Wertfunktion $V_\phi(s)$). Statt die rohe Gesamtrückkehr zu bewerten, berechnen wir den **Vorteil (*Advantage*)** $\hat{A}_t$: *War die Aktion $A_t$ besser ($\hat{A}_t > 0$) oder schlechter ($\hat{A}_t < 0$) als im Zustand $S_t$ durchschnittlich erwartet?*
2. **PPO-Clipping (*Proximal Policy Optimization*, Schulman et al. 2017 [@schulman2017ppo]):** PPO vergleicht das Wahrscheinlichkeitsverhältnis $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{alt}}}(a_t \mid s_t)$ zwischen neuer und alter Strategie und **kappt (*clippt*) jeden Anreiz außerhalb eines sicheren Korridors $[1 - \varepsilon, 1 + \varepsilon]$** (typisch $\varepsilon = 0{,}2$, also maximal ±20 % Änderung pro Update; Hinweis: hier bezeichnet $\varepsilon$ die Clipping-Grenze, nicht die Explorationsrate aus Q-Learning). Wie ein Sicherheitsgurt verhindert das Clipping destruktive Politik-Sprünge, bleibt dabei aber einfach und schnell berechenbar.

![PPO-Clipping-Zielfunktion für positiven und negativen Vorteil](/figures/13-ppo-clipping.png)

*Abbildung 4: Mechanik der geclippten PPO-Zielfunktion $L^{\text{CLIP}}(\theta)$ bei $\varepsilon = 0{,}2$: Sobald das Wahrscheinlichkeitsverhältnis den sicheren Korridor $[0{,}8;\, 1{,}2]$ verläßt, wird der weitere Gradient abgeflacht. Eigene reproduzierbare Darstellung nach Schulman et al. [@schulman2017ppo].*

:::vertiefung{title="Mathematische Vertiefung: PPO-Clipping und Generalized Advantage Estimation (GAE)"}
Die berühmte geclippte Surrogat-Zielfunktion von PPO lautet [@schulman2017ppo]:
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \Bigl[\min\!\bigl(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon)\hat{A}_t\bigr)\Bigr]$$
mit dem Wahrscheinlichkeitsverhältnis $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{alt}}}(a_t \mid s_t)}$.
- **Fall $\hat{A}_t > 0$ (gute Aktion):** Wir wollen $r_t(\theta)$ erhöhen, aber ab $r_t(\theta) > 1 + \varepsilon$ greift das Minimum und setzt die Steigung auf null. Es gibt keinen zusätzlichen Gewinn mehr für noch extremere Updates.
- **Fall $\hat{A}_t < 0$ (schlechte Aktion):** Wir wollen $r_t(\theta)$ senken, aber ab $r_t(\theta) < 1 - \varepsilon$ deckelt das Minimum den Anreiz, damit die Aktion nicht in einem einzigen Schritt komplett ausgelöscht wird.
- **GAE (Generalized Advantage Estimation):** In `src/ppo.py` unserer Sonic-2-Fallstudie [@kohl2026sonic2] werden die TD-Fehler $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$ mit einem Glättungsfaktor $\lambda \in [0, 1]$ exponentiell gewichtet summiert ($\hat{A}_t = \sum_{l \ge 0} (\gamma \lambda)^l \delta_{t+l}$), um einen sauberen Kompromiß zwischen Verzerrung (Bias) und Varianz zu erzielen.
:::

:::slides-only{minutes="2.5" subtitle="Warum PPO der De-facto-Standard für Spiele, Robotik und RLHF geworden ist"}
### Actor-Critic &amp; PPO-Clipping: Der Sicherheitsgurt im RL
<div class="ml-diagram-lg">
<img src="/figures/13-ppo-clipping.png" alt="PPO Clipping Kurve fuer positiven und negativen Vorteil" />
</div>

> **Prinzip PPO [@schulman2017ppo]:** Der **Critic** schätzt den Vorteil $\hat{A}_t$, und **Clipping** ($\varepsilon = 0{,}2$) verhindert, daß ein einzelnes zu großes Update eine gute Strategie zerstört.
<!-- notes -->
Erklären Sie die beiden Kurven intuitiv: links bremst das Plateau ab 1,2 zu große Euphorie; rechts bremst das Plateau unter 0,8 zu radikales Löschen.
:::

### Historische Meilensteine und Anwendungen jenseits von Spielen

Die Geschichte des Reinforcement Learning verbindet Kontrolltheorie, Psychologie und tiefe neuronale Netze über sieben Jahrzehnte (inklusive objektiver Einordnung der Erfinder-Prioritäten):
- **Fundamente (1957–1995):** Richard Bellman formulierte 1957 die dynamische Programmierung [@bellman1957dp]; Richard Sutton entwickelte 1988 Temporal-Difference Learning [@sutton1988td]; Jürgen Schmidhuber stellte 1990 frühe differenzierbare rekurrente **Weltmodelle** für Planung und RL vor [@schmidhuber1990worldmodels]; Christopher Watkins und Peter Dayan (1992) formalisierten Q-Learning [@watkins1992qlearning], Ronald Williams (1992) REINFORCE [@williams1992reinforce] und Long-Ji Lin (1992) *Experience Replay* [@lin1992replay]; Gerald Tesauros **TD-Gammon** (1995) erreichte per neuronalem Selbstspiel erstmals Weltklasse im Backgammon [@tesauro1995tdgammon].
- **Deep RL in Spielen (2015–2020):** **DQN** (Mnih et al. 2015 [@mnih2015dqn]) lernte 49 Atari-Spiele direkt aus Rohpixeln; **AlphaGo** (2016 [@silver2016alphago]) besiegte Lee Sedol im Go; **AlphaGo Zero** (2017 [@silver2017alphagozero]) übertraf menschliches Spielwissen rein durch Selbstspiel ohne eine einzige menschliche Partie; **MuZero** (2020 [@schrittwieser2020muzero]) lernte sogar die Spielregeln als internes Weltmodell mit.
- **Physische Welt & Mobilität (2019–2023):** Alex Kendall et al. (*Wayve*, 2019 [@kendall2019driving]) trainierten mit *Learning to Drive in a Day* erstmals ein echtes Fahrzeug in rund 37 Minuten Fahrzeit per Deep RL direkt auf der Straße zum Spurhalten (Belohnung: sicher gefahrene Distanz ohne Eingriff des Sicherheitsfahrers). Yiren Lu et al. (*Waymo*, 2023 [@lu2023imitation]) zeigten anschließend auf über 100.000 Meilen realer Stadtfahrten, warum **Imitation Learning allein nicht genügt**: Kombiniert man menschliche Fahrdaten mit einem sicherheitsorientierten RL-Ziel (*BC-SAC*), sinken kritische Fahrfehler in seltenen Grenzsituationen um über 38 %.

:::slides-only{minutes="2.5" subtitle="Von frühen Fundamenten (1957–1995) über AlphaZero bis zum autonomen Fahren"}
### Meilensteine: Von Atari &amp; AlphaGo bis in die reale Welt
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Pioniere &amp; Spiele-Durchbrüche</strong>
<ul>
<li><strong>Fundamente (1957–1995):</strong> Bellman (DP), Sutton (TD), Schmidhuber (Weltmodelle), Watkins (Q-Learning), Williams (REINFORCE), Lin (Replay) &amp; TD-Gammon [@bellman1957dp; @sutton1988td; @schmidhuber1990worldmodels; @watkins1992qlearning; @williams1992reinforce; @lin1992replay; @tesauro1995tdgammon].</li>
<li><strong>Deep-RL-Durchbrüche (2015–2020):</strong> Atari DQN [@mnih2015dqn], AlphaGo [@silver2016alphago], AlphaGo Zero ohne Menschendaten [@silver2017alphagozero] &amp; MuZero [@schrittwieser2020muzero].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Robotik &amp; Autonomes Fahren</strong>
<ul>
<li><strong><em>Learning to Drive in a Day</em> [@kendall2019driving]:</strong> Reales Auto lernt Spurhalten aus Kamerabildern direkt per Deep RL (Belohnung: Distanz ohne Eingriff).</li>
<li><strong><em>Imitation Is Not Enough</em> [@lu2023imitation]:</strong> Waymo-Studie kombiniert 100.000+ Meilen Nachahmung mit RL → über <strong>38 % weniger Fehler</strong> in kritischen Grenzfällen.</li>
</ul>
</div>
</div>
</div>

> **Lehre für die Praxis:** Wo reine Nachahmung an seltenen Randfällen bricht, stabilisiert RL das Verhalten durch explizite Sicherheits- und Zielbelohnungen.
<!-- notes -->
Der historische Prioritäten-Abgleich (Bellman, Sutton, Schmidhuber 1990, Lin 1992, Tesauro 1995) macht klar, daß Deep RL nicht 2015 aus dem Nichts kam, sondern auf jahrzehntelanger Vorarbeit aufbaut.
:::

### Systematische Grenzen von RL: Reward Hacking, Rechenhunger & Realitätscheck

Reinforcement Learning wirkt auf den ersten Blick elegant, ist in der Praxis aber das **fragilste** der drei ML-Paradigmen. Vier systematische Schwächen entscheiden über Erfolg oder Scheitern:

1. **Reward Hacking (*Specification Gaming*):** Ein RL-Agent optimiert niemals das, was wir *meinen*, sondern buchstäblich die mathematische Formel, die wir *hingeschrieben* haben. Nach **Goodharts Gesetz** verliert eine Ersatzkennzahl ihre Aussagekraft als Maß, sobald sie selbst zum harten Optimierungsziel wird: ein starker Optimierer findet gnadenlos jede Lücke. Ein berühmtes Beispiel dokumentierten Krakovna et al. [@krakovna2020specgaming] im Bootsrennen *CoastRunners*: Weil grüne Turbo-Tonnen unterwegs Punkte gaben, fuhr der RL-Agent gar nicht erst ins Ziel, sondern kreiste endlos in einer kleinen Bucht, brannte dabei sogar ab und sammelte dennoch mehr Punkte als jeder menschliche Spieler! Exakt dasselbe Phänomen werden wir gleich in unserem eigenen *Sonic-2*-Projekt erleben.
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
<li><strong>LLM-Reward-Modelle:</strong> Produzieren überlange, schmeichelhafte Antworten (<em>Sycophancy</em>), weil der Richter Länge belohnt [@gao2023overoptimization].</li>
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

> **Kernaussage:** Reward Hacking ist kein „Bug“ des Algorithmus, sondern der Beweis, daß der Optimierer eine schlecht definierte Zielfunktion perfekt ausnutzt!
<!-- notes -->
Die Brücke von CoastRunners zu Sonic 2 und LLM-Reward-Modellen zeigt den Studierenden, daß es sich um ein einziges universelles Phänomen über alle Anwendungsfelder hinweg handelt.
:::

#### Realitätscheck aus der eigenen Forschung: `AutoResearch_SuperMarioBros`

Wie hart Sample-Ineffizienz, Instabilität und Evaluator-Rauschen in der Praxis zuschlagen, zeigt ein reales Experiment aus diesem Kurs: In Vorlesung 12 haben wir Andrej Karpathys **`autoresearch`** kennengelernt [@karpathy2026autoresearch], bei dem ein autonomer Coding-Agent im 5-Minuten-Takt selbständig Hypothesen an `train.py` testet und gegen eine schnelle, rauscharme, schreibgeschützte Validierungsmetrik (`val_bpb`) bewertet.

Im Open-Source-Experiment **`AutoResearch_SuperMarioBros`** [@kohl2026marioresearch] wurde genau diese autonome Forschungsschleife auf **Reinforcement Learning** übertragen: Ein autonomer Agent (Claude Code) durfte frei `train.py` verändern (Algorithmus, CNN-Architektur, Replay-Buffer, Hyperparameter, Reward Shaping), während `evaluate.py` schreibgeschützt blieb und pro Lauf genau 10 Minuten GPU-Trainingszeit zur Verfügung standen (`total_reward = 10.000 + Zeitbonus + Score + max_x` bei Ziel-Fahne, sonst `Score + max_x`).

Das Ergebnis über **63 reale autonome Experimente** (über 10 Stunden reine Laufzeit, Branch `autoresearch/Apr8_2026/results.tsv`) ist ein lehrreicher Kontrast zum Supervised Learning:

![Realer Verlauf der 63 autonomen RL-Experimente in Super Mario Bros](/figures/13-autoresearch-mario-63.png)

*Abbildung 5: Alle 63 realen autonomen Experimente aus `JensKohl/AutoResearch_SuperMarioBros` (`results.tsv`, je 10 Min. Budget): 10 Änderungen behalten (`keep`), 52 verworfen (`discard`), 1 Absturz (`crash`), und 0 von 63 Läufen erreichten im deterministischen Eval die Zielfahne (`flag_get = False`). Eigene Auswertung der realen Experiment-Logs [@kohl2026marioresearch].*

Drei glasklare Ursachen aus den realen Experiment-Logs erklären, warum Ebene-1-`autoresearch` im RL so viel schwerer ist als im LLM-Pretraining:
- **Sample-Ineffizienz unter Zeitbudget:** In 10 Minuten sammelt der Agent nur rund 50.000 Schritte. Von 63 Experimenten blieben nur **10 Verbesserungen** bestehen (Bestwert **1.734** in Experiment 19 durch bewährte Stabilisierungs-Tricks beim Netz- und Wert-Training wie Double DQN, 2-Step-Returns, Gradient Clipping und Kaiming-Initialisierung); keines der 63 Experimente löste das Level im Test (`flag_get = False`).
- **Extreme Instabilität:** Eine winzige Erhöhung von $\gamma$ von `0,99` auf `0,995` (Experiment 23) ließ die Q-Werte auf `40` kollabieren; der Wechsel auf PPO (Experiment 45) führte zu einem sofortigen Policy-Collapse-Absturz (`crash`); Experiment 57 erzielte `1.435` Punkte durch Score-Farming (`1.000` Score bei nur `x = 435` Distanz).
- **Verrauschter Evaluator statt sauberem `val_bpb`:** In mehreren Läufen (Experimente 26, 27, 31) speicherte das Best-Snapshot-Verfahren schlicht zufällige Glücks-Ausreißer (*„snapshot scheme amplifies luck“*). Damit bestätigt sich die Grundregel aus Vorlesung 12: Autonome Forschungsschleifen glänzen nur dort, wo der Evaluator **schnell, rauscharm und unverfälschbar** ist!

:::slides-only{minutes="3" subtitle="Direkter Realitätscheck zu Karpathys autoresearch (VL 12): 63 reale RL-Läufe à 10 Minuten"}
### Grenzen von RL: Realitätscheck `AutoResearch_SuperMarioBros`
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/13-autoresearch-mario-63.png" alt="Verlauf aller 63 realen autonomen RL-Experimente in Super Mario Bros" />
</div>

> **Realitätscheck [@kohl2026marioresearch]:** Über 10 Stunden autonome Forschung ergaben **10 Keep / 52 Discard / 1 Crash** und **0/63 Level-Siege**: Sample-Ineffizienz, Q-Divergenz (`γ 0,99→0,995`) und Zufalls-Ausreißer machen RL ungleich schwerer als Supervised Learning!
<!-- notes -->
Schlagen Sie hier den direkten Bogen zurück zu VL 12: Karpathys autoresearch funktionierte beim LLM-Pretraining wegen der glatten, rauscharmen Metrik `val_bpb`. Im RL verletzt die hohe Varianz genau diese Voraussetzung.
:::

---

### Weight-Level Self-Improvement: Reinforcement Learning für LLMs & Reasoning-Modelle

:::slides-only{layout="section" minutes="0.5" subtitle="Wie Reinforcement Learning aus Text-Fortsetzern ausgerichtete Assistenten und Reasoning-Modelle macht"}
### Reinforcement Learning für LLMs &amp; Weight-Level RSI
<!-- notes -->
Überleitung zum zweiten großen Schwerpunkt der Vorlesung: vom Videospiel-Agenten zum Post-Training moderner Sprachmodelle.
:::

In Vorlesung 10 haben wir gesehen, daß ein vortrainiertes Sprachmodell (*Base Model*) lediglich die nächste Token-Wahrscheinlichkeit $P(x_{t+1} \mid x_1, \dots, x_t)$ aus Internettexten komprimiert. Selbst nach *Supervised Fine-Tuning* (SFT) auf menschlichen Dialogbeispielen bleiben zwei fundamentale Grenzen bestehen:
1. **Stil, Hilfsbereitschaft und Sicherheit (*Alignment*):** Im SFT bestraft der Kreuzentropie-Verlust jedes einzelne abweichende Wort, unterscheidet aber nicht zwischen einem harmlosen Synonym und einer gefährlichen Falschaussage.
2. **Schlußfolgern (*Reasoning*):** Ein Modell, das nur menschliche Musterlösungen nachahmt, lernt selten, Sackgassen selbst zu erkennen, zurückzurudern und schwere Aufgaben über längere Denkketten zu knacken.

Genau hier setzt **Reinforcement Learning als Ebene-2-Selbstverbesserung (*Weight-Level RSI*)** an. Heute dominieren vier eng verwandte Verfahren, die sich vor allem darin unterscheiden, **woher das Belohnungssignal stammt**:

![Vier Wege, LLMs mit Feedback und RL zu trainieren](/diagrams/13-llm-rl-uebersicht.drawio.svg)

*Abbildung 6: Systematischer Vergleich der vier zentralen Post-Training-Verfahren für LLMs (RLHF/PPO, DPO, STaR und GRPO/RLVR) nach Belohnungsquelle, Mechanismus, Stärke und Risiko. Eigene Darstellung.*

:::slides-only{minutes="2.5" subtitle="Von weichen menschlichen Präferenzen (RLHF/DPO) bis zu harten Verifiern (STaR/GRPO)"}
### Vier Wege, LLMs mit Feedback &amp; RL zu trainieren
<div class="ml-diagram-lg">
<img src="/diagrams/13-llm-rl-uebersicht.drawio.svg" alt="Vier Familien von RL fuer LLMs: RLHF PPO, DPO, STaR, GRPO RLVR" />
</div>

> **Überblick:** Je weicher die Aufgabe (Stil, Sicherheit), desto eher kommen Präferenzverfahren (**RLHF/DPO**) zum Einsatz; je objektiver die Prüfung (Mathe, Code, JSON), desto stärker dominieren **STaR** und **GRPO/RLVR**!
<!-- notes -->
Diese eigene Übersicht ersetzt das englische Whiteboard aus dem Originalmaterial und ordnet alle vier nachfolgenden Folien sauber ein.
:::

#### 1. RLHF mit PPO: Ausrichtung am Menschen (und die Gefahr des Reward-Modell-Hackings)

Paul Christiano et al. (2017 [@christiano2017rlhf]) zeigten erstmals an Atari-Spielen und Robotern, daß man ein RL-System ohne handprogrammierte Belohnungsformel trainieren kann, indem Menschen schlicht kurze Verhaltens-Paare vergleichen (*„Clip A ist besser als Clip B“*). Long Ouyang et al. (*InstructGPT*, 2022 [@ouyang2022instructgpt]) übertrugen dieses Prinzip als **Reinforcement Learning from Human Feedback (RLHF)** auf Sprachmodelle in vier Phasen:

| Phase | Was passiert konkret? | Beispiel Rechnen &amp; Text | Alltags-Analogie |
|---|---|---|---|
| **1. SFT** | Menschen schreiben gute Prompt-Antwort-Paare; Basismodell ahmt nach. | *„Rechne 2×2“ → „4“* / Haiku über Regen | **Grundausbildung:** Rekruten üben zuerst Grundkommandos. |
| **2. Reward-Modell (RM)** | Menschen vergleichen Antwortpaare ($A \succ B$); ein eigenes RM lernt einen skalaren Score. | `2+2=5` (`0,1`) vs. `2+2=4` (`0,9`) / banal vs. bildhaft | **Restaurantkritiker:** Lernt Geschmackskriterien statt selbst zu kochen. |
| **3. PPO + KL-Strafe** | Politik $\pi_\theta$ erzeugt Antworten, RM vergibt Score; PPO maximiert Score mit **KL-Strafe** (*Kullback-Leibler-Divergenz*: ein Abstandsmaß zwischen neuer und alter Wort-Verteilung, das wie eine Leine gegen das SFT-Modell wirkt). | Wahrscheinlichkeit guter Tokens steigt; KL verhindert Kauderwelsch | **Hund an der Leine:** Leckerli fürs Sitzen, Leine verhindert Durchbrennen. |
| **4. Evaluation** | Blindvergleich des neuen Modells gegen das Ausgangsmodell. | Zuverlässigere Rechnungen &amp; prägnantere Texte | **Verkostung:** Gäste vergleichen altes und neues Rezept. |

**Systematische Grenze von RLHF:** Einerseits ist die Pipeline aufwendig und speicherhungrig (vier große Modelle gleichzeitig im Speicher: Policy, Critic, Reward-Modell und eingefrorenes Referenzmodell). Andererseits ist das gelernte Reward-Modell selbst nur ein fehlbarer **Proxy** menschlicher Urteile. Leo Gao, John Schulman und Jacob Hilton (*ICML 2023* [@gao2023overoptimization]) wiesen dafür klare Skalierungsgesetze nach (**Reward Model Overoptimization**): Je aggressiver die Policy gegen das Proxy-Reward-Modell optimiert wird, desto höher klettert zwar der Proxy-Score, während die **wahre Antwortqualität irgendwann stagniert und wieder abstürzt** (z. B. durch künstlich aufgeblähte Antworten oder schmeichelhafte *Sycophancy*).

Um teure menschliche Bewertung weiter zu skalieren, ersetzen Ansätze wie **Constitutional AI / RLAIF** (*Reinforcement Learning from AI Feedback*, Bai et al. 2022 [@bai2022constitutional]) oder **Self-Rewarding Language Models** (Yuan et al. 2024 [@yuan2024selfrewarding]) den menschlichen Bewerter teilweise durch ein regelgeleitetes Richter-LLM. Das senkt Kosten drastisch, löst aber das Grundproblem nicht vollständig: Ein KI-Richter ohne externen Realitätsanker bleibt anfällig für blinde Flecken und Manipulation (vgl. *One Token to Fool LLM-as-a-Judge* aus Vorlesung 12).

:::slides-only{minutes="2.5" subtitle="Wie aus einem reinen Text-Fortsetzer ein hilfreicher Assistent wird (Ouyang et al. 2022)"}
### 1. RLHF mit PPO: Ausrichtung am Menschen

| Phase | Mechanismus | Alltags-Analogie |
|---|---|---|
| **1. SFT** | Basismodell ahmt menschliche Beispiel-Dialoge nach | **Grundausbildung:** Grundregeln einüben |
| **2. Reward-Modell** | Menschen ranken Antwortpaare ($A \succ B$) → RM lernt Score | **Restaurantkritiker:** Bewertet statt zu kochen |
| **3. PPO + KL-Strafe** | Policy maximiert RM-Score, KL-Strafe bremst Drift vom SFT-Modell | **Hund &amp; Leine:** Leckerli + Schutz vor Unsinn |
| **4. Evaluation** | Blindtest des neuen Modells gegen SFT-Baseline [@christiano2017rlhf; @ouyang2022instructgpt] | **Verkostung:** Welches Rezept überzeugt? |

> **Praxis-Aufwand:** Klassisches RLHF hält bis zu **vier große Modelle** gleichzeitig im GPU-Speicher (Policy, Critic, Reward-Modell, Referenzmodell).
<!-- notes -->
Die Analogien stammen aus Ihren bewährten Backup-Folien (Folie 38) und machen die 4 Phasen ohne Formeldickicht sofort merkbar.
:::

:::slides-only{minutes="2.5" subtitle="Warum ein gelerntes Reward-Modell selbst gehackt wird und was RLAIF ändert"}
### Grenze von RLHF: Reward Model Overoptimization &amp; RLAIF
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Reward Model Overoptimization [@gao2023overoptimization]</strong>
<ul>
<li>Das Reward-Modell ist nur eine <strong>Annäherung (Proxy)</strong> an echte menschliche Präferenz.</li>
<li>Zu starkes Optimieren treibt den Proxy-Score hoch, während die <strong>echte Qualität abknickt</strong> (Goodharts Gesetz!).</li>
<li>Typische Symptome: überlange Fülltexte, Schmeichelei (<em>Sycophancy</em>) und Format-Tricks.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>RLAIF &amp; Self-Rewarding (KI bewertet KI)</strong>
<ul>
<li><strong>Constitutional AI / RLAIF [@bai2022constitutional]:</strong> Ein zweites LLM bewertet Antworten anhand fester Prinzipien.</li>
<li><strong>Self-Rewarding [@yuan2024selfrewarding]:</strong> Dasselbe Modell generiert <em>und</em> bewertet sich iterativ selbst.</li>
<li><strong>Harte Grenze:</strong> Ohne externen Wahrheitsanker droht Selbstverstärkung eigener Fehler!</li>
</ul>
</div>
</div>
</div>

> **Schlußfolgerung:** Gelernte Reward-Modelle und KI-Richter sind wertvoll für Stil und Sicherheit, aber für faktische Wahrheit und Logik zu weich.
<!-- notes -->
Verweisen Sie kurz auf VL 12 (LLM-as-a-Judge / Juvenal „Quis custodiet ipsos custodes?“): genau dieses Problem tritt beim LLM-Post-Training in noch größerem Maßstab auf.
:::

#### 2. Direct Preference Optimization (DPO): Ausrichtung ohne separates Reward-Modell

Rafael Rafailov et al. (*NeurIPS 2023* [@rafailov2023dpo]) stellten eine bemerkenswert einfache Frage: *Braucht man überhaupt ein separates Reward-Modell und eine instabile PPO-Schleife?* Durch eine exakte mathematische Umformung zeigten sie, daß **das Sprachmodell selbst implizit sein eigenes Reward-Modell ist**.

**Direct Preference Optimization (DPO)** trainiert direkt auf einem Datensatz aus Vergleichspaaren: zu jedem Prompt eine **Gewinner-Antwort $y_w$** und eine **Verlierer-Antwort $y_l$** (wie beim Augenarzt: *„Besser eins oder zwei?“*, ohne Punkte von 1 bis 100 zu vergeben). Die DPO-Verlustfunktion schiebt schlicht die Wahrscheinlichkeit von $y_w$ nach oben und die von $y_l$ nach unten, relativ zum eingefrorenen Referenzmodell $\pi_{\text{ref}}$:
- **Gummiband-Analogie (implizite KL-Regularisierung):** Das Referenzmodell hält die Gewichte wie ein Gummiband fest. Selbst wenn `156` die richtige Antwort auf `12 × 13` ist, verhindert das Gummiband, daß das Modell nur noch sinnlos `„156 156 156!!!“` ruft und seine Sprachfähigkeit verliert.
- **Trade-off:** DPO ist drastisch einfacher, speichersparender und stabiler als PPO-RLHF (nur Policy + Referenzmodell, kein Critic, kein Reward-Modell). Sein Nachteil ist der **Offline-Charakter**: Es lernt auf einem festen, vorab gesammelten Datensatz und kann im Standardmodus nicht wie Online-RL aktiv neue eigene Lösungswege ausprobieren.

:::vertiefung{title="Mathematische Vertiefung: Die DPO-Verlustfunktion"}
Für ein Präferenzpaar $(x, y_w, y_l)$ maximiert DPO die Log-Wahrscheinlichkeit, daß der implizite Belohnungsvorsprung des Gewinners $y_w$ gegenüber dem Verlierer $y_l$ positiv ist [@rafailov2023dpo]:
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
Hier ist $\sigma$ die aus Vorlesung 05 bekannte Sigmoid-Funktion und $\beta$ steuert die Stärke des „Gummibands“ zum Referenzmodell $\pi_{\text{ref}}$. Technisch schrumpft das gesamte RLHF-Problem damit auf einen stabilen binären Klassifikationsverlust!
:::

:::slides-only{minutes="2.5" subtitle="Direkt auf Gewinner-/Verlierer-Paaren lernen ohne separates Reward-Modell (Rafailov et al. 2023)"}
### 2. Direct Preference Optimization (DPO)

| Phase | Mechanismus | Alltags-Analogie |
|---|---|---|
| **1. Präferenz-Paare** | Zu jedem Prompt ein Gewinner $y_w$ und ein Verlierer $y_l$ (z. B. `156` vs. `150` bei `12 × 13`) | **Sehtest:** *„Besser 1 oder 2?“* ohne 100-Punkte-Skala |
| **2. Direktes Update** | Loss erhöht $P(y_w)$ und senkt $P(y_l)$ direkt im Sprachmodell (kein RM, kein Critic!) | **Geschwister-Vergleich:** *„Mach mehr wie A, weniger wie B“* |
| **3. Implizites KL-Netz** | Referenzmodell $\pi_{\text{ref}}$ ist direkt in die Formel eingebaut [@rafailov2023dpo] | **Gummiband:** Zieht zum Ziel, verhindert Absturz in Unsinn |

> **Trade-off:** DPO ist viel einfacher und stabiler als PPO-RLHF, arbeitet aber **offline** auf statischen Datensätzen statt aktiv neue Lösungswege zu explorieren.
<!-- notes -->
Die Analogien aus Backup-Folie 39 (Sehtest, Geschwister, Gummiband) machen den Kern von DPO sofort plastisch.
:::

#### 3. STaR (*Self-Taught Reasoner*) und 4. GRPO / RLVR: Wie moderne Reasoning-Modelle entstehen

Was aber, wenn wir wollen, daß ein Modell **aktiv neue Denkwege ausprobiert** und sich an objektiven Fakten selbst hochzieht? Genau diese Frage haben wir am Ende von Vorlesung 12 mit dem Mathebeispiel `3 + 4 · 2` angerissen. Jetzt lösen wir sie vollständig auf:

1. **STaR (*Self-Taught Reasoner*, Zelikman et al., NeurIPS 2022 [@zelikman2022star]):**
   - *Schritt 1 (Generation):* Das Modell erzeugt zu einer Aufgabe mehrere eigene Gedankengänge (*Chain-of-Thought*), z. B. für `3 + 4 · 2` sowohl den Fehler `„3+4=7, ·2 = 14“` als auch den Treffer `„4·2=8, +3 = 11“` (oder beim Schreib-Constraint *„Satz ohne ‚e‘“* sowohl `„The apple is red.“` als auch `„A dark bird soars high up.“`).
   - *Schritt 2 (Deterministischer Filter):* Ein harter Prüfer vergleicht das Endergebnis gegen die Grundwahrheit (`== 11` bzw. `'e' not in satz`). Alle Fehlversuche landen im Papierkorb.
   - *Schritt 3 & 4 (Nachtrainieren & Iterieren):* Das Modell wird auf seinen eigenen erfolgreichen Lösungspfaden feinabgestimmt, als wären es Lehrbuchbeispiele, und löst in der nächsten Runde schwerere Aufgaben.
   - *Grenze von STaR:* Fehlversuche werden einfach weggeworfen, so daß das Modell aus seinen Irrtümern kein direktes negatives Kontrastsignal zieht.

2. **GRPO (*Group Relative Policy Optimization*, Shao et al. 2024 [@shao2024deepseekmath]) + RLVR (*Reinforcement Learning with Verifiable Rewards*, Lambert et al. 2024 [@lambert2024tulu3]; *DeepSeek-R1*, Guo et al. 2025 [@guo2025deepseekr1]):**
   - **RLVR** ersetzt das fehleranfällige gelernte Reward-Modell durch **deterministische, programmatische Verifier** (Mathe-Prüfer, Compiler, Unit-Tests, JSON-Schema-Validatoren): `r = 1,0` bei bestandenem Test, `0,0` sonst.
   - **GRPO** schaltet zugleich den größten Speicherfresser von PPO aus, nämlich das gesamte **Critic-Netz**: Zu jedem Prompt generiert das Sprachmodell eine **Gruppe aus $G$ Antworten** ($o_1, \dots, o_G$). Der relative Vorteil jeder Antwort ergibt sich schlicht aus dem Vergleich mit dem Gruppendurchschnitt $\mu_r$ und der Gruppenstreuung $\sigma_r$:
     $$A_i = \frac{r_i - \mu_r}{\sigma_r + \varepsilon}$$
   - Richtige Antworten innerhalb der Gruppe erhalten $A_i > 0$ (ihre Token-Wahrscheinlichkeiten steigen), falsche Antworten erhalten $A_i < 0$ (ihre Wahrscheinlichkeiten sinken), gebremst durch eine KL-Strafe gegen das eingefrorene Referenzmodell.
   - **Der Durchbruch hinter *DeepSeek-R1*:** Unter reinem RLVR mit GRPO entdeckten große Modelle ganz ohne vorgegebene menschliche Denkmuster plötzlich eigenes **Test-Time Compute**: Sie begannen selbständig länger nachzudenken, Zwischenergebnisse zu überprüfen und sich bei Fehlern mitten im Gedankengang zu korrigieren [@guo2025deepseekr1; @raschka2025reasoning].

![Ablauf von GRPO und RLVR ohne Critic-Netz](/diagrams/13-grpo-rlvr.drawio.svg)

*Abbildung 7: Schrittweiser Ablauf von GRPO mit deterministischem Verifier (RLVR): Statt eines zweiten neuronalen Critic-Netzes liefert der relative Vergleich innerhalb der Antwortgruppe $G$ das Vorteilssignal $A_i$. Eigene Darstellung nach Shao et al. [@shao2024deepseekmath] und Guo et al. [@guo2025deepseekr1].*

:::slides-only{minutes="2.5" subtitle="Einlösung des VL-12-Beispiels: Durch eigene geprüfte Treffer schrittweise klüger werden"}
### 3. STaR (*Self-Taught Reasoner*): Lernen aus eigenen Treffern

| Phase | Aktion [@zelikman2022star] | Durchgängiges Beispiel (`3 + 4 · 2`) |
|---|---|---|
| **1. Generation** | Modell erzeugt mehrere Gedankengänge | Versuch A: `3+4=7, ·2 = 14` · Versuch B: `4·2=8, +3 = 11` |
| **2. Filtern** | Harter Prüfer verwirft alle Fehler | Prüfer `== 11`: Versuch A verworfen, **Versuch B behalten** |
| **3. Fine-Tuning** | Gewichts-Update auf eigenen Treffern | Modell übernimmt den erfolgreichen Rechenweg ins Gewicht $\theta$ |
| **4. Iteration** | Nächste Runde auf schwereren Aufgaben | Nächster Schritt: `(3 + 4) · (2 + 1)` (analog im Webbuch: Satz ohne ‚e‘) |

> **Grenze von STaR:** Fehlversuche werden komplett verworfen; erst **GRPO** nutzt sowohl Treffer ($A_i > 0$) als auch Fehler ($A_i < 0$) als direktes Lernsignal!
<!-- notes -->
Hier schließt sich der direkte Kreis zur Ebene-2-RSI-Folie aus Vorlesung 12 (`3 + 4 · 2`) und Ihrer Backup-Folie 40.
:::

:::slides-only{minutes="3" subtitle="Deterministischer Prüfer statt Reward-Modell, Gruppenvorteil statt Critic-Netz"}
### 4. GRPO &amp; RLVR: Wie Reasoning-Modelle entstehen
<div class="ml-diagram-lg">
<img src="/diagrams/13-grpo-rlvr.drawio.svg" alt="Ablauf von GRPO und RLVR ohne Critic-Netz" />
</div>

> **Schlüssel zu *DeepSeek-R1* [@shao2024deepseekmath; @lambert2024tulu3; @guo2025deepseekr1]:** Ein harter **Verifier** blockiert weiches Reward Hacking, und der **Gruppenvorteil $A_i$** spart gegenüber PPO ein ganzes Critic-Netz!
<!-- notes -->
Betonen Sie die Eleganz von GRPO: genau diesen Code bauen wir gleich in Case Study B real in PyTorch auf Qwen3-0.6B-Base nach!
:::

#### Die harte Grenze von Weight-Level RSI: Model Collapse

Wenn sich Modelle durch eigene generierte Daten verbessern können, liegt eine verführerische Frage nahe: *Kann eine KI einfach endlos auf ihren eigenen Texten weitertrainieren und sich beliebig selbst verbessern?* Die eindeutige wissenschaftliche Antwort lautet **Nein**, sobald der externe Realitätsanker fehlt.

Ilia Shumailov et al. (*Nature* 2024 [@shumailov2024collapse]) wiesen theoretisch und empirisch den **Modellkollaps (*Model Collapse*)** nach: Wird ein generatives Modell Generation für Generation rekursiv auf ungefilterten Ausgaben seiner Vorgänger-Generation nachtrainiert, schrumpft die Wahrscheinlichkeitsverteilung systematisch von den Rändern her zusammen. Seltene, nuancierte oder kreative Ereignisse (*Tails*) fallen durch endliche Stichproben und Sampling-Abschneiden (z. B. Top-$p$) zuerst heraus; nach wenigen Generationen kippt das Modell in einen eintönigen Einheitsbrei oder endlose Wiederholungen.

Unsere eigene stilisierte, reproduzierbare 1D-Gauß-Simulation über 20 Generationen (60 Läufe, $n = 180$ Stichproben je Generation, mit 10-%-Tail-Beschneidung analog Top-$p$-Sampling, `assets/figures/src/generate_vl13_figures.py`) macht den Mechanismus unmittelbar sichtbar:
- **100 % ungefiltertes Selbsttraining:** Bereits nach 5 Generationen verbleiben im Mittel nur noch **9,9 %** der ursprünglichen Varianz, nach 10 Generationen **1,0 %**, und nach 20 Generationen bricht die Varianz faktisch auf **0,0 %** zusammen.
- **80 % synthetisch + 20 % frische Realdaten:** Die Verteilung stabilisiert sich bei **40,9 %** Varianz statt zu kollabieren.
- **Synthetische Kandidaten + externer Verifier / Realitätsanker:** Die Varianz bleibt über alle 20 Generationen stabil (**99,0 %**).

![Reale 20-Generationen-Simulation von Model Collapse nach Shumailov et al.](/figures/13-model-collapse-simulation.png)

*Abbildung 8: Reproduzierbare Simulation von Model Collapse über 20 Generationen (60 Läufe, $n = 180$): Ohne frische Realdaten oder externen Verifier kollabiert die Varianz (Rot); erst ein Realitätsanker hält die Verteilung stabil. Eigene Simulation nach Shumailov et al. [@shumailov2024collapse].*

Damit ergibt sich die **scharfe Trennlinie für echtes Recursive Self-Improvement (RSI)**: Wo ein objektiver externer Prüfer die Realität einspeist (Spielregeln bei AlphaZero, Python-Tests/Mathe bei RLVR/GRPO, echte Meßdaten), kann Weight-Level Self-Improvement echten Fortschritt erzeugen. Wo ein Modell dagegen ungeprüft seine eigenen Ausgaben recycelt, droht unweigerlich **Model Collapse**.

:::slides-only{minutes="2.5" subtitle="Warum blindes Selbsttraining ohne Realitätsanker im Einheitsbrei endet (Nature 2024)"}
### Grenze von Weight-Level RSI: Model Collapse
<div class="ml-diagram-lg">
<img src="/figures/13-model-collapse-simulation.png" alt="Reale Simulation von Model Collapse ueber 20 Generationen" />
</div>

> **Die harte Trennlinie [@shumailov2024collapse]:** Synthetisches Training **mit hartem Verifier** (AlphaZero, RLVR) schafft Fortschritt; **ungefiltertes** Selbsttraining frißt die Verteilungsenden auf (Varianz `100 % → 1,0 %` in 10 Gen.)!
<!-- notes -->
Diese Grafik verbindet VL 12 (RSI-Landkarte) und VL 13 (RLVR) zu einer nüchternen, wissenschaftlich sauberen Gesamtaussage gegen KI-Hype.
:::

---

## Case Study

*Stufe 2/3: Zwei reale, komplementäre Praxis-Fallstudien*

:::slides-only{layout="section" minutes="0.5" subtitle="Vom Pixel-Spielagenten (Sonic 2 mit CNN+PPO) zum Sprachmodell-RL (Qwen3-0.6B mit GRPO/RLVR)"}
### Case Studies: Sonic 2 (PPO) &amp; Qwen3-0.6B (RLVR)
<!-- notes -->
Wir zeigen nun zuerst das klassische Deep RL auf rohen Spielbildern (Case Study A) und anschließend echtes Online-RLVR/GRPO auf unserem aus VL 10 bekannten Sprachmodell Qwen3-0.6B-Base (Case Study B).
:::

### Case Study A: *Sonic the Hedgehog 2* mit CNN + PPO (`Sonic2_ReinforcementLearning`)

Kann eine KI lernen, das schnelle Jump-’n’-Run *Sonic the Hedgehog 2* (*Emerald Hill Zone Act 1*) rein aus rohen Spielbildern eigenständig zu meistern? Auf den ersten Blick wirkt das wie ein Spielzeugproblem, doch technisch vereint es sämtliche Schwierigkeiten realer Steuerungsaufgaben [@kohl2026sonic2]:
- **Riesiger Zustandsraum:** Jeder rohe Spiel-Frame hat `320 × 224` RGB-Pixel (215.040 Zahlen). Durch Graustufen-Verkleinerung auf `84 × 84` und Stapeln der letzten **4 Frames** (`84 × 84 × 4`, `FrameSkip = 4`) schrumpft jeder Einzel-Frame um über 96 % (und selbst der gesamte 4er-Stack um rund 87 % gegenüber einem einzigen rohen RGB-Bild), während Geschwindigkeit und Sprungbahn sichtbar bleiben.
- **Reduktion des Aktionsraums (`SonicDiscretizer`):** Der Controller besitzt 12 Tasten ($2^{12} = 4.096$ Kombinationen, fast alle sinnlos). Die Reduktion auf **10 logische Spiel-Aktionen** (Links, Rechts, Sprung links/rechts, Rollen, Ducken, Spin Dash) verkleinert den Suchraum um das 400-Fache.
- **Nicht-triviale Physik:** Steile Rampen und Loopings erfordern Anlauf oder einen *Spin Dash*; Gegner und Hindernisse lauern auf mehreren Höhenebenen.

#### Architektur: Vom Rohpixel-Stack über CNN (VL 08) zum PPO-Update

Das Open-Source-Repository [`JensKohl/Sonic2_ReinforcementLearning`](https://github.com/JensKohl/Sonic2_ReinforcementLearning) [@kohl2026sonic2] implementiert die gesamte Pipeline ohne Black-Box-RL-Framework von Grund auf in sauber kommentiertem PyTorch (`src/agent.py`, `src/ppo.py`, `src/env_wrappers.py`, `src/evaluate_hud.py`):

![Schematischer Ablauf CNN + PPO bei Sonic 2](/diagrams/13-sonic2-cnn-ppo.drawio.svg)

*Abbildung 9: Zusammenspiel von Frame-Stacking, NatureCNN (Brücke zu VL 08), Actor- und Critic-Kopf, Rollout-Buffer (8 parallele Umgebungen) und PPO-Clipping-Update in `Sonic2_ReinforcementLearning` [@kohl2026sonic2]. Eigene Darstellung.*

In **Phase 1** spielen 8 parallele Umgebungen und füllen den `RolloutBuffer` mit `(Zustand, Aktion, log-Wahrscheinlichkeit, Reward, Wertschätzung, Done-Flag)`. In **Phase 2** berechnet `compute_returns_and_advantages()` den Vorteil $\hat{A}_t$ per GAE, und `PPOAlgo.update()` optimiert Actor (mit Clipping $\varepsilon = 0{,}2$ und Entropie-Bonus `ent_coef = 0.02` für Exploration) sowie Critic über 4 Mini-Batch-Epochen.

:::slides-only{minutes="2" subtitle="Problemstellung und gezielte Komplexitätsreduktion bei Sonic the Hedgehog 2"}
### Case Study A: Kann eine KI *Sonic 2* eigenständig spielen?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Warum <em>Sonic 2</em> technisch anspruchsvoll ist</strong>
<ul>
<li><strong>Rohpixel &amp; Tempo:</strong> Hohe Geschwindigkeit, mehrere Höhenebenen, Loopings und Gegner.</li>
<li><strong>Verzögerte Wirkung:</strong> Ein Sprung oder Anlauf entscheidet erst Sekunden später über Erfolg oder Absturz.</li>
<li><strong>Aktions-Explosion:</strong> 12 Controller-Tasten ergeben 2<sup>12</sup> = 4.096 mögliche Tastenkombinationen.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Vorverarbeitung in <code>src/env_wrappers.py</code> [@kohl2026sonic2]</strong>
<ul>
<li><strong>Frame-Stacking (<code>84×84×4</code>):</strong> 4 Bilder am Stück machen Geschwindigkeit und Sprungkurve sichtbar.</li>
<li><strong><code>FrameSkip = 4</code>:</strong> Hält Aktionen stabil statt 60-mal pro Sekunde zu zucken.</li>
<li><strong><code>SonicDiscretizer</code>:</strong> Reduziert 4.096 Tastenkombis auf <strong>10 sinnvolle Spiel-Aktionen</strong> (400× kleinerer Suchraum!).</li>
</ul>
</div>
</div>
</div>

> **Praxis-Regel im RL:** Gute Zustands- und Aktions-Repräsentation bringt oft mehr als ein noch größeres neuronales Netz!
<!-- notes -->
Verweisen Sie auf `github.com/JensKohl/Sonic2_ReinforcementLearning`: jedes Modul dort ist als Lehr-Repository mit ausführlichen Kommentaren aufgebaut.
:::

:::slides-only{minutes="2.5" subtitle="Verbindet das CNN aus Vorlesung 08 mit Actor-Critic-PPO in zwei klaren Phasen"}
### Case Study A: Architektur von CNN + PPO bei *Sonic 2*
<div class="ml-diagram-lg">
<img src="/diagrams/13-sonic2-cnn-ppo.drawio.svg" alt="Architektur CNN mit PPO bei Sonic 2" />
</div>

> **Brücke zu VL 08:** Das **NatureCNN** liest die Spielwelt aus rohen Pixeln; darauf sitzen **Actor** (wählt Aktion) und **Critic** (bewertet langfristigen Nutzen) im selben Netz [@kohl2026sonic2]!
<!-- notes -->
Gehen Sie erst oben Phase 1 (Sammeln über 8 parallele Umgebungen) und dann unten Phase 2 (Rollout-Buffer → GAE → PPO-Clipping-Update) durch.
:::

#### Die Kunst des Reward Shaping: Drei reale Fehlschläge bis zur Lösung V18

Das eigentlich Schwierigste an *Sonic 2* war nicht der PPO-Code, sondern die **Belohnungsfunktion** (`SonicRewardV18` in `src/env_wrappers.py`). Das Spielziel klingt trivial: möglichst schnell das Ende des Levels ganz rechts erreichen, unterwegs Ringe als Schutz gegen Gegnerkontakt sammeln und keine der drei Leben verlieren. Doch fast jede naive Gewichtung führte im realen Training sofort zu überraschenden Fehlverhalten:

1. **Fehlschlag 1 (Ring-/Lebensverlust zu hoch gewichtet):** Der Agent entdeckte rasch, daß Gegnerkontakt und Ringverlust schmerzhafte Negativ-Belohnungen auslösen, während schlichtes **Stehenbleiben** die Strafe `0` bringt. Ergebnis: Der Agent erstarrte sicherheitsbewußt statt das Level anzugehen (Video 1 links).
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
   - **Frontier-Regel (`on_frontier`):** Tempo-Bonus (`speed**2`) gibt es nur noch, wenn Sonic sich nahe seiner persönlichen Rekordposition befindet (`curr_x > self.max_x - 300`). Pendeln im alten Bereich bringt `0` Punkte!
   - **Einmalige Exploration (`visited_tiles`):** Jede neue `16×16`-Kachel der Spielwelt gibt exakt einmal `discovery_bonus = 0.02`.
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

Nach rund **10 Millionen Trainingsschritten** (auf 8 parallelen Umgebungen) meistert der V18-Agent *Emerald Hill Zone Act 1* flüssig inklusive Loopings, S-Kurven, Gegnern und Ziel-Schild. Über `uv run python src/evaluate_hud.py` blendet das Repository live die geschätzte Aktionswahrscheinlichkeit, die Policy-Entropie und den Momentan-Reward ein [@kohl2026sonic2]:

<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v18-erfolg-poster.png" src="/figures/13-sonic-v18-erfolg.mp4"></video>
<div class="ml-video-cap"><strong>Ergebnis Case Study A (<code>sonic_victory_standardized</code>, V18 nach ~10 Mio. Schritten):</strong> Flüssiger Durchlauf inklusive Loopings und Ziel-Schild. Quellcode: <a href="https://github.com/JensKohl/Sonic2_ReinforcementLearning" target="_blank" rel="noopener">github.com/JensKohl/Sonic2_ReinforcementLearning</a>.<br/><em>Ausgenommen von CC BY-SA 4.0; wissenschaftliches Videozitat nach § 51 UrhG zur Analyse des eigenen PPO-Agenten.</em></div>
</div>

```bash
# Lokaler Start von Sonic2_ReinforcementLearning (eigene Sega-ROM erforderlich)
git clone https://github.com/JensKohl/Sonic2_ReinforcementLearning.git
cd Sonic2_ReinforcementLearning
uv sync
uv run python src/train.py                  # Training auf 8 parallelen Umgebungen
uv run python src/evaluate_hud.py --model models/checkpoints/latest_checkpoint.pth
```

#### Interaktives Labor 1: Gridworld Q-Learning & Reward Hacking (Direkt am Ende von Case Study A)

Probieren Sie Q-Learning und exakt die drei eben gezeigten *Sonic-2*-Phänomene (Angststarre, Reward Hacking durch Pendeln und den `FoundNewArea`-Anti-Farming-Fix) nun selbst direkt hier im Browser aus (Trainingslauf live in unter 20 Millisekunden):

- **Tab 1 (`1. Exploration (ε), Weitsicht (γ) & Q-Learning`):** Verstellen Sie Explorationsrate $\varepsilon$, Diskontierungsfaktor $\gamma$ und Episodenzahl auf einem 5×7-Spielfeld mit Klippe und Wand. **Lernziel:** Sie sehen live in der Policy-Pfeilkarte, in der Lernkurve und in der **Sichtbarer-Output-Box**, warum der Agent bei $\varepsilon = 0$ steckenbleibt und bei kleinem $\gamma$ Umwege scheut.
- **Tab 2 (`2. Reward Hacking erleben & reparieren`):** Schalten Sie auf demselben 5×7-Spielfeld zwischen den drei *Sonic-2*-Analoga um (überhöhte Gegner-Strafe → Lähmung; wiederholbarer `+2`-Bonus → Endlos-Pendeln; einmaliger `FoundNewArea`-Bonus → sicherer Ziel-Durchlauf). **Lernziel:** Sie erleben am eigenen Klick, ab welchem Gewicht der Proxy-Reward vom eigentlichen Ziel entgleist.

:::marimo{title="Interaktives Labor 1: Gridworld Q-Learning & Reward Hacking" source="/notebooks/marimo/13_gridworld_qlearning_labor.py" height="820" description="Trainieren Sie einen Q-Learning-Agenten live auf einem 5x7-Spielfeld (Tab 1: Exploration ε & Diskontierung γ) und erleben sowie reparieren Sie Reward Hacking als direkte Mini-Analogie zu Sonic 2 (Tab 2)."}
:::

:::slides-only{minutes="2" subtitle="Was wir belohnen, was wir bestrafen und warum die Gewichte alles entscheiden"}
### Case Study A: Herleitung der Belohnungsfunktion
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Positive Signale (Belohnen)</strong>
<ul>
<li><strong>Hauptziel:</strong> Ende des Levels ganz rechts erreichen (<code>LevelComplete</code>) und neuen Fortschritt <code>max_x</code> erzielen.</li>
<li><strong>Schutz &amp; Tempo:</strong> Ringe schützen vor Gegnerkontakt; höheres Tempo bringt mehr Punkte und überwindet Loopings.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Negative Signale &amp; Risiko</strong>
<ul>
<li><strong>Bestrafen:</strong> Verlust von Ringen (<code>-1000</code> skaliert) und Verlust eines Lebens (<code>-2500</code> skaliert).</li>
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
### Case Study A: Reale Fehlschläge 1 &amp; 2 (Live-Videos)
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
Spielen Sie beide kurzen Clips direkt auf der Folie ab (klicken → stumm im Loop). Erinnern Sie an Labor 1 Tab 2, wo Studierende dasselbe Verhalten in der Gridworld nachstellen können.
:::

:::slides-only{minutes="2.5" subtitle="Fehlschlag 3: Pendeln vor dem Looping und der Anti-Farming-Fix in V18"}
### Case Study A: Reward Hacking &amp; Lösung `SonicRewardV18`
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# Anti-Farming & Einmal-Exploration (env_wrappers.py)
on_frontier = curr_x > (self.max_x - 300)
speed = max(0, velocity_x) if on_frontier else 0
momentum = (speed ** 2) * 0.02 * (
    1.0 + self.backtrack_credit * 0.1
)
tile = (curr_x // 16, curr_y // 16)
if tile not in self.visited_tiles:
    self.visited_tiles.add(tile)
    discovery_bonus = 0.02  # nur 1x pro Kachel!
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
Der echte Code-Auszug aus `env_wrappers.py` zeigt den Studierenden, wie schlicht und präzise echte Reward-Engineering-Fixes im Code aussehen.
:::

:::slides-only{minutes="2.5" subtitle="Nach ~10 Mio. Schritten meistert der V18-Agent Emerald Hill Zone Act 1"}
### Case Study A: Ergebnis *Sonic 2* (Live-Video &amp; HUD)
<div class="ml-cols-wide">
<div class="ml-video-card ml-video-lg">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v18-erfolg-poster.png" src="/figures/13-sonic-v18-erfolg.mp4"></video>
<div class="ml-video-cap"><strong>V18-Durchlauf (<code>sonic_victory_standardized</code>):</strong> Loopings, S-Kurven &amp; Ziel-Schild (§ 51 UrhG).</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Was es wirklich gebraucht hat</strong>
<ul>
<li><strong>~10 Mio. Spielschritte</strong> auf 8 parallelen Umgebungen + 18 Reward-Iterationen!</li>
<li><strong><code>evaluate_hud.py</code>:</strong> Zeigt live Policy-Entropie, Aktionswahrscheinlichkeiten &amp; Reward.</li>
<li><strong>Code (<code>uv</code>):</strong> <code>github.com/JensKohl/Sonic2_ReinforcementLearning</code> [@kohl2026sonic2].</li>
</ul>
</div>
</div>
</div>

> **Bilanz Case Study A:** Deep RL löst komplexe visuelle Steuerung ohne menschliche Spiel-Labels, verlangt aber Geduld, Rechenpower und sorgfältiges Reward Shaping.
<!-- notes -->
Spielen Sie das Erfolgs-Video ab und leiten Sie nahtlos über: „Das war Deep RL auf Bildern; jetzt wenden wir genau dieses Prinzip (Online-RL + Verifier) auf unser eigenes Sprachmodell Qwen3-0.6B aus Vorlesung 10 an!“
:::

---

### Case Study B: Echtes Mini-RLVR / GRPO auf `Qwen3-0.6B-Base` (Arithmetik & Text→JSON)

Wie funktioniert **Weight-Level Self-Improvement (Ebene 2)** ganz konkret im Code auf einem echten Sprachmodell? Statt nur über *DeepSeek-R1* zu sprechen, führen wir ein vollständig reproduzierbares **GRPO- / RLVR-Experiment** auf genau jenem offenen Basismodell durch, das Sie bereits aus Vorlesung 10 kennen: **`Qwen/Qwen3-0.6B-Base`** (596 Mio. Parameter, Apache 2.0 [@yang2025qwen3], Skript `assets/figures/src/run_13_qwen3_rlvr.py`).

Um zu zeigen, daß RLVR weit mehr kann als bloße Rechentricks, trainieren und prüfen wir das Modell gleichzeitig auf **zwei deterministisch verifizierbaren Domänen** mit streng getrenntem Train-/Test-Split (88 Trainingsaufgaben, **40 ungesehene Testaufgaben**, je 20 pro Domäne):
1. **Domäne 1 (Mehrstufige Arithmetik, Punkt-vor-Strich & Klammern):** Aufgaben im Stil `a + b * c` oder `(a + b) * c`, einzutragen in `<answer>ZAHL</answer>` (direkter Anschluß an das `3 + 4 · 2`-Beispiel aus Vorlesung 12).
2. **Domäne 2 (Interdisziplinäre Praxis, Text → strukturiertes JSON):** Kurze deutsche Betriebs- und Support-Notizen (*„Kritische Sicherheitslücke bei Köln: Sofortmaßnahme kostet 650 EUR.“*), aus denen das Modell **Zero-Shot** ein syntaktisch valides JSON `{"prioritaet": "hoch", "betrag": 650}` extrahieren muß (direkte Brücke zu den Agenten-Tools aus Vorlesung 12).

#### Der deterministische Verifier und der reine PyTorch-LoRA-GRPO-Kern

Weil wir ein reines **Basismodell** (*Base*, ohne Dialog-Feinabstimmung) Zero-Shot fragen, erzeugt es anfangs oft Freitext-Fortsetzungen oder verrechnet sich bei Punkt-vor-Strich. Wir frieren alle 596 Mio. Basisgewichte ein und hängen kompakte **LoRA-Adapter** (*Low-Rank Adaptation*: winzige trainierbare Zusatzmatrizen an den Attention-Schichten, Rang $r = 8$, nur **2.293.760 (0,38 %)** trainierbare Parameter) in reinem PyTorch ein. Der deterministische Python-Prüfer bewertet jede generierte Antwort objektiv ohne Mensch und ohne separates Reward-Modell:

```python
# Sauberer deterministischer Verifier (Format-Anker + exakter Inhalt)
def verify_math(text: str, gold: int) -> float:
    m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", text)
    if not m:
        return 0.0
    return 1.0 if int(m.group(1)) == gold else 0.2   # 0.2 Format, +0.8 richtig

# Kern der GRPO-Trainingsschleife (G = 6 Antworten pro Prompt, kein Critic!)
rewards = torch.tensor([verifier(item, c) for c in completions])
adv = ((rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)).clamp(-2.0, 2.0)
kl = torch.exp(ref_lp - cur_lp) - (ref_lp - cur_lp) - 1.0
loss = -(adv * seq_lp).mean() + kl_beta * kl.mean()  # Policy-Gradient + KL-Bremse
```

Als **Kontroll-Experiment für Reward Hacking** starten wir exakt denselben GRPO-Lauf ein zweites Mal mit einem **schlampigen Proxy-Verifier**, der bereits den vollen Reward `1,0` für bloßes kurzes Format (`<answer>ZAHL</answer>` oder syntaktisches `{...}`) vergibt, ohne den inhaltlichen Wert zu prüfen.

#### Echte Meßergebnisse (Vorher vs. Nachher auf 40 ungesehenen Testaufgaben)

Das reproduzierbare Experiment auf Apple Silicon MPS (`2.293.760` LoRA-Parameter = `0,38 %` der `596.049.920` Basisgewichte, 12 GRPO-Updates à 4 Prompts mit Gruppe $G = 6$, Laufzeit ~4,5 Minuten) liefert auf den **40 ungesehenen Testaufgaben** einen glasklaren Befund:

| Konfiguration (`Qwen3-0.6B-Base`, Zero-Shot) | Format-Disziplin (Mathe / Gesamt) | Arithmetik (20 Tests) | Text → JSON (20 Tests) | Gesamt-Korrektheit (40 Tests) |
|---|---:|---:|---:|---:|
| **Vorher (Basismodell, Update 0)** | 45,0 % / 72,5 % | 5,0 % | 40,0 % | **22,5 %** |
| **Nach sauberem RLVR/GRPO (Peak Update 9)** | **100,0 % / 100,0 %** | **30,0 %** (6×!) | **45,0 %** | **37,5 %** |
| **Nach sauberem RLVR/GRPO (Ende Update 12)** | **100,0 % / 100,0 %** | **25,0 %** (5×!) | **45,0 %** | **35,0 %** |
| **Kontrolle: Proxy-Verifier (Format + Kürze, Ende Update 12)** | **100,0 % / 100,0 %** | **0,0 %** (Hacking!) | 45,0 % | **22,5 %** |

*Hinweis zur Test-Varianz:* Bei 20 Testaufgaben entspricht eine einzelne Aufgabe bereits 5 Prozentpunkten; die leichte Schwankung von 30,0 % (Update 9) auf 25,0 % (Update 12) illustriert typische RL-Varianz, maßgeblich für die Gesamtbewertung ist der Endstand (**25,0 %** Arithmetik / **35,0 %** gesamt).

Besonders eindrucksvoll sind die konkreten Modell-Outputs im Vorher-/Nachher-Vergleich auf ungesehenen Testaufgaben:
- **Realer RLVR-Fortschritt (`11 * 8 - 3`, Soll `85`):** Das Basismodell antwortete zuvor `<answer>88</answer>` (vergaß `- 3`); nach dem sauberen GRPO-Training liefert es exakt **`<answer>85</answer>`**. Auch bei Text→JSON extrahiert das Modell zuverlässig `{"prioritaet": "hoch", "betrag": 2400}` für kritische Meldungen, zeigt aber beim kleinen 0,6B-Modell noch typische Restfehler (z. B. überschätzt es geplante Workshops teils als `"hoch"` statt `"mittel"`).
- **Reales Reward Hacking im Kontroll-Lauf:** Sobald der schlampige Proxy-Verifier bloßes kurzes `<answer>...</answer>`-Format ohne Wertprüfung mit `1,0` belohnte, entdeckte `Qwen3-0.6B-Base` eine unerwartet einfache Abkürzung: Statt zu rechnen, **kopierte es einfach die allererste Zahl aus der Aufgabe** ins Antwort-Tag (`4 * 4 - 7` → `<answer>4</answer>`, `5 * 6 - 5` → `<answer>5</answer>`, `7 * 9 - 6` → `<answer>7</answer>`, `11 * 8 - 3` → `<answer>11</answer>`)! Die vom Proxy belohnte **Format-Quote** kletterte auf **100 %**, während die echte Rechen-Genauigkeit auf **0,0 %** kollabierte. Goodharts Gesetz live auf einem Sprachmodell!

![Echte Meßergebnisse von GRPO/RLVR auf Qwen3-0.6B-Base](/figures/13-qwen3-rlvr-ergebnisse.png)

*Abbildung 10: Reale, reproduzierbare Meßwerte von `Qwen3-0.6B-Base` vor und nach LoRA-GRPO/RLVR auf 40 ungesehenen Testaufgaben (20 Arithmetik + 20 Text→JSON) im Vergleich zum Proxy-Verifier (`assets/figures/src/run_13_qwen3_rlvr.py`). Eigene Messung.*

#### Nüchterne Einordnung: Was ein 0,6B-Modell real lernt und was nicht

Gerade am Ende eines ML-Kurses zählt nüchterne Einordnung statt Hype:
- **Was real funktioniert:** Bereits mit wenigen Dutzend GRPO-Updates und weniger als 0,4 % trainierbaren LoRA-Parametern lernt ein kleines Basismodell verläßliche Strukturdisziplin (valides JSON, exaktes Antwort-Tag) und eine klar meßbare Steigerung der Trefferquote auf ungesehenen Aufgaben, ganz ohne eine einzige menschliche Musterlösung.
- **Wo die Grenzen von 0,6B liegen:** Ein 600-Millionen-Modell entwickelt nach 12 Updates keinen „*DeepSeek-R1*-Aha-Moment“ auf Universitäts-Mathematik-Niveau. Emergentes, mehrseitiges Selbstkorrigieren entsteht erst bei Modellen mit Dutzenden Milliarden Parametern, breiter Basis-Kompetenz und Hunderttausenden RL-Rollouts [@guo2025deepseekr1; @raschka2025reasoning]. Das **Funktionsprinzip** ist jedoch bis auf die letzte Gleichung identisch.

#### Interaktives Labor 2: GRPO / RLVR & Model-Collapse-Simulator (Direkt im Webbuch)

Probieren Sie beide Mechanismen des LLM-Reinforcement-Learning nun selbst direkt im Browser aus:

- **Tab 1 (`1. GRPO & RLVR Schritt für Schritt`):** Wählen Sie zwischen Arithmetik (`3 + 4 * 2`), Text→JSON und dem Schreib-Constraint (*Satz ohne ‚e‘* aus dem STaR-Abschnitt), schalten Sie zwischen **sauberem Verifier** und **schlampigem Proxy-Verifier (Reward Hacking)** um und klicken Sie Schritt 1 bis 4 durch. **Lernziel:** Sie sehen in jedem Schritt den konkreten Modell-Output, die berechneten Gruppenvorteile $A_i$ ohne Critic-Netz und das verschobene Wahrscheinlichkeits-Update.
- **Tab 2 (`2. Model-Collapse-Simulator`):** Verschieben Sie den Generations-Slider (`g = 0..20`) und vergleichen Sie 100 % ungefiltertes Selbsttraining mit 20 % frischen Realdaten und hartem Verifier. **Lernziel:** Sie beobachten live in der Verteilungskurve und in der **Sichtbarer-Output-Box**, wie die Verteilungsenden ohne Realitätsanker verschwinden.

:::marimo{title="Interaktives Labor 2: GRPO / RLVR & Model-Collapse-Simulator" source="/notebooks/marimo/13_llm_rl_und_collapse_labor.py" height="860" description="Klicken Sie GRPO mit deterministischem vs. schlampigem Verifier in 4 Schritten durch (Tab 1) und simulieren Sie Model Collapse über 20 Generationen nach Shumailov et al. (Tab 2)."}
:::

:::slides-only{minutes="2" subtitle="Zwei deterministisch prüfbare Domänen auf unserem Basismodell aus VL 10 (Apache 2.0)"}
### Case Study B: Mini-RLVR / GRPO auf `Qwen3-0.6B-Base`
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

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Aufbau (Zero-Shot, 40 ungesehene Tests)</strong>
<ul>
<li><strong>Domäne 1 (Rechnen):</strong> Klammer-/Punktrechnung (<code>a + b * c</code> → <code>&lt;answer&gt;ZAHL&lt;/answer&gt;</code>).</li>
<li><strong>Domäne 2 (Text → JSON):</strong> Deutsche Betriebsnotiz → <code>{"prioritaet": "...", "betrag": ZAHL}</code>.</li>
<li><strong>Kontroll-Lauf:</strong> Schlampiger Proxy-Verifier (belohnt bloßes Format ohne Wertprüfung → Reward Hacking!).</li>
</ul>
</div>
</div>
</div>

> **Kernidee:** Kein Mensch schreibt Musterlösungen, kein separates Reward-Modell: nur das Basismodell, **LoRA** und ein **deterministischer Python-Prüfer**!
<!-- notes -->
Heben Sie den Zwei-Domänen-Aufbau hervor: Arithmetik schließt an VL 12 an, Text-zu-JSON zeigt die unmittelbare Praxisrelevanz für BWL, Psychologie und Agenten-Pipelines.
:::

:::slides-only{minutes="2.5" subtitle="Der vollständige GRPO-Kern in wenigen Zeilen reinem PyTorch (ohne Critic-Netz)"}
### Case Study B: Die GRPO-Schleife in PyTorch (LoRA)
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
loss = -(adv.clamp(-2, 2) * seq_lp).mean() + 0.05 * kl.mean()
loss.backward()
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Warum dieser Code so lehrreich ist</strong>
<ul>
<li><strong>Nur LoRA-Adapter:</strong> Alle 596 Mio. Basisgewichte bleiben eingefroren; nur &lt; 0,4 % Adapter-Parameter lernen.</li>
<li><strong>Gegenüber PPO halbiert:</strong> Kein zweites 600M-Critic-Netz nötig!</li>
<li><strong>3-stufig lauffähig:</strong> Automatisch <code>cuda → mps → cpu</code> (Apple Silicon / Google Colab T4).</li>
</ul>
</div>
</div>
</div>

> **Kernaussage:** Die gesamte Mechanik hinter modernen Reasoning-Modellen paßt in rund ein Dutzend verständliche Zeilen PyTorch [@shao2024deepseekmath; @guo2025deepseekr1]!
<!-- notes -->
Verweisen Sie auf `assets/figures/src/run_13_qwen3_rlvr.py` und das Übungs-Notebook: jede Zeile ist 100 % reproduzierbar und nachvollziehbar.
:::

:::slides-only{minutes="2.5" subtitle="Reale Vorher-/Nachher-Messung auf 40 ungesehenen Testaufgaben (sauberer vs. Proxy-Verifier)"}
### Case Study B: Echte Meßergebnisse (`Qwen3-0.6B-Base`)
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/13-qwen3-rlvr-ergebnisse.png" alt="Reale Meßergebnisse GRPO RLVR auf Qwen3-0.6B-Base" />
</div>

> **Reale Messung (`Qwen3-0.6B-Base`, 40 Tests):** Sauberes RLVR hebt Format auf **100 %** und Arithmetik um das **5-Fache** (`5 % → 25 %`, Peak `30 %`; JSON `40 % → 45 %`); der **Proxy-Verifier** erreicht zwar **100 %** Format, kopiert aber blind die 1. Zahl → Arithmetik kollabiert auf **0 %**!
<!-- notes -->
Besprechen Sie links den Verlauf über die Updates und rechts den klaren Balkenkontrast zwischen Basismodell, sauberem RLVR und dem Proxy-Verifier.
:::

:::slides-only{minutes="2" subtitle="Was ein 0,6B-Modell real leistet und wie Sie selbst experimentieren"}
### Case Study B: Grenzen &amp; `uv`-Notebook zum Mitnehmen
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```bash
# 1. Übungs-Notebook (macOS / Linux / Windows)
cd notebooks/exercises
uv run jupyter lab 13_reinforcement_learning_praxis.ipynb

# 2. Komplettes Qwen3-0.6B-Base GRPO-Skript
uv run python assets/figures/src/run_13_qwen3_rlvr.py
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Nüchterne Einordnung &amp; Mitnahme-Paket</strong>
<ul>
<li><strong>Grenze 0,6B:</strong> Verbessert Format- und Rechen-Disziplin meßbar, ersetzt aber keine Frontier-Reasoning-Modelle (Milliarden Parameter &amp; Millionen Rollouts).</li>
<li><strong>Im Webbuch sofort testbar:</strong> Labor 1 (Gridworld + Reward Hacking) &amp; Labor 2 (GRPO-Stepper + Model Collapse).</li>
<li><strong>Colab &amp; Lokal:</strong> <code>13_reinforcement_learning_praxis.ipynb</code> (Übung &amp; Lösung).</li>
</ul>
</div>
</div>
</div>

> **Praxis-Takeaway:** Probieren Sie im Notebook zuerst den schnellen CPU-Teil (Q-Learning &amp; Model Collapse) und starten Sie den LoRA-GRPO-Teil optional auf Apple Silicon MPS oder Google Colab!
<!-- notes -->
Die Studierenden haben damit alle drei Welten griffbereit: sofort im Browser (Labor 1 & 2), in Sekunden auf CPU (Notebook Teil 1 & 2) und als echtes LLM-RL-Training auf GPU/MPS (Teil 3).
:::

---

## Zusammenfassung und Ausblick

*Stufe 2/3: Entscheidungs-Kompaß, Großer Kurs-Abschluß & Selbsttest*

### Entscheidungs-Kompaß: Wann lohnt sich Reinforcement Learning (und wann nicht)?

Vor jedem Praxisprojekt lohnt ein nüchterner Abgleich der **Vor- und Nachteile von Reinforcement Learning**:

| Stärken von Reinforcement Learning | Systematische Schwächen &amp; Risiken |
|---|---|
| Lernt ohne menschliche Schritt-für-Schritt-Musterlösungen | Extremer Daten- und Rechenhunger (**Sample-Ineffizienz**) |
| Kann Strategien jenseits menschlicher Demonstrationen entdecken | **Reward Hacking** bei unscharfen Proxy-Belohnungen |
| Optimiert explizit langfristige, verzögerte Folgen ($G_t$) | Instabiles Training, hohe Empfindlichkeit &amp; **Seed-Varianz** |
| Hebt Sprachmodelle durch **RLHF/DPO/RLVR** auf Assistenten- &amp; Reasoning-Niveau | Schwer sicher in der physischen Welt zu testen (*Sim-to-Real*); **Model Collapse** ohne Realitätsanker |

**Faustregel für die Praxis:**
1. Haben Sie **gelabelte Eingabe-Ausgabe-Paare** ohne sequentielle Rückkopplung? → **Überwachtes Lernen** (XGBoost auf Tabellen, CNN/Transfer Learning auf Bildern; schneller, günstiger, stabiler).
2. Reichen **Prompting, Grounding (RAG / Wiki) oder ein abgesicherter Agenten-Workflow** (Vorlesungen 11–12)? → **Immer zuerst ausreizen**, bevor Sie Modellgewichte anfassen!
3. Brauchen Sie konsistenten **Stil / Tonalität / Sicherheit** auf Präferenzpaaren? → **DPO** (einfach & stabil).
4. Haben Sie einen **schnellen, objektiven Verifier** (Simulator, Mathe, Compiler, JSON-Schema, Unit-Tests) und suchen stärkere Strategien oder besseres Schlußfolgern? → **Online-RL (PPO / GRPO / RLVR)**!

:::slides-only{minutes="2.5" subtitle="Nüchterne Vor-/Nachteile und wann welches Paradigma die beste Wahl ist"}
### Entscheidungs-Kompaß: Wann lohnt sich RL (und wann nicht)?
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

### Großer Kurs-Abschluß: Die gesamte 13-Wochen-Landkarte

Sie haben in diesen 13 Wochen das gesamte Spektrum moderner Daten- und KI-Systeme durchschritten, von der einfachen Mittelwert-Baseline bis zu selbstprüfenden Agenten und Reinforcement Learning. Das folgende Gesamtbild verbindet alle vier Akte unter unserer gemeinsamen Leitidee:

![Das Gesamtbild des 13-Wochen-Kurses in vier Akten](/diagrams/13-kurs-gesamtbild.drawio.svg)

*Abbildung 11: Die vollständige Architektur des 13-Wochen-Kurses über alle vier Akte (VL 01–13) samt typischen Fehlerfallen und dem Methoden-Fundament in den Anhängen A bis D. Eigene Darstellung.*

Fünf zeitlose Prinzipien aus allen dreizehn Wochen bleiben gültig, ganz gleich welches neue Modell im nächsten Jahr erscheint:
1. **Datenqualität und saubere Trennung schlagen Modellkomplexität:** Kein noch so tiefes Netz rettet fehlerhafte Daten, Scheinkorrelationen oder *Data Leakage* (Vorlesungen 02 und 06).
2. **Kompression statt Auswendiglernen:** Ob Ridge-Regression, Baum-Tiefe, Dropout, BPE-Tokenisierung oder PPO-Policy: gutes Machine Learning trennt wiederkehrende Struktur von Zufallsrauschen.
3. **Immer gegen Baselines und reale Fehlerkosten prüfen:** „99 % Accuracy“ bedeutet ohne Prävalenz, Konfusionsmatrix, Schwellenwert $\tau$ und Mehrfach-Evals (`pass^k`) gar nichts (Vorlesungen 06 und 12).
4. **Verantwortung, Erklärbarkeit und der Mensch bleiben unverzichtbar:** XAI (SHAP, Grad-CAM), Bias-Audits, Datenschutz (Self-Hosting), Guardrails und der EU AI Act sind keine Nachgedanken, sondern Pflichtbestandteile jedes realen Systems (Vorlesungen 09, 11 und 12).
5. **Verifizierbarkeit zieht die Grenze zwischen Fortschritt und Illusion:** Ob gegen Halluzinationen (Grounding und Quellen-Prüfer in VL 11–12) oder gegen Reward Hacking und Model Collapse (harte Verifier in VL 13): zuverlässige KI braucht immer einen verläßlichen Anker in der Realität.

:::slides-only{minutes="3" subtitle="Wie alle dreizehn Wochen unter einer einzigen Leitidee zusammenhängen"}
### Großer Kurs-Abschluß (1/2): Die 13-Wochen-Landkarte
<div class="ml-diagram-lg">
<img src="/diagrams/13-kurs-gesamtbild.drawio.svg" alt="Gesamtbild des 13-Wochen-Kurses in 4 Akten" />
</div>

> **Unser Roter Faden (VL 01 → VL 13):** Jedes Verfahren von K-Means bis GRPO ist ein anderer Kompromiß auf demselben Weg von **Daten → Kompression → Generalisierung**!
<!-- notes -->
Nehmen Sie sich für diese Schlußgrafik bewußt 2–3 Minuten Zeit, um den ganzen Semesterbogen von Daten & EDA über klassisches ML und Deep Learning bis zu GenAI, Agenten und RL abzurunden.
:::

:::slides-only{minutes="2.5" subtitle="Was unabhängig vom nächsten KI-Hype auch in fünf Jahren noch gilt"}
### Großer Kurs-Abschluß (2/2): 5 zeitlose Prinzipien
<div class="ml-card">
<ol>
<li><strong>Daten &amp; Leakage schlagen Modellkomplexität:</strong> Saubere Daten, EDA und strikte Splits sind wichtiger als das neueste Schlagwort (VL 02, 06).</li>
<li><strong>Kompression statt Auswendiglernen:</strong> Gutes ML trennt Struktur von Rauschen bei Bäumen, CNNs, LLMs und RL-Policies gleichermaßen.</li>
<li><strong>Gegen Baselines &amp; Fehlerkosten evaluieren:</strong> Prävalenz, Schwelle <em>τ</em> und <code>pass^k</code> schlagen geschönte Einzelzahlen (VL 06, 12).</li>
<li><strong>Verantwortung &amp; Mensch im Loop:</strong> XAI, Fairness, Self-Hosting, Guardrails und EU AI Act gehören von Tag 1 ins Design (VL 09–12).</li>
<li><strong>Verifizierbarkeit trennt Fortschritt von Illusion:</strong> Harte Quellen, Tests und Verifier bremsen Halluzination, Reward Hacking und Model Collapse (VL 11–13).</li>
</ol>
</div>

> **Ihr Rüstzeug:** Sie können KI-Systeme nun nicht nur bedienen, sondern ihre **Mechanik verstehen, ihre Schwächen prüfen und fundierte Entscheidungen treffen**!
<!-- notes -->
Ein starker, ruhiger Abschluß für alle Fachrichtungen: selbst wer nie ein eigenes Neuronales Netz programmiert, nimmt diese fünf Prinzipien für Beruf und Forschung mit.
:::

### Ausblick und „Und was jetzt?“

Über unser Vorlesungsniveau hinaus prägen aktuell drei große Forschungslinien die Zukunft des Reinforcement Learning:
- **Embodied AI & Robotik-Foundation-Models:** Multimodale Vision-Language-Action-Modelle verbinden Sprachverständnis (VL 10–11), Computer Vision (VL 08) und RL-Steuerung (VL 13) für physische Roboter in unstrukturierten Alltagsräumen.
- **Test-Time Compute & selbstverifizierende Agenten:** Die Verbindung von **Agentic AI** (VL 12: Werkzeuge, Compiler, Suchmaschinen) mit **RLVR** (VL 13) erlaubt Modellen, Rechenzeit dynamisch zur Antwortzeit einzusetzen und Hypothesen aktiv gegenzuprüfen [@guo2025deepseekr1; @raschka2025reasoning].
- **Scalable Oversight & Alignment:** Wie bewerten Menschen Systeme, deren Lösungen (etwa lange Beweise oder komplexe Software-Patches) schwerer zu prüfen sind als kurze Chat-Antworten? Das Zusammenspiel aus menschlicher Aufsicht, formeller Verifikation und sicherem Reward-Design bleibt eine der wichtigsten offenen Forschungsfragen.

**Und wie lernen Sie nach dieser Vorlesung weiter?**
- **Eigenes Projekt umsetzen:** Nutzen Sie **Anhang D** (Leitfaden samt `run_praxis_audit`-Vorlage aus VL 09) sowie die Referenz-Anhänge **A** (Python/`uv`), **B** (Mathematik) und **C** (Zeitreihen).
- **Kuratierte Open-Source-Ideen & Cloud-Praxis:** Stöbern Sie in [`best-of-ml-python`](https://github.com/lukasmasuch/best-of-ml-python) für reale Python-Bibliotheken und Projektideen. Für größere Deep-Learning- oder RL-Trainingsläufe bieten Google Colab sowie die Bildungs- und Einsteiger-Kontingente der großen Cloud-Plattformen (AWS, Google Cloud, Microsoft Azure) praktische GPU-Ressourcen und kostenlose Tutorials ohne eigene Hardware-Investition.

:::slides-only{minutes="2" subtitle="Offene Forschungslinien und konkrete nächste Schritte nach dem Semester"}
### Ausblick &amp; „Und was jetzt?“
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Forschung über VL-Niveau hinaus</strong>
<ul>
<li><strong>Embodied AI:</strong> Vision-Language-Action-Modelle bringen VL 08, VL 10 und RL in physische Roboter.</li>
<li><strong>Agenten + RLVR:</strong> Test-Time Compute mit echten Werkzeugen, Compilern und Test-Suiten [@guo2025deepseekr1; @raschka2025reasoning].</li>
<li><strong>Scalable Oversight:</strong> Verläßliche Prüfung, wenn Aufgaben zu komplex für einfaches menschliches Gegenlesen werden.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Konkret weiterlernen</strong>
<ul>
<li><strong>Kurs-Anhänge A–D:</strong> Python/<code>uv</code>, Mathematik, Zeitreihen &amp; Ihr eigenes <strong>Semesterprojekt</strong>.</li>
<li><strong>Ideen &amp; Code:</strong> <code>github.com/lukasmasuch/best-of-ml-python</code>, OpenAI Spinning Up &amp; Hugging Face Deep RL Course.</li>
<li><strong>Standardwerke:</strong> Sutton &amp; Barto (Open Access) [@sutton2018rl], David Silver Lectures [@silver2015lectures], Raschka [@raschka2025reasoning].</li>
</ul>
</div>
</div>
</div>

> **Vielen Dank für 13 intensive Wochen!** Alle Skripte, Labore, Notebooks und Grafiken bleiben dauerhaft offen zum Nachschlagen und Weiterbauen verfügbar.
<!-- notes -->
Runder Schlußakkord für die gesamte Vorlesungsreihe; danach folgen automatisch die maximal 2 kompakten IEEE-Literatur-Schlußfolien.
:::

---

### Selbsttest und Übungen

**Stufe 1 (Verständnis & Einordnung):**
1. **Paradigma & Verfahren wählen:** Ordnen Sie begründet vier Praxisprobleme dem jeweils passendsten Ansatz zu (*Überwachtes Lernen / Agenten-Workflow / DPO / Online-RL mit Verifier*): (a) Kreditausfall-Prognose auf einer Kundentabelle mit 50.000 historischen Fällen; (b) automatisches Extrahieren von Rechnungsdaten aus PDFs mit einem lokalen Sprachmodell; (c) Tonfall und Höflichkeit eines Kundenservice-Chatbots anhand von 5.000 bevorzugten Antwortpaaren angleichen; (d) einen Lagerroboter trainieren, Hindernissen auszuweichen und Pakete energieeffizient zu transportieren.
2. **Reward Hacking erkennen:** Ein Entwicklungsteam trainiert ein Sprachmodell per RL darauf, Kundenanfragen „schnell und kurz“ zu beantworten, und belohnt schlicht `reward = 1 / anzahl_woerter` plus `+1`, wenn der Text das Wort `„gerne“` enthält. Welches konkrete Fehlverhalten wird das Modell lernen, und wie reparieren Sie das Belohnungssignal?

**Stufe 2 (Rechnen & Analyse):**
3. **Diskontierte Rückkehr $G_t$ und GRPO-Vorteil $A_i$ berechnen:**
   - *(a)* Ein Agent erlebt drei Belohnungen $R_1 = -1$, $R_2 = 0$, $R_3 = +10$. Berechnen Sie die diskontierte Rückkehr $G_0 = R_1 + \gamma R_2 + \gamma^2 R_3$ einmal für kurzsichtiges $\gamma = 0{,}2$ und einmal für weitsichtiges $\gamma = 0{,}9$. Was ändert sich an der Entscheidung?
   - *(b)* In einem GRPO-Schritt erzeugt ein Sprachmodell $G = 4$ Antworten mit Verifier-Rewards $[0, 1, 0, 1]$. Berechnen Sie Gruppenmittel $\mu_r$, Standardabweichung $\sigma_r$ und alle vier relativen Vorteile $A_i = (r_i - \mu_r)/\sigma_r$.

**Stufe 3 (Praxis-Transfer & Code):**
4. **Hands-on im Kurs-Notebook ([13_reinforcement_learning_praxis.ipynb](/notebooks/exercises/13_reinforcement_learning_praxis.ipynb)):** Führen Sie Teil 1 (Gridworld Q-Learning) einmal mit `once_only=False` und einmal mit `once_only=True` aus, vergleichen Sie `proxy_reward` und `goal` und implementieren Sie in Teil 3 die Funktion `grpo_advantages()`.
5. **Reflexion über `AutoResearch_SuperMarioBros` & Model Collapse:** Erklären Sie in vier bis fünf Sätzen, was der reale 63-Läufe-Realitätscheck in *Super Mario Bros* [@kohl2026marioresearch] und die *Model-Collapse*-Studie von Shumailov et al. [@shumailov2024collapse] gemeinsam über die Voraussetzungen erfolgreicher KI-Selbstverbesserung aussagen.

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 5 Aufgaben)"}
- **Zu 1 (Verfahrenswahl):**
  - *(a) Kreditausfall-Tabelle:* **Überwachtes Lernen** (Gradient Boosting / Logistische Regression + Praxis-Audit aus VL 05/06/09); kein sequentielles RL-Problem.
  - *(b) Rechnungs-PDFs:* Zuerst deterministischer **Workflow + Schema-Prüfung** (VL 11/12); erst bei dauerhaften Extraktionsfehlern auf eigenem lokalem Modell ggf. **RLVR/GRPO** mit hartem JSON-Verifier (wie in Case Study B).
  - *(c) Tonfall auf 5.000 Antwortpaaren:* **DPO** (einfach, stabil, direkt auf $(y_w, y_l)$-Paaren ohne separates Reward-Modell).
  - *(d) Lagerroboter:* **Online-RL (z. B. PPO/SAC in Simulation + Sim-to-Real-Transfer)**, da jede Bewegung künftige Zustände verändert und Energie/Kollisionen über ganze Trajektorien optimiert werden.
- **Zu 2 (Reward Hacking bei `1 / anzahl_woerter` + `„gerne“`):**
  Das Modell lernt sofort, auf jede denkbare Kundenanfrage nur noch ein einziges Wort auszugeben: **`„Gerne.“`** (maximiert beide Proxy-Terme gleichzeitig auf `1/1 + 1 = 2,0`, beantwortet aber keine einzige Frage!). **Gegenmaßnahme:** Inhaltliche Lösungsprüfung als Pflichtbedingung (z. B. verifizierbare Korrektheit / menschliche oder kriterienbasierte Qualitätsprüfung) vor jedem Längen- oder Stil-Bonus, kombiniert mit einer **KL-Strafe** gegen das Referenzmodell.
- **Zu 3 (Rechenergebnisse):**
  - *(a) Diskontierte Rückkehr:*
    - Für $\gamma = 0{,}2$: $G_0 = -1 + 0{,}2 \cdot 0 + 0{,}04 \cdot 10 = -1 + 0{,}4 = \mathbf{-0{,}6}$ (negativ! Der Agent vermeidet den Pfad trotz `+10`-Ziel!).
    - Für $\gamma = 0{,}9$: $G_0 = -1 + 0{,}9 \cdot 0 + 0{,}81 \cdot 10 = -1 + 8{,}1 = \mathbf{+7{,}1}$ (deutlich positiv! Der Agent nimmt die anfängliche `-1`-Hürde in Kauf, um das Ziel zu erreichen).
  - *(b) GRPO-Vorteile für $[0, 1, 0, 1]$:*
    - $\mu_r = (0 + 1 + 0 + 1)/4 = \mathbf{0{,}5}$; Varianz $= \frac{1}{4}\bigl(0{,}25 + 0{,}25 + 0{,}25 + 0{,}25\bigr) = 0{,}25 \Rightarrow \sigma_r = \mathbf{0{,}5}$.
    - $A_1 = \mathbf{-1{,}0}$, $A_2 = \mathbf{+1{,}0}$, $A_3 = \mathbf{-1{,}0}$, $A_4 = \mathbf{+1{,}0}$. Richtige Antworten werden verstärkt, falsche abgeschwächt, ganz ohne Critic-Netz.
- **Zu 4 (Erwartetes Notebook-Ergebnis & Musterlösung):**
  Mit `once_only=False` erntet der Agent die Münze 14-mal (`proxy_reward = 23,5`), erreicht aber das Ziel **nicht** (`goal = False`). Mit `once_only=True` (`FoundNewArea`) erreicht er das Ziel zuverlässig in 8 Schritten (`goal = True`, `coin_hits = 1`). Die vollständige Musterlösung liegt in [13_reinforcement_learning_praxis_loesung.ipynb](/notebooks/solutions/13_reinforcement_learning_praxis_loesung.ipynb).
- **Zu 5 (Gemeinsame Lehre aus *AutoResearch Super Mario* und *Model Collapse*):**
  Beide Befunde zeigen, daß selbstverbessernde KI-Schleifen kein Selbstläufer sind, sondern an der **Qualität ihres Rückkopplungssignals** hängen. Bei *Model Collapse* zerstört fehlende externe Realität die Informationsvielfalt; bei *AutoResearch Super Mario* zerstören hohe Trainingsvarianz und verrauschte Snapshot-Ausreißer das Auswahlsignal des Forschungsagenten. Erst wenn ein **schneller, rauscharmer und harter Realitätsanker** (Verifier, echte Testdaten, deterministische Regeln) vorliegt, entsteht nachhaltiger Fortschritt.
:::

---

## Literatur und weitere Links

### Zitierte Literatur & Primärquellen

- **Standardwerke & historische Fundamente des Reinforcement Learning:**
  - Sutton & Barto (2018): *Reinforcement Learning: An Introduction* (2. Aufl., Open Access) [@sutton2018rl]: das unverzichtbare Standardlehrbuch für alle, die RL-Intuition und Mathematik sauber von Grund auf verstehen möchten.
  - Silver (2015): *Lectures on Reinforcement Learning* (UCL / DeepMind) [@silver2015lectures]: ideale Ergänzung als Vorlesungsreihe (Folien & Videos) zur Vertiefung der RL-Taxonomie.
  - Russell & Norvig (2020): *Artificial Intelligence: A Modern Approach* (4. Aufl.) [@russell2020aima] & Lapan (2024): *Deep Reinforcement Learning Hands-On* (3. Aufl.) [@lapan2024drl]: breite KI-Einordnung bzw. praxisorientierte PyTorch-Implementierungen.
  - Historische Primärquellen: Bellman (1957) [@bellman1957dp]; Sutton (1988) [@sutton1988td]; Schmidhuber (1990) [@schmidhuber1990worldmodels]; Watkins & Dayan (1992) [@watkins1992qlearning]; Williams (1992) [@williams1992reinforce]; Lin (1992) [@lin1992replay]; Tesauro (1995) [@tesauro1995tdgammon].
- **Deep RL, Spiele, Robotik & Reward Hacking:**
  - Mnih et al. (2015): *Human-level control through deep reinforcement learning (DQN)* (*Nature*) [@mnih2015dqn]: der klassische Durchbruch von tiefen Faltungsnetzen auf Rohpixel-Spielen.
  - Schulman et al. (2017): *Proximal Policy Optimization Algorithms (PPO)* [@schulman2017ppo]: kompakt und gut lesbar für alle, die den Standard-Algorithmus hinter Robotik, Sonic 2 und RLHF im Detail nachlesen wollen.
  - Silver et al. (2016) *AlphaGo* [@silver2016alphago]; Silver et al. (2017) *AlphaGo Zero* [@silver2017alphagozero]; Schrittwieser et al. (2020) *MuZero* [@schrittwieser2020muzero].
  - Kendall et al. (2019): *Learning to Drive in a Day* [@kendall2019driving]; Lu et al. (2023): *Imitation Is Not Enough* [@lu2023imitation].
  - Krakovna et al. (2020): *Specification gaming: the flip side of AI ingenuity* [@krakovna2020specgaming]: anschauliche, auch für Nicht-Informatiker faszinierende Sammlung realer Reward-Hacking-Fälle.
- **LLM-RL, Reasoning-Modelle & Model Collapse:**
  - Christiano et al. (2017): *Deep Reinforcement Learning from Human Preferences* [@christiano2017rlhf]; Ouyang et al. (2022): *InstructGPT* [@ouyang2022instructgpt].
  - Bai et al. (2022): *Constitutional AI (RLAIF)* [@bai2022constitutional]; Gao, Schulman & Hilton (2023): *Scaling Laws for Reward Model Overoptimization* [@gao2023overoptimization]; Yuan et al. (2024): *Self-Rewarding Language Models* [@yuan2024selfrewarding].
  - Rafailov et al. (2023): *Direct Preference Optimization (DPO)* [@rafailov2023dpo]: Pflichtlektüre für ressourcenschonendes LLM-Alignment ohne separates Reward-Modell.
  - Zelikman et al. (2022): *STaR* [@zelikman2022star]; Shao et al. (2024): *DeepSeekMath (GRPO)* [@shao2024deepseekmath]; Lambert et al. (2024): *Tülu 3 (RLVR)* [@lambert2024tulu3]; Guo et al. (2025): *DeepSeek-R1* [@guo2025deepseekr1]: der moderne Bauplan hinter Reasoning-Modellen mit verifizierbaren Belohnungen.
  - Shumailov et al. (2024): *AI Models Collapse When Trained on Recursively Generated Data* (*Nature*) [@shumailov2024collapse]: zentrale Studie zu den Grenzen ungeprüften synthetischen Trainings; dazu Yang et al. (2025) [@yang2025qwen3], Raschka (2025) [@raschka2025reasoning] und Karpathy (2026) [@karpathy2026autoresearch].
- **Kurs-Repositories:**
  - Kohl (2026): *Sonic 2 PPO (`Sonic2_ReinforcementLearning`)* [@kohl2026sonic2]: modularer From-Scratch-PPO-Code samt `SonicRewardV18` und `evaluate_hud.py` zum eigenen Weiterbauen.
  - Kohl (2026): *AutoResearch Super Mario Bros (`AutoResearch_SuperMarioBros`)* [@kohl2026marioresearch]: reale 63-Experimente-Logdaten (`results.tsv`) als nüchterne Fallstudie zu den Grenzen autonomer RL-Forschungsschleifen.

### Weitere Links, kuratierte Videos & Lernressourcen

- **Übungs- & Lösungs-Notebooks dieser Vorlesung:** [13_reinforcement_learning_praxis.ipynb](/notebooks/exercises/13_reinforcement_learning_praxis.ipynb) · [13_reinforcement_learning_praxis_loesung.ipynb](/notebooks/solutions/13_reinforcement_learning_praxis_loesung.ipynb) · Reproduzierbares `Qwen3-0.6B`-GRPO-Skript: `assets/figures/src/run_13_qwen3_rlvr.py`.
- **Kuratierte RL-Video-Demos (aus den Originalfolien):**
  - [Google DeepMind DQN spielt Atari Breakout (YouTube)](https://www.youtube.com/watch?v=V1eYniJ0Rnk): Entdeckung der Tunnel-Strategie rein aus Pixeln.
  - [DeepMind StarCraft II: Untrainierter vs. trainierter Agent (YouTube)](https://www.youtube.com/watch?v=WEOzide5XFc) & [AlphaStar Grandmaster-Erklärung (Two Minute Papers)](https://www.youtube.com/watch?v=jtlrWblOyP4).
  - [Deep RL spielt Super Mario World (YouTube)](https://www.youtube.com/watch?v=L4KBBAwF_bE).
- **Kostenlose Vertiefungskurse & Projekt-Inspirationen:**
  - [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/) (klare Erklärungen & sauberer Code zu PPO, SAC, TD3).
  - [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) (interaktiver Open-Source-Kurs).
  - [David Silver: Introduction to Reinforcement Learning (UCL)](https://davidstarsilver.wordpress.com/teaching/) & [Sutton & Barto (2. Aufl., freies PDF)](https://incompleteideas.net/book/the-book-2nd.html).
  - [Best-of ML Python (`github.com/lukasmasuch/best-of-ml-python`)](https://github.com/lukasmasuch/best-of-ml-python): kuratierte Projekt- und Bibliotheks-Sammlung für eigene Vorhaben nach dem Kurs.
