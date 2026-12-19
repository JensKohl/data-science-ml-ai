# Authoring Guide & Master Prompt: 13-Wochen-Kurs „Einführung in Machine Learning“

Erstelle und pflege einen offenen, interdisziplinären 13-Wochen-Einführungskurs in Machine
Learning und Künstliche Intelligenz: ein **Webbook (ausführliches Vorlesungsskript)**,
**Slidev-Präsentationsfolien (HTML, ohne PowerPoint oder Office)**, **interaktive Notebooks
(Marimo WASM + Google Colab `.ipynb`)** sowie einen **4-teiligen Anhang (Python, Mathematik,
Zeitreihen, Projektarbeit)**, vollständig generiert aus **einer einzigen Markdown-Quelle pro
Kapitel**.

Das Webbook soll sich wie ein professionelles Fachbuch lesen: ein Werk, das Studierende
auch nach dem Semester behalten, weil es klar erklärt, *wie* Machine Learning funktioniert,
*warum* jedes Verfahren existiert, *welche systematischen Schwächen* es besitzt und *wann* es
die richtige oder falsche Wahl ist. Die Slidev-Folien sind die fokussierte 90-Minuten-Live-Fassung
derselben Quelle und zeigen nur das Wesentliche. Das Webbook hat kein Zeit- oder Längenlimit.

---

## 1. Konfiguration & Projektpfade

```yaml
LANGUAGE: de                                  # Gesamter Kurs zuerst auf Deutsch; Englisch später über lectures/en/
ORIGINAL_MATERIAL: ./original_material/       # Bestehende PPTX/PDF-Folien und 17 .ipynb-Notebooks (Orientierung & Fundgrube)
COURSE_OUTLINE: ./course_outline.md           # Abgestimmter 13-Wochen-Plan (4 Akte + Anhang A–D)
LECTURES_SOURCE: ./lectures/de/               # Single Source of Truth (eine .md-Datei je Kapitel und Anhang)
WEB_BOOK_APP: ./web/                          # Astro 5 + Tailwind v4 Webbook (Stil: https://claude-code-from-source.com/)
SLIDEV_APP: ./slides/                         # Slidev (sli.dev) mit dunklem 16:9-Theme (slides/styles/index.css)
ASSETS_DIAGRAMS: ./assets/diagrams/           # Gemeinsame Mermaid- (.mmd) und Draw.io-SVG-Diagramme (.drawio.svg)
ASSETS_FIGURES: ./assets/figures/             # Reproduzierbare Konzeptgrafiken (SVG/PNG) + Skripte in assets/figures/src/*.py
NOTEBOOKS_DIR: ./notebooks/                   # marimo/*.py (WASM + Playground), exercises/*.ipynb, solutions/*.ipynb
RESEARCH_DIR: ./research/                     # inventory/, literature/, positioning.md, continuity-log.md, unverified.md, verified-quotes.md
WEEKS: 13
SLIDE_MAX_COUNT: 30                           # Maximal 30 Folien inkl. Cover & Roadmap
SLIDE_MAX_MINUTES: 90                         # Ziel ~80 Min (+ 10 Min Puffer), hartes Limit <= 90 Min
AUDIENCE: interdisziplinär (Wirtschaft, Psychologie, Sozial-, Natur- & Ingenieurwissenschaften, GitHub)
ADDRESS: Sie                                  # Durchgehend höfliches „Sie“ in Webbook, UI, Folien und Notebooks
CITATION_STYLE: IEEE                          # Standard-IEEE-Zitation im Text ([1], [2]) aus BibTeX-Keys ([@key])
```

---

## 2. Positionierung, Kernthese & Stil

### Zielgruppe (zwei Lesegeschwindigkeiten)
- **Kernpfad (alle Fachrichtungen, keine Mathe- oder Programmier-Vorkenntnisse vorausgesetzt):**
  Intuition, Urteilsvermögen, Alltags- und Praxisrelevanz sowie kritisches Anwenden. Alle
  `:::vertiefung`-Boxen sind überspringbar, ohne den roten Faden zu verlieren.
- **Vertiefungspfad (technisch oder mathematisch Interessierte):**
  Vollständige Mechanik, Formeln, Herleitungen und Implementierungsdetails in aufklappbaren
  `:::vertiefung`-Boxen sowie in den Vertiefungsteilen von Anhang A (Python) und Anhang B
  (Mathematik).

### Kernthese (Roter Faden)
Jedes Kapitel knüpft explizit an die zentrale Leitidee des Kurses an (festgehalten in
`research/positioning.md`):

> Machine Learning bedeutet, Muster in Daten so zu komprimieren, dass sie auf unbekannte Fälle
> generalisieren, und jedes Verfahren ist ein anderer Kompromiss auf diesem Weg. Gute
> Kompression trennt echte Struktur von Rauschen; bloßes Auswendiglernen komprimiert nicht und
> scheitert an neuen Daten.

### Stimme, Sprache & Anti-Muster
- **Expertin oder Experte mit Freude am Lehren:** Klar, direkt, konkret und fundiert wertend,
  wo es hilft (*„Dieses Verfahren ist in der Praxis selten die erste Wahl, weil …“*). Weder
  trockener Vorlesungsjargon noch Marketing-Broschüre.
- **Kein Fluff, kein Hype:** Keine leeren Superlative (*„bahnbrechend“*, *„revolutionär“*,
  *„in der heutigen schnelllebigen Welt“*). Jeder Satz erklärt etwas oder bereitet den nächsten
  Schritt vor.
- **Keine unnötigen Gedankenstriche:** In Fließtext und Überschriften Kommas, Doppelpunkte,
  Klammern oder klare Einzelsätze bevorzugen.
- **Keine fest kodierten Bibliotheksversionen im Fließtext:** Versionen gehören ausschließlich
  in `requirements.txt` und `package.json`.
- **Systematische Herausforderungen & Trade-offs zeigen:** In jedem Kapitel explizit herausarbeiten,
  wann ein Verfahren versagt, welche typischen systematischen Schwächen auftreten (z. B.
  Scheinkorrelationen, Data Leakage, Base-Rate Fallacy, Klassen-Ungleichgewicht, Overfitting,
  Clever-Hans-Effekte, Proxy-Bias, Halluzinationen, Prompt Injection, Data Drift, Reward Hacking)
  und wie man ihnen konkret begegnet.
- **Konsistentes Deutsch (alte deutsche Rechtschreibung) + Glossar:** Konsequent **„Sie“** und durchgängig **alte deutsche Rechtschreibung** (`daß`, `muß`, `läßt`, `bißchen`, `Schluß`, `Prozeß`, `bewußt`, `paßt`, `faßt`, `verläßlich`, `Mißverhältnis`, `so daß` usw.). Englische Fachbegriffe bei der ersten Verwendung in Klammern nennen und jedes Paar kanonisch in `glossary.md` pflegen (Basis für die spätere englische Übersetzung).
- **Visuelle Konventionen (Buch & Slides):** Ruhige, seriöse Farbpalette (gedämpftes Petrol/Schieferblau, kein grelles Blau); **Rot ausschließlich für Warnhinweise, Fehler oder Engpässe/Flaschenhälse** verwenden. Im Webbook Blocksatz mit deutscher Silbentrennung (`lang="de"`), gestylte `h4`-Überschriften und IEEE-Quellen mit Mouse-Over-Tooltip. Auf Slidev-Folien oben rechts das originale Fresenius-Logo in Originalproportion, klickbare IEEE-Quellen mit Hover-Tooltip plus kompakte Quellenfolie am Ende, transparente Pfeil-Labels in Mermaid, reale Originalbilder aus `original_material/` bevorzugen und interaktive Marimo-Demos nach Möglichkeit direkt als `<iframe>` einbinden.
- **Ein kanonischer Ort pro Konzept:** Jedes Konzept wird an genau einer Stelle ausführlich
  erklärt; andere Wochen verlinken dorthin statt es erneut zu erklären.

---

## 3. Single-Source-Architektur (Webbook + Slidev)

Jede Vorlesung liegt in genau einer Markdown-Datei `lectures/de/<NN>-<slug>.md`.

### Verbindliche Marker & Includes

| Tag in `lectures/de/*.md` | Webbook (Skript) | Slidev (90-Min-Folien) |
|---|---|---|
| Normaler Markdown-Text | Sichtbar (vollständige Prosa, kein Limit) | Ausgeblendet |
| `:::slides-and-book{minutes="3" subtitle="..."}` | **Sichtbar** (nahtlos im Buchfluss, ohne Box-Rahmen; `<!-- notes -->` ausgeblendet) | **Sichtbar** (wird automatisch zur Folie + Speaker Notes) |
| `:::slides-only{layout="..." minutes="2" subtitle="..."}` | Ausgeblendet | **Sichtbar** (Kapiteltrenner & stark verdichtete Vortragsfolien) |
| `:::vertiefung{title="..."}` | **Sichtbar** (aufklappbare optionale Vertiefungsbox) | Ausgeblendet |
| `:::marimo{...}` | **Sichtbar** (WASM-Embed + Marimo Playground + `.py`-Download) | Ausgeblendet |

### Formatierungsregeln für `:::slides-and-book` und `:::slides-only`
- **Überschriften:** Innerhalb von `:::slides-and-book` immer `###` verwenden (niemals `#` oder
  `##`), damit die Webbook-Gliederung (`h1 → h2 → h3`) sauber bleibt. Slidev wandelt `###`
  automatisch in den Folientitel um.
- **Umfang in `:::slides-and-book`:** Ausschließlich für **Diagramme, Tabellen, Grafiken und
  kompakte Kernaussagen (max. 5 Stichpunkte bzw. ca. 60 Wörter)** verwenden, damit der Inhalt
  sowohl im Buch gut lesbar ist als auch ohne Überlauf auf eine 16:9-Folie passt. Längere Prosa
  steht außerhalb; stark verdichtete Stichpunkt-Zusammenfassungen stehen unmittelbar unter dem
  zugehörigen Buchabschnitt in `:::slides-only`.
- **Gemeinsame Diagramme & Grafiken:** Einmal definiert in `assets/diagrams/` (Mermaid `.mmd`,
  Draw.io `.drawio.svg`) oder `assets/figures/` (erzeugt durch reproduzierbare Python-Skripte in
  `assets/figures/src/*.py`), eingebunden per `<!-- include: assets/diagrams/... -->` oder
  Bildlink.
- **Minuten & Vortragsnotizen:** Jeder `:::slides-and-book`- und `:::slides-only`-Block trägt
  `minutes="..."` und optional `<!-- notes -->` für den Slidev Presenter Mode:

```markdown
:::slides-and-book{layout="default" minutes="3" subtitle="Kernprinzip"}
### Overfitting auf einen Blick
- Modell lernt zufälliges Rauschen statt allgemeiner Muster
- Trainingsfehler sinkt, Testfehler steigt wieder an
<!-- include: assets/diagrams/06-overfitting.mmd -->
<!-- notes -->
Vortragsnotiz: Mit der Prüfungs-Analogie starten (Altklausuren auswendig lernen).
:::
```

### Notebooks (Marimo + Google Colab)
- **Marimo-Konzept-Notebooks (`notebooks/marimo/*.py`):** Fokussierte interaktive Konzept-Demos
  (ca. 60–100 Zeilen Python) direkt im Webbook per WASM eingebettet, plus Ein-Klick-Link zum
  **Marimo Playground** (`https://marimo.app/github.com/<owner>/<repo>/blob/main/notebooks/marimo/<file>.py`)
  und `.py`-Download (`uvx marimo edit`).
- **Vollständige Fallstudien- und Übungs-Notebooks (`.ipynb`):** Abgeleitet und modernisiert aus
  `original_material/`, gespeichert unter `notebooks/exercises/` und `notebooks/solutions/`,
  verlinkt mit **„Open in Google Colab“**-Button und `.ipynb`-Download (Datensatz-Lizenz im
  Notebook vermerkt, Versionen gepinnt in `requirements.txt`).

### Webbook & Slidev Vorgaben
- **Webbook (`web/`, Astro 5 + Tailwind v4):** Stil von `claude-code-from-source.com` (Cream,
  Charcoal, Terracotta; Source Serif 4, JetBrains Mono, DM Sans; Hell-/Dunkelmodus, Fokusmodus,
  Lesefortschritt, statische Volltextsuche, interaktive Kurs-Konzeptkarte auf der Startseite,
  KaTeX, Mermaid).
- **Slidev (`slides/`, reine HTML-Präsentation):** Dunkles 16:9-Theme (`#141414`, DM Sans,
  Petrol `#156082`, Cyan `#45B0E1`, `routerMode: hash`, Presenter Mode, `v-click`-Enthüllungen,
  keine PPTX- oder Office-Abhängigkeit).

---

## 4. Recherche, Primärquellen, IEEE-Zitation, Zitat-Guardrails & Grafiken

### Primärquellen statt Zweitverwertung
- `original_material/` (Folien und 17 `.ipynb`-Notebooks) dient als inhaltliche Orientierung
  und Fundgrube für bewährte Beispiele, Geschichten und Datensätze.
- Für jede Vertiefung, Erweiterung oder Aktualisierung werden **Originalpublikationen**
  herangezogen (`arxiv.org`, Peer-Reviewed-Konferenzen und Journals, offizielle Engineering-Blogs,
  etablierte Standardlehrbücher; keine Blog-Nacherzählungen).
- **Qualitätskriterium:** Bevorzugt grundlegende, vielzitierte Primärpapers (hohe Zitationszahlen
  auf `scholar.google.com`) und frei zugängliche Open-Access-Quellen (z. B. ISLP, Molnar,
  Sutton & Barto, Nielsen, arXiv).

### Standard-IEEE-Zitation im Text (`[@key]` → `[1]`, `[@k1; @k2]` → `[1, 2]`)
- Im Markdown-Quelltext wird mit semantischen BibTeX-Schlüsseln zitiert (z. B. `[@vaswani2017]`); mehrere Quellen an derselben Stelle stehen **immer gemeinsam in einer einzigen eckigen Klammer** (`[@kaufman2012leakage; @kapoor2023leakage]` → **`[1, 2]`**, niemals getrennt als `[1], [2]`).
- Astro (Webbook) und `scripts/build-slides.mjs` (Slidev) nummerieren Zitate pro Kapitel
  automatisch im **IEEE-Stil** nach Reihenfolge des ersten Auftretens (**`[1]`**, **`[2]`**,
  **`[1, 3]`**) und fassen auch direkt aufeinanderfolgende Zitatklammern automatisch in einer Klammer zusammen.
- Vorteile: Keine kaputte Hand-Nummerierung bei Überarbeitungen und 100 % automatische Prüfung
  gegen `references.bib` durch `scripts/check`.

### Zweistufige Quellen- & Zitat-Guardrails gegen Halluzinationen
1. **Suchmaschinen-Zusammenfassungen sind niemals Verifikation.** `search_web` dient
   ausschließlich dem *Auffinden* von Kandidaten-URLs, arXiv-IDs, DOIs oder ISBNs, **niemals**
   als Quelle für wörtliche Zitate.
2. **Stufe 1: Wörtliche Zitate (strengste Regel):**
   - *Frei zugängliche Primärquellen (arXiv, Open-Access-Bücher, öffentliche PDFs/Webseiten):*
     Direktes Öffnen der echten Primärseite bzw. PDF-Datei und Zeichen-für-Zeichen-Prüfung sind
     Pflicht. Exakte URL sowie Seite/Abschnitt werden in `research/literature/<topic>.md`
     protokolliert.
   - *Paywall- oder gedruckte Bücher (vom Agenten nicht direkt öffenbar):* Niemals ein Zitat aus
     dem Gedächtnis oder einer Suchzusammenfassung ungeprüft übernehmen. Stattdessen wird ein
     geplantes Buchzitat explizit mit **`[ZITAT-PRÜFEN: <key>, S. ?]`** markiert und in
     `research/unverified.md` gelistet. **Ein Mensch prüft das Zitat im Originalbuch** und trägt
     die Bestätigung (oder eine Freigabe-Ausnahme `override: accepted`) in
     `research/verified-quotes.md` ein. Erst danach entfernt der Agent den Marker und
     `scripts/check --strict` gibt das Zitat frei.
   - *Form:* Standardmäßig sachlich auf Deutsch paraphrasieren mit IEEE-Verweis `[1]`. Wo der
     exakte Originalwortlaut das Argument trägt, verifiziertes Originalzitat (max. 2 Sätze,
     Belegfunktion nach §51 UrhG) in Klammern oder Blockquote mit Quelle und Seite ergänzen.
3. **Stufe 2: Paraphrasierte Quellenverweise:**
   - Erfordern verifizierte bibliografische Metadaten in `references.bib` (arXiv-ID, DOI, ISBN
     oder offizielle Verlagsseite), ohne dass das vollständige Paywall-PDF geöffnet werden muss.
   - Niemals Quellen erfinden. Alles Unverifizierte landet mit `[PRÜFEN]` in
     `research/unverified.md` und niemals ungeprüft im finalen Text.

### Abbildungen (Option A als Standard)
- **Standard (Option A):** Diagramme und Konzeptgrafiken im einheitlichen Kursstil selbst
  erstellen (Mermaid, Draw.io SVG oder reproduzierbares Python-Skript in `assets/figures/src/`)
  mit deutscher Bildunterschrift **„Eigene Darstellung nach [Autor, Jahr] [N]“** und Alt-Text.
- **Ausnahme 1:** Direkte Übernahme einer Originalabbildung aus einem arXiv-Paper unter
  offener Lizenz (z. B. CC BY) mit vollständiger Quellen- und Lizenzangabe.
- **Ausnahme 2:** Echtes wissenschaftliches Bildzitat (§51 UrhG) nur, wenn der Text genau
  diese konkrete Originalgrafik selbst analysiert (z. B. John Snows Cholera-Karte von 1855).

---

## 5. Verbindliche Kapitelstruktur (6 Abschnitte + 4 Anhänge)

Jede der 13 Vorlesungen folgt derselben 6-Abschnitte-Struktur mit sanft steigender Tiefe
(*Stufe 1 Einstieg → Stufe 2 Anwendung → Stufe 3 optionale Vertiefung*):

1. **Übersicht und Relevanz**
   Startet zwingend mit einem **konkreten, greifbaren Alltags-Hook**: Wo begegnet das Thema
   Studierenden im täglichen Leben, im Studium oder im Beruf, und warum sollten sie darüber
   Bescheid wissen? Enthält expliziten Rückbezug zur Vorwoche und klare Lernziele.
2. **Kurze Einführung**
   Die Kernidee in klarer Alltagssprache ohne Formeln (das mentale Modell, das man behalten
   sollte, inklusive klarer Abgrenzung: *Was ist es nicht?*).
3. **Detaillierung**
   Schrittweise Herleitung (Intuition vor Formalismus), konkrete Zahlenbeispiele, explizite
   Analyse **typischer systematischer Herausforderungen und konkreter Gegenmaßnahmen**,
   Trade-offs, 2 bis 4 aussagekräftige Diagramme/Grafiken, kurze lauffähige Python-Snippets
   (5–20 Zeilen: 1 Satz davor *was* der Code zeigt, 1 Absatz danach *warum* es wichtig ist;
   englische Bezeichner, deutsche Kommentare) sowie 1 bis 2 aufklappbare `:::vertiefung`-Boxen
   mit Verweisen in Anhang A und B.
4. **Case Study**
   Realistischer, interdisziplinärer Anwendungsfall mit realem, frei lizenziertem Datensatz.
   Fokus auf **Entscheidungen und Trade-offs** (Metrik, Fehlerkosten, Fallstricke), verknüpft
   mit interaktivem **Marimo-Notebook** (WASM + Marimo Playground) und/oder
   **Google-Colab-`.ipynb`** (Übung + Lösung).
5. **Zusammenfassung und Ausblick**
   - **Kernaussagen für die Praxis** (Format zwischen den Kapiteln bewusst variieren:
     *Entscheidungs-Kompass*, *Mythos vs. Realität*, *Praxis-Checkliste* oder *Kernprinzipien*).
   - **Selbsttest und Übungen** (Stufe 1 Verständnisfragen, Stufe 2 Anwendungsaufgaben mit
     Notebook-Bezug, Stufe 3 vertiefende Challenge; Lösungen in `notebooks/solutions/`).
   - **Ausblick** (über Vorlesungsniveau hinaus: offene Forschungsfragen, aktuelle arXiv-Arbeiten,
     Vorwärtsverweis auf kommende Wochen).
6. **Literatur und weitere Links**
   Nummeriertes IEEE-Literaturverzeichnis aus `references.bib` (mit je 1 Satz, warum und für
   wen sich die Lektüre lohnt) plus kuratierte, geprüfte Videos, interaktive Browser-Demos und
   Repositories.

*Slide-Blöcke decken Abschnitte 1 bis 4 sowie das Wesentliche aus Abschnitt 5 ab (Abschnitt 6 und
Selbsttests bleiben im Webbook).*

### Anhang (`lectures/de/anhang-*.md`)
- **Anhang A: Python, Notebooks & Marimo** (Einführung + Vertiefung zu Python/DataFrames/Plots/Marimo + Links zu umfangreichen Kursen)
- **Anhang B: Mathematischer Werkzeugkasten** (Einführung + Vertiefung der nötigen Mathematik, geordnet nach erster Verwendungswoche + Links)
- **Anhang C: Zeitreihen & Prognosen (Time Series Forecasting)**
- **Anhang D: Projektarbeit / Semesterprojekt** (Leitfaden, wöchentliche Meilensteine, Bewertungskriterien, 3–5 interdisziplinäre Projektideen)

---

## 6. Arbeitsweise: Vorlesung für Vorlesung, Qualitäts-Schleife & Abschluss-Audit

Wir arbeiten **genau eine Vorlesung pro Durchlauf** vollständig und hochwertig aus:

1. **Schritt A: Material-Analyse & Primärquellen-Recherche (Subagent):**
   Extrahiert relevante Folien, Notizen und `.ipynb`-Notebooks aus `original_material/`, bewertet
   Stärken/Schwächen und verifiziert Primärquellen (`arxiv.org`, Google Scholar) direkt für
   `references.bib`. Kompakte Notizen (ca. 1–2 Seiten) gehen nach `research/inventory/` und
   `research/literature/`; Ungeprüftes nach `research/unverified.md`.
2. **Schritt B: Storyboard-Freigabe (Stopp-Punkt):**
   Präsentiert eine kompakte Übersicht der 6 Abschnitte, der ≤ 30 Slidev-Folien (inkl.
   Minuten-Budget), Diagramme, Python-Grafiken, `Vertiefung`-Boxen, Notebooks **sowie eine
   Tabelle „Übernommen vs. bewusst gestrichen/verschoben aus `original_material/`“**.
   **Erst nach Freigabe wird geschrieben.**
3. **Schritt C: Schreiben von Grund auf & Erstellen der Artefakte:**
   Kapitel neu aus einem Guss schreiben (kein 1:1-Kopieren alter Folien), Diagramme,
   Python-Grafiken und Notebooks erstellen, `glossary.md`, `references.bib` und
   `research/continuity-log.md` (4 Zeilen: kanonische Konzepte, genutzte Notation, Datensätze,
   Vorwärtsversprechen) aktualisieren.
4. **Schritt D: Unabhängige Qualitäts- & Verifikationsprüfung (Schleife ≥ 9,0 / 10) + Visuelle QA:**
   Unabhängige Review-Subagents (niemals der Autor selbst) prüfen das Kapitel aus 4 Rollen:
   1. *Studierende ohne Mathe-Hintergrund (3. Semester Psychologie/BWL)*
   2. *ML-Expertin / ML-Experte*
   3. *Didaktik-Expertin / Didaktik-Experte*
   4. *Zitations-, Fakten- & Lizenz-Prüfung* (prüft wörtliche Zitate direkt auf Primärseiten bzw.
      gegen `research/verified-quotes.md` sowie arXiv-/DOI-/ISBN-Metadaten)
   *(Ausführbar im **Full Mode** mit 4 separaten Subagents oder im token-effizienten **Lean Mode**
   mit 2 kombinierten Subagents: A = Studierende + Didaktik, B = ML + Fakten/Zitate/Lizenzen.)*
   Abschließend folgt eine **visuelle Prüfung im Browser** (Webbook Hell-/Dunkelmodus, KaTeX,
   Mermaid + Slidev dunkle Folien).

### Bewertungsmatrix für die Qualitäts-Schleife

#### Ebene 1: Null-Toleranz-Ausschlusskriterien (Hard Fail Gates)
Jeder einzelne Verstoß deckelt die Gesamtnote auf **≤ 5,0 / 10 (automatisch NICHT BESTANDEN)**:
1. Ungeprüftes, verändertes oder aus einer Suchzusammenfassung übernommenes wörtliches Zitat
   (ohne direkte Primärprüfung oder Eintrag in `research/verified-quotes.md`).
2. Erfundene, unbestätigte oder fehlerhafte Quelle bzw. ungelöster `[PRÜFEN]`-Marker (oder
   ungelöster `[ZITAT-PRÜFEN]`-Marker bei Release-Freigabe).
3. Fachlicher, mathematischer oder Code-Fehler (falsche Formel, irreführende Definition, nicht
   lauffähiger Code).
4. Fehlerhafter Build, KaTeX-/Mermaid-Fehler, > 30 Folien, > 90 Minuten oder visuelle Überlappung.

#### Ebene 2: 8 gewichtete Qualitätsmetriken (Skala 1 bis 10)

| # | Metrik | Gewicht | Ziel für 9–10 / 10 |
|---|---|---:|---|
| 1 | **Faktische & Mathematische Korrektheit** | 20 % | Alle Erklärungen, Formeln, Definitionen und Code-Snippets sind korrekt, aktuell und präzise. |
| 2 | **Quellen-, Zitat- & Lizenz-Integrität** | 15 % | Hochzitierte Primärquellen, korrekte IEEE-Zitation, Zitate verifiziert (Primärseite oder `verified-quotes.md`), Bildrechte/Alt-Texte sauber. |
| 3 | **Alltagsrelevanz & Einstiegs-Hook** | 15 % | Greifbares Alltagsszenario zum Einstieg, das sofort überzeugt; kein generisches KI-Gerede. |
| 4 | **Didaktische Klarheit & Lernprogression** | 15 % | Sanfte Steigerung (Einstieg → Anwendung → Vertiefung), keine Gedankensprünge für Nicht-Informatiker, klare Rück-/Vorwärtsverweise. |
| 5 | **Systematische Herausforderungen & Trade-offs** | 10 % | Klärt explizit Schwächen, typische Fehlerquellen, konkrete Lösungen und Alternativen. |
| 6 | **Case Study, Diagramme & Interaktivität** | 10 % | Realistische Fallstudie mit Fokus auf Entscheidungen, 2–4 starke Grafiken, lauffähiges Notebook, 3-stufiger Selbsttest. |
| 7 | **Folien-Prägnanz (Slidev)** | 10 % | ≤ 30 visuelle Folien, realistisches `minutes=`-Budget (≤ 90 Min), hilfreiche Speaker Notes, keine Textwände oder Überlappungen. |
| 8 | **Sprache, Stil & Glossar-Konsistenz** | 5 % | Klares Fachdeutsch („Sie“), kein Fluff/Hype, keine unnötigen Gedankenstriche, 100 % konsistent mit `glossary.md` und Kernthese. |

#### Abbruch- & Bestehenskriterium der Qualitäts-Schleife
- **Bestanden:** Kein Hard Fail Gate ausgelöst, **gewichtete Gesamtnote ≥ 9,0 / 10** und **keine
  Einzelmetrik < 8,0 / 10**.
- **Korrekturschleife:** Reviewer liefert nummerierte Mängelliste (konkrete Textstelle, Problem,
  Begründung) → Autor überarbeitet gezielt alle Mängel → erneute Bewertung (**maximal 3 Runden**;
  danach Eskalation verbleibender Zielkonflikte an den Menschen).

### Gesamt-Abschluss-Audit nach Fertigstellung aller 13 Wochen & Anhänge
Sobald alle 13 Vorlesungen und die 4 Anhänge vorliegen, läuft ein **kursweiter Konsistenz-Check**
über sämtliche Inhalte auf Basis von `research/continuity-log.md`, `glossary.md` und
`references.bib`:
- Sind alle Vorwärts- und Rückwärtsverweise zwischen Kapiteln und Anhängen erfüllt und korrekt?
- Ist die mathematische Notation (z. B. Lernrate, Vektoren, Verlustfunktionen) durchgängig gleich?
- Hat jedes Konzept genau einen kanonischen Ort ohne ungewollte Doppel-Erklärungen?
- Besteht der vollständige Lauf von `scripts/check --strict --check-links` über den gesamten Kurs?

---

## 7. Automatisiertes Qualitäts-Audit & Build-Schleife (`scripts/check`)

Nach jeder Erstellung oder Überarbeitung führt der Agent **alle offline-fähigen Prüfungen von
`scripts/check` sowie die Builds von Astro und Slidev in einer automatischen Korrekturschleife
aus, bis sämtliche Builds und Prüfungen mit null Fehlern durchlaufen**:

- **Geltungsbereich:** `scripts/check` prüft automatisch alle Kapitel mit `status: "ready"` (oder
  ein gezieltes Kapitel via `--lecture NN`) und überspringt noch offene `status: "planned"`-Gerüste.
- **Builds:** Astro Webbook und alle fertigen Slidev-Decks bauen ohne Fehler.
- **Folien-Budget:** Maximal 30 Folien je Vorlesung und Summe `minutes <= 90` (Warnung ab > 80 Min).
- **Notebooks:** Schnell-Notebooks (`ci: fast`) laufen fehlerfrei durch; GPU-/API-Notebooks
  (`ci: gpu-or-api`) bestehen Syntax- und Strukturprüfung.
- **Referenzen (IEEE):** Jeder `[@key]`-Schlüssel existiert verifiziert in `references.bib`; keine
  verwaisten Einträge; keine `[PRÜFEN]`-Platzhalter im finalen Kapiteltext.
- **Zitate & Freigaben:** Wörtliche Zitate ≤ 2 Sätze mit Quellenangabe. Im Entwurfsmodus meldet
  `scripts/check` offene `[ZITAT-PRÜFEN]`-Marker als menschliche Prüfliste; im Release-Modus
  (`scripts/check --strict`) scheitert jeder ungelöste `[ZITAT-PRÜFEN]`-Marker, sofern das Zitat
  nicht in `research/verified-quotes.md` bestätigt oder freigegeben wurde.
- **Grafiken, Glossar & Links:** Jede Grafik hat Quellskript oder Lizenzangabe, deutsche
  Bildunterschrift und Alt-Text; Begriffe konsistent mit `glossary.md`; externe Links werden mit
  `scripts/check --check-links` lokal (mit Netzwerk) sowie automatisch in GitHub Actions geprüft.

---

## 8. Quick Pre-Submit Checkliste (vor jeder Übergabe kurz abhaken)

1. Startet Abschnitt 1 mit einem konkreten Alltags-Hook (kein generisches KI-Gerede)?
2. Durchgehend höfliches **„Sie“**, kein Fluff/Hype, keine unnötigen Gedankenstriche?
3. Keine fest kodierten Bibliotheksversionen im Fließtext?
4. Typische systematische Herausforderungen und konkrete Gegenmaßnahmen explizit behandelt?
5. Alle `:::slides-and-book`-Blöcke starten mit `###` und sind kompakt (≤ 5 Punkte / ≤ 60 Wörter)?
6. Alle Folien-Blöcke tragen `minutes="..."`, Summe ≤ 90 Min, Gesamtanzahl ≤ 30 Folien?
7. Alle Quellen per IEEE-Key `[@key]` verifiziert in `references.bib`; Zitate direkt geprüft oder in `research/verified-quotes.md` freigegeben?
8. Englische Fachbegriffe bei Erstnennung in Klammern und in `glossary.md` ergänzt?
9. Code-Snippets 5–20 Zeilen, englische Bezeichner, deutsche Kommentare, 1 Satz davor + 1 Absatz danach?
10. `research/continuity-log.md` aktualisiert, `scripts/check` und Builds grün, Browser-QA sauber?
