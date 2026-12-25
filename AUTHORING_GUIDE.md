# Authoring Guide & Master Prompt: 13-Wochen-Kurs „Einführung in Machine Learning“

Erstelle und pflege einen offenen, interdisziplinären 13-Wochen-Einführungskurs in Machine
Learning und Künstliche Intelligenz: ein **Webbook (ausführliches Vorlesungsskript)**,
**Slidev-Präsentationsfolien (HTML, ohne PowerPoint oder Office)**, **interaktive Browser-Labore
und Python-Notebooks (`uv` + Google Colab `.ipynb`)** sowie einen **4-teiligen Anhang (Python,
Mathematik, Zeitreihen, Projektarbeit)**, vollständig generiert aus **einer einzigen
Markdown-Quelle pro Kapitel**.

Das Webbook soll sich wie ein professionelles Fachbuch lesen: ein Werk, das Studierende auch
nach dem Semester behalten, weil es klar erklärt, *wie* Machine Learning funktioniert, *warum*
jedes Verfahren existiert, *welche systematischen Schwächen* es besitzt und *wann* es die
richtige oder falsche Wahl ist. Die Slidev-Folien sind die fokussierte 90-Minuten-Live-Fassung
derselben Quelle und zeigen nur das Wesentliche. Das Webbook hat kein Zeit- oder Längenlimit.

---

## 1. Konfiguration & Projektpfade

```yaml
LANGUAGE: de                                  # Gesamter Kurs zuerst auf Deutsch; Englisch später über lectures/en/
ORIGINAL_MATERIAL: ./original_material/       # Bestehende PPTX/PDF-Folien und Notebooks (Orientierung & Fundgrube)
COURSE_OUTLINE: ./course_outline.md           # Abgestimmter 13-Wochen-Plan (4 Akte + Anhang A-D)
LECTURES_SOURCE: ./lectures/de/               # Single Source of Truth (eine .md-Datei je Kapitel und Anhang)
WEB_BOOK_APP: ./web/                          # Astro 5 + Tailwind v4 Webbook (Stil: https://claude-code-from-source.com/)
SLIDEV_APP: ./slides/                         # Slidev (sli.dev) mit dunklem 16:9-Theme (slides/styles/index.css)
ASSETS_DIAGRAMS: ./assets/diagrams/           # Gemeinsame Mermaid- (.mmd) und Draw.io-SVG-Diagramme (.drawio.svg)
ASSETS_FIGURES: ./assets/figures/             # Reproduzierbare Konzeptgrafiken (SVG/PNG) + Skripte in assets/figures/src/*.py
NOTEBOOKS_DIR: ./notebooks/                   # marimo/*.py, exercises/*.ipynb, solutions/*.ipynb
RESEARCH_DIR: ./research/                     # inventory/, literature/, positioning.md, continuity-log.md, improvement-log.md, unverified.md, verified-quotes.md
WEEKS: 13
SLIDE_TARGET_COUNT: 30-40                     # Richtwert ~30 Folien; bei stoffreichen Kapiteln lieber eine Folie mehr als überladene Boxen
SLIDE_TARGET_MINUTES: 90                      # Ziel ~80-90 Min Live-Vortrag (Vertiefungsfolien optional überspringbar)
AUDIENCE: interdisziplinär (Wirtschaft, Psychologie, Sozial-, Natur- & Ingenieurwissenschaften, GitHub)
ADDRESS: Sie                                  # Durchgehend höfliches „Sie“ in Webbook, UI, Folien und Notebooks
CITATION_STYLE: IEEE                          # Standard-IEEE-Zitation im Text ([1], [2]) aus BibTeX-Keys ([@key])
PYTHON_TOOLING: uv                            # Reproduzierbare Umgebungen mit uv (kein rohes pip); PyTorch 3-stufig: cuda -> mps -> cpu
LICENSE_CONTENT: CC BY-SA 4.0                 # Webbook, Slidev-Folien, Diagramme & eigene Abbildungen (ShareAlike / Copyleft)
LICENSE_CODE: GPL-3.0-or-later                # Web-App, Build-Skripte, Notebooks, Agenten- & Grafik-Code (Copyleft)
```

---

## 2. Positionierung, Kernthese & Stil

### 2.1 Zielgruppe (zwei Lesegeschwindigkeiten)
- **Kernpfad (alle Fachrichtungen, keine Mathe- oder Programmier-Vorkenntnisse vorausgesetzt):**
  Intuition, Urteilsvermögen, Alltags- und Praxisrelevanz sowie kritisches Anwenden. Alle
  `:::vertiefung`-Boxen sind überspringbar, ohne den roten Faden zu verlieren.
- **Vertiefungspfad (technisch oder mathematisch Interessierte):**
  Vollständige Mechanik, Formeln, Herleitungen und Implementierungsdetails in aufklappbaren
  `:::vertiefung`-Boxen sowie in den Vertiefungsteilen von Anhang A (Python) und Anhang B
  (Mathematik).

### 2.2 Kernthese (Roter Faden)
Jedes Kapitel knüpft explizit an die zentrale Leitidee des Kurses an (festgehalten in
`research/positioning.md`):

> Machine Learning bedeutet, Muster in Daten so zu komprimieren, daß sie auf unbekannte Fälle
> generalisieren, und jedes Verfahren ist ein anderer Kompromiß auf diesem Weg. Gute Kompression
> trennt echte Struktur von Rauschen; bloßes Auswendiglernen komprimiert nicht und scheitert an
> neuen Daten.

### 2.3 Stimme, Sprache & Anti-Muster
- **Expertin oder Experte mit Freude am Lehren:** Klar, direkt, konkret und fundiert wertend,
  wo es hilft (*„Dieses Verfahren ist in der Praxis selten die erste Wahl, weil …“*). Weder
  trockener Vorlesungsjargon noch Marketing-Broschüre.
- **Kein Fluff, kein Hype, keine Füllwörter:** Keine leeren Superlative (*„bahnbrechend“*,
  *„revolutionär“*, *„in der heutigen schnelllebigen Welt“*), keine reißerischen Untertitel,
  keine überflüssigen Zeitstempel (*„(Stand 2026)“*) im Fließtext und keine rhetorischen
  Füllwörter (*„ehrlicher Test“*). Jeder Satz erklärt etwas oder bereitet den nächsten Schritt vor.
- **Keine unnötigen Gedankenstriche:** In Fließtext und Überschriften Kommas, Doppelpunkte,
  Klammern oder klare Einzelsätze bevorzugen (keine Geviertstriche `—`).
- **Keine fest kodierten Bibliotheksversionen im Fließtext:** Versionen gehören ausschließlich
  in `pyproject.toml`, `uv.lock` und `package.json`.
- **Systematische Herausforderungen & Trade-offs zeigen:** In jedem Kapitel explizit herausarbeiten,
  wann ein Verfahren versagt, welche typischen systematischen Schwächen auftreten (z. B.
  Scheinkorrelationen, Data Leakage, Base-Rate Fallacy, Klassen-Ungleichgewicht, Overfitting,
  Clever-Hans-Effekte, Proxy-Bias, Halluzinationen, Prompt Injection, Data Drift, Reward Hacking,
  Model Collapse) und wie man ihnen konkret begegnet.
- **Konsistentes Deutsch (alte deutsche Rechtschreibung) + Glossar:** Konsequent **„Sie“** und
  durchgängig **alte deutsche Rechtschreibung** (`daß`, `muß`, `müßte`, `läßt`, `bißchen`,
  `Schluß`, `Abschluß`, `Prozeß`, `Fluß`, `Engpaß`, `Kompromiß`, `Kompaß`, `bewußt`, `paßt`,
  `angepaßt`, `faßt`, `verläßlich`, `Meß-`, `mißt`, `vergißt`, `Mißbrauch`, `so daß` usw.;
  `ss` bleibt zwischen Vokalen wie in `Messungen`, `Wissen`, `Prozesse`, `Ergebnisse`). Englische
  Fachbegriffe bei der ersten Verwendung in Klammern nennen und jedes Paar kanonisch in
  `glossary.md` pflegen (Basis für die spätere englische Übersetzung).
- **Einheitliche Zitier- und Symbol-Notation:** Bei Autoren-Verweisen im Text stets **`et al.`**
  verwenden (niemals *„u. a.“* für Autorinnen und Autoren; deutsches *„unter anderem“* im Satz
  ausschreiben). Entscheidungsschwellenwerte einheitlich mit **$\tau$** bezeichnen, damit **$t$**
  kursweit eindeutig für den Zeit- bzw. Sequenzschritt reserviert bleibt.
- **Ein kanonischer Ort pro Konzept:** Jedes Konzept wird an genau einer Stelle ausführlich
  erklärt; andere Wochen verlinken dorthin, statt es erneut zu erklären.

### 2.4 Visuelle Konventionen & Farb-Protokoll (Buch & Slides)
- **Ruhige, seriöse Farbpalette:** Gedämpftes Petrol (`#156082`), Schieferblau, Cyan (`#45B0E1`)
  und Violett (für Schutz-, Kontroll- oder Guardrail-Schichten); kein grelles Blau.
- **Striktes Rot-Protokoll:** **Rot wird ausschließlich für Fehler, Risiken, Warnhinweise,
  Angriffe oder Engpässe verwendet** (niemals für reguläre Datenkurven, neutrale Architektur-
  oder Schutz-Boxen).
- **Webbook & Slidev:** Im Webbook Blocksatz mit deutscher Silbentrennung (`lang="de"`), gestylte
  `h4`-Überschriften und IEEE-Quellen mit Mouse-Over-Tooltip. Auf Slidev-Folien oben rechts das
  originale Fresenius-Logo in Originalproportion, klickbare IEEE-Quellen mit Hover-Tooltip,
  transparente Pfeil-Labels in Mermaid und reale Originalbilder aus `original_material/`, wo sie
  inhaltlich überlegen sind.

---

## 3. Single-Source-Architektur & Qualitätsstandards

Jede Vorlesung liegt in genau einer Markdown-Datei `lectures/de/<NN>-<slug>.md`.

### 3.1 Verbindliche Marker & Includes

| Tag in `lectures/de/*.md` | Webbook (Skript) | Slidev (Live-Folien) |
|---|---|---|
| Normaler Markdown-Text | Sichtbar (vollständige Prosa, kein Limit) | Ausgeblendet |
| `:::slides-and-book{minutes="3" subtitle="..."}` | **Sichtbar** (nahtlos im Buchfluß, ohne Box-Rahmen; `<!-- notes -->` ausgeblendet) | **Sichtbar** (wird automatisch zur Folie + Speaker Notes) |
| `:::slides-only{layout="..." minutes="2" subtitle="..."}` | Ausgeblendet | **Sichtbar** (Kapiteltrenner & stark verdichtete Vortragsfolien) |
| `:::vertiefung{title="..."}` | **Sichtbar** (aufklappbare optionale Vertiefungsbox) | Ausgeblendet |
| `:::marimo{...}` | **Sichtbar** (interaktive Browser-Demo / WASM-Embed + Download) | Ausgeblendet |

### 3.2 Formatierungsregeln für Folien-Blöcke
- **Überschriften:** Innerhalb von `:::slides-and-book` immer `###` verwenden (niemals `#` oder
  `##`), damit die Webbook-Gliederung (`h1 → h2 → h3`) sauber bleibt. Slidev wandelt `###`
  automatisch in den Folientitel um.
- **Umfang in `:::slides-and-book`:** Ausschließlich für **Diagramme, Tabellen, Grafiken und
  kompakte Kernaussagen (max. 5 Stichpunkte bzw. ca. 60 Wörter)** verwenden, damit der Inhalt
  sowohl im Buch gut lesbar ist als auch ohne Überlauf auf eine 16:9-Folie paßt. Längere Prosa
  steht außerhalb; stark verdichtete Zusammenfassungen stehen unmittelbar unter dem zugehörigen
  Buchabschnitt in `:::slides-only`.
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

### 3.3 Qualitätsstandards für Folien, Diagramme, Code & interaktive Labore

| Bereich | Verbindliche Regel |
|---|---|
| **Foliendichte** | **Ein Kerngedanke pro Folie.** Niemals mehrere eigenständige Konzepte auf eine Folie pressen; im Zweifel eine zusätzliche Folie anlegen statt Text zu verkleinern. |
| **Aufzählungen** | **Keine Einzel-Bullets.** Eine Liste oder Box darf niemals aus genau einem Stichpunkt (oder einem einzelnen Unterpunkt) bestehen; bei einem Gedanken normalen Fließtext nutzen. |
| **Code auf Folien** | **Echter Code gehört in Code-Blöcke.** Python, Shell-Befehle, JSON und Markdown stets als syntax-gehighlightete Code-Blöcke (` ```python `, ` ```bash `, ` ```markdown `) setzen, niemals als Bullet-Text. Bei Shell-Befehlen macOS/Linux und Windows sauber trennen. |
| **Takeaway-Boxen** | Präzise, fachlich exakte Kernaussage (Ursache und Wirkung nicht verwechseln, keine abgebrochenen Formel-Reste in Klammern, klare Zeilenumbrüche bei mehreren Punkten). |
| **Aufbau-Serien (`1/n..n/n`)** | Alle Folientitel der Serie müssen **einzeilig** bleiben und das linke Hauptdiagramm exakt an derselben X/Y-Position verankert sein (kein vertikales Springen beim Durchklicken). |
| **Case-Study-Ergebnisse** | Zu jeder Fallstudie gehören 1–2 eigene Folien mit sichtbarem Demo- oder Meßergebnis (z. B. Vorher/Nachher bei Guardrails, Eval-Report oder Modell-Output). |
| **Übergangsfolien** | Einheitliche Abschnittstrenner (`:::slides-only{layout="section" minutes="0.5"}`) bei **allen `H2 → H2`-Übergängen** (*Kurze Einführung*, *Detaillierung*, *Case Study*, *Zusammenfassung*, *Ausblick*) sowie bei **großen `H3 → H3`-Themenwechseln** innerhalb der Detaillierung. |
| **Literatur-Folien** | Gesammelt am Ende des Decks auf **maximal 2 kompakten Folien** unter dem Titel **`Verwendete Quellen`** (ohne „(IEEE)“; keine doppelten Zwischen-Literaturfolien). |
| **SVG & Diagramme** | Beamer-taugliche Schriftgrößen, keine abgeschnittenen Labels, Pfeile *hinter* Knoten rendern, sinnvolle Zeilenumbrüche (nicht vor Klammern/Relativsätzen), Pfeilrichtungen und Logik nach dem Rendern visuell prüfen. Wo ein echter technischer Schaltplan das Verständnis trägt, Schaltplan und Kurz-Erklärung kombinieren. |
| **Interaktive Labore** | Immer direkt am Ende der *zugehörigen* Case Study einbetten (keine späteren Fallstudien vorwegnehmen). Schritte bei **`1`** beginnen (nicht `0`), jeden Tab mit 1–3 Sätzen erklären (*was passiert und was lernt man?*) und in jedem Schritt eine explizite **„Sichtbarer Output“-Box** zeigen. |
| **Webbook-Hierarchie & Selbsttest** | Lückenlose Überschriften-Hierarchie (niemals `3.1` ohne vorheriges `3.`). Selbsttest einheitlich mit **Stufe 1 / Stufe 2 / Stufe 3** und Lösungshinweisen im Block `:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 5 Aufgaben)"}` (kein rohes `<details>`). |

### 3.4 Notebooks, Python-Tooling & Plattformen
- **Python-Tooling:** Alle lokalen Projekte, Skripte und Notebooks nutzen **`uv`** (kein rohes
  `pip`); PyTorch-Notebooks verwenden durchgängig die 3-stufige Gerätewahl
  (`cuda` → `mps` → `cpu`).
- **Interaktive Browser-Demos (`web/public/marimo/`, `notebooks/marimo/*.py`):** Fokussierte
  interaktive Konzept-Demos direkt offline im Webbook eingebettet, plus optionaler Link zum
  Marimo Playground und `.py`-Download (`uvx marimo edit`).
- **Vollständige Fallstudien- und Übungs-Notebooks (`.ipynb`):** Gespeichert unter
  `notebooks/exercises/` und `notebooks/solutions/`, verlinkt mit **„Open in Google Colab“** und
  `.ipynb`-Download (Datensatz-Lizenz stets im Notebook vermerkt).
- **Webbook (`web/`, Astro 5 + Tailwind v4):** Stil von `claude-code-from-source.com` (Cream,
  Charcoal, Terracotta; Source Serif 4, JetBrains Mono, DM Sans; Hell-/Dunkelmodus, Fokusmodus,
  Lesefortschritt, statische Volltextsuche, interaktive Kurs-Konzeptkarte, KaTeX, Mermaid).
- **Slidev (`slides/`, reine HTML-Präsentation):** Dunkles 16:9-Theme (`#141414`, DM Sans,
  Petrol `#156082`, Cyan `#45B0E1`, `routerMode: hash`, Presenter Mode, `v-click`, keine PPTX-
  oder Office-Abhängigkeit).

---

## 4. Recherche, Primärquellen, Daten-Integrität, Lizenzen & Grafiken

### 4.1 Primärquellen & historische Prioritäten
- `original_material/` (Folien und Notebooks) dient als inhaltliche Orientierung und Fundgrube
  für bewährte Beispiele, Geschichten und Datensätze.
- Für jede Vertiefung, Erweiterung oder Aktualisierung werden **Originalpublikationen**
  herangezogen (`arxiv.org`, Peer-Reviewed-Konferenzen und Journals, offizielle Engineering-Blogs,
  etablierte Standardlehrbücher; keine Blog-Nacherzählungen).
- **Qualitätskriterium:** Bevorzugt grundlegende, vielzitierte Primärpapers, frei zugängliche
  Open-Access-Quellen (z. B. ISLP, Molnar, Sutton & Barto, arXiv) sowie eine **objektive Prüfung
  historischer Erfinder-Prioritäten** bei Schlüsselkonzepten (z. B. Backpropagation, CNN, LSTM,
  Attention, Diffusion, Reinforcement Learning).

### 4.2 Standard-IEEE-Zitation im Text (`[@key]` → `[1]`, `[@k1; @k2]` → `[1, 2]`)
- Im Markdown-Quelltext wird mit semantischen BibTeX-Schlüsseln zitiert (z. B. `[@vaswani2017]`);
  mehrere Quellen an derselben Stelle stehen **immer gemeinsam in einer einzigen eckigen Klammer**
  (`[@kaufman2012leakage; @kapoor2023leakage]` → **`[1, 2]`**, niemals getrennt als `[1], [2]`).
- Astro (Webbook) und `scripts/build-slides.mjs` (Slidev) nummerieren Zitate pro Kapitel
  automatisch im **IEEE-Stil** nach Reihenfolge des ersten Auftretens (**`[1]`**, **`[2]`**,
  **`[1, 3]`**) und verschmelzen direkt aufeinanderfolgende Zitatklammern automatisch.
- Vorteile: Keine kaputte Hand-Nummerierung bei Überarbeitungen und 100 % automatische Prüfung
  gegen `references.bib` durch `scripts/check`.

### 4.3 Zweistufige Quellen-, Zitat- & Meßzahlen-Guardrails gegen Halluzinationen
1. **Suchmaschinen-Zusammenfassungen sind niemals Verifikation.** `search_web` dient
   ausschließlich dem *Auffinden* von Kandidaten-URLs, arXiv-IDs, DOIs oder ISBNs, **niemals**
   als Quelle für wörtliche Zitate.
2. **Stufe 1: Wörtliche Zitate (strengste Regel):**
   - *Frei zugängliche Primärquellen (arXiv, Open-Access-Bücher, öffentliche PDFs/Webseiten):*
     Direktes Öffnen der echten Primärseite bzw. PDF-Datei und Zeichen-für-Zeichen-Prüfung sind
     Pflicht. Exakte URL sowie Seite/Abschnitt werden in `research/literature/<topic>.md`
     protokolliert.
   - *Paywall- oder gedruckte Bücher (nicht direkt öffenbar):* Niemals ein Zitat aus dem
     Gedächtnis oder einer Suchzusammenfassung ungeprüft übernehmen. Stattdessen mit
     **`[ZITAT-PRÜFEN: <key>, S. ?]`** markieren und in `research/unverified.md` listen. **Ein
     Mensch prüft das Zitat im Originalbuch** und trägt die Bestätigung (oder eine Freigabe
     `override: accepted`) in `research/verified-quotes.md` ein. Erst danach entfernt der Agent
     den Marker und `scripts/check --strict` gibt das Zitat frei.
   - *Form:* Standardmäßig sachlich auf Deutsch paraphrasieren mit IEEE-Verweis `[1]`. Wo der
     exakte Originalwortlaut das Argument trägt, verifiziertes Originalzitat (max. 2 Sätze,
     Belegfunktion nach §51 UrhG) in Klammern oder Blockquote mit Quelle und Seite ergänzen.
3. **Stufe 2: Paraphrasierte Quellenverweise:**
   - Erfordern verifizierte bibliografische Metadaten in `references.bib` (arXiv-ID, DOI, ISBN
     oder offizielle Verlagsseite), ohne daß das vollständige Paywall-PDF geöffnet werden muß.
   - Niemals Quellen erfinden. Alles Unverifizierte landet mit `[PRÜFEN]` in
     `research/unverified.md` und niemals ungeprüft im finalen Text.
4. **Strikte Daten- & Meßzahlen-Integrität:**
   - **Keine erfundenen Meßergebnisse:** Jede Kennzahl in Case Studies, Tabellen und Diagrammen
     (z. B. Accuracy, ROC-AUC, MSE, Token-Wahrscheinlichkeiten, Eval-Raten) muß aus einem
     **tatsächlich ausgeführten, reproduzierbaren Skript oder Notebook** stammen.
   - Rein didaktische Zahlenbeispiele ohne Datensatz werden ausdrücklich als *„zur Illustration“*
     gekennzeichnet.

### 4.4 Dual-Lizenz (Copyleft / ShareAlike), Urheberrecht & Datenschutz
- **Kurs-Lizenzmodell:** Der gesamte Kurs steht unter einer **ShareAlike-/Copyleft-Dual-Lizenz**,
  so daß alle Inhalte und der Code dauerhaft frei nutzbar, änderbar und unter gleichen freien
  Bedingungen weitergebbar bleiben:
  - **Texte, Webbook, Slidev-Folien, Diagramme & eigene Abbildungen:** **`CC BY-SA 4.0`**
  - **Code (Web-App, Build-Skripte, Notebooks, Agenten- & Grafik-Code):** **`GPL-3.0-or-later`**
- **Kompatible Drittmaterialien (keine `NC`- oder `ND`-Assets!):** Für Datensätze, Textbeispiele
  und Fremdbilder ausschließlich lizenzkompatible Quellen verwenden (`Public Domain / CC0`,
  `CC BY`, `CC BY-SA`, `MIT / Apache-2.0 / BSD / GPL`) oder echte wissenschaftliche Bildzitate
  nach §51 UrhG, aber **niemals** `Non-Commercial (NC)`- oder `NoDerivatives (ND)`-Materialien, da
  diese mit `CC BY-SA 4.0` unvereinbar sind. Quelle und Lizenz stehen stets im Webbook **und**
  im Notebook.
- **Datenschutz & Self-Hosting:** Bei LLM- und Agenten-Fallstudien nach Möglichkeit immer einen
  **100 % lokalen Self-Hosting-Pfad** (z. B. Ollama / LM Studio) dokumentieren, damit sensible
  oder interne Daten nicht an externe Cloud-APIs gesendet werden müssen.

### 4.5 Abbildungen (Option A als Standard)
- **Standard (Option A):** Diagramme und Konzeptgrafiken im einheitlichen Kursstil selbst
  erstellen (Mermaid, Draw.io SVG oder reproduzierbares Python-Skript in `assets/figures/src/`)
  mit deutscher Bildunterschrift **„Eigene Darstellung nach [Autor, Jahr] [N]“** und Alt-Text.
- **Ausnahme 1:** Direkte Übernahme einer Originalabbildung aus einem arXiv-Paper oder Wikimedia
  Commons unter kompatibler offener Lizenz (`CC0`, `Public Domain`, `CC BY`, `CC BY-SA`) mit
  vollständiger Quellen- und Lizenzangabe.
- **Ausnahme 2:** Echtes wissenschaftliches Bildzitat (§51 UrhG) nur, wenn der Text genau diese
  konkrete Originalgrafik selbst analysiert (z. B. John Snows Cholera-Karte von 1855).

---

## 5. Verbindliche Kapitelstruktur (8 Abschnitte + 4 Anhänge)

Jede der 13 Vorlesungen folgt derselben klaren 8-Abschnitte-Struktur mit sanft steigender Tiefe
(*Stufe 1 Einstieg → Stufe 2 Anwendung → Stufe 3 optionale Vertiefung*):

1. **Übersicht und Relevanz**
   Startet zwingend mit einem **konkreten, greifbaren Alltags-Hook**: Wo begegnet das Thema
   Studierenden im täglichen Leben, im Studium oder im Beruf, und warum sollten sie darüber
   Bescheid wissen? Enthält expliziten Rückbezug zur Vorwoche und klare Lernziele.
2. **Kurze Einführung**
   Die Kernidee in klarer Alltagssprache ohne Formeln (das Grundmodell, das man behalten sollte,
   inklusive klarer Abgrenzung: *Was ist es nicht?*).
3. **Detaillierung**
   Schrittweise Herleitung (Intuition vor Formalismus), konkrete Zahlenbeispiele, explizite
   Analyse **typischer systematischer Herausforderungen und konkreter Gegenmaßnahmen**,
   Trade-offs, aussagekräftige Diagramme/Grafiken, kurze lauffähige Python-Snippets (5–20 Zeilen:
   1 Satz davor *was* der Code zeigt, 1 Absatz danach *warum* es wichtig ist; englische Bezeichner,
   deutsche Kommentare) sowie aufklappbare `:::vertiefung`-Boxen mit Verweisen in Anhang A und B.
4. **Case Study**
   Realistischer, interdisziplinärer Anwendungsfall mit realem, frei lizenziertem Datensatz oder
   vollständigem Open-Source-Code. Fokus auf **Entscheidungen und Trade-offs** (Metrik,
   Fehlerkosten, Fallstricke), verknüpft mit interaktivem Browser-Labor und/oder `uv`-Notebook
   (`.ipynb` Übung + Lösung).
5. **Zusammenfassung** (`## Zusammenfassung`)
   Kernaussagen für die Praxis — eigenständiges Kapitel ohne doppeltes „Zusammenfassung:“-Präfix
   in Unterüberschriften (Format zwischen den Kapiteln bewußt variieren: *Praxis-Checkliste*,
   *Entscheidungs-Kompaß*, *Mythos vs. Realität* oder *Kernprinzipien*).
6. **Ausblick** (`## Ausblick`)
   Eigenständiges Kapitel *über Vorlesungsniveau hinaus* (offene Forschungsfragen, aktuelle
   arXiv-Arbeiten und Vorwärtsverweis auf die nächste Vorlesung; auf den Folien als eigene
   Schlußfolie getrennt von der Zusammenfassung).
7. **Selbsttest und Übungen** (`## Selbsttest und Übungen`)
   Immer als eigener Abschnitt am Kapitelende vor dem Literaturverzeichnis (**Stufe 1**
   Verständnisfragen, **Stufe 2** Anwendungsaufgaben mit Notebook-Bezug, **Stufe 3** vertiefende
   Challenge; Lösungshinweise in
   `:::vertiefung{title="Lösungshinweise zum Selbsttest (alle N Aufgaben)"}` sowie
   Code-Lösungen in `notebooks/solutions/`).
8. **Literatur und weitere Links** (`## Literatur und weitere Links`)
   Einheitliche Unterüberschrift **`### Literaturverzeichnis`** (ohne „(IEEE)“; automatisch
   nummeriertes IEEE-Literaturverzeichnis aus `references.bib`) plus
   **`### Kommentierte Leseempfehlungen & weitere Links`** (je 1 Satz, warum und für wen sich die
   Lektüre lohnt, sowie kuratierte Videos, interaktive Browser-Demos und Repositories).

*Slide-Blöcke decken Abschnitte 1 bis 6 ab (Abschnitte 7 und 8 — Selbsttest sowie vollständiges
Literaturverzeichnis — bleiben im Webbook; die kompakten Quellen stehen auf maximal 2 Schlußfolien
unter `# Verwendete Quellen`).*

### Anhang (`lectures/de/anhang-*.md`)
- **Anhang A: Python, Notebooks & Marimo** (Einführung + Vertiefung zu Python/DataFrames/Plots/Marimo + Links zu umfangreichen Kursen)
- **Anhang B: Mathematischer Werkzeugkasten** (Einführung + Vertiefung der nötigen Mathematik, geordnet nach erster Verwendungswoche + Links)
- **Anhang C: Zeitreihen & Prognosen (Time Series Forecasting)**
- **Anhang D: Projektarbeit / Semesterprojekt** (Leitfaden, wöchentliche Meilensteine, Bewertungskriterien, verbindliche Praxis-Audit-Checkliste, 3–5 interdisziplinäre Projektideen)

---

## 6. Arbeitsweise: Vorlesung für Vorlesung, Qualitäts-Schleife & Selbstverbesserung

### 6.1 Kontext-Hygiene & Rollen-Trennung
- **Ein frischer Chat pro Vorlesung (gegen *Context Rot*):** Lange Sitzungen über mehrere Kapitel
  hinweg verlieren durch wiederholte Kontext-Kompaktierung an Präzision. Dauerhafter Zustand liegt
  deshalb ausschließlich in Dateien (`AUTHORING_GUIDE.md`, `research/continuity-log.md`,
  `research/improvement-log.md`, `glossary.md`, `references.bib`), nicht im Chat-Verlauf.
- **Strikte Rollen-Trennung (Reviewer ≠ Autor):** Erstellung (Autor), fachlich-didaktisches Review
  (unabhängiger Subagent ohne Autoren-Kontext) und visuelle Browser-QA (eigener Browser-Agent)
  bleiben getrennt, damit sich das System nicht selbst blind durchwinkt.

### 6.2 Ablauf pro Vorlesung
Wir arbeiten **genau eine Vorlesung pro Durchlauf** vollständig und hochwertig aus:

1. **Schritt A: Material-Analyse, Primärquellen-Recherche & Fehler-Rückkopplung:**
   Liest die letzten Einträge aus `research/improvement-log.md` (um wiederkehrende Fehlerfallen
   sofort aktiv zu vermeiden), extrahiert **alle** Folien, Medien, Links, Notizen und
   `.ipynb`-Notebooks aus `original_material/`, bewertet Stärken/Schwächen und verifiziert
   Primärquellen (`arxiv.org`, Google Scholar) direkt für `references.bib`. Kompakte Notizen gehen
   nach `research/inventory/` und `research/literature/`; Ungeprüftes nach `research/unverified.md`.
2. **Schritt B: Folien-Inventar & Storyboard-Freigabe (verbindlicher Stopp-Punkt):**
   Präsentiert **vor jeder Dateiänderung**:
   1. eine **vollständige, folienweise Inventar-Tabelle aller Folien aus `original_material/`**
      (`Folie 1..N | Originaltitel & Kerninhalt | Entscheidung: Übernehmen / Überarbeiten / Streichen | Begründung`),
   2. den kompakten Storyboard-Entwurf der 6 Abschnitte, geplanten Slidev-Folien (inkl.
      Minuten-Budget), Diagramme, interaktiven Labore, `Vertiefung`-Boxen und `uv`-Notebooks,
   3. konkrete offene Entscheidungsfragen.
   **Keine Datei wird angelegt oder verändert, bevor eine explizite Freigabe („Go“) vorliegt.**
   Git-Commits erfolgen ausschließlich durch die Autorin bzw. den Autor selbst.
3. **Schritt C: Schreiben von Grund auf & Erstellen der Artefakte:**
   Kapitel neu aus einem Guss schreiben (kein 1:1-Kopieren alter Folien), Diagramme,
   Python-Grafiken, Browser-Labore und `uv`-Notebooks erstellen, `glossary.md`, `references.bib`
   und `research/continuity-log.md` (4 Zeilen: kanonische Konzepte, genutzte Notation, Datensätze,
   Vorwärtsversprechen) aktualisieren.
4. **Schritt D: Unabhängige Qualitätsprüfung (Schleife ≥ 9,0 / 10) + vollständige Browser-QA:**
   Unabhängige Review-Subagents prüfen das Kapitel aus 4 Rollen:
   1. *Studierende ohne Mathe-Hintergrund (3. Semester Psychologie/BWL)*
   2. *ML-Expertin / ML-Experte*
   3. *Didaktik-Expertin / Didaktik-Experte*
   4. *Zitations-, Fakten- & Lizenz-Prüfung* (prüft wörtliche Zitate direkt auf Primärseiten bzw.
      gegen `research/verified-quotes.md` sowie arXiv-/DOI-/ISBN-Metadaten und Lizenzkompatibilität)
   *(Ausführbar im **Full Mode** mit 4 separaten Subagents oder im token-effizienten **Lean Mode**
   mit 2 kombinierten Subagents: A = Studierende + Didaktik, B = ML + Fakten/Zitate/Lizenzen.)*
   Abschließend folgt eine **vollständige Folien-für-Folien-Prüfung im Browser** (nicht nur
   stichprobenartig): Jede einzelne Slidev-Folie wird auf einzeilige Titel bei Aufbau-Serien,
   Überlappungen, Einzel-Bullets, Code-Blöcke, SVG-Lesbarkeit, Pfeilrichtungen und das
   Rot-Farb-Protokoll geprüft; im Webbook werden alle Abbildungen, alle Tabs der interaktiven
   Labore (inkl. sichtbarer Output-Boxen), KaTeX-Formeln und der Hell-/Dunkelmodus verifiziert.
5. **Schritt E: Retrospektive & geschlossenes Harness-Update (nach finaler Abnahme):**
   Erfaßt die Meßwerte der Abnahme in `research/improvement-log.md`, prüft bisherige Regeln per
   *Keep / Prune / Revert* und schlägt maximal 1–3 konkrete Verbesserungen an `scripts/check.mjs`
   oder `AUTHORING_GUIDE.md` zur menschlichen Freigabe („Go“) vor (Details in Abschnitt 6.4).

### 6.3 Bewertungsmatrix für die Qualitäts-Schleife

#### Ebene 1: Null-Toleranz-Ausschlußkriterien (Hard Fail Gates)
Jeder einzelne Verstoß deckelt die Gesamtnote auf **≤ 5,0 / 10 (automatisch NICHT BESTANDEN)**:
1. Ungeprüftes, verändertes oder aus einer Suchzusammenfassung übernommenes wörtliches Zitat
   (ohne direkte Primärprüfung oder Eintrag in `research/verified-quotes.md`).
2. Erfundene, unbestätigte oder fehlerhafte Quelle, ungelöster `[PRÜFEN]`-/`[ZITAT-PRÜFEN]`-Marker
   oder nicht lizenzkompatibles (`NC`/`ND`-)Drittmaterial.
3. Fachlicher, mathematischer, Code- oder Meßzahlen-Fehler (falsche Formel, nicht lauffähiger
   Code, nicht reproduzierbare oder erfundene Experiment-Kennzahlen).
4. Fehlerhafter Build, KaTeX-/Mermaid-Fehler, abgeschnittene SVG-Labels, visuelle Überlappung,
   Einzel-Bullets, Code als Bullet-Text oder Verletzung des Rot-Farb-Protokolls.

#### Ebene 2: 8 gewichtete Qualitätsmetriken (Skala 1 bis 10)

| # | Metrik | Gewicht | Ziel für 9–10 / 10 |
|---|---|---:|---|
| 1 | **Faktische & Mathematische Korrektheit** | 20 % | Alle Erklärungen, Formeln, Definitionen, Code-Snippets und reproduzierbaren Meßwerte sind korrekt, aktuell und präzise. |
| 2 | **Quellen-, Zitat- & Lizenz-Integrität** | 15 % | Hochzitierte Primärquellen, korrekte IEEE-Zitation, Zitate verifiziert, alle Daten/Medien `CC BY-SA 4.0`-kompatibel mit sauberer Lizenzangabe. |
| 3 | **Alltagsrelevanz & Einstiegs-Hook** | 15 % | Greifbares Alltagsszenario zum Einstieg, das sofort überzeugt; kein generisches KI-Gerede. |
| 4 | **Didaktische Klarheit & Lernprogression** | 15 % | Sanfte Steigerung (Einstieg → Anwendung → Vertiefung), keine Gedankensprünge für Nicht-Informatiker, klare Rück-/Vorwärtsverweise. |
| 5 | **Systematische Herausforderungen & Trade-offs** | 10 % | Klärt explizit Schwächen, typische Fehlerquellen, konkrete Lösungen und Alternativen. |
| 6 | **Case Study, Diagramme & Interaktivität** | 10 % | Realistische Fallstudie mit Fokus auf Entscheidungen, starke Grafiken, lauffähiges `uv`-Notebook, interaktives Labor mit sichtbarem Output, 3-stufiger Selbsttest. |
| 7 | **Folien-Prägnanz & Gestaltung (Slidev)** | 10 % | 1 Kerngedanke pro Folie, keine Einzel-Bullets, Code in Code-Blöcken, scharfe Takeaway-Boxen, stabile X/Y-Geometrie bei Aufbau-Serien, max. 2 Literatur-Schlußfolien. |
| 8 | **Sprache, Stil & Glossar-Konsistenz** | 5 % | Klares Fachdeutsch („Sie“, alte Rechtschreibung), kein Hype/Füllwort, keine Gedankenstriche (`—`), `et al.` & $\tau/t$ konsistent, 100 % deckungsgleich mit `glossary.md`. |

#### Abbruch- & Bestehenskriterium der Qualitäts-Schleife
- **Bestanden:** Kein Hard Fail Gate ausgelöst, **gewichtete Gesamtnote ≥ 9,0 / 10** und **keine
  Einzelmetrik < 8,0 / 10**.
- **Korrekturschleife:** Reviewer liefert nummerierte Mängelliste (konkrete Textstelle, Problem,
  Begründung) → Autor überarbeitet gezielt alle Mängel → erneute Bewertung (**maximal 3 Runden**;
  danach Eskalation verbleibender Zielkonflikte an den Menschen).

### 6.4 Geschlossene Selbstverbesserungs-Schleife (Ebene-1-Harness- & Prompt-Improvement)
Damit der Arbeitsprozeß von Kapitel zu Kapitel sowie im Gesamt-Audit nachweisbar besser wird,
arbeitet der Kurs mit einer **geschlossenen, meßbaren Ebene-1-Selbstverbesserungs-Schleife**
(feste Modellgewichte $\theta$, kontinuierliche Verbesserung von Prompt, Prüfkriterien und
Skripten über die drei persistenten Artefakte `AUTHORING_GUIDE.md`, `scripts/check.mjs` und
`research/improvement-log.md`):

1. **Persistentes Log & harte Zielmetriken (`research/improvement-log.md`):** Nach jeder
   abgeschlossenen Kapitel- oder Audit-Runde werden vier objektive Kennzahlen protokolliert:
   - *Nachkorrektur-Runden* bis zur menschlichen Freigabe (Ziel: fallend, $\le 1$),
   - *Wiederholungsrate* bereits früher dokumentierter Fehlerklassen (Ziel: `0`),
   - *First-Pass-Rate* bei `scripts/check --strict` und bei der Folien-für-Folien-Browser-QA,
   - *Automatisierungsgrad* (Anteil deterministisch geprüfter Fehlerklassen in `scripts/check.mjs`).
2. **Fehler-Klassifikation:** Jede menschliche Korrektur wird eingeordnet als *einmaliger
   inhaltlicher Wunsch* oder *wiederkehrender systematischer Fehler* (z. B. Layout-, Stil-,
   Lizenz- oder Prozeßlücke).
3. **Deterministische Prüfung vor Prosa-Regel:** Jede objektiv per Code prüfbare Fehlerklasse
   (alte Rechtschreibung, `—`, `u. a.`, fehlende Eltern-Überschrift `3.` vor `3.1`, kaputte
   Zitat-Keys, Einzel-Bullets, verbotene `NC`/`ND`-Lizenzmarker) wird bevorzugt als
   **automatischer Test in `scripts/check.mjs`** verankert und direkt gegen alle Kapitel geprüft,
   nicht nur als Textwunsch im Prompt.
4. **Expliziter *Keep / Prune / Revert*-Schritt (gegen *Rule Bloat* & *Context Rot*):** Neue
   Regeln werden nur bei kapitelübergreifendem Nutzen aufgenommen und nach 1–2 Durchläufen
   geprüft: Senkt eine Regel bzw. ein Check die Wiederholungsrate nachweislich → **behalten**;
   bläht sie den Prompt ohne meßbaren Effekt auf (oder ist längst in `scripts/check.mjs`
   automatisiert) → **streichen bzw. straffen**.
5. **Menschliche Freigabe (Human-in-the-Loop):** Der Agent schlägt in Schritt E maximal 1–3
   konkrete Änderungen an `scripts/check.mjs` oder `AUTHORING_GUIDE.md` vor und setzt sie erst
   nach explizitem **„Go“** um (verhindert Regel-Drift und *Reward Hacking* gegen eigene Tests).
6. **Rückkopplung in den nächsten Durchlauf:** Schritt A der nächsten Vorlesung (sowie der Start
   des Gesamt-Abschluß-Audits) liest die jüngsten Einträge aus `research/improvement-log.md` ein,
   damit erkannte Fehlerfallen nicht erneut auftreten.

### 6.5 Gesamt-Abschluß-Audit nach Fertigstellung aller 13 Wochen & Anhänge
Sobald alle 13 Vorlesungen und die 4 Anhänge vorliegen, läuft ein **kursweiter Konsistenz-Check**
über sämtliche Inhalte auf Basis von `research/continuity-log.md`, `glossary.md` und
`references.bib`:
- Sind alle Vorwärts- und Rückwärtsverweise zwischen Kapiteln und Anhängen erfüllt und korrekt?
- Sind Gesetzes-/Regulierungsstände, Primärquellen und historische Erfinder-Prioritäten
  kapitelübergreifend abgeglichen?
- Ist die Notation (`et al.`, $\tau$ vs. $t$, Lernrate, Verlustfunktionen) durchgängig gleich?
- Hat jedes Konzept genau einen kanonischen Ort ohne ungewollte Doppel-Erklärungen?
- Sind `LICENSE-CONTENT` (`CC BY-SA 4.0`), `LICENSE-CODE` (`GPL-3.0-or-later`), Lizenz-Footer in
  Webbook/`README.md` sowie die Lizenzkompatibilität aller eingebetteten Medien und Datensätze
  (keine `NC`/`ND`-Assets) abschließend geprüft?
- Besteht der vollständige Lauf von `scripts/check --strict --check-links` über den gesamten Kurs?

---

## 7. Automatisiertes Qualitäts-Audit & Build-Schleife (`scripts/check`)

Nach jeder Erstellung oder Überarbeitung führt der Agent **alle offline-fähigen Prüfungen von
`scripts/check` sowie die Builds von Astro und Slidev in einer automatischen Korrekturschleife
aus, bis sämtliche Builds und Prüfungen mit null Fehlern durchlaufen**:

- **Geltungsbereich:** `scripts/check` prüft automatisch alle Kapitel mit `status: "ready"` (oder
  ein gezieltes Kapitel via `--lecture NN`) und überspringt noch offene `status: "planned"`-Gerüste.
- **Builds:** Astro Webbook und alle fertigen Slidev-Decks bauen ohne Fehler.
- **Folien-Budget:** Richtwert 30–40 Folien; jede Folie trägt `minutes="..."` und ist visuell
  überlappungsfrei.
- **Notebooks:** Schnell-Notebooks (`ci: fast`) laufen fehlerfrei durch; GPU-/API-Notebooks
  (`ci: gpu-or-api`) bestehen Syntax- und Strukturprüfung.
- **Referenzen (IEEE):** Jeder `[@key]`-Schlüssel existiert verifiziert in `references.bib`; keine
  verwaisten Einträge; keine `[PRÜFEN]`-Platzhalter im finalen Kapiteltext.
- **Zitate & Freigaben:** Wörtliche Zitate ≤ 2 Sätze mit Quellenangabe. Im Entwurfsmodus meldet
  `scripts/check` offene `[ZITAT-PRÜFEN]`-Marker als menschliche Prüfliste; im Release-Modus
  (`scripts/check --strict`) scheitert jeder ungelöste `[ZITAT-PRÜFEN]`-Marker, sofern das Zitat
  nicht in `research/verified-quotes.md` bestätigt oder freigegeben wurde.
- **Grafiken, Glossar, Stil & Links:** Jede Grafik hat Quellskript oder Lizenzangabe, deutsche
  Bildunterschrift und Alt-Text; Begriffe konsistent mit `glossary.md`; `scripts/check.mjs` prüft
  zudem deterministisch auf `u. a.`, `pip install`, `(IEEE)` in Literatur-Überschriften, die
  verbindliche Kapitel-Reihenfolge (*`## Zusammenfassung` → `## Ausblick` → `## Selbsttest und Übungen` → `## Literatur und weitere Links`*), häufige
  Neue-Rechtschreibungs-Fallen, verbotene `NC`/`ND`-Lizenzmarker, Zeitstempel/Füllwörter
  (`(Stand 202x)`, `ehrlicher Test`) sowie tote interne Kapitel-/Anhangs-Links; externe Links
  werden mit `scripts/check --check-links` lokal (mit Netzwerk) sowie automatisch in GitHub Actions
  geprüft.

---

## 8. Quick Pre-Submit Checkliste (vor jeder Übergabe kurz abhaken)

1. Startet Abschnitt 1 mit einem konkreten Alltags-Hook (kein generisches KI-Gerede) und ist die
   Überschriften-Hierarchie lückenlos (`3.` vor `3.1`)?
2. Durchgehend höfliches **„Sie“**, alte deutsche Rechtschreibung, kein Hype, keine Füllwörter
   (*„ehrlich“*, *„(Stand 2026)“*), keine Gedankenstriche (`—`)?
3. Einheitliche Notation (`et al.` statt `u. a.` bei Autoren, $\tau$ für Schwellenwerte, $t$ für
   Zeit/Schritt) und keine fest kodierten Bibliotheksversionen im Fließtext?
4. Typische systematische Herausforderungen und konkrete Gegenmaßnahmen explizit behandelt?
5. Alle Folien folgen den Design-Regeln: 1 Kerngedanke pro Folie, keine Einzel-Bullets, Code
   immer im Code-Block, scharfe Takeaway-Boxen, stabile X/Y-Ausrichtung bei Aufbau-Serien,
   Literatur auf maximal 2 Schlußfolien?
6. Alle Diagramme & SVGs auf Schriftgröße, Zeilenumbrüche, Pfeilrichtungen und das strikte
   Rot-Farb-Protokoll geprüft?
7. Jede Case Study besitzt reale, reproduzierbare Meßwerte, eigene Ergebnis-Folien und ein
   interaktives Labor direkt am Ende der jeweiligen Fallstudie (Nummerierung ab `1`, Erklärtext
   je Tab, sichtbare Output-Box)?
8. Alle Quellen per IEEE-Key `[@key]` verifiziert in `references.bib`; Zitate geprüft oder in
   `research/verified-quotes.md` freigegeben; alle Drittdaten/-bilder `CC BY-SA 4.0`-kompatibel
   (keine `NC`/`ND`-Assets) mit Lizenzangabe?
9. Englische Fachbegriffe bei Erstnennung in Klammern und in `glossary.md` ergänzt?
10. Code & Notebooks nutzen `uv` (und bei PyTorch `cuda → mps → cpu`); Selbsttest im Format
    `Stufe 1/2/3` mit `:::vertiefung`-Lösungshinweisen?
11. `research/continuity-log.md` und (in Schritt E) `research/improvement-log.md` aktualisiert,
    `scripts/check --strict` und Builds ohne Fehler?
12. Vollständige Folien-für-Folien- und Webbook-Browser-QA bestanden (alle Tabs, SVGs und
    Layouts geprüft)?
13. Nach menschlicher Abnahme: Schritt E durchgeführt (Fehler klassifiziert, *Keep/Prune/Revert*
    geprüft, ggf. max. 1–3 konkrete Harness-/Check-Verbesserungen zur Freigabe vorgeschlagen)?
