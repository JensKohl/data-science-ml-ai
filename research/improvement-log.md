# Kontinuierliches Selbstverbesserungs-Log (`improvement-log.md`)

> Dieses Log dokumentiert die geschlossene **Ebene-1-Selbstverbesserungs-Schleife** gemäß Abschnitt 6.4 von [`AUTHORING_GUIDE.md`](../AUTHORING_GUIDE.md) über die festen Governance-Artefakte `AUTHORING_GUIDE.md`, `scripts/check.mjs` und `research/improvement-log.md`.

---

## 1. Kernmetriken über die Post-VL-13-Finalisierung (Phasen 5.1 bis 5.5)

| Runde / Phase | Umfang | Nachkorrektur-Runden (Ziel: $\le 1$) | Wiederholungsrate bekannter Fehlerklassen (Ziel: `0`) | First-Pass `scripts/check --strict` | Deterministische Check-Regeln in `scripts/check.mjs` |
|---|---|---:|---:|---|---:|
| **Phase 5.1** *(Gesamt-Audit)* | Inventur über VL 01–13, `kurs-abschluss.md`, `notebooks/`, `assets/`, `web/` | 0 *(reine Analyse)* | Ausgangsbasis (21× `u. a.`, 19× getrennte Zitate, 3× neue Rechtschreibung, 5× Füllwörter/Zeitstempel, 2× `pip install`) | `PASS` *(Regeln noch nicht automatisiert)* | 8 Basis-Checks |
| **Phase 5.2a** *(Harness + VL 01–06 + NB 02/04)* | Erweiterung `AUTHORING_GUIDE.md` & `scripts/check.mjs`, `BASE_PATH`-Fix, Konsolidierung VL 01–06, $t \to \tau$, Kollege-KI-SVGs, `§ 51 UrhG`, NB VL 02 & 04 | 1 | `0` ab Aktivierung der neuen Checks | `0 Fehler, 0 Warnungen` nach Konsolidierung | **17 deterministische Checks** (+9 neue Regeln) |
| **Phase 5.2b** *(VL 07–13 + `examples/` + Slidev-Review)* | Konsolidierung VL 07–13 & `kurs-abschluss.md`, `examples/qwen3_lora_rlvr/`, `examples/tabular_autoresearch/`, Voll-Review aller 13 Slidev-Decks (9 Einzel-Bullets bereinigt) | 0 | `0` | `0 Fehler, 0 Warnungen` (First Pass nach Abschluß) | 17 deterministische Checks |
| **Phase 5.3** *(Anhänge A–C, E1, E2, F)* | 6 vollständige Referenz- & Fallbeispiel-Kapitel (Anhang D bewußt `planned`), Notebook `e1_titanic_end_to_end.ipynb`, 6 neue reproduzierbare Grafiken | 0 | `0` | `0 Fehler, 0 Warnungen` (First Pass) | 17 deterministische Checks (+`/glossar/`, `/spenden/` in Phase 5.4) |
| **Phase 5.4** *(Webbook-Politur, Lizenzen, Feedback, Charity, i18n)* | `LICENSE-CONTENT`, `LICENSE-CODE`, `CITATION.cff`, `WALL_OF_GOOD.md`, `README.md`, Startseite, `ConceptMap`, `/glossar/`, `/spenden/`, Giscus- & PR/Issue-Feedback, Druck-CSS, `web/src/i18n/de.ts`, CI-Caching | 0 | `0` | `0 Fehler, 0 Warnungen` (First Pass) | 17 deterministische Checks (inkl. `/glossar/`, `/spenden/` Link-Validierung) |
| **Phase 5.5** *(Aufräumen, CI-Feinschliff, Voll-Build & Browser-Endabnahme)* | Entfernen von 18 ungenutzten Alt-Grafiken & Caches, `.gitignore`-Härtung, `course_outline.md`, `.github/FUNDING.yml`, CI-Cache-Fix, Voll-Build (13 Decks + Webbook) & Browser-QA | 0 | `0` | `0 Fehler, 0 Warnungen` (First Pass) | 17 deterministische Checks + CI-Gate in `deploy.yml` |
| **Phase 5.6** *(100-%-Slidev-Abschluß-Scan VL 01–13 vor Public-Switch)* | Vollscan aller 529 gebauten Folien & 91 SVGs im echten Chrome (`980×552` & `1440×900`): 40 deckspezifische IDs + `CSS-1` (IEEE-Tooltips) + flexibles `.ml-diagram-lg`-CSS, 6 SVGs & 12 Kapitel gezielt bereinigt und visuell nachverifiziert | 1 *(2 Mikro-Nachpolituren VL 02/06)* | `0` für bestehende 17 Checks *(5 neue visuelle Klassen identifiziert)* | `0 Fehler, 0 Warnungen` (First Pass) | 17 deterministische Checks + Headless-Chrome-DOM-/SVG-Audit |
| **Phase 5.6** *(360°-Release-Audit & gezielte Bereinigung)* | Vollständiges Read-Only-Audit über alle 23 Webbook-Seiten, 504 Slidev-Folien, 19 Demos, 24 Notebooks, 3 `examples/` & Release-Dateien; Umsetzung aller freigegebenen IDs (u. a. `safe_path`-Security-Fix, `bibtex-ieee.mjs`-Klammerparser, GD-Divergenz- & JS-GB-Fix, Dark-Mode-Video-Fix, Titanic-Vollausbau + VL-03-Notebooks, neue Grafiken & Triebwerk-Blueprint) | 0 | `0` | `0 Fehler, 0 Warnungen` (First Pass) | 17 deterministische Checks + balancierter BibTeX-Parser |

---

## 2. Meilensteine deterministischer Prüfungen (`scripts/check.mjs`)

Statt wiederkehrende Stil- oder Strukturregeln nur als Prosa im Prompt zu pflegen, wurden in Phase 5.2a **neun weitere Fehlerklassen deterministisch in [`scripts/check.mjs`](../scripts/check.mjs)** verankert und anschließend in `.github/workflows/deploy.yml` als verpflichtendes CI-Gate (`node scripts/check.mjs --strict`) vor jedem Build geschaltet:

1. **Autoren-Notation (`u. a.`):** Automatische Erkennung von `u. a.` in Prosa und Zitaten (verbindlich: `et al.` bzw. ausgeschriebenes „unter anderem“).
2. **`uv`-Disziplin (`pip install`):** Prüfung aller Markdown-Kapitel und sämtlicher `.ipynb`-Notebooks (`notebooks/exercises/` & `notebooks/solutions/`) auf nicht-Colab-`pip install`-Zeilen.
3. **Einheitliche Literatur-Überschriften:** Sperre gegen `(IEEE)` in `##`/`###`-Überschriften sowie Pflichtprüfung auf kanonisches `### Literaturverzeichnis` in Abschnitt 8.
4. **Verbindliche Kapitel-Endstruktur:** Harte Reihenfolgeprüfung `## Zusammenfassung` → `## Ausblick` → `## Selbsttest und Übungen` → `## Literatur und weitere Links` über alle 13 Vorlesungen.
5. **Alte deutsche Rechtschreibung:** Deterministischer Detektor für die häufigsten Neue-Rechtschreibungs-Fallen (`dass`, `muss`, `müsste`, `lässt`, `Schluss`, `Abschluss`, `Prozess`, `Kompromiss`, `Kompass`, `bewusst`, `passt`, `verlässlich`, `sodass`) bei korrekter Ausnahme für `Prozesse`/`Prozesses`.
6. **Lizenz-Schutz (`NC`/`ND`-Sperre):** Hard-Error bei jedem `CC BY-NC`, `CC BY-ND`, `NC-SA` oder `NC-ND`-Marker zum Schutz der `CC BY-SA 4.0`-Kompatibilität.
7. **Anti-Hype- & Zeitstempel-Schutz:** Warnung bei `(Stand 202x)` sowie Füllwort-Kombinationen wie `ehrlicher Test` / `ehrliche Evaluation`.
8. **IEEE-Mehrfachzitate:** Prüfung gegen getrennte Klammern (`[@a], [@b]` → verpflichtend `[@a; @b]`).
9. **Interne Kapitel-, Anhangs- und Sonderseiten-Links:** Validierung aller internen Ziele (`/01-...` bis `/13-...`, `/anhang-...`, `/kurs-abschluss/`, `/glossar/`, `/spenden/`) gegen die tatsächlich existierenden Slugs.

---

## 3. Fehler-Klassifikation & *Keep / Prune / Revert*-Bewertung

| Erkenntnis / Maßnahme | Klassifikation | Bewertung (*Keep / Prune / Revert*) | Begründung |
|---|---|---|---|
| **Deterministische Stil-, Struktur- & Lizenz-Checks in `scripts/check.mjs`** | Wiederkehrende systematische Fehlerklasse | **Keep** | Senkte die Wiederholungsrate über Phase 5.2b, 5.3, 5.4 und 5.5 auf exakt `0` (First Pass ohne Warnungen). |
| **`BASE_PATH`-Rewriter in `web/src/plugins/remark-lecture-directives.mjs`** | Systematische GitHub-Pages-Infrastrukturlücke | **Keep** | Verhindert kaputte interne HTML-Links unter Subpath-Deployments (`/data-science-ml-ai/...`). |
| **Explizite Trennung `LICENSE-CONTENT` (`§ 51 UrhG` + Marken-Vorbehalt) vs. eigene `CC BY-SA 4.0`-SVGs** | Systematische Urheberrechts- & Reuse-Anforderung | **Keep** | Ermöglicht saubere öffentliche Veröffentlichung unter `CC BY-SA 4.0` und klares Forking durch externe Lehrende. |
| **Expliziter Slidev-Einzel-Bullet- & Layout-Check in der Browser-QA** | Wiederkehrende Layout-Fehlerklasse | **Keep** *(zukünftiger Kandidat für deterministische Prüfung in `scripts/check.mjs`)* | In Phase 5.2b wurden noch 9 Einzel-Bullets über alle 13 Decks gefunden und bereinigt; bei neuen Kapiteln (z. B. Anhang D oder `lectures/en/`) lohnt ein automatischer Check auf Einzel-Bullets in `:::slides-*`-Blöcken. |
| **Prosa-Duplikate in `AUTHORING_GUIDE.md` für bereits automatisierte Regeln** | Potentieller *Rule Bloat* | **Prune (kompakt halten)** | `AUTHORING_GUIDE.md` Abschnitt 7 bündelt bereits alle deterministischen Prüfungen kompakt an einem Ort; weitere Detail-Listen gehören in Code (`scripts/check.mjs`), nicht als redundante Prosa in den Guide. |
| **Inkrementelles Slidev-Caching in `.github/workflows/deploy.yml`** | Build- & CI-Effizienz | **Keep** *(in Phase 5.5 um `notebooks/**` im Cache-Key ergänzt)* | Verkürzt Web-/Text-Deployments deutlich, ohne veraltete Notebook-Exports in `web/public/notebooks/` zu riskieren. |
| **Roh-LaTeX (`$...$`) in HTML-Captions (`<span>`) in Slidev** | Wiederkehrende Rendering-Fehlerklasse *(8× in VL 03–05 gefunden)* | **Keep** *(Kandidat für deterministischen Check in `scripts/check.mjs`)* | Markdown-KaTeX wird innerhalb von rohen HTML-Tags (`<span>`) von Slidev nicht geparst; konsequent HTML (`<em>k</em>`, `<em>R</em><sup>2</sup>`, Unicode-Symbole) nutzen. |
| **Flexibles `.ml-diagram-lg`-Scaling & edge-sichere IEEE-Hover-Tooltips (`slides/styles/index.css`)** | Systematische CSS-Layout-Fehlerklasse *(8 Diagramm-Clippings in VL 07–10; 202 Tooltip-Kantenrisiken)* | **Keep** | `max-height: min(..., calc(100% - 2.6rem))` + `flex: 0 1 auto; min-height: 0` verhindert vertikales Clipping bei 2-zeiligen Titeln; `display: none` bis `:hover` + `overflow: visible` auf `.ml-body` + Rand-Ausrichtung verhindert abgeschnittene Tooltips. |
| **Chrome-`getBBox()`-SVG-Prüfung & Rot-Protokoll-Audit auf Guardrail-Boxen** | Wiederkehrende Diagramm-Fehlerklasse *(5 SVG-Textüberläufe + 1 Rot-Verstoß in VL 12)* | **Keep** | Reines DOM-Audit prüft `<img src="...svg">` nur als Rechteck; erst das isolierte Rendern jeder `.svg` in Chrome erkennt abgeschnittene Fußzeilen und überlaufende Box-Labels sowie Rot auf Schutz-Boxen. |

---

## 4. Nächste empfohlene Ausbaustufen (nach Public Release)

Für zukünftige Erweiterungen (insbesondere Ausarbeitung von **Anhang D: Projektarbeit** sowie Start der englischen Fassung **`lectures/en/`**) empfehlen sich maximal drei fokussierte Harness-Schritte (nach menschlicher Freigabe):
1. **Einzel-Bullet-Prüfung in `scripts/check.mjs`:** Automatisches Melden von Listen mit genau einem Stichpunkt innerhalb von `:::slides-and-book`- und `:::slides-only`-Blöcken.
2. **Mehrsprachiger `check.mjs`-Lauf (`--lang en`):** Abschalten der deutschsprachigen Rechtschreibprüfung für `lectures/en/` bei Beibehaltung aller Zitations-, Struktur-, Lizenz- und Link-Checks.
3. **Periodischer CI-Link-Check (z. B. monatlicher `schedule`-Workflow):** Führt `node scripts/check.mjs --strict --check-links` automatisch gegen externe Paper- und Kurs-URLs aus, ohne reguläre Push-Deployments durch temporäre Drittserver-Ausfälle zu blockieren.
