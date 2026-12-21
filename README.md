# Data Science, Machine Learning & Künstliche Intelligenz (`data-science-ml-ai`)

> **Status: Aufbau / Entwurf (Work in Progress)**  
> Dieser Kurs befindet sich derzeit im schrittweisen Aufbau. **Vorlesung 01** (*Einführung & Übersicht*) und **Vorlesung 02** (*Grundlagen Data Science*) sind vollständig ausgearbeitet; die weiteren Vorlesungen (03–13) sowie die Anhänge folgen Kapitel für Kapitel.

Offener, interdisziplinärer 13-Wochen-Kurs als **Webbook (ausführliches Vorlesungsskript)** und **interaktive 90-Minuten-Präsentationsfolien (Slidev, ohne PowerPoint oder Office)** aus einer einzigen Markdown-Quelle (**Single Source of Truth**).

- **Webbook (GitHub Pages, ab Veröffentlichung):** https://jenskohl.github.io/data-science-ml-ai/
- **Repository:** https://github.com/JensKohl/data-science-ml-ai

Die vollständigen Qualitäts-, Zitations-, Review- und Bauvorgaben sind in [AUTHORING_GUIDE.md](AUTHORING_GUIDE.md) dokumentiert.

## Projektstruktur

- `AUTHORING_GUIDE.md`: Verbindlicher Master-Prompt und Qualitätsstandard (inkl. IEEE-Zitation, Zitat-Guardrails und 8-Metriken-Review-Schleife).
- `course_outline.md`: Abgestimmter 13-Wochen-Kursplan (4 Akte + Anhang A bis D).
- `lectures/de/`: **Single Source of Truth** (eine `.md`-Datei pro Vorlesung bzw. Anhang; Englisch später unter `lectures/en/`).
- `assets/diagrams/` & `assets/figures/`: Gemeinsame Mermaid- (`.mmd`), Draw.io-SVG-Diagramme (`.drawio.svg`) und reproduzierbare Python-Grafiken (`assets/figures/src/*.py`).
- `notebooks/`: Interaktive **Marimo**-Notebooks (`marimo/*.py` für WASM & Marimo Playground) sowie **Google-Colab**-Notebooks (`exercises/*.ipynb`, `solutions/*.ipynb`).
- `references.bib` & `glossary.md`: Zentrale verifizierte Literaturdatenbank (IEEE `[1]`) und kanonisches DE↔EN-Glossar.
- `research/`: Material-Analysen (`inventory/`), Primärquellen-Protokolle (`literature/`), `positioning.md`, `continuity-log.md`, `unverified.md` und `verified-quotes.md`.
- `slides/`: **Slidev (`sli.dev`)** mit eigenem dunklen 16:9-Thema (`slides/styles/index.css`).
- `web/`: **Astro 5 + Tailwind v4** Webbook im Stil von `claude-code-from-source.com` (Source Serif 4, JetBrains Mono, DM Sans, Hell-/Dunkelmodus, Fokusmodus, Volltextsuche, interaktive Konzeptkarte, KaTeX, Mermaid).
- `scripts/`: `build-slides.mjs`, `build-notebooks.mjs` und `check.mjs` (automatisiertes Qualitäts-Audit).

## Single-Source-Marker in Markdown

| Tag in `lectures/de/*.md` | Webbook (Skript) | 90-Min-Folien (Slidev) |
|---|---|---|
| Normaler Markdown-Text | Sichtbar (vollständige Prosa) | Ausgeblendet |
| `:::slides-and-book{minutes="3" subtitle="..."}` | **Sichtbar** (nahtlos im Buchfluss) | **Sichtbar** (Folie + Speaker Notes) |
| `:::slides-only{layout="..." minutes="2"}` | Ausgeblendet | **Sichtbar** (Kapiteltrenner & Kurzfolien) |
| `:::vertiefung{title="..."}` | **Sichtbar** (aufklappbare Vertiefungsbox) | Ausgeblendet |
| `:::marimo{...}` | **Sichtbar** (WASM + Marimo Playground + `.py`) | Ausgeblendet |

## Befehle

```bash
# Abhängigkeiten installieren (einmalig)
npm install
npm --prefix slides install
npm --prefix web install

# Einzelne Vorlesung live präsentieren (Slidev Presenter Mode + HMR)
npm run slides:dev -- 01

# Webseite + fertige Slidev-Folien lokal starten
npm run dev

# Kompletter Produktions-Build (für GitHub Pages)
npm run build

# Automatisiertes Qualitäts-Audit (Entwurf / Release / mit Link-Prüfung)
npm run check
npm run check -- --lecture 01 --strict
npm run check -- --check-links

# Marimo-Notebooks als WebAssembly für den Browser exportieren (erfordert uv)
npm run notebooks:wasm

# Python-Umgebung für alle Grafikskripte, Fallstudien & lokalen Notebooks (VL 01–13) synchronisieren
uv sync

# Beispiel: Reproduzierbares Grafikskript oder lokales Notebook mit uv ausführen
uv run python assets/figures/src/08_generate_figures.py
```
