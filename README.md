# Data Science, Machine Learning & Künstliche Intelligenz (`data-science-ml-ai`)

> **English Edition (Beta — Human Review in Progress):** A complete English translation of all 13 lectures, the course wrap-up, appendices, Slidev decks, interactive browser labs, and notebooks is now live at [`/en/`](https://jenskohl.github.io/data-science-ml-ai/en/) (`lectures/en/`). The English edition is currently undergoing final review; the German edition at `/` (`lectures/de/`) remains the authoritative reference for now. Feedback and phrasing suggestions are welcome via [GitHub Issues](https://github.com/JensKohl/data-science-ml-ai/issues) or the 1-click feedback links at the bottom of every chapter.

Offener, interdisziplinärer 13-Wochen-Kurs als **Webbook (ausführliches Vorlesungsskript)**, **interaktive 90-Minuten-Präsentationsfolien (Slidev, ohne PowerPoint oder Office)**, **interaktive Browser-Labore** und **reproduzierbare Python-Notebooks (`uv` + Google Colab)** aus einer einzigen Markdown-Quelle (**Single Source of Truth**).

- **Webbook Deutsch (Referenzausgabe):** https://jenskohl.github.io/data-science-ml-ai/
- **Webbook English (Beta — Review in Progress):** https://jenskohl.github.io/data-science-ml-ai/en/
- **Repository:** https://github.com/JensKohl/data-science-ml-ai
- **Glossar (DE ↔ EN):** [`glossary.md`](./glossary.md) · online unter `/glossar/`
- **Open Source & Charity-Spende („Wall of Good“):** [`WALL_OF_GOOD.md`](./WALL_OF_GOOD.md) · online unter `/spenden/`

---

## Kursüberblick (13 Vorlesungen + Abschluß + Anhänge)

| Teil | Kapitel | Fokus |
|---|---|---|
| **Teil I: Grundlagen** | **VL 01–03** | Einführung & Übersicht, Data Science & EDA, Unüberwachtes Lernen (Clustering, Anomalien, Embeddings) |
| **Teil II: Klassisches ML** | **VL 04–06** | Regression (Loss, Gradient Descent, Regularisierung), Klassifikation (Bäume, Random Forest, XGBoost), Evaluation (Leakage, Bayes, Kosten-Schwellenwert $\tau$, Imbalanced Data, MLOps) |
| **Teil III: Deep Learning & Verantwortung** | **VL 07–09** | Neuronale Netze & PyTorch, Computer Vision & CNNs (Transfer Learning), Explainable AI (SHAP, Grad-CAM), Fairness & EU AI Act |
| **Teil IV: GenAI, Agenten & RL** | **VL 10–13** | Sequenzen, Transformer & LLMs, Generative AI für Texte und Bilder (Prompting, RAG, Diffusion), Agentic AI (ReAct, Guardrails, Evals), Reinforcement Learning (PPO, RLHF, DPO, STaR, GRPO/RLVR) |
| **Abschluß & Anhänge** | **★, A–C, E1, E2, F** *(D Platzhalter)* | Großer Kurs-Abschluß, Programmier- & Entwicklungsumgebung (`uv`/Colab/Marimo), Mathematik-Werkzeugkasten, Zeitreihen & Prognosen, Fallbeispiel E1 (Titanic End-to-End), Fallbeispiel E2 (Productionalizing Agents), Zukunftsthemen |

Die vollständigen Qualitäts-, Zitations-, Review- und Bauvorgaben sind in [`AUTHORING_GUIDE.md`](./AUTHORING_GUIDE.md) dokumentiert.

---

## Projektstruktur

- `AUTHORING_GUIDE.md`: Verbindlicher Master-Prompt und Qualitätsstandard (IEEE-Zitation, Zitat-Guardrails, 8-Metriken-Review-Schleife).
- `lectures/de/` & `lectures/en/`: **Single Source of Truth** (eine `.md`-Datei pro Vorlesung bzw. Anhang; deutsche Referenzausgabe unter `lectures/de/`, vollständige englische Beta-Ausgabe im Review unter `lectures/en/`).
- `assets/diagrams/` & `assets/figures/`: Gemeinsame Mermaid- (`.mmd`), Draw.io-SVG-Diagramme (`.drawio.svg`) und reproduzierbare Python-Grafiken (`assets/figures/src/*.py`).
- `notebooks/`: Interaktive **Marimo**-Notebooks (`marimo/*.py`) sowie **Google-Colab-/`uv`-Notebooks** (`exercises/*.ipynb`, `solutions/*.ipynb`).
- `examples/`: Eigenständige, lauffähige `uv`-Praxisprojekte (`wiki_research_agent/`, `tabular_autoresearch/`, `qwen3_lora_rlvr/`).
- `references.bib` & `glossary.md`: Zentrale verifizierte Literaturdatenbank (IEEE `[1]`) und kanonisches DE↔EN-Glossar.
- `slides/`: **Slidev (`sli.dev`)** mit eigenem dunklen 16:9-Thema (`slides/styles/index.css`).
- `web/`: **Astro 5 + Tailwind v4** Webbook (Source Serif 4, JetBrains Mono, DM Sans, Hell-/Dunkelmodus, Fokusmodus, Volltextsuche, Konzeptkarte, Glossar, Druck-CSS, KaTeX, Mermaid, i18n-Vorbereitung in `web/src/i18n/de.ts`).
- `scripts/`: `build-slides.mjs`, `build-notebooks.mjs` und `check.mjs` (automatisiertes Qualitäts-Audit).

---

## Single-Source-Marker in Markdown

| Tag in `lectures/de/*.md` | Webbook (Skript) | 90-Min-Folien (Slidev) |
|---|---|---|
| Normaler Markdown-Text | Sichtbar (vollständige Prosa) | Ausgeblendet |
| `:::slides-and-book{minutes="3" subtitle="..."}` | **Sichtbar** (nahtlos im Buchfluß) | **Sichtbar** (Folie + Speaker Notes) |
| `:::slides-only{layout="..." minutes="2"}` | Ausgeblendet | **Sichtbar** (Kapiteltrenner & Kurzfolien) |
| `:::vertiefung{title="..."}` | **Sichtbar** (aufklappbare Vertiefungsbox) | Ausgeblendet |
| `:::marimo{...}` | **Sichtbar** (interaktives Labor + `.py`) | Ausgeblendet |

---

## Befehle (Entwicklung, Build & Audit)

```bash
# Abhängigkeiten installieren (einmalig)
npm install
npm --prefix slides install
npm --prefix web install

# Einzelne Vorlesung live präsentieren (Slidev Presenter Mode + HMR)
npm run slides:dev -- 01

# Webseite + Slidev-Folien lokal starten
npm run dev

# Kompletter Produktions-Build (alle fertigen Slidev-Decks + Astro-Webbook)
npm run build

# Automatisiertes Qualitäts-Audit (Entwurf / Release / mit Link-Prüfung)
npm run check
npm run check -- --strict
npm run check -- --check-links

# Python-Umgebung für Grafikskripte, Fallstudien & Notebooks synchronisieren
uv sync

# Beispiel: Reproduzierbares Grafikskript mit uv ausführen
uv run python assets/figures/src/08_generate_figures.py
```

---

## Dual-Lizenz, Marken-Vorbehalt & Zitation

Dieser Kurs steht unter einer **ShareAlike-/Copyleft-Dual-Lizenz**, so daß Inhalte und Code dauerhaft frei nutzbar, änderbar und unter gleichen offenen Bedingungen weitergebbar bleiben:

- **Inhalte (Webbook, Markdown-Skripte, Slidev-Folien, eigene Diagramme & Abbildungen):** **[`CC BY-SA 4.0`](./LICENSE-CONTENT)**
- **Quellcode (Web-App, Build-Skripte, Notebooks, Beispiele & Grafik-Skripte):** **[`GPL-3.0-or-later`](./LICENSE-CODE)**

**Wichtige Ausnahmen in [`LICENSE-CONTENT`](./LICENSE-CONTENT):**
1. **Marken-/Logo-Vorbehalt:** Das Logo der Hochschule Fresenius (`slides/styles/fresenius-logo.jpeg`) ist ausdrücklich **nicht** unter `CC BY-SA 4.0` lizenziert.
2. **Dritt-Bild-/Videozitate (§ 51 UrhG):** Einzeln gekennzeichnete Drittabbildungen und Videoausschnitte sind ausschließlich im Rahmen des wissenschaftlichen Zitatrechts eingebunden und vollständig in `LICENSE-CONTENT` gelistet.

**Zitieren:** Nutzen Sie auf GitHub direkt den Button **„Cite this repository“** (gespeist aus [`CITATION.cff`](./CITATION.cff)) für fertiges BibTeX oder APA.

---

## Forking- & Reuse-Guide für Lehrende

Sie möchten diesen Kurs für Ihre eigene Vorlesung, Hochschule oder Schulung forken und anpassen? Das ist ausdrücklich erwünscht! In fünf Schritten machen Sie Ihren Fork startklar:

1. **Repository forken** und in `web/src/course.config.ts` Titel, Dozentenname, Semester, `repoUrl` sowie optional die Giscus-IDs (`repoId`, `categoryId`) für Ihr eigenes Repository eintragen.
2. **Hochschul-Logo austauschen oder entfernen (verbindlich!):**
   - Ersetzen Sie `slides/styles/fresenius-logo.jpeg` durch Ihr eigenes Institutionslogo **oder** entfernen Sie den Block `.slidev-layout::before` in `slides/styles/index.css` (Zeilen 46–71).
   - Aktualisieren Sie den Hinweis auf Ihr Logo bzw. löschen Sie die alte Datei vollständig aus Ihrem Fork.
3. **Drittmedien (§ 51 UrhG) prüfen:** Prüfen Sie anhand der Liste in [`LICENSE-CONTENT`](./LICENSE-CONTENT), welche wissenschaftlichen Bild-/Videozitate für Ihren eigenen Lehrkontext passen, und entfernen Sie alle Dateien, die Sie nicht im Zitatzweck nutzen.
4. **Inhalte im Single-Source-Markdown anpassen:** Bearbeiten Sie die Dateien in `lectures/de/` (oder legen Sie eine neue Sprachfassung unter `lectures/en/` samt `web/src/i18n/en.ts` an) und prüfen Sie Ihre Änderungen mit `npm run check -- --strict`.
5. **Lizenz- & Namensnennung erhalten:** Behalten Sie die `CC BY-SA 4.0`- und `GPL-3.0-or-later`-Lizenzdateien bei und verweisen Sie auf das Ursprungsprojekt (`Dr. Jens Kohl: data-science-ml-ai`).

---

## Transparenz zur Entstehung

- **Basis:** Struktur, Beispiele, Fallstudien, Umfang und didaktische Progression dieses Kurses beruhen auf eigenen, über mehrere Semester gewachsenen Hochschulunterlagen und Notebooks von Jens Kohl.
- **Ausarbeitung:** Die ausführliche Ausarbeitung als Single-Source-Webbook, Diagramm-Entwürfe, interaktive Browser-Labore, Code-Beispiele und automatisierte Qualitätschecks entstanden im Tandem mit Google Gemini entlang des vollständig offenen [`AUTHORING_GUIDE.md`](./AUTHORING_GUIDE.md).
- **Steuerung & Verantwortung:** Konzeption, Steuerung, Quellen- und Meßwertprüfung, kritisches Review sowie die gesamte fachliche Verantwortung liegen vollständig bei **Jens Kohl**.

---

## Open Source & Charity-Spende

Dieses gesamte Lehrbuch samt Folien, Code und Notebooks ist dauerhaft kostenlos und frei zugänglich, ohne Bezahlschranke, ohne Werbung und ohne Tracking. Falls Ihnen das Webbook oder die Folien im Studium, Beruf oder anderweitig geholfen haben, würde ich mich sehr über eine kleine **Spende an eine gemeinnützige Organisation Ihrer freien Wahl** freuen.

Alle Details (auf Deutsch und Englisch) sowie die gemeinsame **„Wall of Good“** finden Sie unter [`WALL_OF_GOOD.md`](./WALL_OF_GOOD.md) und auf der Webseite unter `/spenden/`.
