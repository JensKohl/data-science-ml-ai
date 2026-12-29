# Translation Guide & English Style Standard (`lectures/en/`)

This document is the binding counterpart to [`AUTHORING_GUIDE.md`](./AUTHORING_GUIDE.md) for the English edition of **Introduction to Machine Learning & Artificial Intelligence**. Every English lecture, appendix, diagram, figure, interactive lab, and notebook must follow these rules.

---

## 1. Core Decisions & Architecture

```yaml
TARGET_LANGUAGE: en-US                       # American English (matches glossary.md: Generalization, Standardization, Regularization)
SOURCE_OF_TRUTH_DURING_ROLLOUT: lectures/de/ # Flips to lectures/en/ on Switchover Day
EN_LECTURES_DIR: ./lectures/en/              # Single Source of Truth for EN Webbook + EN Slidev decks
EN_ASSETS_DIAGRAMS: ./assets/diagrams/en/    # Translated .drawio.svg / .mmd diagrams
EN_ASSETS_FIGURES: ./assets/figures/en/      # Translated charts (generated via --lang en from assets/figures/src/*.py)
EN_MARIMO_HTML: ./web/public/marimo/en/      # Translated standalone browser labs
EN_NOTEBOOKS_DIR: ./notebooks/en/            # marimo/*.py, exercises/*.ipynb, solutions/*.ipynb
SHARED_ASSETS: references.bib, glossary.md, datasets/, raw photos/videos/GIFs in assets/figures/
SYNC_TRACKER: ./research/translation-sync.json
URL_STRATEGY: Option 1                       # DE stays at / during rollout, EN at /en/; Switchover moves DE to /de/ with redirect stubs + / -> /en/
```

---

## 2. Voice, Register & Style Rules

- **Direct, clear academic prose (American English):** Translate German formal *„Sie“* into natural, direct English *“you”*. Sound like an expert who enjoys teaching: clear, concrete, opinionated where helpful (*“In practice, this method is rarely your first choice because…”*), neither dry bureaucratic jargon nor marketing copy.
- **No hype, no filler, no em-dashes (`—`):** Same discipline as `AUTHORING_GUIDE.md` §2.3. Avoid *“groundbreaking”*, *“revolutionary”*, *“in today's fast-paced world”*, timestamps like `(as of 2026)`, filler phrases (*“honest test”*), and em-dashes (`—`). Use commas, colons, parentheses, or two clean sentences instead.
- **Idiomatic English — never "Denglisch":** Restructure nested German subordinate clauses and nominalizations (*Substantivstil*) into active, crisp English sentences.
- **Canonical terminology from `glossary.md`:** Always use the exact English term listed in [`glossary.md`](./glossary.md).
- **Strip redundant parenthetical glosses:** In `lectures/de/`, first mentions look like `Überanpassung (Overfitting)` or `Merkmal (Feature)`. In English, **drop the German gloss** and write clean idiomatic English (`overfitting`, `feature`) — never `Overfitting (Overfitting)`.
- **Uniform notation:**
  - Always use **`et al.`** for multi-author citations.
  - Always use **$\tau$** for decision thresholds and **$t$** for time/sequence steps.
  - Never hardcode Python/JS library versions in prose (versions belong in `pyproject.toml`, `uv.lock`, and `package.json`).
  - Keep **IEEE citations (`[@key]`, `[@k1; @k2]`)** 100% identical to `lectures/de/` so `references.bib` stays shared with zero drift.

---

## 3. Quotes, Sources & Cultural/Dataset Conventions

1. **Never back-translate English quotes!** Most papers and books cited in this course (Vaswani et al., Breiman, Sutton & Barto, Molnar, Huyen, Willison, etc.) were originally written in English. Always check `research/verified-quotes.md` and `research/literature/` and use the **exact verified English original** rather than translating a German paraphrase back into English.
2. **Preserve dataset reproducibility:** Keep filenames and raw column names in Python code identical (`datasets/german_credit.csv`, `datasets/krankenhaus.csv`, etc.) so all printed metrics and figures match the German edition 100%. Explain German dataset context or column names briefly in English Markdown prose where helpful.
3. **Never re-run heavy GPU/LLM training scripts:** Scripts like `measure_vl10_qwen3.py`, `measure_vl11_diffusion.py`, `measure_vl11_grounding.py`, and `run_13_qwen3_rlvr.py` already store their outputs in `assets/figures/src/*.json`. Parameterize the plotting scripts with `--lang en` (a small `LABELS["en"]` dict) writing to `assets/figures/en/` using the exact same cached JSON and random seeds.
4. **Copyright & § 51 UrhG notes:** When translating figure captions referencing German scientific quotation law (*„Wissenschaftliches Bildzitat nach § 51 UrhG“*), render clearly as *“Scientific quotation (§ 51 German Copyright Act / UrhG)”* and standard custom captions (*„Eigene Darstellung nach …“*) as *“Own illustration adapted from [Author, Year] [@key]”* (or *“Own illustration”*).

---

## 4. Single-Source Directives & Mandatory Section Headings

Keep all directive names (`:::slides-and-book`, `:::slides-only`, `:::vertiefung`, `:::marimo`) **unchanged** in `lectures/en/*.md`. The Astro remark plugin (`web/src/plugins/remark-lecture-directives.mjs`) automatically detects `lectures/en/` and renders English UI labels (`Deep Dive (optional)`, `Marimo · Interactive`, `Open Fullscreen ↗`, `Marimo File (.py)`).

### Mandatory H2 Headings for Regular Lectures (`act <= 4`)

Every regular lecture (`01`–`13`) must use these exact canonical headings in this order (checked deterministically by `node scripts/check.mjs --lang en --strict`):

1. `## Overview and Relevance`
2. `## Quick Introduction`
3. `## In Detail`
4. `## Case Study`
5. `## Summary`
6. `## Outlook`
7. `## Self-Test and Exercises` (using **Level 1 / Level 2 / Level 3** and solution hints in `:::vertiefung{title="Solution Hints for the Self-Test (all N exercises)"}`)
8. `## References and Further Reading` (with `### References` followed by `<!-- bibliography -->`, then `### Annotated Reading Recommendations & Further Links`)

### Slidev Rules (`:::slides-and-book` & `:::slides-only`)

- Keep `minutes="..."`, `layout="..."`, and `maxSlides` / `maxMinutes` aligned with the German source.
- Keep `1/n..n/n` build-series slide titles **single-line** so diagrams never jump vertically.
- Respect the 60-word / 5-bullet ceiling inside `:::slides-and-book`, no single-item bullet lists, code inside fenced code blocks, and the strict red-only-for-risk/error color protocol.
- Always point `<!-- include: assets/diagrams/en/... -->`, `/figures/en/...`, and `/marimo/en/...` to the translated English asset (only raw non-text photos/videos/GIFs point to shared `/figures/...`).

---

## 5. Canonical Chapter Slugs (DE ↔ EN Mapping)

All internal cross-chapter links in `lectures/en/*.md` must point to `/en/<en-slug>/` (never to German root slugs):

| `id` | DE Slug (`lectures/de/`) | EN Slug (`lectures/en/`) |
|---|---|---|
| `01` | `01-einfuehrung-und-uebersicht` | `01-introduction-and-overview` |
| `02` | `02-grundlagen-data-science` | `02-data-science-fundamentals` |
| `03` | `03-unueberwachtes-lernen` | `03-unsupervised-learning` |
| `04` | `04-ueberwachtes-lernen-regression` | `04-supervised-learning-regression` |
| `05` | `05-ueberwachtes-lernen-klassifikation` | `05-supervised-learning-classification` |
| `06` | `06-modell-evaluation` | `06-model-evaluation` |
| `07` | `07-neuronale-netze` | `07-neural-networks` |
| `08` | `08-computer-vision-cnn` | `08-computer-vision-cnn` |
| `09` | `09-explainable-ai-fairness` | `09-explainable-ai-fairness` |
| `10` | `10-sequenzen-transformer-llm` | `10-sequences-transformers-llms` |
| `11` | `11-generative-ai-praxis` | `11-generative-ai-in-practice` |
| `12` | `12-agentic-ai` | `12-agentic-ai` |
| `13` | `13-reinforcement-learning` | `13-reinforcement-learning` |
| `★` | `kurs-abschluss` | `course-wrap-up` |
| `A` | `anhang-a-python-marimo` | `appendix-a-python-marimo` |
| `B` | `anhang-b-mathematik` | `appendix-b-mathematics` |
| `C` | `anhang-c-zeitreihen` | `appendix-c-time-series` |
| `D` | `anhang-d-projektarbeit` | `appendix-d-term-project` |
| `E1` | `anhang-e1-titanic-end-to-end` | `appendix-e1-titanic-end-to-end` |
| `E2` | `anhang-e2-productionalizing-agents` | `appendix-e2-productionalizing-agents` |
| `F` | `anhang-f-forschungsfronten` | `appendix-f-research-frontiers` |

---

## 6. Per-Chapter Translation Workflow (2-Stage Pass, 1 Fresh Chat per Chapter)

To prevent context-overload shortcuts and minimize manual human cleanup, execute each chapter `NN` in **two explicit stages**:

### Stage 1 — Prose, Slides & Adversarial Side-by-Side Review
1. **Read context:** Read `TRANSLATION_GUIDE.md`, `glossary.md`, `research/verified-quotes.md`, and `lectures/de/<de-slug>.md`.
2. **Translate section by section:** Write `lectures/en/<en-slug>.md` faithfully (never condensing or summarizing) and set `status: "ready"`.
3. **Adversarial side-by-side review subagent (fresh context):** Launch a review subagent that reads **both** `lectures/de/<de-slug>.md` and `lectures/en/<en-slug>.md` side by side with a strictly defect-finding mandate:
   - List every dropped sentence, shortened explanation, altered nuance, mistranslated term, unverified/back-translated quote, or awkward "Denglisch" sentence (no praise, defects only).
   - Fix all reported defects before moving to Stage 2.

### Stage 2 — Visuals, Labs, Notebooks, Automated Gates & Browser QA
4. **Translate chapter assets:**
   - Diagrams: translate chapter SVGs/Mermaid into `assets/diagrams/en/` (or add `--lang en` to the chapter's diagram generator script).
   - Figures: add `--lang en` to the chapter's figure script in `assets/figures/src/` and generate PNGs into `assets/figures/en/`.
   - Interactive labs: translate chapter HTML labs into `web/public/marimo/en/<lab>/index.html` and Marimo scripts into `notebooks/en/marimo/`.
   - Notebooks: translate exercise & solution notebooks into `notebooks/en/exercises/` and `notebooks/en/solutions/`.
5. **Run all deterministic fidelity gates & builds (0 errors, 0 unexpected warnings):**
   ```bash
   node scripts/check.mjs --lang en --lecture NN --strict
   node scripts/build-slides.mjs --lang en --build --incremental NN
   npm --prefix web run build
   ```
   *(Checks section word-count parity / anti-abridgment, display-math & numeric metric parity, single-bullet slides, EN asset path enforcement, inline HTML lab JS syntax, and German leftovers across Markdown, SVGs, HTML labs, and notebooks.)*
6. **Mandatory Browser QA:** Inspect the rendered `/en/<en-slug>/` webbook page, click through every tab/control of the interactive lab(s) (verifying 0 console errors), and inspect **every Slidev slide** and EN SVG/PNG for clipped labels, overflow, or German leftovers. Fix every defect before reporting back.
7. **Deliver a 1-Screen Human Review Cheat Sheet** at the end of the chapter chat containing only:
   - **Verified English quotes** (each direct quote + source confirmation in `research/verified-quotes.md`).
   - **Judgment calls & adaptations** (idioms, analogies, § 51 UrhG notes, German dataset column names).
   - **Formula & metric parity summary** (explicit confirmation that all equations and benchmark numbers match DE).
   - **Top 3–5 trickiest sentences** restructured most heavily from German.
8. **User commits & marks synced:**
   ```bash
   npm run i18n:mark-synced -- NN
   ```
   *(User performs the git commit.)*

---

## 7. Bidirectional Errata Sync Workflow (DE ↔ EN)

Whenever feedback or errata change either language:

1. Run `npm run i18n:status` to see which chapters drifted since their last synced commit.
2. Run `npm run i18n:status -- --diff <id>` to inspect the exact `git diff`.
3. **Language-only typo:** Fix in that one file, then run `npm run i18n:mark-synced -- --lang-only <de|en> <id>`.
4. **Substantive erratum (math, explanation, citation, slide, example):** Apply the exact semantic diff to the counterpart chapter (following `TRANSLATION_GUIDE.md` for EN or `AUTHORING_GUIDE.md` incl. old German orthography for DE) without rewriting untouched paragraphs, run `node scripts/check.mjs --lang all --strict`, and run `npm run i18n:mark-synced -- <id>`.

---

## 8. Reusable Starter Prompt for Each New Chapter Chat

> Translate Lecture **NN** into English on branch `feat/english-edition`, strictly following `TRANSLATION_GUIDE.md` and `glossary.md`.
>
> **Stage 1 (Prose & Slides first):** Translate `lectures/de/<de-slug>.md` -> `lectures/en/<en-slug>.md` faithfully section by section (never condense). Pull exact verified English quotes from `research/verified-quotes.md` / `research/literature/`. Keep all `[@key]` citations, directive names, `minutes`, and slide structure aligned with DE. Then run an adversarial fresh-context review subagent comparing DE and EN side by side (defects only: dropped sentences, meaning drift, Germanisms, terminology) and fix every finding before Stage 2.
>
> **Stage 2 (Assets & Verification):** Translate this chapter's SVGs (`assets/diagrams/en/`), plotting script (`--lang en` -> `assets/figures/en/`), interactive browser labs (`web/public/marimo/en/` + `notebooks/en/marimo/`), and notebooks (`notebooks/en/`). Run `node scripts/check.mjs --lang en --lecture NN --strict` (fix all errors and parity/leftover warnings), build EN slides + Astro Webbook, and run browser QA across every slide, SVG/chart, and lab tab (verifying 0 console errors and 0 visual glitches).
>
> Finish with the **1-Screen Human Review Cheat Sheet** from `TRANSLATION_GUIDE.md` §6. Do NOT run `git commit` or `git push`.
