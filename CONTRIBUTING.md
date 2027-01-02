# Contributing to `data-science-ml-ai`

Thank you for helping improve this open course! Contributions, bug reports, typo fixes, phrasing improvements (German or English), broken-link reports, and code improvements are all welcome.

Issues and pull requests in **German or English** are equally welcome.

---

## Quick Workflow

1. **Fork** the repository and create a feature branch from `main` (e.g., `fix/vl04-typo` or `en/review-vl07`).
2. **Make your changes** in the single-source files:
   - German reference chapters: `lectures/de/`
   - English chapters: `lectures/en/`
   - Shared bibliography & glossary: `references.bib`, `glossary.md`
   - Diagrams, figures & notebooks: `assets/diagrams/`, `assets/figures/`, `notebooks/`
   - Webbook app & build scripts: `web/`, `scripts/`
3. **Run the checks locally** (the same checks run automatically on every PR):
   ```bash
   npm ci
   npm --prefix web ci
   node scripts/check.mjs --lang all --strict
   node scripts/build-slides.mjs --lang all --md-only
   npm --prefix web run build
   ```
4. **Open a Pull Request** targeting `main` and fill out the short PR checklist.

---

## Style, Authoring & Translation Standards

Before making larger content or translation edits, please check the relevant guide:

- **German edition, structure, citations & slide directives:** [`AUTHORING_GUIDE.md`](./AUTHORING_GUIDE.md)
- **English edition, terminology & EN style rules:** [`TRANSLATION_GUIDE.md`](./TRANSLATION_GUIDE.md)
- **Canonical DE ↔ EN terminology:** [`glossary.md`](./glossary.md)

### Helpful Guidelines
- **Keep edits focused:** One topic or chapter per PR makes review much faster.
- **DE ↔ EN sync:** If you fix a factual error, formula, or citation in one language, please check whether the counterpart chapter needs the same fix (or note it in the PR description). You can inspect sync status with `npm run i18n:status`.
- **Previewing slides locally (optional):** If you edit `:::slides-and-book` or `:::slides-only` blocks and want to inspect the rendered slides, install Slidev dependencies once (`npm --prefix slides install`) and run `npm run slides:dev -- 01` (DE) or `npm run slides:dev:en -- 01` (EN).
- **Verified sources only:** Cite works via BibTeX keys (`[@key]`) defined in `references.bib` rather than raw links or unverified quotes.

---

## Licensing

By submitting a pull request, you agree that your contribution is licensed under the repository's dual license:

- **Course content** (lectures, slides, glossary, diagrams, original figures): **[`CC BY-SA 4.0`](./LICENSE-CONTENT)**
- **Source code** (Astro webbook, scripts, notebooks, examples, figure scripts): **[`GPL-3.0-or-later`](./LICENSE-CODE)**

Please do **not** add copyrighted third-party images, text, or datasets unless they carry a compatible open license (and include proper attribution).
