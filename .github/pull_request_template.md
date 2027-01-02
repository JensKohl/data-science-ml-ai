## Summary

<!-- Briefly describe what this PR changes and why. Link related issues, e.g. "Closes #12". -->

## Scope

- [ ] Typo, grammar, or phrasing fix
- [ ] Course content, math, or didactic improvement
- [ ] English translation / review (`lectures/en/`)
- [ ] Webbook, scripts, or CI (`web/`, `scripts/`, `.github/`)
- [ ] Diagrams, figures, or notebooks (`assets/`, `notebooks/`, `examples/`)

## Language / DE ↔ EN Sync

- [ ] German (`lectures/de/`)
- [ ] English (`lectures/en/`)
- [ ] Checked whether the counterpart language needs the same update (or not applicable)

## Checklist

- [ ] `node scripts/check.mjs --lang all --strict` passes locally
- [ ] `npm --prefix web run build` succeeds locally (if touching lectures, assets, or `web/`)
- [ ] Content changes follow [`AUTHORING_GUIDE.md`](../AUTHORING_GUIDE.md) / [`TRANSLATION_GUIDE.md`](../TRANSLATION_GUIDE.md)
- [ ] My contribution is my own work (or properly attributed under a compatible open license) and compatible with `CC BY-SA 4.0` (content) / `GPL-3.0-or-later` (code)
