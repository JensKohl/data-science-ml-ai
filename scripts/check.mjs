#!/usr/bin/env node
/**
 * Automated Quality Audit (`scripts/check.mjs`) per AUTHORING_GUIDE.md Section 7.
 *
 * Usage:
 *   node scripts/check.mjs                     Audit all chapters with status: "ready"
 *   node scripts/check.mjs --lecture 01        Audit a specific lecture
 *   node scripts/check.mjs --strict            Treat unresolved [ZITAT-PRÜFEN] as hard errors
 *   node scripts/check.mjs --check-links       Also verify external HTTP/HTTPS links (needs network)
 */
import fs from 'node:fs';
import path from 'node:path';
import matter from 'gray-matter';
import { collectCitationsInOrder, parseBibTeX } from './lib/bibtex-ieee.mjs';
import { extractSlides } from './build-slides.mjs';

const ROOT = path.resolve(import.meta.dirname, '..');
const LECTURES_DIR = path.join(ROOT, 'lectures', 'de');
const BIB_PATH = path.join(ROOT, 'references.bib');
const VERIFIED_QUOTES_PATH = path.join(ROOT, 'research', 'verified-quotes.md');

const args = process.argv.slice(2);
const strict = args.includes('--strict');
const checkLinks = args.includes('--check-links');
const lecIdx = args.indexOf('--lecture');
const lectureFilter = lecIdx !== -1 ? args[lecIdx + 1] : null;

const errors = [];
const warnings = [];
const humanTodo = [];

const bibEntries = parseBibTeX(BIB_PATH);
const verifiedQuotesRaw = fs.existsSync(VERIFIED_QUOTES_PATH)
  ? fs.readFileSync(VERIFIED_QUOTES_PATH, 'utf8')
  : '';

const mdFiles = fs
  .readdirSync(LECTURES_DIR)
  .filter((f) => f.endsWith('.md'))
  .sort();

const allParsed = mdFiles.map((file) => {
  const fullPath = path.join(LECTURES_DIR, file);
  const raw = fs.readFileSync(fullPath, 'utf8');
  const parsed = matter(raw);
  return { file, slug: file.replace(/\.md$/, ''), fullPath, raw, data: parsed.data, content: parsed.content };
});

const targets = lectureFilter
  ? allParsed.filter((l) => l.data.id === lectureFilter || l.slug.startsWith(lectureFilter))
  : allParsed.filter((l) => l.data.status === 'ready');

if (targets.length === 0) {
  console.log('[check] No matching ready chapters to audit.');
  process.exit(0);
}

const REQUIRED_SECTIONS = [
  'Übersicht und Relevanz',
  'Kurze Einführung',
  'Detaillierung',
  'Case Study',
  'Literatur und weitere Links',
];

const citedAcrossReady = new Set();

const validInternalSlugs = new Set([
  ...allParsed.map((l) => l.slug),
  'glossar',
  'spenden',
]);

// Strip fenced code blocks, inline code, URLs and LaTeX commands for prose checks
function stripNonProse(text) {
  return text
    .replace(/```[\s\S]*?```/g, '')
    .replace(/`[^`\n]+`/g, '')
    .replace(/https?:\/\/[^\s)>\]]+/g, '')
    .replace(/\$\$[\s\S]*?\$\$/g, '')
    .replace(/\$[^$\n]+\$/g, '');
}

for (const lec of targets) {
  const tag = `[${lec.file}]`;

  // 1. Check 6 canonical sections for regular lectures (act <= 4)
  if (lec.data.act <= 4) {
    for (const sec of REQUIRED_SECTIONS) {
      const re = new RegExp(`^##\\s+${sec.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`, 'mi');
      if (!re.test(lec.content)) {
        errors.push(`${tag} Missing required section heading: "## ${sec}"`);
      }
    }
  }

  // 2. Check slide count (<= maxSlides, default 32, excluding pure layout="section" transition dividers) & minutes budget (<= maxMinutes, default 90) & heading rule
  if (lec.data.hasSlides !== false) {
    const maxSlides = Number(lec.data.maxSlides) || 32;
    const maxMinutes = Number(lec.data.maxMinutes) || 90;
    const warnMinutes = lec.data.maxMinutes ? maxMinutes : 85;
    const slides = extractSlides(lec.content);
    const contentSlides = slides.filter((s) => s.attrs.layout !== 'section');
    const totalSlides = contentSlides.length + 2; // Cover + Roadmap
    if (totalSlides > maxSlides) {
      errors.push(`${tag} Content slide count ${totalSlides} exceeds max ${maxSlides} (incl. Cover & Roadmap).`);
    }
    let totalMinutes = 0;
    for (let i = 0; i < slides.length; i++) {
      const s = slides[i];
      if (!s.attrs.minutes) {
        errors.push(`${tag} Slide block #${i + 1} (${s.kind}) is missing minutes="...".`);
      } else {
        totalMinutes += parseFloat(s.attrs.minutes) || 0;
      }
      if (s.kind === 'slides-and-book') {
        const bodyNoNotes = s.lines.join('\n').split(/<!--\s*notes\s*-->/i)[0];
        if (/^#{1,2}\s+/m.test(bodyNoNotes)) {
          errors.push(`${tag} :::slides-and-book block #${i + 1} uses # or ## (must use ###).`);
        }
      }
    }
    if (totalMinutes > maxMinutes) {
      errors.push(`${tag} Slide minutes sum (${totalMinutes} min) exceeds hard limit ${maxMinutes} min.`);
    } else if (totalMinutes > warnMinutes) {
      warnings.push(`${tag} Slide minutes sum is ${totalMinutes} min (above ${warnMinutes} min target buffer).`);
    }
  }

  // 3. Check IEEE [@key] citations against references.bib
  const { orderedKeys } = collectCitationsInOrder(lec.raw);
  for (const key of orderedKeys) {
    citedAcrossReady.add(key);
    if (!bibEntries.has(key)) {
      errors.push(`${tag} Citation [@${key}] not found in references.bib.`);
    }
  }

  // 4. Check [PRÜFEN] & [ZITAT-PRÜFEN] markers
  const pruefenMatches = lec.content.match(/\[PRÜFEN[^\]]*\]/g) || [];
  for (const m of pruefenMatches) {
    errors.push(`${tag} Unresolved verification placeholder in text: ${m}`);
  }
  const zitatMatches = lec.content.match(/\[ZITAT-PRÜFEN[^\]]*\]/g) || [];
  for (const m of zitatMatches) {
    if (strict) {
      errors.push(`${tag} Unresolved quote marker in --strict mode: ${m}`);
    } else {
      humanTodo.push(`${tag} Pending human quote verification: ${m} (confirm in research/verified-quotes.md)`);
    }
  }

  // 5. Check shared includes exist & images have alt text
  const incRe = /<!--\s*include:\s*([^\s]+)\s*-->/g;
  let im;
  while ((im = incRe.exec(lec.content)) !== null) {
    const abs = path.join(ROOT, im[1]);
    if (!fs.existsSync(abs)) {
      errors.push(`${tag} Missing included asset: ${im[1]}`);
    }
  }
  const imgRe = /!\[([^\]]*)\]\(([^)]+)\)/g;
  let imgM;
  while ((imgM = imgRe.exec(lec.content)) !== null) {
    if (!imgM[1].trim()) {
      errors.push(`${tag} Image missing alt text: ${imgM[2]}`);
    }
  }

  // 6. Check em-dashes in prose (outside code fences)
  const noCode = lec.content.replace(/```[\s\S]*?```/g, '');
  const proseOnly = stripNonProse(lec.content);
  const emDashes = (noCode.match(/—/g) || []).length;
  if (emDashes > 0) {
    warnings.push(`${tag} Found ${emDashes} em-dash character(s) ("—") in prose.`);
  }

  // 7. Check hardcoded library version strings in prose (e.g., "scikit-learn 1.5")
  const verMatch = noCode.match(/\b(scikit-learn|pytorch|torch|pandas|numpy|matplotlib|keras|tensorflow)\s+\d+\.\d+/gi);
  if (verMatch) {
    warnings.push(`${tag} Possible hardcoded library version in prose: ${verMatch.join(', ')}`);
  }

  // 8. Check direct blockquotes length (<= 2 sentences heuristic unless callout starting with **)
  const bqLines = noCode.split(/\r?\n/).filter((l) => /^>\s+/.test(l) && !/^>\s*\*\*/.test(l) && !/^>\s*\*/.test(l));
  for (const bq of bqLines) {
    const quoteOnly = bq.replace(/^>\s+/, '').replace(/\([^)]*\[@[^)]*\)\s*$/, '');
    const sentences = quoteOnly.split(/[.!?]+/).filter((s) => s.trim().length > 10);
    if (sentences.length > 2) {
      warnings.push(`${tag} Direct blockquote has >2 sentences (check §51 UrhG): "${bq.slice(0, 80)}..."`);
    }
  }

  // 9. Deterministic audit checks (Phase 5.2)
  // 9a. "u. a." in prose/citations (use "et al." for authors or spell out "unter anderem")
  const uaMatches = proseOnly.match(/(?:^|[\s(])u\.\s*a\./g) || [];
  if (uaMatches.length > 0) {
    warnings.push(`${tag} Found ${uaMatches.length} occurrence(s) of "u. a." (use "et al." for authors or "unter anderem").`);
  }

  // 9b. "pip install" in Markdown (allow explicit Colab fallback hints)
  const pipLines = lec.content
    .split(/\r?\n/)
    .filter((l) => /\bpip\s+install\b/i.test(l) && !/colab/i.test(l) && !/kein\s+`?pip/i.test(l));
  if (pipLines.length > 0) {
    warnings.push(`${tag} Found ${pipLines.length} non-Colab "pip install" line(s) (use uv).`);
  }

  // 9c. "(IEEE)" in literature headings (## / ###) & canonical "### Literaturverzeichnis"
  const ieeeHeadings = noCode.match(/^#{2,3}\s+.*\(IEEE\).*$/gm) || [];
  for (const h of ieeeHeadings) {
    warnings.push(`${tag} Heading contains "(IEEE)" (remove): "${h.trim()}"`);
  }
  if (lec.data.act <= 4) {
    const sec6Start = noCode.search(/^##\s+Literatur und weitere Links\b/mi);
    if (sec6Start !== -1 && !/^###\s+Literaturverzeichnis\b/m.test(noCode.slice(sec6Start))) {
      warnings.push(`${tag} Section 6 missing canonical heading "### Literaturverzeichnis".`);
    }
  }

  // 9d. Mandatory end-of-chapter H2 structure:
  //     ## Zusammenfassung -> ## Ausblick -> ## Selbsttest und Übungen -> ## Literatur und weitere Links
  if (lec.data.act <= 4) {
    const webNoCode = noCode.replace(/^:::(?:slides-only|slide-only)[^\n]*\n[\s\S]*?^:::\s*$/gm, '');
    const h2List = [...webNoCode.matchAll(/^##\s+(.+)$/gm)].map((m) => m[1].trim());
    const hasLegacyCombined = h2List.some((h) => /^Zusammenfassung und Ausblick\b/i.test(h));
    const idxZus = h2List.findIndex((h) => /^Zusammenfassung$/i.test(h));
    const idxAus = h2List.findIndex((h) => /^Ausblick\b/i.test(h));
    const idxSel = h2List.findIndex((h) => /^Selbsttest und Übungen\b/i.test(h));
    const idxLit = h2List.findIndex((h) => /^Literatur und weitere Links\b/i.test(h));

    if (hasLegacyCombined) {
      warnings.push(
        `${tag} Uses legacy combined "## Zusammenfassung und Ausblick" — split into separate "## Zusammenfassung", "## Ausblick", and "## Selbsttest und Übungen" sections.`
      );
    } else {
      if (idxZus === -1) errors.push(`${tag} Missing required section heading: "## Zusammenfassung"`);
      if (idxAus === -1) errors.push(`${tag} Missing required section heading: "## Ausblick"`);
      if (idxSel === -1) errors.push(`${tag} Missing required section heading: "## Selbsttest und Übungen"`);
      if (idxZus !== -1 && idxAus !== -1 && idxZus > idxAus) {
        errors.push(`${tag} Section order violated: "## Zusammenfassung" must precede "## Ausblick".`);
      }
      if (idxAus !== -1 && idxSel !== -1 && idxAus > idxSel) {
        errors.push(`${tag} Section order violated: "## Ausblick" must precede "## Selbsttest und Übungen".`);
      }
      if (idxSel !== -1 && idxLit !== -1 && idxSel > idxLit) {
        errors.push(`${tag} Section order violated: "## Selbsttest und Übungen" must precede "## Literatur und weitere Links".`);
      }
    }
  }

  // 9e. Common new-orthography traps (old German orthography is mandatory)
  const orthoRe = /\b(dass|muss|müsste|müssten|lässt|Schluss|Schlussfolgerung\w*|Abschluss\w*|Prozess|Prozesses?|Kompromiss|Kompass|bewusst|bewussten?|passt|verlässlich\w*|sodass)\b/g;
  // Filter out words that legitimately take "ss" between vowels (e.g. Prozesses -> okay, wait: Prozess is ß, Prozesse/Prozesses is ss!)
  const orthoHits = [];
  let om;
  while ((om = orthoRe.exec(proseOnly)) !== null) {
    const w = om[1];
    if (/^Prozesse(n|s)?$/i.test(w)) continue;
    orthoHits.push(w);
  }
  if (orthoHits.length > 0) {
    const unique = [...new Set(orthoHits)].slice(0, 8).join(', ');
    warnings.push(`${tag} Possible new-orthography spelling(s) (${orthoHits.length}x): ${unique}`);
  }

  // 9f. Forbidden NC / ND license markers (incompatible with CC BY-SA 4.0)
  const ncNdMatches = noCode.match(/\b(CC\s+BY-N[CD][-\w]*|BY-NC-SA|BY-NC-ND|NC-SA|NC-ND)\b/gi) || [];
  if (ncNdMatches.length > 0) {
    errors.push(`${tag} Forbidden NC/ND license marker found: ${[...new Set(ncNdMatches)].join(', ')}`);
  }

  // 9g. Forbidden timestamps "(Stand 202x)" and filler phrases ("ehrlicher Test", "ehrliche Evaluation/Gesamtbilanz")
  const standMatches = proseOnly.match(/\(Stand\s+20\d{2}\)/gi) || [];
  if (standMatches.length > 0) {
    warnings.push(`${tag} Forbidden timestamp in prose/heading: ${standMatches.join(', ')}`);
  }
  const fillerMatches = proseOnly.match(/\behrlich(?:er|e|en|es)?\s+(?:Test[-\w]*|Evaluation|Gesamtbilanz)/gi) || [];
  if (fillerMatches.length > 0) {
    warnings.push(`${tag} Forbidden filler phrase(s): ${fillerMatches.join(', ')}`);
  }

  // 9h. Separated multiple citations [@a], [@b] -> [@a; @b]
  const sepCitMatches = noCode.match(/\[@[a-zA-Z0-9_:-]+\]\s*,\s*\[@[a-zA-Z0-9_:-]+\]/g) || [];
  if (sepCitMatches.length > 0) {
    warnings.push(`${tag} Found ${sepCitMatches.length} separated citation bracket(s) ("[@a], [@b]" -> use "[@a; @b]").`);
  }

  // 9i. Internal chapter/appendix/page links validation
  const internalLinkRe = /(?:\]\(|href=")(\/(?:\d{2}-[a-z0-9-]+|anhang-[a-z0-9-]+|kurs-abschluss|glossar|spenden)\/?(?:#[^") ]*)?)(?:\)|")/g;
  let ilm;
  while ((ilm = internalLinkRe.exec(noCode)) !== null) {
    const rawTarget = ilm[1];
    const cleanSlug = rawTarget.split('#')[0].replace(/^\/|\/$/g, '');
    if (!validInternalSlugs.has(cleanSlug)) {
      errors.push(`${tag} Broken internal link target: ${rawTarget}`);
    }
  }
}

// 10. Check notebooks/**/*.ipynb for non-Colab "pip install"
if (!lectureFilter) {
  const nbRoot = path.join(ROOT, 'notebooks');
  for (const sub of ['exercises', 'solutions']) {
    const dir = path.join(nbRoot, sub);
    if (!fs.existsSync(dir)) continue;
    for (const file of fs.readdirSync(dir).filter((f) => f.endsWith('.ipynb')).sort()) {
      const nbRaw = fs.readFileSync(path.join(dir, file), 'utf8');
      let nb;
      try {
        nb = JSON.parse(nbRaw);
      } catch (e) {
        errors.push(`[notebooks/${sub}/${file}] Invalid JSON: ${e.message}`);
        continue;
      }
      for (const cell of nb.cells || []) {
        const lines = Array.isArray(cell.source) ? cell.source : [String(cell.source || '')];
        for (const line of lines) {
          if (/\bpip\s+install\b/i.test(line) && !/colab/i.test(line)) {
            warnings.push(`[notebooks/${sub}/${file}] Non-Colab "pip install" line found (use uv): ${line.trim().slice(0, 80)}`);
          }
        }
      }
    }
  }
}

// 10b. Verify every cited BibTeX entry has a valid 4-digit publication year (for hover tooltips & IEEE refs)
for (const key of citedAcrossReady) {
  const entry = bibEntries.get(key);
  if (entry && !/^\d{4}$/.test(String(entry.year || '').trim())) {
    errors.push(`[references.bib] Entry "@${key}" is missing a valid 4-digit year (got: "${entry.year || ''}").`);
  }
}

// 11. Check external links only when --check-links is passed
if (checkLinks) {
  const urls = new Set();
  for (const lec of targets) {
    const urlRe = /https?:\/\/[^\s)>\],"'`]+/g;
    let um;
    while ((um = urlRe.exec(lec.content)) !== null) {
      const cleaned = um[0].replace(/[.,;:!?]+$/, '');
      if (/^https?:\/\/(localhost|127\.0\.0\.1|0\.0\.0\.0)\b/i.test(cleaned)) continue;
      urls.add(cleaned);
    }
  }
  for (const url of urls) {
    try {
      const res = await fetch(url, {
        method: 'HEAD',
        redirect: 'follow',
        signal: AbortSignal.timeout(10000),
      });
      if (!res.ok && res.status !== 405 && res.status !== 403) {
        errors.push(`[links] Unreachable (${res.status}): ${url}`);
      }
    } catch (e) {
      errors.push(`[links] Failed to fetch ${url}: ${e.message}`);
    }
  }
}

// Report summary
console.log(`\n=== Course Quality Check (${targets.length} chapter(s) audited${strict ? ', STRICT' : ''}) ===`);
if (humanTodo.length > 0) {
  console.log('\nHuman Quote Verification Queue:');
  for (const h of humanTodo) console.log(`  [TODO] ${h}`);
}
if (warnings.length > 0) {
  console.log('\nWarnings:');
  for (const w of warnings) console.log(`  [WARN] ${w}`);
}
if (errors.length > 0) {
  console.log('\nErrors:');
  for (const e of errors) console.log(`  [FAIL] ${e}`);
  process.exit(1);
}

console.log('\n[PASS] All automated quality checks passed with 0 errors.');
