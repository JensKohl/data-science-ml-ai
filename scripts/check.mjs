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
  'Zusammenfassung und Ausblick',
  'Literatur und weitere Links',
];

const citedAcrossReady = new Set();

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
}

// 9. Check external links only when --check-links is passed
if (checkLinks) {
  const urls = new Set();
  for (const lec of targets) {
    const urlRe = /https?:\/\/[^\s)>\]]+/g;
    let um;
    while ((um = urlRe.exec(lec.content)) !== null) {
      urls.add(um[0].replace(/[.,;]+$/, ''));
    }
  }
  for (const url of urls) {
    try {
      const res = await fetch(url, { method: 'HEAD', redirect: 'follow' });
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
