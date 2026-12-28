#!/usr/bin/env node
/**
 * Automated Quality Audit (`scripts/check.mjs`) per AUTHORING_GUIDE.md & TRANSLATION_GUIDE.md.
 *
 * Usage:
 *   node scripts/check.mjs                        Audit ready DE chapters (default)
 *   node scripts/check.mjs --lang en              Audit ready EN chapters + DE<->EN parity
 *   node scripts/check.mjs --lang all --strict    Audit all ready DE & EN chapters (strict)
 *   node scripts/check.mjs --lecture 01           Audit a specific lecture
 *   node scripts/check.mjs --strict               Treat unresolved [ZITAT-PRÜFEN] as hard errors
 *   node scripts/check.mjs --check-links          Verify external HTTP/HTTPS links (needs network)
 */
import fs from 'node:fs';
import path from 'node:path';
import matter from 'gray-matter';
import { collectCitationsInOrder, parseBibTeX } from './lib/bibtex-ieee.mjs';
import { extractSlides } from './build-slides.mjs';

const ROOT = path.resolve(import.meta.dirname, '..');
const BIB_PATH = path.join(ROOT, 'references.bib');
const SYNC_PATH = path.join(ROOT, 'research', 'translation-sync.json');

const args = process.argv.slice(2);
const strict = args.includes('--strict');
const checkLinks = args.includes('--check-links');
const lecIdx = args.indexOf('--lecture');
const lectureFilter = lecIdx !== -1 ? args[lecIdx + 1] : null;

function parseLangArg(argv) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--lang' && argv[i + 1]) return argv[i + 1].toLowerCase();
    if (argv[i].startsWith('--lang=')) return argv[i].slice('--lang='.length).toLowerCase();
  }
  return 'de';
}

const langArg = parseLangArg(args);
if (!['de', 'en', 'all'].includes(langArg)) {
  console.error(`[check] Invalid --lang value "${langArg}". Expected de, en, or all.`);
  process.exit(1);
}
const langsToAudit = langArg === 'all' ? ['de', 'en'] : [langArg];

const errors = [];
const warnings = [];
const humanTodo = [];

const bibEntries = parseBibTeX(BIB_PATH);
const syncData = fs.existsSync(SYNC_PATH)
  ? JSON.parse(fs.readFileSync(SYNC_PATH, 'utf8'))
  : { chapters: {} };

const citedAcrossReady = new Set();

function readParsedLectures(lang) {
  const dir = path.join(ROOT, 'lectures', lang);
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => f.endsWith('.md'))
    .sort()
    .map((file) => {
      const fullPath = path.join(dir, file);
      const raw = fs.readFileSync(fullPath, 'utf8');
      const parsed = matter(raw);
      return {
        lang,
        file,
        slug: file.replace(/\.md$/, ''),
        fullPath,
        raw,
        data: parsed.data,
        content: parsed.content,
      };
    });
}

const allByLang = {
  de: readParsedLectures('de'),
  en: readParsedLectures('en'),
};

const canonicalDeSlugs = new Set([
  ...allByLang.de.map((l) => l.slug),
  ...Object.values(syncData.chapters || {}).map((c) => c.deSlug).filter(Boolean),
  'glossar',
  'spenden',
]);

const canonicalEnSlugs = new Set([
  ...allByLang.en.map((l) => l.slug),
  ...Object.values(syncData.chapters || {}).map((c) => c.enSlug).filter(Boolean),
  'glossary',
  'donate',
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

function countDirectives(content, name) {
  const re = new RegExp(`^:::${name}(?:\\{|\\s|$)`, 'gm');
  return (content.match(re) || []).length;
}

const auditedTargets = [];

for (const lang of langsToAudit) {
  const allParsed = allByLang[lang];
  const targets = lectureFilter
    ? allParsed.filter((l) => l.data.id === lectureFilter || l.slug.startsWith(lectureFilter))
    : allParsed.filter((l) => l.data.status === 'ready');

  if (targets.length === 0) {
    console.log(`[check:${lang}] No matching ready chapters to audit.`);
    continue;
  }

  auditedTargets.push(...targets);

  const REQUIRED_SECTIONS =
    lang === 'en'
      ? [
          'Overview and Relevance',
          'Quick Introduction',
          'In Detail',
          'Case Study',
          'References and Further Reading',
        ]
      : [
          'Übersicht und Relevanz',
          'Kurze Einführung',
          'Detaillierung',
          'Case Study',
          'Literatur und weitere Links',
        ];

  for (const lec of targets) {
    const tag = `[${lang}/${lec.file}]`;

    // 1. Check canonical sections for regular lectures (act <= 4)
    if (lec.data.act <= 4) {
      for (const sec of REQUIRED_SECTIONS) {
        const re = new RegExp(`^##\\s+${sec.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`, 'mi');
        if (!re.test(lec.content)) {
          errors.push(`${tag} Missing required section heading: "## ${sec}"`);
        }
      }
    }

    // 2. Check slide count & minutes budget & heading rule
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

    // 4. Check [PRÜFEN] / [VERIFY] & [ZITAT-PRÜFEN] / [VERIFY-QUOTE] markers
    const verifyMatches = lec.content.match(/\[(?:PRÜFEN|VERIFY)[^\]]*\]/g) || [];
    for (const m of verifyMatches) {
      errors.push(`${tag} Unresolved verification placeholder in text: ${m}`);
    }
    const zitatMatches = lec.content.match(/\[(?:ZITAT-PRÜFEN|VERIFY-QUOTE)[^\]]*\]/g) || [];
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
      // Verify local /figures/ and /diagrams/ targets exist
      const imgUrl = imgM[2].trim().split(/\s+/)[0];
      if (/^\/(figures|diagrams)\//.test(imgUrl)) {
        const absImg = path.join(ROOT, 'assets', imgUrl.replace(/^\//, ''));
        if (!fs.existsSync(absImg)) {
          errors.push(`${tag} Missing referenced image asset: ${imgUrl}`);
        }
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

    // 9a. "u. a." in prose/citations
    const uaMatches = proseOnly.match(/(?:^|[\s(])u\.\s*a\./g) || [];
    if (uaMatches.length > 0) {
      warnings.push(`${tag} Found ${uaMatches.length} occurrence(s) of "u. a." (use "et al." for authors).`);
    }

    // 9b. "pip install" in Markdown (allow explicit Colab fallback hints)
    const pipLines = lec.content
      .split(/\r?\n/)
      .filter((l) => /\bpip\s+install\b/i.test(l) && !/colab/i.test(l) && !/(?:kein|no|instead of|not)\s+`?pip/i.test(l));
    if (pipLines.length > 0) {
      warnings.push(`${tag} Found ${pipLines.length} non-Colab "pip install" line(s) (use uv).`);
    }

    // 9c. "(IEEE)" in literature headings
    const ieeeHeadings = noCode.match(/^#{2,3}\s+.*\(IEEE\).*$/gm) || [];
    for (const h of ieeeHeadings) {
      warnings.push(`${tag} Heading contains "(IEEE)" (remove): "${h.trim()}"`);
    }

    // 9f. Forbidden NC / ND license markers (incompatible with CC BY-SA 4.0)
    const ncNdMatches = noCode.match(/\b(CC\s+BY-N[CD][-\w]*|BY-NC-SA|BY-NC-ND|NC-SA|NC-ND)\b/gi) || [];
    if (ncNdMatches.length > 0) {
      errors.push(`${tag} Forbidden NC/ND license marker found: ${[...new Set(ncNdMatches)].join(', ')}`);
    }

    // 9h. Separated multiple citations [@a], [@b] -> [@a; @b]
    const sepCitMatches = noCode.match(/\[@[a-zA-Z0-9_:-]+\]\s*,\s*\[@[a-zA-Z0-9_:-]+\]/g) || [];
    if (sepCitMatches.length > 0) {
      warnings.push(`${tag} Found ${sepCitMatches.length} separated citation bracket(s) ("[@a], [@b]" -> use "[@a; @b]").`);
    }

    // Language-specific deterministic checks
    if (lang === 'de') {
      if (lec.data.act <= 4) {
        const sec6Start = noCode.search(/^##\s+Literatur und weitere Links\b/mi);
        if (sec6Start !== -1 && !/^###\s+Literaturverzeichnis\b/m.test(noCode.slice(sec6Start))) {
          warnings.push(`${tag} Section 6 missing canonical heading "### Literaturverzeichnis".`);
        }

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

      // Old German orthography check
      const orthoRe = /\b(dass|muss|müsste|müssten|lässt|Schluss|Schlussfolgerung\w*|Abschluss\w*|Prozess|Prozesses?|Kompromiss|Kompass|bewusst|bewussten?|passt|verlässlich\w*|sodass)\b/g;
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

      // Forbidden DE timestamps & filler phrases
      const standMatches = proseOnly.match(/\(Stand\s+20\d{2}\)/gi) || [];
      if (standMatches.length > 0) {
        warnings.push(`${tag} Forbidden timestamp in prose/heading: ${standMatches.join(', ')}`);
      }
      const fillerMatches = proseOnly.match(/\behrlich(?:er|e|en|es)?\s+(?:Test[-\w]*|Evaluation|Gesamtbilanz)/gi) || [];
      if (fillerMatches.length > 0) {
        warnings.push(`${tag} Forbidden filler phrase(s): ${fillerMatches.join(', ')}`);
      }

      // Internal DE links
      const internalLinkRe = /(?:\]\(|href=")(\/(?:\d{2}-[a-z0-9-]+|anhang-[a-z0-9-]+|kurs-abschluss|glossar|spenden)\/?(?:#[^") ]*)?)(?:\)|")/g;
      let ilm;
      while ((ilm = internalLinkRe.exec(noCode)) !== null) {
        const rawTarget = ilm[1];
        const cleanSlug = rawTarget.split('#')[0].replace(/^\/|\/$/g, '');
        if (!canonicalDeSlugs.has(cleanSlug)) {
          errors.push(`${tag} Broken internal link target: ${rawTarget}`);
        }
      }
    } else if (lang === 'en') {
      if (lec.data.act <= 4) {
        const secRefStart = noCode.search(/^##\s+References and Further Reading\b/mi);
        if (secRefStart !== -1 && !/^###\s+References\b/m.test(noCode.slice(secRefStart))) {
          warnings.push(`${tag} References section missing canonical heading "### References".`);
        }

        const webNoCode = noCode.replace(/^:::(?:slides-only|slide-only)[^\n]*\n[\s\S]*?^:::\s*$/gm, '');
        const h2List = [...webNoCode.matchAll(/^##\s+(.+)$/gm)].map((m) => m[1].trim());
        const idxSum = h2List.findIndex((h) => /^Summary$/i.test(h));
        const idxOut = h2List.findIndex((h) => /^Outlook\b/i.test(h));
        const idxSelf = h2List.findIndex((h) => /^Self-Test and Exercises\b/i.test(h));
        const idxRef = h2List.findIndex((h) => /^References and Further Reading\b/i.test(h));

        if (idxSum === -1) errors.push(`${tag} Missing required section heading: "## Summary"`);
        if (idxOut === -1) errors.push(`${tag} Missing required section heading: "## Outlook"`);
        if (idxSelf === -1) errors.push(`${tag} Missing required section heading: "## Self-Test and Exercises"`);
        if (idxSum !== -1 && idxOut !== -1 && idxSum > idxOut) {
          errors.push(`${tag} Section order violated: "## Summary" must precede "## Outlook".`);
        }
        if (idxOut !== -1 && idxSelf !== -1 && idxOut > idxSelf) {
          errors.push(`${tag} Section order violated: "## Outlook" must precede "## Self-Test and Exercises".`);
        }
        if (idxSelf !== -1 && idxRef !== -1 && idxSelf > idxRef) {
          errors.push(`${tag} Section order violated: "## Self-Test and Exercises" must precede "## References and Further Reading".`);
        }
      }

      // EN forbidden timestamps & filler phrases
      const asOfMatches = proseOnly.match(/\(as of\s+20\d{2}\)/gi) || [];
      if (asOfMatches.length > 0) {
        warnings.push(`${tag} Forbidden timestamp in prose/heading: ${asOfMatches.join(', ')}`);
      }
      const enFillerMatches = proseOnly.match(/\bhonest\s+(?:test|evaluation|benchmark)\b/gi) || [];
      if (enFillerMatches.length > 0) {
        warnings.push(`${tag} Forbidden filler phrase(s): ${enFillerMatches.join(', ')}`);
      }

      // Deterministic German-leftover checks in EN prose
      const deHeadingHits = noCode.match(/^#{2,3}\s+(?:Übersicht und Relevanz|Kurze Einführung|Detaillierung|Zusammenfassung|Ausblick|Selbsttest und Übungen|Literatur und weitere Links|Literaturverzeichnis)\b.*$/gmi) || [];
      for (const h of deHeadingHits) {
        errors.push(`${tag} Untranslated German heading found: "${h.trim()}"`);
      }

      const dePhraseRe = /\b(?:Eigene Darstellung|Lösungshinweise|Vertiefung \(optional\)|Vorlesung\s+\d+|Abbildung\s+\d+|Kapitel\s+\d+|Stufe\s+[123])\b/g;
      const dePhraseHits = proseOnly.match(dePhraseRe) || [];
      if (dePhraseHits.length > 0) {
        warnings.push(`${tag} Possible untranslated German UI/caption phrase(s): ${[...new Set(dePhraseHits)].join(', ')}`);
      }

      // Stray Eszett ("ß") outside known proper names (Gauß, Weiß, Straße, etc.)
      const eszettWords = (proseOnly.match(/[A-Za-zÄÖÜäöüß]*ß[A-Za-zÄÖÜäöüß]*/g) || []).filter(
        (w) => !/^(?:Gauß\w*|Weiß\w*|Straß\w*|Groß\w*|Meß\w*|Maß\w*)$/i.test(w)
      );
      if (eszettWords.length > 0) {
        warnings.push(`${tag} Stray German "ß" in English prose: ${[...new Set(eszettWords)].slice(0, 8).join(', ')}`);
      }

      // Validate EN internal links (/en/<slug>/) & warn on raw DE root links
      const enInternalLinkRe = /(?:\]\(|href=")(\/en\/(?:[a-z0-9-]+)\/?(?:#[^") ]*)?)(?:\)|")/g;
      let eilm;
      while ((eilm = enInternalLinkRe.exec(noCode)) !== null) {
        const rawTarget = eilm[1];
        const cleanSlug = rawTarget.split('#')[0].replace(/^\/en\/|\/$/g, '');
        if (!canonicalEnSlugs.has(cleanSlug)) {
          errors.push(`${tag} Broken English internal link target: ${rawTarget}`);
        }
      }
      const rawDeLinkRe = /(?:\]\(|href=")(\/(?:\d{2}-[a-z0-9-]+|anhang-[a-z0-9-]+|kurs-abschluss|glossar|spenden)\/?(?:#[^") ]*)?)(?:\)|")/g;
      let rdlm;
      while ((rdlm = rawDeLinkRe.exec(noCode)) !== null) {
        warnings.push(`${tag} Link points to German root path instead of /en/...: ${rdlm[1]}`);
      }
    }
  }
}

// 9j. Cross-language structural parity check (when both DE and EN versions are ready)
const deById = new Map(allByLang.de.filter((l) => l.data.status === 'ready').map((l) => [l.data.id, l]));
const enById = new Map(allByLang.en.filter((l) => l.data.status === 'ready').map((l) => [l.data.id, l]));
if (langsToAudit.includes('en')) {
  for (const [id, enLec] of enById.entries()) {
    if (lectureFilter && enLec.data.id !== lectureFilter && !enLec.slug.startsWith(lectureFilter)) {
      continue;
    }
    const deLec = deById.get(id);
    if (!deLec) continue;

    const deKeys = new Set(collectCitationsInOrder(deLec.raw).orderedKeys);
    const enKeys = new Set(collectCitationsInOrder(enLec.raw).orderedKeys);
    const missingInEn = [...deKeys].filter((k) => !enKeys.has(k));
    const extraInEn = [...enKeys].filter((k) => !deKeys.has(k));
    if (missingInEn.length > 0) {
      warnings.push(`[parity/${id}] Citations in DE missing from EN: ${missingInEn.join(', ')}`);
    }
    if (extraInEn.length > 0) {
      warnings.push(`[parity/${id}] Citations in EN missing from DE: ${extraInEn.join(', ')}`);
    }

    for (const directive of ['slides-and-book', 'slides-only', 'vertiefung', 'marimo']) {
      const deCount = countDirectives(deLec.content, directive);
      const enCount = countDirectives(enLec.content, directive);
      if (deCount !== enCount) {
        warnings.push(
          `[parity/${id}] :::${directive} count differs (DE=${deCount}, EN=${enCount}).`
        );
      }
    }
  }
}

// 10. Check notebooks/**/*.ipynb for non-Colab "pip install"
if (!lectureFilter) {
  const nbDirs = [];
  if (langsToAudit.includes('de')) {
    nbDirs.push(
      { label: 'notebooks/exercises', dir: path.join(ROOT, 'notebooks', 'exercises') },
      { label: 'notebooks/solutions', dir: path.join(ROOT, 'notebooks', 'solutions') }
    );
  }
  if (langsToAudit.includes('en')) {
    nbDirs.push(
      { label: 'notebooks/en/exercises', dir: path.join(ROOT, 'notebooks', 'en', 'exercises') },
      { label: 'notebooks/en/solutions', dir: path.join(ROOT, 'notebooks', 'en', 'solutions') }
    );
  }
  for (const { label, dir } of nbDirs) {
    if (!fs.existsSync(dir)) continue;
    for (const file of fs.readdirSync(dir).filter((f) => f.endsWith('.ipynb')).sort()) {
      const nbRaw = fs.readFileSync(path.join(dir, file), 'utf8');
      let nb;
      try {
        nb = JSON.parse(nbRaw);
      } catch (e) {
        errors.push(`[${label}/${file}] Invalid JSON: ${e.message}`);
        continue;
      }
      for (const cell of nb.cells || []) {
        const lines = Array.isArray(cell.source) ? cell.source : [String(cell.source || '')];
        for (const line of lines) {
          if (/\bpip\s+install\b/i.test(line) && !/colab/i.test(line)) {
            warnings.push(`[${label}/${file}] Non-Colab "pip install" line found (use uv): ${line.trim().slice(0, 80)}`);
          }
        }
      }
    }
  }
}

// 10b. Verify every cited BibTeX entry has a valid 4-digit publication year
for (const key of citedAcrossReady) {
  const entry = bibEntries.get(key);
  if (entry && !/^\d{4}$/.test(String(entry.year || '').trim())) {
    errors.push(`[references.bib] Entry "@${key}" is missing a valid 4-digit year (got: "${entry.year || ''}").`);
  }
}

// 11. Check external links only when --check-links is passed
if (checkLinks && auditedTargets.length > 0) {
  const urls = new Set();
  for (const lec of auditedTargets) {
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
console.log(
  `\n=== Course Quality Check (${auditedTargets.length} chapter(s) audited, lang=${langArg}${strict ? ', STRICT' : ''}) ===`
);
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
