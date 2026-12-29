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
import vm from 'node:vm';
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
    .replace(/<code\b[^>]*>[\s\S]*?<\/code>/gi, '')
    .replace(/https?:\/\/[^\s)>\]]+/g, '')
    .replace(/\$\$[\s\S]*?\$\$/g, '')
    .replace(/\$[^$\n]+\$/g, '');
}

function countDirectives(content, name) {
  const re = new RegExp(`^:::${name}(?:\\{|\\s|$)`, 'gm');
  return (content.match(re) || []).length;
}

function countWords(text) {
  const cleaned = stripNonProse(text)
    .replace(/^:::[a-zA-Z0-9_-]+(?:\{[^}]*\})?\s*$/gm, ' ')
    .replace(/^:::\s*$/gm, ' ')
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/[#*_>|`[\]()]/g, ' ');
  const words = cleaned.match(/[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*/g);
  return words ? words.length : 0;
}

function splitH2Sections(content) {
  const webNoCode = content
    .replace(/```[\s\S]*?```/g, '')
    .replace(/^:::(?:slides-only|slide-only)[^\n]*\n[\s\S]*?^:::\s*$/gm, '');
  const matches = [...webNoCode.matchAll(/^##\s+(.+)$/gm)];
  return matches.map((m, i) => {
    const start = m.index + m[0].length;
    const end = i + 1 < matches.length ? matches[i + 1].index : webNoCode.length;
    return {
      heading: m[1].trim(),
      words: countWords(webNoCode.slice(start, end)),
    };
  });
}

function extractDisplayMathCount(content) {
  const noCode = content.replace(/```[\s\S]*?```/g, '');
  return (noCode.match(/\$\$[\s\S]*?\$\$/g) || []).length;
}

function extractDecimalMetrics(content) {
  const cleaned = content
    .replace(/```[\s\S]*?```/g, '')
    .replace(/https?:\/\/[^\s)>\]]+/g, '')
    .replace(/^:::[a-zA-Z0-9_-]+\{[^}]*\}\s*$/gm, '')
    .replace(/<!--[\s\S]*?-->/g, '')
    // Ignore German DD.MM.YYYY calendar dates (localized to Month D, YYYY in EN)
    .replace(/\b\d{2}\.\d{2}\.\d{4}\b/g, '')
    // Normalize HTML non-breaking spaces (e.g., 59,6&nbsp;%) so DE and EN percentages match
    .replace(/&nbsp;/g, ' ')
    // Normalize German compound percentages ("88,7-%-Baseline" -> "88,7%-Baseline")
    .replace(/(\d)-%(?=-)/g, '$1%')
    // Normalize German percentage-point abbreviations ("7,8 %-Pkt." / "2,3 %-Punkte" -> "7,8 pp")
    .replace(/\s*%(?:-Pkt\.?|-Punkte?)/g, ' pp')
    // Normalize LaTeX thousands/decimal braces like 4{,}010{,}000 or 0{,}958
    .replace(/\{,\}/g, ',');
  const hits = cleaned.match(/\b\d+(?:[.,]\d+)+(?:\s*%)?/g) || [];
  const normalized = new Set();
  for (const h of hits) {
    const norm = h.replace(/,/g, '.').replace(/\s+%/g, '%');
    // Skip trivial section numbering like 1.1, 2.3 (single digit dot single digit without %)
    if (/^\d\.\d$/.test(norm)) continue;
    normalized.add(norm);
  }
  return normalized;
}

function findSingleBulletSlides(slides) {
  const hits = [];
  for (let i = 0; i < slides.length; i++) {
    const s = slides[i];
    if (s.attrs.layout === 'section') continue;
    const bodyNoNotes = s.lines.join('\n').split(/<!--\s*notes\s*-->/i)[0];
    const noCode = bodyNoCodeWithoutFences(bodyNoNotes);
    const lines = noCode.split(/\r?\n/);
    let runLen = 0;
    let runText = '';
    for (const line of lines) {
      if (/^[-*]\s+/.test(line)) {
        runLen++;
        if (runLen === 1) runText = line.trim();
      } else if (/^\s+/.test(line) && runLen > 0) {
        // Indented continuation or sub-bullet belongs to current bullet
        continue;
      } else {
        if (runLen === 1) {
          hits.push({ slideNum: i + 1, sample: runText.slice(0, 70) });
        }
        runLen = 0;
        runText = '';
      }
    }
    if (runLen === 1) {
      hits.push({ slideNum: i + 1, sample: runText.slice(0, 70) });
    }
  }
  return hits;
}

function bodyNoCodeWithoutFences(text) {
  return text.replace(/```[\s\S]*?```/g, '');
}

const GERMAN_ASSET_STOPWORDS_RE =
  /\b(?:Vorlesung|Abbildung|Lernrate|Starten|Zurücksetzen|Eingabe|Ausgabe|Ergebnis|Fehler|Trainingsdaten|Testdaten|Validierungsdaten|Lösungshinweise|Eigene Darstellung|Vertiefung|Achsenabschnitt|Steigung|Entscheidungsgrenze|Wahrscheinlichkeit|Genauigkeit)\b/g;

const ALLOWED_UMLAUT_WORDS =
  /^(?:Gauß\w*|Weiß\w*|Straß\w*|Groß\w*|Müller|Schölkopf|Gödel\w*|Schrödinger\w*|Kühl\w*|Zürich|München|Tübingen|Würzburg|Göttingen|Köln|Düsseldorf|Kärnten|Naïve\w*|naïve\w*|über\w*|Grün\w*|Büch\w*|Lübke|König\w*|Böhm\w*|Fröhlich|Höhne|Süß\w*|Krankenhaus\w*|krankenhaus\w*)$/i;

function findGermanLeftovers(text) {
  const cleaned = text
    .replace(/https?:\/\/[^\s"'<>]+/g, ' ')
    .replace(/&[a-z]+;/gi, ' ');
  const stopHits = cleaned.match(GERMAN_ASSET_STOPWORDS_RE) || [];
  const umlautHits = (cleaned.match(/[A-Za-zÄÖÜäöüß]*[äöüÄÖÜß][A-Za-zÄÖÜäöüß]*/g) || []).filter(
    (w) => !ALLOWED_UMLAUT_WORDS.test(w)
  );
  return [...new Set([...stopHits, ...umlautHits])];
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

      // Single-bullet list check inside slides (AUTHORING_GUIDE §3.3 / improvement-log.md)
      const singleBullets = findSingleBulletSlides(slides);
      for (const sb of singleBullets) {
        warnings.push(`${tag} Single-bullet list in slide block #${sb.slideNum}: "${sb.sample}..."`);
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
      const sentences = quoteOnly.split(/(?:(?<!\d)\.(?!\d)|[!?])+/).filter((s) => s.trim().length > 10);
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

      // EN asset path enforcement: warn if still referencing DE diagrams/charts/labs instead of /en/
      const deDiagIncRe = /<!--\s*include:\s*(assets\/diagrams\/(?!en\/)[^\s]+)\s*-->/g;
      let ddim;
      while ((ddim = deDiagIncRe.exec(lec.content)) !== null) {
        const enCandidate = ddim[1].replace(/^assets\/diagrams\//, 'assets/diagrams/en/');
        if (fs.existsSync(path.join(ROOT, enCandidate))) {
          errors.push(`${tag} Still includes DE diagram "${ddim[1]}" even though EN version exists ("${enCandidate}").`);
        } else {
          warnings.push(`${tag} Includes non-/en/ diagram: ${ddim[1]} (translate into assets/diagrams/en/).`);
        }
      }
      const deImgPathRe = /!\[[^\]]*\]\((\/(?:diagrams|figures)\/(?!en\/)[^)\s]+)\)/g;
      let dipm;
      while ((dipm = deImgPathRe.exec(lec.content)) !== null) {
        const p = dipm[1];
        if (p.startsWith('/diagrams/')) {
          warnings.push(`${tag} References non-/en/ diagram image: ${p}`);
        } else if (
          p.startsWith('/figures/') &&
          !/(?:-orig-|blueprint|style-transfer|fresenius-logo|\.(?:jpg|jpeg|gif|mp4)$)/i.test(p)
        ) {
          warnings.push(`${tag} References non-/en/ generated figure: ${p} (use /figures/en/... for labeled charts).`);
        }
      }
      const deMarimoRe = /:::marimo\{[^}]*(?:source="\/notebooks\/(?!en\/)[^"]+"|src="\/marimo\/(?!en\/)[^"]+")[^}]*\}/g;
      const deMarimoHits = lec.content.match(deMarimoRe) || [];
      for (const hit of deMarimoHits) {
        warnings.push(`${tag} :::marimo still points to German path instead of /en/: ${hit.slice(0, 90)}`);
      }
    }
  }
}

// 9j. Cross-language structural, anti-abridgment & formula/metric parity check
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

    // Anti-abridgment gate: total & section-by-section word-count ratio
    const deTotalWords = countWords(deLec.content);
    const enTotalWords = countWords(enLec.content);
    if (deTotalWords >= 100) {
      const ratio = enTotalWords / deTotalWords;
      if (ratio < 0.6) {
        errors.push(
          `[parity/${id}] Possible severe abridgment: EN has ${enTotalWords} words vs DE ${deTotalWords} (${Math.round(ratio * 100)}%).`
        );
      } else if (ratio < 0.72 || ratio > 1.45) {
        warnings.push(
          `[parity/${id}] Chapter word-count ratio unusual: EN ${enTotalWords} vs DE ${deTotalWords} (${Math.round(ratio * 100)}%).`
        );
      }
    }

    const deSecs = splitH2Sections(deLec.content);
    const enSecs = splitH2Sections(enLec.content);
    const secCount = Math.min(deSecs.length, enSecs.length);
    for (let i = 0; i < secCount; i++) {
      if (deSecs[i].words < 60) continue;
      const r = enSecs[i].words / deSecs[i].words;
      if (r < 0.6) {
        errors.push(
          `[parity/${id}] Section "${enSecs[i].heading}" severely abridged: EN ${enSecs[i].words}w vs DE ${deSecs[i].words}w (${Math.round(r * 100)}%).`
        );
      } else if (r < 0.72 || r > 1.45) {
        warnings.push(
          `[parity/${id}] Section "${enSecs[i].heading}" word-count ratio ${Math.round(r * 100)}% (EN ${enSecs[i].words}w vs DE ${deSecs[i].words}w).`
        );
      }
    }

    // Display-math ($$...$$) & decimal/percentage metric parity
    const deMath = extractDisplayMathCount(deLec.content);
    const enMath = extractDisplayMathCount(enLec.content);
    if (deMath !== enMath) {
      warnings.push(`[parity/${id}] Display math ($$...$$) count differs (DE=${deMath}, EN=${enMath}).`);
    }
    const deMetrics = extractDecimalMetrics(deLec.content);
    const enMetrics = extractDecimalMetrics(enLec.content);
    const missingMetrics = [...deMetrics].filter((m) => !enMetrics.has(m));
    if (missingMetrics.length > 0) {
      warnings.push(
        `[parity/${id}] Numeric metric(s) from DE missing in EN: ${missingMetrics.slice(0, 10).join(', ')}`
      );
    }
  }
}

// 9k. EN multi-asset German-leftover scanner & HTML lab JS syntax verification
if (langsToAudit.includes('en')) {
  const matchesFilter = (name) => !lectureFilter || name.toLowerCase().startsWith(lectureFilter.toLowerCase());

  // 1) assets/diagrams/en/*.{svg,mmd}
  const enDiagDir = path.join(ROOT, 'assets', 'diagrams', 'en');
  if (fs.existsSync(enDiagDir)) {
    for (const file of fs.readdirSync(enDiagDir).filter((f) => /\.(svg|mmd)$/i.test(f) && matchesFilter(f)).sort()) {
      const raw = fs.readFileSync(path.join(enDiagDir, file), 'utf8');
      const textToScan = file.endsWith('.svg')
        ? [...raw.matchAll(/<(?:text|tspan|title|desc)\b[^>]*>([\s\S]*?)<\/(?:text|tspan|title|desc)>/gi)]
            .map((m) => m[1].replace(/<[^>]+>/g, ' '))
            .join(' ')
        : raw;
      const leftovers = findGermanLeftovers(textToScan);
      if (leftovers.length > 0) {
        warnings.push(`[assets/diagrams/en/${file}] Possible German leftover(s): ${leftovers.slice(0, 8).join(', ')}`);
      }
    }
  }

  // 2) web/public/marimo/en/*/index.html (German leftovers + JS syntax check)
  const enMarimoHtmlDir = path.join(ROOT, 'web', 'public', 'marimo', 'en');
  if (fs.existsSync(enMarimoHtmlDir)) {
    for (const entry of fs.readdirSync(enMarimoHtmlDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (!entry.isDirectory() || !matchesFilter(entry.name)) continue;
      const htmlPath = path.join(enMarimoHtmlDir, entry.name, 'index.html');
      if (!fs.existsSync(htmlPath)) continue;
      const raw = fs.readFileSync(htmlPath, 'utf8');

      // Syntax-check classic inline <script> blocks using vm.Script (no execution)
      const scriptRe = /<script\b([^>]*)>([\s\S]*?)<\/script>/gi;
      let sm;
      let scriptIdx = 0;
      while ((sm = scriptRe.exec(raw)) !== null) {
        scriptIdx++;
        const attrs = sm[1] || '';
        const code = sm[2] || '';
        if (/\bsrc\s*=/.test(attrs)) continue;
        if (/\btype\s*=\s*["'](?!text\/javascript|application\/javascript)[^"']+["']/i.test(attrs)) continue;
        if (!code.trim()) continue;
        try {
          new vm.Script(code, { filename: `web/public/marimo/en/${entry.name}/index.html#script-${scriptIdx}` });
        } catch (err) {
          errors.push(
            `[web/public/marimo/en/${entry.name}/index.html] JS syntax error in <script> #${scriptIdx}: ${err.message}`
          );
        }
      }

      // Scan visible HTML text & JS string literals for German leftovers
      const strippedHtml = raw
        .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, ' ')
        .replace(/<[^>]+>/g, ' ');
      const leftovers = findGermanLeftovers(strippedHtml);
      if (leftovers.length > 0) {
        warnings.push(
          `[web/public/marimo/en/${entry.name}/index.html] Possible German leftover(s): ${leftovers.slice(0, 8).join(', ')}`
        );
      }
    }
  }

  // 3) notebooks/en/marimo/*.py
  const enMarimoPyDir = path.join(ROOT, 'notebooks', 'en', 'marimo');
  if (fs.existsSync(enMarimoPyDir)) {
    for (const file of fs.readdirSync(enMarimoPyDir).filter((f) => f.endsWith('.py') && matchesFilter(f)).sort()) {
      const raw = fs.readFileSync(path.join(enMarimoPyDir, file), 'utf8');
      const leftovers = findGermanLeftovers(raw);
      if (leftovers.length > 0) {
        warnings.push(`[notebooks/en/marimo/${file}] Possible German leftover(s): ${leftovers.slice(0, 8).join(', ')}`);
      }
    }
  }

  // 4) notebooks/en/{exercises,solutions}/*.ipynb
  for (const sub of ['exercises', 'solutions']) {
    const dir = path.join(ROOT, 'notebooks', 'en', sub);
    if (!fs.existsSync(dir)) continue;
    for (const file of fs.readdirSync(dir).filter((f) => f.endsWith('.ipynb') && matchesFilter(f)).sort()) {
      try {
        const nb = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
        const text = (nb.cells || [])
          .map((c) => (Array.isArray(c.source) ? c.source.join('') : String(c.source || '')))
          .join('\n');
        const leftovers = findGermanLeftovers(text);
        if (leftovers.length > 0) {
          warnings.push(`[notebooks/en/${sub}/${file}] Possible German leftover(s): ${leftovers.slice(0, 8).join(', ')}`);
        }
      } catch {
        // JSON error already reported in Section 10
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
        // Publisher bot/CDN gateways (e.g., Nature/Springer) occasionally return 503 to headless
        // HEAD requests after a valid doi.org 302 redirect. Verify the DOI itself resolves first.
        if (url.startsWith('https://doi.org/') && res.status === 503) {
          const doiCheck = await fetch(url, {
            method: 'HEAD',
            redirect: 'manual',
            signal: AbortSignal.timeout(10000),
          });
          if (doiCheck.status >= 300 && doiCheck.status < 400 && doiCheck.headers.get('location')) {
            warnings.push(
              `[links] DOI resolves (${doiCheck.status} -> ${doiCheck.headers.get('location')}) but publisher returned 503 to automated HEAD: ${url}`
            );
            continue;
          }
        }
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
