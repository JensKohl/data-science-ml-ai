import fs from 'node:fs';
import path from 'node:path';

/**
 * Minimal, deterministic BibTeX parser + IEEE citation formatter shared by
 * Astro (webbook), Slidev (build-slides.mjs), and scripts/check.mjs.
 */
function parseBalancedFields(body) {
  const fields = {};
  let i = 0;
  const len = body.length;
  while (i < len) {
    while (i < len && /[\s,]/.test(body[i])) i++;
    if (i >= len) break;
    const nameStart = i;
    while (i < len && /[a-zA-Z0-9_-]/.test(body[i])) i++;
    const fname = body.slice(nameStart, i).toLowerCase();
    while (i < len && /\s/.test(body[i])) i++;
    if (!fname || body[i] !== '=') {
      while (i < len && body[i] !== '\n') i++;
      continue;
    }
    i++; // skip '='
    while (i < len && /\s/.test(body[i])) i++;
    let val = '';
    if (body[i] === '{') {
      let depth = 0;
      const start = i + 1;
      while (i < len) {
        if (body[i] === '{') depth++;
        else if (body[i] === '}') {
          depth--;
          if (depth === 0) {
            val = body.slice(start, i);
            i++;
            break;
          }
        }
        i++;
      }
    } else if (body[i] === '"') {
      i++;
      const start = i;
      while (i < len && !(body[i] === '"' && body[i - 1] !== '\\')) i++;
      val = body.slice(start, i);
      if (body[i] === '"') i++;
    } else {
      const start = i;
      while (i < len && !/[\s,}]/.test(body[i])) i++;
      val = body.slice(start, i);
    }
    fields[fname] = cleanBibTeXValue(val);
  }
  return fields;
}

function cleanBibTeXValue(val = '') {
  return String(val)
    .replace(/\s+/g, ' ')
    .replace(/\\&/g, '&')
    .replace(/``/g, '“')
    .replace(/''/g, '”')
    .replace(/\{\\L\}/g, 'Ł')
    .replace(/\{\\l\}/g, 'ł')
    .trim();
}

export function parseBibTeX(bibPath) {
  const entries = new Map();
  if (!fs.existsSync(bibPath)) return entries;
  const raw = fs.readFileSync(bibPath, 'utf8');

  // Match @type{key, ... }
  const entryRe = /@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,([\s\S]*?)\n\s*\}/g;
  let m;
  while ((m = entryRe.exec(raw)) !== null) {
    const type = m[1].toLowerCase();
    const key = m[2].trim();
    const fields = parseBalancedFields(m[3]);
    entries.set(key, { type, key, ...fields });
  }
  return entries;
}

function normalizeQuotesForLang(str = '', lang = 'de') {
  if (lang === 'en') {
    return String(str).replace(/„([^“]+)“/g, '“$1”');
  }
  return String(str);
}

/**
 * Format author list into concise IEEE style: "A. Vaswani et al." or "P. Domingos"
 */
function formatAuthorsIEEE(authorStr = '', lang = 'de') {
  if (!authorStr) return lang === 'en' ? 'n.a.' : 'o. A.';
  const authors = authorStr.split(/\s+and\s+/i).map((a) => a.trim()).filter(Boolean);
  const fmtOne = (rawName) => {
    const trimmed = rawName.trim();
    // Corporate / institutional author wrapped in extra braces: {OpenTelemetry}
    if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
      return trimmed.slice(1, -1).trim();
    }
    const name = trimmed.replace(/[{}]/g, '');
    if (name.includes(',')) {
      const [last, first] = name.split(',').map((s) => s.trim());
      const initials = (first || '')
        .split(/\s+/)
        .filter(Boolean)
        .map((p) => `${p[0]}.`)
        .join(' ');
      return initials ? `${initials} ${last}` : last;
    }
    const parts = name.split(/\s+/);
    if (parts.length === 1) return parts[0];
    const last = parts.pop();
    const initials = parts.map((p) => `${p[0]}.`).join(' ');
    return `${initials} ${last}`;
  };
  if (authors.length === 1) return fmtOne(authors[0]);
  if (authors.length === 2) {
    return lang === 'en'
      ? `${fmtOne(authors[0])} and ${fmtOne(authors[1])}`
      : `${fmtOne(authors[0])} und ${fmtOne(authors[1])}`;
  }
  if (authors.length === 3) {
    return lang === 'en'
      ? `${fmtOne(authors[0])}, ${fmtOne(authors[1])}, and ${fmtOne(authors[2])}`
      : `${fmtOne(authors[0])}, ${fmtOne(authors[1])} und ${fmtOne(authors[2])}`;
  }
  return `${fmtOne(authors[0])} et al.`;
}

/**
 * Resolve best primary URL for a BibTeX entry.
 */
export function getEntryUrl(entry) {
  if (!entry) return '';
  const doi = entry.doi ? `https://doi.org/${entry.doi}` : '';
  return entry.url || (entry.eprint ? `https://arxiv.org/abs/${entry.eprint}` : doi);
}

/**
 * Format concise tooltip string for mouse-over on IEEE citations:
 * e.g. "P. Domingos (2012): A Few Useful Things to Know About Machine Learning"
 */
export function formatTooltipIEEE(entry, lang = 'de') {
  if (!entry) return '';
  const authors = formatAuthorsIEEE(entry.author, lang);
  const rawTitle = (lang === 'en' && entry.title_en) || entry.title;
  const title = rawTitle ? normalizeQuotesForLang(rawTitle.replace(/[{}]/g, ''), lang) : entry.key;
  const year = entry.year || (lang === 'en' ? 'n.d.' : 'o. J.');
  return `${authors} (${year}): ${title}`;
}

function escapeAttr(str = '') {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

/**
 * Format a single BibTeX entry into a standard IEEE reference string (Markdown/HTML safe).
 */
export function formatEntryIEEE(entry, lang = 'de') {
  if (!entry) return '';
  const authors = formatAuthorsIEEE(entry.author, lang);
  const rawTitle = (lang === 'en' && entry.title_en) || entry.title;
  const title = rawTitle ? normalizeQuotesForLang(rawTitle.replace(/[{}]/g, ''), lang) : entry.key;
  const year = entry.year || (lang === 'en' ? 'n.d.' : 'o. J.');
  const rawHowpub = (lang === 'en' && entry.howpublished_en) || entry.howpublished;
  const venue = normalizeQuotesForLang(
    entry.journal || entry.booktitle || rawHowpub || entry.publisher || '',
    lang
  );
  const eprint = entry.eprint ? `arXiv:${entry.eprint}` : '';
  const url = getEntryUrl(entry);

  let core;
  if (entry.type === 'book') {
    core = `${authors}, *${title}*${venue ? `, ${venue}` : ''}, ${year}.`;
  } else {
    const venuePart = venue ? ` *${venue}*,` : '';
    const eprintPart = !venue && eprint ? ` ${eprint},` : '';
    core =
      lang === 'en'
        ? `${authors}, “${title},”${venuePart}${eprintPart} ${year}.`
        : `${authors}, „${title},“${venuePart}${eprintPart} ${year}.`;
  }

  const onlineLabel = lang === 'en' ? '[Online]. Available:' : '[Online]. Verfügbar:';
  const linkPart = url ? ` ${onlineLabel} [${url}](${url})` : '';
  const rawNote = (lang === 'en' && entry.note_en) || entry.note;
  const notePart = rawNote ? ` ${normalizeQuotesForLang(rawNote, lang)}` : '';
  return `${core}${linkPart}${notePart}`;
}

/**
 * Scan raw markdown for [@key] or [@key1; @key2] citations in exact order of first appearance.
 * Returns { keyToNum: Map<string, number>, orderedKeys: string[] }.
 */
export function collectCitationsInOrder(markdown) {
  const keyToNum = new Map();
  const orderedKeys = [];
  const citeRe = /\[((?:@[a-zA-Z0-9_:-]+)(?:\s*[,;]\s*@[a-zA-Z0-9_:-]+)*)\]/g;
  let m;
  while ((m = citeRe.exec(markdown)) !== null) {
    const keys = m[1]
      .split(/\s*[,;]\s*/)
      .map((s) => s.replace(/^@/, '').trim())
      .filter(Boolean);
    for (const k of keys) {
      if (!keyToNum.has(k)) {
        orderedKeys.push(k);
        keyToNum.set(k, orderedKeys.length);
      }
    }
  }
  return { keyToNum, orderedKeys };
}

/**
 * Replace [@key] / [@k1; @k2] citations with IEEE numeric markers [1] / [1, 2].
 * Supports hover tooltips (via bibEntries) and clickable links in both Webbook (#ref-key) and Slidev (external URL).
 */
export function replaceCitationsWithIEEE(
  text,
  keyToNum,
  { htmlLinks = false, slideLinks = false, bibEntries = null, lang = 'de' } = {}
) {
  // Automatically coalesce adjacent citation brackets like "[@a], [@b]" or "[@a] [@b]" into "[@a; @b]" -> "[1, 2]"
  const coalesced = text.replace(
    /\[(@[a-zA-Z0-9_:-]+(?:\s*[,;]\s*@[a-zA-Z0-9_:-]+)*)\](?:\s*[,;]\s*|\s+)(?=\[@[a-zA-Z0-9_:-]+)/g,
    '[$1; '
  );
  // Repeat until all chains of 3+ adjacent citations ("[@a], [@b], [@c]") are merged into one bracket
  let merged = coalesced;
  while (true) {
    const next = merged.replace(
      /\[((?:@[a-zA-Z0-9_:-]+)(?:\s*[,;]\s*@[a-zA-Z0-9_:-]+)*);\s*\[(@[a-zA-Z0-9_:-]+(?:\s*[,;]\s*@[a-zA-Z0-9_:-]+)*)\]/g,
      '[$1; $2]'
    );
    if (next === merged) break;
    merged = next;
  }
  const citeRe = /\[((?:@[a-zA-Z0-9_:-]+)(?:\s*[,;]\s*@[a-zA-Z0-9_:-]+)*)\]/g;
  return merged.replace(citeRe, (_, group) => {
    const keys = group
      .split(/\s*[,;]\s*/)
      .map((s) => s.replace(/^@/, '').trim())
      .filter(Boolean);
    const nums = keys.map((k) => {
      const entry = bibEntries ? bibEntries.get(k) : null;
      return {
        key: k,
        num: keyToNum.get(k) ?? '?',
        tooltip: entry ? formatTooltipIEEE(entry, lang) : k,
        url: entry ? getEntryUrl(entry) : '',
      };
    });
    if (htmlLinks) {
      const inner = nums
        .map(({ key, num, tooltip }) => {
          const tip = escapeAttr(tooltip);
          return `<a href="#ref-${key}" class="ieee-cite-link" data-tooltip="${tip}" aria-label="${tip}">${num}</a>`;
        })
        .join(', ');
      return `<span class="ieee-cite">[${inner}]</span>`;
    }
    if (slideLinks) {
      const inner = nums
        .map(({ num, tooltip, url }) => {
          const tip = escapeAttr(tooltip);
          if (url) {
            return `<a href="${escapeAttr(url)}" target="_blank" rel="noopener noreferrer" class="ieee-cite-link" data-tooltip="${tip}" aria-label="${tip}">${num}</a>`;
          }
          return `<span class="ieee-cite-link" data-tooltip="${tip}" aria-label="${tip}">${num}</span>`;
        })
        .join(', ');
      return `<span class="ieee-cite">&#91;${inner}&#93;</span>`;
    }
    return `<span class="ieee-cite">&#91;${nums.map((x) => x.num).join(', ')}&#93;</span>`;
  });
}

export function resolveRootPath(fromDir) {
  let cur = fromDir;
  for (let i = 0; i < 6; i++) {
    if (fs.existsSync(path.join(cur, 'references.bib')) || fs.existsSync(path.join(cur, 'AUTHORING_GUIDE.md'))) {
      return cur;
    }
    cur = path.dirname(cur);
  }
  return process.cwd();
}
