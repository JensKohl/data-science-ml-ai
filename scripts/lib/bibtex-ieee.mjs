import fs from 'node:fs';
import path from 'node:path';

/**
 * Minimal, deterministic BibTeX parser + IEEE citation formatter shared by
 * Astro (webbook), Slidev (build-slides.mjs), and scripts/check.mjs.
 */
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
    const body = m[3];
    const fields = {};

    const fieldRe = /([a-zA-Z0-9_-]+)\s*=\s*(?:\{([\s\S]*?)\}|"([\s\S]*?)"|(\d+))\s*,?/g;
    let fm;
    while ((fm = fieldRe.exec(body)) !== null) {
      const fname = fm[1].toLowerCase();
      const val = (fm[2] ?? fm[3] ?? fm[4] ?? '').replace(/\s+/g, ' ').trim();
      fields[fname] = val;
    }

    entries.set(key, { type, key, ...fields });
  }
  return entries;
}

/**
 * Format author list into concise IEEE style: "A. Vaswani et al." or "P. Domingos"
 */
function formatAuthorsIEEE(authorStr = '') {
  if (!authorStr) return 'o. A.';
  const authors = authorStr.split(/\s+and\s+/i).map((a) => a.trim()).filter(Boolean);
  const fmtOne = (name) => {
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
  if (authors.length === 2) return `${fmtOne(authors[0])} und ${fmtOne(authors[1])}`;
  if (authors.length === 3) return `${fmtOne(authors[0])}, ${fmtOne(authors[1])} und ${fmtOne(authors[2])}`;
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
export function formatTooltipIEEE(entry) {
  if (!entry) return '';
  const authors = formatAuthorsIEEE(entry.author);
  const title = entry.title ? entry.title.replace(/[{}]/g, '') : entry.key;
  const year = entry.year || 'o. J.';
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
export function formatEntryIEEE(entry) {
  if (!entry) return '';
  const authors = formatAuthorsIEEE(entry.author);
  const title = entry.title ? entry.title.replace(/[{}]/g, '') : entry.key;
  const year = entry.year || 'o. J.';
  const venue = entry.journal || entry.booktitle || entry.howpublished || entry.publisher || '';
  const eprint = entry.eprint ? `arXiv:${entry.eprint}` : '';
  const url = getEntryUrl(entry);

  let core;
  if (entry.type === 'book') {
    core = `${authors}, *${title}*${venue ? `, ${venue}` : ''}, ${year}.`;
  } else {
    const venuePart = venue ? ` *${venue}*,` : '';
    const eprintPart = !venue && eprint ? ` ${eprint},` : '';
    core = `${authors}, „${title},“${venuePart}${eprintPart} ${year}.`;
  }

  const linkPart = url ? ` [Online]. Verfügbar: [${url}](${url})` : '';
  const notePart = entry.note ? ` ${entry.note}` : '';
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
  { htmlLinks = false, slideLinks = false, bibEntries = null } = {}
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
        tooltip: entry ? formatTooltipIEEE(entry) : k,
        url: entry ? getEntryUrl(entry) : '',
      };
    });
    if (htmlLinks) {
      const inner = nums
        .map(({ key, num, tooltip }) => {
          const tip = escapeAttr(tooltip);
          return `<a href="#ref-${key}" class="ieee-cite-link" data-tooltip="${tip}" title="${tip}">${num}</a>`;
        })
        .join(', ');
      return `<span class="ieee-cite">[${inner}]</span>`;
    }
    if (slideLinks) {
      const inner = nums
        .map(({ num, tooltip, url }) => {
          const tip = escapeAttr(tooltip);
          if (url) {
            return `<a href="${escapeAttr(url)}" target="_blank" rel="noopener noreferrer" class="ieee-cite-link" data-tooltip="${tip}" title="${tip}">${num}</a>`;
          }
          return `<span class="ieee-cite-link" data-tooltip="${tip}" title="${tip}">${num}</span>`;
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
