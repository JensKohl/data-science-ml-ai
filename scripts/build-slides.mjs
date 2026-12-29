#!/usr/bin/env node
/**
 * Single-Source Slidev Builder (DE & EN)
 *
 * Reads Markdown lectures in lectures/{de,en}/*.md, extracts :::slides-and-book and
 * :::slides-only blocks, resolves shared <!-- include: assets/... --> diagrams,
 * formats IEEE citations ([@key] -> [1]), converts <!-- notes --> into Slidev
 * speaker notes, checks slide count & minutes budget, and compiles Slidev HTML.
 *
 * Usage:
 *   node scripts/build-slides.mjs [--lang de|en|all] [--build|--dev|--pdf|--md-only] [--incremental|--force] [filter]
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import matter from 'gray-matter';
import {
  collectCitationsInOrder,
  formatTooltipIEEE,
  getEntryUrl,
  parseBibTeX,
  replaceCitationsWithIEEE,
} from './lib/bibtex-ieee.mjs';

const ROOT = path.resolve(import.meta.dirname, '..');
const ASSETS_DIAGRAMS = path.join(ROOT, 'assets', 'diagrams');
const ASSETS_FIGURES = path.join(ROOT, 'assets', 'figures');
const SLIDES_DIR = path.join(ROOT, 'slides');
const SLIDES_PUBLIC_DIAGRAMS = path.join(SLIDES_DIR, 'public', 'diagrams');
const SLIDES_PUBLIC_FIGURES = path.join(SLIDES_DIR, 'public', 'figures');
const SLIDES_PDF_OUT = path.join(SLIDES_DIR, 'dist');
const WEB_PUBLIC_DIAGRAMS = path.join(ROOT, 'web', 'public', 'diagrams');
const WEB_PUBLIC_FIGURES = path.join(ROOT, 'web', 'public', 'figures');

const args = process.argv.slice(2);
const incremental = args.includes('--incremental');
const forceRebuild = args.includes('--force');
const REPO_URL = 'https://github.com/JensKohl/data-science-ml-ai';

function parseLangArg(argv) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--lang' && argv[i + 1]) return argv[i + 1].toLowerCase();
    if (argv[i].startsWith('--lang=')) return argv[i].slice('--lang='.length).toLowerCase();
  }
  return 'de';
}

function parseFilterArg(argv) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--lang') {
      i++;
      continue;
    }
    if (!argv[i].startsWith('--')) return argv[i];
  }
  return undefined;
}

const langArg = parseLangArg(args);
if (!['de', 'en', 'all'].includes(langArg)) {
  console.error(`[slidev] Invalid --lang value "${langArg}". Expected de, en, or all.`);
  process.exit(1);
}
const langsToRun = langArg === 'all' ? ['de', 'en'] : [langArg];

const mode = args.includes('--dev')
  ? 'dev'
  : args.includes('--pdf')
    ? 'pdf'
    : args.includes('--md-only')
      ? 'md-only'
      : 'build';

const filterArg = parseFilterArg(args);
const basePrefix = (process.env.BASE_PATH || '/').replace(/\/$/, '');

const SLIDE_UI = {
  de: {
    courseTitle: 'Einführung in Machine Learning',
    courseTitleFull: 'Einführung in Machine Learning & Künstliche Intelligenz',
    semester: 'WS 26/27',
    lectureWord: 'Vorlesung',
    roadmapTitle: '# Roadmap Vorlesung',
    bibTitle: '# Verwendete Quellen',
    bibSubtitle: '## Klickbare Primärliteratur dieser Vorlesung',
    partWord: 'Teil',
    diagramAlt: 'Diagramm',
    feedbackTitle: 'Fehler auf dieser Folie melden',
    feedbackIssuePrefix: '[Folien-Feedback] VL',
    feedbackSlideWord: 'Folie',
    feedbackSourceLabel: 'Quelldatei',
    feedbackDescHeading: '### Beschreibung (Tippfehler, Layout oder Inhalt)',
    feedbackSyncLine: '- [ ] Mit der anderen Sprachfassung (DE ↔ EN) abgeglichen (oder rein sprachspezifisch)',
    otherLangLabel: 'EN',
    otherLangTitle: 'Englische Folien öffnen',
  },
  en: {
    courseTitle: 'Introduction to Machine Learning',
    courseTitleFull: 'Introduction to Machine Learning & Artificial Intelligence',
    semester: 'Fall 26/27',
    lectureWord: 'Lecture',
    roadmapTitle: '# Lecture Roadmap',
    bibTitle: '# References',
    bibSubtitle: '## Clickable primary literature for this lecture',
    partWord: 'Part',
    diagramAlt: 'Diagram',
    feedbackTitle: 'Report an issue on this slide',
    feedbackIssuePrefix: '[Slides Feedback] Lecture',
    feedbackSlideWord: 'Slide',
    feedbackSourceLabel: 'Source File',
    feedbackDescHeading: '### Description (typo, layout, or content)',
    feedbackSyncLine: '- [ ] Synced to other language (DE ↔ EN) — or marked language-only',
    otherLangLabel: 'DE',
    otherLangTitle: 'Open German slides',
  },
};

function computeDeckHash(deckContent, slideBase) {
  const hash = crypto.createHash('sha256');
  hash.update('slidev-deck-v1\n');
  hash.update(slideBase + '\n');
  hash.update(deckContent);
  for (const extra of [
    path.join(SLIDES_DIR, 'styles', 'index.css'),
    path.join(SLIDES_DIR, 'package-lock.json'),
  ]) {
    if (fs.existsSync(extra)) {
      hash.update(fs.readFileSync(extra));
    }
  }
  // Include referenced figures/diagrams so regenerated charts invalidate only affected decks
  const assetRe = /\/(figures|diagrams)\/([^)"'\s>]+)/g;
  const seen = new Set();
  let m;
  while ((m = assetRe.exec(deckContent)) !== null) {
    const rel = path.join(ROOT, 'assets', m[1], m[2]);
    if (seen.has(rel)) continue;
    seen.add(rel);
    if (fs.existsSync(rel) && fs.statSync(rel).isFile()) {
      hash.update(rel);
      hash.update(fs.readFileSync(rel));
    }
  }
  return hash.digest('hex').slice(0, 20);
}

function buildSlideFooter(footerText, pageNum, totalPages, lecMeta, lang = 'de') {
  const ui = SLIDE_UI[lang];
  let feedbackHtml = '';
  let langSwitchHtml = '';
  if (lecMeta) {
    if (lecMeta.counterpartSlideUrl) {
      const safeAlt = lecMeta.counterpartSlideUrl.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
      langSwitchHtml = `<a class="ml-footer-feedback" href="${safeAlt}" title="${ui.otherLangTitle}">${ui.otherLangLabel}</a><span class="ml-footer-sep">·</span>`;
    }
    const params = new URLSearchParams({
      title: `${ui.feedbackIssuePrefix} ${lecMeta.id} (${ui.feedbackSlideWord} ${pageNum}/${totalPages}): ${lecMeta.title}`,
      body: [
        `**${ui.lectureWord}:** ${lecMeta.id} (${lecMeta.title})`,
        `**${ui.feedbackSlideWord}:** ${pageNum} / ${totalPages}`,
        `**${ui.feedbackSourceLabel}:** \`lectures/${lang}/${lecMeta.slug}.md\``,
        '',
        ui.feedbackDescHeading,
        '',
        ui.feedbackSyncLine,
        '',
      ].join('\n'),
      labels: `feedback,lang:${lang}`,
    });
    const href = `${REPO_URL}/issues/new?${params.toString()}`
      .replace(/&/g, '&amp;')
      .replace(/"/g, '&quot;');
    feedbackHtml = `<a class="ml-footer-feedback" href="${href}" target="_blank" rel="noopener noreferrer" title="${ui.feedbackTitle}">Feedback</a><span class="ml-footer-sep">·</span>`;
  }
  return `<div class="ml-footer"><span>${footerText}</span><span class="ml-footer-right">${langSwitchHtml}${feedbackHtml}<span>${pageNum} / ${totalPages}</span></span></div>`;
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyDir(src, dest) {
  if (!fs.existsSync(src)) return;
  ensureDir(dest);
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (
      entry.name === 'src' ||
      entry.name === '__pycache__' ||
      entry.name === '.DS_Store' ||
      entry.name === 'wikimedia_cache' ||
      entry.name.endsWith('.pyc')
    ) {
      continue;
    }
    const s = path.join(src, entry.name);
    const d = path.join(dest, entry.name);
    if (entry.isDirectory()) copyDir(s, d);
    else fs.copyFileSync(s, d);
  }
}

function parseAttrs(raw) {
  const attrs = {};
  const re = /([a-zA-Z0-9_-]+)\s*=\s*"([^"]*)"/g;
  let m;
  while ((m = re.exec(raw)) !== null) {
    attrs[m[1]] = m[2];
  }
  return attrs;
}

export function extractSlides(markdown) {
  const lines = markdown.split(/\r?\n/);
  const slides = [];
  let active = null;
  let depth = 0;

  for (const line of lines) {
    if (!active) {
      const m = line.match(/^:::(slides-and-book|slides-only|slide-only|slide)(?:\{([^}]*)\})?\s*$/);
      if (m) {
        active = {
          kind: m[1],
          attrs: parseAttrs(m[2] || ''),
          lines: [],
        };
        depth = 1;
      }
      continue;
    }

    if (/^:::[a-zA-Z]/.test(line)) {
      depth++;
      active.lines.push(line);
      continue;
    }

    if (/^:::\s*$/.test(line)) {
      depth--;
      if (depth === 0) {
        slides.push(active);
        active = null;
        continue;
      }
    }

    active.lines.push(line);
  }
  return slides;
}

function resolveIncludes(text, lang = 'de') {
  const alt = SLIDE_UI[lang].diagramAlt;
  return text.replace(/<!--\s*include:\s*([^\s]+)\s*-->/g, (_, relPath) => {
    const absPath = path.join(ROOT, relPath);
    if (relPath.endsWith('.mmd') && fs.existsSync(absPath)) {
      const mmd = fs.readFileSync(absPath, 'utf8').trim();
      return `\`\`\`mermaid\n${mmd}\n\`\`\``;
    }
    if (/\.(svg|png|jpg|jpeg|webp)$/i.test(relPath)) {
      const slideSrc = relPath.replace(/^assets\//, '/');
      return `![${alt}](${slideSrc})`;
    }
    return '';
  });
}

function formatSlide(slide, footerText, pageNum, totalPages, keyToNum, bibEntries, lecMeta, lang = 'de') {
  const rawBody = slide.lines.join('\n').trim();
  const noteParts = rawBody.split(/<!--\s*notes\s*-->/i);
  let text = noteParts[0].trim();
  const speakerNotes = noteParts.length > 1 ? noteParts.slice(1).join('\n').trim() : '';

  text = resolveIncludes(text, lang);
  // Root-relative /figures/ and /diagrams/ are resolved by Slidev/Vite against slides/public/
  // and prefixed with --base automatically. Only <iframe> / <a> links to /marimo/ and /notebooks/
  // bypass Vite's asset URL transformer and need the site BASE_PATH prefix for GitHub Pages.
  if (basePrefix) {
    text = text
      .replace(/\]\(\/(marimo|notebooks)\//g, `](${basePrefix}/$1/`)
      .replace(/(src|href)="\/(marimo|notebooks)\//g, `$1="${basePrefix}/$2/`);
  }
  text = replaceCitationsWithIEEE(text, keyToNum, {
    htmlLinks: false,
    slideLinks: true,
    bibEntries,
    lang,
  });

  // Promote ### or #### heading (outside fenced code blocks!) to # title + optional ## subtitle,
  // or fall back to slide.attrs.title when a :::slides-and-book block omits a redundant webbook heading
  const textOutsideCode = text.replace(/```[\s\S]*?```/g, '');
  if (!/^#\s/m.test(textOutsideCode)) {
    if (/^#{3,4}\s+/m.test(textOutsideCode)) {
      text = text.replace(/^#{3,4}\s+(.+)$/m, (_, title) => {
        const sub = slide.attrs.subtitle ? `\n## ${slide.attrs.subtitle}` : '';
        return `# ${title}${sub}`;
      });
    } else if (slide.attrs.title) {
      const sub = slide.attrs.subtitle ? `\n## ${slide.attrs.subtitle}` : '';
      text = `# ${slide.attrs.title}${sub}\n\n${text}`;
    }
  } else if (slide.attrs.subtitle && !/^##\s/m.test(textOutsideCode)) {
    text = text.replace(/^(#\s+.+)$/m, `$1\n## ${slide.attrs.subtitle}`);
  }

  text = text
    .replace(/class="cols"/g, 'class="ml-cols"')
    .replace(/class="card"/g, 'class="ml-card"');

  const isSection = slide.attrs.layout === 'section';

  // Separate header (# / ##), main body (wrapped in .ml-body for balanced vertical alignment), and trailing takeaway (> ...)
  let structuredText = text;
  if (!isSection) {
    const lines = text.split('\n');
    const headerLines = [];
    let idx = 0;
    while (idx < lines.length && (/^#{1,2}\s/.test(lines[idx]) || lines[idx].trim() === '')) {
      headerLines.push(lines[idx]);
      idx++;
    }
    const restLines = lines.slice(idx);
    // Find trailing blockquote takeaway
    let bqStart = restLines.length;
    for (let i = restLines.length - 1; i >= 0; i--) {
      const trimmed = restLines[i].trim();
      if (trimmed === '') continue;
      if (trimmed.startsWith('>')) {
        bqStart = i;
        while (bqStart > 0 && restLines[bqStart - 1].trim().startsWith('>')) {
          bqStart--;
        }
      }
      break;
    }
    const bodyLines = restLines.slice(0, bqStart).join('\n').trim();
    const takeawayLines = restLines.slice(bqStart).join('\n').trim();
    const parts = [headerLines.join('\n').trim()];
    if (bodyLines) {
      parts.push(`<div class="ml-body">\n\n${bodyLines}\n\n</div>`);
    }
    if (takeawayLines) {
      parts.push(takeawayLines);
    }
    structuredText = parts.filter(Boolean).join('\n\n');
  }

  const footerHtml = `\n${buildSlideFooter(footerText, pageNum, totalPages, lecMeta, lang)}`;
  const notesBlock = speakerNotes ? `\n\n<!--\n${speakerNotes}\n-->` : '';

  const fmLines = [];
  if (isSection) fmLines.push('layout: section');
  if (slide.attrs.transition) fmLines.push(`transition: ${slide.attrs.transition}`);

  return {
    frontmatter: fmLines.join('\n'),
    body: `${structuredText}${footerHtml}${notesBlock}`,
  };
}

const EN_ROADMAP_TITLES = {
  '01': 'Introduction & Overview',
  '02': 'Data Science Fundamentals',
  '03': 'Unsupervised Learning',
  '04': 'Supervised Learning I: Regression',
  '05': 'Supervised Learning II: Classification',
  '06': 'Model Evaluation & Common Pitfalls',
  '07': 'Neural Networks & Deep Learning Fundamentals',
  '08': 'Computer Vision: CNNs, Data Augmentation & Transfer Learning',
  '09': 'Explainable AI (XAI), Bias, Fairness & AI Regulation',
  '10': 'Sequential Data, Transformers & How LLMs Are Built',
  '11': 'Generative AI for Text and Images',
  '12': 'Agentic AI',
  '13': 'Reinforcement Learning',
};

function buildRoadmapSlide(allLectures, currentId, footerText, totalPages, lecMeta, lang = 'de', fallbackLectures = []) {
  const ui = SLIDE_UI[lang];
  const activeById = new Map(allLectures.map((l) => [l.data.id, l]));
  const source =
    lang === 'en' && fallbackLectures.length > 0 ? fallbackLectures : allLectures;
  const weekly = source
    .filter((l) => l.data.act <= 4)
    .sort((a, b) => a.data.order - b.data.order);

  const items = weekly.map((l) => {
    const active = activeById.get(l.data.id);
    const title =
      active?.data.title ||
      (lang === 'en' ? EN_ROADMAP_TITLES[l.data.id] : null) ||
      l.data.title;
    return l.data.id === currentId ? `1. **${title}**` : `1. ${title}`;
  });

  return {
    frontmatter: 'class: ml-roadmap',
    body: [
      ui.roadmapTitle,
      `## ${ui.courseTitleFull}`,
      '',
      '<div class="ml-body">',
      '',
      ...items,
      '',
      '</div>',
      '',
      buildSlideFooter(footerText, 2, totalPages, lecMeta, lang),
    ].join('\n'),
  };
}

const MAX_BIB_PER_SLIDE = 28;

function buildBibliographySlides(orderedKeys, bibEntries, footerText, startPageNum, totalPages, lecMeta, lang = 'de') {
  const ui = SLIDE_UI[lang];
  const items = orderedKeys
    .map((key, idx) => {
      const entry = bibEntries.get(key);
      if (!entry) return '';
      const label = formatTooltipIEEE(entry, lang);
      const url = getEntryUrl(entry);
      const num = idx + 1;
      const rawHowpub = (lang === 'en' && entry.howpublished_en) || entry.howpublished;
      const venue = entry.journal || entry.booktitle || rawHowpub || entry.publisher || '';
      const venueSuffix = venue ? ` · <em>${venue}</em>` : '';
      const linked = url
        ? `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`
        : label;
      return `<li><span class="ml-bib-num">&#91;${num}&#93;</span> ${linked}${venueSuffix}</li>`;
    })
    .filter(Boolean);

  if (items.length === 0) return [];
  const numSlides = Math.ceil(items.length / MAX_BIB_PER_SLIDE);
  const chunkSize = Math.ceil(items.length / numSlides);
  const slides = [];

  for (let p = 0; p < numSlides; p++) {
    const chunk = items.slice(p * chunkSize, (p + 1) * chunkSize);
    const denseClass =
      chunk.length > 22
        ? ' ml-bib-dense ml-bib-compact'
        : chunk.length > 14
          ? ' ml-bib-dense'
          : '';
    const partSuffix = numSlides > 1 ? ` (${ui.partWord} ${p + 1}/${numSlides})` : '';
    const pageNum = startPageNum + p;
    slides.push({
      frontmatter: `class: ml-bib-slide${denseClass}`,
      body: [
        `${ui.bibTitle}${partSuffix}`,
        ui.bibSubtitle,
        '',
        '<div class="ml-body">',
        '<ul class="ml-bib-list">',
        ...chunk,
        '</ul>',
        '</div>',
        '',
        buildSlideFooter(footerText, pageNum, totalPages, lecMeta, lang),
      ].join('\n'),
    });
  }
  return slides;
}

function joinSlidevSlides(cover, slides) {
  const parts = [cover];
  for (const s of slides) {
    if (s.frontmatter) {
      parts.push(`---\n${s.frontmatter}\n---\n\n${s.body}`);
    } else {
      parts.push(`---\n\n${s.body}`);
    }
  }
  return parts.join('\n\n') + '\n';
}

function pruneUnusedPublicAssets(outDir, deckContent) {
  const referenced = { figures: new Set(), diagrams: new Set() };
  const assetRe = /\/(figures|diagrams)\/([^)"'\s>?#]+)/g;
  let m;
  while ((m = assetRe.exec(deckContent)) !== null) {
    referenced[m[1]].add(m[2].replace(/\\/g, '/'));
  }

  function walkAndPrune(baseDir, currentDir, allowedSet) {
    if (!fs.existsSync(currentDir)) return;
    for (const entry of fs.readdirSync(currentDir, { withFileTypes: true })) {
      const full = path.join(currentDir, entry.name);
      if (entry.isDirectory()) {
        walkAndPrune(baseDir, full, allowedSet);
        if (fs.existsSync(full) && fs.readdirSync(full).length === 0) {
          fs.rmSync(full, { recursive: true, force: true });
        }
      } else if (entry.isFile()) {
        const rel = path.relative(baseDir, full).replace(/\\/g, '/');
        if (!allowedSet.has(rel)) {
          fs.rmSync(full, { force: true });
        }
      }
    }
  }

  for (const kind of ['figures', 'diagrams']) {
    const dir = path.join(outDir, kind);
    walkAndPrune(dir, dir, referenced[kind]);
    if (fs.existsSync(dir) && fs.readdirSync(dir).length === 0) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
}

function readLecturesForLang(lang) {
  const dir = path.join(ROOT, 'lectures', lang);
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => f.endsWith('.md'))
    .sort()
    .map((file) => {
      const raw = fs.readFileSync(path.join(dir, file), 'utf8');
      const parsed = matter(raw);
      return {
        slug: file.replace(/\.md$/, ''),
        raw,
        data: parsed.data,
        content: parsed.content,
      };
    });
}

// Only execute CLI when invoked directly
if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(import.meta.filename)) {
  copyDir(ASSETS_DIAGRAMS, WEB_PUBLIC_DIAGRAMS);
  copyDir(ASSETS_DIAGRAMS, SLIDES_PUBLIC_DIAGRAMS);
  copyDir(ASSETS_FIGURES, WEB_PUBLIC_FIGURES);
  copyDir(ASSETS_FIGURES, SLIDES_PUBLIC_FIGURES);
  const slidesPublicMarimo = path.join(SLIDES_DIR, 'public', 'marimo');
  if (mode === 'dev') {
    copyDir(path.join(ROOT, 'web', 'public', 'marimo'), slidesPublicMarimo);
  } else {
    fs.rmSync(slidesPublicMarimo, { recursive: true, force: true });
  }
  copyDir(path.join(ROOT, 'notebooks'), path.join(ROOT, 'web', 'public', 'notebooks'));

  const bibEntries = parseBibTeX(path.join(ROOT, 'references.bib'));
  const lecturesByLang = {
    de: readLecturesForLang('de'),
    en: readLecturesForLang('en'),
  };

  const allTargets = [];

  for (const lang of langsToRun) {
    const ui = SLIDE_UI[lang];
    const allLectures = lecturesByLang[lang];
    const otherLang = lang === 'en' ? 'de' : 'en';
    const otherById = new Map(
      lecturesByLang[otherLang]
        .filter((l) => l.data.hasSlides !== false && l.data.status === 'ready')
        .map((l) => [l.data.id, l.slug])
    );

    const webPublicSlidesDir =
      lang === 'en'
        ? path.join(ROOT, 'web', 'public', 'en', 'slides')
        : path.join(ROOT, 'web', 'public', 'slides');
    ensureDir(webPublicSlidesDir);

    if (allLectures.length === 0) {
      console.log(`[slidev:${lang}] No lecture Markdown files in lectures/${lang}/ yet.`);
      continue;
    }

    const generated = [];
    for (const lec of allLectures) {
      if (lec.data.hasSlides === false) continue;
      const extracted = extractSlides(lec.content);
      if (extracted.length === 0) continue;

      const { keyToNum, orderedKeys } = collectCitationsInOrder(lec.raw);
      const bibSlideCount = orderedKeys.length > 0 ? Math.ceil(orderedKeys.length / MAX_BIB_PER_SLIDE) : 0;
      const totalPages = extracted.length + 2 + bibSlideCount;
      const totalMinutes = extracted.reduce(
        (sum, s) => sum + (parseFloat(s.attrs.minutes || '0') || 0),
        0
      );
      const footerText = `${ui.courseTitle} · ${ui.lectureWord} ${lec.data.id}: ${lec.data.title}`;

      const coverFrontmatter = [
        '---',
        'theme: default',
        'colorSchema: dark',
        `title: "${ui.lectureWord} ${lec.data.id}: ${lec.data.title}"`,
        'aspectRatio: 16/9',
        'canvasWidth: 980',
        'layout: cover',
        'fonts:',
        '  sans: DM Sans',
        '  mono: JetBrains Mono',
        'drawings:',
        '  persist: false',
        'routerMode: hash',
        'twoslash: false',
        'transition: fade',
        'mdc: true',
        '---',
        '',
        `# ${ui.courseTitle}`,
        `## ${ui.lectureWord} ${lec.data.id}: ${lec.data.title}`,
        '',
        lec.data.subtitle ? `<p class="opacity-85 text-lg mt-2">${lec.data.subtitle}</p>` : '',
        `<p class="opacity-65 text-base mt-6">${ui.semester} · Dr. Jens Kohl</p>`,
      ]
        .filter((l) => l !== '')
        .join('\n');

      const otherSlug = otherById.get(lec.data.id);
      const counterpartSlideUrl = otherSlug
        ? otherLang === 'en'
          ? `${basePrefix}/en/slides/${otherSlug}/`
          : `${basePrefix}/slides/${otherSlug}/`
        : undefined;

      const lecMeta = {
        id: lec.data.id,
        title: lec.data.title,
        slug: lec.slug,
        counterpartSlideUrl,
      };
      const roadmap = buildRoadmapSlide(allLectures, lec.data.id, footerText, totalPages, lecMeta, lang, lecturesByLang[otherLang]);
      const bodySlides = extracted.map((s, idx) =>
        formatSlide(s, footerText, idx + 3, totalPages, keyToNum, bibEntries, lecMeta, lang)
      );
      const tailSlides =
        bibSlideCount > 0
          ? buildBibliographySlides(
              orderedKeys,
              bibEntries,
              footerText,
              extracted.length + 3,
              totalPages,
              lecMeta,
              lang
            )
          : [];

      const deckContent = joinSlidevSlides(coverFrontmatter, [roadmap, ...bodySlides, ...tailSlides]);
      const deckFile = lang === 'en' ? `en-${lec.slug}.slides.md` : `${lec.slug}.slides.md`;
      const deckPath = path.join(SLIDES_DIR, deckFile);
      fs.writeFileSync(deckPath, deckContent, 'utf8');
      generated.push({
        lang,
        lec,
        deckPath,
        relDeck: deckFile,
        deckContent,
        totalPages,
        totalMinutes,
        webPublicSlidesDir,
      });
    }

    console.log(
      `[slidev:${lang}] Generated ${generated.length} Slidev deck file(s) in slides/.`
    );

    const targets = filterArg
      ? generated.filter(
          (g) => g.lec.data.id === filterArg || g.lec.slug.startsWith(filterArg)
        )
      : generated.filter((g) => g.lec.data.status === 'ready');

    allTargets.push(...targets);
  }

  if (mode === 'md-only') {
    process.exit(0);
  }

  if (allTargets.length === 0) {
    console.warn(`[slidev] No matching ready lecture deck found (lang=${langArg}).`);
    process.exit(0);
  }

  const slidevBin = path.join(SLIDES_DIR, 'node_modules', '.bin', 'slidev');
  if (!fs.existsSync(slidevBin)) {
    console.error('[slidev] Slidev CLI not installed yet. Run: npm --prefix slides install');
    process.exit(1);
  }

  if (mode === 'dev') {
    const target = allTargets[0];
    console.log(
      `[slidev:${target.lang}] Live Presenter Mode for ${target.lec.slug} (${target.totalPages} slides, ${target.totalMinutes} min)...`
    );
    execFileSync(slidevBin, [target.relDeck, '--open'], {
      cwd: SLIDES_DIR,
      stdio: 'inherit',
    });
  } else if (mode === 'pdf') {
    ensureDir(SLIDES_PDF_OUT);
    for (const t of allTargets) {
      const pdfName = t.lang === 'en' ? `en-${t.lec.slug}.pdf` : `${t.lec.slug}.pdf`;
      const outPdf = path.join(SLIDES_PDF_OUT, pdfName);
      execFileSync(slidevBin, ['export', t.relDeck, '--output', outPdf], {
        cwd: SLIDES_DIR,
        stdio: 'inherit',
      });
    }
  } else {
    let builtCount = 0;
    let skippedCount = 0;
    for (const t of allTargets) {
      const outDir = path.join(t.webPublicSlidesDir, t.lec.slug);
      const slideBase =
        t.lang === 'en'
          ? `${basePrefix}/en/slides/${t.lec.slug}/`
          : `${basePrefix}/slides/${t.lec.slug}/`;
      const hashFile = path.join(outDir, '.deck-hash');
      const deckHash = computeDeckHash(t.deckContent, slideBase);

      if (
        incremental &&
        !forceRebuild &&
        fs.existsSync(path.join(outDir, 'index.html')) &&
        fs.existsSync(hashFile) &&
        fs.readFileSync(hashFile, 'utf8').trim() === deckHash
      ) {
        skippedCount++;
        console.log(`[slidev:${t.lang}] Cached (unchanged): ${t.lec.slug}`);
        continue;
      }

      console.log(
        `[slidev:${t.lang}] Building ${t.lec.slug} (${t.totalPages} slides, ${t.totalMinutes} min) -> ${outDir}`
      );
      fs.rmSync(outDir, { recursive: true, force: true });
      execFileSync(
        slidevBin,
        ['build', t.relDeck, '--base', slideBase, '--out', outDir],
        {
          cwd: SLIDES_DIR,
          stdio: 'inherit',
        }
      );
      pruneUnusedPublicAssets(outDir, t.deckContent);
      fs.writeFileSync(hashFile, deckHash + '\n', 'utf8');
      builtCount++;
    }
    console.log(`[slidev] Summary: ${builtCount} deck(s) built, ${skippedCount} cached.`);
  }
}
