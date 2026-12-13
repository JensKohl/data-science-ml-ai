import fs from 'node:fs';
import path from 'node:path';
import { visit } from 'unist-util-visit';
import {
  collectCitationsInOrder,
  formatEntryIEEE,
  parseBibTeX,
  replaceCitationsWithIEEE,
  resolveRootPath,
} from '../../../scripts/lib/bibtex-ieee.mjs';
import { COURSE } from '../course.config.ts';

/**
 * Single-Source Remark plugin for the Astro Webbook.
 *
 * Directives & syntax supported in lectures/de/*.md:
 *   :::slides-and-book     -> Seamless book flow (no box chrome; strips <!-- notes -->)
 *   :::slides-only         -> Hidden from Webbook (Slidev only)
 *   :::vertiefung          -> Collapsible optional deep-dive box (Webbook only)
 *   :::marimo              -> Embedded WASM + Marimo Playground + .py download
 *   <!-- include: path --> -> Shared Mermaid (.mmd) or SVG/PNG figure from assets/
 *   [@key] / [@k1; @k2]    -> Auto-numbered IEEE citations [1], [2] linked to #ref-key
 *   <!-- bibliography -->  -> Auto-generated numbered IEEE reference list from references.bib
 */
export function remarkLectureDirectives() {
  return (tree, file) => {
    const repoRoot = resolveRootPath(file?.dirname || process.cwd());
    const bibEntries = parseBibTeX(path.join(repoRoot, 'references.bib'));
    const rawDoc = String(file?.value || '');
    const { keyToNum, orderedKeys } = collectCitationsInOrder(rawDoc);
    const basePrefix = (process.env.BASE_PATH || '').replace(/\/$/, '');
    const withBase = (p) => (basePrefix && p.startsWith('/') && !p.startsWith('//') && !p.startsWith(`${basePrefix}/`) ? `${basePrefix}${p}` : p);

    // 1. Expand <!-- include: assets/... --> HTML comments & <!-- bibliography -->
    visit(tree, 'html', (node, index, parent) => {
      if (!parent || typeof index !== 'number') return;
      const val = node.value.trim();

      const incMatch = val.match(/^<!--\s*include:\s*([^\s]+)\s*-->$/);
      if (incMatch) {
        const relPath = incMatch[1];
        const absPath = path.join(repoRoot, relPath);
        if (relPath.endsWith('.mmd') && fs.existsSync(absPath)) {
          const mmd = fs.readFileSync(absPath, 'utf8').trim();
          parent.children[index] = {
            type: 'html',
            value: `<div class="diagram-card"><div class="mermaid">${escapeHtml(mmd)}</div></div>`,
          };
        } else if (/\.(svg|png|jpg|jpeg|webp)$/i.test(relPath)) {
          const webSrc = withBase(relPath.replace(/^assets\//, '/'));
          parent.children[index] = {
            type: 'html',
            value: `<figure class="diagram-card"><img src="${escapeHtml(webSrc)}" alt="Diagramm" loading="lazy" /></figure>`,
          };
        }
        return;
      }

      if (/^<!--\s*bibliography\s*-->$/.test(val)) {
        if (orderedKeys.length === 0) {
          parent.children[index] = { type: 'html', value: '' };
          return;
        }
        const itemsHtml = orderedKeys
          .map((key, idx) => {
            const entry = bibEntries.get(key);
            const num = idx + 1;
            const formatted = entry
              ? markdownInlineToHtml(formatEntryIEEE(entry))
              : `<code>[${escapeHtml(key)} — Eintrag fehlt in references.bib]</code>`;
            return `<li id="ref-${escapeHtml(key)}" class="ieee-ref-item"><span class="ieee-ref-num">[${num}]</span><span>${formatted}</span></li>`;
          })
          .join('\n');
        parent.children[index] = {
          type: 'html',
          value: `<ol class="ieee-bibliography">${itemsHtml}</ol>`,
        };
      }
    });

    // 2. Transform ```mermaid fenced code blocks into theme-aware containers
    visit(tree, 'code', (node, index, parent) => {
      if (node.lang === 'mermaid' && parent && typeof index === 'number') {
        parent.children[index] = {
          type: 'html',
          value: `<div class="diagram-card"><div class="mermaid">${escapeHtml(node.value)}</div></div>`,
        };
      }
    });

    // 3. Transform container directives (:::) and restore accidental textDirectives (e.g. "7:30")
    visit(tree, (node, index, parent) => {
      if ((node.type === 'textDirective' || node.type === 'leafDirective') && parent && typeof index === 'number') {
        parent.children[index] = {
          type: 'text',
          value: `:${node.name}`,
        };
        return index + 1;
      }
      if (node.type !== 'containerDirective' || !parent || typeof index !== 'number') {
        return;
      }

      const name = node.name;
      const attrs = node.attributes || {};

      // Hidden from Webbook (Slidev only)
      if (name === 'slides-only' || name === 'slide-only') {
        parent.children.splice(index, 1);
        return index;
      }

      // Seamless book + slides content (strips <!-- notes --> and anything after it inside the block)
      if (name === 'slides-and-book' || name === 'slide') {
        const cleanedChildren = stripSpeakerNotes(node.children);
        parent.children.splice(index, 1, ...cleanedChildren);
        return index;
      }

      // Collapsible optional deep-dive section (Webbook only)
      if (name === 'vertiefung') {
        const title = attrs.title || 'Mathematische & technische Vertiefung';
        const openAttr = attrs.open === 'true' ? ' open' : '';
        const opening = {
          type: 'html',
          value: `<details class="vertiefung-box"${openAttr}><summary class="vertiefung-summary"><span class="vertiefung-badge">Vertiefung (optional)</span><span class="vertiefung-title">${escapeHtml(title)}</span><span class="vertiefung-chevron" aria-hidden="true">▸</span></summary><div class="vertiefung-body">`,
        };
        const closing = { type: 'html', value: `</div></details>` };
        parent.children.splice(index, 1, opening, ...node.children, closing);
        return index + node.children.length + 2;
      }

      // Interactive Marimo notebook inline embed + .py download + Vollbild
      if (name === 'marimo') {
        const title = attrs.title || 'Interaktives Marimo-Notebook';
        const sourcePy = attrs.source || '';
        const cleanPy = sourcePy.replace(/^\//, '');
        const baseName = cleanPy ? path.basename(cleanPy, '.py') : '';
        const autoLocalHtml = baseName
          ? path.join(repoRoot, 'web', 'public', 'marimo', baseName, 'index.html')
          : '';
        const src = withBase(
          attrs.src ||
          (autoLocalHtml && fs.existsSync(autoLocalHtml) ? `/marimo/${baseName}/index.html` : '')
        );
        const sourcePyHref = sourcePy ? withBase(sourcePy) : '';
        const height = attrs.height || '580';
        const description =
          attrs.description ||
          'Interaktives Python-Experiment direkt im Webbook (inkl. vollständigem Marimo-Quellcode).';

        const actions = [
          src
            ? `<a href="${escapeHtml(src)}" target="_blank" rel="noopener noreferrer" class="marimo-link marimo-link-primary">Vollbild öffnen ↗</a>`
            : '',
          sourcePyHref
            ? `<a href="${escapeHtml(sourcePyHref)}" class="marimo-link" download>Marimo-Datei (.py)</a>`
            : '',
        ]
          .filter(Boolean)
          .join('');

        const bodyHtml = src
          ? `<iframe src="${escapeHtml(src)}" title="${escapeHtml(title)}" loading="lazy" style="height:${escapeHtml(height)}px" class="marimo-iframe"></iframe>`
          : `<div class="marimo-placeholder"><p><strong>Lokale Ausführung:</strong> Starten Sie dieses Notebook lokal ohne Installation mit <code>uvx marimo edit ${escapeHtml(cleanPy)}</code> (oder erzeugen Sie den WASM-Export via <code>npm run notebooks:wasm</code>).</p></div>`;

        parent.children[index] = {
          type: 'html',
          value: `<div class="marimo-card"><div class="marimo-header"><div><span class="marimo-badge">Marimo · Interaktiv</span><strong class="marimo-title">${escapeHtml(title)}</strong><p class="marimo-desc">${escapeHtml(description)}</p></div><div class="marimo-actions">${actions}</div></div>${bodyHtml}</div>`,
        };
        return index + 1;
      }
    });

    // 4. Replace [@key] IEEE citations in text nodes AND raw HTML blocks across the book
    if (keyToNum.size > 0) {
      visit(tree, 'text', (node, index, parent) => {
        if (!parent || typeof index !== 'number') return;
        if (!/\[@[a-zA-Z0-9_:-]+/.test(node.value)) return;
        const replaced = replaceCitationsWithIEEE(escapeHtml(node.value), keyToNum, {
          htmlLinks: true,
          bibEntries,
        });
        parent.children[index] = {
          type: 'html',
          value: replaced,
        };
      });
      visit(tree, 'html', (node) => {
        if (typeof node.value !== 'string') return;
        if (!/\[@[a-zA-Z0-9_:-]+/.test(node.value)) return;
        node.value = replaceCitationsWithIEEE(node.value, keyToNum, {
          htmlLinks: true,
          bibEntries,
        });
      });
    }

    // 5. Prefix BASE_PATH on root-relative image/link/HTML paths for GitHub Pages subpath hosting
    if (basePrefix) {
      visit(tree, 'image', (node) => {
        if (typeof node.url === 'string') node.url = withBase(node.url);
      });
      visit(tree, 'link', (node) => {
        if (typeof node.url === 'string') node.url = withBase(node.url);
      });
      visit(tree, 'html', (node) => {
        if (typeof node.value === 'string') {
          node.value = node.value.replace(
            /(src|href)="(\/(?:figures|diagrams|marimo|notebooks|slides|anhang-)[^"]*)"/g,
            (_, attr, url) => `${attr}="${withBase(url)}"`
          );
        }
      });
    }
  };
}

function stripSpeakerNotes(children) {
  const out = [];
  for (const child of children) {
    if (child.type === 'html' && /<!--\s*notes\s*-->/i.test(child.value)) {
      break;
    }
    out.push(child);
  }
  return out;
}

function markdownInlineToHtml(str) {
  return str
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\*([^*]+)\*/g, '<em>$1</em>');
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
