#!/usr/bin/env node
/**
 * Builds Marimo Python notebooks in notebooks/marimo/*.py into browser-runnable
 * WebAssembly bundles under web/public/notebooks/marimo/ (requires `uv`).
 * Always copies raw .py and .ipynb files so readers can download them directly.
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

const ROOT = path.resolve(import.meta.dirname, '..');
const MARIMO_DIR = path.join(ROOT, 'notebooks', 'marimo');
const OUT_DIR = path.join(ROOT, 'web', 'public', 'notebooks', 'marimo');

fs.mkdirSync(OUT_DIR, { recursive: true });
if (!fs.existsSync(MARIMO_DIR)) {
  console.log('[notebooks] No notebooks/marimo directory found.');
  process.exit(0);
}

const files = fs.readdirSync(MARIMO_DIR).filter((f) => f.endsWith('.py')).sort();
for (const file of files) {
  const src = path.join(MARIMO_DIR, file);
  const base = file.replace(/\.py$/, '');
  fs.copyFileSync(src, path.join(OUT_DIR, file));

  const targetDir = path.join(OUT_DIR, base);
  try {
    console.log(`[notebooks] Exporting ${file} to WASM -> ${targetDir}`);
    execFileSync(
      'uvx',
      ['marimo', 'export', 'html-wasm', src, '-o', targetDir, '--mode', 'run'],
      { stdio: 'inherit' }
    );
  } catch {
    console.warn(
      `[notebooks] Could not export WASM for ${file}. Raw .py copied (Playground link works directly on GitHub).`
    );
  }
}
