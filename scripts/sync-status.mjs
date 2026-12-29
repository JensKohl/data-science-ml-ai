#!/usr/bin/env node
/**
 * Bidirectional DE <-> EN Translation Sync Tracker (`scripts/sync-status.mjs`)
 *
 * Uses `research/translation-sync.json` + git history to detect drift between
 * `lectures/de/*.md` and `lectures/en/*.md` and print exact diffs for AI-assisted syncing.
 *
 * Usage:
 *   node scripts/sync-status.mjs                              Show sync dashboard for all chapters
 *   node scripts/sync-status.mjs --diff 06                    Show git diff since last sync for chapter 06
 *   node scripts/sync-status.mjs --mark-synced 06             Record current DE & EN commits as synced
 *   node scripts/sync-status.mjs --mark-synced --lang-only de 06  Advance only DE commit (e.g. DE-only typo)
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

const ROOT = path.resolve(import.meta.dirname, '..');
const SYNC_PATH = path.join(ROOT, 'research', 'translation-sync.json');

if (!fs.existsSync(SYNC_PATH)) {
  console.error('[i18n] Missing research/translation-sync.json');
  process.exit(1);
}

const syncData = JSON.parse(fs.readFileSync(SYNC_PATH, 'utf8'));
const args = process.argv.slice(2);

function git(gitArgs) {
  try {
    return execFileSync('git', gitArgs, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return '';
  }
}

function getLatestCommit(relFile) {
  return git(['log', '-n', '1', '--format=%H', '--', relFile]) || null;
}

function hasWorkingTreeChanges(relFile) {
  return git(['status', '--porcelain', '--', relFile]).length > 0;
}

function getDiffStats(baseCommit, relFile) {
  if (!baseCommit) return null;
  const out = git(['diff', '--numstat', baseCommit, '--', relFile]);
  if (!out) return { added: 0, deleted: 0 };
  const [addStr, delStr] = out.split(/\s+/);
  return {
    added: parseInt(addStr, 10) || 0,
    deleted: parseInt(delStr, 10) || 0,
  };
}

function getDiffPatch(baseCommit, relFile) {
  if (!baseCommit) return '';
  return git(['diff', baseCommit, '--', relFile]);
}

function resolveChapterId(query) {
  if (!query) return null;
  if (syncData.chapters[query]) return query;
  const upper = query.toUpperCase();
  if (syncData.chapters[upper]) return upper;
  for (const [id, meta] of Object.entries(syncData.chapters)) {
    if (meta.deSlug.startsWith(query) || meta.enSlug.startsWith(query)) return id;
  }
  return null;
}

// Mode 1: --mark-synced
if (args.includes('--mark-synced')) {
  const langOnlyIdx = args.indexOf('--lang-only');
  const langOnly = langOnlyIdx !== -1 ? args[langOnlyIdx + 1]?.toLowerCase() : null;
  if (langOnly && !['de', 'en'].includes(langOnly)) {
    console.error('[i18n] --lang-only expects "de" or "en".');
    process.exit(1);
  }
  const targetArg = args.find(
    (a, idx) =>
      !a.startsWith('--') && (langOnlyIdx === -1 || idx !== langOnlyIdx + 1)
  );
  if (!targetArg) {
    console.error('[i18n] Provide a chapter ID (e.g. 01, E1, A) or "all".');
    process.exit(1);
  }

  const ids =
    targetArg === 'all'
      ? Object.keys(syncData.chapters)
      : [resolveChapterId(targetArg)].filter(Boolean);

  if (ids.length === 0) {
    console.error(`[i18n] Unknown chapter "${targetArg}".`);
    process.exit(1);
  }

  let updated = 0;
  for (const id of ids) {
    const ch = syncData.chapters[id];
    const deRel = `lectures/de/${ch.deSlug}.md`;
    const enRel = `lectures/en/${ch.enSlug}.md`;
    const deExists = fs.existsSync(path.join(ROOT, deRel));
    const enExists = fs.existsSync(path.join(ROOT, enRel));

    if (!enExists && targetArg === 'all') continue;
    if (!deExists) {
      console.warn(`[i18n] Skipping ${id}: ${deRel} missing.`);
      continue;
    }
    if (!enExists && langOnly !== 'de') {
      console.error(`[i18n] Cannot mark ${id} synced: ${enRel} does not exist yet.`);
      process.exit(1);
    }

    if (!langOnly || langOnly === 'de') {
      ch.deCommit = getLatestCommit(deRel) || ch.deCommit || 'uncommitted';
    }
    if (!langOnly || langOnly === 'en') {
      ch.enCommit = getLatestCommit(enRel) || ch.enCommit || 'uncommitted';
    }
    if (enExists) {
      ch.status = 'synced';
    }
    ch.lastSyncedAt = new Date().toISOString().slice(0, 10);
    updated++;
    console.log(
      `[i18n] Marked ${id} (${ch.enSlug}) synced${langOnly ? ` [${langOnly}-only]` : ''}: DE=${(ch.deCommit || '-').slice(0, 7)}, EN=${(ch.enCommit || '-').slice(0, 7)}`
    );
  }

  fs.writeFileSync(SYNC_PATH, JSON.stringify(syncData, null, 2) + '\n', 'utf8');
  console.log(`[i18n] Updated ${updated} chapter(s) in research/translation-sync.json.`);
  process.exit(0);
}

// Mode 2: --diff <id>
const diffIdx = args.indexOf('--diff');
if (diffIdx !== -1) {
  const id = resolveChapterId(args[diffIdx + 1]);
  if (!id) {
    console.error('[i18n] Usage: node scripts/sync-status.mjs --diff <chapterId>');
    process.exit(1);
  }
  const ch = syncData.chapters[id];
  const deRel = `lectures/de/${ch.deSlug}.md`;
  const enRel = `lectures/en/${ch.enSlug}.md`;

  const dePatch = ch.deCommit && ch.deCommit !== 'uncommitted' ? getDiffPatch(ch.deCommit, deRel) : '';
  const enPatch = ch.enCommit && ch.enCommit !== 'uncommitted' ? getDiffPatch(ch.enCommit, enRel) : '';

  if (!dePatch && !enPatch) {
    console.log(`[i18n] No git diff since last sync for chapter ${id}.`);
    process.exit(0);
  }
  if (dePatch) {
    console.log(`\n=== DE changes since ${ch.deCommit.slice(0, 7)} (${deRel}) ===\n`);
    console.log(dePatch);
  }
  if (enPatch) {
    console.log(`\n=== EN changes since ${ch.enCommit.slice(0, 7)} (${enRel}) ===\n`);
    console.log(enPatch);
  }
  process.exit(0);
}

// Mode 3: Dashboard status
console.log(
  `\n=== Translation Sync Status (primary=${syncData.primaryLanguage.toUpperCase()}) ===\n`
);
let pendingCount = 0;
let syncedCount = 0;
let driftedCount = 0;

const CANONICAL_ORDER = [
  '01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12', '13',
  '★', 'A', 'B', 'C', 'D', 'E1', 'E2', 'F',
];

const orderedIds = [
  ...CANONICAL_ORDER.filter((id) => syncData.chapters[id]),
  ...Object.keys(syncData.chapters).filter((id) => !CANONICAL_ORDER.includes(id)),
];

for (const id of orderedIds) {
  const ch = syncData.chapters[id];
  const deRel = `lectures/de/${ch.deSlug}.md`;
  const enRel = `lectures/en/${ch.enSlug}.md`;
  const enExists = fs.existsSync(path.join(ROOT, enRel));

  let state = '';
  if (!enExists) {
    pendingCount++;
    state = 'pending (not translated yet)';
  } else if (!ch.deCommit || !ch.enCommit || ch.deCommit === 'uncommitted' || ch.enCommit === 'uncommitted') {
    driftedCount++;
    state = 'translated (uncommitted / run i18n:mark-synced after commit)';
  } else {
    const deStat = getDiffStats(ch.deCommit, deRel);
    const enStat = getDiffStats(ch.enCommit, enRel);
    const deChanged = (deStat && (deStat.added > 0 || deStat.deleted > 0)) || hasWorkingTreeChanges(deRel);
    const enChanged = (enStat && (enStat.added > 0 || enStat.deleted > 0)) || hasWorkingTreeChanges(enRel);

    if (!deChanged && !enChanged) {
      syncedCount++;
      state = `in-sync (${ch.lastSyncedAt || 'synced'})`;
    } else if (deChanged && enChanged) {
      driftedCount++;
      state = `BOTH changed (DE +${deStat?.added ?? 0}/-${deStat?.deleted ?? 0}, EN +${enStat?.added ?? 0}/-${enStat?.deleted ?? 0}) -> inspect --diff ${id}`;
    } else if (deChanged) {
      driftedCount++;
      state = `DE changed (+${deStat?.added ?? 0}/-${deStat?.deleted ?? 0}) -> sync to EN (--diff ${id})`;
    } else {
      driftedCount++;
      state = `EN changed (+${enStat?.added ?? 0}/-${enStat?.deleted ?? 0}) -> check DE (--diff ${id})`;
    }
  }

  console.log(`  ${id.padEnd(3)} | ${ch.enSlug.padEnd(38)} | ${state}`);
}

console.log(
  `\nSummary: ${syncedCount} in-sync, ${driftedCount} need attention, ${pendingCount} pending.\n`
);
