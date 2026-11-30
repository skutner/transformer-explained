#!/usr/bin/env node
// i18n-parity.mjs: lists English units that have no Romanian counterpart.
//
//   node tools/i18n-parity.mjs [--docs <dir>] [--include-dev] [--json] [--strict]
//
// HTML pages (docs/**/*.html, docs/dev/ skipped unless --include-dev):
//   every start tag with data-i18n and lang="en" needs a tag in the same file with
//   the same data-i18n and lang="ro". The same key on two English elements anywhere
//   on the site is a duplicate-key error.
// String tables (docs/assets/js/i18n/*.js, default export { key: { en, ro } }):
//   every entry needs a non-empty `ro` (and a non-empty `en`).
//
// Exit code: 1 on duplicate keys or unreadable tables always; 1 also on any missing
// Romanian unit with --strict; otherwise 0.
//
// HTML parsing limits (no dependencies, so this is a tokenizer, not a parser):
//   * Only start tags are examined; element nesting is not tracked. A key counts as
//     translated if ANY tag in the same file has the same key with lang="ro".
//   * <script>, <style> and <!-- comments --> are blanked out first, so tags inside
//     them are ignored. Tags written inside <textarea>/<pre> text or inside CDATA are
//     not recognised as special and would be read as tags.
//   * Attributes may come in any order, with "double", 'single' or unquoted values.
//     A literal ">" inside an unquoted value is not supported (quoted ones are).
//   * Entities in keys are not decoded. lang matches "en"/"ro" case-insensitively,
//     with an optional region suffix (en-US, ro-RO).
//   * Elements with data-i18n but no lang, and ro elements without an English twin in
//     the same file, are reported as warnings and never fail the run.
//   * A key used by both a JS table and an English HTML element is a duplicate too.

import { readdirSync, readFileSync, existsSync, statSync } from 'node:fs';
import { join, relative, resolve, dirname, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const DEFAULT_DOCS = resolve(here, '..', 'docs');

// ---------------------------------------------------------------- HTML scanning

const START_TAG =
  /<([A-Za-z][A-Za-z0-9:-]*)((?:\s+[^\s"'<>\/=]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*)\s*\/?>/g;
const ATTR = /([^\s"'<>\/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;

// Replace comments and script/style bodies with spaces, keeping newlines for line numbers.
function blankOut(html) {
  const blank = (m) => m.replace(/[^\n]/g, ' ');
  return html
    .replace(/<!--[\s\S]*?(?:-->|$)/g, blank)
    .replace(
      /(<(script|style)\b[^>]*>)([\s\S]*?)(<\/\2\s*>)/gi,
      (m, open, _tag, body, close) => open + blank(body) + close,
    );
}

function parseAttrs(src) {
  const attrs = {};
  for (const m of src.matchAll(ATTR)) {
    const name = m[1].toLowerCase();
    if (!(name in attrs)) attrs[name] = m[2] ?? m[3] ?? m[4] ?? '';
  }
  return attrs;
}

const langOf = (value) => {
  const v = (value ?? '').trim().toLowerCase();
  if (v === 'en' || v.startsWith('en-')) return 'en';
  if (v === 'ro' || v.startsWith('ro-')) return 'ro';
  return v || null;
};

export function scanHtml(html) {
  const text = blankOut(html);
  const items = [];
  for (const m of text.matchAll(START_TAG)) {
    if (!/data-i18n/i.test(m[2])) continue;
    const attrs = parseAttrs(m[2]);
    if (!('data-i18n' in attrs)) continue;
    const line = text.slice(0, m.index).split('\n').length;
    items.push({ key: attrs['data-i18n'].trim(), lang: langOf(attrs.lang), tag: m[1].toLowerCase(), line });
  }
  return items;
}

function walk(dir, skip) {
  const out = [];
  for (const name of readdirSync(dir).sort()) {
    const full = join(dir, name);
    if (skip(full)) continue;
    const st = statSync(full);
    if (st.isDirectory()) out.push(...walk(full, skip));
    else if (name.endsWith('.html')) out.push(full);
  }
  return out;
}

// ---------------------------------------------------------------- main analysis

export async function analyze({ docs = DEFAULT_DOCS, includeDev = false } = {}) {
  docs = resolve(docs);
  const rel = (f) => relative(docs, f).split(sep).join('/');
  const devDir = join(docs, 'dev');
  const files = existsSync(docs) ? walk(docs, (f) => !includeDev && f === devDir) : [];

  const missing = [];    // { file, line, key, kind: 'html'|'js', detail }
  const duplicates = []; // { key, lang, where: [{file, line}] }
  const warnings = [];   // { file, line, key, message }
  const errors = [];     // { file, message }
  const enSeen = new Map(); // key -> [{file,line}] across the site (English elements)
  const roSeen = new Map();

  for (const f of files) {
    const items = scanHtml(readFileSync(f, 'utf8'));
    const file = rel(f);
    const roKeys = new Set(items.filter((i) => i.lang === 'ro').map((i) => i.key));
    const enKeys = new Set(items.filter((i) => i.lang === 'en').map((i) => i.key));
    for (const i of items) {
      if (!i.key) {
        warnings.push({ file, line: i.line, key: '', message: 'empty data-i18n value' });
        continue;
      }
      if (i.lang === 'en') {
        if (!roKeys.has(i.key)) {
          missing.push({ file, line: i.line, key: i.key, kind: 'html', detail: 'no lang="ro" element with this key in the same file' });
        }
        if (!enSeen.has(i.key)) enSeen.set(i.key, []);
        enSeen.get(i.key).push({ file, line: i.line });
      } else if (i.lang === 'ro') {
        if (!enKeys.has(i.key)) {
          warnings.push({ file, line: i.line, key: i.key, message: 'lang="ro" element without English twin in this file' });
        }
        if (!roSeen.has(i.key)) roSeen.set(i.key, []);
        roSeen.get(i.key).push({ file, line: i.line });
      } else {
        warnings.push({ file, line: i.line, key: i.key, message: `data-i18n element without lang="en"/"ro" (lang=${JSON.stringify(i.lang)})` });
      }
    }
  }
  for (const [lang, seen] of [['en', enSeen], ['ro', roSeen]]) {
    for (const [key, where] of seen) if (where.length > 1) duplicates.push({ key, lang, where });
  }

  // JS string tables
  const tableDir = join(docs, 'assets', 'js', 'i18n');
  const tableFiles = existsSync(tableDir) ? readdirSync(tableDir).filter((n) => n.endsWith('.js')).sort() : [];
  const jsKeys = new Map(); // key -> [{file}]
  const empty = (v) => typeof v !== 'string' || v.trim() === '';
  for (const n of tableFiles) {
    const file = `assets/js/i18n/${n}`;
    let table;
    try {
      table = (await import(pathToFileURL(join(tableDir, n)).href)).default;
    } catch (e) {
      errors.push({ file, message: `cannot import: ${e.message}` });
      continue;
    }
    if (!table || typeof table !== 'object') {
      errors.push({ file, message: 'default export is not an object' });
      continue;
    }
    for (const [key, entry] of Object.entries(table)) {
      const ok = entry && typeof entry === 'object';
      if (!ok || empty(entry.ro)) {
        missing.push({ file, line: null, key, kind: 'js', detail: 'ro is missing or empty' });
      }
      if (!ok || empty(entry.en)) {
        errors.push({ file, message: `key ${JSON.stringify(key)}: en is missing or empty` });
      }
      if (!jsKeys.has(key)) jsKeys.set(key, []);
      jsKeys.get(key).push({ file, line: null });
    }
  }
  for (const [key, list] of jsKeys) {
    if (list.length > 1) duplicates.push({ key, lang: 'js', where: list });
    if (enSeen.has(key)) duplicates.push({ key, lang: 'js+html', where: [...list, ...enSeen.get(key)] });
  }

  return {
    docs,
    files: files.map(rel),
    tables: tableFiles.map((n) => `assets/js/i18n/${n}`),
    missing, duplicates, warnings, errors,
    totals: {
      missing: missing.length, duplicates: duplicates.length,
      warnings: warnings.length, errors: errors.length,
    },
  };
}

// ---------------------------------------------------------------- CLI

function formatText(r) {
  const lines = [];
  const byFile = new Map();
  for (const m of r.missing) {
    if (!byFile.has(m.file)) byFile.set(m.file, []);
    byFile.get(m.file).push(m);
  }
  for (const [file, list] of byFile) {
    lines.push(`${file}: ${list.length} missing`);
    for (const m of list) lines.push(`  ${m.line ? `line ${m.line}: ` : ''}${m.key}  (${m.detail})`);
  }
  if (r.duplicates.length) {
    lines.push('duplicate keys (errors):');
    for (const d of r.duplicates) {
      lines.push(`  ${d.key} [${d.lang}] at ${d.where.map((w) => (w.line ? `${w.file}:${w.line}` : w.file)).join(', ')}`);
    }
  }
  for (const e of r.errors) lines.push(`error: ${e.file}: ${e.message}`);
  for (const w of r.warnings) lines.push(`warning: ${w.file}:${w.line}: ${w.key ? `${w.key}: ` : ''}${w.message}`);
  lines.push(
    `scanned ${r.files.length} html file(s), ${r.tables.length} string table(s): ` +
    `${r.totals.missing} missing Romanian, ${r.totals.duplicates} duplicate key(s), ` +
    `${r.totals.errors} error(s), ${r.totals.warnings} warning(s)`,
  );
  return lines.join('\n');
}

async function main(argv) {
  const opt = { docs: DEFAULT_DOCS, includeDev: false, json: false, strict: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--include-dev') opt.includeDev = true;
    else if (a === '--json') opt.json = true;
    else if (a === '--strict') opt.strict = true;
    else if (a === '--docs') opt.docs = resolve(argv[++i] ?? '');
    else {
      console.error(`unknown argument: ${a}`);
      return 2;
    }
  }
  const r = await analyze(opt);
  console.log(opt.json ? JSON.stringify(r, null, 2) : formatText(r));
  if (r.totals.duplicates || r.totals.errors) return 1;
  if (opt.strict && r.totals.missing) return 1;
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  process.exitCode = await main(process.argv.slice(2));
}
