#!/usr/bin/env node
// i18n-structure.mjs (written for the Romanian pilot, 1 Dec 2026): checks that every Romanian block and string keeps the structure of its English twin.
//
//   node tools/i18n-structure.mjs docs <html-file|js-table> ...   (paths relative to <docs-dir> or absolute)
//
// HTML (pairs of elements with the same data-i18n, lang="en" and lang="ro"):
//   * the same tag sequence inside (start tags, in order), the same attributes on every tag except
//     lang / aria-label / title / alt / placeholder (those are translated), the same <strong> count;
//   * the same data-value keys in the same order (reorder is reported as a warning only);
//   * the same TeX (every class="tex" element) once the words inside \text{...} are removed;
//   * the same <code> and <kbd> contents, href and data-chapter attributes;
//   * the same multiset of digit runs and the same number of &#8239;, outside TeX;
//   * Romanian: no cedilla letters (ş ţ Ş Ţ), no “ (U+201C) opening quote, „ and ” balanced.
// JS tables (export default { key: { en, ro } }): the same {placeholders}, no cedilla, no “, „/” balanced,
//   and the same digit runs.
// Exit code 1 when any error is found.

import { readFileSync } from 'node:fs';
import { resolve, isAbsolute } from 'node:path';
import { pathToFileURL } from 'node:url';

const [docs, ...files] = process.argv.slice(2);
if (!docs || !files.length) { console.error('usage: node tools/i18n-structure.mjs <docs-dir> <file> ...'); process.exit(2); }

const errors = [];
const warnings = [];
const err = (f, k, m) => errors.push(`${f} ${k}: ${m}`);
const warn = (f, k, m) => warnings.push(`${f} ${k}: ${m}`);

const TAG = /<\/?([A-Za-z][A-Za-z0-9-]*)((?:\s+[^\s"'<>\/=]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*)\s*\/?>/g;
const ATTR = /([^\s"'<>\/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
const VOID = new Set(['br', 'img', 'input', 'meta', 'link', 'hr', 'wbr', 'source']);
// data-de is Romanian-only (values.js adds "de" after a count that needs it), so it is not compared either.
const TRANSLATED_ATTRS = new Set(['lang', 'aria-label', 'title', 'alt', 'placeholder', 'data-de']);

function attrs(src) {
  const o = {};
  for (const m of src.matchAll(ATTR)) o[m[1].toLowerCase()] = m[2] ?? m[3] ?? m[4] ?? '';
  return o;
}

/** Every element with data-i18n: { key, lang, outer, inner, line }. */
function i18nElements(html) {
  const out = [];
  const tags = [...html.matchAll(TAG)];
  for (let i = 0; i < tags.length; i++) {
    const m = tags[i];
    if (m[0].startsWith('</')) continue;
    const a = attrs(m[2] || '');
    if (!('data-i18n' in a)) continue;
    const name = m[1].toLowerCase();
    let depth = 0, end = -1;
    for (let j = i; j < tags.length; j++) {
      const t = tags[j];
      if (t[1].toLowerCase() !== name) continue;
      if (t[0].startsWith('</')) { depth--; if (depth === 0) { end = j; break; } } else if (!VOID.has(name) && !t[0].endsWith('/>')) depth++;
    }
    if (end < 0) { errors.push(`unclosed <${name} data-i18n="${a['data-i18n']}">`); continue; }
    const start = m.index + m[0].length;
    out.push({
      key: a['data-i18n'], lang: (a.lang || 'en').toLowerCase(), name, attrs: a,
      inner: html.slice(start, tags[end].index), line: html.slice(0, m.index).split('\n').length,
    });
  }
  return out;
}

const texOf = (inner) => [...inner.matchAll(/<(span|div)\s+class="tex[^"]*"[^>]*>([\s\S]*?)<\/\1>/g)].map((m) => m[2]);
const stripText = (tex) => tex.replace(/\\text\{[^{}]*\}/g, '\\text{}').replace(/\s+/g, ' ').trim();
const contentsOf = (inner, tag) => [...inner.matchAll(new RegExp(`<${tag}\\b[^>]*>([\\s\\S]*?)</${tag}>`, 'g'))].map((m) => m[1]);
const sameList = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const sortNum = (a) => [...a].sort();

function proseText(inner) {
  // Text outside TeX elements, with tags removed (entity &#8239; kept as a marker).
  return inner.replace(/<(span|div)\s+class="tex[^"]*"[^>]*>[\s\S]*?<\/\1>/g, ' ').replace(/<[^>]+>/g, ' ');
}
const digits = (s) => sortNum((s.replace(/&#8239;/g, '').match(/\d+/g) || []));

function romanianText(f, k, text) {
  if (/[şţŞŢ]/.test(text)) err(f, k, `cedilla letter in Romanian: ${text.match(/.{0,20}[şţŞŢ].{0,20}/)[0]}`);
  if (/“/.test(text)) err(f, k, `English opening quote “ in Romanian: ${text.match(/.{0,20}“.{0,20}/)[0]}`);
  const open = (text.match(/„/g) || []).length, close = (text.match(/”/g) || []).length;
  if (open !== close) err(f, k, `„ (${open}) and ” (${close}) are not balanced`);
}

function checkHtml(file) {
  const html = readFileSync(file, 'utf8');
  const els = i18nElements(html);
  const byKey = new Map();
  for (const e of els) { if (!byKey.has(e.key)) byKey.set(e.key, {}); byKey.get(e.key)[e.lang] = e; }
  let pairs = 0;
  for (const [k, { en, ro }] of byKey) {
    if (!en) { warn(file, k, 'no English block'); continue; }
    if (!ro) { err(file, k, 'no Romanian block'); continue; }
    pairs++;
    if (en.name !== ro.name) err(file, k, `tag <${en.name}> vs <${ro.name}>`);
    const own = (a) => JSON.stringify(Object.fromEntries(Object.entries(a).filter(([n]) => !TRANSLATED_ATTRS.has(n)).sort()));
    if (own(en.attrs) !== own(ro.attrs)) err(file, k, `attributes differ: ${own(en.attrs)} vs ${own(ro.attrs)}`);
    const seq = (inner) => [...inner.matchAll(TAG)].map((m) => {
      const a = attrs(m[2] || '');
      const kept = Object.entries(a).filter(([n]) => !TRANSLATED_ATTRS.has(n)).sort().map(([n, v]) => `${n}=${v}`).join(' ');
      return (m[0].startsWith('</') ? '/' : '') + m[1].toLowerCase() + (kept ? ` ${kept}` : '');
    });
    const se = seq(en.inner), sr = seq(ro.inner);
    if (!sameList(se, sr)) {
      // A reordered data-value span changes the sequence; report it apart from real structure changes.
      if (sameList(sortNum(se), sortNum(sr))) warn(file, k, 'same tags, different order (reordered spans?)');
      else {
        let i = 0; while (i < se.length && se[i] === sr[i]) i++;
        err(file, k, `tag sequence differs at #${i}: en <${se[i]}> vs ro <${sr[i]}>`);
      }
    }
    const strong = (s) => (s.match(/<strong\b/g) || []).length;
    if (strong(en.inner) !== strong(ro.inner)) err(file, k, `<strong> ${strong(en.inner)} vs ${strong(ro.inner)}`);
    const dv = (s) => [...s.matchAll(/data-value="([^"]*)"/g)].map((m) => m[1]);
    if (!sameList(sortNum(dv(en.inner)), sortNum(dv(ro.inner)))) err(file, k, `data-value keys differ: ${dv(en.inner)} vs ${dv(ro.inner)}`);
    else if (!sameList(dv(en.inner), dv(ro.inner))) warn(file, k, `data-value order differs: ${dv(ro.inner)}`);
    const te = texOf(en.inner).map(stripText), trr = texOf(ro.inner).map(stripText);
    if (!sameList(te, trr)) err(file, k, `TeX differs: ${JSON.stringify(te.filter((x, i) => x !== trr[i]))} vs ${JSON.stringify(trr.filter((x, i) => x !== te[i]))}`);
    for (const tag of ['code', 'kbd']) {
      if (!sameList(contentsOf(en.inner, tag), contentsOf(ro.inner, tag))) err(file, k, `<${tag}> contents differ`);
    }
    const hrefs = (s) => [...s.matchAll(/\b(href|data-chapter)="([^"]*)"/g)].map((m) => `${m[1]}=${m[2]}`);
    if (!sameList(hrefs(en.inner), hrefs(ro.inner))) err(file, k, `links differ: ${hrefs(en.inner)} vs ${hrefs(ro.inner)}`);
    const pe = proseText(en.inner), pr = proseText(ro.inner);
    if (!sameList(digits(pe), digits(pr))) err(file, k, `digit runs differ: [${digits(pe)}] vs [${digits(pr)}]`);
    const nn = (s) => (s.match(/&#8239;/g) || []).length;
    if (nn(en.inner) !== nn(ro.inner)) err(file, k, `&#8239; ${nn(en.inner)} vs ${nn(ro.inner)}`);
    const tokens = (s) => sortNum(s.match(/␣\S+/g) || []);
    if (!sameList(tokens(pe), tokens(pr))) warn(file, k, `token pieces differ: [${tokens(pe)}] vs [${tokens(pr)}]`);
    romanianText(file, k, ro.inner + ' ' + Object.values(ro.attrs).join(' '));
    for (const m of ro.inner.matchAll(/(?:aria-label|title|alt)="([^"]*)"/g)) {
      if (en.inner.includes(`"${m[1]}"`) && /[a-z]{4}/i.test(m[1])) warn(file, k, `attribute text not translated: "${m[1]}"`);
    }
  }
  return pairs;
}

async function checkTable(file) {
  const mod = await import(pathToFileURL(file).href);
  const table = mod.default;
  let n = 0;
  for (const [k, e] of Object.entries(table)) {
    if (typeof e.ro !== 'string' || !e.ro) { err(file, k, 'no ro'); continue; }
    n++;
    const ph = (s) => sortNum([...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]));
    if (!sameList([...new Set(ph(e.en))].sort(), [...new Set(ph(e.ro))].sort())) err(file, k, `placeholders ${ph(e.en)} vs ${ph(e.ro)}`);
    const strip = (s) => s.replace(/\{\w+\}/g, '');
    if (!sameList(digits(strip(e.en)), digits(strip(e.ro)))) warn(file, k, `digit runs differ: [${digits(strip(e.en))}] vs [${digits(strip(e.ro))}]`);
    romanianText(file, k, e.ro);
  }
  return n;
}

for (const f of files) {
  const path = isAbsolute(f) ? f : resolve(docs, f);
  if (path.endsWith('.html')) console.log(`${f}: ${checkHtml(path)} pairs`);
  else console.log(`${f}: ${await checkTable(path)} strings with ro`);
}
for (const w of warnings) console.log(`warning ${w}`);
for (const e of errors) console.log(`ERROR ${e}`);
console.log(`${errors.length} errors, ${warnings.length} warnings`);
process.exit(errors.length ? 1 : 0);
