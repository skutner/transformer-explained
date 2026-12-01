#!/usr/bin/env node
// Non-breaking hyphens in Romanian text (DEVELOPMENT.md section 4, "Hyphens").
//
//   node tools/i18n-nbhyphen.mjs [--write] [files...]     (default: every page and string table under docs/)
//
// Romanian joins loanword endings and short clitics with a hyphen (id-uri, MLP-ul, GPU-uri, i-a, s-a, într-o),
// and browsers break lines after a hyphen, leaving "id-" at the end of a line and "uri" on the next. This turns
// such a hyphen into U+2011 (non-breaking hyphen) when it sits between two letters and one of the two words it
// joins is at most 4 letters long. Only Romanian text is touched: the content of lang="ro" blocks in HTML (not
// tags, attributes, <code>, <kbd>, TeX in class="tex", or <script>/<style>) and the `ro:` strings of
// docs/assets/js/i18n/*.js (not {placeholders}). Hyphens next to digits (1e-8, GPT-2) are never changed.
// Without --write it only reports what it would change. Running it twice changes nothing the second time.

import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const DOCS = resolve(here, '..', 'docs');
export const NBH = '‑';

const WORD_HYPHEN = /(\p{L}+)-(?=(\p{L}+))/gu;

/** Romanian text -> the same text with short-join hyphens made non-breaking. */
export function nbText(text) {
  return text.replace(WORD_HYPHEN, (m, left, right) => (left.length <= 4 || right.length <= 4 ? `${left}${NBH}` : m));
}

/** Apply nbText to the text of every lang="ro" block of an HTML document (outside tags, code, kbd and TeX). */
export function nbHtml(html) {
  let out = '';
  let i = 0;
  const openRo = /<([a-zA-Z][\w-]*)\b[^>]*\blang="ro"[^>]*>/g;
  let m;
  while ((m = openRo.exec(html))) {
    const tag = m[1];
    const start = m.index + m[0].length;
    // find the matching close tag, counting nested tags of the same name
    const re = new RegExp(`<(/?)${tag}\\b[^>]*>`, 'g');
    re.lastIndex = start;
    let depth = 1;
    let end = -1;
    let t;
    while ((t = re.exec(html))) {
      if (t[0].endsWith('/>')) continue;
      depth += t[1] ? -1 : 1;
      if (depth === 0) { end = t.index; break; }
    }
    if (end < 0) continue;
    out += html.slice(i, start) + nbInner(html.slice(start, end));
    i = end;
    openRo.lastIndex = end;
  }
  return out + html.slice(i);
}

function nbInner(inner) {
  // split into tags and text; skip text inside code, kbd, script, style and class="tex" elements
  const parts = inner.split(/(<[^>]+>)/);
  const skip = [];
  return parts.map((p) => {
    if (p.startsWith('<')) {
      const close = /^<\/([a-zA-Z][\w-]*)/.exec(p);
      const open = /^<([a-zA-Z][\w-]*)\b/.exec(p);
      if (close) { if (skip.length && skip[skip.length - 1] === close[1].toLowerCase()) skip.pop(); }
      else if (open && !p.endsWith('/>')) {
        const name = open[1].toLowerCase();
        const isTex = /\bclass="[^"]*\btex\b[^"]*"/.test(p);
        if (skip.length || ['code', 'kbd', 'script', 'style', 'pre'].includes(name) || isTex) skip.push(name);
      }
      return p;
    }
    return skip.length ? p : nbText(p);
  }).join('');
}

/** Apply nbText to the ro: strings of a string table source (single-quoted JS strings), not to {placeholders}. */
export function nbTable(src) {
  return src.replace(/(\bro:\s*')((?:[^'\\]|\\.)*)(')/g, (_m, a, body, z) => a + body.split(/(\{\w+\})/).map((s) => (/^\{\w+\}$/.test(s) ? s : nbText(s))).join('') + z);
}

function defaultFiles() {
  const files = [join(DOCS, 'index.html')];
  for (const d of ['chapters', 'playground']) for (const f of readdirSync(join(DOCS, d))) if (f.endsWith('.html')) files.push(join(DOCS, d, f));
  for (const f of readdirSync(join(DOCS, 'assets', 'js', 'i18n'))) if (f.endsWith('.js')) files.push(join(DOCS, 'assets', 'js', 'i18n', f));
  return files;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const write = args.includes('--write');
  const files = args.filter((a) => a !== '--write').map((f) => resolve(f));
  let total = 0;
  for (const f of files.length ? files : defaultFiles()) {
    const src = readFileSync(f, 'utf8');
    const out = f.endsWith('.html') ? nbHtml(src) : nbTable(src);
    const n = [...out].filter((c) => c === NBH).length - [...src].filter((c) => c === NBH).length;
    if (n > 0) {
      total += n;
      console.log(`${write ? 'changed' : 'would change'} ${n} hyphen(s) in ${f.replace(DOCS + '/', '')}`);
      if (write) writeFileSync(f, out);
    }
  }
  console.log(`${total} hyphen(s) ${write ? 'made non-breaking' : 'to make non-breaking (dry run; add --write)'}`);
}
