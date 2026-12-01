#!/usr/bin/env node
// No-break spaces in short formulas written as plain text (DEVELOPMENT.md section 8), both languages.
//
//   node tools/text-nbsp.mjs [--write] [files...]   (default: every page and string table under docs/)
//
// Plain-text formulas such as "64 × 64", "p = 0.5", "1.38 × 10⁷", "n − m" or "40 %" must not break across
// lines at the operator. This puts U+00A0 around × − = · ÷ ≈ ≤ ≥ when the words on both sides are short
// (a number, a symbol, a {placeholder} or an identifier of at most 3 characters), and before % after a
// digit or a {placeholder}. Longer chains keep a break after every two joined operators. It changes text
// only: in HTML not tags, attributes, <code>, <kbd>, <script>, <style>, <pre> or TeX (class="tex"); in the
// string tables only the en and ro strings. Idempotent.

import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const DOCS = resolve(here, '..', 'docs');
export const NBSP = ' ';

const WORD_CHAR = String.raw`[\p{L}\p{M}\p{N}_␣]`;
const MODIFIER = String.raw`[\p{M}⁰¹²³⁴⁵⁶⁷⁸⁹⁻ᵀ₀-₉]*`;
const NUMBER = String.raw`[−-]?\d+(?:(?:[., ]|&#8239;)\d+)*${MODIFIER}`;
const SYMBOL = String.raw`(?:[\p{L}\d_␣]${MODIFIER}){1,3}`;
const SHORT = String.raw`\(?√?(?:\{\w+\}|${NUMBER}|${SYMBOL})(?:\)${MODIFIER})?`;
const BEFORE = String.raw`(?<!${WORD_CHAR})(?<!${WORD_CHAR}[-‑])(?<!&#8239;)`;
const AFTER = String.raw`(?!${WORD_CHAR}|[-‑]${WORD_CHAR}|[., ]\d|&#8239;\d)`;
const OP = new RegExp(`(${BEFORE}${SHORT})([ ${NBSP}][×−=·÷≈≤≥][ ${NBSP}])(?=(${SHORT})${AFTER})`, 'gu');
const PCT = /(\d|\})[ ](%)/g;
const VOID_ELEMENTS = new Set('area base br col embed hr img input link meta param source track wbr'.split(' '));
const RAW_ELEMENTS = ['script', 'style', 'title'];
const TAG_CONTENT = String.raw`(?:[^<>"']|"[^"]*"|'[^']*')*`;
const RAW_TAGS = RAW_ELEMENTS.map((name) => String.raw`<${name}\b${TAG_CONTENT}>[\s\S]*?<\/${name}\s*>`);
const HTML_PART = new RegExp(String.raw`(<!--[\s\S]*?-->|${RAW_TAGS.join('|')}|<\/?[a-z!]${TAG_CONTENT}>)`, 'gi');

/** Text -> the same text with no-break spaces in short formulas. */
export function nbspText(text) {
  let nextOperand = -1;
  let joined = 0;
  const out = text.replace(OP, (_match, left, operator, _right, offset) => {
    if (offset !== nextOperand) joined = 0;
    nextOperand = offset + left.length + operator.length;
    if (joined >= 2 && !operator.includes(NBSP)) {
      joined = 0;
      return left + operator;
    }
    joined++;
    return left + operator.replaceAll(' ', NBSP);
  });
  return out.replace(PCT, `$1${NBSP}$2`);
}

export function nbspHtml(html) {
  const parts = html.split(HTML_PART);
  const skip = [];
  return parts.map((p, index) => {
    if (index % 2 !== 0) {
      const close = /^<\/([a-zA-Z][\w-]*)/.exec(p);
      const open = /^<([a-zA-Z][\w-]*)\b/.exec(p);
      if (close) { if (skip.length && skip[skip.length - 1] === close[1].toLowerCase()) skip.pop(); }
      else if (open && !p.endsWith('/>')) {
        const name = open[1].toLowerCase();
        if (VOID_ELEMENTS.has(name) || RAW_ELEMENTS.includes(name)) return p;
        const isTex = /\bclass="[^"]*\btex\b[^"]*"/.test(p);
        if (skip.length || ['code', 'kbd', 'pre', 'head'].includes(name) || isTex) skip.push(name);
      }
      return p;
    }
    return skip.length ? p : nbspText(p);
  }).join('');
}

export function nbspTable(src) {
  return src.replace(/(\b(?:en|ro):\s*')((?:[^'\\]|\\.)*)(')/g, (_m, a, body, z) => a + nbspText(body) + z);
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
    const out = f.endsWith('.html') ? nbspHtml(src) : nbspTable(src);
    const n = [...out].filter((c) => c === NBSP).length - [...src].filter((c) => c === NBSP).length;
    if (n > 0) {
      total += n;
      console.log(`${write ? 'changed' : 'would change'} ${n} space(s) in ${f.replace(DOCS + '/', '')}`);
      if (write) writeFileSync(f, out);
    }
  }
  console.log(`${total} space(s) ${write ? 'made no-break' : 'to make no-break (dry run; add --write)'}`);
}
