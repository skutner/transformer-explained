// Chapter 16: the page, the prose numbers and the string table agree with each other.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { buildValues } from '../docs/assets/js/widgets/ch16/context.js';
import S from '../docs/assets/js/i18n/ch16.js';

const root = new URL('../docs/', import.meta.url);
const html = readFileSync(new URL('chapters/16-scale.html', root), 'utf8');
const widgetDir = new URL('assets/js/widgets/ch16/', root);
const sources = readdirSync(widgetDir).filter((f) => f.endsWith('.js')).map((f) => readFileSync(new URL(f, widgetDir), 'utf8'));
sources.push(readFileSync(new URL('assets/js/widgets/ch16-scale.js', root), 'utf8'));

test('every data-value key of the page has a computed value, and no computed value is unused', () => {
  const values = buildValues();
  const used = new Set([...html.matchAll(/data-value="([^"]+)"/g)].map((m) => m[1]));
  const missing = [...used].filter((k) => values[k] === undefined || values[k] === null || values[k] === '');
  assert.deepEqual(missing, [], `no value for ${missing.join(', ')}`);
  const unused = Object.keys(values).filter((k) => !used.has(k));
  assert.deepEqual(unused, [], `values never shown: ${unused.join(', ')}`);
});

test('no data-value span sits inside a .tex span (the formula is rendered before the numbers are filled)', () => {
  for (const m of html.matchAll(/<(span|div) class="tex[^"]*">([\s\S]*?)<\/\1>/g)) assert.ok(!m[2].includes('data-value'), m[2].slice(0, 80));
});

test('every string key used by the widgets exists in the table', () => {
  const missing = new Set();
  const known = (k) => S[k] !== undefined;
  for (const src of sources) {
    for (const m of src.matchAll(/\btr2?\('(ch16-[a-z0-9-]+)'/g)) if (!known(m[1])) missing.add(m[1]);
    // template keys: expand the families used in the code
    for (const m of src.matchAll(/\btr2?\(`(ch16-[a-z0-9-]*)\$\{[^}]+\}([a-z0-9-]*)`/g)) {
      const [pre, post] = [m[1], m[2]];
      const family = Object.keys(S).filter((k) => k.startsWith(pre) && k.endsWith(post));
      if (family.length === 0) missing.add(`${pre}*${post}`);
    }
  }
  assert.deepEqual([...missing], []);
  // the families the code builds with a loop
  for (let s = 0; s < 5; s++) { assert.ok(S[`ch16-dp-s${s}`] && S[`ch16-tp-s${s}`]); for (const z of [1, 2, 3]) assert.ok(S[`ch16-z${z}-s${s}`], `z${z} s${s}`); }
  for (const m of ['dp', 'zero', 'tp', 'pp']) assert.ok(S[`ch16-title-${m}`] && S[`ch16-aria-${m}`]);
  for (const r of ['p', 'g', 'o']) assert.ok(S[`ch16-zero-row-${r}`] && S[`ch16-zero-row-${r}-short`]);
  for (const k of ['random', 'late', 'masked']) assert.ok(S[`ch16-os-kind-${k}`]);
  for (const k of ['renorm', 'raw']) assert.ok(S[`ch16-moe-mode-${k}`] && S[`ch16-moe-mode-${k}-short`]);
});

test('the page keeps the conventions: cross-references without hrefs, no hard-coded chapter links, the sources it promises', () => {
  assert.ok(!/href="[^"]*(\.\.\/)?\d\d-[a-z-]+\.html/.test(html), 'a hard-coded chapter href');
  for (const id of ['ch03', 'ch06', 'ch09', 'ch10', 'ch11', 'ch12']) assert.ok(html.includes(`data-chapter="${id}"`), id);
  for (const arxiv of ['1909.08053', '1910.02054', '1811.06965', '2205.14135', '1805.02867', '1701.06538', '2101.03961']) assert.ok(html.includes(`arxiv.org/abs/${arxiv}`), arxiv);
  assert.ok(html.includes('data-stage="scale"'));
});

test('every h2 section of CONTENT.md is on the page, in order', () => {
  const order = ['Data parallelism', 'ZeRO', 'Tensor parallelism', 'Pipeline parallelism', 'FlashAttention', 'Mixture of experts'];
  let at = 0;
  for (const h of order) {
    const i = html.indexOf(h, at);
    assert.ok(i > at - 1 && i >= 0, `${h} out of order or missing`);
    at = i;
  }
});
