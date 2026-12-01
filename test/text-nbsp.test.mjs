// No-break spaces in short plain-text formulas (tools/text-nbsp.mjs).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { nbspText, nbspHtml, nbspTable, NBSP } from '../tools/text-nbsp.mjs';

const nb = (s) => s.replaceAll('~', NBSP);

test('short formulas stay on one line; long words may still break', () => {
  assert.equal(nbspText('64 × 64 = 4096'), nb('64~×~64~=~4096'));
  assert.equal(nbspText('ε = 1 × 10⁻⁸'), nb('ε~=~1~×~10⁻⁸'));
  assert.equal(nbspText('n − m and 40 % of it'), nb('n~−~m and 40~% of it'));
  assert.equal(nbspText('Attention = softmax'), 'Attention = softmax');
  assert.equal(nbspText(nbspText('p = 0.5')), nb('p~=~0.5'), 'idempotent');
});

test('operators join whole operands', () => {
  assert.equal(nbspText('attention = 1; token-id = 2; 2 × h_kv'), 'attention = 1; token-id = 2; 2 × h_kv');
  assert.equal(nbspText('d_k = −2; W = W₁W₂'), nb('d_k~=~−2; W~=~W₁W₂'));
});

test('long formula chains can wrap after a short group', () => {
  const result = nb('V~×~d~=~{V} × {d}~=~{a}');
  assert.equal(nbspText('V × d = {V} × {d} = {a}'), result);
  assert.equal(nbspText(result), result);
});

test('HTML: void elements inside skipped content do not disable body formatting', () => {
  const page = '<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="site.css">'
    + '<title>40 %</title><script>2 < 3</script></head>'
    + '<body><pre>40 %<br>10 %</pre><p>40 %</p></body></html>';
  assert.equal(nbspHtml(page), page.replace('<p>40 %</p>', nb('<p>40~%</p>')));
});

test('HTML: TeX and code are left alone; tables: en and ro strings only', () => {
  assert.equal(nbspHtml('<p>2 × 3 <span class="tex">x = 1</span> <code>a = b</code></p>'), nb('<p>2~×~3 <span class="tex">x = 1</span> <code>a = b</code></p>'));
  assert.equal(nbspTable("'k': { en: '{a} × {b}', ro: '{a} × {b}' }, // 1 × 2"), nb("'k': { en: '{a}~×~{b}', ro: '{a}~×~{b}' }, // 1 × 2"));
});
