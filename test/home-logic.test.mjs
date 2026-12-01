// Home page logic (docs/assets/js/widgets/home/logic.js): token display, bars, heat strips, prose numbers.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { decodeModel } from '../docs/assets/js/model/modelfile.js';
import * as L from '../docs/assets/js/widgets/home/logic.js';
const base = new URL('../docs/assets/models/demo', import.meta.url);
const { model, tokenizer } = decodeModel(JSON.parse(readFileSync(new URL(base.href + '.json'), 'utf8')), readFileSync(new URL(base.href + '.bin')));

test('displayPiece', () => {
  assert.deepEqual(L.displayPiece(' mat'), { dots: 1, text: 'mat' });
  assert.deepEqual(L.displayPiece('The'), { dots: 0, text: 'The' });
  assert.deepEqual(L.displayPiece('\n'), { dots: 0, text: '↵' });
  assert.deepEqual(L.displayPiece(' '), { dots: 1, text: '' });
  assert.deepEqual(L.displayPiece('\u0000'), { dots: 0, text: '<0x00>' });
  assert.deepEqual(L.displayPiece('<0xF0>'), { dots: 0, text: '<0xF0>' });
  assert.equal(L.pieceLabel('  x'), '␣␣x');
});
test('fmtPercent', () => {
  assert.equal(L.fmtPercent(0.757), '75.7%'); assert.equal(L.fmtPercent(0.0004), '<0.1%'); assert.equal(L.fmtPercent(0.99999), '>99.9%'); assert.equal(L.fmtPercent(0), '<0.1%');
});
test('heat', () => {
  assert.deepEqual(L.heatLevels([-1, 0, 1, 0.5], 1), [0, 3, 6, 5]);
  assert.deepEqual(L.heatLevels([5, -5], 1), [6, 0]);
  assert.deepEqual(L.heatLevels([0, 0], 0), [3, 3]);
  const g = L.heatGradient([3, 3, 4]);
  assert.match(g, /^linear-gradient\(to right, var\(--div-3\) 0.000% 66.667%, var\(--div-4\) 66.667% 100.000%\)$/);
});
test('analyze default text, sums to 1, top is " mat"', () => {
  const r = L.analyze(model, tokenizer, L.DEFAULT_TEXT);
  assert.equal(r.empty, false); assert.equal(r.ids.length, 5); assert.equal(r.vectors.length, 5); assert.equal(r.vectors[0].length, 64);
  assert.equal(r.rows.length, 9); assert.equal(r.rows[0].token, ' mat'); assert.equal(r.rows[0].kind, 'top'); assert.equal(r.rows[8].kind, 'rest'); assert.equal(r.rows[8].count, 576 - 8);
  assert.ok(Math.abs(r.rows.reduce((s, x) => s + x.p, 0) - 1) < 1e-9);
  assert.equal(r.truncated, false); assert.ok(r.scale > 0);
});
test('analyze edge cases: empty, only spaces, newline, emoji, long', () => {
  assert.equal(L.analyze(model, tokenizer, '').empty, true);
  for (const t of [' ', '\n', '😀', 'Șoarecele', 'a'.repeat(300), 'The cat sat on the mat. '.repeat(20)]) {
    const r = L.analyze(model, tokenizer, t);
    assert.equal(r.empty, false, JSON.stringify(t));
    assert.ok(r.ids.length <= 32);
    assert.ok(Math.abs(r.rows.reduce((s, x) => s + x.p, 0) - 1) < 1e-9);
  }
  assert.equal(L.analyze(model, tokenizer, 'The cat sat on the mat. '.repeat(20)).truncated, true);
});
test('appendToken loop never gets stuck and caps text length', () => {
  let text = L.DEFAULT_TEXT;
  for (let i = 0; i < 200; i++) {
    const r = L.analyze(model, tokenizer, text); assert.equal(r.empty, false);
    const before = text;
    text = L.appendToken(tokenizer, text, r.top[0].id);
    assert.notEqual(text, before);
  }
  assert.ok(text.length <= 400);
});
test('proseValues are strings and match the model', () => {
  const v = L.proseValues(model, tokenizer);
  for (const [k, x] of Object.entries(v)) assert.equal(typeof x, 'string', k);
  assert.equal(v['home-vocab'], '576'); assert.equal(v['home-layers'], '2'); assert.equal(v['home-dmodel'], '64'); assert.equal(v['home-ctx'], '32'); assert.equal(v['home-params'], '164\u202F000');
  assert.equal(v['home-p-mat'], '76%'); assert.equal(v['home-p-mat1'], '75.7%'); assert.equal(v['home-loss-mat'], '0.28'); assert.equal(v['home-loss-low'], '4.6'); assert.equal(v['home-p-low'], '1%');
});

test('heat levels of a token do not depend on the rest of the text', () => {
  const a = L.analyze(model, tokenizer, 'The cat');
  const b = L.analyze(model, tokenizer, 'The cat sat on the mat. The dog ate the bone. Pisica stă pe covor.');
  const lv = (r, i) => L.heatLevels(r.vectors[i], r.scale).join();
  assert.equal(lv(a, 1), lv(b, 1)); assert.equal(a.scale, b.scale);
  const spread = new Set(L.heatLevels(a.vectors[1], a.scale)); assert.ok(spread.size >= 4, [...spread].join());
});
