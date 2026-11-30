// Slow test: the statements in Chapter 7's "The runs behind this summary" fold-out.
// It reruns every setting of the pre-norm against post-norm widget (2 depths x 3 learning rates x 2 warm-ups,
// seeds 1 to 5, both placements: 120 short runs) with makeRun() from prepost-core.js, the code the page and its
// worker use, and asserts each statement of the chapter. If the engine or the setup changes and a statement
// stops being true, this test fails and the chapter text must change.
//   node --test test/slow/ch07-prepost.test.mjs      (about 4 minutes)
import { test, before } from 'node:test';
import assert from 'node:assert/strict';
import { CHOICES, STUCK_MARGIN, makeRun, trainingText } from '../../docs/assets/js/widgets/ch07/prepost-core.js';

const grid = new Map(); // `${layers}|${lr}|${warmup}|${placement}` -> held-out loss per seed
const key = (L, lr, w, p) => `${L}|${lr}|${w}|${p}`;
const [SHALLOW, DEEP] = [Math.min(...CHOICES.layers), Math.max(...CHOICES.layers)];
const [LOW, MID, HIGH] = [CHOICES.lr[0], CHOICES.lr[1], CHOICES.lr[CHOICES.lr.length - 1]];
const [NONE, WARM] = [Math.min(...CHOICES.warmup), Math.max(...CHOICES.warmup)];
let unigram;

before(() => {
  unigram = trainingText().unigramEntropy;
  for (const L of CHOICES.layers) for (const lr of CHOICES.lr) for (const w of CHOICES.warmup) {
    for (const p of ['pre', 'post']) {
      const losses = CHOICES.seeds.map((seed) => {
        const run = makeRun({ placement: p, layers: L, lr, warmup: w, seed });
        for (let i = 0; i < run.steps; i++) run.step();
        return run.validation();
      });
      grid.set(key(L, lr, w, p), losses);
    }
  }
}, { timeout: 15 * 60 * 1000 });

const pre = (L, lr, w) => grid.get(key(L, lr, w, 'pre'));
const post = (L, lr, w) => grid.get(key(L, lr, w, 'post'));
const everySeed = (a, b) => a.every((v, i) => v < b[i]); // a is lower in every seed
const stuck = (v) => v >= unigram - STUCK_MARGIN;
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

test('gentlest learning rate: pre-norm ends ahead in every seed, at both depths, with and without warm-up', () => {
  for (const L of CHOICES.layers) for (const w of CHOICES.warmup) assert.ok(everySeed(pre(L, LOW, w), post(L, LOW, w)), `L=${L} warmup=${w}`);
});

test('middle learning rate, deep: post-norm ends ahead in every seed, with and without warm-up', () => {
  for (const w of CHOICES.warmup) assert.ok(everySeed(post(DEEP, MID, w), pre(DEEP, MID, w)), `warmup=${w}`);
});

test('middle learning rate, shallow: post-norm ahead in every seed without warm-up, level with warm-up', () => {
  assert.ok(everySeed(post(SHALLOW, MID, NONE), pre(SHALLOW, MID, NONE)));
  const a = pre(SHALLOW, MID, WARM), b = post(SHALLOW, MID, WARM);
  assert.ok(Math.abs(mean(a) - mean(b)) < 0.05, `means ${mean(a)} and ${mean(b)}`);
  assert.ok(!everySeed(a, b) && !everySeed(b, a), 'neither wins every seed');
});

test('largest learning rate, deep, no warm-up: post-norm stuck in all 5 seeds, pre-norm learns', () => {
  assert.equal(post(DEEP, HIGH, NONE).filter(stuck).length, CHOICES.seeds.length);
  assert.equal(pre(DEEP, HIGH, NONE).filter(stuck).length, 0);
  assert.ok(pre(DEEP, HIGH, NONE).every((v) => v < unigram - 0.9));
});

test('largest learning rate, deep, warm-up: post-norm behind in every seed and stuck in exactly 3 of 5', () => {
  assert.ok(everySeed(pre(DEEP, HIGH, WARM), post(DEEP, HIGH, WARM)));
  assert.equal(post(DEEP, HIGH, WARM).filter(stuck).length, 3);
});

test('largest learning rate, shallow: post-norm ends ahead in every seed, with and without warm-up', () => {
  for (const w of CHOICES.warmup) assert.ok(everySeed(post(SHALLOW, HIGH, w), pre(SHALLOW, HIGH, w)), `warmup=${w}`);
});

test('deep: warm-up helps pre-norm at the two larger learning rates in every seed, and pre-norm still learns without it', () => {
  for (const lr of [MID, HIGH]) {
    assert.ok(everySeed(pre(DEEP, lr, WARM), pre(DEEP, lr, NONE)), `lr=${lr}`);
    assert.ok(pre(DEEP, lr, NONE).every((v) => v < unigram - 0.9), `lr=${lr} pre-norm without warm-up learns`);
  }
});

test('only post-norm ever got stuck, and only with the deep model at the largest learning rate', () => {
  for (const [k, losses] of grid) {
    const [L, lr, , p] = k.split('|');
    const n = losses.filter(stuck).length;
    if (p === 'pre') assert.equal(n, 0, `pre-norm stuck in ${k}`);
    else if (Number(L) !== DEEP || Number(lr) !== HIGH) assert.equal(n, 0, `post-norm stuck in ${k}`);
  }
});
