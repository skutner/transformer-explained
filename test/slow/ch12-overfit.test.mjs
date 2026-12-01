// Slow test: the statements in Chapter 12's "What these runs show, and what they do not".
// It reruns the overfitting widget's runs (12, 48 and 300 training sentences, model seeds 1 to 5: 15 runs of 500
// steps) with runAll() from overfit-core.js, the code the page and its worker use, and asserts each statement of
// the chapter. If the engine or the setup changes and a statement stops being true, this test fails and the text
// must change.
//   node --test test/slow/ch12-overfit.test.mjs      (about 4 minutes)
import { test, before } from 'node:test';
import assert from 'node:assert/strict';
import { CHOICES, SETUP, runAll, analyze, RISE_MIN } from '../../docs/assets/js/widgets/ch12/overfit-core.js';

const [SMALL, MID, BIG] = CHOICES.sentences;
const runs = new Map(); // `${sentences}-${seed}` -> { a: analysis, sample }

before(() => {
  for (const k of CHOICES.sentences) {
    for (const seed of CHOICES.seeds) {
      const r = runAll({ sentences: k, seed });
      runs.set(`${k}-${seed}`, { a: analyze(r.points), first: r.points[0], sample: r.sample.classes });
    }
  }
});

const each = (k, fn) => CHOICES.seeds.forEach((seed) => fn(runs.get(`${k}-${seed}`), seed));

test('every run has the same size and sees the same number of steps', () => {
  assert.equal(CHOICES.seeds.length, 5);
  assert.equal(SETUP.steps, 500);
  assert.equal(runs.size, 15);
});

test(`${SMALL} sentences: the held-out loss is lowest early and rises a lot, most of the way back to where it began, while the training loss falls to about 0.1`, () => {
  each(SMALL, ({ a, first }, seed) => {
    assert.ok(a.minStep <= 40, `seed ${seed}: lowest at step ${a.minStep}`);
    assert.ok(a.rise > 0.5, `seed ${seed}: rise ${a.rise}`);
    assert.ok(a.finalVal > a.minVal + 0.5, `seed ${seed}`);
    assert.ok(a.finalVal > 0.8 * first.val, `seed ${seed}: ends at ${a.finalVal}, began at ${first.val}`);
    assert.ok(a.finalTrain < 0.2 && a.finalTrain > 0.05, `seed ${seed}: training loss ${a.finalTrain}`);
    assert.ok(a.gap > 2, `seed ${seed}: gap ${a.gap}`);
  });
});

test(`${SMALL} sentences: the sample is made of word-for-word copies of training sentences, apart from a few garbled ones, and holds no held-out sentence`, () => {
  each(SMALL, ({ sample }, seed) => {
    assert.equal(sample.fromHeld, 0, `seed ${seed}`);
    assert.ok(sample.total >= 5 && sample.fromTrain >= 0.7 * sample.total, `seed ${seed}: ${sample.fromTrain} of ${sample.total} copied`);
  });
});

test(`${MID} sentences: the held-out loss stops improving far above the training loss, then creeps up a little in every seed, in most seeds by less than the widget needs to call a rise`, () => {
  let small = 0;
  each(MID, ({ a }, seed) => {
    assert.ok(a.gap > 0.5, `seed ${seed}: gap ${a.gap}`);
    assert.ok(a.rise > 0.05 && a.rise < 0.3, `seed ${seed}: rise ${a.rise}`);
    assert.ok(a.finalVal > a.minVal, `seed ${seed}`);
    if (a.rise < RISE_MIN) small++;
  });
  assert.ok(small >= 3, `only ${small} of 5 seeds rose by less than ${RISE_MIN}`);
});

test(`${BIG} sentences: the two curves stay together in every seed`, () => {
  each(BIG, ({ a }, seed) => {
    assert.ok(Math.abs(a.gap) < 0.1, `seed ${seed}: gap ${a.gap}`);
    assert.ok(a.rise < 0.05, `seed ${seed}: rise ${a.rise}`);
  });
});
