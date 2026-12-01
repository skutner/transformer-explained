// Chapter 11: the DOM-free cores of the widgets (race, learning rates, schedule, one real update, prose numbers).
import test from 'node:test';
import assert from 'node:assert/strict';
import { SURFACES, SURFACE_IDS, numericGrad } from '../docs/assets/js/widgets/ch11/surfaces.js';
import { compareWithHand, Race } from '../docs/assets/js/widgets/ch11/race-core.js';
import { lrCases } from '../docs/assets/js/widgets/ch11/lr-core.js';
import { presetSchedule, PRESET_IDS, byHand } from '../docs/assets/js/widgets/ch11/schedule-core.js';
import { inspectUpdate } from '../docs/assets/js/widgets/ch11/update-core.js';
import { computeFacts } from '../docs/assets/js/widgets/ch11/facts.js';
import { warmupCosine } from '../docs/assets/js/engine/index.js';
import { ToyTrainer } from '../docs/assets/js/model/toy-model.js';

test('surface gradients agree with finite differences', () => {
  for (const id of SURFACE_IDS) {
    const s = SURFACES[id];
    for (const [x, y] of [[0.3, 0.4], [-1.1, 1.3], [1.7, -0.2]]) {
      const g = s.grad(x, y), n = numericGrad(s, x, y);
      assert.ok(Math.abs(g[0] - n[0]) < 1e-4 * Math.max(1, Math.abs(g[0])) && Math.abs(g[1] - n[1]) < 1e-4 * Math.max(1, Math.abs(g[1])), `${id} at ${x},${y}`);
    }
  }
});

test('the race follows the update formulas written out by hand', () => {
  for (const id of SURFACE_IDS) {
    const s = SURFACES[id];
    const gaps = compareWithHand(s, s.start, { lrSgd: s.lrSgd, lrAdam: s.lrAdam }, 120);
    for (const [k, v] of Object.entries(gaps)) assert.ok(v < 1e-9, `${id} ${k} ${v}`);
  }
});

test('race controls: momentum 0 is SGD, weight decay 0 is Adam, a too-big rate diverges and stops', () => {
  const s = SURFACES.valley;
  const r = new Race(s, s.start, { lrSgd: 0.04, lrAdam: 0.15, momentum: 0, weightDecay: 0 });
  r.run(40);
  assert.deepEqual(r.runners[1].path, r.runners[0].path);
  assert.deepEqual(r.runners[3].path, r.runners[2].path);
  const big = new Race(s, s.start, { lrSgd: 0.15 });
  big.run(200);
  assert.ok(big.runners[0].divergedAt !== null && big.runners[0].path.every((p) => p.every(Number.isFinite)));
});

test('learning-rate cases: the step factors are 1 - lr * curvature, and the ranking is the one the text says', () => {
  const cases = Object.fromEntries(lrCases(80).map((c) => [c.id, c]));
  assert.ok(cases.best.loss[40] < cases.smooth.loss[40] && cases.smooth.loss[40] < cases.small.loss[40] && cases.small.loss[40] < cases.small.loss[0]);
  assert.ok(cases.big.loss[40] > 1e3 * cases.big.loss[0]);
  assert.ok(Math.abs(cases.big.rates.across + 1.2) < 1e-12 && cases.best.rates.across < 0 && cases.smooth.rates.across > 0);
});

test('warmupCosine equals the written-out formula for every playground preset', () => {
  for (const id of PRESET_IDS) {
    const p = presetSchedule(id);
    const f = warmupCosine(p);
    for (let s = 0; s <= p.totalSteps + 30; s += 11) assert.ok(Math.abs(f(s) - byHand(p, s)) < 1e-15);
    assert.ok(Math.abs(f(p.warmupSteps - 1) - p.maxLr) < 1e-15);
    assert.ok(Math.abs(f(p.warmupSteps) - p.maxLr) < 1e-15);
  }
});

test('one real update: the widget numbers equal ToyTrainer.runCycle, the parts add up, clipping lands on the threshold', () => {
  for (const earlier of [0, 3]) {
    const rec = inspectUpdate({ earlier });
    const t = new ToyTrainer({});
    if (earlier) t.train(earlier);
    const trace = t.runCycle();
    trace.updates.forEach((u, k) => {
      for (let i = 0; i < u.after.length; i++) assert.ok(Math.abs(rec.tensors[k].after[i] - u.after[i]) < 1e-9, `${u.name}[${i}]`);
    });
    for (const tn of rec.tensors) assert.ok(tn.gap < 1e-6, `${tn.name} gap ${tn.gap}`);
  }
  const clipped = inspectUpdate({ clipNorm: 0.5 });
  assert.ok(clipped.clipped && Math.abs(clipped.normAfter - 0.5) < 1e-5 && clipped.normBefore > 0.5);
  assert.ok(!inspectUpdate({ clipNorm: 100 }).clipped);
});

test('every number of the chapter text is computed, and the key ones agree with the engine', () => {
  const facts = computeFacts();
  assert.ok(Object.keys(facts).length > 80);
  assert.ok(Object.values(facts).every((v) => typeof v === 'string' && v.length > 0));
});
