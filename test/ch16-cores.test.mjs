// Chapter 16: the DOM-free cores (ZeRO memory, pipeline schedule, tensor-parallel block, online softmax by blocks, the toy MoE router).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { zeroMemory, zeroCommunication, bubbleFraction, pipelineSchedule, scheduleCounts, validateSchedule, tensorParallelBlock, flashTiles } from '../docs/assets/js/widgets/ch16/parallel-core.js';
import { runBlocks, mergeBlockSummaries, ordinarySoftmax, ordinaryOutput, makeRow, maxAbsDiff, ROWS } from '../docs/assets/js/widgets/ch16/online-core.js';
import { makeRouter, routeToken, routeAll, auxLossWith, auxGradient, applyBalancing, softmaxOf, topK, routerLogits } from '../docs/assets/js/widgets/ch16/moe-core.js';
import { makeRng, onlineSoftmax, softmax, tensor } from '../docs/assets/js/engine/index.js';

const GB = 1e9;

test('ZeRO memory reproduces Table 1 of Rajbhandari et al. (7.5B parameters)', () => {
  const psi = 7.5e9;
  const gb = (n, s) => zeroMemory(psi, n, s).total / GB;
  // N = 1: everything is 16 psi, whatever the stage
  for (const s of [0, 1, 2, 3]) assert.ok(Math.abs(gb(1, s) - 120) < 1e-9);
  // the paper's rows (printed with 3 digits)
  const table = { 4: [52.5, 41.3, 30], 16: [35.6, 21.6, 7.5], 64: [31.4, 16.6, 1.88], 256: [30.4, 15.4, 0.47], 1024: [30.1, 15.1, 0.12] };
  for (const [n, want] of Object.entries(table)) {
    for (let s = 1; s <= 3; s++) {
      const got = gb(+n, s);
      assert.ok(Math.abs(got - want[s - 1]) <= Math.max(0.06, want[s - 1] * 0.006), `N=${n} stage ${s}: ${got} against ${want[s - 1]}`);
    }
  }
});

test('ZeRO memory formulas: 16 psi, 4 psi + 12 psi / N, 2 psi + 14 psi / N, 16 psi / N', () => {
  const psi = 1e9, n = 8;
  assert.equal(zeroMemory(psi, n, 0).total, 16 * psi);
  assert.equal(zeroMemory(psi, n, 1).total, 4 * psi + (12 * psi) / n);
  assert.equal(zeroMemory(psi, n, 2).total, 2 * psi + (14 * psi) / n);
  assert.equal(zeroMemory(psi, n, 3).total, (16 * psi) / n);
  // each part: stage 3 shards all three, stage 1 only the optimizer state
  assert.deepEqual(zeroMemory(psi, n, 1), { params: 2 * psi, grads: 2 * psi, opt: (12 * psi) / n, total: 4 * psi + (12 * psi) / n });
  assert.deepEqual([0, 1, 2, 3].map(zeroCommunication), [2, 2, 2, 3]);
});

test('the pipeline schedule is a valid GPipe schedule and its idle share is (p-1)/(m+p-1)', () => {
  for (let p = 1; p <= 8; p++) {
    for (let m = 1; m <= 16; m++) {
      const sched = pipelineSchedule(p, m);
      assert.deepEqual(validateSchedule(sched), [], `p=${p} m=${m}`);
      assert.equal(sched.slots, 2 * (m + p - 1));
      const c = scheduleCounts(sched);
      assert.equal(c.busy, 2 * p * m);
      assert.ok(Math.abs(c.fraction - bubbleFraction(p, m)) < 1e-12, `p=${p} m=${m}: counted ${c.fraction}`);
    }
  }
  assert.equal(bubbleFraction(4, 1), 3 / 4); // one micro-batch: three of four GPUs idle at any moment
  assert.equal(bubbleFraction(4, 16), 3 / 19);
  // the invalid schedule is caught: swap two forward cells
  const bad = pipelineSchedule(3, 2);
  [bad.grid[1][1], bad.grid[1][2]] = [bad.grid[1][2], bad.grid[1][1]];
  assert.ok(validateSchedule(bad).length > 0);
});

test('the tensor-parallel cut (columns of A, rows of B) equals the unsplit block; a cut before GeLU does not', () => {
  for (const n of [1, 2, 4]) {
    const r = tensorParallelBlock({ n, seed: 3 });
    assert.ok(r.maxDiff < 1e-4, `n=${n}: ${r.maxDiff}`);
    assert.equal(r.parts.length, n);
  }
  const r = tensorParallelBlock({ n: 2, seed: 3 });
  assert.ok(r.rowCutDiff > 0.01, `cutting A by rows before GeLU should change the answer, got ${r.rowCutDiff}`);
  assert.throws(() => tensorParallelBlock({ h: 15, n: 2 }));
});

test('FlashAttention tile order: outer loop over K/V blocks, inner over Q blocks', () => {
  assert.deepEqual(flashTiles(2, 3), [{ i: 0, j: 0 }, { i: 1, j: 0 }, { i: 0, j: 1 }, { i: 1, j: 1 }, { i: 0, j: 2 }, { i: 1, j: 2 }]);
});

test('online softmax by blocks equals the ordinary softmax, with and without masked entries', () => {
  const rows = [];
  for (const kind of ROWS) for (let seed = 1; seed <= 6; seed++) rows.push([kind, makeRow(kind, seed)]);
  rows.push(['all masked', { scores: [-Infinity, -Infinity, -Infinity], values: [1, 2, 3] }]);
  rows.push(['one finite', { scores: [-Infinity, 2, -Infinity], values: [1, 2, 3] }]);
  rows.push(['equal', { scores: [1, 1, 1, 1], values: [1, 2, 3, 4] }]);
  rows.push(['big jump', { scores: [0, 0, 0, 40, 0], values: [1, 2, 3, 4, 5] }]);
  for (const [name, { scores, values }] of rows) {
    const ord = ordinarySoftmax(scores);
    for (const bs of [1, 2, 3, 4, 5, 12]) {
      const run = runBlocks(scores, values, bs);
      assert.ok(maxAbsDiff(run.probs, ord) < 1e-6, `${name} bs=${bs} probs`);
      assert.ok(maxAbsDiff(run.probsEngine, ord) < 1e-6, `${name} bs=${bs} engine probs`);
      assert.ok(Math.abs(run.output - ordinaryOutput(scores, values)) < 1e-6, `${name} bs=${bs} output ${run.output}`);
      assert.ok(run.probs.every((p) => Number.isFinite(p)), `${name}: NaN-free`);
      // the block merge rule of FlashAttention (separate code) gives the same running maximum and sum as the engine
      const merged = mergeBlockSummaries(scores, bs);
      assert.equal(merged.max, run.max, `${name} bs=${bs} max`);
      assert.ok(Math.abs(merged.sum - run.sum) < 1e-9 * Math.max(1, run.sum), `${name} bs=${bs} sum ${merged.sum} vs ${run.sum}`);
    }
  }
});

test('blocks: the first block initialises, a later higher score rescales, a masked tail changes nothing', () => {
  const run = runBlocks([1, 2, 5, 3, -Infinity, -Infinity], [1, 1, 1, 1, 1, 1], 2);
  assert.equal(run.blocks.length, 3);
  assert.equal(run.blocks[0].rescale, null);
  assert.equal(run.blocks[0].init, true);
  assert.equal(run.blocks[0].mAfter, 2);
  assert.equal(run.blocks[1].newMax, true);
  assert.ok(Math.abs(run.blocks[1].rescale - Math.exp(2 - 5)) < 1e-12);
  assert.equal(run.blocks[2].newMax, false);
  assert.equal(run.blocks[2].rescale, 1);
  assert.equal(run.blocks[2].sum, run.blocks[1].sum);
  // every block's running sum is the sum for the elements so far, relative to the running maximum
  for (const b of run.blocks) {
    let s = 0;
    for (let j = 0; j < b.end; j++) s += Math.exp([1, 2, 5, 3, -Infinity, -Infinity][j] - b.mAfter);
    assert.ok(Math.abs(s - b.sum) < 1e-12);
  }
});

test('the engine functions the widget leans on agree: onlineSoftmax and softmax, also on an all -Infinity row', () => {
  const rng = makeRng(11);
  for (let r = 0; r < 20; r++) {
    const row = Float64Array.from({ length: 9 }, () => (rng.next() - 0.5) * 30);
    const a = onlineSoftmax(row), b = softmax(tensor(Array.from(row), [9])).data;
    assert.ok(maxAbsDiff(a, b) < 1e-6);
  }
  const masked = [-Infinity, -Infinity];
  assert.deepEqual(Array.from(onlineSoftmax(Float64Array.from(masked))), [0, 0]);
  assert.deepEqual(ordinarySoftmax(masked), [0, 0]);
});

const toyX = (T, d, seed) => { const rng = makeRng(seed); return Array.from({ length: T }, () => Array.from({ length: d }, () => rng.normal() * 0.5)); };

test('router: top-k picks the k largest logits; renormalised gates sum to 1, raw gates sum to the chosen probabilities', () => {
  const z = [0.1, 2.0, -1.0, 2.0, 0.5];
  assert.deepEqual(topK(z, 2), [1, 3]); // a tie goes to the lower index
  const a = routeToken(z, 2, 'renorm');
  assert.deepEqual(a.chosen, [1, 3]);
  assert.ok(Math.abs(a.gates.reduce((s, g) => s + g, 0) - 1) < 1e-12);
  assert.ok(Math.abs(a.gates[0] - 0.5) < 1e-12);
  const b = routeToken(z, 2, 'raw');
  const p = softmaxOf(z);
  assert.ok(Math.abs(b.gates[0] - p[1]) < 1e-12 && Math.abs(b.gates[1] - p[3]) < 1e-12);
  assert.ok(b.gates.reduce((s, g) => s + g, 0) < 1);
  // the renormalised gate is the raw probability divided by the chosen mass
  const mass = b.gates[0] + b.gates[1];
  assert.ok(Math.abs(a.gates[0] - b.gates[0] / mass) < 1e-12);
  const one = routeToken(z, 1, 'renorm');
  assert.deepEqual(one.gates, [1]);
});

test('router statistics: counts add up to T k, f sums to 1, a uniform router gives N sum f P = 1', () => {
  const X = toyX(24, 8, 4);
  for (const [N, k] of [[4, 1], [4, 2], [8, 2]]) {
    const r = makeRouter(8, N, 3, 1.5);
    const s = routeAll(X, r, k);
    assert.equal(s.counts.reduce((a, c) => a + c, 0), 24 * k);
    assert.ok(Math.abs(s.f.reduce((a, c) => a + c, 0) - 1) < 1e-12);
    assert.ok(Math.abs(s.P.reduce((a, c) => a + c, 0) - 1) < 1e-12);
    for (const t of s.tokens) {
      assert.equal(new Set(t.chosen).size, k);
      const sorted = [...t.logits].sort((a, b) => b - a);
      assert.deepEqual(t.chosen.map((i) => t.logits[i]), sorted.slice(0, k));
      assert.ok(Math.abs(t.gates.reduce((a, g) => a + g, 0) - 1) < 1e-12);
    }
    assert.ok(s.maxOverMean >= 1 - 1e-12);
  }
  // a zero router sends every token to the same experts (tie to lower index) but gives uniform probabilities: P = 1/N
  const zero = { d: 8, N: 4, W: new Float64Array(32) };
  const s0 = routeAll(X, zero, 1);
  assert.ok(s0.P.every((p) => Math.abs(p - 0.25) < 1e-12));
  assert.deepEqual(s0.counts, [24, 0, 0, 0]);
  assert.ok(Math.abs(s0.aux - 1) < 1e-12); // f = [1,0,0,0], P uniform: N * (1 * 1/N) = 1
  // exactly uniform f and P
  const aux = 4 * [0.25, 0.25, 0.25, 0.25].reduce((a, f) => a + f * 0.25, 0);
  assert.equal(aux, 1);
});

test('the balance term N sum f P is exactly 1 for equal counts, and can be below 1', () => {
  const X = toyX(24, 6, 12);
  let below = 0;
  for (let seed = 1; seed <= 40; seed++) {
    const r = applyBalancing(X, makeRouter(6, 4, seed, 2), 2, 'renorm', 20, 20);
    const s = routeAll(X, r, 2);
    if (s.aux < 1 - 1e-9) below++;
    if (s.counts.every((c) => c === s.counts[0])) assert.ok(Math.abs(s.aux - 1) < 1e-9);
  }
  assert.ok(below > 0, 'expected some settings below 1');
});

test('the balancing gradient matches finite differences, and balancing steps lower the imbalance', () => {
  const X = toyX(16, 6, 9);
  const r = makeRouter(6, 4, 2, 2);
  const { f } = routeAll(X, r, 2);
  const g = auxGradient(X, r, f);
  const h = 1e-6;
  for (const idx of [0, 5, 11, 17, 23]) {
    const up = { ...r, W: Float64Array.from(r.W) }, dn = { ...r, W: Float64Array.from(r.W) };
    up.W[idx] += h; dn.W[idx] -= h;
    const num = (auxLossWith(X, up, f) - auxLossWith(X, dn, f)) / (2 * h);
    assert.ok(Math.abs(num - g[idx]) < 1e-6 * Math.max(1, Math.abs(num)), `grad ${idx}: ${num} vs ${g[idx]}`);
  }
  // the input router is not changed; zero steps return an equal copy
  const before = Float64Array.from(r.W);
  const same = applyBalancing(X, r, 2, 'renorm', 0);
  assert.deepEqual(Array.from(same.W), Array.from(before));
  const bal = applyBalancing(X, r, 2, 'renorm', 60, 20);
  assert.deepEqual(Array.from(r.W), Array.from(before));
  const a = routeAll(X, r, 2), b = routeAll(X, bal, 2);
  assert.ok(b.aux <= a.aux + 1e-9 || b.maxOverMean <= a.maxOverMean, `balancing: aux ${a.aux} -> ${b.aux}, max/mean ${a.maxOverMean} -> ${b.maxOverMean}`);
  assert.equal(routerLogits(X[0], r).length, 4);
});
