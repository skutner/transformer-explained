// Every number in the prose of chapter 16, computed from the cores (and the engine) with fixed seeds, and given to fillValues.
// DOM-free and synchronous: nothing waits for the demo model, so every <span data-value="ch16-..."> can be filled at once.

import { onlineSoftmaxSteps } from '../../engine/index.js';
import { zeroMemory, bubbleFraction, pipelineSchedule, scheduleCounts, tensorParallelBlock, scoreEntries } from './parallel-core.js';
import { runBlocks, mergeBlockSummaries, ordinarySoftmax, maxAbsDiff } from './online-core.js';
import { routeToken, routerLogits, makeRouter, loadStats } from './moe-core.js';
import { fmtGB, fmtInt, sci, sizeText } from './format.js';

const f3 = (v) => v.toFixed(3);
const f2 = (v) => v.toFixed(2);
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const mn = (v) => (v < 0 ? `−${Math.abs(v)}` : String(v));

export const OS_EXAMPLE = [1, 3, 2, 5];
export const MOE_EXAMPLE = { d: 4, N: 4, seed: 5, x: [0.8, -0.5, 0.3, 1.1] };

export function buildValues() {
  const v = {};
  const GB = 1e9;
  // ----- ZeRO: the example of Rajbhandari et al. (7.5 billion parameters, 64 GPUs) and a 70 billion model -----
  const psi = 7.5e9, n = 64;
  const z = [0, 1, 2, 3].map((s) => zeroMemory(psi, n, s));
  Object.assign(v, {
    'ch16-z-psi': '7.5', 'ch16-z-n': String(n),
    'ch16-z-p': fmtGB((2 * psi) / GB), 'ch16-z-g': fmtGB((2 * psi) / GB), 'ch16-z-o': fmtGB((12 * psi) / GB),
    'ch16-z-s0': fmtGB(z[0].total / GB), 'ch16-z-s1': fmtGB(z[1].total / GB), 'ch16-z-s2': fmtGB(z[2].total / GB), 'ch16-z-s3': fmtGB(z[3].total / GB),
    'ch16-z-o-shard': fmtGB((12 * psi) / n / GB), 'ch16-z-os-shard': fmtGB((14 * psi) / n / GB),
    'ch16-z-s1-fixed': fmtGB((4 * psi) / GB), 'ch16-z-s2-fixed': fmtGB((2 * psi) / GB),
  });
  const big = 70e9;
  Object.assign(v, {
    'ch16-z70-psi': '70', 'ch16-z70-s0': fmtGB(zeroMemory(big, 1, 0).total / GB), 'ch16-z70-s3-8': fmtGB(zeroMemory(big, 8, 3).total / GB),
    'ch16-z70-s3-64': fmtGB(zeroMemory(big, 64, 3).total / GB),
  });
  // ----- the pipeline -----
  const p = 4;
  const at = (m) => {
    const sc = scheduleCounts(pipelineSchedule(p, m));
    return { frac: bubbleFraction(p, m), counted: sc.fraction, idle: sc.idle, total: sc.total, slots: 2 * (m + p - 1) };
  };
  const b1 = at(1), b4 = at(4), b16 = at(16);
  Object.assign(v, {
    'ch16-v-pp-p': String(p), 'ch16-pp-p-minus': String(p - 1),
    'ch16-pp-b1': pct(b1.frac), 'ch16-pp-b4': pct(b4.frac), 'ch16-pp-b16': pct(b16.frac),
    'ch16-pp-m4-slots': String(b4.slots), 'ch16-pp-m4-total': String(b4.total), 'ch16-pp-m4-idle': String(b4.idle), 'ch16-pp-m4-busy': String(b4.total - b4.idle),
    'ch16-pp-m4-count': pct(b4.counted), 'ch16-pp-m4-denom': String(4 + p - 1),
    'ch16-pp-m16-denom': String(16 + p - 1),
  });
  // ----- tensor parallelism: the real two-matrix block -----
  const tp = tensorParallelBlock({ n: 2, h: 16, seed: 7 });
  Object.assign(v, {
    'ch16-tp-t': String(tp.t), 'ch16-tp-d': String(tp.d), 'ch16-v-tp-h': String(tp.h), 'ch16-tp-n': String(tp.n),
    'ch16-tp-diff': sci(tp.maxDiff), 'ch16-tp-wrong': f2(tp.rowCutDiff), 'ch16-tp-hn': String(tp.h / tp.n),
  });
  // ----- online softmax: a worked example with four scores -----
  const steps = onlineSoftmaxSteps(OS_EXAMPLE);
  OS_EXAMPLE.forEach((s, j) => {
    v[`ch16-v-os-s${j}`] = mn(s);
    if (j !== 2) v[`ch16-os-m${j}`] = mn(steps[j].max);
    v[`ch16-os-l${j}`] = f3(steps[j].sum);
    if (j === 1 || j === 3) v[`ch16-os-r${j}`] = f3(steps[j].rescale);
  });
  const ord = ordinarySoftmax(OS_EXAMPLE);
  const run = runBlocks(OS_EXAMPLE, [1, 1, 1, 1], 2);
  ord.forEach((p2, j) => { v[`ch16-os-p${j}`] = f3(p2); });
  const merged = mergeBlockSummaries(OS_EXAMPLE, 2);
  const blk1 = (() => { // the second block alone: its own max and its own sum
    const sc = OS_EXAMPLE.slice(2); const m = Math.max(...sc);
    return { m, l: sc.reduce((a, s) => a + Math.exp(s - m), 0) };
  })();
  Object.assign(v, {
    'ch16-os-b0-m': mn(run.blocks[0].mAfter), 'ch16-os-b0-l': f3(run.blocks[0].sum),
    'ch16-os-b1-m': mn(blk1.m), 'ch16-os-b1-l': f3(blk1.l), 'ch16-os-b1-f': f3(run.blocks[1].rescale),
    'ch16-os-merge-m': mn(merged.max), 'ch16-os-merge-l': f3(merged.sum),
    'ch16-os-sum-check': f3(OS_EXAMPLE.reduce((a, s) => a + Math.exp(s - 5), 0)),
    'ch16-v-os-diff': sci(Math.max(...[1, 2].map((bs) => maxAbsDiff(runBlocks(OS_EXAMPLE, [1, 1, 1, 1], bs).probs, ord)))),
  });
  // ----- FlashAttention: the size of the score matrix of one head -----
  for (const [tag, T] of [['a', 4096], ['b', 32768]]) {
    const e = scoreEntries(T);
    v[`ch16-fa-T${tag}`] = fmtInt(T); v[`ch16-fa-e${tag}`] = fmtInt(e); v[`ch16-fa-size${tag}`] = sizeText(e * 2);
  }
  // ----- the router: a made-up token with four numbers and a seeded 4 x 4 router -----
  const { d, N, seed, x } = MOE_EXAMPLE;
  const router = makeRouter(d, N, seed, 0.9);
  const zl = routerLogits(x, router);
  const rn = routeToken(zl, 2, 'renorm');
  const rw = routeToken(zl, 2, 'raw');
  Object.assign(v, {
    'ch16-moe-N': String(N), 'ch16-moe-x': x.map((a) => mn(a)).join(', '),
    'ch16-moe-z': Array.from(zl).map((a) => mn(+a.toFixed(2))).join(', '),
    'ch16-moe-p': rn.probs.map((a) => f2(a)).join(', '),
    'ch16-moe-top0': String(rn.chosen[0]), 'ch16-moe-top1': String(rn.chosen[1]),
    'ch16-moe-g0': f2(rn.gates[0]), 'ch16-moe-g1': f2(rn.gates[1]), 'ch16-moe-gsum': f2(rn.gates[0] + rn.gates[1]),
    'ch16-moe-raw0': f2(rw.gates[0]), 'ch16-moe-raw1': f2(rw.gates[1]), 'ch16-moe-rawsum': f2(rw.gates[0] + rw.gates[1]),
    'ch16-moe-z-top0': mn(+zl[rn.chosen[0]].toFixed(2)), 'ch16-moe-z-top1': mn(+zl[rn.chosen[1]].toFixed(2)),
  });
  // the balance term: 8 tokens and 4 experts, all sent to expert 0, with the router giving it 0.7 of its probability; against an even router
  const uneven = loadStats(Array.from({ length: 8 }, () => ({ chosen: [0], probs: [0.7, 0.1, 0.1, 0.1] })), 4, 1);
  const even = loadStats(Array.from({ length: 8 }, (_, i) => ({ chosen: [i % 4], probs: [0.25, 0.25, 0.25, 0.25] })), 4, 1);
  Object.assign(v, { 'ch16-aux-uneven': f2(uneven.aux), 'ch16-aux-even': f2(even.aux), 'ch16-aux-alpha': '0.01' });
  return v;
}
