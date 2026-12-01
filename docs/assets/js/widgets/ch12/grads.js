// Chapter 12, mixed precision: real numbers from the demo model. DOM-free.
//   - demoNumbers(model, tokenizer): the weights, and the gradients of the loss on one sentence ("The cat sat on the
//     mat."), computed by the engine in 32-bit numbers.
//   - lossScaleStats(numbers, k): what rounding the gradients to 16 bits does when the loss was multiplied by 2^k first.
//
// A real fp16 run rounds every number inside the backward pass. Here the gradients are computed in 32 bits and the
// finished numbers are rounded afterwards, so the counts are what it does to *these* numbers, not a replay of a run.

import { makeRng } from '../../engine/index.js';
import { facts, FORMATS } from './formats.js';

export const SENTENCE = 'The cat sat on the mat.';
export const EXP_LO = -44; // the histogram's first bin: gradient magnitudes in [2^-44, 2^-43)
export const EXP_HI = 24;

/**
 * Run the loss on the sentence, collect the numbers, and clear the gradients again.
 * Returns { tokens, loss, total, zeros, mags (sorted magnitudes of the non-zero gradients), counts (per exponent),
 *           weights: [{label, value}], grads: [{label, value}], largest, smallest }.
 */
export function demoNumbers(model, tokenizer, sentence = SENTENCE) {
  const ids = tokenizer.encode(sentence);
  const T = ids.length - 1;
  const x = Int32Array.from(ids.subarray(0, T)), y = Int32Array.from(ids.subarray(1));
  model.zeroGrad();
  const loss = model.loss(x, y, 1, T);
  loss.backward();
  const params = model.parameters();
  const mags = [];
  let total = 0, zeros = 0, zerosInEmbedding = 0;
  for (const { name, tensor } of params) {
    const g = tensor.grad;
    for (let i = 0; i < g.length; i++) {
      total++;
      if (g[i] === 0) { zeros++; if (name === 'wte.weight') zerosInEmbedding++; } else mags.push(Math.abs(g[i]));
    }
  }
  const sorted = Float64Array.from(mags).sort();
  // a fixed, seeded set of examples to step through
  const rng = makeRng(12);
  const pick = (what) => {
    const out = [];
    let guard = 0;
    while (out.length < 24 && guard++ < 5000) {
      const p = params[rng.int(params.length)];
      const arr = what === 'w' ? p.tensor.data : p.tensor.grad;
      const i = rng.int(arr.length);
      if (arr[i] !== 0) out.push({ label: `${p.name}[${i}]`, value: arr[i] });
    }
    return out;
  };
  const weights = pick('w');
  const grads = pick('g');
  let largest = null, smallest = null;
  for (const p of params) {
    const g = p.tensor.grad;
    for (let i = 0; i < g.length; i++) {
      const a = Math.abs(g[i]);
      if (a === 0) continue;
      if (!largest || a > Math.abs(largest.value)) largest = { label: `${p.name}[${i}]`, value: g[i] };
      if (!smallest || a < Math.abs(smallest.value)) smallest = { label: `${p.name}[${i}]`, value: g[i] };
    }
  }
  const counts = new Map();
  for (const m of sorted) {
    const e = Math.floor(Math.log2(m));
    counts.set(e, (counts.get(e) || 0) + 1);
  }
  const result = { tokens: ids.length, targets: T, loss: loss.item(), total, zeros, zerosInEmbedding, nonzero: sorted.length, mags: sorted, counts, weights, grads, largest, smallest, sentence };
  model.zeroGrad();
  return result;
}

/** How many of the sorted numbers are <= v. */
function countAtMost(sorted, v) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const mid = (lo + hi) >>> 1; if (sorted[mid] <= v) lo = mid + 1; else hi = mid; }
  return lo;
}
/** How many of the sorted numbers are < v. */
function countBelow(sorted, v) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const mid = (lo + hi) >>> 1; if (sorted[mid] < v) lo = mid + 1; else hi = mid; }
  return lo;
}

/**
 * Counts for the loss multiplied by 2^k (the gradients are then 2^k times as large; the scale is a power of two, so
 * the multiplication itself is exact). For each 16-bit format: how many non-zero gradients round to 0, how many round to
 * Infinity. The thresholds are the format's own (facts()): a number rounds to 0 when it is at most half the smallest
 * subnormal number (a tie goes to the even neighbour, 0), and to Infinity when it reaches `overflowAt`.
 */
export function lossScaleStats(numbers, k) {
  const S = 2 ** k;
  const n = numbers.nonzero;
  const out = { k, scale: S, n, max: numbers.mags[n - 1] * S };
  for (const id of ['fp16', 'bf16']) {
    const f = facts(id);
    const lost = countAtMost(numbers.mags, f.flushBelow / S);
    const over = n - countBelow(numbers.mags, f.overflowAt / S);
    out[id] = { lost, over, kept: n - lost - over };
  }
  return out;
}

/** Bars for the histogram: for each exponent e (of the scaled magnitude), the count and what fp16 does to it. */
export function histogram(numbers, k) {
  const f = facts('fp16');
  const bins = [];
  for (let e = EXP_LO; e <= EXP_HI; e++) {
    const count = numbers.counts.get(e - k) || 0; // a gradient with exponent e - k has exponent e after scaling
    let kind;
    if (e < f.minExp - FORMATS.fp16.mant - 1) kind = 'lost'; // below 2^-25 (half the smallest subnormal): rounds to 0
    else if (e < f.minExp) kind = 'subnormal'; // 2^-25 .. 2^-14: kept, with fewer digits
    else if (e <= f.maxExp) kind = 'normal';
    else kind = 'overflow';
    bins.push({ e, count, kind });
  }
  return bins;
}
