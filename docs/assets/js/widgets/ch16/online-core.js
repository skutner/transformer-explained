// Chapter 16, online softmax by blocks. DOM-free. The element-by-element running maximum and sum come from the engine
// (onlineSoftmaxSteps); this module groups them into blocks, adds the block merge rule of FlashAttention (Dao et al., 2022,
// Algorithm 1 line 11) as a separate computation to check against, and carries a running attention output as FlashAttention does.
// Elements are counted from 0. A masked score is -Infinity.

import { onlineSoftmaxSteps, onlineSoftmax, softmax, tensor, makeRng } from '../../engine/index.js';

/** The ordinary softmax of a row (engine op), as a plain array. All -Infinity gives all zeros. */
export function ordinarySoftmax(scores) {
  return Array.from(softmax(tensor(Array.from(scores), [scores.length])).data);
}

/**
 * Process `scores` (and, for attention, `values`, one number per score) block by block.
 * Returns { blocks, probs, probsEngine, output, ... } (probs from the block merge rule, probsEngine from the engine's element-wise onlineSoftmax) where every block is
 *   { index, start, end, blockMax, mBefore, mAfter, rescale, sum, out, newMax, init }
 * `mBefore`, `mAfter` and `sum` are the engine's running state at the block's last element. `rescale` is exp(mBefore - mAfter), the
 * factor the old sum and output are multiplied by (null while there is no finite maximum yet: nothing to rescale).
 * `out` is the running output u / sum after the block, with u = u * rescale + sum_j exp(s_j - mAfter) v_j.
 */
export function runBlocks(scores, values, blockSize) {
  const n = scores.length;
  const steps = onlineSoftmaxSteps(Array.from(scores));
  const blocks = [];
  let mBefore = -Infinity;
  let u = 0;
  for (let b = 0, start = 0; start < n; b++, start += blockSize) {
    const end = Math.min(n, start + blockSize);
    const last = steps[end - 1];
    const mAfter = last.max;
    const sum = last.sum;
    let blockMax = -Infinity;
    for (let j = start; j < end; j++) if (scores[j] > blockMax) blockMax = scores[j];
    const init = mBefore === -Infinity;
    const rescale = init ? null : Math.exp(mBefore - mAfter);
    if (mAfter !== -Infinity) {
      u = init ? 0 : u * rescale;
      for (let j = start; j < end; j++) if (scores[j] !== -Infinity) u += Math.exp(scores[j] - mAfter) * values[j];
    }
    blocks.push({
      index: b, start, end, blockMax, mBefore, mAfter, rescale, sum,
      newMax: !init && mAfter > mBefore, init: init && mAfter !== -Infinity,
      out: sum > 0 ? u / sum : 0,
    });
    mBefore = mAfter;
  }
  const finalState = blocks.length ? blocks[blocks.length - 1] : { mAfter: -Infinity, sum: 0, out: 0 };
  // The weights from the block path: exp(s - m) / l with the m and l of the block-merge rule (separate code from the engine's running state).
  const merged = mergeBlockSummaries(scores, blockSize);
  const probs = Array.from(scores, (s) => (s === -Infinity || merged.sum === 0 ? 0 : Math.exp(s - merged.max) / merged.sum));
  const probsEngine = Array.from(onlineSoftmax(Float64Array.from(scores)));
  return { blocks, steps, probs, probsEngine, output: finalState.out, max: finalState.mAfter, sum: finalState.sum };
}

/**
 * The merge rule of FlashAttention (Algorithm 1, line 11), written separately from the engine: each block is summarised alone as
 * (its own max, its own sum of exp(s - its max)), then the summaries are merged left to right:
 *   m_new = max(m, m_block);  l_new = exp(m - m_new) l + exp(m_block - m_new) l_block.
 * Returns { max, sum }. Used to check that the engine's running state is the same quantity.
 */
export function mergeBlockSummaries(scores, blockSize) {
  let m = -Infinity, l = 0;
  for (let start = 0; start < scores.length; start += blockSize) {
    let bm = -Infinity;
    for (let j = start; j < Math.min(scores.length, start + blockSize); j++) bm = Math.max(bm, scores[j]);
    let bl = 0;
    if (bm !== -Infinity) for (let j = start; j < Math.min(scores.length, start + blockSize); j++) bl += Math.exp(scores[j] - bm);
    const mNew = Math.max(m, bm);
    if (mNew === -Infinity) continue;
    l = (m === -Infinity ? 0 : Math.exp(m - mNew) * l) + (bm === -Infinity ? 0 : Math.exp(bm - mNew) * bl);
    m = mNew;
  }
  return { max: m, sum: l };
}

/** The attention output sum_j softmax(s)_j v_j computed the ordinary way (all scores at once). */
export function ordinaryOutput(scores, values) {
  const p = ordinarySoftmax(scores);
  let o = 0;
  for (let j = 0; j < p.length; j++) o += p[j] * values[j];
  return o;
}

export const maxAbsDiff = (a, b) => {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
};

/** The rows the widget offers. All values are made by a seeded generator, scores rounded to one decimal so that a reader can redo the sums. */
export const ROWS = ['random', 'late', 'masked'];
export const ROW_LENGTH = 12;

export function makeRow(kind, seed = 1, length = ROW_LENGTH) {
  const rng = makeRng(seed * 7919 + kind.length);
  const r1 = (x) => Math.round(x * 10) / 10;
  const scores = Array.from({ length }, () => r1((rng.next() * 2 - 1) * 2));
  const values = Array.from({ length }, () => r1((rng.next() * 2 - 1) * 3));
  if (kind === 'late') {
    // the largest score arrives in the last third: every earlier running sum has to be rescaled once the maximum jumps
    const at = length - 3 + (seed % 2);
    scores[at] = r1(5 + rng.next() * 2);
    for (let j = 0; j < Math.floor(length / 2); j++) scores[j] = Math.min(scores[j], 1.5);
  } else if (kind === 'masked') {
    // a causal-mask row: the query is at position q and cannot see the later positions
    const q = Math.floor(length / 2) + (seed % 3);
    for (let j = q + 1; j < length; j++) scores[j] = -Infinity;
  }
  return { scores, values };
}
