// Chapter 16, the arithmetic behind the parallelism pictures. DOM-free (it imports Node-safe engine code only), so
// test/ch16-cores.test.mjs runs it in Node and the page runs the same functions.
//
//  - ZeRO memory per GPU (Rajbhandari et al., 2019, section 5): the model states of mixed-precision training with Adam
//    take 2 + 2 + K bytes per parameter (fp16 parameters, fp16 gradients, K = 12 for the fp32 copy, momentum and variance).
//  - ZeRO communication per step, in multiples of the number of parameters (section 7).
//  - The GPipe-style pipeline schedule and its idle ("bubble") share.
//  - Tensor parallelism: the two-matrix block cut as Shoeybi et al. (2019) cut it, computed for real with the engine.
// Everything is counted from 0: GPUs, stages, micro-batches and blocks.

import { tensor, matmul, gelu, add, slice, makeRng, randn, noGrad } from '../../engine/index.js';

/** Bytes per parameter in the model states of mixed-precision Adam (the paper's 2 + 2 + K with K = 12). */
export const BYTES = { params: 2, grads: 2, opt: 12 };

/** What ZeRO shards at each stage (0 = ordinary data parallelism: nothing is sharded). */
export const SHARDED = [
  { params: false, grads: false, opt: false },
  { params: false, grads: false, opt: true },
  { params: false, grads: true, opt: true },
  { params: true, grads: true, opt: true },
];

/**
 * Model-state memory per GPU in bytes for `psi` parameters on `n` GPUs at ZeRO stage 0..3.
 * Stage 0: 16 psi. Stage 1: 4 psi + 12 psi / n. Stage 2: 2 psi + 14 psi / n. Stage 3: 16 psi / n.
 * Activations, temporary buffers and fragmentation are not counted (the paper treats them separately).
 */
export function zeroMemory(psi, n, stage) {
  const sh = SHARDED[stage];
  const part = (bytes, sharded) => (sharded ? (bytes * psi) / n : bytes * psi);
  const params = part(BYTES.params, sh.params);
  const grads = part(BYTES.grads, sh.grads);
  const opt = part(BYTES.opt, sh.opt);
  return { params, grads, opt, total: params + grads + opt };
}

/** Data moved per GPU in one training step, as a multiple of psi (section 7 of the paper): 2 for data parallelism, ZeRO stages 1 and 2; 3 for stage 3. */
export function zeroCommunication(stage) {
  return stage === 3 ? 3 : 2;
}

/** Idle share of a GPipe-style pipeline with p stages and m micro-batches when every stage takes the same time per micro-batch. */
export function bubbleFraction(p, m) {
  return (p - 1) / (m + p - 1);
}

/**
 * A GPipe-style schedule (the shape of Huang et al.'s figure 2c; the order of the backward micro-batches is our choice and does not change the idle count): every micro-batch goes forward through stages 0 .. p-1, then the
 * backward passes run from the last stage to the first. One time slot is one stage working on one micro-batch.
 * Forward: micro-batch i is on stage s in slot s + i. Backward: micro-batch i is on stage s in slot (m + p - 1) + (p - 1 - s) + (m - 1 - i).
 * Returns { p, m, slots, grid } where grid[s][t] is null (idle) or { kind: 'F' | 'B', mb }.
 */
export function pipelineSchedule(p, m) {
  const half = m + p - 1;
  const slots = 2 * half;
  const grid = Array.from({ length: p }, () => Array.from({ length: slots }, () => null));
  for (let s = 0; s < p; s++) {
    for (let i = 0; i < m; i++) {
      grid[s][s + i] = { kind: 'F', mb: i };
      grid[s][half + (p - 1 - s) + (m - 1 - i)] = { kind: 'B', mb: i };
    }
  }
  return { p, m, slots, grid };
}

/** Counts busy and idle cells of a schedule, over the first `upTo` slots (default all). */
export function scheduleCounts(sched, upTo = sched.slots) {
  let busy = 0, idle = 0;
  for (let s = 0; s < sched.p; s++) {
    for (let t = 0; t < upTo; t++) {
      if (sched.grid[s][t]) busy++; else idle++;
    }
  }
  return { busy, idle, total: busy + idle, fraction: busy + idle > 0 ? idle / (busy + idle) : 0 };
}

/** Is every dependency of the schedule respected? Returns a list of problems (empty when it is a valid pipeline). */
export function validateSchedule(sched) {
  const { p, m, grid } = sched;
  const where = new Map(); // `${kind}${stage}:${mb}` -> slot
  const problems = [];
  for (let s = 0; s < p; s++) {
    for (let t = 0; t < sched.slots; t++) {
      const c = grid[s][t];
      if (!c) continue;
      const key = `${c.kind}${s}:${c.mb}`;
      if (where.has(key)) problems.push(`${key} runs twice`);
      where.set(key, t);
    }
  }
  for (let s = 0; s < p; s++) {
    for (let i = 0; i < m; i++) {
      for (const k of ['F', 'B']) if (!where.has(`${k}${s}:${i}`)) problems.push(`${k}${s}:${i} is missing`);
    }
  }
  if (problems.length) return problems;
  for (let i = 0; i < m; i++) {
    for (let s = 1; s < p; s++) if (where.get(`F${s}:${i}`) <= where.get(`F${s - 1}:${i}`)) problems.push(`F${s}:${i} does not follow F${s - 1}:${i}`);
    if (where.get(`B${p - 1}:${i}`) <= where.get(`F${p - 1}:${i}`)) problems.push(`B${p - 1}:${i} does not follow its forward pass`);
    for (let s = p - 2; s >= 0; s--) if (where.get(`B${s}:${i}`) <= where.get(`B${s + 1}:${i}`)) problems.push(`B${s}:${i} does not follow B${s + 1}:${i}`);
  }
  return problems;
}

/** The share of the first half-way point for a slot count: forward ends at slot m + p - 1. */
export const forwardSlots = (p, m) => m + p - 1;

// ----- tensor parallelism: Y = GeLU(X A) B, with A cut into column blocks and B into row blocks -----

/**
 * Computes the two-matrix block Y = GeLU(X A) B for real with the engine, once on one GPU and once cut over n GPUs
 * the way Shoeybi et al. cut it: GPU g keeps the column block g of A and the row block g of B. It returns both results
 * and the largest difference between them. (The engine uses 32-bit numbers by default, so the difference is rounding.)
 * X is [t, d], A is [d, h], B is [h, d]; h must be divisible by n.
 */
export function tensorParallelBlock({ t = 3, d = 8, h = 16, n = 2, seed = 7 } = {}) {
  if (h % n !== 0) throw new Error(`tensorParallelBlock: h = ${h} cannot be cut into ${n} equal blocks`);
  const rng = makeRng(seed);
  return noGrad(() => {
    const X = randn([t, d], rng, 1);
    const A = randn([d, h], rng, 0.5);
    const B = randn([h, d], rng, 0.5);
    const whole = matmul(gelu(matmul(X, A)), B);
    const w = h / n;
    let partial = null;
    const parts = [];
    for (let g = 0; g < n; g++) {
      const Ag = slice(A, 1, g * w, (g + 1) * w); // columns g*w .. (g+1)*w - 1 of A
      const Bg = slice(B, 0, g * w, (g + 1) * w); // the matching rows of B
      const Yg = matmul(gelu(matmul(X, Ag)), Bg); // GeLU acts on this GPU's hidden units alone
      parts.push(Yg);
      partial = partial ? add(partial, Yg) : Yg; // the all-reduce: add the partial results
    }
    let maxDiff = 0;
    for (let i = 0; i < whole.data.length; i++) maxDiff = Math.max(maxDiff, Math.abs(whole.data[i] - partial.data[i]));
    // A split of the first matrix by rows instead (cutting the sum before GeLU) does not give the same answer:
    const rowCut = (() => {
      const wd = d / n;
      if (!Number.isInteger(wd)) return null;
      let pre = null;
      for (let g = 0; g < n; g++) {
        const Xg = slice(X, 1, g * wd, (g + 1) * wd);
        const Ag = slice(A, 0, g * wd, (g + 1) * wd);
        const Gg = gelu(matmul(Xg, Ag)); // GeLU applied to a partial sum
        pre = pre ? add(pre, Gg) : Gg;
      }
      const wrong = matmul(pre, B);
      let md = 0;
      for (let i = 0; i < whole.data.length; i++) md = Math.max(md, Math.abs(whole.data[i] - wrong.data[i]));
      return md;
    })();
    return { whole: Array.from(whole.data), combined: Array.from(partial.data), parts: parts.map((q) => Array.from(q.data)), maxDiff, rowCutDiff: rowCut, t, d, h, n };
  });
}

/** The tiles of the FlashAttention loops (Dao et al., Algorithm 1): outer loop over the K/V blocks j, inner loop over the Q blocks i. */
export function flashTiles(tr, tc) {
  const order = [];
  for (let j = 0; j < tc; j++) for (let i = 0; i < tr; i++) order.push({ i, j });
  return order;
}

/** Entries of the score matrix of one head: T x T. */
export const scoreEntries = (T) => T * T;
