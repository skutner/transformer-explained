// Runs the demo model on a text one token at a time, twice: with the KV cache and without it.
// For every step it keeps the multiply-adds in matrix products, counted from the engine's tape (so they are what the
// engine really did), and the difference between the two sets of logits. counts.js has the formulas; __check compares both.

import { record, noGrad } from '../../engine/index.js';
import { passWork, sizesOf, GROUPS } from './counts.js';

/** Which group a matrix product belongs to, from the module path the engine records. */
export function groupOf(path) {
  if (/\.attn\.[kv]$/.test(path)) return 'kv';        // block0.attn.k, block0.attn.v: the key and value projections
  if (/^block\d+\.attn$/.test(path)) return 'attn';   // scores Q K^T and the mix with V
  if (path === 'lm_head') return 'head';              // the output layer
  return 'rest';                                      // queries, output projection and MLP
}

/** Run fn on the tape and add up the multiply-adds of every matrix product: output size times the length of the inner sum. */
export function measureWork(fn) {
  const { result, tape } = record(() => noGrad(fn));
  const byId = new Map(tape.nodes.map((n) => [n.id, n]));
  const work = { kv: 0, attn: 0, rest: 0, head: 0, total: 0 };
  for (const n of tape.nodes) {
    if (n.op !== 'matmul') continue;
    const a = byId.get(n.inputs[0]);
    const macs = n.tensor.size * a.shape[a.shape.length - 1];
    work[groupOf(n.path)] += macs;
    work.total += macs;
  }
  return { result, work };
}

const argmax = (row) => { let b = 0; for (let i = 1; i < row.length; i++) if (row[i] > row[b]) b = i; return b; };

/**
 * The trace of a text: ids and pieces (at most contextLength tokens), and for every step t (1-based: the text has t tokens)
 * the measured work with and without the cache, the largest logit difference over the last row, and the top guess.
 */
export function buildTrace(model, tok, text) {
  const cfg = model.config;
  const V = cfg.vocabSize;
  let ids = tok.encode(text);
  const cut = Math.max(0, ids.length - cfg.contextLength);
  if (cut > 0) ids = ids.subarray(0, cfg.contextLength);
  if (ids.length === 0) return null;
  const s = sizesOf(cfg);
  const cache = model.createCache();
  const steps = [];
  const mismatches = [];
  let maxDiff = 0;
  for (let t = 1; t <= ids.length; t++) {
    const withCache = measureWork(() => model.forward(ids.subarray(t - 1, t), 1, 1, { cache }));
    const without = measureWork(() => model.forward(ids.subarray(0, t), 1, t));
    const a = withCache.result.data.subarray(0, V);
    const b = without.result.data.subarray((t - 1) * V, t * V);
    let diff = 0;
    for (let j = 0; j < V; j++) diff = Math.max(diff, Math.abs(a[j] - b[j]));
    maxDiff = Math.max(maxDiff, diff);
    const fCache = passWork(s, 1, t), fFull = passWork(s, t, t);
    for (const k of [...GROUPS, 'total']) {
      if (fCache[k] !== withCache.work[k]) mismatches.push(`step ${t}, with cache, ${k}: formula ${fCache[k]}, engine ${withCache.work[k]}`);
      if (fFull[k] !== without.work[k]) mismatches.push(`step ${t}, without cache, ${k}: formula ${fFull[k]}, engine ${without.work[k]}`);
    }
    const guess = argmax(a);
    steps.push({ t, withCache: withCache.work, without: without.work, diff, guess, sameGuess: guess === argmax(b), cacheLength: cache.length });
  }
  return { ids, pieces: Array.from(ids, (id) => tok.vocab[id]), cut, steps, maxDiff, mismatches, cache, s };
}

/** Numbers held by a cache, counted from its arrays, and their size in bytes. */
export function cacheSize(cache) {
  let numbers = 0, bytes = 0, tokens = cache.length;
  for (const l of cache.layers) {
    if (!l.k) continue;
    numbers += l.k.size + l.v.size;
    bytes += l.k.data.byteLength + l.v.data.byteLength;
  }
  return { numbers, bytes, tokens };
}

/**
 * Do the keys and values of the first n tokens change when more tokens follow? Compare the cache after n tokens with the first n
 * columns of the cache after all tokens. Returns the largest absolute difference over every layer, key and value.
 */
export function keyStability(model, ids, n) {
  const small = model.createCache(), full = model.createCache();
  noGrad(() => {
    model.forward(ids.subarray(0, n), 1, n, { cache: small });
    model.forward(ids, 1, ids.length, { cache: full });
  });
  let worst = 0;
  for (let l = 0; l < small.layers.length; l++) {
    for (const key of ['k', 'v']) {
      const a = small.layers[l][key], b = full.layers[l][key]; // [1, n_kv, T, dh]
      const [, H, Ta, dh] = a.shape, Tb = b.shape[2];
      for (let h = 0; h < H; h++) for (let i = 0; i < n; i++) for (let j = 0; j < dh; j++) {
        worst = Math.max(worst, Math.abs(a.data[(h * Ta + i) * dh + j] - b.data[(h * Tb + i) * dh + j]));
      }
    }
  }
  return worst;
}
