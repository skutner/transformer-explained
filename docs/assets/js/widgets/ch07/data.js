// Chapter 7: everything the widgets and the prose numbers need, computed with the engine. DOM-free.
//   - decompose(): the residual stream of the demo model for the running example, taken from the engine's tape;
//   - normalize(): LayerNorm and RMSNorm of a small vector, using the engine's own ops;
//   - toyGradients(): a made-up deep stack with and without the skip connection, for the gradient demonstration.

import {
  record, tensor, ones, zeros, randn, makeRng, noGrad, layernorm, rmsnorm, matmul, tanh, add, sum,
} from '../../engine/index.js';

export const SENTENCE = 'The cat sat on the mat.';

// ---------------------------------------------------------------- the residual stream of the demo model

const rowOf = (t, p, d) => t.data.subarray(p * d, (p + 1) * d);
const lengthOf = (v) => { let s = 0; for (let j = 0; j < v.length; j++) s += v[j] * v[j]; return Math.sqrt(s); };
const dotOf = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; };

/**
 * Run the demo model on `text` with the tape on, and read the stream from it. The tape lists every tensor in the
 * order it was made, with the module path ("block0", "block1", ...). In a pre-norm block the two `add` nodes with the
 * path `block<i>` are exactly "stream + attention output" and "stream + MLP output", so no ids or positions are assumed.
 *
 * Returns { ids, pieces, d, nLayers, tokens: [{ piece, id, stages: [...], hidden }] , maxSumError }.
 * Each stage: { kind: 'embed' | 'attn' | 'mlp', layer, addedLength, streamLength, cosine }
 *   - the first stage is the embedding (addedLength = streamLength, no cosine);
 *   - `cosine` is the cosine between the added vector and the stream it was added to.
 */
export function decompose(model, tok, text = SENTENCE) {
  const c = model.config;
  if (c.normPlacement !== 'pre') throw new Error('decompose: the demo model is expected to be pre-norm');
  const ids = tok.encode(text);
  const T = ids.length;
  const d = c.dModel;
  const { tape } = record(() => model.forward(ids, 1, T));
  const byId = new Map(tape.nodes.map((n) => [n.id, n]));
  const adds = [];
  for (let i = 0; i < c.nLayers; i++) {
    const two = tape.nodes.filter((n) => n.op === 'add' && n.path === `block${i}`);
    if (two.length !== 2) throw new Error(`decompose: block${i} has ${two.length} add nodes on the tape, expected 2`);
    adds.push(...two);
  }
  const start = byId.get(adds[0].inputs[0]).tensor; // the stream the first block reads: the embeddings
  const tokens = [];
  let maxSumError = 0;
  for (let p = 0; p < T; p++) {
    const x0 = rowOf(start, p, d);
    const stages = [{ kind: 'embed', layer: -1, addedLength: lengthOf(x0), streamLength: lengthOf(x0), cosine: null }];
    const sum = Float64Array.from(x0);
    adds.forEach((node, k) => {
      const before = rowOf(byId.get(node.inputs[0]).tensor, p, d);
      const added = rowOf(byId.get(node.inputs[1]).tensor, p, d);
      const after = rowOf(node.tensor, p, d);
      for (let j = 0; j < d; j++) sum[j] += added[j];
      stages.push({
        kind: k % 2 === 0 ? 'attn' : 'mlp', layer: Math.floor(k / 2),
        addedLength: lengthOf(added), streamLength: lengthOf(after),
        cosine: dotOf(added, before) / ((lengthOf(added) * lengthOf(before)) || 1),
      });
    });
    const hidden = rowOf(adds[adds.length - 1].tensor, p, d);
    for (let j = 0; j < d; j++) maxSumError = Math.max(maxSumError, Math.abs(sum[j] - hidden[j]));
    tokens.push({ id: ids[p], piece: tok.vocab[ids[p]], stages, hidden: Float64Array.from(hidden) });
  }
  return { ids: Array.from(ids), d, nLayers: c.nLayers, tokens, maxSumError };
}

// ---------------------------------------------------------------- LayerNorm and RMSNorm of a small vector

export const NORM_EPS = 1e-5; // the engine's default; the demo model's own value is in its config

/** Mean, population variance and root mean square of a plain array (float64, for display). */
export function stats(x) {
  const n = x.length;
  let mean = 0, sq = 0;
  for (const v of x) { mean += v; sq += v * v; }
  mean /= n; sq /= n;
  return { mean, variance: sq - mean * mean < 0 ? 0 : sq - mean * mean, std: Math.sqrt(Math.max(0, sq - mean * mean)), rms: Math.sqrt(sq) };
}

/** LayerNorm and RMSNorm of x with gain 1 and bias 0, computed by the engine's ops. */
export function normalize(x, eps = NORM_EPS) {
  const n = x.length;
  return noGrad(() => {
    const t = tensor(Float32Array.from(x), [1, n]);
    const ln = layernorm(t, ones([n]), zeros([n]), eps);
    const rms = rmsnorm(t, ones([n]), eps);
    return { ln: Array.from(ln.data), rms: Array.from(rms.data) };
  });
}

/** A fixed, readable starting vector of n numbers (drawn from a seeded generator, rounded to 0.1). */
export function startVector(n = 6, seed = 7) {
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => Math.round(rng.normal() * 1.2 * 10) / 10);
}

// ---------------------------------------------------------------- the gradient demonstration (a made-up stack)

/**
 * `layers` identical-looking layers y = tanh(x W) with small random W (std scale/sqrt(d)). One stack passes x straight
 * through the layers ("plain"), the other adds the input back, x + tanh(x W) ("residual"). Returns the length of the
 * gradient of the sum of the output numbers with respect to the input: how strongly the input still reaches the end.
 */
export function toyGradients({ d = 16, layers = 12, scale = 0.5, seed = 5 } = {}) {
  const run = (residual) => {
    const rng = makeRng(seed);
    const x0 = randn([1, d], rng, 1, { requiresGrad: true });
    let x = x0;
    for (let i = 0; i < layers; i++) {
      const W = randn([d, d], rng, scale / Math.sqrt(d));
      const f = tanh(matmul(x, W));
      x = residual ? add(x, f) : f;
    }
    sum(x).backward();
    return lengthOf(x0.grad);
  };
  return { d, layers, scale, plain: run(false), residual: run(true) };
}
