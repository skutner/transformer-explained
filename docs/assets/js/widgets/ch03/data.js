// Chapter 3 (Attention): every number the widgets and the prose show. DOM-free, so Node tests can import it.
//
//  1. buildExample(): one small attention head built with the engine's own ops (random weights from a fixed seed,
//     rounded to one decimal so that every product in the worked example can be redone by hand).
//  2. attendRow(): the five stages of the step-through for one query token.
//  3. scaleStudy(): why attention divides by the square root of d_k, measured on random vectors.
//  4. headFindings(): what the demo model's heads do in "The cat sat on the mat."-like sentences, measured.

import { makeRng, randn, matmul, transpose, mulScalar, causalMask, softmax, tensor } from '../../engine/index.js';
import { attentionMaps, nextToken, tokens, softmaxArray } from '../../model/inspect.js';
import { generateCorpus } from '../../model/corpus.js';

export const RUNNING_TEXT = 'The cat sat on the mat.';
export const DEFAULT_QUERY = 2; // "sat"
export const EXAMPLE = Object.freeze({ seed: 1, d: 4, dk: 4, xStd: 1, wStd: 0.5 });

/** Printable form of a token piece: a leading space becomes the visible-space mark ␣. */
export function pieceLabel(piece) {
  if (piece === ' ') return '␣';
  if (piece === '\n') return '↵';
  if (piece.length === 1 && piece.charCodeAt(0) < 32) return `<0x${piece.charCodeAt(0).toString(16).toUpperCase().padStart(2, '0')}>`;
  return piece.startsWith(' ') ? '␣' + piece.slice(1) : piece;
}

/** Signed number with the typographic minus. "−0.00" is shown as "0.00". */
export function fx(v, digits = 2) {
  if (v === -Infinity) return '−∞';
  if (v === Infinity) return '∞';
  if (!Number.isFinite(v)) return '–';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? '−' + s : s;
}

const rows = (t) => {
  const [r, c] = t.shape;
  return Array.from({ length: r }, (_, i) => Array.from(t.data.subarray(i * c, (i + 1) * c)));
};
const round1 = (t) => {
  for (let i = 0; i < t.data.length; i++) t.data[i] = Math.round(t.data[i] * 10) / 10 || 0;
  return t;
};

/**
 * The small example: X [T,d] (one made-up row per token of the running example), three weight matrices [d,dk],
 * and Q, K, V and the scores computed with the engine. Rounding X and the weights to one decimal makes Q, K and V
 * exact to two decimals, so a reader can redo every dot product.
 */
export function buildExample(tok) {
  const { seed, d, dk, xStd, wStd } = EXAMPLE;
  const { ids, pieces } = tokens(tok, RUNNING_TEXT);
  const T = ids.length;
  const rng = makeRng(seed);
  const X = round1(randn([T, d], rng, xStd));
  const Wq = round1(randn([d, dk], rng, wStd));
  const Wk = round1(randn([d, dk], rng, wStd));
  const Wv = round1(randn([d, dk], rng, wStd));
  const Q = matmul(X, Wq), K = matmul(X, Wk), V = matmul(X, Wv);
  const raw = matmul(Q, transpose(K, 0, 1)); // [T,T]: every query against every key
  const ex = {
    ids: Array.from(ids), pieces, labels: pieces.map(pieceLabel), T, d, dk, sqrtDk: Math.sqrt(dk), seed,
    tensors: { X, Wq, Wk, Wv, Q, K, V, raw },
    X: rows(X), Wq: rows(Wq), Wk: rows(Wk), Wv: rows(Wv), Q: rows(Q), K: rows(K), V: rows(V), raw: rows(raw),
    cache: new Map(),
  };
  return ex;
}

/** Attention weights and outputs for every query, with the scaled scores multiplied by `mult` (1 = real attention). */
function full(ex, mult) {
  const key = String(mult);
  if (ex.cache.has(key)) return ex.cache.get(key);
  const { raw, V } = ex.tensors;
  const scaled = mulScalar(raw, mult / ex.sqrtDk);
  const masked = causalMask(scaled);
  const A = softmax(masked);
  const O = matmul(A, V);
  const out = { A: rows(A), O: rows(O), masked: rows(masked) };
  ex.cache.set(key, out);
  return out;
}

/**
 * Every stage of the step-through for query token i. `mult` multiplies the scaled scores (the slider).
 * scores[j], scaled[j], masked[j] (−Infinity for j > i), weights[j], contrib[j][k] = weights[j] * V[j][k] and
 * out[k] = the sum of contrib[j][k] over j.
 */
export function attendRow(ex, i, mult = 1) {
  const { A, O, masked } = full(ex, mult);
  const scores = ex.raw[i].slice();
  const scaled = scores.map((s) => s / ex.sqrtDk);
  const weights = A[i].slice();
  const contrib = weights.map((w, j) => ex.V[j].map((v) => w * v));
  const sum = Array.from({ length: ex.dk }, (_, k) => contrib.reduce((s, c) => s + c[k], 0));
  return { i, mult, scores, scaled, masked: masked[i].slice(), weights, contrib, sum, out: O[i].slice(), max: Math.max(...weights) };
}

/** The dot product of query i and key j written out term by term, for the worked example. */
export function dotTerms(ex, i, j) {
  return ex.Q[i].map((q, k) => q * ex.K[j][k]);
}

// ---------------------------------------------------------------------------------------------------------------
// Why divide by the square root of d_k?
// ---------------------------------------------------------------------------------------------------------------

export const SCALE_DKS = Object.freeze([4, 16, 64, 256, 1024]);

/**
 * For each d_k: draw random queries and keys whose numbers are independent, mean 0, variance 1 (the assumption of the
 * paper's footnote), take their dot products, and measure the spread of the dot products (their standard deviation)
 * and the average largest softmax weight among `keys` scores, with and without the division by sqrt(d_k).
 */
export function scaleStudy({ dks = SCALE_DKS, trials = 300, keys = 7, seed = 3 } = {}) {
  return dks.map((dk) => {
    const rng = makeRng(seed + dk);
    let n = 0, sumSq = 0, sumSqScaled = 0, maxRaw = 0, maxScaled = 0;
    const root = Math.sqrt(dk);
    for (let t = 0; t < trials; t++) {
      const q = new Float64Array(dk);
      for (let k = 0; k < dk; k++) q[k] = rng.normal();
      const raw = new Float64Array(keys);
      for (let j = 0; j < keys; j++) {
        let dot = 0;
        for (let k = 0; k < dk; k++) dot += q[k] * rng.normal();
        raw[j] = dot;
        sumSq += dot * dot; sumSqScaled += (dot / root) * (dot / root); n++;
      }
      maxRaw += Math.max(...softmaxArray(raw));
      maxScaled += Math.max(...softmaxArray(raw.map((v) => v / root)));
    }
    return { dk, n, keys, std: Math.sqrt(sumSq / n), stdScaled: Math.sqrt(sumSqScaled / n), maxRaw: maxRaw / trials, maxScaled: maxScaled / trials };
  });
}

/** One draw of `keys` random scores for the d_k picker: returns the raw and the scaled scores and their softmax weights. */
export function scaleDraw(dk, { keys = 7, seed = 5 } = {}) {
  const rng = makeRng(seed + dk * 7);
  const q = Float64Array.from({ length: dk }, () => rng.normal());
  const raw = Array.from({ length: keys }, () => {
    let dot = 0;
    for (let k = 0; k < dk; k++) dot += q[k] * rng.normal();
    return dot;
  });
  const scaled = raw.map((v) => v / Math.sqrt(dk));
  return { dk, raw, scaled, rawWeights: Array.from(softmaxArray(raw)), scaledWeights: Array.from(softmaxArray(scaled)) };
}

// ---------------------------------------------------------------------------------------------------------------
// What the demo model's heads do
// ---------------------------------------------------------------------------------------------------------------

// rows used for the "how sharp are the other rows" average: from the third token on, without the row of the choice (position 4)
const ROW_MAX_ROWS = [2, 3, 5, 6];
// The animals that have a favourite surface in the training text (corpus.js, favouriteSurface): the surface follows the
// animal, with probability 0.75, and does not depend on the verb.
const FAVOURITE = Object.freeze({ cat: 'mat', dog: 'rug', bird: 'roof', mouse: 'box' });
const REST_PARTS = /^The (\w+) (sat|slept|lay|stood) on the (\w+)\.$/;

/**
 * Run fn() with some heads of one layer switched off: the rows of the output projection W_O that belong to those heads
 * are set to 0 (Linear stores [in, out], so rows h*hd to (h+1)*hd belong to head h), and always put back afterwards.
 * The same method as chapter 4's withoutHeads.
 */
export function withoutHeads(model, layer, heads, fn) {
  const attn = model.blocks[layer].attn;
  const W = attn.o.weight;
  const cols = W.shape[1], hd = attn.headDim;
  const saved = heads.map((h) => W.data.slice(h * hd * cols, (h + 1) * hd * cols));
  try {
    for (const h of heads) W.data.fill(0, h * hd * cols, (h + 1) * hd * cols);
    return fn();
  } finally {
    heads.forEach((h, i) => W.data.set(saved[i], h * hd * cols));
  }
}

/** The average probability the model gives to the animal's favourite surface at `␣the`, for the sentences whose animal has one. */
function favouriteProbability(model, tok, lines) {
  let sum = 0, n = 0;
  for (const line of lines) {
    const m = line.match(REST_PARTS);
    const fav = m && FAVOURITE[m[1]];
    if (!fav) continue;
    const ids = tok.encode(' ' + fav);
    if (ids.length !== 1) continue;
    const prefix = line.slice(0, line.lastIndexOf(' '));
    sum += nextToken(model, tok, prefix, { k: 1 }).probs[ids[0]];
    n++;
  }
  return { p: sum / n, n };
}

const REST = /^The \w+ (sat|slept|lay|stood) on the \w+\.$/;

/**
 * Measure the demo model on sentences of the shape "The ANIMAL VERB on the SURFACE." taken from the generator of the
 * training text (English only, other seed, duplicates removed). At the token before the surface (`␣the`, position 4)
 * we read, for every head, the weight on the animal (position 1), the verb (2) and `␣on` (3).
 * Returns { n, stats[layer][head] = { animal, verb, on: { mean, min } }, rowMax[layer][head], evenMax, ablation }.
 * (`verb` is the token two places back from `␣the`, which in these sentences is the verb.)
 */
export function headFindings(model, tok, { sentences = 1500, seed = 7 } = {}) {
  const text = generateCorpus({ sentences, seed, languages: ['en'] });
  const lines = [...new Set(text.trim().split('\n').filter((l) => REST.test(l)))];
  const L = model.blocks.length, H = model.config.nHeads;
  const acc = Array.from({ length: L }, () => Array.from({ length: H }, () => ({ animal: [], verb: [], on: [], rowMax: [] })));
  let n = 0;
  for (const line of lines) {
    const { pieces, maps } = attentionMaps(model, tok, line);
    if (pieces.length !== 7) continue;
    n++;
    maps.forEach((heads, l) => heads.forEach((m, h) => {
      acc[l][h].animal.push(m[4][1]); acc[l][h].verb.push(m[4][2]); acc[l][h].on.push(m[4][3]);
      for (const i of ROW_MAX_ROWS) acc[l][h].rowMax.push(Math.max(...m[i].slice(0, i + 1)));
    }));
  }
  const sum = (a) => ({ mean: a.reduce((s, v) => s + v, 0) / a.length, min: Math.min(...a) });
  const stats = acc.map((heads) => heads.map((p) => ({ animal: sum(p.animal), verb: sum(p.verb), on: sum(p.on) })));
  // the average largest weight of a row, from the third token on, and what it would be if every row were spread evenly
  const rowMax = acc.map((heads) => heads.map((p) => p.rowMax.reduce((s, v) => s + v, 0) / p.rowMax.length));
  const evenMax = ROW_MAX_ROWS.reduce((s, i) => s + 1 / (i + 1), 0) / ROW_MAX_ROWS.length;
  // switching off heads 2 and 3 of a layer, and what the model then gives to the animal's favourite surface at ␣the
  const usable = lines.filter((l) => attentionMaps(model, tok, l).pieces.length === 7);
  const base = favouriteProbability(model, tok, usable);
  const off = (layer) => withoutHeads(model, layer, [2, 3], () => favouriteProbability(model, tok, usable).p);
  const ablation = { n: base.n, base: base.p, l0: off(0), l1: off(1) };
  return { n, stats, rowMax, evenMax, ablation };
}

/** How many query heads share one key/value head in this model (the heads of a group share K and V). */
export function sharing(model) {
  const { nHeads, nKVHeads } = model.config;
  const per = nHeads / nKVHeads;
  return { nHeads, nKVHeads, per, groupOf: (h) => Math.floor(h / per) };
}

/** The demo model's real attention for a text: { pieces, labels, maps[layer][head] = T×T rows } (future cells are 0). */
export function modelAttention(model, tok, text) {
  const { pieces, maps } = attentionMaps(model, tok, text);
  return { pieces, labels: pieces.map(pieceLabel), maps, T: pieces.length };
}

export { nextToken, tokens, tensor };
