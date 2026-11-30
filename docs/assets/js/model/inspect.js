// Helpers that widgets use to look inside a model on a piece of text:
// tokens, next-token probabilities, attention maps, embeddings.
// DOM-free (tested in Node). All of them run without recording gradients.

import { noGrad } from '../engine/index.js';

/** Probabilities from a row of logits (numerically stable softmax). */
export function softmaxArray(logits, temperature = 1) {
  let max = -Infinity;
  for (const v of logits) if (v / temperature > max) max = v / temperature;
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) { out[i] = Math.exp(logits[i] / temperature - max); sum += out[i]; }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

/** The tokens of a text: ids plus the printable piece for each id. */
export function tokens(tok, text) {
  const ids = tok.encode(text);
  return { ids, pieces: Array.from(ids, (id) => tok.vocab[id]) };
}

/** Run the model once on `text`; keep only the last `contextLength` tokens. */
export function run(model, tok, text, { recordAttention = false } = {}) {
  let { ids } = tokens(tok, text);
  const T = model.config.contextLength;
  if (ids.length > T) ids = ids.subarray(ids.length - T);
  if (ids.length === 0) throw new Error('run: the text has no tokens');
  const logits = noGrad(() => model.forward(ids, 1, ids.length, { recordAttention }));
  return { ids, pieces: Array.from(ids, (id) => tok.vocab[id]), logits, V: model.config.vocabSize };
}

/** Next-token distribution after `text`: the full array plus the top k entries. */
export function nextToken(model, tok, text, { k = 10, temperature = 1 } = {}) {
  const { ids, pieces, logits, V } = run(model, tok, text);
  const last = logits.data.subarray((ids.length - 1) * V, ids.length * V);
  const probs = softmaxArray(last, temperature);
  const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]);
  const top = order.slice(0, k).map((id) => ({ id, token: tok.vocab[id], p: probs[id], logit: last[id] }));
  return { ids, pieces, probs, logits: Float64Array.from(last), top };
}

/**
 * Attention maps for every layer and head: maps[layer][head] is a T×T array of
 * rows (row = query position, column = key position; future positions are 0).
 */
export function attentionMaps(model, tok, text) {
  const { ids, pieces } = run(model, tok, text, { recordAttention: true });
  const T = ids.length;
  const maps = model.blocks.map((block) => {
    const { data, shape } = block.attn.lastAttention;
    const H = shape[1];
    const heads = [];
    for (let h = 0; h < H; h++) {
      const rows = [];
      for (let i = 0; i < T; i++) rows.push(Array.from(data.subarray((h * T + i) * T, (h * T + i + 1) * T)));
      heads.push(rows);
    }
    return heads;
  });
  return { ids, pieces, maps };
}

/** The embedding vector (row of the token table) for each id. */
export function embeddingRows(model, ids) {
  const W = model.wte.weight;
  const d = W.shape[1];
  return Array.from(ids, (id) => Array.from(W.data.subarray(id * d, (id + 1) * d)));
}

/** Cosine similarity of two vectors. */
export function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / (Math.sqrt(na * nb) || 1);
}

/** Nearest tokens to `id` by cosine similarity of their embeddings. */
export function nearestTokens(model, tok, id, k = 8, { filter } = {}) {
  const W = model.wte.weight;
  const [V, d] = W.shape;
  const q = W.data.subarray(id * d, (id + 1) * d);
  const out = [];
  for (let j = 0; j < V; j++) {
    if (j === id || (filter && !filter(tok.vocab[j], j))) continue;
    out.push({ id: j, token: tok.vocab[j], sim: cosine(q, W.data.subarray(j * d, (j + 1) * d)) });
  }
  return out.sort((a, b) => b.sim - a.sim).slice(0, k);
}

/**
 * A 2-D map of embeddings (principal component analysis by power iteration),
 * for the embedding-map widget. Returns { points: [{id, token, x, y}], explained }.
 */
export function embeddingMap(model, tok, ids) {
  const rows = embeddingRows(model, ids);
  const n = rows.length, d = rows[0].length;
  const mean = new Float64Array(d);
  for (const r of rows) for (let j = 0; j < d; j++) mean[j] += r[j] / n;
  const X = rows.map((r) => r.map((v, j) => v - mean[j]));
  const comps = [];
  for (let c = 0; c < 2; c++) {
    let v = Float64Array.from({ length: d }, (_, j) => Math.sin(j + 1 + c * 7)); // fixed start: deterministic
    for (let it = 0; it < 200; it++) {
      const w = new Float64Array(d);
      for (const x of X) { let s = 0; for (let j = 0; j < d; j++) s += x[j] * v[j]; for (let j = 0; j < d; j++) w[j] += s * x[j]; }
      for (const p of comps) { let s = 0; for (let j = 0; j < d; j++) s += w[j] * p[j]; for (let j = 0; j < d; j++) w[j] -= s * p[j]; }
      const norm = Math.hypot(...w) || 1;
      v = w.map((x) => x / norm);
    }
    comps.push(v);
  }
  const points = X.map((x, i) => ({
    id: ids[i], token: tok.vocab[ids[i]],
    x: x.reduce((s, xv, j) => s + xv * comps[0][j], 0),
    y: x.reduce((s, xv, j) => s + xv * comps[1][j], 0),
  }));
  return { points };
}
