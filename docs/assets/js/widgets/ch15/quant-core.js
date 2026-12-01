// Chapter 15, quantization: the DOM-free core. It measures the real demo model after the engine's quantizeModel() rounds its
// weights to an 8-bit or a 4-bit grid: size, loss on held-out text, next-token probabilities, generated text.
//
// The rounding is SIMULATED, as in engine/quant.js: the numbers are rounded to the grid and mapped back to float32, so the
// model runs unchanged and we see what the rounding costs. Only the weights are rounded; the numbers flowing through the
// model (activations) stay float32. A real int4 file would also pack two numbers into one byte (the engine keeps each one
// in a whole byte), and real inference would need code that multiplies the integers directly; neither is done here.

import { noGrad, quantizeModel, quantizeTensor, makeRng, splitTrainVal, crossEntropy } from '../../engine/index.js';
import { nextToken } from '../../model/inspect.js';

export const FORMATS = [
  { id: 'fp32', bits: 32 },
  { id: 'int8', bits: 8 },
  { id: 'int4', bits: 4 },
];

/** Bytes of one float32 number, and of a scale (the engine stores each scale as a float32). */
export const BYTES_FLOAT32 = 4;

/** Which matrices are "embeddings" (one scale per row) as in engine quantizeModel; every other 2-D weight gets one scale per column. */
export const isEmbeddingName = (name) => name === 'wte.weight' || name === 'wpe.weight';

/** The quantizable matrices of the model: every parameter with two or more dimensions. */
export function matrices(model) {
  return model.parameters().filter(({ tensor }) => tensor.shape.length >= 2)
    .map(({ name, tensor }) => ({ name, tensor, axis: isEmbeddingName(name) ? 0 : -1 }));
}

/** Number of scales a matrix needs: one per row (embeddings) or one per column (the others). */
export function scaleCount(shape, axis) {
  return axis === 0 ? shape[0] : shape[shape.length - 1];
}

/**
 * The size in bytes of the model stored in a format.
 *   fp32: every number takes 4 bytes.
 *   int8 / int4: each weight of a matrix takes bits / 8 bytes (two int4 weights packed into one byte); every matrix also stores one
 *   float32 scale per channel; the small 1-D tensors (the norm gains) stay float32.
 * `engineBytes` is what quantizeModel() itself reports in `.quantization.bytesQuantized`: the same without the scales.
 */
export function modelSize(model, bits) {
  let weights = 0, other = 0, scales = 0;
  for (const { name, tensor } of model.parameters()) {
    if (tensor.shape.length < 2) { other += tensor.size; continue; }
    weights += tensor.size;
    scales += scaleCount(tensor.shape, isEmbeddingName(name) ? 0 : -1);
  }
  if (bits === 32) {
    return { weights, other, scales: 0, bytesWeights: weights * BYTES_FLOAT32, bytesScales: 0, bytesOther: other * BYTES_FLOAT32, bytes: (weights + other) * BYTES_FLOAT32, engineBytes: (weights + other) * BYTES_FLOAT32, bitsPerNumber: 32, params: weights + other };
  }
  const bytesWeights = Math.ceil((weights * bits) / 8);
  const bytesScales = scales * BYTES_FLOAT32;
  const bytesOther = other * BYTES_FLOAT32;
  return {
    weights, other, scales, bytesWeights, bytesScales, bytesOther,
    bytes: bytesWeights + bytesScales + bytesOther,
    engineBytes: bytesWeights + bytesOther, // what quantizeModel reports
    bitsPerNumber: bits, params: weights + other,
  };
}

/** The three models: the demo model as loaded (float32) and its int8 and int4 roundings. */
export function buildModels(model) {
  return { fp32: model, int8: quantizeModel(model, 8), int4: quantizeModel(model, 4) };
}

// ---------------------------------------------------------------------------------------------------------------
// Loss on held-out text

/**
 * Non-overlapping windows of `T` tokens from the held-out last tenth of the token ids (the Trainer's split), as { x, y } pairs where y is x
 * shifted by one token. Taking the first `count` windows keeps the measurement short and exactly repeatable.
 */
export function heldOutWindows(ids, T, count, valFrac = 0.1) {
  const { val } = splitTrainVal(ids, 1 - valFrac);
  const windows = [];
  for (let w = 0; w < count && (w + 1) * T + 1 <= val.length; w++) {
    windows.push({ x: val.slice(w * T, (w + 1) * T), y: val.slice(w * T + 1, (w + 1) * T + 1) });
  }
  return windows;
}

/** Cross-entropy of one window in nats per token (the engine's own loss). */
export function windowLoss(model, win) {
  const T = win.x.length;
  return noGrad(() => model.loss(win.x, win.y, 1, T)).item();
}

/** Mean loss over the windows (every window has the same length, so this is the mean over tokens). */
export function meanLoss(model, windows) {
  let sum = 0;
  for (const w of windows) sum += windowLoss(model, w);
  return sum / windows.length;
}

/** The same loss computed by hand from the logits, as an independent check of windowLoss. */
export function windowLossFromLogits(model, win) {
  const T = win.x.length;
  const logits = noGrad(() => model.forward(win.x, 1, T));
  return noGrad(() => crossEntropy(logits, win.y)).item();
}

// ---------------------------------------------------------------------------------------------------------------
// Next-token probabilities and generated text

/** Next-token distributions of the three models after `text`. */
export function nextTokenAll(models, tok, text) {
  const out = {};
  for (const f of FORMATS) out[f.id] = nextToken(models[f.id], tok, text, { k: 5 });
  return out;
}

/** Sum over tokens of |p − p'| / 2: how much probability moved (0 = same distribution, 1 = disjoint). */
export function totalVariation(p, p2) {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += Math.abs(p[i] - p2[i]);
  return s / 2;
}

/** The largest change of one token's probability. */
export function maxChange(p, p2) {
  let m = 0;
  for (let i = 0; i < p.length; i++) m = Math.max(m, Math.abs(p[i] - p2[i]));
  return m;
}

/**
 * Continue the prompt by `n` tokens. mode 'greedy' always takes the most likely token; 'sample' draws from the full distribution
 * (temperature 1) with makeRng(seed), so the same seed gives the same random numbers to every model.
 */
export function generateIds(model, promptIds, n, { mode = 'sample', seed = 1 } = {}) {
  const sampler = mode === 'greedy' ? null : { temperature: 1 };
  return Array.from(model.generate(Int32Array.from(promptIds), n, sampler, makeRng(seed), { useCache: true })).slice(promptIds.length);
}

/** Index of the first position where two token lists differ, or -1 when they are the same. */
export function firstDifference(a, b) {
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return -1;
}

// ---------------------------------------------------------------------------------------------------------------
// The weight histogram

/**
 * Quantize one matrix and describe it for the histogram. Everything is in the engine's own terms: q (integers), scale (one per channel),
 * dequant (q × scale).
 */
export function matrixView(model, name, bits) {
  const entry = matrices(model).find((m) => m.name === name);
  if (!entry) throw new Error(`matrixView: no matrix called ${name}`);
  const { tensor, axis } = entry;
  const qt = quantizeTensor(tensor, bits, { axis });
  const qmax = bits === 8 ? 127 : 7;
  const cols = tensor.shape[tensor.shape.length - 1];
  const rows = tensor.shape[0];
  const channels = axis === 0 ? rows : cols;
  // Which channel does element i belong to, and what is its position inside the channel?
  const channelOf = (i) => (axis === 0 ? Math.floor(i / cols) : i % cols);
  return { name, bits, qmax, axis, shape: tensor.shape.slice(), channels, w: tensor.data, q: qt.q, scale: qt.scale, dequant: qt.dequant(), channelOf };
}

/** The weights of one channel, with their integers and the dequantized values. */
export function channelValues(view, c) {
  const w = [], q = [], d = [];
  for (let i = 0; i < view.w.length; i++) {
    if (view.channelOf(i) !== c) continue;
    w.push(view.w[i]); q.push(view.q[i]); d.push(view.dequant.data[i]);
  }
  return { w, q, dequant: d, scale: view.scale[c], maxAbs: Math.max(...w.map(Math.abs)) };
}

/** Count how many values fall into each of `bins` equal bins of [lo, hi]. Values outside are clamped to the first/last bin. */
export function histogram(values, lo, hi, bins) {
  const counts = new Array(bins).fill(0);
  const width = (hi - lo) / bins;
  for (const v of values) counts[Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / width)))]++;
  return counts;
}

/** How many weights of the matrix (or channel) got each integer: levels[q + qmax] */
export function levelCounts(qs, qmax) {
  const counts = new Array(2 * qmax + 1).fill(0);
  for (const q of qs) counts[q + qmax]++;
  return counts;
}

/** Mean and largest absolute rounding error of a matrix, in weight units and in steps (error / scale of its channel). */
export function roundingError(view) {
  let sum = 0, max = 0, sumSteps = 0, maxSteps = 0;
  for (let i = 0; i < view.w.length; i++) {
    const e = Math.abs(view.w[i] - view.dequant.data[i]);
    const steps = e / view.scale[view.channelOf(i)];
    sum += e; max = Math.max(max, e); sumSteps += steps; maxSteps = Math.max(maxSteps, steps);
  }
  const n = view.w.length;
  return { mean: sum / n, max, meanSteps: sumSteps / n, maxSteps };
}
