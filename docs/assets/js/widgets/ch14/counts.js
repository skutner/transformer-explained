// The formulas of chapter 14, as plain functions (DOM-free, so __check can compare them with the engine).
//
//   d   width of the model            H   query heads        n_kv  key/value heads (n_kv divides H)
//   dh  width of one head = d / H     L   layers             m     hidden width of the MLP
//   V   vocabulary size               Tq  tokens run through the model in this pass
//   Tk  tokens that the new tokens can look at (the cached ones plus the new ones)
//
// Memory of the KV cache (chapter 4 has the same formula): 2 * L * n_kv * dh numbers per token.
// Multiply-adds in matrix products, per pass of Tq new tokens that look at Tk tokens (the engine's way):
//   keys and values   2 * L * Tq * d * n_kv * dh
//   attention         L * 2 * H * dh * Tq * Tk      (scores Q K^T and the mix with V; the engine also computes the masked cells)
//   rest of layers    L * (Tq * d * H * dh   [queries]  +  Tq * H * dh * d   [output projection]  +  mlpMats * Tq * d * m)
//   output layer      Tq * d * V
// Norms, RoPE, softmax and additions are not matrix products and are not counted.

import { fmtInt, fmtFixed } from '../../ui/util.js';
import { needsDe } from '../../ui/words.js';

/** Numbers kept by the cache for one token. */
export const kvPerToken = ({ L, kv, dh }) => 2 * L * kv * dh;

/** Bytes kept by the cache for `batch` texts of T tokens each, with `bytes` bytes per number. */
export const kvBytes = ({ L, kv, dh, T, bytes, batch }) => kvPerToken({ L, kv, dh }) * T * bytes * batch;

/** Number of weight matrices of the MLP: gate, up and down for SwiGLU; up and down for GELU and ReLU. */
export const mlpMatrices = (mlp) => (mlp === 'swiglu' ? 3 : 2);

/** The sizes the work formulas need, from an engine config. */
export function sizesOf(cfg) {
  return { d: cfg.dModel, H: cfg.nHeads, kv: cfg.nKVHeads, dh: cfg.dModel / cfg.nHeads, L: cfg.nLayers, m: cfg.mlpHidden, V: cfg.vocabSize, mats: mlpMatrices(cfg.mlp) };
}

/** Multiply-adds of one forward pass, by group. */
export function passWork(s, Tq, Tk) {
  const kvProj = 2 * s.L * Tq * s.d * s.kv * s.dh;
  const attn = s.L * 2 * s.H * s.dh * Tq * Tk;
  const rest = s.L * (Tq * s.d * s.H * s.dh + Tq * s.H * s.dh * s.d + s.mats * Tq * s.d * s.m);
  const head = Tq * s.d * s.V;
  return { kv: kvProj, attn, rest, head, total: kvProj + attn + rest + head };
}

export const GROUPS = ['kv', 'attn', 'rest', 'head'];

export function addWork(a, b) {
  const out = {};
  for (const k of [...GROUPS, 'total']) out[k] = (a?.[k] ?? 0) + (b?.[k] ?? 0);
  return out;
}

/** Work of step t (1-based): the text has t tokens. With the cache only the newest token is run; without it all t are. */
export const stepWork = (s, t, cache) => (cache ? passWork(s, 1, t) : passWork(s, t, t));

/** Work of steps 1 to t. */
export function cumulativeWork(s, t, cache) {
  let sum = addWork();
  for (let i = 1; i <= t; i++) sum = addWork(sum, stepWork(s, i, cache));
  return sum;
}

/** Token passes (tokens run through every layer) in steps 1 to t: t with the cache, 1 + 2 + ... + t without it. */
export const tokenPasses = (t, cache) => (cache ? t : (t * (t + 1)) / 2);

/** The two constants of the closed forms: c = work per token pass outside attention, a = attention work per (query, key) pair. */
export function costConstants(s) {
  const c = s.L * (2 * s.d * s.H * s.dh + 2 * s.d * s.kv * s.dh + s.mats * s.d * s.m) + s.d * s.V;
  const a = 2 * s.L * s.H * s.dh;
  return { c, a };
}

/** Closed forms for steps 1 to N: with the cache c*N + a*N(N+1)/2; without it c*N(N+1)/2 + a*N(N+1)(2N+1)/6. */
export function closedForm(s, N) {
  const { c, a } = costConstants(s);
  return { cache: c * N + (a * N * (N + 1)) / 2, noCache: (c * N * (N + 1)) / 2 + (a * N * (N + 1) * (2 * N + 1)) / 6 };
}

/**
 * Plain-language size with decimal units: 2621440 -> "2.62 MB" (1 KB = 1000 bytes), the same rule as chapter 4.
 * `bytesWord` is the word for the unit "bytes" in the page language (KB, MB and so on are symbols); the caller passes
 * it, and builds the text again when the language changes.
 */
export function bytesText(n, bytesWord = 'bytes', lang) {
  const units = [bytesWord, 'KB', 'MB', 'GB', 'TB', 'PB'];
  let v = n, i = 0;
  while (v >= 1000 && i < units.length - 1) { v /= 1000; i++; }
  const digits = i === 0 ? (Number.isInteger(v) ? 0 : 1) : v >= 100 ? 0 : v >= 10 ? 1 : 2;
  const num = fmtFixed(v, digits);
  // Romanian: "64 de octeți", "512 octeți" (the page language; Node tests run in English)
  const ro = (lang ?? globalThis.document?.documentElement?.lang) === 'ro';
  return `${num}${i === 0 && ro && needsDe(num) ? ' de' : ''} ${units[i]}`;
}

export const int = fmtInt;

/** A token piece for display: the space that belongs to a token is shown as "␣" (DEVELOPMENT.md section 8). */
export function pieceLabel(piece) {
  const s = String(piece).replace(/\n/g, '↵');
  return s.startsWith(' ') ? `␣${s.slice(1)}` : s;
}

/** Scientific notation for tiny differences, with the typographic minus: 9.5e-7 -> "9.5 × 10⁻⁷". */
export function sci(v) {
  if (!Number.isFinite(v)) return '–';
  if (v === 0) return '0';
  const [m, e] = v.toExponential(1).split('e');
  const sup = String(Number(e)).replace('-', '⁻').replace(/[0-9]/g, (c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]);
  return `${m} × 10${sup}`;
}

/** Milliseconds with a sensible number of digits. */
export function ms(v) {
  if (!Number.isFinite(v)) return '–';
  return v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toFixed(3);
}
