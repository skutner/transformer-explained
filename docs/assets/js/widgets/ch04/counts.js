// The formulas of the chapter, as plain functions (DOM-free, so they can be checked against the engine).
//
//   d      width of the model (numbers per token)          h      number of query heads
//   h_kv   number of key/value heads (h_kv divides h)      L      number of layers
//   d_head = d / h     width of one head
//
// Attention parameters of one layer, without biases (the modern preset has none):
//   W_Q: d x (h * d_head) = d^2      W_K, W_V: d x (h_kv * d_head) each      W_O: (h * d_head) x d = d^2
//   so  2 d^2 + 2 d h_kv d_head
// Numbers kept in the KV cache for one token: a key and a value for every key/value head of every layer.
//   2 * L * h_kv * d_head

import { fmtInt, fmtFixed } from '../../ui/util.js';
import { needsDe } from '../../ui/words.js';

/** The sizes of a model like LLaMA 65B (Touvron et al., 2023, LLaMA, table 2): width 8192, 64 heads, 80 layers. */
export const BIG = { d: 8192, h: 64, L: 80 };
/** An example text length, and bytes per stored number (16-bit numbers). */
export const EXAMPLE_TOKENS = 4096;
export const BYTES_PER_NUMBER = 2;

export const D_OPTIONS = [64, 128, 256, 512, 1024, 2048, 4096, 8192];
export const H_OPTIONS = [4, 8, 16, 32, 64, 128];
export const L_OPTIONS = [2, 4, 6, 8, 12, 16, 24, 32, 40, 48, 60, 80, 96];
export const MIN_HEAD_WIDTH = 8;

/** Head counts that fit the width d: d must split into whole heads of at least MIN_HEAD_WIDTH numbers. */
export function headOptions(d) {
  return H_OPTIONS.filter((h) => d % h === 0 && d / h >= MIN_HEAD_WIDTH);
}

/** Key/value head counts allowed for h query heads: the powers of two from 1 to h (each divides h). */
export function kvOptions(h) {
  const out = [];
  for (let k = 1; k <= h; k *= 2) if (h % k === 0) out.push(k);
  return out;
}

export const headWidth = (d, h) => d / h;

export function attnParamsPerLayer({ d, h, kv }) {
  const dHead = d / h;
  return d * (h * dHead) + 2 * d * (kv * dHead) + (h * dHead) * d;
}

export const attnParams = ({ d, h, kv, L }) => L * attnParamsPerLayer({ d, h, kv });

/** Numbers stored per token by the KV cache. */
export const kvPerToken = ({ d, h, kv, L }) => 2 * L * kv * (d / h);

/** Bytes for T tokens when every number takes `bytes` bytes. */
export const kvBytes = ({ d, h, kv, L }, T, bytes) => kvPerToken({ d, h, kv, L }) * T * bytes;

/** The variant name for a key/value head count: 'mha' (kv = h), 'mqa' (kv = 1) or 'gqa' in between. */
export function variantOf(h, kv) {
  if (kv === h) return 'mha';
  if (kv === 1) return 'mqa';
  return 'gqa';
}

/** Which key/value head a query head uses (the engine's repeatKV: head i reads key/value head floor(i / (h / h_kv))). */
export const kvHeadOf = (i, h, kv) => Math.floor(i / (h / kv));

/** Plain-language size with decimal units: 2621440 -> "2.62 MB" (1 KB = 1000 bytes). `bytesWord` is the word for "bytes" in the page's language. */
export function bytesText(n, bytesWord = 'bytes', lang) {
  const units = [bytesWord, 'KB', 'MB', 'GB', 'TB'];
  let v = n, i = 0;
  while (v >= 1000 && i < units.length - 1) { v /= 1000; i++; }
  const digits = i === 0 ? 0 : v >= 100 ? 0 : v >= 10 ? 1 : 2;
  const num = fmtFixed(v, digits);
  // Romanian: "64 de octeți", "512 octeți" (the page language; Node tests run in English)
  const ro = (lang ?? globalThis.document?.documentElement?.lang) === 'ro';
  return `${num}${i === 0 && ro && needsDe(num) ? ' de' : ''} ${units[i]}`;
}

export const int = fmtInt;
