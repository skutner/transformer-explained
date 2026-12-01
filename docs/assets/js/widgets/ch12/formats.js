// Chapter 12, number formats. DOM-free: the page, the worker-free tests and the page check all use it.
//
// Three formats are compared: fp32 (what our engine computes in), fp16 (IEEE half precision) and bf16 (bfloat16).
// Rounding is done by the engine's own helpers (roundToFp16, roundToBf16; fp32 by Math.fround). This file adds
//   - the facts of each format, computed from its bit counts (max value, smallest normal, spacing),
//   - the bit pattern of a rounded value,
//   - a plain classification of what happened to a number (kept, rounded, flushed to 0, overflowed).

import { roundToFp16, roundToBf16 } from '../../engine/index.js';
import { toHalfBits } from '../../model/modelfile.js';
import { parseTypedNumber } from '../../ui/util.js';

/** Bits for sign, exponent and mantissa (the stored fraction bits), the exponent bias, and the rounding function. */
export const FORMATS = {
  fp32: { id: 'fp32', sign: 1, exp: 8, mant: 23, bias: 127, round: (x) => Math.fround(x) },
  fp16: { id: 'fp16', sign: 1, exp: 5, mant: 10, bias: 15, round: (x) => roundToFp16(x) },
  bf16: { id: 'bf16', sign: 1, exp: 8, mant: 7, bias: 127, round: (x) => roundToBf16(x) },
};
export const FORMAT_IDS = ['fp32', 'fp16', 'bf16'];

/** Facts that follow from the bit counts. The exponent field with all ones is kept for Infinity and NaN. */
export function facts(id) {
  const f = FORMATS[id];
  const maxExp = 2 ** f.exp - 2 - f.bias; // largest exponent of a finite number
  const minExp = 1 - f.bias; // exponent of the smallest normal number (the exponent field 0 is used for subnormals)
  return {
    bits: f.sign + f.exp + f.mant,
    bias: f.bias,
    maxExp,
    minExp,
    max: (2 - 2 ** -f.mant) * 2 ** maxExp,
    minNormal: 2 ** minExp,
    minSubnormal: 2 ** (minExp - f.mant),
    /** distance from 1 to the next number up */
    epsilon: 2 ** -f.mant,
    /** a number with this magnitude or below (and not above) rounds to 0: half of the smallest subnormal */
    flushBelow: 2 ** (minExp - f.mant - 1),
    /** the first magnitude that rounds to Infinity: halfway between the largest number and the next one up */
    overflowAt: (2 - 2 ** (-f.mant - 1)) * 2 ** maxExp,
  };
}

/** Distance between the two numbers of a format that surround |x| (for |x| in range). */
export function spacingAt(x, id) {
  const f = FORMATS[id];
  const { minExp } = facts(id);
  const a = Math.abs(x);
  if (!(a > 0) || !Number.isFinite(a)) return NaN;
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e--; else if (2 ** (e + 1) <= a) e++;
  return 2 ** (Math.max(e, minExp) - f.mant);
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** The sign, exponent and mantissa bits (as strings of 0 and 1) of a number that is already a value of the format. */
export function bitsOf(rounded, id) {
  const f = FORMATS[id];
  let word;
  if (id === 'fp16') word = toHalfBits(rounded);
  else {
    f32[0] = rounded;
    word = id === 'bf16' ? u32[0] >>> 16 : u32[0];
  }
  const total = f.sign + f.exp + f.mant;
  const s = (word >>> 0).toString(2).padStart(total, '0');
  return { sign: s.slice(0, 1), exp: s.slice(1, 1 + f.exp), mant: s.slice(1 + f.exp) };
}

/** The number a bit pattern stands for (the inverse of bitsOf), used to check it. */
export function valueOfBits({ sign, exp, mant }, id) {
  const f = FORMATS[id];
  const e = parseInt(exp, 2);
  const m = parseInt(mant, 2);
  const sgn = sign === '1' ? -1 : 1;
  if (e === 2 ** f.exp - 1) return m === 0 ? sgn * Infinity : NaN;
  if (e === 0) return sgn * m * 2 ** (1 - f.bias - f.mant);
  return sgn * (1 + m / 2 ** f.mant) * 2 ** (e - f.bias);
}

/**
 * What happens to x in a format. kind is one of
 *   'zero'      x is 0
 *   'exact'     x is a value of the format
 *   'rounded'   x was moved to the nearest value
 *   'subnormal' the result is a subnormal number (fewer digits than usual) and not exact
 *   'underflow' x is not 0 and became 0
 *   'overflow'  x is finite and became Infinity
 *   'infinite'  x was already Infinity
 */
export function rounding(x, id) {
  const r = FORMATS[id].round(x);
  const { minNormal } = facts(id);
  let kind;
  if (x === 0) kind = 'zero';
  else if (!Number.isFinite(x)) kind = 'infinite';
  else if (r === 0) kind = 'underflow';
  else if (!Number.isFinite(r)) kind = 'overflow';
  else if (r === x) kind = 'exact';
  else if (Math.abs(r) < minNormal) kind = 'subnormal';
  else kind = 'rounded';
  const error = Number.isFinite(r) ? r - x : NaN;
  return { id, x, r, kind, error, relative: x !== 0 && Number.isFinite(error) ? Math.abs(error / x) : 0, bits: bitsOf(r, id) };
}

/**
 * Parse what a reader typed: 0.1, 0,1, 1e-8, 65 504, 1/3, 2^-24. Returns a finite number or null. Each number is read
 * by parseTypedNumber (ui/util.js), so a lone comma is a decimal separator ("0,1" is 0.1, "1,5" is 1.5) and spaces are
 * ignored; "/" and "^" join two such numbers.
 */
export function parseNumber(text) {
  const s = String(text).trim();
  if (!s) return null;
  let v = parseTypedNumber(s);
  if (v === null) {
    const m = s.match(/^([^/^]+)([/^])([^/^]+)$/);
    if (m) {
      const a = parseTypedNumber(m[1]), b = parseTypedNumber(m[3]);
      if (a !== null && b !== null) v = m[2] === '/' ? a / b : a ** b;
    }
  }
  return v !== null && Number.isFinite(v) ? v : null;
}
