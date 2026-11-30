// Chapter 6 helpers, no DOM: the three activation functions of the chapter and their slopes, both computed
// with the engine (the value with the forward op, the slope with the backward pass), so the page never draws
// a formula the model does not use.

import { tensor, sum, relu, gelu, silu } from '../../engine/index.js';

/** The functions of the chapter in reading order. `op` is the engine op the demo-model code calls. */
export const ACTS = [
  { id: 'relu', op: relu },
  { id: 'gelu', op: gelu },
  { id: 'silu', op: silu },
];

export const X_MIN = -4;
export const X_MAX = 4;

/**
 * Value and slope of one activation at many points. Each element of the input only affects its own output, so the
 * gradient of the sum of the outputs, read at the input, is the slope at every point at once.
 */
export function evalAct(act, xs) {
  const x = tensor(Float32Array.from(xs), [xs.length], { requiresGrad: true });
  const y = act.op(x);
  const value = Float64Array.from(y.data);
  sum(y).backward();
  return { value, slope: Float64Array.from(x.grad) };
}

/** A grid of n+1 points from X_MIN to X_MAX with the value and the slope of every activation. */
export function curves(n = 400) {
  const xs = Float64Array.from({ length: n + 1 }, (_, i) => X_MIN + ((X_MAX - X_MIN) * i) / n);
  const out = { xs };
  for (const act of ACTS) out[act.id] = evalAct(act, xs);
  return out;
}

/** Value and slope of each activation at one x. */
export function pointAt(x) {
  const out = { x };
  for (const act of ACTS) {
    const { value, slope } = evalAct(act, [x]);
    out[act.id] = { value: value[0], slope: slope[0] };
  }
  return out;
}
