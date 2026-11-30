// Shared helpers for the engine tests (not a test file itself).
//
// gradCheck compares the gradient found by backward() with a central finite
// difference, (f(x + h) - f(x - h)) / (2h), computed in float64.

import assert from 'node:assert/strict';
import { makeRng, mul, sum, noGrad, randn } from '../docs/assets/js/engine/index.js';

/**
 * Compare analytic and numeric gradients of loss = sum(fn(...inputs) * R),
 * where R is a fixed random tensor (so every output element matters).
 *
 * Pass criteria (both must hold):
 *   1. relative L2 error of the whole gradient < tol, with NO absolute floor:
 *        ||analytic - numeric|| / max(||analytic||, ||numeric||) < tol
 *   2. per element: |a - n| <= tol * max(|a|, |n|) + absFloor, where
 *      absFloor = 1e-9 only protects elements whose true gradient is ~0
 *      (float64 central differences with h = 1e-5 carry ~1e-11 of noise).
 *
 * @param {string} name label for failure messages
 * @param {Tensor[]} inputs leaf tensors; those with requiresGrad are checked
 * @param {(...inputs: Tensor[]) => Tensor} fn the op under test
 * @param {{h?: number, tol?: number, absFloor?: number, maxElements?: number, seed?: number}} [opts]
 */
export function gradCheck(name, inputs, fn, opts = {}) {
  const { h = 1e-5, tol = 1e-6, absFloor = 1e-9, maxElements = 60, seed = 99 } = opts;
  const weights = randn(fn(...inputs).shape, makeRng(seed), 1);
  const lossOf = () => sum(mul(fn(...inputs), weights));

  for (const t of inputs) t.grad = null;
  lossOf().backward();
  const analytic = inputs.map((t) => (t.requiresGrad ? Float64Array.from(t.ensureGrad()) : null));

  const picker = makeRng(seed + 1);
  inputs.forEach((t, which) => {
    if (!t.requiresGrad) return;
    // Check every element of small tensors, a random sample of large ones.
    let indices = Array.from({ length: t.size }, (_, i) => i);
    if (indices.length > maxElements) indices = picker.shuffle(indices).slice(0, maxElements);
    let diffSq = 0, aSq = 0, nSq = 0;
    for (const i of indices) {
      const original = t.data[i];
      t.data[i] = original + h;
      const plus = noGrad(() => lossOf().item());
      t.data[i] = original - h;
      const minus = noGrad(() => lossOf().item());
      t.data[i] = original;
      const numeric = (plus - minus) / (2 * h);
      const a = analytic[which][i];
      assert.ok(Number.isFinite(a), `${name}: input ${which} element ${i} has a non-finite gradient (${a})`);
      assert.ok(
        Math.abs(a - numeric) <= tol * Math.max(Math.abs(a), Math.abs(numeric)) + absFloor,
        `${name}: input ${which} element ${i}: analytic ${a} vs numeric ${numeric}`,
      );
      diffSq += (a - numeric) ** 2;
      aSq += a * a;
      nSq += numeric * numeric;
    }
    const relative = Math.sqrt(diffSq) / Math.max(Math.sqrt(aSq), Math.sqrt(nSq), 1e-300);
    assert.ok(relative < tol, `${name}: input ${which} relative L2 error ${relative} >= ${tol}`);
  });
  // Report how big the gradients were, so a test of an all-zero gradient is visible.
  return analytic;
}

/** True if some gradient entry is clearly non-zero (guards against vacuous checks). */
export function isNonTrivial(arr) {
  return arr.some((v) => Math.abs(v) > 1e-6);
}

/**
 * Finite-difference check of a scalar loss against the gradients of many
 * parameter tensors. For EVERY tensor, `perTensor` randomly chosen elements
 * are checked (so a missing term in any single parameter is caught).
 * Per element: |a - n| <= tol * max(|a|, |n|) + absFloor; and over all the
 * sampled elements together: relative L2 error < tol.
 */
export function checkParams(name, params, lossFn, { h = 1e-6, tol = 1e-6, absFloor = 1e-9, perTensor = 3, seed = 5 } = {}) {
  for (const p of params) p.tensor.grad = null;
  lossFn().backward();
  const picker = makeRng(seed);
  let diffSq = 0, aSq = 0, nSq = 0, nonZero = 0, checked = 0;
  for (const { name: pname, tensor } of params) {
    assert.ok(tensor.grad !== null, `${name}: ${pname} received no gradient`);
    for (let k = 0; k < perTensor; k++) {
      const i = picker.int(tensor.size);
      const a = tensor.grad[i];
      assert.ok(Number.isFinite(a), `${name}: ${pname}[${i}] gradient is ${a}`);
      const original = tensor.data[i];
      tensor.data[i] = original + h;
      const plus = noGrad(() => lossFn().item());
      tensor.data[i] = original - h;
      const minus = noGrad(() => lossFn().item());
      tensor.data[i] = original;
      const numeric = (plus - minus) / (2 * h);
      assert.ok(
        Math.abs(a - numeric) <= tol * Math.max(Math.abs(a), Math.abs(numeric)) + absFloor,
        `${name}: ${pname}[${i}]: analytic ${a} vs numeric ${numeric}`,
      );
      diffSq += (a - numeric) ** 2; aSq += a * a; nSq += numeric * numeric;
      if (Math.abs(a) > 1e-7) nonZero++;
      checked++;
    }
  }
  const relative = Math.sqrt(diffSq) / Math.max(Math.sqrt(aSq), Math.sqrt(nSq), 1e-300);
  assert.ok(relative < tol, `${name}: relative L2 error ${relative} >= ${tol}`);
  // A check where nearly every gradient is 0 would prove little.
  assert.ok(nonZero > checked * 0.5, `${name}: only ${nonZero} of ${checked} sampled gradients are non-zero`);
  return { checked, relative };
}

/** Give every parameter large random values so no factor hides behind a 0, a 1 or a uniform softmax. */
export function randomizeParams(model, seed = 1) {
  const rng = makeRng(seed);
  for (const { name, tensor } of model.parameters()) {
    const isGain = name.endsWith('norm1.weight') || name.endsWith('norm2.weight') || name.endsWith('norm_f.weight');
    for (let i = 0; i < tensor.size; i++) {
      if (isGain) tensor.data[i] = 1 + 0.3 * rng.normal();
      else if (tensor.shape.length === 1) tensor.data[i] = 0.3 * rng.normal(); // biases
      else tensor.data[i] = 0.4 * rng.normal();
    }
  }
}
