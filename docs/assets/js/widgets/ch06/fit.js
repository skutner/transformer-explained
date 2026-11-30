// Chapter 6 helpers, no DOM: the "why a non-linearity" experiments.
//   1. a small seeded example: two weight matrices and the single matrix they multiply into;
//   2. a tiny curve fit: the same two-layer network with and without an activation between its layers.
// Everything runs on the engine (tensors, matmul, Linear, Adam), so the numbers on the page are the engine's.

import { makeRng, tensor, matmul, relu, sub, mul, mean, randn, Linear, Adam, noGrad } from '../../engine/index.js';
import { ACTS } from './acts.js';

// ---------- 1. two matrices make one matrix ----------

/** Seed of the small example. Chosen so that, at the starting input, one hidden number is negative (ReLU then changes it). */
export const EXAMPLE_SEED = 5;
export const EXAMPLE_X0 = [1, 0.5];

/** W1 [2,3], W2 [3,2] and the product W = W1 W2 [2,2], from the engine with a fixed seed (no biases, like the demo model). */
export function exampleMatrices(seed = EXAMPLE_SEED) {
  const rng = makeRng(seed);
  const W1 = randn([2, 3], rng, 1);
  const W2 = randn([3, 2], rng, 1);
  const W = matmul(W1, W2);
  return { W1, W2, W };
}

/** A matrix tensor as an array of rows. */
export const matrixRows = (t) => Array.from({ length: t.shape[0] }, (_, i) => Array.from(t.data.subarray(i * t.shape[1], (i + 1) * t.shape[1])));

/**
 * One input through the example. `twoStep` multiplies by W1 and then by W2; `oneStep` multiplies by W = W1 W2 once;
 * `withRelu` puts a ReLU between the two multiplications.
 */
export function exampleRun(m, x) {
  const xt = tensor(Float32Array.from(x), [1, 2]);
  const hidden = matmul(xt, m.W1);
  const twoStep = matmul(hidden, m.W2);
  const oneStep = matmul(xt, m.W);
  const activated = relu(hidden);
  const withRelu = matmul(activated, m.W2);
  const arr = (t) => Array.from(t.data);
  const out = { hidden: arr(hidden), twoStep: arr(twoStep), oneStep: arr(oneStep), activated: arr(activated), withRelu: arr(withRelu) };
  out.gap = Math.max(...out.twoStep.map((v, j) => Math.abs(v - out.oneStep[j])));
  out.reluGap = Math.max(...out.withRelu.map((v, j) => Math.abs(v - out.oneStep[j])));
  return out;
}

// ---------- 2. fitting a curve ----------

export const FIT = {
  hidden: 16,
  points: 48,
  steps: 300,
  lr: 0.03,
  seed: 11,
  xMin: -2.5,
  xMax: 2.5,
  target: (x) => Math.sin(2 * x),
};

/** The training points: evenly spread over the range, the target curve at each. */
export function fitData() {
  const { points, xMin, xMax, target } = FIT;
  const xs = Float64Array.from({ length: points }, (_, i) => xMin + ((xMax - xMin) * i) / (points - 1));
  return { xs, ys: Float64Array.from(xs, target) };
}

/**
 * A network 1 -> hidden -> 1 with two Linear layers. kind 'none': nothing between them, so the pair is one line.
 * Otherwise the named activation sits between the layers. Same seed, same start for every kind.
 */
export class Fit {
  constructor(kind, { seed = FIT.seed, hidden = FIT.hidden, lr = FIT.lr } = {}) {
    this.kind = kind;
    const rng = makeRng(seed);
    this.l1 = new Linear(1, hidden, { bias: true, rng, std: 1 });
    this.l2 = new Linear(hidden, 1, { bias: true, rng, std: 1 / Math.sqrt(hidden) });
    // random shifts, so that the bends of the hidden units are spread over the range (zero shifts would bend every unit at x = 0)
    for (let i = 0; i < hidden; i++) this.l1.bias.data[i] = rng.normal();
    this.act = ACTS.find((a) => a.id === kind)?.op ?? null;
    this.opt = new Adam({ lr });
    this.params = [...this.l1.parameters(), ...this.l2.parameters()];
    const { xs, ys } = fitData();
    this.xs = xs;
    this.x = tensor(Float32Array.from(xs), [xs.length, 1]);
    this.y = tensor(Float32Array.from(ys), [ys.length, 1]);
    this.steps = 0;
    this.loss = this.currentLoss();
    this.history = [{ step: 0, loss: this.loss }];
  }

  forward(x) {
    const hidden = this.l1.forward(x);
    return this.l2.forward(this.act ? this.act(hidden) : hidden);
  }

  currentLoss() {
    return noGrad(() => { const d = sub(this.forward(this.x), this.y); return mean(mul(d, d)).item(); });
  }

  step() {
    for (const p of this.params) p.tensor.grad = null;
    const d = sub(this.forward(this.x), this.y);
    const loss = mean(mul(d, d));
    loss.backward();
    this.opt.step(this.params);
    this.steps += 1;
    this.loss = loss.item();
    this.history.push({ step: this.steps, loss: this.loss });
    return this.loss;
  }

  /** The curve the network draws at the given x values. */
  predict(xs) {
    return noGrad(() => Float64Array.from(this.forward(tensor(Float32Array.from(xs), [xs.length, 1])).data));
  }

  /** The line that the two layers collapse into when nothing sits between them: slope and shift. */
  collapsed() {
    const w = this.l1.weight, b1 = this.l1.bias, v = this.l2.weight, b2 = this.l2.bias;
    let slope = 0, shift = b2.data[0];
    for (let i = 0; i < w.data.length; i++) { slope += w.data[i] * v.data[i]; shift += b1.data[i] * v.data[i]; }
    return { slope, shift };
  }
}

/** Train the given kinds together for `steps` steps. Used by the page (in slices) and by the self-check (at once). */
export function trainAll(kinds, steps = FIT.steps) {
  const fits = kinds.map((k) => new Fit(k));
  for (let s = 0; s < steps; s++) for (const f of fits) f.step();
  return fits;
}
