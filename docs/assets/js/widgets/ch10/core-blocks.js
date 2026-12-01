// Chapter 10, "gradients of the building blocks": one small example for each of add, multiply, matmul, softmax and
// RMSNorm. The engine computes the output and the gradients; the same gradients are also written out from the rule
// with plain loops (float64), and from finite differences of a plain float64 version of the op, so the page can say
// "same numbers" without taking the engine's word for it. DOM-free.

import { tensor, mul, sum, add, matmul, softmax, rmsnorm, crossEntropy, makeRng } from '../../engine/index.js';

export const BLOCKS = Object.freeze(['add', 'mul', 'matmul', 'softmax', 'norm']);
export const NORM_EPS = 1e-5;

const round1 = (v) => Math.round(v * 10) / 10;

/** Numbers with one decimal, so a reader can redo the arithmetic by hand. Variant 0 is the hand-picked example. */
const PICKED = {
  add: { a: [1.0, -0.5, 2.0], b: [0.5, 1.5, -1.0], g: [1.0, -2.0, 0.5] },
  mul: { a: [2.0, -1.0, 0.5], b: [3.0, 0.5, -2.0], g: [1.0, -2.0, 0.5] },
  matmul: { a: [1, 2, 0, -1, 0.5, 1], b: [1, 0, 0.5, 2, -1, 1], g: [1, -1, 0.5, 2] },
  softmax: { x: [1.0, 0.0, -1.0, 2.0], g: [1.0, 0.0, -1.0, 0.5] },
  norm: { x: [1.0, -2.0, 0.5, 3.0], w: [1.0, 1.5, 0.5, 1.0], g: [1.0, 0.0, -1.0, 2.0] },
};
const SHAPES = {
  add: { a: [3], b: [3], g: [3] },
  mul: { a: [3], b: [3], g: [3] },
  matmul: { a: [2, 3], b: [3, 2], g: [2, 2] },
  softmax: { x: [4], g: [4] },
  norm: { x: [4], w: [4], g: [4] },
};

function drawn(kind, variant) {
  if (variant === 0) return PICKED[kind];
  const rng = makeRng(1000 * (BLOCKS.indexOf(kind) + 1) + variant);
  const out = {};
  for (const [name, shape] of Object.entries(SHAPES[kind])) {
    const n = shape.reduce((a, b) => a * b, 1);
    out[name] = Array.from({ length: n }, () => round1(rng.normal()));
    if (kind === 'norm' && name === 'w') out[name] = out[name].map((v) => round1(1 + 0.4 * v));
  }
  // a softmax must see an upstream gradient that is not the same everywhere (that case is exactly zero)
  if (kind === 'softmax' && out.g.every((v) => v === out.g[0])) out.g[0] += 1;
  return out;
}

const T = (data, shape, requiresGrad = false) => tensor(Array.from(data), shape, { requiresGrad });

// ---------------------------------------------------------------------------------------------------------------
// Plain float64 versions: the forward function, and the gradient from the rule written out.

const softmaxPlain = (x) => {
  const m = Math.max(...x);
  const e = x.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
};
const rmsnormPlain = (x, w) => {
  const inv = 1 / Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length + NORM_EPS);
  return x.map((v, i) => v * inv * w[i]);
};

/** y = f(inputs) in float64, for finite differences. */
const FORWARD = {
  add: ([a, b]) => a.map((v, i) => v + b[i]),
  mul: ([a, b]) => a.map((v, i) => v * b[i]),
  matmul: ([a, b]) => {
    const C = [];
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) { let s = 0; for (let k = 0; k < 3; k++) s += a[i * 3 + k] * b[k * 2 + j]; C.push(s); }
    return C;
  },
  softmax: ([x]) => softmaxPlain(x),
  norm: ([x, w]) => rmsnormPlain(x, w),
};

/** The gradient from the rule of the block, with plain loops. Returns one array per input. */
function ruleGrads(kind, inputs, g) {
  if (kind === 'add') return [g.slice(), g.slice()];
  if (kind === 'mul') { const [a, b] = inputs; return [g.map((v, i) => v * b[i]), g.map((v, i) => v * a[i])]; }
  if (kind === 'matmul') {
    const [A, B] = inputs; // A 2x3, B 3x2, g (dC) 2x2
    const dA = new Array(6).fill(0), dB = new Array(6).fill(0);
    for (let i = 0; i < 2; i++) for (let k = 0; k < 3; k++) for (let j = 0; j < 2; j++) dA[i * 3 + k] += g[i * 2 + j] * B[k * 2 + j]; // dC · Bᵀ
    for (let k = 0; k < 3; k++) for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) dB[k * 2 + j] += A[i * 3 + k] * g[i * 2 + j]; // Aᵀ · dC
    return [dA, dB];
  }
  if (kind === 'softmax') {
    const y = softmaxPlain(inputs[0]);
    const dot = y.reduce((a, v, i) => a + v * g[i], 0);
    return [y.map((v, i) => v * (g[i] - dot))];
  }
  // rmsnorm: with xhat = x · inv, dx = inv · (g·w − xhat · mean(g·w·xhat)) and dw = g · xhat
  const [x, w] = inputs;
  const n = x.length;
  const inv = 1 / Math.sqrt(x.reduce((a, v) => a + v * v, 0) / n + NORM_EPS);
  const xhat = x.map((v) => v * inv);
  const m = xhat.reduce((a, v, i) => a + v * g[i] * w[i], 0) / n;
  return [x.map((_, i) => inv * (g[i] * w[i] - xhat[i] * m)), g.map((v, i) => v * xhat[i])];
}

/** Central finite differences of loss = sum(f(inputs) · g), one array per input. */
function fdGrads(kind, inputs, g, h = 1e-6) {
  const lossOf = (ins) => FORWARD[kind](ins).reduce((a, v, i) => a + v * g[i], 0);
  return inputs.map((arr, which) => arr.map((_, i) => {
    const up = inputs.map((a) => a.slice()), dn = inputs.map((a) => a.slice());
    up[which][i] += h; dn[which][i] -= h;
    return (lossOf(up) - lossOf(dn)) / (2 * h);
  }));
}

const maxDiff = (A, B) => Math.max(...A.flatMap((a, k) => a.map((v, i) => Math.abs(v - B[k][i]))));

/**
 * One example. Returns the data of each tensor (name, shape, data), the upstream gradient `g` (what arrives from
 * above, dL/d out), the gradients the engine found, the same from the rule, and how much they differ.
 */
export function blockExample(kind, variant = 0) {
  const spec = drawn(kind, variant);
  const shapes = SHAPES[kind];
  const names = { add: ['a', 'b'], mul: ['a', 'b'], matmul: ['a', 'b'], softmax: ['x'], norm: ['x', 'w'] }[kind];
  const ins = names.map((n) => T(spec[n], shapes[n], true));
  const G = T(spec.g, shapes.g);
  let out;
  if (kind === 'add') out = add(ins[0], ins[1]);
  else if (kind === 'mul') out = mul(ins[0], ins[1]);
  else if (kind === 'matmul') out = matmul(ins[0], ins[1]);
  else if (kind === 'softmax') out = softmax(ins[0]);
  else out = rmsnorm(ins[0], ins[1], NORM_EPS);
  // The loss sum(out · G) has d loss / d out = G, so G is "the gradient that arrives from above".
  sum(mul(out, G)).backward();
  const arrays = names.map((n) => Array.from(spec[n]));
  const engine = ins.map((t) => Array.from(t.grad));
  const rule = ruleGrads(kind, arrays, Array.from(spec.g));
  const numeric = fdGrads(kind, arrays, Array.from(spec.g));
  const result = {
    kind, variant,
    inputs: names.map((n, i) => ({ name: n, shape: shapes[n], data: arrays[i] })),
    output: { shape: out.shape.slice(), data: Array.from(out.data) },
    upstream: { shape: shapes.g, data: Array.from(spec.g) },
    grads: names.map((n, i) => ({ name: n, shape: shapes[n], data: engine[i] })),
    rule: rule,
    ruleDiff: maxDiff(engine, rule),
    fdDiff: maxDiff(engine, numeric),
  };
  if (kind === 'softmax') {
    const y = result.output.data;
    result.jacobian = y.map((yi, i) => y.map((yj, j) => yi * ((i === j ? 1 : 0) - yj))); // diag(y) − y yᵀ
    // Jᵀ g from the matrix itself (J is symmetric); this is the same gradient written as a matrix product
    result.viaJacobian = y.map((_, j) => result.jacobian.reduce((a, row, i) => a + row[j] * spec.g[i], 0));
    result.jacDiff = maxDiff([engine[0]], [result.viaJacobian]);
    result.gradSum = engine[0].reduce((a, v) => a + v, 0);
  }
  if (kind === 'norm') {
    const x = arrays[0];
    result.xDotGrad = x.reduce((a, v, i) => a + v * engine[0][i], 0); // ≈ 0: scaling x does not change the output
  }
  return result;
}

/**
 * Softmax followed by cross-entropy on one row: the gradient on the logits is p − (1 at the right token).
 * Returns the logits, p, the right token and the engine's gradient next to p − y.
 */
export function softmaxCrossEntropyExample(logits = [2, 1, 0.1, -1], target = 1) {
  const L = T(logits, [1, logits.length], true);
  const loss = crossEntropy(L, Int32Array.from([target]));
  loss.backward();
  const p = softmaxPlain(logits);
  const rule = p.map((v, i) => v - (i === target ? 1 : 0));
  return { logits, target, p, loss: loss.item(), grad: Array.from(L.grad), rule, diff: maxDiff([Array.from(L.grad)], [rule]) };
}
