// Chapter 10, "vanishing and exploding gradients": a stack of D layers where each layer multiplies the vector by a random
// square matrix, with or without a shortcut (x + x·W). The loss is the sum of the last vector, so the gradient that enters
// at the top is the same in every run, and the engine's backward() gives the gradient at every layer. DOM-free.
//
// This is a straight stack with no activation functions: it isolates the "product of many factors" idea. It is not a
// model of a trained transformer, where normalization layers and the shape of the weights matter a lot.

import { randn, matmul, add, sum, makeRng } from '../../engine/index.js';

export const DEEP = Object.freeze({
  width: 64, // numbers per vector; the random matrices are width × width
  depth: Object.freeze({ min: 2, max: 48, step: 1, start: 32 }),
  gain: Object.freeze({ min: 0.25, max: 1.5, step: 0.05, start: 0.8 }), // typical size of a layer's factor (see below)
  draws: 15, // other random draws used for the "typical" curve
  seed: 7,
});

/**
 * One run. Each matrix has independent normal entries with standard deviation gain / sqrt(width), so that on average a
 * layer multiplies the squared size of a vector by gain². Returns the size (L2 norm) of dL/dh at every layer, counted
 * from the top: sizes[0] is the top (always sqrt(width)), sizes[depth] the bottom, the input of the first layer.
 */
export function deepRun({ gain, depth, residual, seed = DEEP.seed, width = DEEP.width }) {
  const rng = makeRng(seed);
  const x0 = randn([1, width], rng, 1, { requiresGrad: true });
  const hs = [x0];
  let h = x0;
  for (let k = 0; k < depth; k++) {
    const W = randn([width, width], rng, gain / Math.sqrt(width));
    const branch = matmul(h, W);
    h = residual ? add(h, branch) : branch;
    hs.push(h);
  }
  sum(h).backward();
  const sizes = [];
  for (let k = depth; k >= 0; k--) {
    const g = hs[k].grad;
    let s = 0;
    for (let i = 0; i < g.length; i++) s += g[i] * g[i];
    sizes.push(Math.sqrt(s));
  }
  return { sizes, top: sizes[0], bottom: sizes[depth], ratio: sizes[depth] / sizes[0] };
}

const median = (a) => { const s = a.slice().sort((x, y) => x - y); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };

/** The size at every layer relative to the top, for the reader's run and the median of other random draws. */
export function deepCurves({ gain, depth, residual }) {
  const mine = deepRun({ gain, depth, residual });
  const others = Array.from({ length: DEEP.draws }, (_, i) => deepRun({ gain, depth, residual, seed: DEEP.seed + 1 + i }));
  const rel = (r) => r.sizes.map((s) => s / r.top);
  const typical = mine.sizes.map((_, k) => median(others.map((r) => r.sizes[k] / r.top)));
  return { mine: rel(mine), typical, ratio: mine.ratio, typicalRatio: typical[depth], depth };
}
