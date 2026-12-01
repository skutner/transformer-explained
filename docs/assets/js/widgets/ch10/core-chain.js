// Chapter 10, "the chain rule on three numbers": L = (w·x + b − y)², computed with the engine's scalar tensors.
// DOM-free (Node can import it).
//
//   x ─┐
//      mul → p ─┐
//   w ─┘        add → z ─┐
//             b ┘        sub → d ─┐
//                      y ┘        mul(d, d) → L
//
// The square is mul(d, d): the same tensor twice, so the engine adds two contributions d·g and gets 2·d·g.

import { tensor, mul, add, sub } from '../../engine/index.js';

export const CHAIN = Object.freeze({
  y: 3, // the right answer, fixed
  start: Object.freeze({ x: 2, w: 0.5, b: 0.5 }),
  // Steps of 0.5 and 0.25 keep every product exact in 32-bit numbers, so the reader's own arithmetic gives the same digits.
  ranges: Object.freeze({
    x: Object.freeze({ min: -3, max: 3, step: 0.5 }),
    w: Object.freeze({ min: -2, max: 2, step: 0.25 }),
    b: Object.freeze({ min: -2, max: 2, step: 0.25 }),
  }),
});

/** The edges in the direction of the computation: [from, to]. y is a constant: it gets no gradient. */
export const CHAIN_EDGES = Object.freeze([['x', 'p'], ['w', 'p'], ['p', 'z'], ['b', 'z'], ['z', 'd'], ['d', 'L']]);

/**
 * Run the forward pass and backward() on scalar tensors.
 * `local[from + '>' + to]` is the local derivative of `to` with respect to `from`, written from the rule
 * (not read from the engine), so the page can show gradient[from] = gradient[to] × local.
 */
export function chainRun({ x, w, b }, y = CHAIN.y) {
  const X = tensor(x, [], { requiresGrad: true });
  const W = tensor(w, [], { requiresGrad: true });
  const B = tensor(b, [], { requiresGrad: true });
  const Y = tensor(y);
  const P = mul(W, X);
  const Z = add(P, B);
  const D = sub(Z, Y);
  const L = mul(D, D);
  L.backward();
  const value = { x, w, b, y, p: P.item(), z: Z.item(), d: D.item(), L: L.item() };
  const grad = { L: L.grad[0], d: D.grad[0], z: Z.grad[0], p: P.grad[0], w: W.grad[0], x: X.grad[0], b: B.grad[0] };
  const local = { 'x>p': w, 'w>p': x, 'p>z': 1, 'b>z': 1, 'z>d': 1, 'd>L': 2 * value.d };
  return { value, grad, local };
}

/** The same loss written in plain float64 arithmetic, for finite differences. */
export const chainLoss = ({ x, w, b }, y = CHAIN.y) => (w * x + b - y) ** 2;

/** The chain of local derivatives from L down to a leaf: [{ from, to, local }, …], first factor first. */
export function chainPath(leaf) {
  const next = { w: ['p'], x: ['p'], b: ['z'] }[leaf];
  const route = [leaf, next[0], ...{ p: ['z', 'd', 'L'], z: ['d', 'L'] }[next[0]]];
  const steps = [];
  for (let i = route.length - 1; i > 0; i--) steps.push({ from: route[i - 1], to: route[i] });
  return steps; // from L's side to the leaf
}

/**
 * Check the engine's gradients on a grid of slider values against (1) central finite differences of the plain loss
 * and (2) the product of local derivatives along the path. Returns the worst relative errors.
 */
export function chainSelfCheck() {
  let fdWorst = 0, pathWorst = 0, checked = 0;
  const h = 1e-4;
  const grid = (r) => { const out = []; for (let v = r.min; v <= r.max + 1e-9; v += r.step * 2) out.push(v); return out; };
  for (const x of grid(CHAIN.ranges.x)) for (const w of grid(CHAIN.ranges.w)) for (const b of grid(CHAIN.ranges.b)) {
    const p = { x, w, b };
    const run = chainRun(p);
    for (const leaf of ['x', 'w', 'b']) {
      const up = { ...p, [leaf]: p[leaf] + h }, dn = { ...p, [leaf]: p[leaf] - h };
      const numeric = (chainLoss(up) - chainLoss(dn)) / (2 * h);
      const a = run.grad[leaf];
      fdWorst = Math.max(fdWorst, Math.abs(a - numeric) / Math.max(Math.abs(a), Math.abs(numeric), 1e-9));
      // the product of the local derivatives, from L down to the leaf (L's own gradient is 1)
      let prod = 1;
      for (const { from, to } of chainPath(leaf)) prod *= run.local[`${from}>${to}`];
      pathWorst = Math.max(pathWorst, Math.abs(a - prod) / Math.max(Math.abs(a), 1e-9));
      checked++;
    }
  }
  return { fdWorst, pathWorst, checked };
}
