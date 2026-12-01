// Chapter 10, "checking gradients with finite differences": nudge one weight of the toy model by ±h and compare the
// change of the loss with gradient × h. DOM-free.
//
// The engine runs in 32-bit numbers (what the site uses everywhere) or, for this widget, also in 64-bit numbers (what
// the site's gradient tests use). The precision is a global engine switch, so every call that builds or runs a model
// sets it and puts it back in a finally block, in one synchronous stretch.

import { setArrayType, getArrayType, noGrad } from '../../engine/index.js';
import { buildToyModel, EXAMPLES } from '../../model/toy-model.js';

export const FD_PRECISIONS = Object.freeze(['32', '64']);

/**
 * The weights the reader can pick. `name` is the engine's parameter name, `index` the position in its flat array.
 * Each one is a different kind of number: a table entry that is looked up, a matrix entry in attention and in the
 * MLP, a norm gain, the output matrix, and one that is never used on this example.
 */
export const FD_WEIGHTS = Object.freeze([
  { id: 'embed', name: 'wte.weight', index: 1 * 4 + 1 }, // row of the token "cat", second number
  { id: 'q', name: 'block0.attn.q.weight', index: 1 * 4 + 2 },
  { id: 'down', name: 'block0.mlp.down.weight', index: 3 * 4 + 0 },
  { id: 'gain', name: 'block0.norm1.weight', index: 2 },
  { id: 'head', name: 'lm_head.weight', index: 0 * 6 + 1 },
  { id: 'unused', name: 'wte.weight', index: 4 * 4 + 0 }, // row of the token "mat", which this example never looks up
]);

/** Pass criterion of the site's tests (test/engine-helpers.mjs): |a − n| <= tol · max(|a|, |n|) + absFloor. */
export const FD_TOLERANCE = Object.freeze({
  '64': Object.freeze({ tol: 1e-6, absFloor: 1e-9 }), // the values gradCheck uses
  '32': Object.freeze({ tol: 1e-2, absFloor: 1e-5 }), // 32-bit numbers carry about 7 digits; see the sweep
});
export const agrees = (analytic, numeric, prec) => {
  const { tol, absFloor } = FD_TOLERANCE[prec];
  return Math.abs(analytic - numeric) <= tol * Math.max(Math.abs(analytic), Math.abs(numeric)) + absFloor;
};

/** Exponents of h: h = 10^e. */
export const FD_EXPONENT = Object.freeze({ min: -9, max: 0, step: 0.25, start: -2 });
export const hOf = (e) => 10 ** e;

export function withPrecision(prec, fn) {
  const before = getArrayType();
  setArrayType(prec === '64' ? Float64Array : Float32Array);
  try {
    return fn();
  } finally {
    setArrayType(before);
  }
}

export class FdBench {
  constructor({ example = 'cat' } = {}) {
    this.ex = EXAMPLES.find((e) => e.id === example) || EXAMPLES[0];
    this.ids = Int32Array.from(this.ex.input);
    this.targets = Int32Array.from(this.ex.target);
    this.models = {};
    this.models['32'] = buildToyModel();
    this.models['64'] = withPrecision('64', () => buildToyModel());
    // the 64-bit model holds exactly the same numbers as the 32-bit one
    const from = this.models['32'].parameters(), to = this.models['64'].parameters();
    from.forEach((p, i) => to[i].tensor.data.set(p.tensor.data));
  }

  tensorOf(prec, weight) {
    const p = this.models[prec].parameters().find((q) => q.name === weight.name);
    if (!p) throw new Error(`FdBench: no parameter ${weight.name}`);
    return p.tensor;
  }

  lossOf(prec) {
    return withPrecision(prec, () => noGrad(() => this.models[prec].loss(this.ids, this.targets, 1, this.ids.length).item()));
  }

  /** The gradient of the loss with respect to one weight, from backward(). */
  analytic(prec, weight) {
    return withPrecision(prec, () => {
      const model = this.models[prec];
      model.zeroGrad();
      model.loss(this.ids, this.targets, 1, this.ids.length).backward();
      return this.tensorOf(prec, weight).grad[weight.index];
    });
  }

  /** Loss at w, w + h and w − h. The weight is put back. */
  probe(prec, weight, h) {
    const t = this.tensorOf(prec, weight);
    const w0 = t.data[weight.index];
    try {
      const L0 = this.lossOf(prec);
      t.data[weight.index] = w0 + h; // stored in the precision of the tensor: in 32-bit, w0 + h is rounded
      const wPlus = t.data[weight.index];
      const Lp = this.lossOf(prec);
      t.data[weight.index] = w0 - h;
      const wMinus = t.data[weight.index];
      const Lm = this.lossOf(prec);
      return { w0, L0, Lp, Lm, wPlus, wMinus };
    } finally {
      t.data[weight.index] = w0;
    }
  }

  /** Everything the widget shows for one weight, precision and h. */
  measure(prec, weight, h, a = this.analytic(prec, weight)) {
    const { w0, L0, Lp, Lm, wPlus, wMinus } = this.probe(prec, weight, h);
    // The textbook formulas, with the h that was asked for. In 32-bit numbers w ± h is rounded to the nearest number the
    // computer has, so a very small h may not move the weight at all (then wPlus equals w0 and both estimates are 0).
    const central = (Lp - Lm) / (2 * h);
    const forward = (Lp - L0) / h;
    return {
      prec, h, w0, L0, Lp, Lm, wPlus, wMinus, analytic: a, central, forward,
      moved: wPlus !== w0 && wMinus !== w0, // did w + h and w − h really differ from w?
      predicted: a * h, // gradient × h: what the loss should change by
      dLforward: Lp - L0,
      errCentral: Math.abs(central - a), errForward: Math.abs(forward - a),
      okCentral: agrees(a, central, prec), okForward: agrees(a, forward, prec),
    };
  }

  /** The whole curve: the error of both estimates for h = 10^e over a range of exponents. */
  sweep(prec, weight, exps = rangeOf(FD_EXPONENT)) {
    this.cache = this.cache || new Map();
    const key = `${prec}|${weight.id}|${exps.join(',')}`;
    if (this.cache.has(key)) return this.cache.get(key);
    const a = this.analytic(prec, weight);
    const out = exps.map((e) => {
      const m = this.measure(prec, weight, hOf(e), a);
      return { e, h: m.h, errCentral: m.errCentral, errForward: m.errForward, analytic: a };
    });
    this.cache.set(key, out);
    return out;
  }

  /** The smallest and the largest h at which the two-sided estimate is best, over the weights that have a gradient. */
  bestRange(prec) {
    const hs = FD_WEIGHTS.filter((w) => w.id !== 'unused').map((w) => hOf(bottomOf(this.sweep(prec, w)).e));
    return { lo: Math.min(...hs), hi: Math.max(...hs) };
  }
}

export function rangeOf({ min, max, step }) {
  const out = [];
  for (let e = min; e <= max + 1e-9; e += step) out.push(+e.toFixed(4));
  return out;
}

/** The exponent with the smallest error, and how the curve around it behaves, for a U-shape test. */
export function bottomOf(points, key = 'errCentral') {
  let best = 0;
  points.forEach((p, i) => { if (p[key] < points[best][key]) best = i; });
  return { index: best, e: points[best].e, err: points[best][key] };
}
