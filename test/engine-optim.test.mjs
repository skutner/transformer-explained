// Optimizers, schedules, clipping.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as E from '../docs/assets/js/engine/index.js';

E.setArrayType(Float64Array);

const near = (a, b, tol = 1e-12, msg = '') => assert.ok(Math.abs(a - b) <= tol, `${msg} ${a} vs ${b}`);

test('one AdamW step equals a hand-computed step', () => {
  // A 2-D tensor (a weight matrix): it is decayed by default.
  const p = E.tensor([[1, -2]], undefined, { requiresGrad: true });
  p.grad = Float64Array.of(0.5, 0.1);
  const opt = new E.AdamW({ lr: 0.1, betas: [0.9, 0.999], eps: 1e-8, weightDecay: 0.01 });
  opt.step([p]);
  // By hand, step 1 (t = 1), for the first number: p = 1, g = 0.5.
  //   m = 0.1 * 0.5 = 0.05            mhat = m / (1 - 0.9)   = 0.5
  //   v = 0.001 * 0.25 = 0.00025      vhat = v / (1 - 0.999) = 0.25
  //   decay: p * (1 - lr * wd) = 1 * (1 - 0.001) = 0.999
  //   p = 0.999 - 0.1 * 0.5 / (sqrt(0.25) + 1e-8) = 0.999 - 0.1 * 0.5 / 0.50000001
  near(p.data[0], 0.999 - (0.1 * 0.5) / 0.50000001, 1e-15, 'first number');
  // Second number: p = -2, g = 0.1: mhat = 0.1, vhat = 0.01.
  near(p.data[1], -2 * 0.999 - (0.1 * 0.1) / 0.10000001, 1e-15, 'second number');
  assert.equal(opt.t, 1);
  assert.ok(opt.state.size === 1);
});

test('AdamW over several steps matches an independent scalar reference', () => {
  const lr = 0.05, b1 = 0.9, b2 = 0.99, eps = 1e-8, wd = 0.1;
  const p = E.tensor([[0.7]], undefined, { requiresGrad: true });
  const opt = new E.AdamW({ lr, betas: [b1, b2], eps, weightDecay: wd });
  let x = 0.7, m = 0, v = 0;
  const grads = [0.3, -0.2, 0.05, 0.4];
  grads.forEach((g, i) => {
    const t = i + 1;
    p.grad = Float64Array.of(g);
    opt.step([{ name: 'p', tensor: p }]);
    m = b1 * m + (1 - b1) * g;
    v = b2 * v + (1 - b2) * g * g;
    x = x - lr * wd * x - (lr * (m / (1 - b1 ** t))) / (Math.sqrt(v / (1 - b2 ** t)) + eps);
    near(p.data[0], x, 1e-14, `step ${t}`);
  });
});

test('AdamW decays matrices and embeddings, not norm gains or biases; decayFilter overrides', () => {
  const make = () => ({
    weight: E.tensor([[1, 1]], undefined, { requiresGrad: true }),
    gain: E.tensor([1, 1], undefined, { requiresGrad: true }),
  });
  const run = (opt) => {
    const t = make();
    t.weight.grad = Float64Array.of(0, 0); // zero gradient: only the decay can move a weight
    t.gain.grad = Float64Array.of(0, 0);
    opt.step([{ name: 'block0.attn.q.weight', tensor: t.weight }, { name: 'block0.norm1.weight', tensor: t.gain }]);
    return t;
  };
  const byDefault = run(new E.AdamW({ lr: 0.1, weightDecay: 0.5 }));
  near(byDefault.weight.data[0], 1 - 0.1 * 0.5, 1e-15); // decayed: 0.95
  assert.equal(byDefault.gain.data[0], 1); // 1-D: not decayed
  const everything = run(new E.AdamW({ lr: 0.1, weightDecay: 0.5, decayFilter: () => true }));
  near(everything.gain.data[0], 0.95, 1e-15);
  const byName = run(new E.AdamW({ lr: 0.1, weightDecay: 0.5, decayFilter: (name) => name.endsWith('norm1.weight') }));
  assert.equal(byName.weight.data[0], 1);
  near(byName.gain.data[0], 0.95, 1e-15);
});

test('Adam without decay and SGD with momentum', () => {
  const p = E.tensor([1], undefined, { requiresGrad: true });
  p.grad = Float64Array.of(2);
  new E.Adam({ lr: 0.1 }).step([p]);
  near(p.data[0], 1 - 0.1 * (2 / (2 + 1e-8)), 1e-15); // the first Adam step moves by about lr

  const q = E.tensor([1], undefined, { requiresGrad: true });
  const sgd = new E.SGD({ lr: 0.1, momentum: 0.9 });
  q.grad = Float64Array.of(1);
  sgd.step([q]); // v = 1, q = 1 - 0.1
  near(q.data[0], 0.9);
  sgd.step([q]); // v = 0.9 + 1 = 1.9, q = 0.9 - 0.19
  near(q.data[0], 0.71);
  const r = E.tensor([1], undefined, { requiresGrad: true });
  r.grad = Float64Array.of(1);
  new E.SGD({ lr: 0.5 }).step([r]);
  near(r.data[0], 0.5);
});

test('frozen parameters and parameters without a gradient are skipped', () => {
  const frozen = E.tensor([1]);
  frozen.grad = Float64Array.of(5);
  const nograd = E.tensor([1], undefined, { requiresGrad: true });
  new E.AdamW({ lr: 0.1 }).step([frozen, nograd]);
  assert.equal(frozen.data[0], 1);
  assert.equal(nograd.data[0], 1);
});

test('warmupCosine: warm-up, the peak, the end', () => {
  const lr = E.warmupCosine({ warmupSteps: 10, totalSteps: 110, maxLr: 1e-3, minLr: 1e-4 });
  near(lr(0), 1e-4 / 1, 1e-18, 'first step is 1/10 of max'); // (0+1)/10 * 1e-3
  near(lr(4), 5e-4, 1e-18);
  near(lr(9), 1e-3, 1e-18, 'last warm-up step reaches max');
  near(lr(10), 1e-3, 1e-18, 'cosine starts at max');
  near(lr(60), 5.5e-4, 1e-15, 'half way through the decay: (max + min) / 2');
  near(lr(110), 1e-4, 1e-15, 'end of training reaches min');
  near(lr(500), 1e-4, 1e-15, 'stays at min afterwards');
  let previous = Infinity;
  for (let s = 10; s <= 110; s++) { assert.ok(lr(s) <= previous + 1e-18); previous = lr(s); }
});

test('clipGradNorm returns the norm before clipping and rescales to maxNorm', () => {
  const a = E.tensor([0, 0], undefined, { requiresGrad: true });
  const b = E.tensor([0], undefined, { requiresGrad: true });
  a.grad = Float64Array.of(3, 0);
  b.grad = Float64Array.of(4);
  const norm = E.clipGradNorm([{ name: 'a', tensor: a }, b], 1);
  near(norm, 5);
  near(a.grad[0], 0.6, 1e-5);
  near(b.grad[0], 0.8, 1e-5);
  const total = Math.hypot(a.grad[0], a.grad[1], b.grad[0]);
  near(total, 1, 1e-5);
  // Below the limit nothing changes.
  a.grad = Float64Array.of(0.3, 0);
  b.grad = Float64Array.of(0.4);
  near(E.clipGradNorm([a, b], 1), 0.5);
  assert.equal(a.grad[0], 0.3);
});

test('Adam counts steps per parameter: a tensor that gets its first gradient late is bias-corrected as step 1', () => {
  const early = E.tensor([[1]], undefined, { requiresGrad: true });
  const late = E.tensor([[1]], undefined, { requiresGrad: true });
  const opt = new E.Adam({ lr: 0.1 });
  for (let i = 0; i < 5; i++) { early.grad = Float64Array.of(0.5); opt.step([early, late]); } // late has no gradient yet
  late.grad = Float64Array.of(0.5);
  opt.step([early, late]);
  // First step of `late`: mhat = g and vhat = g^2, so it moves by lr * g / (|g| + eps).
  near(late.data[0], 1 - 0.1 * (0.5 / (0.5 + 1e-8)), 1e-15);
  assert.equal(opt.t, 6);
  assert.equal(opt.state.get(late).t, 1);
  assert.equal(opt.state.get(early).t, 6);
});
