// Finite-difference gradient checks for every differentiable op (float64).
import test from 'node:test';
import assert from 'node:assert/strict';
import { gradCheck, isNonTrivial } from './engine-helpers.mjs';
import * as E from '../docs/assets/js/engine/index.js';

E.setArrayType(Float64Array);
const rng = E.makeRng(7);
// New random tensor that needs a gradient. `shift` moves values away from kinks or zeros.
const rt = (shape, std = 1, shift = 0) => {
  const t = E.randn(shape, rng, std, { requiresGrad: true });
  if (shift) for (let i = 0; i < t.size; i++) t.data[i] += shift;
  return t;
};
// Values bounded away from 0 so relu/div/log have no kink or pole nearby.
const awayFromZero = (shape) => {
  const t = rt(shape);
  for (let i = 0; i < t.size; i++) t.data[i] = (t.data[i] < 0 ? -1 : 1) * (0.3 + Math.abs(t.data[i]));
  return t;
};
const positive = (shape) => {
  const t = rt(shape);
  for (let i = 0; i < t.size; i++) t.data[i] = 0.5 + Math.abs(t.data[i]);
  return t;
};

test('add / sub / mul / div with equal shapes', () => {
  gradCheck('add', [rt([3, 4]), rt([3, 4])], E.add);
  gradCheck('sub', [rt([3, 4]), rt([3, 4])], E.sub);
  gradCheck('mul', [rt([3, 4]), rt([3, 4])], E.mul);
  gradCheck('div', [rt([3, 4]), awayFromZero([3, 4])], E.div);
});

test('broadcast: the small operand on either side, bias and scalar', () => {
  for (const [name, op] of [['add', E.add], ['sub', E.sub], ['mul', E.mul], ['div', E.div]]) {
    gradCheck(`${name} big,small`, [rt([2, 3, 4]), awayFromZero([4])], op);
    gradCheck(`${name} small,big`, [awayFromZero([3, 4]), awayFromZero([2, 3, 4])], op);
    gradCheck(`${name} scalar tensor`, [rt([2, 3]), awayFromZero([])], op);
  }
  assert.throws(() => E.add(E.zeros([2, 3]), E.zeros([2, 4])), /broadcast/);
});

test('a tensor used twice receives both gradient contributions', () => {
  gradCheck('add(x,x)', [rt([2, 3])], (x) => E.add(x, x));
  gradCheck('mul(x,x)', [rt([2, 3])], (x) => E.mul(x, x));
  const g = gradCheck('x*x+x', [rt([5])], (x) => E.add(E.mul(x, x), x));
  assert.ok(isNonTrivial(g[0]));
});

test('addScalar / mulScalar / neg', () => {
  gradCheck('addScalar', [rt([3, 2])], (x) => E.addScalar(x, 1.5));
  gradCheck('mulScalar', [rt([3, 2])], (x) => E.mulScalar(x, -2.5));
  gradCheck('neg', [rt([3, 2])], E.neg);
});

test('matmul: [m,k]@[k,n], [..,m,k]@[k,n], batched [..,m,k]@[..,k,n]', () => {
  gradCheck('matmul 2d', [rt([3, 4]), rt([4, 5])], E.matmul);
  gradCheck('matmul 3d@2d', [rt([2, 3, 4]), rt([4, 5])], E.matmul);
  gradCheck('matmul batched', [rt([2, 3, 3, 4]), rt([2, 3, 4, 5])], E.matmul);
  gradCheck('matmul x@x^T', [rt([3, 4])], (x) => E.matmul(x, E.transpose(x, 0, 1)));
  const a = E.tensor([[1, 2], [3, 4]]);
  const b = E.tensor([[5, 6], [7, 8]]);
  assert.deepEqual(E.matmul(a, b).toArray(), [[19, 22], [43, 50]]);
});

test('matmul: sizes that are not multiples of 4 (the kernels work four terms at a time) vs a naive loop', () => {
  // m, k, n each take values below, at and above a multiple of 4.
  for (const [m, k, n] of [[1, 1, 1], [3, 5, 7], [4, 4, 4], [5, 6, 3], [7, 9, 2], [9, 11, 13]]) {
    gradCheck(`matmul ${m}x${k}x${n}`, [rt([m, k]), rt([k, n])], E.matmul, { maxElements: 40 });
    gradCheck(`matmul batched ${m}x${k}x${n}`, [rt([2, m, k]), rt([2, k, n])], E.matmul, { maxElements: 40 });
    gradCheck(`matmul 3d@2d ${m}x${k}x${n}`, [rt([2, m, k]), rt([k, n])], E.matmul, { maxElements: 40 });
    const a = rt([m, k]), b = rt([k, n]);
    const c = E.matmul(a, b);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        let expected = 0;
        for (let p = 0; p < k; p++) expected += a.data[i * k + p] * b.data[p * n + j];
        assert.ok(Math.abs(c.data[i * n + j] - expected) < 1e-12, `value ${i},${j} of ${m}x${k}x${n}`);
      }
    }
  }
});

test('transpose / permute / reshape', () => {
  gradCheck('transpose', [rt([2, 3, 4])], (x) => E.transpose(x, 0, 2));
  gradCheck('permute', [rt([2, 3, 4, 2])], (x) => E.permute(x, [2, 0, 3, 1]));
  gradCheck('reshape', [rt([2, 6])], (x) => E.reshape(x, [3, -1]));
  const x = E.tensor([[1, 2, 3], [4, 5, 6]]);
  assert.deepEqual(E.transpose(x, 0, 1).toArray(), [[1, 4], [2, 5], [3, 6]]);
  const y = E.tensor([0, 1, 2, 3, 4, 5, 6, 7], [2, 2, 2]);
  assert.deepEqual(E.permute(y, [2, 0, 1]).toArray(), [[[0, 2], [4, 6]], [[1, 3], [5, 7]]]);
});

test('sum / mean over everything and over an axis', () => {
  gradCheck('sum all', [rt([2, 3])], (x) => E.sum(x));
  gradCheck('mean all', [rt([2, 3])], (x) => E.mean(x));
  gradCheck('sum axis0', [rt([2, 3, 4])], (x) => E.sum(x, 0));
  gradCheck('mean axis1', [rt([2, 3, 4])], (x) => E.mean(x, 1));
  gradCheck('mean axis-1 keepdim', [rt([2, 3, 4])], (x) => E.mean(x, -1, true));
});

test('exp / log / sqrt / tanh / relu / gelu / silu', () => {
  gradCheck('exp', [rt([3, 3])], E.exp);
  gradCheck('log', [positive([3, 3])], E.log);
  gradCheck('sqrt', [positive([3, 3])], E.sqrt);
  gradCheck('tanh', [rt([3, 3])], E.tanh);
  gradCheck('relu', [awayFromZero([3, 3])], E.relu); // no input near the kink at 0
  gradCheck('gelu', [rt([4, 4], 2)], E.gelu);
  gradCheck('silu', [rt([4, 4], 2)], E.silu);
  gradCheck('swiglu path silu(a)*b', [rt([3, 4]), rt([3, 4])], (a, b) => E.mul(E.silu(a), b));
  // Known values
  assert.ok(Math.abs(E.gelu(E.tensor([1])).item() - 0.8411919906) < 1e-9);
  assert.ok(Math.abs(E.silu(E.tensor([1])).item() - 0.7310585786) < 1e-9);
});

test('softmax / logSoftmax', () => {
  gradCheck('softmax', [rt([3, 5])], E.softmax);
  gradCheck('logSoftmax', [rt([3, 5])], E.logSoftmax);
  const s = E.softmax(E.tensor([[1, 2, 3]]));
  assert.ok(Math.abs(s.data[0] + s.data[1] + s.data[2] - 1) < 1e-12);
});

test('causal mask + softmax (square and with a longer key axis), no NaN in the grads', () => {
  gradCheck('mask+softmax 4x4', [rt([2, 2, 4, 4])], (s) => E.softmax(E.causalMask(s)));
  // 2 new queries on top of 3 cached keys: Tq=2, Tk=5, so query 0 sees keys 0..3.
  gradCheck('mask+softmax 2x5', [rt([1, 2, 2, 5])], (s) => E.softmax(E.causalMask(s)));
  const masked = E.causalMask(E.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]));
  assert.deepEqual(masked.toArray(), [[1, -Infinity, -Infinity], [4, 5, -Infinity], [7, 8, 9]]);
  const m2 = E.causalMask(E.zeros([2, 5]));
  assert.deepEqual(m2.toArray(), [[0, 0, 0, 0, -Infinity], [0, 0, 0, 0, 0]]);
  // Attention path: masked probabilities are exactly 0 and nothing becomes NaN.
  const scores = rt([1, 1, 3, 3]);
  const probs = E.softmax(E.causalMask(scores));
  E.sum(E.mul(probs, E.randn([1, 1, 3, 3], E.makeRng(3), 1))).backward();
  assert.equal(probs.data[1], 0);
  for (const v of scores.grad) assert.ok(Number.isFinite(v));
});

test('embedding (including repeated ids)', () => {
  const ids = new Int32Array([2, 0, 2, 1, 2, 2]);
  gradCheck('embedding', [rt([4, 3])], (w) => E.embedding(w, ids, [2, 3]));
  const w = E.tensor([[1, 2], [3, 4], [5, 6]]);
  assert.deepEqual(E.embedding(w, new Int32Array([2, 0]), [1, 2]).toArray(), [[[5, 6], [1, 2]]]);
  assert.throws(() => E.embedding(w, new Int32Array([3])), /outside/);
});

test('rmsnorm and layernorm', () => {
  gradCheck('rmsnorm', [rt([3, 5]), rt([5], 1, 1)], (x, w) => E.rmsnorm(x, w, 1e-5));
  gradCheck('layernorm', [rt([3, 5]), rt([5], 1, 1), rt([5])], (x, w, b) => E.layernorm(x, w, b, 1e-5));
  gradCheck('rmsnorm 3d', [rt([2, 3, 4]), rt([4], 1, 1)], (x, w) => E.rmsnorm(x, w, 1e-6));
  // Known values: layernorm output has mean 0 and variance ~1 per row.
  const y = E.layernorm(E.tensor([[1, 2, 3, 4]]), E.ones([4]), E.zeros([4]), 0);
  assert.ok(Math.abs(y.data[0] + 1.3416407865) < 1e-9);
  const r = E.rmsnorm(E.tensor([[3, 4]]), E.ones([2]), 0); // rms = sqrt(12.5)
  assert.ok(Math.abs(r.data[0] - 3 / Math.sqrt(12.5)) < 1e-12);
});

test('rope', () => {
  const positions = [0, 1, 2, 3];
  gradCheck('rope', [rt([2, 2, 4, 6])], (x) => E.rope(x, positions, 10000));
  gradCheck('rope shifted positions', [rt([1, 2, 2, 4])], (x) => E.rope(x, [5, 6], 10000));
  // Position 0 is the identity; position p rotates the first pair by angle p.
  const x = E.tensor([1, 0, 1, 0], [1, 1, 2, 2]);
  const y = E.rope(x, [0, 1], 10000);
  assert.deepEqual(Array.from(y.data.slice(0, 2)), [1, 0]);
  assert.ok(Math.abs(y.data[2] - Math.cos(1)) < 1e-12 && Math.abs(y.data[3] - Math.sin(1)) < 1e-12);
  // The attention score of rotated vectors depends only on the position difference.
  const q = E.randn([1, 1, 1, 4], E.makeRng(1), 1), k = E.randn([1, 1, 1, 4], E.makeRng(2), 1);
  const dot = (a, b) => a.data.reduce((s, v, i) => s + v * b.data[i], 0);
  const s1 = dot(E.rope(q, [3], 10000), E.rope(k, [1], 10000));
  const s2 = dot(E.rope(q, [10], 10000), E.rope(k, [8], 10000));
  assert.ok(Math.abs(s1 - s2) < 1e-10);
});

test('repeatKV', () => {
  gradCheck('repeatKV', [rt([2, 2, 3, 4])], (x) => E.repeatKV(x, 3));
  const x = E.tensor([1, 2], [1, 2, 1, 1]);
  assert.deepEqual(Array.from(E.repeatKV(x, 2).data), [1, 1, 2, 2]);
});

test('concat and slice', () => {
  gradCheck('concat axis0', [rt([2, 3]), rt([1, 3])], (a, b) => E.concat([a, b], 0));
  gradCheck('concat axis1', [rt([2, 3]), rt([2, 2]), rt([2, 1])], (a, b, c) => E.concat([a, b, c], 1));
  gradCheck('concat axis2 of 4d', [rt([1, 2, 2, 3]), rt([1, 2, 3, 3])], (a, b) => E.concat([a, b], 2));
  gradCheck('slice axis1', [rt([2, 5, 3])], (x) => E.slice(x, 1, 1, 4));
  gradCheck('slice axis-1', [rt([2, 5])], (x) => E.slice(x, -1, 2, 5));
  const x = E.tensor([[1, 2, 3], [4, 5, 6]]);
  assert.deepEqual(E.slice(x, 1, 1, 3).toArray(), [[2, 3], [5, 6]]);
  assert.deepEqual(E.concat([x, x], 0).toArray(), [[1, 2, 3], [4, 5, 6], [1, 2, 3], [4, 5, 6]]);
});

test('crossEntropy without and with a mask', () => {
  const targets = new Int32Array([1, 0, 3, 2, 2, 1]);
  gradCheck('crossEntropy', [rt([6, 4])], (l) => E.crossEntropy(l, targets));
  const mask = new Float64Array([1, 0, 1, 1, 0, 0]);
  gradCheck('crossEntropy masked', [rt([6, 4])], (l) => E.crossEntropy(l, targets, mask));
  gradCheck('crossEntropy 3d', [rt([2, 3, 4])], (l) => E.crossEntropy(l, targets));
  // Value: uniform logits give log(V); a mask averages over unmasked rows only.
  const uniform = E.zeros([6, 4]);
  assert.ok(Math.abs(E.crossEntropy(uniform, targets).item() - Math.log(4)) < 1e-12);
  const logits = rt([6, 4]);
  const full = E.crossEntropy(logits, targets, new Float64Array(6).fill(1)).item();
  const one = E.crossEntropy(logits, targets, new Float64Array([0, 0, 0, 1, 0, 0])).item();
  const row3 = -E.logSoftmax(logits).data[3 * 4 + 2];
  assert.ok(Math.abs(one - row3) < 1e-12, 'a single unmasked row gives that row\'s loss');
  assert.notEqual(full, one);
  // A tiny target probability must give a large finite loss (not log(0)), also in float32.
  E.setArrayType(Float32Array);
  const extreme = E.tensor([[0, 200]], undefined, { requiresGrad: true });
  const hugeLoss = E.crossEntropy(extreme, new Int32Array([0]));
  hugeLoss.backward();
  assert.ok(Math.abs(hugeLoss.item() - 200) < 1e-4, `loss ${hugeLoss.item()}`);
  assert.deepEqual(Array.from(extreme.grad), [-1, 1]);
  E.setArrayType(Float64Array);
  // All rows masked: loss 0 and no NaN.
  assert.equal(E.crossEntropy(logits, targets, new Float64Array(6)).item(), 0);
});

test('backward twice does not double-count intermediate gradients', () => {
  const x = rt([3]);
  const loss = E.sum(E.mul(E.exp(x), E.exp(x)));
  loss.backward();
  const first = Array.from(x.grad);
  x.zeroGrad();
  loss.backward();
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(x.grad[i] - first[i]) < 1e-12);
});

// Independent bfloat16 reference: float32 bits, round to nearest even on the low 16 bits.
function bf16Reference(x) {
  const f = new Float32Array([x]);
  const u = new Uint32Array(f.buffer);
  u[0] = ((u[0] + 0x7fff + ((u[0] >>> 16) & 1)) & 0xffff0000) >>> 0;
  return f[0];
}

test('onlineSoftmax equals softmax; fp16 and bf16 rounding of known values', () => {
  const values = new Float64Array([3, -1, 7, 7.5, 0, 2]);
  const ordinary = E.softmax(E.tensor(Array.from(values), [1, 6])).data;
  const online = E.onlineSoftmax(values);
  for (let i = 0; i < 6; i++) assert.ok(Math.abs(ordinary[i] - online[i]) < 1e-14);
  // Large values: the naive formula would overflow, the online one must not.
  const big = E.onlineSoftmax(new Float64Array([1000, 1001, 999]));
  assert.ok(Math.abs(big.reduce((s, v) => s + v, 0) - 1) < 1e-12);
  const steps = E.onlineSoftmaxSteps(values);
  assert.equal(steps.at(-1).max, 7.5);
  assert.ok(Math.abs(steps.at(-1).sum - values.reduce((s, v) => s + Math.exp(v - 7.5), 0)) < 1e-12);

  assert.equal(E.roundToFp16(1 / 3), 0.333251953125); // 0x3555
  assert.equal(E.roundToFp16(65504), 65504); // the largest fp16 number
  assert.equal(E.roundToFp16(65519), 65504); // below the halfway point to 65536
  assert.equal(E.roundToFp16(65520), Infinity); // halfway, ties to even -> overflows
  assert.equal(E.roundToFp16(1e-8), 0); // below half the smallest subnormal 2^-24
  assert.equal(E.roundToFp16(2 ** -24), 2 ** -24);
  assert.equal(E.roundToFp16(1e-5), 168 * 2 ** -24); // subnormal: 1e-5 / 2^-24 = 167.77 -> 168 steps
  assert.equal(E.roundToFp16(1 + 2 ** -11), 1); // tie rounds to even (1.0)
  assert.equal(E.roundToFp16(1 + 3 * 2 ** -11), 1 + 2 ** -9); // tie rounds to even (up)
  assert.equal(E.roundToFp16(-0.1), -0.0999755859375);
  assert.equal(E.roundToBf16(1 / 3), 0.333984375); // 0x3EAB
  assert.equal(E.roundToBf16(65504), 65536); // bf16 has only 8 significant bits
  assert.equal(E.roundToBf16(1e-8), bf16Reference(1e-8)); // keeps its magnitude, loses digits
  assert.ok(Math.abs(E.roundToBf16(1e-8) - 1e-8) / 1e-8 < 2 ** -8);

  // Compare with independent references over many magnitudes, ties and subnormals.
  const samples = [];
  const r = E.makeRng(5);
  for (let i = 0; i < 4000; i++) samples.push((r.next() - 0.5) * Math.pow(2, r.int(60) - 40));
  for (const v of samples) {
    assert.equal(E.roundToBf16(v), bf16Reference(v), `bf16 of ${v}`);
    if (typeof Math.f16round === 'function') assert.equal(E.roundToFp16(v), Math.f16round(v), `fp16 of ${v}`);
  }
  // Arrays are rounded element by element and keep their type.
  const arr = E.roundToFp16(new Float32Array([1 / 3, 1e-8]));
  assert.ok(arr instanceof Float32Array && arr[1] === 0);
});

test('onlineSoftmax equals softmax also with -Infinity entries (masked rows)', () => {
  const cases = [
    [-Infinity, 1, 2, 3], [1, -Infinity, 2], [-Infinity, -Infinity, 0.5, -Infinity, 2], [3, -Infinity, -Infinity],
    [-Infinity, -Infinity, -Infinity], [-Infinity], [0],
  ];
  for (const values of cases) {
    const ordinary = E.softmax(E.tensor(values, [1, values.length])).data;
    const online = E.onlineSoftmax(Float64Array.from(values));
    for (let i = 0; i < values.length; i++) {
      assert.ok(Number.isFinite(online[i]), `finite for ${values}`);
      assert.ok(Math.abs(online[i] - ordinary[i]) < 1e-14, `${values}[${i}]: ${online[i]} vs ${ordinary[i]}`);
    }
    for (const step of E.onlineSoftmaxSteps(Float64Array.from(values))) assert.ok(!Number.isNaN(step.sum) && !Number.isNaN(step.rescale));
  }
});

test('reshape rejects a -1 that does not divide; crossEntropy rejects out-of-range targets', () => {
  assert.throws(() => E.reshape(E.zeros([6]), [4, -1]), /cannot become/);
  assert.deepEqual(E.reshape(E.zeros([6]), [3, -1]).shape, [3, 2]);
  const logits = E.zeros([2, 4]);
  assert.throws(() => E.crossEntropy(logits, Int32Array.of(0, 4)), /outside 0\.\.3/); // target >= V
  assert.throws(() => E.crossEntropy(logits, Int32Array.of(-1, 0)), /outside 0\.\.3/); // target < 0
  assert.throws(() => E.crossEntropy(logits, [0, 1.5]), /outside/); // not an integer
  assert.equal(E.crossEntropy(logits, Int32Array.of(3, 0)).item(), Math.log(4)); // valid edges
});
