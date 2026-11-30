// LoRA and quantization.
import test from 'node:test';
import assert from 'node:assert/strict';
import { gradCheck, checkParams, randomizeParams } from './engine-helpers.mjs';
import * as E from '../docs/assets/js/engine/index.js';

E.setArrayType(Float64Array);

function batch(B, T, V, seed) {
  const rng = E.makeRng(seed);
  const ids = new Int32Array(B * T), targets = new Int32Array(B * T);
  for (let i = 0; i < B * T; i++) { ids[i] = rng.int(V); targets[i] = rng.int(V); }
  return { ids, targets };
}

test('LoRA linear: gradient check on x, A, B (B non-zero), base weight and bias', () => {
  const rng = E.makeRng(2);
  const lin = new E.Linear(6, 5, { bias: true, rng, std: 0.7 });
  lin.bias.data.set([0.3, -0.2, 0.1, 0.5, -0.4]);
  lin.lora = new E.LoRAAdapter(6, 5, 3, 6, rng); // scale = alpha / rank = 2
  lin.lora.B.data.set(E.randn([5, 3], rng, 0.8).data);
  assert.equal(lin.lora.scale, 2);
  const x = E.randn([2, 4, 6], rng, 1, { requiresGrad: true });
  const g = gradCheck('lora linear', [x, lin.lora.A, lin.lora.B, lin.weight, lin.bias], (xx) => lin.forward(xx));
  assert.ok(g.every((arr) => arr.some((v) => Math.abs(v) > 1e-6)));
  // The formula: y = x W + b + scale * x A^T B^T, checked by hand on a single row.
  const row = E.randn([1, 6], rng, 1);
  const y = lin.forward(row).data;
  for (let o = 0; o < 5; o++) {
    let expected = lin.bias.data[o];
    for (let i = 0; i < 6; i++) expected += row.data[i] * lin.weight.data[i * 5 + o];
    for (let r = 0; r < 3; r++) {
      let down = 0;
      for (let i = 0; i < 6; i++) down += row.data[i] * lin.lora.A.data[r * 6 + i];
      expected += 2 * down * lin.lora.B.data[o * 3 + r];
    }
    assert.ok(Math.abs(y[o] - expected) < 1e-12);
  }
});

test('applyLoRA: freezes the base, starts as the identity, trains only A and B, merges back exactly', () => {
  const cfg = { ...E.ARCH.modern, vocabSize: 11, contextLength: 8, dModel: 8, nLayers: 2, nHeads: 4, seed: 3 };
  const model = new E.GPT(cfg);
  randomizeParams(model, 3);
  const { ids, targets } = batch(2, 6, 11, 5);
  const baseLogits = Float64Array.from(model.forward(ids, 2, 6).data);
  const baseCount = model.paramCount();

  const rng = E.makeRng(10);
  const { adapted, trainable } = E.applyLoRA(model, { rank: 2, alpha: 4, targets: ['attn.q', 'attn.v'], rng });
  assert.deepEqual(adapted, ['block0.attn.q', 'block0.attn.v', 'block1.attn.q', 'block1.attn.v']);
  // Same function at the start (B = 0), far fewer trainable numbers.
  assert.deepEqual(Array.from(model.forward(ids, 2, 6).data), Array.from(baseLogits));
  // Per layer: q is 8 -> 8 (A 2x8 + B 8x2 = 32), v is 8 -> 4 (A 2x8 + B 4x2 = 24): 56 * 2 layers.
  assert.equal(trainable, 112);
  assert.equal(model.paramCount({ trainableOnly: true }), 112);
  assert.ok(model.paramCount() > baseCount);
  for (const { name, tensor } of model.parameters()) {
    assert.equal(tensor.requiresGrad, name.includes('.lora.'), name);
  }
  assert.throws(() => E.applyLoRA(model), /already/);

  // Training updates only the adapters; the base weights stay bit-for-bit the same.
  const before = new Map(model.parameters().filter((p) => !p.name.includes('.lora.')).map((p) => [p.name, Float64Array.from(p.tensor.data)]));
  const opt = new E.AdamW({ lr: 0.02, weightDecay: 0 });
  const lossBefore = model.loss(ids, targets, 2, 6).item();
  for (let step = 0; step < 60; step++) {
    model.zeroGrad();
    model.loss(ids, targets, 2, 6).backward();
    opt.step(model.parameters());
  }
  const lossAfter = model.loss(ids, targets, 2, 6).item();
  assert.ok(lossAfter < lossBefore - 0.1, `LoRA training lowers the loss: ${lossBefore} -> ${lossAfter}`);
  for (const { name, tensor } of model.parameters()) {
    if (name.includes('.lora.')) continue;
    assert.deepEqual(Array.from(tensor.data), Array.from(before.get(name)), `${name} must not change`);
    assert.equal(tensor.grad, null, `${name} must receive no gradient`);
  }
  assert.ok(model.parameters().filter((p) => p.name.endsWith('.lora.B')).every((p) => p.tensor.data.some((v) => v !== 0)));

  // The gradient of the adapters matches finite differences.
  checkParams('lora model', model.trainableParameters(), () => model.loss(ids, targets, 2, 6), { perTensor: 4 });

  // Clone and JSON keep the adapters.
  const adaptedLogits = Float64Array.from(model.forward(ids, 2, 6).data);
  const copy = model.clone();
  assert.deepEqual(Array.from(copy.forward(ids, 2, 6).data), Array.from(adaptedLogits));
  assert.equal(copy.paramCount({ trainableOnly: true }), 112);
  const reloaded = E.GPT.fromJSON(JSON.stringify(model.toJSON()));
  assert.equal(reloaded.paramCount({ trainableOnly: true }), 112);
  assert.deepEqual(reloaded.config, model.config);
  const reloadedLogits = reloaded.forward(ids, 2, 6).data;
  for (let i = 0; i < reloadedLogits.length; i++) assert.ok(Math.abs(reloadedLogits[i] - adaptedLogits[i]) < 1e-5); // weights go through float32

  // Merging folds B A into the weights: same logits, no adapters, all weights trainable again.
  assert.equal(E.mergeLoRA(model), 4);
  const mergedLogits = model.forward(ids, 2, 6).data;
  for (let i = 0; i < mergedLogits.length; i++) assert.ok(Math.abs(mergedLogits[i] - adaptedLogits[i]) < 1e-12);
  assert.equal(model.paramCount(), baseCount);
  assert.ok(model.parameters().every((p) => p.tensor.requiresGrad));
  assert.equal(model.loraConfig, null);
  assert.throws(() => E.mergeLoRA(model), /no adapters/);
});

test('a failed applyLoRA leaves the model trainable; a later valid applyLoRA + merge restores everything', () => {
  const model = new E.GPT({ vocabSize: 7, contextLength: 4, dModel: 8, nLayers: 1, nHeads: 2, seed: 2, initStd: 0.3 });
  const { ids, targets } = batch(2, 4, 7, 3);
  assert.throws(() => E.applyLoRA(model, { targets: ['nothing.here'] }), /no layer/);
  assert.ok(model.parameters().every((p) => p.tensor.requiresGrad), 'nothing was frozen by the failed call');
  assert.equal(model.loraConfig, null);
  // The SAME model still trains: its parameters change.
  const before = model.parameters().map((p) => Float64Array.from(p.tensor.data));
  const opt = new E.AdamW({ lr: 0.05 });
  model.zeroGrad();
  model.loss(ids, targets, 2, 4).backward();
  opt.step(model.parameters());
  const changed = model.parameters().filter((p, i) => p.tensor.data.some((v, j) => v !== before[i][j])).length;
  assert.ok(changed >= model.parameters().length - 2, `${changed} of ${model.parameters().length} tensors changed`);
  // Valid LoRA after the failure, then merge: everything trainable again.
  E.applyLoRA(model, { rank: 2, targets: ['attn.q'] });
  assert.ok(model.parameters().some((p) => !p.tensor.requiresGrad));
  E.mergeLoRA(model);
  assert.ok(model.parameters().every((p) => p.tensor.requiresGrad));
});

test('applyLoRA: unknown target is an error; targets work on other layers (mlp.up)', () => {
  const model = new E.GPT({ vocabSize: 7, contextLength: 4, dModel: 8, nLayers: 1, nHeads: 2 });
  assert.throws(() => E.applyLoRA(model, { targets: ['nothing.here'] }), /no layer/);
  const model2 = new E.GPT({ vocabSize: 7, contextLength: 4, dModel: 8, nLayers: 1, nHeads: 2 });
  assert.deepEqual(E.applyLoRA(model2, { rank: 1, targets: ['mlp.up', 'lm_head'] }).adapted, ['block0.mlp.up', 'lm_head']);
});

test('int8 and int4 round trip: bounded error, int4 larger, dequant is q * scale (per column and per row)', () => {
  const t = E.randn([16, 32], E.makeRng(1), 1);
  const errors = {};
  for (const axis of [-1, 0]) {
    for (const bits of [8, 4]) {
      const qt = E.quantizeTensor(t, bits, { axis });
      const qmax = bits === 8 ? 127 : 7;
      const channels = axis === 0 ? 16 : 32;
      assert.ok(qt.q instanceof Int8Array && qt.scale.length === channels);
      assert.ok(qt.q.every((v) => v >= -qmax && v <= qmax));
      const back = qt.dequant();
      assert.deepEqual(back.shape, [16, 32]);
      let total = 0;
      for (let r = 0; r < 16; r++) {
        for (let j = 0; j < 32; j++) {
          const i = r * 32 + j;
          const scale = qt.scale[axis === 0 ? r : j];
          assert.equal(back.data[i], qt.q[i] * scale);
          const err = Math.abs(back.data[i] - t.data[i]);
          assert.ok(err <= scale / 2 + 1e-6, 'rounding error is at most half a step'); // 1e-6: scale is stored as float32
          total += err;
        }
      }
      errors[`${axis}/${bits}`] = total / t.size;
    }
    assert.ok(errors[`${axis}/8`] < 0.01);
    assert.ok(errors[`${axis}/4`] > 8 * errors[`${axis}/8`]);
  }
  console.log(`quantization of N(0,1) weights: int8 mean abs error ${errors['-1/8'].toExponential(2)}, int4 ${errors['-1/4'].toExponential(2)} (per column)`);
  // Default axis is per column: a column of large numbers does not ruin a column of small ones.
  const mixed = E.tensor([[100, 0.01], [-100, -0.02], [50, 0.005]]);
  const perColumn = E.quantizeTensor(mixed, 8);
  assert.equal(perColumn.scale.length, 2);
  assert.ok(Math.abs(perColumn.dequant().data[1] - 0.01) < 0.0001);
  // ...while per row, the small numbers in a row with a big one are lost.
  const perRow = E.quantizeTensor(mixed, 8, { axis: 0 });
  assert.equal(perRow.scale.length, 3);
  assert.equal(perRow.dequant().data[1], 0); // 0.01 against a row maximum of 100
  // A 3-D tensor and a 1-D tensor.
  assert.equal(E.quantizeTensor(E.randn([2, 3, 4], E.makeRng(1), 1), 8).scale.length, 4);
  assert.equal(E.quantizeTensor(E.randn([2, 3, 4], E.makeRng(1), 1), 8, { axis: 0 }).scale.length, 2);
  assert.equal(E.quantizeTensor(E.tensor([1, 2, 3]), 8).scale.length, 1);
  assert.ok(E.quantizeTensor(E.zeros([2, 3]), 8).dequant().data.every((v) => v === 0));
  assert.throws(() => E.quantizeTensor(t, 5));
  assert.throws(() => E.quantizeTensor(t, 8, { axis: 1 }));
});

test('quantizeModel: a copy whose loss stays close at int8 and degrades more at int4', () => {
  E.setArrayType(Float32Array);
  try {
    const V = 16, T = 8, B = 4;
    const model = new E.GPT({ ...E.ARCH.modern, vocabSize: V, contextLength: T, dModel: 32, nLayers: 2, nHeads: 4, seed: 2 });
    const { ids, targets } = batch(B, T, V, 33);
    const opt = new E.AdamW({ lr: 0.01, weightDecay: 0 });
    for (let step = 0; step < 80; step++) {
      model.zeroGrad();
      model.loss(ids, targets, B, T).backward();
      opt.step(model.parameters());
    }
    const original = model.loss(ids, targets, B, T).item();
    const weightsBefore = Float32Array.from(model.wte.weight.data);
    const q8 = E.quantizeModel(model, 8), q4 = E.quantizeModel(model, 4);
    const loss8 = q8.loss(ids, targets, B, T).item(), loss4 = q4.loss(ids, targets, B, T).item();
    console.log(`quantizeModel loss: float32 ${original.toFixed(4)}, int8 ${loss8.toFixed(4)}, int4 ${loss4.toFixed(4)}`);
    assert.deepEqual(Array.from(model.wte.weight.data), Array.from(weightsBefore), 'the original is not modified');
    assert.notDeepEqual(Array.from(q8.wte.weight.data), Array.from(weightsBefore));
    assert.ok(Math.abs(loss8 - original) < 0.05, `int8 loss ${loss8} vs ${original}`);
    assert.ok(loss4 > loss8, 'int4 is less faithful than int8');
    // The loss of this tiny memorising model barely moves, so also compare the logits themselves.
    const ref = model.forward(ids, B, T).data;
    const meanDiff = (m) => { const l = m.forward(ids, B, T).data; let s = 0; for (let i = 0; i < l.length; i++) s += Math.abs(l[i] - ref[i]); return s / l.length; };
    const d8 = meanDiff(q8), d4 = meanDiff(q4);
    console.log(`quantizeModel mean abs logit change: int8 ${d8.toExponential(2)}, int4 ${d4.toExponential(2)}`);
    assert.ok(d8 < 0.05 && d4 > 4 * d8);
    assert.ok(loss4 > original);
    assert.equal(q8.quantization.bits, 8);
    assert.ok(q8.quantization.bytesQuantized < q8.quantization.bytesFloat32 / 3);
    assert.ok(q4.quantization.bytesQuantized < q8.quantization.bytesQuantized);
  } finally {
    E.setArrayType(Float64Array);
  }
});
