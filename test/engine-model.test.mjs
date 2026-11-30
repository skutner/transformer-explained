// Whole-model tests: gradients, overfitting, KV cache, tape, determinism, JSON.
import test from 'node:test';
import assert from 'node:assert/strict';
import { checkParams, randomizeParams } from './engine-helpers.mjs';
import * as E from '../docs/assets/js/engine/index.js';

// Run fn with a given typed array for new tensors, then restore Float64 for the file.
function withArrayType(Type, fn) {
  E.setArrayType(Type);
  try {
    return fn();
  } finally {
    E.setArrayType(Float64Array);
  }
}

const PRESETS = ['original2017', 'gpt2', 'modern'];
const SMALL = { vocabSize: 11, contextLength: 12, dModel: 8, nLayers: 2, nHeads: 4, seed: 3 };
const smallModel = (preset, extra = {}) => new E.GPT({ ...SMALL, ...E.ARCH[preset], ...extra });

function batch(B, T, V, seed) {
  const rng = E.makeRng(seed);
  const ids = new Int32Array(B * T), targets = new Int32Array(B * T);
  for (let i = 0; i < B * T; i++) { ids[i] = rng.int(V); targets[i] = rng.int(V); }
  return { ids, targets };
}

test('every nn class can be built exactly as DEVELOPMENT.md section 2 writes it (shapes and names only)', () => {
  withArrayType(Float64Array, () => {
    const x = E.randn([2, 5, 8], E.makeRng(1), 1);
    const emb = new E.Embedding(10, 8);
    assert.deepEqual(emb.forward(Int32Array.of(1, 2, 3), [3]).shape, [3, 8]);
    const lin = new E.Linear(8, 4, { bias: true });
    assert.deepEqual(lin.forward(x).shape, [2, 5, 4]);
    assert.deepEqual(new E.RMSNorm(8).forward(x).shape, [2, 5, 8]);
    assert.deepEqual(new E.LayerNorm(8).forward(x).shape, [2, 5, 8]);
    // Attention(cfg), MLP(cfg), Block(cfg) take a partial config (and resolve it), forward(x) needs no context.
    const attn = new E.Attention({ dModel: 8, nHeads: 2 });
    assert.deepEqual(attn.forward(x).shape, [2, 5, 8]);
    assert.ok(attn.parameters().every((p) => Number.isFinite(p.tensor.data[0])));
    assert.notDeepEqual(Array.from(attn.q.weight.data), Array.from(attn.o.weight.data)); // not the same random numbers
    assert.notDeepEqual(Array.from(attn.k.weight.data), Array.from(attn.v.weight.data));
    assert.deepEqual(attn.parameters().map((p) => p.name), ['q.weight', 'k.weight', 'v.weight', 'o.weight']);
    assert.deepEqual(new E.MLP({ dModel: 8 }).forward(x).shape, [2, 5, 8]);
    assert.deepEqual(new E.MLP({ dModel: 8, mlp: 'swiglu' }).forward(x).shape, [2, 5, 8]);
    for (const preset of PRESETS) {
      const block = new E.Block({ dModel: 8, nHeads: 4, ...E.ARCH[preset] });
      assert.deepEqual(block.forward(x).shape, [2, 5, 8]);
      const { tape } = E.record(() => block.forward(x));
      assert.ok(tape.nodes.some((n) => n.path === 'attn.q'), 'children are named');
    }
    // A GPT with only partial config also builds and returns logits of the right shape.
    // (Values of attention, blocks and the rest are checked in engine-reference.test.mjs.)
    assert.deepEqual(new E.GPT({ vocabSize: 5, dModel: 8, nHeads: 2 }).forward(Int32Array.of(0, 1), 1, 2).shape, [1, 2, 5]);
  });
});

test('presets build the intended architectures', () => {
  withArrayType(Float64Array, () => {
    const names = (m) => m.parameters().map((p) => p.name);
    const o = smallModel('original2017'), g = smallModel('gpt2'), m = smallModel('modern');
    assert.ok(names(o).includes('block0.attn.q.bias') && !names(o).includes('norm_f.weight')); // post-norm: no final norm
    assert.ok(names(g).includes('wpe.weight') && !names(g).includes('lm_head.weight')); // learned positions, tied head
    assert.ok(names(m).includes('block0.mlp.gate.weight') && !names(m).includes('block0.attn.q.bias') && !names(m).includes('wpe.weight'));
    assert.equal(m.config.nKVHeads, 2); // GQA: 4 query heads share 2 key/value heads
    assert.deepEqual(m.blocks[0].attn.k.weight.shape, [8, 4]); // 2 KV heads * head size 2
    assert.equal(g.config.nKVHeads, 4);
    assert.equal(m.config.mlpHidden, Math.round((8 * 8) / 3));
    // PLAN section 5 toy model: 4 wide, 2 heads, MLP 8, RMSNorm, with and without RoPE.
    for (const positions of ['rope', 'none']) {
      const toy = new E.GPT({ vocabSize: 6, contextLength: 4, dModel: 4, nLayers: 1, nHeads: 2, mlpHidden: 8, norm: 'rmsnorm', mlp: 'swiglu', positions });
      assert.deepEqual(toy.forward(Int32Array.of(0, 1, 2, 3), 1, 4).shape, [1, 4, 6]);
    }
  });
});

for (const preset of PRESETS) {
  test(`whole-GPT gradient check: ${preset} (every parameter tensor sampled)`, () => {
    withArrayType(Float64Array, () => {
      const model = smallModel(preset);
      randomizeParams(model, 11);
      const { ids, targets } = batch(2, 5, SMALL.vocabSize, 21);
      const result = checkParams(preset, model.parameters(), () => model.loss(ids, targets, 2, 5));
      assert.ok(result.checked >= model.parameters().length * 3);
      // The same with a loss mask.
      const mask = new Float64Array([1, 1, 0, 1, 0, 0, 1, 1, 1, 0]);
      checkParams(`${preset} masked`, model.parameters(), () => model.loss(ids, targets, 2, 5, mask), { perTensor: 2, seed: 9 });
    });
  });
}

test('embedScale: config resolution, validation, tape node and gradients (input-side-only is asserted in engine-reference.test.mjs)', () => {
  withArrayType(Float64Array, () => {
    assert.equal(smallModel('original2017').config.embedScale, Math.sqrt(8));
    assert.equal(smallModel('gpt2').config.embedScale, 1);
    assert.equal(smallModel('modern').config.embedScale, 1);
    assert.equal(smallModel('gpt2', { embedScale: 'sqrt' }).config.embedScale, Math.sqrt(8));
    assert.throws(() => smallModel('gpt2', { embedScale: -1 }));
    // Tied gpt2 with a scale of 3: whole-model gradient check (wte gets gradient from both ends).
    const model = smallModel('gpt2', { embedScale: 3 });
    randomizeParams(model, 4);
    const { ids, targets } = batch(2, 5, SMALL.vocabSize, 6);
    checkParams('gpt2 embedScale 3', model.parameters(), () => model.loss(ids, targets, 2, 5));
    // The scale multiplies the token embedding before the positions are added.
    const plain = smallModel('gpt2', { embedScale: 1 });
    plain.loadStateDict(model.stateDict());
    const a = E.record(() => model.forward(ids, 2, 5)).tape.nodes.find((n) => n.op === 'mulScalar');
    assert.ok(a && a.meta.value === 3 && a.path === '');
    assert.notDeepEqual(Array.from(plain.forward(ids, 2, 5).data), Array.from(model.forward(ids, 2, 5).data));
  });
});

test('gradient check with a shifted start position (rope positions flow into the gradient)', () => {
  withArrayType(Float64Array, () => {
    const model = smallModel('modern');
    randomizeParams(model, 2);
    const { ids, targets } = batch(1, 4, SMALL.vocabSize, 4);
    checkParams('modern startPos', model.parameters(),
      () => E.crossEntropy(model.forward(ids, 1, 4, { startPos: 3 }), targets), { perTensor: 2 });
  });
});

test('overfit one batch: loss < 0.05 within 300 AdamW steps (modern preset)', () => {
  withArrayType(Float32Array, () => {
    const B = 4, T = 8, V = 16;
    const model = new E.GPT({ ...E.ARCH.modern, vocabSize: V, contextLength: T, dModel: 32, nLayers: 2, nHeads: 4, seed: 1 });
    const { ids, targets } = batch(B, T, V, 77);
    const opt = new E.AdamW({ lr: 0.01, weightDecay: 0 });
    const first = model.loss(ids, targets, B, T).item();
    let last = first;
    let stepsNeeded = -1;
    for (let step = 1; step <= 300; step++) {
      model.zeroGrad();
      const loss = model.loss(ids, targets, B, T);
      loss.backward();
      E.clipGradNorm(model.parameters(), 1);
      opt.step(model.parameters());
      last = loss.item();
      if (stepsNeeded < 0 && last < 0.05) stepsNeeded = step;
    }
    const final = model.loss(ids, targets, B, T).item();
    console.log(`overfit: loss ${first.toFixed(3)} -> ${final.toFixed(4)}, first below 0.05 at step ${stepsNeeded}`);
    assert.ok(first > 2, 'starts near log(V)');
    assert.ok(final < 0.05, `final loss ${final}`);
  });
});

function maxAbsDiff(a, b) {
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

// Logits [B,Tc,V] from the cache path versus the same rows of the full forward [B,T,V].
function compareChunk(full, chunk, B, T, V, start, Tc) {
  let worst = 0;
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < Tc; t++) {
      const f = full.data.subarray((b * T + start + t) * V, (b * T + start + t + 1) * V);
      const c = chunk.data.subarray((b * Tc + t) * V, (b * Tc + t + 1) * V);
      worst = Math.max(worst, maxAbsDiff(f, c));
    }
  }
  return worst;
}

for (const [Type, limit] of [[Float64Array, 1e-5], [Float32Array, 1e-4]]) {
  for (const preset of PRESETS) {
    test(`KV cache equals the full forward pass: ${preset}, ${Type.name}`, () => {
      withArrayType(Type, () => {
        const B = 2, T = 10, V = SMALL.vocabSize;
        const model = smallModel(preset);
        randomizeParams(model, 5);
        const { ids } = batch(B, T, V, 8);
        const full = model.forward(ids, B, T);
        const cache = model.createCache();
        // Row-wise slices of the ids: columns [from, to) of every batch row.
        const columns = (from, to) => {
          const out = new Int32Array(B * (to - from));
          for (let b = 0; b < B; b++) for (let t = from; t < to; t++) out[b * (to - from) + t - from] = ids[b * T + t];
          return out;
        };
        let worst = 0;
        const run = (from, to) => {
          const chunk = model.forward(columns(from, to), B, to - from, { cache });
          worst = Math.max(worst, compareChunk(full, chunk, B, T, V, from, to - from));
        };
        run(0, 4); // multi-token prefill
        run(4, 7); // multi-token chunk on a non-empty cache: tests the mask offset
        for (let t = 7; t < T; t++) run(t, t + 1); // single-token steps
        assert.equal(cache.length, T);
        console.log(`kv cache ${preset} ${Type.name}: max abs logit difference ${worst.toExponential(2)}`);
        assert.ok(worst < limit, `max difference ${worst}`);
      });
    });
  }
}

test('generate: with and without the cache give identical ids, also past contextLength', () => {
  withArrayType(Float64Array, () => {
    for (const preset of PRESETS) {
      const model = smallModel(preset);
      randomizeParams(model, 6);
      const prompt = Int32Array.of(1, 4, 2);
      const n = 20; // 3 + 20 > contextLength 12: the window slides
      const a = model.generate(prompt, n, null, E.makeRng(1), { useCache: true });
      const b = model.generate(prompt, n, null, E.makeRng(1), { useCache: false });
      assert.equal(a.length, 3 + n);
      assert.deepEqual(Array.from(a), Array.from(b), `${preset} greedy`);
      const opts = { temperature: 0.9, topK: 5 };
      const c = model.generate(prompt, n, opts, E.makeRng(42), { useCache: true });
      const d = model.generate(prompt, n, opts, E.makeRng(42), { useCache: false });
      assert.deepEqual(Array.from(c), Array.from(d), `${preset} sampled`);
      assert.deepEqual(Array.from(c.slice(0, 3)), [1, 4, 2]);
      const e = model.generate(prompt, 5, (logits, r) => E.sample(logits, { temperature: 1 }, r), E.makeRng(3));
      assert.equal(e.length, 8);
    }
  });
});

test('recordAttention keeps causal softmax probabilities [B,H,T,T]', () => {
  withArrayType(Float64Array, () => {
    const model = smallModel('gpt2');
    const { ids } = batch(2, 5, SMALL.vocabSize, 3);
    model.forward(ids, 2, 5, { recordAttention: true });
    for (const block of model.blocks) {
      const { data, shape } = block.attn.lastAttention;
      assert.deepEqual(shape, [2, 4, 5, 5]);
      for (let row = 0; row < 2 * 4 * 5; row++) {
        const i = row % 5;
        let total = 0;
        for (let j = 0; j < 5; j++) {
          total += data[row * 5 + j];
          if (j > i) assert.equal(data[row * 5 + j], 0);
        }
        assert.ok(Math.abs(total - 1) < 1e-12);
      }
    }
  });
});

test('the tape: gpt2 forward records scoped nodes, inputs come earlier, backward fills grads', () => {
  withArrayType(Float64Array, () => {
    const model = smallModel('gpt2');
    const { ids, targets } = batch(2, 4, SMALL.vocabSize, 12);
    const { result: loss, tape } = E.record(() => model.loss(ids, targets, 2, 4));
    const nodes = tape.nodes;
    const paths = new Set(nodes.map((n) => n.path));
    assert.ok(paths.has('block0.attn') && paths.has('block0.attn.q') && paths.has('block0.mlp.up') && paths.has('lm_head'));
    // Every input id appears earlier in the list (not just "has a smaller number").
    const position = new Map();
    nodes.forEach((n, index) => {
      assert.ok(!position.has(n.id), 'ids are unique');
      for (const input of n.inputs) {
        assert.ok(position.has(input), `node ${n.id} (${n.op}) uses ${input} before it appears`);
        assert.ok(input < n.id);
      }
      position.set(n.id, index);
      assert.equal(n.tensor.id, n.id);
      assert.deepEqual(n.shape, n.tensor.shape);
    });
    // Leaves: parameters are 'param', the token ids are an 'input' node feeding the embedding.
    assert.ok(nodes.some((n) => n.op === 'param' && n.path === 'wte.weight'));
    const idNode = nodes.find((n) => n.op === 'input');
    assert.ok(idNode && nodes.some((n) => n.op === 'embedding' && n.inputs.includes(idNode.id)));
    assert.ok(nodes.some((n) => n.op === 'softmax' && n.path === 'block0.attn'));
    assert.equal(nodes.at(-1).op, 'crossEntropy');
    // Backward fills a gradient for every recorded tensor that needs one.
    loss.backward();
    for (const n of nodes) {
      if (n.tensor.requiresGrad) {
        assert.ok(n.tensor.grad !== null, `${n.op} at ${n.path} has no gradient`);
        for (const v of n.tensor.grad) assert.ok(Number.isFinite(v));
      } else {
        assert.equal(n.tensor.grad, null);
      }
    }
    assert.ok(model.wte.weight.grad.some((v) => v !== 0));
  });
});

test('scope restores the path after an exception; noGrad builds no graph', () => {
  withArrayType(Float64Array, () => {
    assert.throws(() => E.scope('a', () => { throw new Error('x'); }), /x/);
    assert.equal(E.currentScopePath(), '');
    E.scope('a', () => E.scope('b', () => assert.equal(E.currentScopePath(), 'a.b')));
    const x = E.tensor([1, 2], undefined, { requiresGrad: true });
    const y = E.noGrad(() => E.mul(x, x));
    assert.equal(y.requiresGrad, false);
    assert.equal(y.inputs.length, 0);
  });
});

test('the same seed gives identical training runs; another seed differs', () => {
  const run = (seed) => withArrayType(Float32Array, () => {
    const model = new E.GPT({ ...E.ARCH.modern, vocabSize: 12, contextLength: 8, dModel: 16, nLayers: 2, nHeads: 4, seed });
    const text = Int32Array.from({ length: 200 }, (_, i) => (i * 7 + (i >> 3)) % 12);
    const rng = E.makeRng(seed);
    const opt = new E.AdamW({ lr: 0.01 });
    const losses = [];
    for (let step = 0; step < 15; step++) {
      const { x, y } = E.makeBatches(text, 4, 8, rng);
      model.zeroGrad();
      const loss = model.loss(x, y, 4, 8);
      loss.backward();
      opt.step(model.parameters());
      losses.push(loss.item());
    }
    return losses;
  });
  const a = run(5), b = run(5), c = run(6);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, c);
  assert.ok(a.at(-1) < a[0]);
});

test('toJSON / fromJSON round trip gives identical logits (also through a JSON string)', () => {
  for (const preset of PRESETS) {
    withArrayType(Float32Array, () => {
      const model = smallModel(preset);
      randomizeParams(model, 9);
      for (const p of model.parameters()) p.tensor.data.set(Float32Array.from(p.tensor.data)); // already float32
      const { ids } = batch(2, 6, SMALL.vocabSize, 1);
      const before = model.forward(ids, 2, 6).data;
      const text = JSON.stringify(model.toJSON());
      const restored = E.GPT.fromJSON(text);
      assert.deepEqual(restored.config, model.config);
      assert.deepEqual(Array.from(restored.forward(ids, 2, 6).data), Array.from(before));
      const clone = model.clone();
      assert.deepEqual(Array.from(clone.forward(ids, 2, 6).data), Array.from(before));
      clone.wte.weight.data[0] += 1; // a clone is independent
      assert.notEqual(clone.wte.weight.data[0], model.wte.weight.data[0]);
    });
  }
  // base64 helpers round-trip all lengths (padding cases)
  for (let n = 0; n < 8; n++) {
    const bytes = Uint8Array.from({ length: n }, (_, i) => (i * 37 + 11) & 255);
    assert.deepEqual(Array.from(E.base64ToBytes(E.bytesToBase64(bytes))), Array.from(bytes));
  }
  assert.equal(E.bytesToBase64(new TextEncoder().encode('Man')), 'TWFu');
  assert.equal(E.bytesToBase64(new TextEncoder().encode('Ma')), 'TWE=');
});

test('rng: deterministic, uniform in [0,1), roughly standard normal; shuffle is a permutation', () => {
  const a = E.makeRng(123), b = E.makeRng(123), c = E.makeRng(124);
  const xs = Array.from({ length: 5 }, () => a.next());
  assert.deepEqual(xs, Array.from({ length: 5 }, () => b.next()));
  assert.notEqual(xs[0], c.next());
  const r = E.makeRng(1);
  let sum = 0, sq = 0;
  const N = 20000;
  for (let i = 0; i < N; i++) { const v = r.normal(); sum += v; sq += v * v; }
  assert.ok(Math.abs(sum / N) < 0.03 && Math.abs(sq / N - 1) < 0.05);
  const arr = E.makeRng(2).shuffle([0, 1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual([...arr].sort(), [0, 1, 2, 3, 4, 5, 6, 7]);
  for (let i = 0; i < 1000; i++) { const k = r.int(7); assert.ok(k >= 0 && k < 7 && Number.isInteger(k)); }
});
