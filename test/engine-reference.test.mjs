// Independent reference tests: forward values are compared with plain scalar
// loops written straight from the formulas. Nothing here calls an engine op to
// compute the expected numbers (the engine only supplies the weights and the
// result under test), so a wrong formula in the engine cannot also be wrong here.
import test from 'node:test';
import assert from 'node:assert/strict';
import { randomizeParams } from './engine-helpers.mjs';
import * as E from '../docs/assets/js/engine/index.js';

E.setArrayType(Float64Array);

const close = (a, b, tol = 1e-12, msg = '') => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${msg}: ${a} vs ${b}`);
const closeArrays = (actual, expected, tol = 1e-11, msg = '') => {
  assert.equal(actual.length, expected.length, `${msg}: length`);
  for (let i = 0; i < expected.length; i++) close(actual[i], expected[i], tol, `${msg}[${i}]`);
};

// ---- scalar helpers on plain arrays ------------------------------------
// x: array of rows (each a plain array); W: flat Float64Array [in, out]; b: array or null.
function linear(rows, W, inDim, outDim, b) {
  return rows.map((row) => {
    const out = new Array(outDim).fill(0);
    for (let o = 0; o < outDim; o++) {
      let s = b ? b[o] : 0;
      for (let i = 0; i < inDim; i++) s += row[i] * W[i * outDim + o];
      out[o] = s;
    }
    return out;
  });
}
const biasOf = (lin) => (lin.bias ? Array.from(lin.bias.data) : null);
const lin = (rows, layer) => linear(rows, layer.weight.data, layer.inDim, layer.outDim, biasOf(layer));
const toRows = (tensor3d, b) => { // [B,T,D] -> rows of batch b
  const [, T, D] = tensor3d.shape;
  return Array.from({ length: T }, (_, t) => Array.from(tensor3d.data.subarray((b * T + t) * D, (b * T + t + 1) * D)));
};

// Rotary embedding written from the 2x2 rotation formula: pair i of the vector
// at position p is rotated by theta_i = p * base^(-2i/D).
function ropeRow(vec, pos, base) {
  const D = vec.length, out = vec.slice();
  for (let i = 0; i < D / 2; i++) {
    const theta = pos * Math.pow(base, (-2 * i) / D);
    out[2 * i] = vec[2 * i] * Math.cos(theta) - vec[2 * i + 1] * Math.sin(theta);
    out[2 * i + 1] = vec[2 * i] * Math.sin(theta) + vec[2 * i + 1] * Math.cos(theta);
  }
  return out;
}

// Causal multi-head attention, scalar loops, for ONE batch row. rows: [T][dModel].
function referenceAttention(rows, attn, { H, Hkv, rope, base = 10000 }) {
  const T = rows.length, hd = attn.headDim;
  const Q = lin(rows, attn.q), K = lin(rows, attn.k), V = lin(rows, attn.v);
  const merged = rows.map(() => new Array(H * hd).fill(0));
  for (let h = 0; h < H; h++) {
    const kvHead = Math.floor(h / (H / Hkv)); // query head h reads key/value head floor(h / group size)
    const slice = (M, head, t) => M[t].slice(head * hd, (head + 1) * hd);
    const q = Array.from({ length: T }, (_, t) => (rope ? ropeRow(slice(Q, h, t), t, base) : slice(Q, h, t)));
    const k = Array.from({ length: T }, (_, t) => (rope ? ropeRow(slice(K, kvHead, t), t, base) : slice(K, kvHead, t)));
    for (let t = 0; t < T; t++) {
      // scores = q . k / sqrt(d_k) for visible keys s <= t only
      const scores = [];
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let d = 0; d < hd; d++) dot += q[t][d] * k[s][d];
        scores.push(dot / Math.sqrt(hd));
      }
      const max = Math.max(...scores);
      const exps = scores.map((v) => Math.exp(v - max));
      const total = exps.reduce((a, b) => a + b, 0);
      for (let s = 0; s <= t; s++) {
        const p = exps[s] / total;
        const v = slice(V, kvHead, s);
        for (let d = 0; d < hd; d++) merged[t][h * hd + d] += p * v[d];
      }
    }
  }
  return lin(merged, attn.o);
}

test('Attention.forward equals naive causal attention (1 head, 2 heads, GQA, with rope, batch 2)', () => {
  const cases = [
    { name: '1 head, no rope', cfg: { nHeads: 1, nKVHeads: 1, positions: 'none' } },
    { name: '2 heads, no rope', cfg: { nHeads: 2, nKVHeads: 2, positions: 'none', bias: true } },
    { name: '4 heads / 2 kv heads (GQA), no rope', cfg: { nHeads: 4, nKVHeads: 2, positions: 'none' } },
    { name: '2 heads with rope base 100', cfg: { nHeads: 2, nKVHeads: 2, positions: 'rope', ropeBase: 100 } },
    { name: 'GQA 4/1 (MQA) with rope', cfg: { nHeads: 4, nKVHeads: 1, positions: 'rope', ropeBase: 10000 } },
  ];
  for (const { name, cfg } of cases) {
    const attn = new E.Attention({ dModel: 8, ...cfg, seed: 3 });
    randomizeParams(attn, 7);
    const x = E.randn([2, 6, 8], E.makeRng(5), 1);
    const result = attn.forward(x);
    for (let b = 0; b < 2; b++) {
      const expected = referenceAttention(toRows(x, b), attn, {
        H: attn.nHeads, Hkv: attn.nKVHeads, rope: cfg.positions === 'rope', base: cfg.ropeBase,
      });
      closeArrays(Array.from(result.data.subarray(b * 6 * 8, (b + 1) * 6 * 8)), expected.flat(), 1e-11, `${name} batch ${b}`);
    }
  }
});

test('sinusoidal position table equals PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...)', () => {
  const model = new E.GPT({ ...E.ARCH.original2017, vocabSize: 5, contextLength: 9, dModel: 8, nLayers: 1, nHeads: 2 });
  const table = model._sinTable;
  assert.deepEqual(table.shape, [9, 8]);
  for (let pos = 0; pos < 9; pos++) {
    for (let i = 0; i < 4; i++) {
      const angle = pos / Math.pow(10000, (2 * i) / 8);
      close(table.data[pos * 8 + 2 * i], Math.sin(angle), 1e-14, `sin pos ${pos} pair ${i}`);
      close(table.data[pos * 8 + 2 * i + 1], Math.cos(angle), 1e-14, `cos pos ${pos} pair ${i}`);
    }
  }
  assert.equal(table.data[0], 0); // sin(0)
  assert.equal(table.data[1], 1); // cos(0)
});

test('rope equals the 2x2 rotation by theta_i = pos * base^(-2i/D), at positions > 0 and pairs i > 0', () => {
  for (const base of [10000, 100]) {
    const D = 6, positions = [3, 7, 8];
    const x = E.randn([1, 2, 3, D], E.makeRng(2), 1);
    const y = E.rope(x, positions, base);
    for (let head = 0; head < 2; head++) {
      for (let t = 0; t < 3; t++) {
        const off = (head * 3 + t) * D;
        const expected = ropeRow(Array.from(x.data.subarray(off, off + D)), positions[t], base);
        closeArrays(Array.from(y.data.subarray(off, off + D)), expected, 1e-12, `base ${base} head ${head} t ${t}`);
      }
    }
  }
  // The frequency of the last pair is base^(-2(D/2-1)/D), not base^(-(D/2-1)/D): spot value by hand.
  const x = E.tensor([0, 0, 0, 0, 1, 0], [1, 1, 1, 6]);
  const y = E.rope(x, [5], 10000);
  const theta = 5 * Math.pow(10000, -4 / 6);
  close(y.data[4], Math.cos(theta), 1e-14);
  close(y.data[5], Math.sin(theta), 1e-14);
});

test('rmsnorm and layernorm forward values equal the formulas', () => {
  const x = E.randn([3, 5], E.makeRng(1), 2);
  const w = E.randn([5], E.makeRng(2), 1), b = E.randn([5], E.makeRng(3), 1);
  const eps = 1e-5;
  const rms = E.rmsnorm(x, w, eps), ln = E.layernorm(x, w, b, eps);
  for (let r = 0; r < 3; r++) {
    const row = Array.from(x.data.subarray(r * 5, r * 5 + 5));
    const meanSquare = row.reduce((s, v) => s + v * v, 0) / 5;
    const mu = row.reduce((s, v) => s + v, 0) / 5;
    const variance = row.reduce((s, v) => s + (v - mu) * (v - mu), 0) / 5;
    for (let j = 0; j < 5; j++) {
      close(rms.data[r * 5 + j], (row[j] / Math.sqrt(meanSquare + eps)) * w.data[j], 1e-13, 'rmsnorm');
      close(ln.data[r * 5 + j], ((row[j] - mu) / Math.sqrt(variance + eps)) * w.data[j] + b.data[j], 1e-13, 'layernorm');
    }
  }
});

test('gelu (tanh form), silu, relu and the swiglu / gelu / relu MLPs equal the formulas', () => {
  const xs = [-3, -1.2, -0.3, 0, 0.4, 1, 2.5];
  const t = E.tensor(xs);
  const gelu = E.gelu(t), silu = E.silu(t);
  xs.forEach((x, i) => {
    close(gelu.data[i], 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))), 1e-14, 'gelu');
    close(silu.data[i], x / (1 + Math.exp(-x)), 1e-14, 'silu');
  });
  const act = { gelu: (v) => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3))), relu: (v) => Math.max(0, v) };
  const x = E.randn([2, 4, 8], E.makeRng(9), 1);
  const rows = [...toRows(x, 0), ...toRows(x, 1)];
  for (const kind of ['swiglu', 'gelu', 'relu']) {
    const mlp = new E.MLP({ dModel: 8, mlp: kind, mlpHidden: 11, bias: kind !== 'swiglu', seed: 4 });
    randomizeParams(mlp, 5);
    let hidden;
    if (kind === 'swiglu') {
      // down( silu(x Wgate) * (x Wup) )
      const g = lin(rows, mlp.gate), u = lin(rows, mlp.up);
      hidden = g.map((row, r) => row.map((v, j) => (v / (1 + Math.exp(-v))) * u[r][j]));
    } else {
      hidden = lin(rows, mlp.up).map((row) => row.map(act[kind]));
    }
    const expected = lin(hidden, mlp.down).flat();
    closeArrays(Array.from(mlp.forward(x).data), expected, 1e-11, kind);
  }
});

test('Block: post-norm is norm(h + attn) then norm(h + mlp); pre-norm is x + attn(norm(x)); they differ', () => {
  const x = E.randn([2, 5, 8], E.makeRng(3), 1);
  const make = (placement) => {
    const block = new E.Block({ dModel: 8, nHeads: 2, normPlacement: placement, norm: 'layernorm', bias: true, seed: 2 });
    randomizeParams(block, 11);
    return block;
  };
  const rowsOf = (t) => [0, 1].flatMap((b) => toRows(t, b));
  const asTensor = (rows) => E.tensor(rows.flat(), [2, 5, 8]);
  const add = (a, b) => a.map((row, r) => row.map((v, j) => v + b[r][j]));

  // Pieces come from the module; the combination is spelled out here with plain arrays.
  const post = make('post');
  const attnOut = rowsOf(post.attn.forward(x));
  const h = rowsOf(post.norm1.forward(asTensor(add(rowsOf(x), attnOut))));
  const mlpOut = rowsOf(post.mlp.forward(asTensor(h)));
  const expectedPost = rowsOf(post.norm2.forward(asTensor(add(h, mlpOut)))).flat();
  closeArrays(Array.from(post.forward(x).data), expectedPost, 1e-11, 'post-norm');

  const pre = make('pre');
  const h1 = add(rowsOf(x), rowsOf(pre.attn.forward(pre.norm1.forward(x))));
  const expectedPre = add(h1, rowsOf(pre.mlp.forward(pre.norm2.forward(asTensor(h1))))).flat();
  closeArrays(Array.from(pre.forward(x).data), expectedPre, 1e-11, 'pre-norm');

  // Same weights, other placement: different numbers, so the test cannot pass with the wrong branch.
  const other = make('pre');
  other.placement = 'post';
  const diff = Math.max(...Array.from(other.forward(x).data, (v, i) => Math.abs(v - pre.forward(x).data[i])));
  assert.ok(diff > 0.01, `pre and post should differ (${diff})`);
});

test('tied logits equal x_final @ wte^T (output side unscaled); embedScale multiplies the token embedding on the input side', () => {
  const scale = 3;
  const model = new E.GPT({ ...E.ARCH.gpt2, vocabSize: 9, contextLength: 8, dModel: 8, nLayers: 1, nHeads: 2, embedScale: scale, seed: 1 });
  randomizeParams(model, 2);
  const ids = Int32Array.of(4, 0, 8, 2, 4);
  const { result: logits, tape } = E.record(() => model.forward(ids, 1, 5));
  // Final hidden state: the output of the last norm before lm_head.
  const hidden = tape.nodes.filter((n) => n.path === 'norm_f' && n.op === 'layernorm').at(-1).tensor;
  const wte = model.wte.weight.data;
  const expected = [];
  for (let t = 0; t < 5; t++) {
    for (let v = 0; v < 9; v++) {
      let s = 0;
      for (let d = 0; d < 8; d++) s += hidden.data[t * 8 + d] * wte[v * 8 + d]; // note: wte as stored, no scale
      expected.push(s);
    }
  }
  closeArrays(Array.from(logits.data), expected, 1e-11, 'tied logits');
  // Input side: the node after the lookup is exactly scale * wte[id].
  const scaled = tape.nodes.find((n) => n.op === 'mulScalar').tensor;
  for (let t = 0; t < 5; t++) for (let d = 0; d < 8; d++) close(scaled.data[t * 8 + d], scale * wte[ids[t] * 8 + d], 1e-14, 'scaled embedding');
  // And the output side has no mulScalar by that scale after the final norm.
  const afterNorm = tape.nodes.slice(tape.nodes.findIndex((n) => n.tensor === hidden) + 1);
  assert.ok(!afterNorm.some((n) => n.op === 'mulScalar'));
});
