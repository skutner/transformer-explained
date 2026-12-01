// Chapter 15 (Faster and smaller): the DOM-free cores of the two widgets.
//  - speculative decoding: the acceptance rule, the residual, and the claim that the output follows the TARGET's distribution;
//  - quantization: the engine's rounding, the size accounting, and the held-out measurements.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { decodeModel } from '../docs/assets/js/model/modelfile.js';
import { generateCorpus } from '../docs/assets/js/model/corpus.js';
import { makeRng, quantizeTensor, quantizeModel, tensor as makeTensor } from '../docs/assets/js/engine/index.js';
import * as S from '../docs/assets/js/widgets/ch15/spec-core.js';
import * as Q from '../docs/assets/js/widgets/ch15/quant-core.js';

const base = new URL('../docs/assets/models/demo', import.meta.url);
const manifest = JSON.parse(readFileSync(`${base.pathname}.json`, 'utf8'));
const { model, tokenizer: tok } = decodeModel(manifest, new Uint8Array(readFileSync(`${base.pathname}.bin`)));
const ids = tok.encode(generateCorpus(manifest.meta.settings.corpus));
const V = model.config.vocabSize;

// ---------------------------------------------------------------------------------------------------------------
test('the acceptance chance is min(1, p/q) on a fixed example', () => {
  assert.equal(S.acceptChance(0.5, 0.25), 1);   // the target likes it more: always accepted
  assert.equal(S.acceptChance(0.1, 0.4), 0.25); // the draft was too keen: accepted with chance p/q
  assert.equal(S.acceptChance(0, 0.3), 0);
  assert.equal(S.acceptChance(0.3, 0), 0);      // never proposed, never checked
});

test('the residual is max(0, p − q) divided by its sum, and that sum is the chance of a rejection', () => {
  const p = Float64Array.of(0.5, 0.3, 0.2, 0);
  const q = Float64Array.of(0.2, 0.4, 0.1, 0.3);
  const r = S.residual(p, q);
  // p − q = [0.3, −0.1, 0.1, −0.3] → max(0, ·) = [0.3, 0, 0.1, 0], sum 0.4
  assert.deepEqual(Array.from(r, (x) => +x.toFixed(10)), [0.75, 0, 0.25, 0]);
  const beta = S.acceptanceMass(p, q); // min = [0.2, 0.3, 0.1, 0] = 0.6
  assert.ok(Math.abs(beta - 0.6) < 1e-12);
  assert.ok(Math.abs(1 - beta - 0.4) < 1e-12, 'the sum of max(0, p − q) is 1 − Σ min(p, q)');
  assert.deepEqual(Array.from(S.residual(p, p)), Array.from(p), 'p = q: nothing is rejected; the fallback is p');
});

test('the proof: P(output = x) = min(p, q) + max(0, p − q) = p, exactly, for random distributions', () => {
  const rng = makeRng(11);
  const dist = (n) => { const a = Array.from({ length: n }, () => rng.next() ** 3); const s = a.reduce((x, y) => x + y, 0); return Float64Array.from(a, (x) => x / s); };
  for (let trial = 0; trial < 50; trial++) {
    const p = dist(7), q = dist(7);
    const r = S.residual(p, q);
    const beta = S.acceptanceMass(p, q);
    for (let x = 0; x < 7; x++) {
      const out = q[x] * S.acceptChance(p[x], q[x]) + (1 - beta) * r[x];
      assert.ok(Math.abs(out - p[x]) < 1e-12, `token ${x}: ${out} against ${p[x]}`);
    }
  }
});

test('chi-square: known values of the p-value, and pooling of small bins', () => {
  assert.ok(Math.abs(S.gammaQ(5, 18.307 / 2) - 0.05) < 1e-4, 'df 10, 5 % point 18.307');
  assert.ok(Math.abs(S.gammaQ(0.5, 3.841 / 2) - 0.05) < 1e-4, 'df 1, 5 % point 3.841');
  const p = Float64Array.of(0.5, 0.3, 0.19, 0.01);
  const exact = Int32Array.of(500, 300, 190, 10);
  const r = S.chiSquare(exact, p);
  assert.ok(r.stat < 1e-9 && r.pValue > 0.99, 'counts equal to the expectation give χ² = 0');
  assert.equal(r.bins, 4, 'the 1 % token expects 10 counts of 1000, which is enough to stand alone');
  const small = S.chiSquare(Int32Array.of(5, 3, 1, 1), Float64Array.of(0.5, 0.3, 0.19, 0.01));
  assert.equal(small.bins, 2, 'with 10 trials the two rarest tokens are pooled with the next one, leaving two bins of 5 expected counts');
});

test('the first token of a round follows the target, not the draft (and a wrong fix is caught)', () => {
  const p = Float64Array.of(0.6, 0.25, 0.1, 0.05, 0);
  const q = Float64Array.of(0.1, 0.1, 0.1, 0.1, 0.6);
  const trials = 50000;
  const good = S.chiSquare(S.firstTokenCounts({ p, q, trials, rng: makeRng(3), mode: 'speculative' }), p);
  assert.ok(good.pValue > 0.001, `speculative: χ² ${good.stat} df ${good.df} p ${good.pValue}`);
  const draft = S.chiSquare(S.firstTokenCounts({ p, q, trials, rng: makeRng(3), mode: 'draft' }), p);
  assert.ok(draft.pValue < 1e-12, 'the draft alone is far from the target');
  const wrong = S.chiSquare(S.firstTokenCounts({ p, q, trials, rng: makeRng(3), mode: 'wrong' }), p);
  assert.ok(wrong.pValue < 1e-12, `replacing a rejection by a draw from p (not the residual) must fail the test (p ${wrong.pValue})`);
});

test('whole rounds: the first two tokens of the output follow the target’s joint distribution (a toy model with context)', () => {
  // A target whose next-token distribution depends on the last token, and a different draft that depends on nothing.
  const Vt = 3;
  const next = [[0.1, 0.6, 0.3], [0.5, 0.2, 0.3], [0.2, 0.2, 0.6]];
  const dist = (ctx) => Float64Array.from(next[ctx[ctx.length - 1]]);
  const target = (context, guesses) => {
    const rows = [], c = context.slice();
    rows.push(dist(c));
    for (const g of guesses) { c.push(g); rows.push(dist(c)); }
    return rows;
  };
  const draft = () => Float64Array.of(0.6, 0.1, 0.3);
  const rng = makeRng(21);
  const trials = 60000;
  const counts = new Float64Array(Vt * Vt);
  for (let n = 0; n < trials; n++) {
    let ctx = [0], out = [];
    while (out.length < 2) {
      const r = S.speculativeRound({ context: ctx, k: 3, draft, target, rng });
      assert.ok(r.emitted.length >= 1 && r.emitted.length <= 4);
      for (const e of r.emitted) { out.push(e.token); ctx = ctx.concat(e.token); }
    }
    counts[out[0] * Vt + out[1]]++;
  }
  const expected = Float64Array.from({ length: Vt * Vt }, (_, i) => next[0][Math.floor(i / Vt)] * next[Math.floor(i / Vt)][i % Vt]);
  const r = S.chiSquare(counts, expected);
  assert.ok(r.pValue > 0.001, `joint distribution of the first two tokens: χ² ${r.stat} df ${r.df} p ${r.pValue}`);
});

test('one round: sizes, statuses and the order of the random numbers', () => {
  const counts = S.buildCounts(ids.slice(0, Math.floor(ids.length * 0.9)), V);
  const target = S.makeTarget(model);
  const draft = S.makeDraft(counts, 1);
  const prompt = Array.from(tok.encode('The cat sat on the'));
  for (let seed = 1; seed <= 30; seed++) {
    const k = 1 + (seed % 6);
    const r = S.speculativeRound({ context: prompt, k, draft, target, rng: makeRng(seed) });
    assert.equal(r.guesses.length, k);
    assert.equal(r.p.length, k + 1, 'one pass gives k + 1 distributions');
    assert.ok(r.emitted.length >= 1 && r.emitted.length <= k + 1);
    assert.equal(r.emitted.length, r.accepted + 1, 'accepted drafts plus one replacement or free token');
    assert.equal(r.checked, r.rejectedAt < 0 ? k : r.rejectedAt + 1);
    r.steps.forEach((st, i) => {
      if (r.rejectedAt >= 0 && i > r.rejectedAt) assert.equal(st.status, 'skipped');
      if (st.status === 'skipped') return;
      assert.equal(st.status === 'accepted', st.u < st.chance);
      assert.equal(st.chance, Math.min(1, st.p / st.q));
    });
    assert.equal(r.emitted.at(-1).kind, r.rejectedAt < 0 ? 'bonus' : 'replacement');
  }
  assert.equal(target.passes.count, 30, 'one target pass per round');
});

test('with a draft equal to the target every guess is accepted and every round gives k + 1 tokens', () => {
  const target = S.makeTarget(model);
  // The "draft" is the target itself, asked one position at a time.
  const draft = (ctx) => S.makeTarget(model)(ctx, [])[0];
  const prompt = Array.from(tok.encode('The cat sat on the'));
  const s = S.makeStream({ prompt, k: 3, draft, target, rng: makeRng(4), windowSize: model.config.contextLength });
  for (let i = 0; i < 6; i++) { const r = s.round(); assert.equal(r.accepted, 3); assert.equal(r.emitted.length, 4); }
  const sm = S.summarize(s.stats(), 3);
  assert.equal(sm.tokensPerPass, 4);
});

test('measured acceptance matches Σ min(p, q), and tokens per pass matches the formula, on the real model', () => {
  const counts = S.buildCounts(ids.slice(0, Math.floor(ids.length * 0.9)), V);
  const target = S.makeTarget(model);
  const k = 4;
  const s = S.makeStream({ prompt: Array.from(tok.encode('The cat sat on the')), k, draft: S.makeDraft(counts, 1), target, rng: makeRng(1), windowSize: model.config.contextLength });
  for (let i = 0; i < 200; i++) s.round();
  const sm = S.summarize(s.stats(), k);
  assert.ok(sm.tokensPerPass > 1 && sm.tokensPerPass <= k + 1);
  assert.ok(Math.abs(sm.alpha - sm.alphaExact) < 0.05, `measured ${sm.alpha} against the exact ${sm.alphaExact}`);
  assert.ok(Math.abs(sm.tokensPerPass - sm.formula) < 0.3, `${sm.tokensPerPass} tokens per pass against the formula's ${sm.formula}`);
  assert.ok(s.text.length <= model.config.contextLength + k + 1, 'the text stays inside the window (it restarts)');
  assert.ok(s.restarts > 0);
});

test('expected tokens per pass', () => {
  assert.equal(S.expectedTokensPerPass(0, 4), 1);
  assert.equal(S.expectedTokensPerPass(1, 4), 5);
  assert.ok(Math.abs(S.expectedTokensPerPass(0.5, 2) - 1.75) < 1e-12); // 1 + 0.5 + 0.25
});

test('a draft always gives a distribution: unseen contexts fall back to a shorter one', () => {
  const counts = S.buildCounts(Int32Array.from([1, 2, 3, 1, 2, 4]), 10);
  const tri = S.makeDraft(counts, 2);
  const q = tri([1, 2]);
  assert.equal(tri.used, 2);
  assert.ok(Math.abs(q[3] - 0.5) < 1e-12 && Math.abs(q[4] - 0.5) < 1e-12);
  const q2 = tri([9, 9]); // never seen: back off to the unigram table
  assert.equal(tri.used, 0);
  assert.ok(Math.abs(Array.from(q2).reduce((a, b) => a + b, 0) - 1) < 1e-12);
  const q3 = tri([9, 2]); // the last token is known: back off to the bigram table
  assert.equal(tri.used, 1);
  assert.ok(Math.abs(q3[3] - 0.5) < 1e-12);
});

// ---------------------------------------------------------------------------------------------------------------
test('quantization: dequantised weights are exactly q × scale, and the rounding error is at most half a step', () => {
  for (const bits of [8, 4]) {
    const qmax = bits === 8 ? 127 : 7;
    for (const name of ['block0.attn.q.weight', 'block1.mlp.down.weight', 'lm_head.weight', 'wte.weight']) {
      const v = Q.matrixView(model, name, bits);
      const p = model.parameters().find((x) => x.name === name).tensor;
      for (let i = 0; i < v.q.length; i++) {
        const s = v.scale[v.channelOf(i)];
        assert.equal(v.dequant.data[i], Math.fround(v.q[i] * s));
        assert.ok(Math.abs(v.q[i]) <= qmax);
        assert.ok(Math.abs(p.data[i] - v.q[i] * s) <= s / 2 * (1 + 1e-5), `${name}[${i}] is more than half a step away`);
      }
      // the largest weight of each channel sits on the end of the grid, at ±qmax
      for (let c = 0; c < v.channels; c++) {
        const { q } = Q.channelValues(v, c);
        assert.equal(Math.max(...q.map(Math.abs)), qmax, `${name} channel ${c}: the largest weight should map to ±${qmax}`);
      }
    }
  }
});

test('quantization: the scale is max|w| / (2^(b−1) − 1) for each output channel (column) and each embedding row', () => {
  const t = makeTensor([[1, -2, 3], [-4, 0.5, 6]], [2, 3]);
  const col = quantizeTensor(t, 8);
  assert.deepEqual(Array.from(col.scale), [4 / 127, 2 / 127, 6 / 127].map(Math.fround));
  const row = quantizeTensor(t, 4, { axis: 0 });
  assert.deepEqual(Array.from(row.scale), [3 / 7, 6 / 7].map(Math.fround));
  assert.deepEqual(Array.from(row.q), [2, -5, 7, -5, 1, 7]); // 1/(3/7)=2.33→2, −2/(3/7)=−4.67→−5, 4/(6/7)…
});

test('quantization: the size accounting agrees with the engine and adds the scales', () => {
  const models = Q.buildModels(model);
  const n = model.paramCount();
  const fp = Q.modelSize(model, 32);
  assert.equal(fp.params, n);
  assert.equal(fp.bytes, 4 * n);
  for (const bits of [8, 4]) {
    const q = models[`int${bits}`];
    const s = Q.modelSize(q, bits);
    assert.equal(s.engineBytes, q.quantization.bytesQuantized, 'the engine counts weights and norm gains, but no scales');
    assert.equal(s.bytes, q.quantization.bytesQuantized + 4 * s.scales);
    assert.equal(q.quantization.bytesFloat32, fp.bytes);
  }
  // scales: one per column of every linear matrix, one per row of the token table
  const expectedScales = model.parameters().filter((p) => p.tensor.shape.length >= 2)
    .reduce((a, { name, tensor }) => a + (name === 'wte.weight' ? tensor.shape[0] : tensor.shape.at(-1)), 0);
  assert.equal(Q.modelSize(model, 8).scales, expectedScales);
  assert.equal(Q.modelSize(model, 4).bytesWeights, Math.ceil(Q.modelSize(model, 4).weights / 2));
});

test('quantization: held-out loss from the engine, int8 close to float32, int4 a little further, same windows', () => {
  const windows = Q.heldOutWindows(ids, 32, 12);
  assert.equal(windows.length, 12);
  for (const w of windows) { assert.equal(w.x.length, 32); for (let i = 1; i < 32; i++) assert.equal(w.x[i], w.y[i - 1]); }
  const models = Q.buildModels(model);
  const [l32, l8, l4] = [model, models.int8, models.int4].map((m) => Q.meanLoss(m, windows));
  for (const w of windows.slice(0, 3)) assert.ok(Math.abs(Q.windowLoss(model, w) - Q.windowLossFromLogits(model, w)) < 1e-6);
  assert.ok(Math.abs(l8 - l32) < 5e-3, `int8 ${l8} against float32 ${l32}`);
  assert.ok(Math.abs(l4 - l32) < 0.1, `int4 ${l4} against float32 ${l32}`);
  assert.ok(Math.abs(l4 - l32) >= Math.abs(l8 - l32), 'rounding to fewer bits does not get closer to float32');
});

test('quantization: the quantised models are copies; the original weights are untouched', () => {
  const before = Float32Array.from(model.parameters()[2].tensor.data);
  quantizeModel(model, 4);
  assert.deepEqual(Array.from(model.parameters()[2].tensor.data), Array.from(before));
});

test('histogram helpers', () => {
  assert.deepEqual(Q.histogram([0.1, 0.2, 0.9, 1.5, -3], 0, 1, 2), [3, 2]); // out-of-range values are clamped into the end bins
  assert.deepEqual(Q.levelCounts([-1, 0, 0, 1, 1, 1], 1), [1, 2, 3]);
  assert.equal(Q.firstDifference([1, 2, 3], [1, 2, 3]), -1);
  assert.equal(Q.firstDifference([1, 2, 3], [1, 9, 3]), 1);
});
