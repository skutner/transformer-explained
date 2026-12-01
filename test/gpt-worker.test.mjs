// Tests of the tiny GPT worker's logic (docs/assets/js/worker/train-core.js): the message protocol, training progress,
// divergence, sampling, attention, save and load, the additions score, the own-text limits and the speed test.
// The Worker itself is not needed: the core takes its messages and its clock as arguments.
//   node --test test/gpt-worker.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  TrainCore, minTextLength, normalizeText, buildAdditions, resolveRunOptions, defaultPrompt, SOURCES,
  PROGRESS_EVERY_MS, MAX_VOCAB,
} from '../docs/assets/js/worker/train-core.js';
import { SIZE_ORDER, SIZE_PRESETS } from '../docs/assets/js/worker/presets.js';
import { GPT, ARCH } from '../docs/assets/js/engine/index.js';
import { generateCorpus } from '../docs/assets/js/model/corpus.js';

// A tiny model so the tests stay fast: width 16, one layer, context 16.
const TINY = { dModel: 16, nLayers: 1, nHeads: 2, contextLength: 16, batch: 4, lr: 5e-3, minLr: 5e-4, warmupSteps: 5, totalSteps: 5000 };
const BIG_TEXT = generateCorpus({ sentences: 600, seed: 11 });

function makeCore({ now, loadText } = {}) {
  const out = [];
  const core = new TrainCore({
    post: (m) => out.push(m),
    loadText: loadText || (async (source) => { if (source === 'shakespeare' || source === 'creanga') return BIG_TEXT; throw new Error('no such text'); }),
    ...(now ? { now } : {}),
  });
  const of = (type) => out.filter((m) => m.type === type);
  return { core, out, of, last: (type) => of(type).at(-1) };
}

async function ready(opts = {}, deps) {
  const h = makeCore(deps);
  await h.core.handle({ type: 'init', source: 'sentences', arch: 'modern', custom: TINY, seed: 1, ...opts });
  return h;
}

/** Runs slices until the core stops or `done()` is true. */
function pump(core, done = () => false, max = 100000) {
  let n = 0;
  while (core.running && !done() && n++ < max) core.runSlice();
}

test('init answers with ready (config, alphabet, prompt) and a first progress with the validation loss', async () => {
  const { out, last } = await ready({ id: 5 });
  const r = last('ready');
  assert.equal(r.id, 5);
  assert.equal(r.run, 1);
  assert.equal(r.source, 'sentences');
  assert.equal(r.arch, 'modern');
  assert.equal(r.dModel, 16);
  assert.equal(r.step, 0);
  assert.ok(r.params > 1000);
  assert.equal(r.vocabSize, r.chars.length);
  assert.ok(r.chars.includes('e'));
  assert.equal(r.prompt, 'The cat ');
  const p = out.find((m) => m.type === 'progress');
  assert.equal(p.step, 0);
  assert.ok(p.initial);
  // untrained: about ln(vocab) nats per token
  assert.ok(Math.abs(p.valLoss - Math.log(r.vocabSize)) < 0.5, `initial validation loss ${p.valLoss}`);
});

test('an unknown message, a missing model and bad settings become error messages, never exceptions', async () => {
  const h = makeCore();
  await h.core.handle({ type: 'nonsense' });
  assert.equal(h.last('error').code, 'bad-message');
  await h.core.handle({ type: 'start' });
  assert.equal(h.last('error').code, 'not-ready');
  await h.core.handle({ type: 'sample', prompt: 'a', id: 9 });
  assert.equal(h.last('error').id, 9);
  await h.core.handle({ type: 'init', source: 'sentences', size: 'huge' });
  assert.equal(h.last('error').code, 'bad-settings');
  await h.core.handle({ type: 'init', source: 'sentences', size: 'small', lr: -1 });
  assert.equal(h.last('error').field, 'lr');
  await h.core.handle({ type: 'init', source: 'bogus', size: 'small' });
  assert.equal(h.last('error').field, 'source');
  await h.core.handle(null);
  assert.equal(h.last('error').code, 'bad-message');
});

test('training lowers the loss; step N stops after exactly N steps; progress carries what the plot needs', async () => {
  const { core, of, last } = await ready();
  const first = of('progress')[0].valLoss;
  await core.handle({ type: 'step', n: 120 });
  pump(core);
  assert.equal(core.running, false);
  const paused = last('paused');
  assert.equal(paused.reason, 'steps');
  assert.equal(paused.step, 120);
  const progress = of('progress').filter((m) => m.loss !== null);
  assert.ok(progress.length >= 1);
  const p = progress.at(-1);
  assert.equal(p.step, 120);
  assert.ok(p.valLoss < first - 0.3, `validation loss ${first} -> ${p.valLoss}`);
  assert.ok(p.loss < Math.log(core.trainer.tokenizer.vocabSize), 'training loss is below chance');
  assert.ok(p.lr > 0 && p.gradNorm > 0 && p.stepsPerSec > 0);
  assert.equal(p.running, false);
  for (let i = 1; i < of('progress').length; i++) assert.ok(of('progress')[i].step >= of('progress')[i - 1].step, 'steps never go back');
});

test('progress is sent at most ten times a second (fake clock) and every message carries the run number', async () => {
  let clock = 0;
  const { core, of, out } = await ready({}, { now: () => (clock += 3) });
  await core.handle({ type: 'step', n: 400 });
  const t0 = clock;
  pump(core);
  const elapsed = clock - t0;
  const live = of('progress').filter((m) => !m.initial && m.loss !== null);
  assert.ok(live.length >= 2, `${live.length} progress messages`);
  assert.ok(live.length <= elapsed / PROGRESS_EVERY_MS + 3, `${live.length} messages in ${elapsed} ms`);
  assert.ok(out.every((m) => typeof m.run === 'number' && m.run >= 1));
});

test('pause stops training at once and start continues from the same step', async () => {
  const { core, of, last } = await ready();
  await core.handle({ type: 'start' });
  assert.equal(core.running, true);
  pump(core, () => core.trainer.stepCount >= 30);
  await core.handle({ type: 'pause' });
  const at = core.trainer.stepCount;
  assert.ok(at >= 30);
  assert.equal(last('paused').reason, 'user');
  assert.equal(last('paused').step, at);
  assert.equal(core.runSlice(), false);
  assert.equal(core.trainer.stepCount, at, 'no steps while paused');
  assert.equal(last('progress').step, at, 'pause flushes a progress message with the validation loss');
  assert.ok(Number.isFinite(last('progress').valLoss));
  await core.handle({ type: 'step', n: 10 });
  pump(core);
  assert.equal(core.trainer.stepCount, at + 10);
  assert.ok(of('paused').length >= 2);
});

test('the schedule ends: after totalSteps the worker pauses with reason done', async () => {
  const { core, last } = await ready({ custom: { ...TINY, totalSteps: 25 } });
  await core.handle({ type: 'start' });
  pump(core);
  assert.equal(last('paused').reason, 'done');
  assert.equal(core.trainer.stepCount, 25);
  await core.handle({ type: 'start' });
  assert.equal(core.running, false);
  assert.equal(last('paused').reason, 'done');
});

test('divergence: a NaN is caught before the update, training pauses, and the weights stay finite', async () => {
  const { core, last, of } = await ready();
  await core.handle({ type: 'step', n: 20 });
  pump(core);
  const before = core.trainer.model.wte.weight.data.slice();
  core.trainer.model.wte.weight.data[3] = NaN; // as after a blown-up update
  await core.handle({ type: 'start' });
  pump(core);
  const err = last('error');
  assert.equal(err.code, 'diverged');
  assert.equal(last('paused').reason, 'diverged');
  assert.equal(core.running, false);
  assert.equal(of('error').filter((e) => e.code === 'diverged').length, 1);
  // everything except the poisoned entry is untouched, so no NaN spread through an update
  const after = core.trainer.model.wte.weight.data;
  for (let i = 0; i < after.length; i++) if (i !== 3) assert.equal(after[i], before[i]);
});

test('divergence from a learning rate that is far too high is reported within a few steps, with finite weights', async () => {
  for (const arch of ['modern', 'original2017', 'gpt2']) {
    const { core, of, last } = await ready({ lr: 1e6, arch });
    await core.handle({ type: 'start' });
    pump(core, () => core.trainer.stepCount > 200);
    assert.equal(core.running, false, arch);
    assert.equal(of('error').filter((e) => e.code === 'diverged').length, 1, arch);
    assert.equal(last('paused').reason, 'diverged');
    assert.ok(core.trainer.stepCount < 50, `${arch} diverged at step ${core.trainer.stepCount}`);
    // the step that blew up was not applied: every weight is still a number
    for (const { tensor } of core.trainer.model.parameters()) assert.ok(tensor.data.every(Number.isFinite), arch);
  }
});

test('sample: prompt and continuation come back apart; an empty prompt hides its starting token', async () => {
  const { core, last } = await ready();
  await core.handle({ type: 'sample', prompt: 'The cat ', n: 30, temperature: 0.8, topK: 5, topP: 0.9, id: 1 });
  const s = last('sample');
  assert.equal(s.id, 1);
  assert.equal(s.prompt, 'The cat ');
  assert.equal(Array.from(s.text).length, 30);
  assert.equal(s.seeded, false);
  await core.handle({ type: 'sample', prompt: '', n: 20, id: 2 });
  const e = last('sample');
  assert.equal(e.seeded, true);
  assert.equal(e.prompt, '');
  assert.equal(Array.from(e.text).length, 20, 'the starting token is not part of the text');
  // characters the alphabet has not seen are skipped, and the page is told how many
  await core.handle({ type: 'sample', prompt: 'The 猫 cat ', n: 5, id: 3 });
  assert.equal(last('sample').skipped, 1);
  // a prompt of only unknown characters behaves like an empty one
  await core.handle({ type: 'sample', prompt: '猫猫', n: 5, id: 4 });
  assert.equal(last('sample').seeded, true);
  // the same seed gives the same text
  await core.handle({ type: 'sample', prompt: 'The ', n: 25, id: 5 });
  const a = last('sample').text;
  await core.handle({ type: 'sample', prompt: 'The ', n: 25, id: 6 });
  assert.equal(last('sample').text, a);
});

test('sample: a model of NaNs gives a generate-failed error, not an exception', async () => {
  const { core, last } = await ready();
  for (const { tensor } of core.trainer.model.parameters()) tensor.data.fill(NaN);
  await core.handle({ type: 'sample', prompt: 'The ', n: 10, id: 7 });
  const err = last('error');
  assert.equal(err.code, 'generate-failed');
  assert.equal(err.id, 7);
});

test('sampling every N steps while training sends samples with the step', async () => {
  const { core, of } = await ready();
  await core.handle({ type: 'settings', sampleEvery: 20, sampleLength: 24 });
  await core.handle({ type: 'step', n: 65 });
  pump(core);
  const steps = of('samples').map((m) => m.step);
  assert.ok(steps.length >= 3, `samples at ${steps}`);
  assert.ok(steps.includes(20) || steps.some((s) => s >= 20 && s < 30));
  for (const m of of('samples')) assert.equal(Array.from(m.text).length, 24);
  await core.handle({ type: 'settings', sampleEvery: 0 });
  const n = of('samples').length;
  await core.handle({ type: 'step', n: 30 });
  pump(core);
  assert.equal(of('samples').length, n, 'sampleEvery 0 turns them off');
});

test('attention: per layer and head a causal matrix whose rows sum to 1', async () => {
  const { core, last } = await ready({ custom: { ...TINY, nLayers: 2 } });
  await core.handle({ type: 'step', n: 15 });
  pump(core);
  await core.handle({ type: 'attention', text: 'The cat sat', id: 3 });
  const a = last('attention');
  assert.equal(a.id, 3);
  assert.deepEqual(a.tokens, Array.from('The cat sat'));
  assert.equal(a.size, 11);
  assert.equal(a.maps.length, 2);
  assert.equal(a.maps[0].length, 2);
  for (const layer of a.maps) {
    for (const m of layer) {
      assert.equal(m.length, 121);
      for (let i = 0; i < 11; i++) {
        let sum = 0;
        for (let j = 0; j < 11; j++) {
          sum += m[i * 11 + j];
          if (j > i) assert.equal(m[i * 11 + j], 0, 'no attention to the future');
        }
        assert.ok(Math.abs(sum - 1) < 1e-5, `row ${i} sums to ${sum}`);
      }
    }
  }
  // text longer than the context is cut to the context length; unknown characters only: an error code
  await core.handle({ type: 'attention', text: 'The cat sat on the mat and the dog ate the bone.' });
  assert.equal(last('attention').size, 16);
  await core.handle({ type: 'attention', text: '猫猫' });
  assert.equal(last('error').code, 'empty-prompt');
});

test('attention: the 2017 and GPT-2 variants work as well', async () => {
  for (const arch of ['original2017', 'gpt2']) {
    const { core, last } = await ready({ arch });
    await core.handle({ type: 'attention', text: 'The cat' });
    const a = last('attention');
    assert.equal(a.size, 7, arch);
    const m = a.maps[0][0];
    for (let i = 0; i < 7; i++) assert.ok(Math.abs(Array.from(m.slice(i * 7, (i + 1) * 7)).reduce((x, y) => x + y, 0) - 1) < 1e-5, `${arch} row ${i}`);
  }
});

test('save and load: the logits come back exactly, training changes them, and the settings come with the file', async () => {
  const a = await ready({ seed: 3 });
  await a.core.handle({ type: 'step', n: 25 });
  pump(a.core);
  await a.core.handle({ type: 'logits', text: 'The cat sat on', id: 1 });
  const L1 = a.last('logits').logits;
  await a.core.handle({ type: 'snapshot', id: 2 });
  const snap = a.last('snapshot');
  assert.equal(snap.step, 25);
  assert.equal(typeof snap.json, 'string');
  const file = JSON.parse(snap.json);
  assert.equal(file.format, 'transformer-explained-gpt');
  assert.equal(file.meta.source, 'sentences');
  assert.equal(file.meta.arch, 'modern');
  assert.deepEqual(file.tokenizer.chars, a.last('ready').chars);

  await a.core.handle({ type: 'step', n: 10 });
  pump(a.core);
  await a.core.handle({ type: 'logits', text: 'The cat sat on' });
  const L2 = a.last('logits').logits;
  assert.ok(L2.some((v, i) => v !== L1[i]), 'ten more steps changed the logits');

  await a.core.handle({ type: 'load', weights: snap.json, id: 3 });
  const loaded = a.last('loaded');
  assert.equal(loaded.step, 25);
  assert.equal(loaded.source, 'sentences');
  assert.equal(loaded.arch, 'modern');
  assert.equal(loaded.dModel, 16);
  assert.equal(loaded.notes.optimizerReset, true);
  await a.core.handle({ type: 'logits', text: 'The cat sat on' });
  const L3 = a.last('logits').logits;
  assert.equal(L3.length, L1.length);
  for (let i = 0; i < L1.length; i++) assert.equal(L3[i], L1[i], `logit ${i}`);

  // a fresh worker loads the same file and gets the same logits too
  const b = makeCore();
  await b.core.handle({ type: 'load', weights: snap.json });
  await b.core.handle({ type: 'logits', text: 'The cat sat on' });
  assert.deepEqual(Array.from(b.last('logits').logits), Array.from(L1));
  // and the page can build the same model from the file on its own thread
  const page = GPT.fromJSON(file);
  assert.equal(page.paramCount(), snap.params);
  // training continues from step 25
  await b.core.handle({ type: 'step', n: 5 });
  pump(b.core);
  assert.equal(b.core.trainer.stepCount, 30);
});

test('load refuses files that are not a saved model, with a bad-file code, and the current run keeps training', async () => {
  const { core, last, of } = await ready();
  await core.handle({ type: 'step', n: 5 });
  pump(core);
  const good = JSON.parse((await (async () => { await core.handle({ type: 'snapshot' }); return last('snapshot').json; })()));
  const cases = {
    'not json': 'hello',
    'other json': JSON.stringify({ hello: 1 }),
    'no alphabet': JSON.stringify({ ...good, tokenizer: undefined }),
    'alphabet of the wrong size': JSON.stringify({ ...good, tokenizer: { type: 'char', chars: ['a', 'b'] } }),
    'missing weights': JSON.stringify({ ...good, weights: {} }),
  };
  for (const [name, weights] of Object.entries(cases)) {
    await core.handle({ type: 'load', weights });
    assert.equal(last('error').code, 'bad-file', name);
    assert.equal(last('error').kept, true, `${name}: the current run is kept`);
  }
  // NaN in the weights: base64 of four NaN bytes in the first entry
  const bad = JSON.parse(JSON.stringify(good));
  const first = Object.values(bad.weights)[0];
  const raw = Buffer.from(first.data, 'base64');
  raw.writeFloatLE(NaN, 0);
  first.data = raw.toString('base64');
  await core.handle({ type: 'load', weights: JSON.stringify(bad) });
  assert.equal(last('error').code, 'bad-file');
  assert.equal(last('error').reason, 'non-finite');
  // the run that was there before is untouched and still trains
  assert.equal(core.trainer.stepCount, 5);
  await core.handle({ type: 'step', n: 5 });
  pump(core);
  assert.equal(core.trainer.stepCount, 10);
  // the refusals are codes, not English
  assert.ok(of('error').every((e) => e.detail === undefined && typeof e.reason === 'string'));
});

test('a file with custom text carries the text, so loading it resumes on the same text', async () => {
  const text = 'abcabcabd '.repeat(30);
  const a = await ready({ source: 'custom', text });
  await a.core.handle({ type: 'snapshot' });
  const file = JSON.parse(a.last('snapshot').json);
  assert.equal(file.meta.customText, text);
  const b = makeCore();
  await b.core.handle({ type: 'load', weights: a.last('snapshot').json });
  assert.equal(b.last('loaded').source, 'custom');
  assert.equal(b.last('loaded').customText, text, 'the page gets the text back');
  assert.equal(b.last('loaded').trainTokens, Math.floor(text.length * 0.9));
});

test('own text: the minimum length is exact for the context length, and one character less is refused', async () => {
  for (const ctx of [8, 16, 64]) {
    const min = minTextLength(ctx);
    const text = (n) => 'abcdefghij'.repeat(Math.ceil(n / 10)).slice(0, n);
    const ok = await ready({ source: 'custom', text: text(min), custom: { ...TINY, contextLength: ctx } });
    assert.equal(ok.last('ready').source, 'custom', `context ${ctx}, ${min} characters`);
    await ok.core.handle({ type: 'step', n: 3 });
    pump(ok.core);
    assert.equal(ok.core.trainer.stepCount, 3);
    assert.ok(Number.isFinite(ok.last('progress').valLoss));
    const short = await ready({ source: 'custom', text: text(min - 1), custom: { ...TINY, contextLength: ctx } });
    const err = short.last('error');
    assert.equal(err.code, 'text-too-short', `context ${ctx}, ${min - 1} characters`);
    assert.equal(err.need, min);
    assert.equal(err.have, min - 1);
  }
  const one = await ready({ source: 'custom', text: 'a'.repeat(500) });
  assert.equal(one.last('error').code, 'text-one-char');
  const none = await ready({ source: 'custom', text: '' });
  assert.equal(none.last('error').code, 'text-too-short');
});

test('own text: newlines are unified, and too many kinds of characters are cut down with the count reported', () => {
  assert.equal(normalizeText('a\r\nb\rc').text, 'a\nb\nc');
  const wild = Array.from({ length: 400 }, (_, i) => String.fromCodePoint(0x4e00 + i)).join('') + 'e'.repeat(1000);
  const n = normalizeText(wild);
  assert.ok(n.distinct <= MAX_VOCAB);
  assert.ok(n.replaced > 250);
  assert.ok(n.text.includes('e'.repeat(1000)), 'the common character survives');
  assert.equal(Array.from(n.text).length, Array.from(wild).length);
  const big = normalizeText('ab'.repeat(20), { maxChars: 10 });
  assert.equal(big.text.length, 10);
  assert.equal(big.truncated, true);
});

test('own text through init reports what was replaced', async () => {
  const wild = Array.from({ length: 300 }, (_, i) => String.fromCodePoint(0x4e00 + i)).join('') + 'the cat sat. '.repeat(100);
  const { last } = await ready({ source: 'custom', text: wild });
  assert.ok(last('ready').notes.replaced > 100);
  assert.ok(last('ready').vocabSize <= MAX_VOCAB);
});

test('big texts are fetched on demand, a failed fetch is a load-failed error, and a newer init wins over an older one', async () => {
  const asked = [];
  let release;
  const slow = new Promise((r) => { release = r; });
  const { core, of, out } = makeCore({
    loadText: async (source) => { asked.push(source); if (source === 'shakespeare') { await slow; return BIG_TEXT; } if (source === 'creanga') throw Object.assign(new Error('HTTP 404'), { status: 404 }); return BIG_TEXT; },
  });
  assert.deepEqual(asked, [], 'nothing is fetched before it is asked for');
  const first = core.handle({ type: 'init', source: 'shakespeare', custom: TINY, id: 1 });
  const second = core.handle({ type: 'init', source: 'sentences', custom: TINY, id: 2 });
  await second;
  release();
  await first;
  assert.deepEqual(of('ready').map((m) => m.id), [2], 'the older init never says ready');
  const sup = of('error').filter((e) => e.id === 1);
  assert.deepEqual(sup.map((e) => e.code), ['superseded'], 'but it is answered, so nobody waits for it');
  assert.equal(core.run, 2);
  assert.ok(out.filter((m) => m.type === 'progress').every((m) => m.run === 2));
  await core.handle({ type: 'init', source: 'creanga', custom: TINY, id: 3 });
  const err = of('error').at(-1);
  assert.equal(err.code, 'load-failed');
  assert.equal(err.source, 'creanga');
  assert.equal(err.status, 404);
  await core.handle({ type: 'init', source: 'shakespeare', custom: TINY, id: 4 });
  assert.equal(of('ready').at(-1).source, 'shakespeare');
  assert.deepEqual(asked, ['shakespeare', 'creanga', 'shakespeare']);
});

test('additions: held-out sums never appear in the training text, in either order, and the score counts only those', async () => {
  const { text, heldOut } = buildAdditions({ seed: 7 });
  assert.equal(heldOut.length, 60);
  const lines = new Set(text.split('\n'));
  assert.ok(text.split('\n').length > 15000, 'most of the text is kept');
  for (const { a, b } of heldOut) {
    assert.ok(!lines.has(`${a}+${b}=${a + b}`), `${a}+${b} is held out`);
    assert.ok(!lines.has(`${b}+${a}=${a + b}`), `${b}+${a} is held out`);
  }
  assert.ok(lines.has('1+1=2') && lines.has('3+4=7'), 'other sums are there');
  assert.equal(new Set(heldOut.map(({ a, b }) => `${Math.min(a, b)}+${Math.max(a, b)}`)).size, 60, 'sixty different sums');

  const { core, of, last } = await ready({ source: 'additions' });
  assert.equal(last('ready').hasScore, true);
  assert.equal(last('ready').prompt, '12+7=');
  await core.handle({ type: 'step', n: 40 });
  pump(core);
  const score = last('score');
  assert.equal(score.total, 60);
  assert.ok(score.correct >= 0 && score.correct <= 60);
  assert.ok(score.examples.length > 0 && score.examples.every((e) => typeof e.answer === 'string'));
  assert.equal(score.step, 40);
  assert.ok(of('score').length >= 1);
  // other texts have no score
  const other = await ready();
  assert.equal(other.last('ready').hasScore, false);
  await other.core.handle({ type: 'step', n: 5 });
  pump(other.core);
  assert.equal(other.of('score').length, 0);
});

test('additions: a trained model scores the held-out sums with the right answer text (greedy, up to the newline)', async () => {
  const { core } = await ready({ source: 'additions' });
  // a model that has learned nothing scores near zero; the check is that the scoring itself compares strings exactly
  const a = core.held[0];
  const t = core.trainer;
  const spy = [];
  const real = t.model.generate.bind(t.model);
  t.model.generate = (ids, n, sampler, rng, opts) => { spy.push(t.tokenizer.decode(ids)); return real(ids, n, sampler, rng, opts); };
  core.maybeScore(true);
  assert.equal(spy.length, 60);
  assert.equal(spy[0], `\n${a.a}+${a.b}=`);
});

test('speed test: every size gets a speed, the suggestion is one of them, and it cannot run during training', async () => {
  const { core, last } = await ready({ custom: null, size: 'small' });
  await core.handle({ type: 'speedTest', budgetMs: 300, id: 4 });
  const s = last('speed');
  assert.equal(s.id, 4);
  assert.deepEqual(Object.keys(s.stepsPerSec), SIZE_ORDER);
  for (const v of Object.values(s.stepsPerSec)) assert.ok(v > 0 && Number.isFinite(v));
  assert.ok(SIZE_ORDER.includes(s.suggestion));
  assert.ok(s.stepsPerSec.small >= s.stepsPerSec.large * 0.8, 'a small model is not slower than a large one');
  await core.handle({ type: 'start' });
  await core.handle({ type: 'speedTest', budgetMs: 100 });
  assert.equal(last('error').code, 'busy');
  await core.handle({ type: 'pause' });
});

test('speed test with a fake clock: a slow device is suggested the small size, a fast one the large size', async () => {
  // The three presets are shrunk for this test (and put back), so that only the clock decides the speeds.
  const saved = Object.fromEntries(SIZE_ORDER.map((n) => [n, { ...SIZE_PRESETS[n] }]));
  for (const n of SIZE_ORDER) Object.assign(SIZE_PRESETS[n], TINY);
  const run = async (msPerStep) => {
    let clock = 0;
    const h = makeCore({ now: () => clock });
    await h.core.handle({ type: 'init', source: 'sentences', custom: TINY });
    // every training step costs msPerStep of fake time
    const proto = Object.getPrototypeOf(h.core.trainer);
    const real = proto.step;
    proto.step = function step() { clock += msPerStep; return real.call(this); };
    try {
      await h.core.handle({ type: 'speedTest', budgetMs: 300 });
    } finally {
      proto.step = real;
    }
    return h.last('speed');
  };
  try {
    const slow = await run(2000); // half a step a second
    const fast = await run(2); // 500 steps a second
    assert.equal(slow.suggestion, 'small');
    assert.equal(fast.suggestion, 'large');
    assert.ok(Math.abs(fast.stepsPerSec.small - 500) < 1);
    assert.ok(Math.abs(slow.stepsPerSec.large - 0.5) < 0.01);
  } finally {
    for (const n of SIZE_ORDER) Object.assign(SIZE_PRESETS[n], saved[n]);
  }
});

test('architectures and sizes: every architecture and every size trains a step and stays finite', async () => {
  const combos = [...Object.keys(ARCH).map((arch) => [arch, 'small']), ['modern', 'medium'], ['modern', 'large']];
  for (const [arch, size] of combos) {
    const { core, of } = await ready({ arch, size, custom: null });
    await core.handle({ type: 'step', n: 2 });
    pump(core);
    assert.equal(core.trainer.stepCount, 2, `${arch} ${size}`);
    assert.ok(of('progress').every((p) => p.loss === null || Number.isFinite(p.loss)));
  }
});

test('resolveRunOptions: the learning rate follows the size until it is set, and then so does the lowest rate', () => {
  const small = resolveRunOptions({ size: 'small' });
  const large = resolveRunOptions({ size: 'large' });
  assert.equal(small.dModel, 32);
  assert.equal(large.nLayers, 3);
  assert.equal(resolveRunOptions({ size: 'large', lr: 0.001 }).lr, 0.001);
  assert.equal(resolveRunOptions({ size: 'large', lr: 0.001 }).minLr, 0.0001);
  assert.equal(resolveRunOptions({ custom: { dModel: 8, nHeads: 2 } }).dModel, 8);
  assert.throws(() => resolveRunOptions({ size: 'nope' }), (e) => e.code === 'bad-settings');
});

test('default prompts exist for every source', () => {
  for (const s of SOURCES) assert.equal(typeof defaultPrompt(s, 'Hello there\nsecond'), 'string');
  assert.equal(defaultPrompt('custom', '\n\nHello there friend\n'), 'Hello ther');
  assert.equal(defaultPrompt('shakespeare'), 'ROMEO:\n');
});

// ---------------------------------------------------------------------------------------------------------------------
// Review fixes: big custom texts, init and load interleaving, superseded requests, meta and alphabet checks, text-less files

const BAD = JSON.stringify({ hello: 1 });
const slowText = () => { let release, fail; const p = new Promise((res, rej) => { release = res; fail = rej; }); return { p, release, fail }; };

test('a custom text above 400,000 characters survives save and load, whole', async () => {
  const text = BIG_TEXT.repeat(Math.ceil(410000 / BIG_TEXT.length)).slice(0, 410000);
  const a = await ready({ source: 'custom', text });
  await a.core.handle({ type: 'step', n: 3 });
  pump(a.core);
  await a.core.handle({ type: 'snapshot' });
  const json = a.last('snapshot').json;
  assert.equal(JSON.parse(json).meta.customText.length, 410000);
  const b = makeCore();
  await b.core.handle({ type: 'load', weights: json });
  const l = b.last('loaded');
  assert.equal(l.source, 'custom');
  assert.equal(l.trainTokens + l.valTokens, 410000);
  assert.equal(l.customText.length, 410000);
  assert.equal(l.needsText, false);
  assert.equal(l.step, 3);
});

test('a custom-text file saved without the text loads, works for sampling, refuses to train, and takes the text afterwards', async () => {
  const text = 'the quick brown fox jumps over the lazy dog. '.repeat(20);
  const a = await ready({ source: 'custom', text });
  await a.core.handle({ type: 'step', n: 4 });
  pump(a.core);
  await a.core.handle({ type: 'logits', text: 'the quick' });
  const L1 = a.last('logits').logits;
  await a.core.handle({ type: 'snapshot' });
  const file = JSON.parse(a.last('snapshot').json);
  delete file.meta.customText;
  const b = makeCore();
  await b.core.handle({ type: 'load', weights: JSON.stringify(file) });
  const l = b.last('loaded');
  assert.equal(l.needsText, true);
  assert.equal(l.source, 'custom');
  assert.equal(l.step, 4);
  assert.equal(l.customText, undefined);
  assert.notEqual(l.trainTokens, 0, 'never a false "0 characters"');
  // the weights are there: same logits, sampling works
  await b.core.handle({ type: 'logits', text: 'the quick' });
  assert.deepEqual(Array.from(b.last('logits').logits), Array.from(L1));
  await b.core.handle({ type: 'sample', prompt: 'the ', n: 10 });
  assert.equal(Array.from(b.last('sample').text).length, 10);
  // training waits for the text
  await b.core.handle({ type: 'start' });
  assert.equal(b.last('error').code, 'text-missing');
  assert.equal(b.core.running, false);
  // a text with characters outside the alphabet is refused with a count; a good one is taken and the step stays
  await b.core.handle({ type: 'text', text: 'the quick brown fox 猫猫 '.repeat(20) });
  assert.equal(b.last('error').code, 'text-alphabet');
  assert.equal(b.last('error').count, 40);
  await b.core.handle({ type: 'text', text, id: 7 });
  const l2 = b.last('loaded');
  assert.equal(l2.id, 7);
  assert.equal(l2.step, 4);
  assert.equal(l2.needsText, false);
  assert.equal(l2.customText, text);
  await b.core.handle({ type: 'step', n: 3 });
  pump(b.core);
  assert.equal(b.core.trainer.stepCount, 7);
  await b.core.handle({ type: 'snapshot' });
  assert.equal(JSON.parse(b.last('snapshot').json).meta.customText, text);
});

test('a refused file during a pending download-backed init does not kill the init', async () => {
  const gate = slowText();
  const { core, out, of } = makeCore({ loadText: async () => { await gate.p; return BIG_TEXT; } });
  await core.handle({ type: 'init', source: 'sentences', custom: TINY, id: 1 });
  const pending = core.handle({ type: 'init', source: 'shakespeare', custom: TINY, id: 2 });
  await core.handle({ type: 'load', weights: 'not json', id: 3 });
  const refusal = of('error').find((e) => e.id === 3);
  assert.equal(refusal.code, 'bad-file');
  gate.release();
  await pending;
  const ready2 = of('ready').find((m) => m.id === 2);
  assert.ok(ready2, 'the init still answers ready');
  assert.equal(ready2.source, 'shakespeare');
  assert.ok(core.trainer, 'and there is a model');
  assert.equal(of('error').filter((e) => e.id === 2).length, 0);
  await core.handle({ type: 'step', n: 2 });
  pump(core);
  assert.equal(core.trainer.stepCount, 2);
  assert.ok(out.every((m) => m.type !== 'error' || m.code !== 'superseded'));
});

test('a good file loaded during a pending init replaces it: the init is answered "superseded", the load wins', async () => {
  const a = await ready();
  await a.core.handle({ type: 'snapshot' });
  const json = a.last('snapshot').json;
  const gate = slowText();
  const { core, of } = makeCore({ loadText: async () => { await gate.p; return BIG_TEXT; } });
  const pending = core.handle({ type: 'init', source: 'shakespeare', custom: TINY, id: 1 });
  await core.handle({ type: 'load', weights: json, id: 2 });
  assert.equal(of('loaded').length, 1);
  gate.release();
  await pending;
  assert.deepEqual(of('error').filter((e) => e.id === 1).map((e) => e.code), ['superseded']);
  assert.equal(of('ready').length, 0, 'the older init never says ready');
  assert.equal(core.meta.source, 'sentences');
  assert.ok(core.trainer);
});

test('an older download that fails after a newer init is ready is answered "superseded", never load-failed on the live run', async () => {
  const gate = slowText();
  const { core, of, out } = makeCore({ loadText: async (source) => { if (source === 'shakespeare') return gate.p; return BIG_TEXT; } });
  const first = core.handle({ type: 'init', source: 'shakespeare', custom: TINY, id: 1 });
  await core.handle({ type: 'init', source: 'sentences', custom: TINY, id: 2 });
  await core.handle({ type: 'start' });
  gate.fail(Object.assign(new Error('offline'), { status: undefined }));
  await first;
  assert.deepEqual(of('error').map((e) => [e.id, e.code]), [[1, 'superseded']]);
  assert.equal(out.some((m) => m.code === 'load-failed'), false);
  assert.equal(core.running, true, 'the live run keeps going');
  assert.ok(core.trainer);
  assert.equal(of('ready').length, 1);
  // the same for a load whose own text download fails after it was itself superseded
  const g2 = slowText();
  const h = makeCore({ loadText: async (s) => (s === 'shakespeare' ? g2.p : BIG_TEXT) });
  await h.core.handle({ type: 'init', source: 'sentences', custom: TINY });
  await h.core.handle({ type: 'snapshot' });
  const file = JSON.parse(h.last('snapshot').json);
  file.meta.source = 'shakespeare';
  const pend = h.core.handle({ type: 'load', weights: JSON.stringify(file), id: 5 });
  await h.core.handle({ type: 'init', source: 'sentences', custom: TINY, id: 6 });
  g2.fail(new Error('offline'));
  await pend;
  assert.deepEqual(h.of('error').filter((e) => e.id === 5).map((e) => e.code), ['superseded']);
});

test('a failed download for the current init is still load-failed, and a refused load keeps the run that was there', async () => {
  const { core, of } = makeCore({ loadText: async () => { throw Object.assign(new Error('x'), { status: 503 }); } });
  await core.handle({ type: 'init', source: 'creanga', custom: TINY, id: 1 });
  assert.equal(of('error').at(-1).code, 'load-failed');
  assert.equal(of('error').at(-1).status, 503);
});

test('load validates the meta: a step or learning rate that is not a sane number refuses the file instead of poisoning the weights', async () => {
  const a = await ready();
  await a.core.handle({ type: 'step', n: 3 });
  pump(a.core);
  await a.core.handle({ type: 'snapshot' });
  const good = JSON.parse(a.last('snapshot').json);
  const cases = [
    ['step "x"', { step: 'x' }], ['step "25"', { step: '25' }], ['step -1', { step: -1 }], ['step 1.5', { step: 1.5 }], ['step 1e12', { step: 1e12 }],
    ['lr 0', { lr: 0 }], ['lr -1', { lr: -1 }], ['lr 1e9', { lr: 1e9 }], ['seed "a"', { seed: 'a' }], ['seed 1.5', { seed: 1.5 }], ['customText 5', { source: 'custom', customText: 5 }],
  ];
  for (const [label, patch] of cases) {
    const h = makeCore();
    await h.core.handle({ type: 'load', weights: JSON.stringify({ ...good, meta: { ...good.meta, ...patch } }) });
    assert.equal(h.last('error').code, 'bad-file', label);
    assert.equal(h.last('error').reason, 'bad-meta', label);
    assert.equal(h.core.trainer, null, label);
  }
  // lr 1e400 is Infinity once parsed
  const h = makeCore();
  await h.core.handle({ type: 'load', weights: JSON.stringify({ ...good, meta: { ...good.meta, lr: 1 } }).replace('"lr":1', '"lr":1e400') });
  assert.equal(h.last('error').reason, 'bad-meta');
  // a meta that is not an object
  await h.core.handle({ type: 'load', weights: JSON.stringify({ ...good, meta: 'x' }) });
  assert.equal(h.last('error').reason, 'bad-meta');
  // missing fields are fine
  const m = makeCore();
  await m.core.handle({ type: 'load', weights: JSON.stringify({ ...good, meta: { source: 'sentences' } }) });
  assert.equal(m.last('loaded').step, 0);
  const none = makeCore();
  const noMeta = { ...good };
  delete noMeta.meta;
  await none.core.handle({ type: 'load', weights: JSON.stringify(noMeta) });
  assert.equal(none.last('loaded').source, 'sentences');
});

test('load refuses a file whose alphabet is not the one its text gives (same size, one character swapped)', async () => {
  const a = await ready();
  await a.core.handle({ type: 'snapshot' });
  const f = JSON.parse(a.last('snapshot').json);
  const i = f.tokenizer.chars.indexOf('e');
  f.tokenizer.chars[i] = '#';
  const b = makeCore();
  await b.core.handle({ type: 'load', weights: JSON.stringify(f) });
  assert.equal(b.last('error').code, 'bad-file');
  assert.equal(b.last('error').reason, 'alphabet-mismatch');
  assert.equal(b.core.trainer, null);
});

test('a pause remembers the steps left of a "+N steps" request, and none for an endless run', async () => {
  const { core, last } = await ready();
  await core.handle({ type: 'step', n: 50 });
  while (core.running && core.trainer.stepCount < 10) core.runSlice(0); // one step per slice
  await core.handle({ type: 'pause' });
  assert.equal(last('paused').remaining, 50 - core.trainer.stepCount);
  assert.ok(last('paused').remaining > 0);
  // "resume" goes on with what was asked for, and stops there
  await core.handle({ type: 'resume' });
  assert.equal(core.running, true);
  pump(core);
  assert.equal(core.trainer.stepCount, 50);
  assert.equal(last('paused').reason, 'steps');
  await core.handle({ type: 'start' });
  while (core.running && core.trainer.stepCount < 55) core.runSlice(0);
  await core.handle({ type: 'pause' });
  assert.equal(last('paused').remaining, null);
  // an endless run resumes as an endless run
  await core.handle({ type: 'resume' });
  assert.equal(core.running, true);
  while (core.running && core.trainer.stepCount < 70) core.runSlice(0);
  assert.equal(core.running, true);
  assert.ok(core.trainer.stepCount >= 70);
});

test('the sums scorer: a stubbed generate that answers right scores 60 of 60, wrong scores 0, half right scores 30', async () => {
  const { core, of } = await ready({ source: 'additions' });
  const t = core.trainer;
  const tok = t.tokenizer;
  const answer = (mode) => (ids) => {
    const m = /(\d+)\+(\d+)=$/.exec(tok.decode(ids));
    const sum = +m[1] + +m[2];
    const given = mode === 'right' ? sum : mode === 'wrong' ? sum + 1 : (+m[1] % 2 === 0 ? sum : sum + 1);
    return Int32Array.from([...ids, ...tok.encode(`${given}\n`)]);
  };
  const real = t.model.generate;
  try {
    for (const [mode, want] of [['right', 60], ['wrong', 0]]) {
      t.model.generate = answer(mode);
      core.lastScore = { step: -1, at: -Infinity };
      core.maybeScore(true);
      const s = of('score').at(-1);
      assert.equal(s.correct, want, mode);
      assert.equal(s.total, 60);
    }
    t.model.generate = answer('half');
    core.lastScore = { step: -1, at: -Infinity };
    core.maybeScore(true);
    const half = core.held.filter(({ a }) => a % 2 === 0).length;
    assert.equal(of('score').at(-1).correct, half);
    assert.ok(half > 5 && half < 55, `${half} of 60`);
    // a generate that returns the answer without the newline, or with extra text after it, is judged by the line
    t.model.generate = (ids) => { const m = /(\d+)\+(\d+)=$/.exec(tok.decode(ids)); return Int32Array.from([...ids, ...tok.encode(`${+m[1] + +m[2]}\n9`)]); };
    core.lastScore = { step: -1, at: -Infinity };
    core.maybeScore(true);
    assert.equal(of('score').at(-1).correct, 60);
  } finally {
    t.model.generate = real;
  }
});

// ---------------------------------------------------------------------------------------------------------------------
// The page's client of the worker (widgets/gpt/client.js), with a fake Worker

class FakeWorker {
  constructor() { this.sent = []; FakeWorker.last = this; }
  postMessage(m) { this.sent.push(m); }
  emit(m) { this.onmessage({ data: m }); }
  terminate() { this.ended = true; }
}
globalThis.Worker = FakeWorker;
const { TrainClient } = await import('../docs/assets/js/widgets/gpt/client.js');

function makeClient() {
  const seen = [];
  const crashes = [];
  const client = new TrainClient('x.js', { onMessage: (m) => seen.push(m), onCrash: (m) => crashes.push(m) });
  return { client, seen, crashes, w: FakeWorker.last, types: () => seen.map((m) => m.type) };
}

test('client: a reply is matched to its request by id, resolves it, and is also shown to the page', async () => {
  const { client, seen, w } = makeClient();
  const p = client.request({ type: 'sample', prompt: 'a' });
  const sent = w.sent[0];
  assert.equal(sent.type, 'sample');
  assert.equal(typeof sent.id, 'number');
  w.emit({ type: 'sample', id: sent.id, run: 0, text: 'x' });
  assert.equal((await p).text, 'x');
  assert.equal(seen.length, 1);
  // two requests at once get two ids and answer in either order
  const a = client.request({ type: 'logits' });
  const b = client.request({ type: 'logits' });
  const [ia, ib] = w.sent.slice(-2).map((m) => m.id);
  assert.notEqual(ia, ib);
  w.emit({ type: 'logits', id: ib, run: 0, logits: [2] });
  w.emit({ type: 'logits', id: ia, run: 0, logits: [1] });
  assert.deepEqual([(await a).logits[0], (await b).logits[0]], [1, 2]);
});

test('client: an error reply rejects the request and reaches the page once', async () => {
  const { client, seen, w } = makeClient();
  const p = client.request({ type: 'attention', text: 'x' });
  w.emit({ type: 'error', id: w.sent[0].id, run: 0, code: 'empty-prompt' });
  await assert.rejects(p, (e) => e.code === 'empty-prompt');
  assert.deepEqual(seen.map((m) => m.code), ['empty-prompt']);
});

test('client: messages of another run are dropped, and so is everything of the old run while an init is pending', async () => {
  const { client, seen, w, types } = makeClient();
  w.emit({ type: 'ready', run: 3 });
  assert.equal(client.run, 3);
  w.emit({ type: 'progress', run: 2, step: 5 }); // an older run
  w.emit({ type: 'progress', run: 3, step: 6 });
  assert.deepEqual(seen.filter((m) => m.type === 'progress').map((m) => m.step), [6]);
  const init = client.request({ type: 'init' });
  w.emit({ type: 'progress', run: 3, step: 7 }); // the old run, after a reset was asked for
  w.emit({ type: 'paused', run: 3 });
  assert.equal(seen.filter((m) => m.type === 'progress').length, 1);
  assert.equal(types().includes('paused'), false);
  w.emit({ type: 'ready', id: w.sent.at(-1).id, run: 4 });
  await init;
  assert.equal(client.run, 4);
  w.emit({ type: 'progress', run: 4, step: 1 });
  w.emit({ type: 'progress', run: 3, step: 99 });
  assert.deepEqual(seen.filter((m) => m.type === 'progress').map((m) => m.step), [6, 1]);
  // a run-bound error that answers no request is also tied to its run
  w.emit({ type: 'error', run: 3, code: 'diverged' });
  assert.equal(seen.filter((m) => m.code === 'diverged').length, 0);
  w.emit({ type: 'error', run: 4, code: 'diverged' });
  assert.equal(seen.filter((m) => m.code === 'diverged').length, 1);
});

test('client: a superseded request rejects its caller but is never shown to the page, and never marks the live run', async () => {
  const { client, seen, w } = makeClient();
  w.emit({ type: 'ready', run: 1 });
  const first = client.request({ type: 'init', source: 'shakespeare' });
  const second = client.request({ type: 'init', source: 'sentences' });
  const [id1, id2] = w.sent.map((m) => m.id);
  w.emit({ type: 'ready', id: id2, run: 2 });
  w.emit({ type: 'error', id: id1, run: 2, code: 'superseded' });
  await second;
  await assert.rejects(first, (e) => e.code === 'superseded');
  assert.equal(seen.filter((m) => m.type === 'error').length, 0, 'no error reached the page');
  assert.equal(client.initIds.size, 0);
  assert.equal(client.pending.size, 0);
  // the older request answering "superseded" first does not end the wait for the newer one
  const a = client.request({ type: 'init' });
  const b = client.request({ type: 'load', weights: '{}' });
  const [ia, ib] = w.sent.slice(-2).map((m) => m.id);
  w.emit({ type: 'error', id: ia, run: 2, code: 'superseded' });
  await assert.rejects(a, (e) => e.code === 'superseded');
  assert.equal(client.initIds.has(ib), true);
  w.emit({ type: 'progress', run: 2, step: 3 });
  assert.equal(seen.filter((m) => m.type === 'progress').length, 0, 'still waiting for the load: old-run messages stay dropped');
  w.emit({ type: 'loaded', id: ib, run: 3 });
  await b;
  assert.equal(client.run, 3);
});

test('client: a refused file does not cut off the current run, and a worker crash is reported', async () => {
  const { client, seen, w, crashes } = makeClient();
  w.emit({ type: 'ready', run: 5 });
  const load = client.request({ type: 'load', weights: 'x' });
  w.emit({ type: 'error', id: w.sent.at(-1).id, run: 5, code: 'bad-file', reason: 'not-json', kept: true });
  await assert.rejects(load, (e) => e.code === 'bad-file');
  assert.equal(seen.filter((m) => m.code === 'bad-file').length, 1, 'the page is told why');
  w.emit({ type: 'progress', run: 5, step: 8 });
  assert.equal(seen.filter((m) => m.type === 'progress').length, 1, 'the run goes on');
  w.worker = w;
  w.onerror({ message: 'boom', preventDefault() {} });
  assert.deepEqual(crashes, ['boom']);
  // terminate rejects whatever is still waiting
  const waiting = client.request({ type: 'snapshot' });
  client.terminate();
  await assert.rejects(waiting, (e) => e.code === 'terminated');
  assert.equal(w.ended, true);
});

// ---------------------------------------------------------------------------------------------------------------------
// Second review round

test('client: while an older init is still downloading, the live run is not muted (progress, paused, diverged all arrive)', async () => {
  const { client, seen, w } = makeClient();
  w.emit({ type: 'ready', run: 1 });
  const old = client.request({ type: 'init', source: 'shakespeare' });
  old.catch(() => {});
  client.request({ type: 'init', source: 'sentences' });
  const [id1, id2] = w.sent.map((m) => m.id);
  w.emit({ type: 'ready', id: id2, run: 3 });
  w.emit({ type: 'progress', run: 3, step: 0, initial: true, valLoss: 3.7 });
  w.emit({ type: 'progress', run: 3, step: 40, running: true });
  w.emit({ type: 'paused', run: 3, step: 41, reason: 'user' });
  w.emit({ type: 'error', run: 3, code: 'diverged' });
  assert.deepEqual(seen.map((m) => m.type), ['ready', 'ready', 'progress', 'progress', 'paused', 'error']);
  assert.equal(seen.find((m) => m.initial).valLoss, 3.7, 'the first validation loss is not lost');
  assert.equal(client.initIds.size, 0);
  // the old request still gets its answer when it comes, without reaching the page or the live run
  w.emit({ type: 'error', id: id1, run: 3, code: 'superseded' });
  await assert.rejects(old, (e) => e.code === 'superseded');
  w.emit({ type: 'progress', run: 3, step: 60 });
  assert.equal(seen.filter((m) => m.type === 'progress').length, 3);
  assert.equal(seen.filter((m) => m.code === 'superseded').length, 0);
  // an older run's messages are still dropped
  w.emit({ type: 'progress', run: 1, step: 7 });
  assert.equal(seen.filter((m) => m.type === 'progress').length, 3);
  // a request newer than the one that answered keeps the old run muted until it answers
  const newer = client.request({ type: 'init' });
  const idN = w.sent.at(-1).id;
  w.emit({ type: 'progress', run: 3, step: 70 });
  assert.equal(seen.filter((m) => m.type === 'progress').length, 3);
  w.emit({ type: 'ready', id: idN, run: 4 });
  await newer;
  w.emit({ type: 'progress', run: 4, step: 1 });
  assert.equal(seen.filter((m) => m.type === 'progress').length, 4);
});

test('a "+N steps" request that ended just before the hidden-page pause is not resumed, and resume says so', async () => {
  const { core, out, last } = await ready();
  await core.handle({ type: 'step', n: 10 });
  pump(core); // the 10 steps end
  assert.equal(last('paused').reason, 'steps');
  await core.handle({ type: 'pause' }); // the page's pause for a hidden page arrives afterwards
  assert.equal(last('paused').wasRunning, false);
  await core.handle({ type: 'resume' });
  assert.equal(core.running, false, 'no endless run');
  assert.equal(core.trainer.stepCount, 10);
  assert.equal(last('paused').reason, 'steps', 'the page is told, so it does not wait');
  assert.ok(out.at(-1).type === 'paused');
});

test('a model that needs its text cannot be started or resumed, and resume does not start it either', async () => {
  const a = await ready({ source: 'custom', text: 'the quick brown fox jumps over the lazy dog. '.repeat(20) });
  await a.core.handle({ type: 'snapshot' });
  const file = JSON.parse(a.last('snapshot').json);
  delete file.meta.customText;
  const b = makeCore();
  await b.core.handle({ type: 'load', weights: JSON.stringify(file) });
  for (const msg of [{ type: 'start' }, { type: 'step', n: 3 }, { type: 'resume' }]) {
    await b.core.handle(msg);
    assert.equal(b.last('error').code, 'text-missing', msg.type);
    assert.equal(b.core.running, false);
  }
});
