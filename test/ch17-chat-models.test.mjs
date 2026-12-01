// Chapter 17 (Making a chat model): the numbers the page states, the masked loss, the LoRA fine-tune, the DPO loss.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { decodeModel } from '../docs/assets/js/model/modelfile.js';
import { noGrad, Tensor, crossEntropy } from '../docs/assets/js/engine/index.js';
import { nextToken } from '../docs/assets/js/model/inspect.js';
import { texToMathML } from '../docs/assets/js/ui/tex2mathml.js';
import { EXAMPLES, MARKERS, chatTokens, counted, maskedLoss, gradientShares } from '../docs/assets/js/widgets/ch17/template-core.js';
import {
  LoraSession, TARGET_SETS, DEFAULTS, adapterCount, layerShapes, sequenceLogProb, DPO_PAIRS, PROBES, DATA_SETS,
} from '../docs/assets/js/widgets/ch17/lora-core.js';
import { LoraController } from '../docs/assets/js/widgets/ch17/lora-run.js';
import { dpoTerms, sigmoid } from '../docs/assets/js/widgets/ch17/dpo-core.js';
import { templateFacts, arithmeticFacts, loraFacts } from '../docs/assets/js/widgets/ch17/facts.js';
import S from '../docs/assets/js/i18n/ch17.js';

const base = new URL('../docs/assets/models/demo', import.meta.url).pathname;
const manifest = JSON.parse(readFileSync(`${base}.json`, 'utf8'));
const bin = new Uint8Array(readFileSync(`${base}.bin`));
const { model, tokenizer } = decodeModel(manifest, bin);
const T = model.config.contextLength, V = model.config.vocabSize;
const html = readFileSync(new URL('../docs/chapters/17-chat-models.html', import.meta.url), 'utf8');

// ---------------------------------------------------------------- the template and the mask

test('every example chat fits the 32-token context and is cut into the pieces the page says', () => {
  for (const ex of EXAMPLES) {
    const chat = chatTokens(tokenizer, ex, T);
    assert.equal(chat.cut, 0, ex.id);
    assert.ok(chat.ids.length <= T, ex.id);
    // piece-by-piece tokenization equals tokenizing the whole text (no merge crosses a marker)
    const whole = tokenizer.encode(MARKERS.system + ex.system + MARKERS.user + ex.user + MARKERS.assistant + ex.answer + MARKERS.end);
    assert.deepEqual(Array.from(chat.ids), Array.from(whole), ex.id);
    assert.equal(chat.roles.length, chat.ids.length);
  }
  assert.equal(tokenizer.encode('[S]').length, 3, 'a marker is three byte tokens in this tokenizer');
});

test('the masked loss is the engine crossEntropy with a mask, and only answer positions count', () => {
  for (const ex of EXAMPLES) {
    const chat = chatTokens(tokenizer, ex, T);
    const n = chat.ids.length;
    const logits = noGrad(() => model.forward(chat.ids, 1, n));
    const targets = chat.ids.subarray(1);
    const scores = new Tensor(logits.data.slice(0, (n - 1) * V), [n - 1, V]);
    for (const mode of ['all', 'answer']) {
      const flags = counted(chat.roles, mode);
      assert.equal(flags[0], false, 'the first token is never predicted');
      const mask = Float32Array.from({ length: n - 1 }, (_, t) => (flags[t + 1] ? 1 : 0));
      const direct = noGrad(() => crossEntropy(scores, targets, mask)).item();
      const m = maskedLoss(model, chat, mode);
      assert.ok(Math.abs(m.loss - direct) < 1e-9, `${ex.id}/${mode}`);
      const rows = m.rows.filter((r) => r.counted);
      assert.equal(rows.length, m.count);
      assert.ok(Math.abs(rows.reduce((s, r) => s + r.loss, 0) / rows.length - m.loss) < 1e-5);
    }
    const ans = maskedLoss(model, chat, 'answer');
    ans.rows.forEach((r, t) => assert.equal(r.counted, ['answer', 'end'].includes(chat.roles[t + 1]), `${ex.id} position ${t}`));
    const answerTokens = tokenizer.encode(ex.answer).length + 3;
    assert.equal(ans.count, answerTokens, 'the answer and the three tokens of [E]');
    // The gradient follows the mask: exactly 0 where nothing counts.
    const shares = gradientShares(model, chat, 'answer');
    shares.forEach((s, t) => assert.ok(ans.rows[t].counted ? s > 0 : s === 0, `${ex.id} gradient at ${t}`));
    // Fewer counted positions means each carries more of the loss.
    assert.ok(Math.max(...shares) > Math.max(...gradientShares(model, chat, 'all')));
  }
});

test('an empty answer leaves only the end marker; a chat longer than the context is cut from the front', () => {
  const none = maskedLoss(model, chatTokens(tokenizer, { ...EXAMPLES[0], answer: '' }, T), 'answer');
  assert.equal(none.count, 3);
  const long = chatTokens(tokenizer, { ...EXAMPLES[0], answer: 'x '.repeat(30) }, T);
  assert.equal(long.ids.length, T);
  assert.ok(long.cut > 0 && long.roles.at(-1) === 'end');
});

// ---------------------------------------------------------------- LoRA

test('adapter counts follow the formula r (in + out) per layer, for every rank and target set', () => {
  const s = new LoraSession(manifest, bin);
  const shapes = layerShapes(model.config);
  assert.deepEqual(shapes['attn.q'], [64, 64]);
  assert.deepEqual(shapes['attn.v'], [64, 32], 'grouped-query attention: 2 key/value heads of 16');
  for (const targets of Object.keys(TARGET_SETS)) {
    for (let rank = 1; rank <= 8; rank++) {
      const info = s.begin({ rank, targets });
      const formula = adapterCount(model.config, TARGET_SETS[targets], rank);
      assert.equal(info.trainable, formula, `${targets} r=${rank}`);
      assert.equal(s.model.paramCount({ trainableOnly: true }), formula);
      assert.equal(s.model.paramCount(), s.total + formula);
    }
  }
  assert.equal(adapterCount(model.config, TARGET_SETS.qv, 1), 448);
  assert.equal(adapterCount(model.config, TARGET_SETS.attn, 1), 896);
  assert.equal(adapterCount(model.config, TARGET_SETS.all, 1), 2306);
  assert.equal(s.total, 164288);
});

test('the default fine-tune teaches the roof habit, leaves the base weights alone and merges without changing outputs', () => {
  const s = new LoraSession(manifest, bin);
  s.begin({ ...DEFAULTS });
  // B = 0: at the start the model gives exactly the base probabilities
  const start = s.snapshot();
  assert.deepEqual(start.probs.map((p) => Array.from(p)), s.before.probs.map((p) => Array.from(p)));
  assert.equal(start.samples.join('|'), s.before.samples.join('|'));
  while (!s.done) s.step();
  const r = s.finish();
  assert.equal(r.baseDrift, 0, 'the base weights are unchanged');
  assert.equal(r.trainable, 1792);
  assert.ok(r.losses.at(-1) < r.losses[0] - 0.3);
  const cat = r.probes[0];
  assert.ok(cat.focusBefore < 0.05 && cat.focusAfter > 0.7, `roof ${cat.focusBefore} -> ${cat.focusAfter}`);
  assert.ok(cat.oldBefore > 0.7 && cat.oldAfter < 0.2, `mat ${cat.oldBefore} -> ${cat.oldAfter}`);
  assert.ok(r.samplesAfter.filter((x) => x.includes('roof')).length >= 4, r.samplesAfter.join(' | '));
  assert.ok(r.samplesBefore.filter((x) => x.includes('roof')).length === 0);
  // merging is a rounding-sized change only
  assert.ok(r.mergeCheck.maxLogit < 1e-5, `scores differ by ${r.mergeCheck.maxLogit}`);
  assert.ok(r.mergeCheck.maxProb < 1e-5 && r.mergeCheck.samplesSame);
  assert.equal(r.mergeCheck.countAfter, 164288);
  assert.ok(s.model.loraConfig !== null, 'mergeCheck works on a copy; the real model keeps its adapters');
  const m = s.merge();
  assert.ok(m.maxLogit < 1e-5 && m.merged === 4 && m.countAfter === 164288 && s.model.loraConfig === null);
  const p = nextToken(s.model, s.tok, PROBES[0].prompt).probs[cat.focusId];
  assert.ok(Math.abs(p - cat.focusAfter) < 1e-5);
});

test('mixing in ordinary sentences keeps the dogs’ habit; the new habit alone leaks to the dogs', () => {
  const s = new LoraSession(manifest, bin);
  s.begin({ ...DEFAULTS, data: 'habit' });
  while (!s.done) s.step();
  const habit = s.finish();
  s.begin({ ...DEFAULTS, data: 'mixed' });
  while (!s.done) s.step();
  const mixed = s.finish();
  assert.ok(habit.probes[1].oldAfter < habit.probes[1].oldBefore - 0.2, 'the roof habit leaks: p(rug) falls for dogs');
  assert.ok(mixed.probes[1].oldAfter > habit.probes[1].oldAfter + 0.2, 'ordinary sentences keep the rug');
  assert.ok(mixed.probes[0].focusAfter > 0.5, 'the new habit is still learned');
  // the DPO pair about dogs: wrong way round after the habit-only run, right way round after the mixed run
  const margin = (r, id) => {
    const p = r.dpo.find((d) => d.id === id);
    return dpoTerms({ policy: p.policy, ref: p.ref, beta: 0.1 }).margin;
  };
  assert.ok(margin(habit, 'cat') > 0 && margin(mixed, 'cat') > 0);
  assert.ok(margin(habit, 'dog') < 0, `habit-only dog margin ${margin(habit, 'dog')}`);
  assert.ok(margin(mixed, 'dog') > 0, `mixed dog margin ${margin(mixed, 'dog')}`);
  s.begin({ ...DEFAULTS, targets: 'all', data: 'habit' });
  while (!s.done) s.step();
  assert.ok(s.finish().probes[1].oldAfter < habit.probes[1].oldAfter, 'adapting more layers leaks more (the page says so for rank 4)');
  s.begin({ ...DEFAULTS, targets: 'all', data: 'mixed' });
  while (!s.done) s.step();
  assert.ok(s.finish().probes[1].oldAfter > 0.7, 'with the mixture the dogs keep the rug even with every layer adapted');
  for (const lines of Object.values(DATA_SETS)) for (const line of lines) assert.ok(tokenizer.encode(line).length <= DEFAULTS.window, line);
});

test('the controller runs the same fine-tune as the session, in slices, with messages in order', () => {
  const messages = [];
  let pending = false;
  const controller = new LoraController({ post: (m) => messages.push(m), load: async () => ({ manifest, bin }), schedule: () => { pending = true; } });
  controller.session = new LoraSession(manifest, bin);
  controller.handle({ type: 'train', run: 7, settings: { ...DEFAULTS, steps: 12 } });
  let slices = 0;
  while (pending) { pending = false; controller.slice(); slices++; }
  const types = messages.map((m) => m.type);
  assert.equal(types[0], 'started');
  assert.equal(types.at(-1), 'done');
  assert.ok(types.slice(1, -1).every((x) => x === 'progress'));
  assert.equal(messages.filter((m) => m.type === 'progress').flatMap((m) => m.losses).length, 12);
  assert.ok(messages.every((m) => m.run === 7));
  assert.equal(messages.at(-1).result.losses.length, 12);
  controller.handle({ type: 'merge', run: 7 });
  assert.equal(messages.at(-1).type, 'merged');
  controller.handle({ type: 'reset' });
  assert.equal(messages.at(-1).type, 'reset');
  controller.handle({ type: 'merge', run: 8 });
  assert.equal(messages.at(-1).type, 'error', 'merging with nothing trained is an error message, not a throw');
  assert.ok(slices >= 1);
});

// ---------------------------------------------------------------- DPO

test('DPO: the loss is −ln σ(β(Δ_w − Δ_l)), ln 2 when the policy is the reference, and sums of token log probabilities', () => {
  const ref = { preferred: -3.6, other: -0.28 };
  const policy = { preferred: -0.13, other: -9.7 };
  const beta = 0.1;
  const d = dpoTerms({ policy, ref, beta });
  const direct = -Math.log(1 / (1 + Math.exp(-beta * ((policy.preferred - ref.preferred) - (policy.other - ref.other)))));
  assert.ok(Math.abs(d.loss - direct) < 1e-12);
  assert.ok(Math.abs(d.pPreferred - sigmoid(d.margin)) < 1e-15);
  assert.ok(Math.abs(dpoTerms({ policy: ref, ref, beta: 0.37 }).loss - Math.LN2) < 1e-15);
  assert.ok(dpoTerms({ policy: { preferred: -50, other: 0 }, ref, beta: 1 }).loss > 40, 'the softplus does not overflow');
  // sequenceLogProb against the chain of next-token probabilities
  for (const pair of DPO_PAIRS) {
    for (const cont of [pair.preferred, pair.other]) {
      const ids = tokenizer.encode(pair.prompt + cont);
      let total = 0;
      for (let i = tokenizer.encode(pair.prompt).length; i < ids.length; i++) total += Math.log(nextToken(model, tokenizer, tokenizer.decode(ids.subarray(0, i))).probs[ids[i]]);
      assert.ok(Math.abs(total - sequenceLogProb(model, tokenizer, pair.prompt, cont)) < 1e-5, `${pair.prompt}${cont}`);
    }
  }
});

// ---------------------------------------------------------------- the page

test('every number the prose asks for exists, and every equation renders', () => {
  const s = new LoraSession(manifest, bin);
  s.begin({ ...DEFAULTS });
  while (!s.done) s.step();
  const values = { ...templateFacts(model, tokenizer), ...arithmeticFacts(model), ...loraFacts(s.finish()) };
  const keys = new Set(Array.from(html.matchAll(/data-value="([^"]+)"/g), (m) => m[1]));
  const missing = Array.from(keys).filter((k) => values[k] === undefined || values[k] === null || values[k] === '');
  assert.deepEqual(missing, []);
  assert.ok(Object.values(values).every((v) => !/NaN|undefined|Infinity/.test(String(v))), 'no NaN in the numbers');
  const tex = Array.from(html.matchAll(/<(?:span|div) class="tex(?: display)?">([\s\S]*?)<\/(?:span|div)>/g), (m) => m[1]);
  assert.ok(tex.length > 25);
  for (const e of tex) {
    const unescaped = e.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
    assert.ok(!texToMathML(unescaped).includes('<merror>'), `does not render: ${e}`);
  }
});

test('the facts the prose states in words about the demo model hold', () => {
  const f = templateFacts(model, tokenizer);
  assert.equal(f['ch17-T'], '32');
  assert.equal(f['ch17-ex-n'], '29');
  assert.equal(f['ch17-continues'], 'never writes', 'the pretrained model does not write [E] in its continuation');
  assert.ok(f['ch17-continuation'].startsWith('␣mat.'), f['ch17-continuation']);
  assert.ok(Number(f['ch17-loss-rest']) < 1, 'the rest of the answer sentence is cheap');
  assert.ok(Number(f['ch17-loss-first']) > Number(f['ch17-lnV']), 'the first answer token is a surprise');
  assert.ok(Number(f['ch17-loss-end']) > Number(f['ch17-lnV']), 'the end marker costs more than a uniform guess');
  {
    // the page says the largest loss is on the [ that opens [E]
    const chat = chatTokens(tokenizer, EXAMPLES[0], T);
    const m = maskedLoss(model, chat, 'all');
    const worst = m.rows.reduce((w, r) => (r.loss > w.loss ? r : w));
    assert.equal(chat.roles[worst.t + 1], 'end');
    assert.equal(chat.pieces[worst.t + 1], '[');
    assert.equal(chat.roles[worst.t], 'answer', 'the first token of [E] follows the answer');
  }
  assert.ok(Number(f['ch17-above-uniform']) > 0, 'some predictions are worse than a uniform guess');
});

test('every widget string exists in English and the table has no empty entry', () => {
  for (const [key, value] of Object.entries(S)) assert.ok(typeof value.en === 'string' && value.en.length > 0, key);
  const used = new Set();
  for (const file of ['ch17-chat-models.js', 'ch17/template.js', 'ch17/lora.js', 'ch17/dpo.js', 'ch17/diagrams.js']) {
    const src = readFileSync(new URL(`../docs/assets/js/widgets/${file}`, import.meta.url), 'utf8');
    for (const m of src.matchAll(/tr\('(ch17-[a-z0-9-]+)'/g)) used.add(m[1]);
    for (const m of src.matchAll(/tr\(`(ch17-[a-z-]+)\$\{/g)) used.add(`${m[1]}*`);
  }
  const missing = Array.from(used).filter((k) => !k.endsWith('*') && !S[k]);
  assert.deepEqual(missing, []);
  for (const dyn of ['ch17-rlhf-', 'ch17-dpo-']) for (const k of ['a', 'b', 'c', 'd']) assert.ok(S[`${dyn}${k}`] && S[`${dyn}${k}-sub`], `${dyn}${k}`);
  for (const k of ['e', 'f']) assert.ok(S[`ch17-rlhf-${k}`] && S[`ch17-rlhf-${k}-sub`]);
});
