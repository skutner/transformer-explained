// Chapter 12 (The training loop): the live mini training (in the playground's training worker), the overfitting run,
// the number explorer and the loss-scale picture. Every number in the prose comes from here through fillValues:
//   - the arithmetic of the live run comes from the worker's "ready" message,
//   - the facts of the number formats from formats.js (checked against the engine's rounding by the page check),
//   - the gradient numbers from the demo model and the engine's backward pass,
//   - the figures of the papers (Hoffmann et al.'s Table 3, LLaMA's Table 2) are typed once below, as source data.

import { onLangChange, bigNumber } from '../ui/i18n.js';
import { fmtInt } from '../ui/util.js';
import { fillValues } from '../ui/values.js';
import { getDemoModel } from '../model/demo.js';
import { generateCorpus } from '../model/corpus.js';
import { roundToFp16, roundToBf16 } from '../engine/index.js';
import { DEFAULTS as TRAINER_DEFAULTS } from '../worker/trainer.js';
import S from '../i18n/ch12.js';
import { mountLive, LIVE, arithmetic } from './ch12/live.js';
import { mountOverfit, describe as describeOverfit } from './ch12/overfit.js';
import { SETUP as OF, CHOICES as OF_CHOICES, heldOutCount, modelInfo } from './ch12/overfit-core.js';
import { mountPrecision, mountLossScale, fmt, fmtGroup, pct, pow2 } from './ch12/precision.js';
import { FORMATS, FORMAT_IDS, facts, rounding, bitsOf, valueOfBits } from './ch12/formats.js';
import { demoNumbers, lossScaleStats } from './ch12/grads.js';

const hosts = {
  train: document.querySelector('[data-widget="ch12-train"]'),
  overfit: document.querySelector('[data-widget="ch12-overfit"]'),
  precision: document.querySelector('[data-widget="ch12-precision"]'),
  lossScale: document.querySelector('[data-widget="ch12-loss-scale"]'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch12-widget');

const handles = {};
const values = {};
const article = () => document.querySelector('article');
const int = fmtInt;
const f2 = (v) => v.toFixed(2);

handles.live = mountLive(hosts.train);
handles.overfit = mountOverfit(hosts.overfit);
handles.precision = mountPrecision(hosts.precision);
handles.lossScale = mountLossScale(hosts.lossScale);

// ------------------------------------------------------------------------------------------ source data

/** Table 3 of Hoffmann et al. (2022), Approach 1: parameters, tokens and training FLOPs of compute-optimal models. */
const HOFFMANN = [
  { n: ['400', 'million'], N: 4e8, D: 8.0e9, d: ['8.0', 'billion'], flops: 1.92e19 },
  { n: ['1', 'billion'], N: 1e9, D: 20.2e9, d: ['20.2', 'billion'], flops: 1.21e20 },
  { n: ['10', 'billion'], N: 1e10, D: 205.1e9, d: ['205.1', 'billion'], flops: 1.23e22 },
  { n: ['67', 'billion'], N: 67e9, D: 1.5e12, d: ['1.5', 'trillion'], flops: 5.76e23 },
  { n: ['175', 'billion'], N: 175e9, D: 3.7e12, d: ['3.7', 'trillion'], flops: 3.85e24 },
];
let maxRowIndex = 0; // the row where the rule 6·N·D is furthest from the paper
/** The table's sizes written with their scale word ("400 million", ro "400 de milioane"): built again when the language changes. */
function hoffmannWords() {
  const v = {};
  HOFFMANN.forEach((row, i) => {
    v[`ch12-h${i}-n`] = bigNumber(row.n[0], row.n[1]);
    v[`ch12-h${i}-d`] = bigNumber(row.d[0], row.d[1]);
  });
  v['ch12-h-maxrow'] = bigNumber(HOFFMANN[maxRowIndex].n[0], HOFFMANN[maxRowIndex].n[1]);
  return v;
}
/** Chinchilla: 70 billion parameters, 1.4 trillion tokens (the paper's abstract and Table A1). */
const CHINCHILLA = { N: 70e9, D: 1.4e12 };
/** The smallest model of the Chinchilla study: about 44 million parameters (Hoffmann et al., Table A9). */
const CHINCHILLA_SMALLEST_N = 44e6;
/** LLaMA, Table 2: the smallest model, 6.7 billion parameters, 1.0 trillion tokens. */
const LLAMA_SMALLEST = { N: 6.7e9, D: 1.0e12 };
/** The loss scale named in the prose as the one that already saves most gradients (the other two come from the counts). */
const K_SMALL = 10;
const K_OVER = 20; // used by the page check only

// ------------------------------------------------------------------------------------------ values

/** The facts of the three formats, from their bit counts. */
function formatValues() {
  const v = {};
  const power = (x) => `${fmt(x, 4)} (${pow2(Math.round(Math.log2(x)))})`;
  for (const id of FORMAT_IDS) {
    const f = FORMATS[id], fa = facts(id);
    v[`ch12-${id}-split`] = `${f.sign} + ${f.exp} + ${f.mant}`;
    v[`ch12-${id}-bias`] = String(f.bias);
    v[`ch12-${id}-max`] = fmt(fa.max, id === 'fp16' ? 6 : 4); // 65 504 needs all five digits
    v[`ch12-${id}-minnormal`] = power(fa.minNormal);
    v[`ch12-${id}-minsub`] = power(fa.minSubnormal);
    v[`ch12-${id}-eps`] = power(fa.epsilon);
    v[`ch12-${id}-relerr`] = pct(fa.epsilon / 2);
    // the same numbers without the power of 2, for the text (the fold-out has both)
    v[`ch12-${id}-minnormal-s`] = fmt(fa.minNormal, 4);
    v[`ch12-${id}-minsub-s`] = fmt(fa.minSubnormal, 4);
    v[`ch12-${id}-eps-s`] = fmt(fa.epsilon, 4);
  }
  const f16 = facts('fp16');
  v['ch12-fp16-overflow'] = fmt(f16.overflowAt, 6);
  v['ch12-fp16-flush'] = power(f16.flushBelow);
  v['ch12-fp16-flush-s'] = fmt(f16.flushBelow, 4);
  v['ch12-ex-1000-fp16-err'] = fmt(Math.abs(rounding(1000.4, 'fp16').error), 2);
  v['ch12-ex-1000-bf16-err'] = fmt(Math.abs(rounding(1000.4, 'bf16').error), 2);
  v['ch12-ex-65504-bf16'] = fmt(rounding(65504, 'bf16').r);
  // the worked example: 1/3 in fp16, taken apart
  const r = rounding(1 / 3, 'fp16');
  const e = parseInt(r.bits.exp, 2), m = parseInt(r.bits.mant, 2);
  const frac = 1 + m / 2 ** FORMATS.fp16.mant;
  v['ch12-w-third'] = fmt(r.r, 12);
  v['ch12-w-sign'] = r.bits.sign;
  v['ch12-w-exp'] = r.bits.exp;
  v['ch12-w-e'] = String(e);
  v['ch12-w-pow'] = String(e - FORMATS.fp16.bias).replace('-', '−');
  v['ch12-w-mant'] = r.bits.mant;
  v['ch12-w-m'] = String(m);
  v['ch12-w-frac'] = fmt(frac, 12);
  v['ch12-w-product'] = fmt(frac * 2 ** (e - FORMATS.fp16.bias), 12);
  v['ch12-w-third-bf16'] = fmt(rounding(1 / 3, 'bf16').r, 9);
  return v;
}

/** The rule 6·N·D against the paper's own counts, and the arithmetic of the scaling-law section. */
function computeValues() {
  const v = {};
  let maxDiff = 0;
  let tppMin = Infinity, tppMax = 0;
  HOFFMANN.forEach((row, i) => {
    const rule = 6 * row.N * row.D;
    const diff = Math.abs(rule / row.flops - 1);
    if (diff > maxDiff) { maxDiff = diff; maxRowIndex = i; }
    tppMin = Math.min(tppMin, row.D / row.N); tppMax = Math.max(tppMax, row.D / row.N);
    v[`ch12-h${i}-paper`] = fmt(row.flops, 3);
    v[`ch12-h${i}-rule`] = fmt(rule, 3);
    v[`ch12-h${i}-tpp`] = fmt(row.D / row.N, 3);
  });
  v['ch12-h-maxdiff'] = pct(maxDiff);
  v['ch12-h-tpp-min'] = fmt(tppMin, 3);
  v['ch12-h-tpp-max'] = fmt(tppMax, 3);
  v['ch12-chin-flops'] = fmt(6 * CHINCHILLA.N * CHINCHILLA.D, 3);
  v['ch12-llama-tpp'] = fmt(LLAMA_SMALLEST.D / LLAMA_SMALLEST.N, 3);
  Object.assign(v, hoffmannWords());
  return { values: v, maxDiff };
}

/** The made-up text of the live run, rebuilt here, to count its repeats. Same call as the worker's "sentences" source. */
export function corpusStats(seed = LIVE.seed) {
  const text = generateCorpus({ sentences: 8000, seed: 2026 + seed - 1 });
  const chars = Array.from(text);
  const cut = Math.floor(chars.length * 0.9); // Trainer keeps the first 90 % of the characters for training
  const trainText = chars.slice(0, cut).join('');
  const heldText = chars.slice(cut).join('');
  const all = text.split('\n').filter(Boolean);
  const trainLines = trainText.split('\n');
  if (!trainText.endsWith('\n')) trainLines.pop(); // the last training line may be cut off by the split
  const heldLines = heldText.split('\n').filter(Boolean);
  if (cut > 0 && chars[cut - 1] !== '\n') heldLines.shift(); // the first held-out line starts before the cut
  const trainSet = new Set(trainLines);
  const seen = heldLines.filter((l) => trainSet.has(l)).length;
  return { sentences: all.length, distinct: new Set(all).size, heldComplete: heldLines.length, heldSeen: seen, characters: chars.length, trainChars: cut, heldChars: chars.length - cut };
}

function liveValues(ready) {
  const a = arithmetic(ready);
  const c = corpusStats();
  return {
    'ch12-batch': a.batch, 'ch12-ctx': a.ctx, 'ch12-tps': int(a.tokensPerStep), 'ch12-train-chars': int(a.trainTokens), 'ch12-val-chars': int(a.valTokens),
    'ch12-spp': a.stepsPerPass.toFixed(1), 'ch12-steps': int(a.steps), 'ch12-total-tokens': int(a.totalTokens), 'ch12-passes': f2(a.passes),
    'ch12-params': int(a.params), 'ch12-vocab': a.vocab, 'ch12-dmodel': a.dModel, 'ch12-layers': a.nLayers,
    'ch12-lnv': f2(Math.log(a.vocab)),
    'ch12-lr': String(a.lr), 'ch12-lr-min': String(a.minLr), 'ch12-warmup': a.warmup,
    'ch12-clip': String(TRAINER_DEFAULTS.clip), 'ch12-wd': String(TRAINER_DEFAULTS.weightDecay), 'ch12-eval-every': LIVE.evalEvery,
    'ch12-n-sentences': int(c.sentences), 'ch12-distinct': int(c.distinct), 'ch12-held-sentences': int(c.heldComplete),
    'ch12-held-seen': int(c.heldSeen), 'ch12-held-seen-pct': pct(c.heldSeen / c.heldComplete),
    'ch12-flops': fmt(6 * a.params * a.totalTokens, 3), 'ch12-tpp': fmt(a.totalTokens / a.params, 3),
    'ch12-chin-small-ratio': int(Math.round(CHINCHILLA_SMALLEST_N / a.params / 100) * 100), 'ch12-temp': String(LIVE.temperature),
  };
}

function overfitValues() {
  const [k1, k2, k3] = OF_CHOICES.sentences;
  const d1 = describeOverfit(k1);
  return {
    'ch12-of-k-1': k1, 'ch12-of-k-2': k2, 'ch12-of-k-3': k3, 'ch12-of-v-1': heldOutCount(k1),
    'ch12-of-chars-1': int(d1.trainChars), 'ch12-of-passes-1': int(d1.passes), 'ch12-of-cps': int(d1.charsPerStep), 'ch12-of-steps': int(OF.steps),
    'ch12-of-params': int(modelInfo().params), 'ch12-of-temp': String(OF.sampleTemperature),
    'ch12-of-seed-first': OF_CHOICES.seeds[0], 'ch12-of-seed-last': OF_CHOICES.seeds[OF_CHOICES.seeds.length - 1],
  };
}

function gradientValues(N) {
  const sm = lossScaleStats(N, K_SMALL);
  const s0 = lossScaleStats(N, 0);
  let kClean = null, kOver = null;
  for (let k = 0; k <= 24; k++) {
    const s = lossScaleStats(N, k);
    if (kClean === null && s.fp16.lost === 0) kClean = k;
    if (kOver === null && s.fp16.over > 0) kOver = k;
  }
  const maxG = Math.abs(N.largest.value), minG = Math.abs(N.smallest.value);
  const v = {
    'ch12-gd-targets': N.targets, 'ch12-gd-total': int(N.total), 'ch12-gd-zeros': int(N.zeros), 'ch12-gd-nonzero': int(N.nonzero),
    'ch12-gd-max': fmt(maxG, 3), 'ch12-gd-min': fmt(minG, 3),
    'ch12-gd-lost0': int(s0.fp16.lost), 'ch12-gd-lost0-pct': pct(s0.fp16.lost / s0.n),
    'ch12-gd-s-small': int(2 ** K_SMALL), 'ch12-gd-lost-small': int(sm.fp16.lost),
    'ch12-gd-s-clean': kClean === null ? '—' : int(2 ** kClean), 'ch12-gd-s-over': kOver === null ? '—' : int(2 ** kOver),
    'ch12-gd-max-clean': kClean === null ? '—' : fmtGroup(maxG * 2 ** kClean, 4), 'ch12-gd-min-clean': kClean === null ? '—' : fmt(minG * 2 ** kClean, 3),
    'ch12-gd-k-clean': kClean === null ? '—' : String(kClean), 'ch12-gd-k-over': kOver === null ? '—' : String(kOver),
    'ch12-gd-max-over': kOver === null ? '—' : fmtGroup(maxG * 2 ** kOver, 4),
  };
  return { values: v, kClean, kOver };
}

const fill = () => fillValues(article(), values, { digits: 2 });
let filled = false; // the prose is filled once the worker and the model are ready; a switch before that is handled when it is
onLangChange(() => { Object.assign(values, hoffmannWords()); if (filled) fill(); });

// ------------------------------------------------------------------------------------------ start up

Object.assign(values, formatValues(), computeValues().values);

let numbers = null;
const modelDone = getDemoModel().then(({ model, tokenizer }) => {
  numbers = demoNumbers(model, tokenizer);
  Object.assign(values, gradientValues(numbers).values);
  handles.precision.attach(numbers);
  handles.lossScale.attach(numbers);
}).catch((err) => {
  console.error('ch12: the demo model could not be loaded', err);
  handles.lossScale.fail();
});

const ready = Promise.allSettled([handles.live.initial, modelDone]).then(() => {
  if (handles.live.state.ready) Object.assign(values, liveValues(handles.live.state.ready));
  Object.assign(values, overfitValues(), hoffmannWords()); // the page may have been switched to Romanian while the worker and the model were loading
  fill();
  filled = true;
  for (const host of Object.values(hosts)) host.dataset.ready = 'true';
  document.documentElement.dataset.ch12Ready = 'true';
});

window.__ch12 = { handles, values, ready, corpusStats };

// ------------------------------------------------------------------------------------------ the page check

window.__check = {
  async run() {
    await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const live = handles.live, of = handles.overfit;

    // 0. the live run and the overfitting run train at the same time (two workers)
    ok(live.state.phase === 'idle' && live.state.ready, `the live run did not get ready (${live.state.phase}, ${live.state.error})`);
    if (live.state.ready) {
      const a = arithmetic(live.state.ready);
      ok(a.tokensPerStep === LIVE.custom.batch * LIVE.custom.contextLength, 'tokens per step is batch times context');
      ok(Math.abs(a.stepsPerPass * a.tokensPerStep - a.trainTokens) < 1e-6, 'steps per pass times tokens per step is the number of training tokens');
      ok(Math.abs(a.passes - a.steps / a.stepsPerPass) < 1e-9, 'passes is steps over steps per pass');
      const c = corpusStats();
      ok(c.trainChars === a.trainTokens && c.heldChars === a.valTokens, `the rebuilt text (${c.trainChars} + ${c.heldChars}) is not the worker's (${a.trainTokens} + ${a.valTokens})`);
      ok(c.distinct < c.sentences && c.heldSeen <= c.heldComplete, 'the repeat counts are sane');
      ok(live.state.ready.vocabSize === live.state.ready.chars.length, 'the worker reports its alphabet');
    }
    of.set({ sentences: OF_CHOICES.sentences[0], seed: 1 });
    of.start();
    live.start();
    await live.until((s) => s.step >= 100 || s.phase === 'done', 100000).catch((e) => { ok(false, e.message); });
    live.pause();
    await live.until((s) => s.phase === 'paused' || s.phase === 'done', 20000).catch((e) => { ok(false, e.message); });
    {
      const st = live.state;
      const tp = st.trainPoints, vp = st.valPoints;
      ok(tp.length >= 5 && vp.length >= 3, `the live run drew ${tp.length} training and ${vp.length} validation points`);
      if (tp.length >= 5 && vp.length >= 2) {
        const head = vp[0][1], tailV = vp[vp.length - 1][1];
        const tailT = tp.slice(-3).reduce((s, p) => s + p[1], 0) / 3;
        ok(Math.abs(head - Math.log(st.ready.vocabSize)) < 0.5, `the first held-out loss ${head.toFixed(2)} is near ln(vocabulary) ${Math.log(st.ready.vocabSize).toFixed(2)}`);
        ok(tailV < head - 1, `the held-out loss falls (from ${head.toFixed(2)} to ${tailV.toFixed(2)})`);
        ok(tailT < tp[0][1] - 1, `the training loss falls (from ${tp[0][1].toFixed(2)} to ${tailT.toFixed(2)})`);
        ok(tp.every((p) => Number.isFinite(p[1])), 'every training loss is finite');
      }
      ok(st.samples.length >= 2 && st.samples[0].step > 0, 'a sample was written during the run');
      ok(live.state.mode === 'worker', `the live run used ${live.state.mode}, expected a worker`);
    }
    live.reset();
    await live.until((s) => s.phase === 'idle' && s.step === 0, 20000).catch((e) => { ok(false, e.message); });
    ok(live.state.trainPoints.length === 0 && live.state.samples.length === 1, 'reset clears the run');

    // 1. overfitting: the training loss falls while the held-out loss rises (measured on the run above), and the control does not
    try {
      const r = await of.finished(120000);
      const a = r.analysis;
      ok(a.finalTrain < a.firstTrain / 5, `overfit run: training loss falls (${a.firstTrain.toFixed(2)} to ${a.finalTrain.toFixed(2)})`);
      ok(a.rise > 0.3, `overfit run: the held-out loss rises after its lowest point by ${a.rise.toFixed(2)} (lowest ${a.minVal.toFixed(2)} at step ${a.minStep}, last three average ${a.lastVal.toFixed(2)})`);
      ok(a.minStep < OF.steps / 2, `overfit run: the held-out loss was lowest early (step ${a.minStep})`);
      ok(a.gap > 1, `overfit run: a clear gap between held-out and training loss (${a.gap.toFixed(2)})`);
      ok(r.sample && r.sample.classes.total > 0 && r.sample.classes.fromHeld === 0, 'overfit run: a sample was written, with no held-out sentence in it');
      ok(of.state.mode === 'worker', `the overfit run used ${of.state.mode}, expected a worker`);
      ok(of.state.info && of.state.info.params === modelInfo().params, 'the overfit run has the parameter count the prose uses');
    } catch (err) { ok(false, `the overfitting run failed: ${err.message}`); }
    of.set({ sentences: OF_CHOICES.sentences[2], seed: 1 });
    of.start();
    try {
      const r = await of.finished(120000);
      const a = r.analysis;
      ok(a.rise < 0.15, `control (${OF_CHOICES.sentences[2]} sentences): the held-out loss does not rise (${a.rise.toFixed(2)})`);
      ok(Math.abs(a.gap) < 0.3, `control: the two losses stay together (gap ${a.gap.toFixed(2)})`);
    } catch (err) { ok(false, `the control run failed: ${err.message}`); }
    ok(of.state.results.size === 2, `the table keeps both finished runs (${of.state.results.size})`);
    of.clear();
    of.set({ sentences: OF_CHOICES.sentences[0], seed: 1 });

    // 2. number formats: the widget's rounding is the engine's; the edge values are the known ones
    const known = [[65504, 65504], [65519, 65504], [65520, Infinity], [70000, Infinity], [1e-8, 0], [2 ** -25, 0], [2 ** -24, 2 ** -24], [-65520, -Infinity]];
    for (const [x, want] of known) ok(Object.is(roundToFp16(x), want), `fp16(${x}) = ${roundToFp16(x)}, expected ${want}`);
    ok(roundToBf16(65504) === 65536, `bf16(65504) = ${roundToBf16(65504)}`);
    ok(roundToFp16(1 / 3) === 0.333251953125 && roundToBf16(1 / 3) === 0.333984375, 'fp16 and bf16 of 1/3');
    const probes = [0, 0.1, -0.1, 1 / 3, 1000.4, 65504, 65520, 1e5, 1e-5, 3e-8, 1e-8, 5e-41, 1e-45, 3.3e38, 3.5e38, 123456.789];
    for (const x of probes) {
      ok(Object.is(rounding(x, 'fp16').r, roundToFp16(x)) && Object.is(rounding(x, 'bf16').r, roundToBf16(x)) && Object.is(rounding(x, 'fp32').r, Math.fround(x)), `the rounding of ${x} is the engine's`);
      if (typeof Math.f16round === 'function') ok(Object.is(roundToFp16(x), Math.f16round(x)), `the engine's fp16 of ${x} matches Math.f16round`);
      for (const id of FORMAT_IDS) {
        const r = rounding(x, id);
        const back = valueOfBits(bitsOf(r.r, id), id);
        ok(Object.is(back, r.r), `the bits of ${r.r} in ${id} read back as ${back}`);
      }
    }
    for (const id of ['fp16', 'bf16', 'fp32']) {
      const f = facts(id), round = FORMATS[id].round;
      ok(round(f.max) === f.max && !Number.isFinite(round(f.overflowAt)), `${id}: the largest number is kept and the overflow point rounds to infinity`);
      ok(round(f.minSubnormal) === f.minSubnormal && round(f.flushBelow) === 0 && round(f.flushBelow * 1.0000001) === f.minSubnormal, `${id}: the smallest subnormal is kept, half of it rounds to 0, a hair above rounds up`);
      ok(round(1 + f.epsilon) === 1 + f.epsilon && round(1 + f.epsilon / 4) === 1, `${id}: the gap at 1 is ${f.epsilon}`);
    }
    ok(facts('fp16').max === 65504 && facts('fp16').overflowAt === 65520 && facts('bf16').bits === 16 && facts('fp32').bits === 32, 'the format facts');
    ok(facts('fp16').flushBelow === 2 ** -25 && facts('fp16').minSubnormal === 2 ** -24 && facts('fp16').minNormal === 2 ** -14, 'the fp16 range is 2^-24 to 65504, normal from 2^-14');
    // the widget as a reader uses it: type, press a chip, press the demo buttons
    const pr = handles.precision;
    const cardOf = (id) => pr.cards().find((c) => c.classList.contains(`ch12-fmt-${id}`));
    const typeNumber = (text) => { const i = pr.input(); i.value = text; i.dispatchEvent(new Event('input', { bubbles: true })); };
    typeNumber('65520');
    ok(cardOf('fp16')?.dataset.kind === 'overflow' && cardOf('fp16').textContent.includes('∞'), 'typing 65520 shows an overflow to ∞ in fp16');
    ok(cardOf('bf16')?.dataset.kind === 'rounded' && cardOf('fp32')?.dataset.kind === 'exact', '65520 is fine in bf16 and exact in fp32');
    typeNumber('1e-8');
    ok(cardOf('fp16')?.dataset.kind === 'underflow' && cardOf('bf16')?.dataset.kind === 'rounded', 'typing 1e-8 shows an underflow to 0 in fp16 and a rounding in bf16');
    typeNumber('0.1');
    ok(cardOf('fp16').textContent.includes('0.0999755859375') && cardOf('bf16').textContent.includes('0.10009765625'), '0.1 rounds to the known fp16 and bf16 numbers');
    ok(cardOf('fp16').querySelectorAll('.ch12-bit').length === 16 && cardOf('bf16').querySelectorAll('.ch12-bit').length === 16 && cardOf('fp32').querySelectorAll('.ch12-bit').length === 32, 'the cards show 16, 16 and 32 bits');
    typeNumber('abc');
    ok(pr.state.error && document.querySelector('.ch12-input-error')?.textContent.length > 0, 'a bad number shows a message');
    typeNumber('1/3');
    ok(Math.abs(pr.state.value - 1 / 3) < 1e-15 && !pr.state.error, 'a fraction can be typed');
    const before = pr.state.text;
    pr.next('w');
    ok(pr.state.source && pr.state.text !== before, 'the demo weight button picks a number');
    const wCard = cardOf('fp16');
    ok(wCard?.dataset.kind === 'exact', `a demo weight is exactly an fp16 number (it came from a 16-bit file), got ${wCard?.dataset.kind}`);
    pr.next('g');
    ok(pr.state.source && /\[\d+\]/.test(pr.state.source), 'the demo gradient button picks a number');
    pr.set('0.1');

    // 3. loss scaling on the demo model's gradients: the counts are the engine's own rounding, and fall and rise as the prose says
    if (numbers) {
      const ls = handles.lossScale;
      for (const k of [0, K_SMALL, 16, K_OVER, 24]) {
        const s = lossScaleStats(numbers, k);
        let lost = 0, over = 0;
        for (const m of numbers.mags) { const r = roundToFp16(m * 2 ** k); if (r === 0) lost++; else if (!Number.isFinite(r)) over++; }
        ok(s.fp16.lost === lost && s.fp16.over === over, `loss scale 2^${k}: counted ${s.fp16.lost} lost and ${s.fp16.over} overflowed, the engine rounds ${lost} and ${over}`);
      }
      const s0 = lossScaleStats(numbers, 0), s10 = lossScaleStats(numbers, K_SMALL), s24 = lossScaleStats(numbers, 24);
      ok(s0.fp16.lost > 0 && s10.fp16.lost < s0.fp16.lost && s0.fp16.over === 0, 'scaling first saves gradients');
      ok(s24.fp16.over > 0 && s0.bf16.lost === 0 && s24.bf16.over === 0, 'a big scale overflows fp16 and does nothing to bf16');
      ls.setScale(0);
      const lostAt0 = Number(document.querySelector('.ch12-ls-stats')?.dataset.lost);
      ls.setScale(16);
      const lostAt16 = Number(document.querySelector('.ch12-ls-stats')?.dataset.lost);
      ok(lostAt0 === s0.fp16.lost && lostAt16 === 0, `the widget reports ${lostAt0} lost at 2^0 and ${lostAt16} at 2^16`);
      ls.setScale(0);
      // the numbers the prose quotes are the ones computed here
      let kClean = null, kOver = null;
      for (let k = 0; k <= 24; k++) {
        const s = lossScaleStats(numbers, k);
        if (kClean === null && s.fp16.lost === 0) kClean = k;
        if (kOver === null && s.fp16.over > 0) kOver = k;
      }
      const span = (key) => document.querySelector(`span[data-value="${key}"]`)?.textContent;
      ok(kClean !== null && kOver !== null && kClean < kOver, `a loss scale exists that loses nothing (2^${kClean}) below the one that overflows (2^${kOver})`);
      ok(span('ch12-gd-k-clean') === String(kClean) && span('ch12-gd-k-over') === String(kOver), 'the prose names the right scales');
      ok(span('ch12-gd-s-clean') === int(2 ** kClean) && span('ch12-gd-s-over') === int(2 ** kOver), 'the prose names the right scale values');
      ok(numbers.zeros === numbers.zerosInEmbedding && numbers.zeros > 0, `every exactly-zero gradient is in the embedding table (${numbers.zerosInEmbedding} of ${numbers.zeros})`);
      ok(span('ch12-gd-lost0') === int(lossScaleStats(numbers, 0).fp16.lost), 'the prose count of lost gradients is the counted one');
    } else ok(false, 'the demo model gradients were not computed');

    // 4. the prose
    const span2 = (key) => document.querySelector(`span[data-value="${key}"]`)?.textContent;
    ok(Number(span2('ch12-h-tpp-min')) <= 20.5 && Number(span2('ch12-h-tpp-max')) >= 22 && span2('ch12-temp') === String(LIVE.temperature) && span2('ch12-of-temp') === String(OF.sampleTemperature), 'the prose quotes the tokens-per-parameter range and the temperatures');
    ok(span2('ch12-fp16-max') === '65 504' && span2('ch12-fp16-overflow') === '65 520', `the prose quotes fp16's largest number (${span2('ch12-fp16-max')}) and overflow point (${span2('ch12-fp16-overflow')})`);
    ok(span2('ch12-ex-65504-bf16') === '65 536' && span2('ch12-w-third') === '0.333251953125' && span2('ch12-w-product') === span2('ch12-w-third'), 'the worked rounding examples agree with the engine');
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${[...new Set(missing)].join(', ')}`);
    const unfilled = Array.from(document.querySelectorAll('span[data-value]')).filter((n) => !n.textContent.trim()).map((n) => n.dataset.value);
    ok(unfilled.length === 0, `prose values empty: ${[...new Set(unfilled)].join(', ')}`);
    await sleep(0);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : 'live loss falls, overfitting shows (train falls, held-out rises; control stays together), 16-bit rounding equals the engine and the edge values, arithmetic matches' };
  },
};
