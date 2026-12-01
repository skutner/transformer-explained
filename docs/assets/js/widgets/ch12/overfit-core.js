// Chapter 12, overfitting: one tiny training run on a handful of sentences. DOM-free, so the worker, the page (when
// workers are not available) and Node tests all use the same code.
//
// The text. Sentences come from the site's made-up English text (corpus.js), without repeats. The model trains on the
// first K of them. The next V sentences are never used for training: they are the held-out part, and the validation
// loss is measured on them. Because there are no repeats, a held-out sentence is a sentence the model has really
// never seen (the big text of the first widget is different: it repeats its sentences).
//
// The model is the demo model's family (RoPE, RMSNorm, SwiGLU, grouped-query attention), a bit wider than the
// playground's smallest preset, so that it has room to memorize.

import { noGrad, makeRng, makeBatches, GPT, ARCH } from '../../engine/index.js';
import { Trainer } from '../../worker/trainer.js';
import { generateCorpus } from '../../model/corpus.js';

export const SETUP = Object.freeze({
  arch: 'modern', dModel: 64, nLayers: 2, nHeads: 4, contextLength: 32, batch: 8,
  lr: 4e-3, minLr: 4e-4, warmupSteps: 20, steps: 500,
  textSeed: 5, pool: 3000, // the sentences are the distinct ones among `pool` generated with this seed
  every: 20, // steps between two measurements
  evalBatches: 4, // fixed batches for each measurement (training and held-out)
  samplePrompt: 'The ', sampleLength: 220, sampleTemperature: 0.8,
});

/** What the reader can choose. Every combination was measured in Node (see the report), none is special. */
export const CHOICES = Object.freeze({
  sentences: [12, 48, 300], // training sentences
  seeds: [1, 2, 3, 4, 5], // model seeds (the starting weights and the order of the batches)
});

let cachedInfo = null;
/** Parameters and vocabulary of the model (the same for every text size; the page check confirms it). */
export function modelInfo() {
  if (!cachedInfo) {
    const S = SETUP;
    const vocab = new Set(buildText(CHOICES.sentences[0]).text).size;
    const model = new GPT({ ...ARCH[S.arch], vocabSize: vocab, contextLength: S.contextLength, dModel: S.dModel, nLayers: S.nLayers, nHeads: S.nHeads, seed: 1 });
    cachedInfo = { params: model.paramCount(), vocab };
  }
  return cachedInfo;
}

/** Held-out sentences for K training sentences. */
export const heldOutCount = (K) => Math.max(24, K);

let cachedPool = null;
/** The distinct English sentences of the made-up text, in the order they first occur. */
export function sentencePool() {
  if (!cachedPool) {
    const lines = generateCorpus({ sentences: SETUP.pool, seed: SETUP.textSeed, languages: ['en'] }).split('\n').filter(Boolean);
    cachedPool = [...new Set(lines)];
  }
  return cachedPool;
}

/** The training sentences, the held-out sentences, and the one text the Trainer splits at the right place. */
export function buildText(K) {
  const pool = sentencePool();
  const V = heldOutCount(K);
  if (K + V > pool.length) throw new Error(`overfit: ${K} + ${V} sentences are more than the ${pool.length} distinct ones`);
  const train = pool.slice(0, K);
  const held = pool.slice(K, K + V);
  const trainText = train.join('\n') + '\n';
  const heldText = held.join('\n') + '\n';
  const text = trainText + heldText;
  // Trainer keeps the first floor(n * (1 - valFrac)) characters for training. Put the cut exactly after the last
  // training sentence: no held-out character is trained on, and no training character is held out.
  const valFrac = 1 - (trainText.length + 0.5) / text.length;
  return { train, held, text, trainChars: trainText.length, heldChars: heldText.length, valFrac };
}

/**
 * Build one run: { step(), evalTrain(), evalVal(), sample(), info }.
 * evalTrain and evalVal are the mean loss (nats per character) on fixed batches of the training and the held-out text.
 */
export function makeRun({ sentences, seed = 1 }) {
  const S = SETUP;
  const data = buildText(sentences);
  const trainer = new Trainer({
    text: data.text, arch: S.arch, dModel: S.dModel, nLayers: S.nLayers, nHeads: S.nHeads, contextLength: S.contextLength,
    batch: S.batch, lr: S.lr, minLr: S.minLr, warmupSteps: S.warmupSteps, totalSteps: S.steps, seed,
    valFrac: data.valFrac, valBatches: S.evalBatches,
  });
  const rng = makeRng(seed + 555);
  const trainSet = [];
  for (let i = 0; i < S.evalBatches; i++) trainSet.push(makeBatches(trainer.train, S.batch, S.contextLength, rng));
  const evalTrain = () => noGrad(() => trainSet.reduce((s, b) => s + trainer.model.loss(b.x, b.y, S.batch, S.contextLength).item(), 0) / trainSet.length);
  const charsPerStep = S.batch * S.contextLength;
  const info = {
    sentences, heldOut: data.held.length, trainChars: trainer.train.length, heldChars: trainer.val.length,
    params: trainer.model.paramCount(), vocab: trainer.tokenizer.vocabSize, charsPerStep,
    passes: (S.steps * charsPerStep) / trainer.train.length,
  };
  return {
    data, trainer, info,
    step: () => trainer.step(),
    evalTrain, evalVal: () => trainer.evalVal(),
    sample: () => trainer.sample(S.samplePrompt, S.sampleLength, { temperature: S.sampleTemperature }, 7),
  };
}

/** Sort the complete sentences of a sample: copied from the training text, from the held-out text, or neither. */
export function classifySample(text, data) {
  const lines = text.split('\n').slice(0, -1).filter((l) => l.length > 0); // the last line may be cut off
  const train = new Set(data.train), held = new Set(data.held);
  const out = { total: lines.length, fromTrain: 0, fromHeld: 0, other: 0, lines };
  for (const l of lines) { if (train.has(l)) out.fromTrain++; else if (held.has(l)) out.fromHeld++; else out.other++; }
  return out;
}

/**
 * The whole run as a generator, so that a worker (which posts what it yields) and a page without workers (which
 * advances it a few steps per timer tick) share the code. It yields
 *   { type: 'info', info }          once, before the first step
 *   { type: 'point', step, train, val }   at step 0 and after every `every` steps
 *   { type: 'step', step }          after every step
 *   { type: 'done', sample: { text, classes } }   once
 */
export function* runSteps(opts) {
  const run = makeRun(opts);
  const S = SETUP;
  yield { type: 'info', info: run.info };
  yield { type: 'point', step: 0, train: run.evalTrain(), val: run.evalVal() };
  for (let s = 1; s <= S.steps; s++) {
    const r = run.step();
    if (r.diverged) throw new Error('the run diverged');
    yield { type: 'step', step: s };
    if (s % S.every === 0) yield { type: 'point', step: s, train: run.evalTrain(), val: run.evalVal() };
  }
  const text = run.sample();
  yield { type: 'done', sample: { text, classes: classifySample(text, run.data) } };
}

/** Train to the end and return { points, info, sample }. onPoint({step, train, val}) is called for each measurement. */
export function runAll(opts, onPoint = () => {}) {
  const points = [];
  let info = null;
  let sample = null;
  for (const ev of runSteps(opts)) {
    if (ev.type === 'info') info = ev.info;
    else if (ev.type === 'point') { const p = { step: ev.step, train: ev.train, val: ev.val }; points.push(p); onPoint(p); }
    else if (ev.type === 'done') sample = ev.sample;
  }
  return { points, info, sample };
}

const mean = (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1);

/** The numbers the verdict is made of. `points` is a list of {step, train, val}. */
export function analyze(points) {
  const val = points.map((p) => p.val);
  let minVal = Infinity, minStep = 0;
  for (const p of points) if (p.val < minVal) { minVal = p.val; minStep = p.step; }
  const last = points[points.length - 1];
  const lastVal = mean(val.slice(-3)); // the mean of the last three measurements smooths out the jitter of one
  return {
    minVal, minStep, finalVal: last.val, finalTrain: last.train, firstTrain: points[0].train,
    rise: lastVal - minVal, gap: last.val - last.train, lastVal,
  };
}

/** A run has overfitted when the held-out loss rose clearly after its lowest point while the training loss kept falling. */
export const RISE_MIN = 0.15;
export const GAP_MIN = 0.3;
export const CLOSE_GAP = 0.1;

export function verdict(a) {
  if (a.rise >= RISE_MIN && a.finalTrain < a.firstTrain) return 'rises';
  if (a.gap >= GAP_MIN) return 'gap';
  if (a.gap < CLOSE_GAP) return 'together';
  return 'between';
}
