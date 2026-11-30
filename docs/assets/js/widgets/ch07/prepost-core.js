// Chapter 7, pre-norm against post-norm: one tiny training run. DOM-free, so the worker, the page (when workers are
// not available) and Node tests all use the same code.
//
// Both runs of a comparison use the same seed, so they start from the same weights (the norm placement draws no
// random numbers) and read the same batches of the same text. Only where the norm sits differs:
//   pre  : x + Sublayer(Norm(x))     (modern models)
//   post : Norm(x + Sublayer(x))     (the 2017 transformer)

import { GPT, ARCH, CharTokenizer } from '../../engine/index.js';
import { Trainer } from '../../worker/trainer.js';
import { generateCorpus } from '../../model/corpus.js';

/** The fixed part of the setup: text, width, context, batch and number of steps. */
export const SETUP = Object.freeze({
  sentences: 400, corpusSeed: 11, dModel: 32, nHeads: 4, contextLength: 24, batch: 8, steps: 80,
  arch: 'modern', // RMSNorm, RoPE, SwiGLU, GQA: the demo model's family; only normPlacement changes
});

/** The settings the reader can choose between. Every combination was measured (see the report), none is special. */
export const CHOICES = Object.freeze({
  layers: [2, 6],
  lr: [0.003, 0.02, 0.04],
  warmup: [1, 30], // 1 step = no warm-up
  seeds: [1, 2, 3, 4, 5],
});

/** A run whose held-out loss is within this of the letter-frequency loss counts as "stuck there". */
export const STUCK_MARGIN = 0.15;
/** Held-out losses closer than this count as "close together". */
export const CLOSE = 0.1;

let cached = null;

/** The training text, its character tokenizer and the entropy of its letter frequencies (nats per character). */
export function trainingText() {
  if (cached) return cached;
  const text = generateCorpus({ sentences: SETUP.sentences, seed: SETUP.corpusSeed, languages: ['en'] });
  const tokenizer = CharTokenizer.fromText(text);
  const counts = new Map();
  for (const ch of text) counts.set(ch, (counts.get(ch) || 0) + 1);
  const n = Array.from(text).length;
  let entropy = 0;
  for (const c of counts.values()) entropy -= (c / n) * Math.log(c / n);
  cached = { text, tokenizer, unigramEntropy: entropy, characters: n, vocabSize: tokenizer.vocabSize };
  return cached;
}

/**
 * Build one run. opts: { placement: 'pre' | 'post', layers, lr, warmup, seed }.
 * Returns { step() -> loss of that batch, validation() -> mean loss on held-out text, model, steps }.
 */
export function makeRun({ placement, layers, lr, warmup, seed }) {
  const { text, tokenizer } = trainingText();
  const S = SETUP;
  const model = new GPT({
    ...ARCH[S.arch], normPlacement: placement, vocabSize: tokenizer.vocabSize,
    contextLength: S.contextLength, dModel: S.dModel, nLayers: layers, nHeads: S.nHeads, seed,
  });
  const trainer = new Trainer({
    text, tokenizer, model, arch: S.arch, dModel: S.dModel, nLayers: layers, nHeads: S.nHeads,
    contextLength: S.contextLength, batch: S.batch, lr, minLr: lr / 10, warmupSteps: warmup, totalSteps: S.steps, seed,
  });
  return { model, steps: S.steps, step: () => trainer.step().loss, validation: () => trainer.evalVal() };
}

/** Mean of the last `k` numbers. */
export function tailMean(values, k = 10) {
  const part = values.slice(-k);
  return part.reduce((s, v) => s + v, 0) / (part.length || 1);
}
