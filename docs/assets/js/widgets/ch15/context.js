// Everything chapter 15's widgets and prose numbers need, computed from the demo model and the engine.
// The model and the models derived from it are built at once (fast); the measurements follow in small pieces after
// first paint, with a pause between them, so a phone never freezes.

import { getDemoModel } from '../../model/demo.js';
import { generateCorpus } from '../../model/corpus.js';
import { makeRng, splitTrainVal } from '../../engine/index.js';
import { nextToken } from '../../model/inspect.js';
import { makeTicker } from '../../model/yield.js';
import { fmtInt } from '../../ui/util.js';
import { DEFAULTS } from '../../worker/trainer.js';
import * as S from './spec-core.js';
import * as Q from './quant-core.js';
import { t } from '../../ui/i18n.js';
import S18 from '../../i18n/ch15.js';

/** The running example, and the other prompts the widgets offer. */
export const PROMPTS = [
  { id: 'cat', text: 'The cat sat on the' },
  { id: 'dog', text: 'The dog ate the' },
  { id: 'ro', text: 'Pisica stă pe' },
];
export const RUNNING = PROMPTS[0].text;

/** Defaults the prose measurements use: the widget starts with the same settings. */
export const DEFAULT_K = 4;
export const DEFAULT_DRAFT = 'bigram';
export const MEASURE_ROUNDS = 100;
export const MEASURE_SEED = 1;
export const TRIALS = 20000;
export const LOSS_WINDOWS = 64;
export const SAMPLE_SEEDS = 24;
export const SAMPLE_TOKENS = 20;
export const SAMPLE_PROMPT = 'The cat';

/** A piece of a token for display: the space becomes ␣ and a line break ↵ (the site convention, DEVELOPMENT.md section 8). */
export function pieceLabel(piece) {
  const s = String(piece).replace(/\n/g, '↵');
  return s.startsWith(' ') ? `␣${s.slice(1)}` : s;
}

const idle = () => new Promise((r) => (window.requestIdleCallback ? window.requestIdleCallback(() => r(), { timeout: 200 }) : setTimeout(r, 20)));
const fx = (v, d = 2) => v.toFixed(d).replace('-', '−');
const int = fmtInt;

/** Format a p-value the way the page shows it. */
export function formatP(p) {
  if (!(p >= 0)) return '–';
  if (p < 1e-4) return '< 0.0001';
  return p >= 0.1 ? p.toFixed(2) : p.toFixed(4);
}

export async function buildContext() {
  const { model, tokenizer: tok, manifest } = await getDemoModel();
  const V = model.config.vocabSize;
  const text = generateCorpus(manifest.meta.settings.corpus);
  const ids = tok.encode(text);
  // The draft learns from the same part of the text as the demo model did (the first nine tenths); the last tenth is held out.
  const { train } = splitTrainVal(ids, 0.9);
  const counts = S.buildCounts(train, V);
  const target = S.makeTarget(model);
  const drafts = Object.fromEntries(S.DRAFTS.map((name, order) => [name, S.makeDraft(counts, order)]));
  const models = Q.buildModels(model);
  const windows = Q.heldOutWindows(ids, model.config.contextLength, LOSS_WINDOWS);
  const promptIds = Object.fromEntries(PROMPTS.map((p) => [p.id, Array.from(tok.encode(p.text))]));
  return { model, tok, manifest, V, text, ids, counts, target, drafts, models, windows, promptIds, values: {}, measured: {} };
}

/** Run the measurements the prose quotes, in pieces. Fills ctx.measured and ctx.values; resolves when done. */
export async function measure(ctx) {
  const { model, tok, V, models, windows, drafts, target } = ctx;
  const m = ctx.measured;
  const v = ctx.values;
  const label = (id) => pieceLabel(tok.vocab[id]);
  const cfg = model.config;
  // Every pause is a `tick`: it only really yields after ~8 ms of work, so the page gets taps and frames in between but the
  // measurement is not slowed by waiting for idle time.
  const tick = makeTicker(8);
  const idle = tick;

  // ---- sizes (no model runs) ----
  m.sizes = Object.fromEntries(Q.FORMATS.map((f) => [f.id, Q.modelSize(models[f.id], f.bits)]));
  await idle();

  // ---- held-out loss, same windows for all three ----
  m.loss = {};
  // (one window takes about 2 ms to 4 ms; the ticker gives the page back after every ~8 ms, so no chunk blocks for long.
  // The sum is added in the same order as Q.meanLoss, so the result is identical.)
  for (const f of Q.FORMATS) {
    let sum = 0;
    for (const w of windows) { sum += Q.windowLoss(models[f.id], w); await tick(); }
    m.loss[f.id] = sum / windows.length;
    await idle();
  }

  // ---- next-token probabilities after the running example ----
  m.next = Q.nextTokenAll(models, tok, RUNNING);
  m.tv = { int8: Q.totalVariation(m.next.fp32.probs, m.next.int8.probs), int4: Q.totalVariation(m.next.fp32.probs, m.next.int4.probs) };
  m.maxChange = { int8: Q.maxChange(m.next.fp32.probs, m.next.int8.probs), int4: Q.maxChange(m.next.fp32.probs, m.next.int4.probs) };
  await idle();

  // ---- the same seed, many seeds ----
  const samplePrompt = Array.from(tok.encode(SAMPLE_PROMPT));
  m.same = { int8: 0, int4: 0 };
  m.seedsTried = 0;
  for (let seed = 1; seed <= SAMPLE_SEEDS; seed++) {
    const base = Q.generateIds(models.fp32, samplePrompt, SAMPLE_TOKENS, { mode: 'sample', seed });
    for (const f of ['int8', 'int4']) if (Q.firstDifference(base, Q.generateIds(models[f], samplePrompt, SAMPLE_TOKENS, { mode: 'sample', seed })) < 0) m.same[f]++;
    m.seedsTried++;
    await tick();
  }
  const greedyBase = Q.generateIds(models.fp32, samplePrompt, SAMPLE_TOKENS, { mode: 'greedy' });
  m.greedySame = ['int8', 'int4'].map((f) => Q.firstDifference(greedyBase, Q.generateIds(models[f], samplePrompt, SAMPLE_TOKENS, { mode: 'greedy' })) < 0);
  await idle();

  // ---- a matrix, for the worked example ----
  m.example = {};
  for (const bits of [8, 4]) {
    const view = Q.matrixView(model, EXAMPLE_MATRIX, bits);
    const ch = Q.channelValues(view, EXAMPLE_CHANNEL);
    m.example[bits] = { view, ch, err: Q.roundingError(view) };
  }
  await idle();

  // ---- speculative decoding: one fixed-seed run of MEASURE_ROUNDS rounds for each draft ----
  m.spec = {};
  m.firstRejection = 0; // the round (counted from 1) of the widget's default run in which a guess is first rejected
  for (const name of S.DRAFTS) {
    const s = S.makeStream({ prompt: ctx.promptIds.cat, k: DEFAULT_K, draft: drafts[name], target, rng: makeRng(MEASURE_SEED), windowSize: cfg.contextLength });
    for (let i = 0; i < MEASURE_ROUNDS; i++) {
      const r = s.round();
      if (name === DEFAULT_DRAFT && !m.firstRejection && r.rejectedAt >= 0) m.firstRejection = i + 1;
      await tick();
    }
    m.spec[name] = S.summarize(s.stats(), DEFAULT_K);
  }

  // ---- the first token at the running example: p, q and the three kinds of trial ----
  const prompt = ctx.promptIds.cat;
  const p = target(prompt, [])[0];
  const q = drafts[DEFAULT_DRAFT](prompt);
  m.first = { p, q, beta: S.acceptanceMass(p, q), runs: {} };
  for (const mode of ['speculative', 'draft', 'wrong']) {
    const counts = S.firstTokenCounts({ p, q, trials: TRIALS, rng: makeRng(5), mode });
    m.first.runs[mode] = { counts, chi: S.chiSquare(counts, p) };
  }
  await idle();

  ctx.values = buildValues(ctx);
  return ctx;
}

export const EXAMPLE_MATRIX = 'block0.attn.q.weight';
export const EXAMPLE_CHANNEL = 0;

/** Every number the prose quotes. The page marks the place with <span data-value="key">; ui/values.js fills it. */
export function buildValues(ctx) {
  const { model, tok, manifest, V } = ctx;
  const label = (id) => pieceLabel(tok.vocab[id]);
  const m = ctx.measured;
  const cfg = model.config;
  const k = DEFAULT_K;
  const out = {};

  // --- the model ---
  Object.assign(out, {
    'ch15-V': String(V), 'ch15-ctxlen': String(cfg.contextLength), 'ch15-params': int(model.paramCount()),
    'ch15-d': String(cfg.dModel), 'ch15-layers': String(cfg.nLayers),
    'ch15-file-bytes': int(manifest.params * 2),
    'ch15-run': RUNNING,
    'ch15-k': String(k),
  });

  // --- speculative decoding: the rule on one position of the running example ---
  const { p, q, beta } = m.first;
  const top = Array.from(p.keys()).sort((a, b) => p[b] - p[a]);
  const A = top[0]; // the target's favourite
  let B = -1; // the token the draft over-rates the most (largest q − p) among those the target gives at least 0.01
  for (let i = 0; i < V; i++) if (p[i] >= 0.01 && (B < 0 || q[i] - p[i] > q[B] - p[B])) B = i;
  const res = S.residual(p, q);
  const sumRes = Array.from(p, (pi, i) => Math.max(0, pi - q[i])).reduce((a, b) => a + b, 0);
  const fx3 = (z) => fx(z, 4); // the worked example shows four digits, so that small probabilities do not read 0.000
  Object.assign(out, {
    'ch15-A': label(A), 'ch15-A-p': fx3(p[A]), 'ch15-A-q': fx3(q[A]), 'ch15-A-chance': fx3(S.acceptChance(p[A], q[A])),
    'ch15-A-min': fx3(Math.min(p[A], q[A])), 'ch15-A-res': fx3(Math.max(0, p[A] - q[A])), 'ch15-A-res-n': fx3(res[A]),
    'ch15-B': label(B), 'ch15-B-p': fx3(p[B]), 'ch15-B-q': fx3(q[B]), 'ch15-B-chance': fx3(S.acceptChance(p[B], q[B])),
    'ch15-B-min': fx3(Math.min(p[B], q[B])), 'ch15-B-res': fx3(Math.max(0, p[B] - q[B])), 'ch15-B-res-n': fx3(res[B]),
    'ch15-beta': fx3(beta), 'ch15-reject': fx3(1 - beta), 'ch15-sumres': fx3(sumRes),
    'ch15-A-part2': fx3((1 - beta) * res[A]), 'ch15-A-out': fx3(Math.min(p[A], q[A]) + (1 - beta) * res[A]),
    'ch15-B-part2': fx3((1 - beta) * res[B]), 'ch15-B-out': fx3(Math.min(p[B], q[B]) + (1 - beta) * res[B]),
  });

  // --- how much faster: one fixed-seed run per draft ---
  for (const name of S.DRAFTS) {
    const r = m.spec[name];
    out[`ch15-sp-${name}-tpp`] = fx(r.tokensPerPass, 2);
    out[`ch15-sp-${name}-alpha`] = fx(r.alpha, 2);
    out[`ch15-sp-${name}-exact`] = fx(r.alphaExact, 2);
    out[`ch15-sp-${name}-formula`] = fx(r.formula, 2);
  }
  Object.assign(out, {
    'ch15-rounds': String(MEASURE_ROUNDS), 'ch15-seed': String(MEASURE_SEED),
    'ch15-sp-bigram-tokens': String(m.spec.bigram.tokens), 'ch15-sp-bigram-passes': String(m.spec.bigram.rounds),
    'ch15-sp-bigram-checked': String(m.spec.bigram.checked), 'ch15-sp-bigram-accepted': String(m.spec.bigram.accepted),
    'ch15-max-tpp': String(k + 1),
    'ch15-f-a50': fx(S.expectedTokensPerPass(0.5, k), 2), 'ch15-f-a90': fx(S.expectedTokensPerPass(0.9, k), 2),
    'ch15-f-a0': fx(S.expectedTokensPerPass(0, k), 0),
    'ch15-f-a50-k8': fx(S.expectedTokensPerPass(0.5, 8), 2), 'ch15-f-a90-k8': fx(S.expectedTokensPerPass(0.9, 8), 2),
    'ch15-f-ex-alpha': fx(m.spec.bigram.alpha, 4), 'ch15-f-ex-value': fx(m.spec.bigram.formula, 2),
    'ch15-f-ex-alpha-pow': fx(m.spec.bigram.alpha ** (k + 1), 4),
    'ch15-f-hat-k1': fx(S.expectedTokensPerPass(m.spec.bigram.alpha, 1), 2), 'ch15-f-hat-k4': fx(S.expectedTokensPerPass(m.spec.bigram.alpha, 4), 2), 'ch15-f-hat-k8': fx(S.expectedTokensPerPass(m.spec.bigram.alpha, 8), 2),
    'ch15-first-reject': String(m.firstRejection),
  });
  const first = m.first.runs;
  Object.assign(out, {
    'ch15-trials': int(TRIALS),
    'ch15-chi-spec': fx(first.speculative.chi.stat, 1), 'ch15-chi-df': String(first.speculative.chi.df), 'ch15-chi-p': formatP(first.speculative.chi.pValue),
    'ch15-chi-draft': int(first.draft.chi.stat), 'ch15-chi-wrong': int(first.wrong.chi.stat),
  });

  // --- quantization ---
  const sz = m.sizes;
  const dl = (f) => m.loss[f] - m.loss.fp32;
  Object.assign(out, {
    'ch15-bytes-fp32': int(sz.fp32.bytes), 'ch15-bytes-int8': int(sz.int8.bytes), 'ch15-bytes-int4': int(sz.int4.bytes),
    'ch15-bytes-int8-w': int(sz.int8.bytesWeights), 'ch15-bytes-int4-w': int(sz.int4.bytesWeights),
    'ch15-bytes-scales': int(sz.int8.bytesScales), 'ch15-n-scales': int(sz.int8.scales),
    'ch15-bytes-other': int(sz.int8.bytesOther), 'ch15-n-other': int(sz.int8.other),
    'ch15-n-weights': int(sz.int8.weights),
    'ch15-bytes-int4-engine': int(sz.int4.engineBytes),
    'ch15-shrink-int8': fx(sz.fp32.bytes / sz.int8.bytes, 1), 'ch15-shrink-int4': fx(sz.fp32.bytes / sz.int4.bytes, 1),
    'ch15-shrink-int4-w': fx((sz.fp32.weights * 4) / sz.int4.bytesWeights, 1),
    'ch15-loss-fp32': fx(m.loss.fp32, 5), 'ch15-loss-int8': fx(m.loss.int8, 5), 'ch15-loss-int4': fx(m.loss.int4, 5),
    'ch15-dloss-int8': fx(dl('int8'), 5), 'ch15-dloss-int4': fx(dl('int4'), 5),
    'ch15-dloss-int8-rel': fx((100 * dl('int8')) / m.loss.fp32, 3) + '%', 'ch15-dloss-int4-rel': fx((100 * dl('int4')) / m.loss.fp32, 2) + '%',
    'ch15-ppl-fp32': fx(Math.exp(m.loss.fp32), 3), 'ch15-ppl-int4': fx(Math.exp(m.loss.int4), 3),
    'ch15-windows': String(ctx.windows.length), 'ch15-window-tokens': String(cfg.contextLength),
    'ch15-heldout-tokens': int(ctx.windows.length * cfg.contextLength),
    'ch15-ref-val': fx(manifest.meta.valLoss, 4),
    // Chapter 9's number averages valBatches batches of `batch` random windows (worker/trainer.js)
    'ch15-ref-windows': String(DEFAULTS.valBatches * manifest.meta.settings.model.batch),
  });
  const nt = m.next;
  const topTok = nt.fp32.top[0];
  Object.assign(out, {
    'ch15-next-top': label(topTok.id),
    'ch15-next-p-fp32': fx(nt.fp32.probs[topTok.id], 4), 'ch15-next-p-int8': fx(nt.int8.probs[topTok.id], 4), 'ch15-next-p-int4': fx(nt.int4.probs[topTok.id], 4),
    'ch15-tv-int8': fx(m.tv.int8, 4), 'ch15-tv-int4': fx(m.tv.int4, 4),
    'ch15-maxchg-int8': fx(m.maxChange.int8, 4), 'ch15-maxchg-int4': fx(m.maxChange.int4, 4),
    'ch15-seeds': String(m.seedsTried), 'ch15-seed-tokens': String(SAMPLE_TOKENS),
    'ch15-same-int8': String(m.same.int8), 'ch15-same-int4': String(m.same.int4),
    'ch15-greedy-int8': t(S18, m.greedySame[0] ? 'ch15-v-same' : 'ch15-v-notsame'), 'ch15-greedy-int4': t(S18, m.greedySame[1] ? 'ch15-v-same' : 'ch15-v-notsame'),
  });
  // how many weights a channel has: a column of [in, out] has `in` weights, a row of the token table has `d`
  const lens = Q.matrices(model).map(({ tensor, axis }) => (axis === 0 ? tensor.shape[1] : tensor.shape[0]));
  Object.assign(out, { 'ch15-chan-min': String(Math.min(...lens)), 'ch15-chan-max': String(Math.max(...lens)) });
  // the worked example of the rounding
  const ex4 = m.example[4], ex8 = m.example[8];
  const view4 = ex4.view, ch = ex4.ch;
  const wi = [0, 1, 2].map((j) => ch.w[j]);
  Object.assign(out, {
    'ch15-ex-matrix': EXAMPLE_MATRIX.replace('.weight', ''), 'ch15-ex-channel': String(EXAMPLE_CHANNEL),
    'ch15-ex-rows': String(view4.shape[0]),
    'ch15-ex-max': fx(ch.maxAbs, 4), 'ch15-ex-s4': fx(ex4.ch.scale, 4), 'ch15-ex-s8': fx(ex8.ch.scale, 5),
  });
  wi.forEach((w, j) => {
    const q4 = ex4.ch.q[j], q8 = ex8.ch.q[j];
    out[`ch15-ex-w${j}`] = fx(w, 4);
    out[`ch15-ex-r4-${j}`] = fx(w / ex4.ch.scale, 2);
    out[`ch15-ex-q4-${j}`] = fx(q4, 0);
    out[`ch15-ex-d4-${j}`] = fx(q4 * ex4.ch.scale, 4);
    out[`ch15-ex-e4-${j}`] = fx(Math.abs(w - q4 * ex4.ch.scale), 4);
    out[`ch15-ex-r8-${j}`] = fx(w / ex8.ch.scale, 2);
    out[`ch15-ex-q8-${j}`] = fx(q8, 0);
    out[`ch15-ex-d8-${j}`] = fx(q8 * ex8.ch.scale, 4);
    out[`ch15-ex-e8-${j}`] = fx(Math.abs(w - q8 * ex8.ch.scale), 5);
  });
  Object.assign(out, {
    'ch15-ex-half4': fx(ex4.ch.scale / 2, 4), 'ch15-ex-half8': fx(ex8.ch.scale / 2, 5),
    'ch15-err-steps-4': fx(ex4.err.meanSteps, 2), 'ch15-err-steps-8': fx(ex8.err.meanSteps, 2),
    'ch15-ex-levels': String(2 * (2 ** 3 - 1) + 1), 'ch15-ex-levels8': String(2 * (2 ** 7 - 1) + 1),
    'ch15-ex-qmax4': String(2 ** 3 - 1), 'ch15-ex-qmax8': String(2 ** 7 - 1),
  });
  return out;
}
