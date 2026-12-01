// The logic of the tiny GPT's training worker, without the Worker. DOM-free, so Node tests drive it directly.
// train-worker.js is a thin shim: it forwards messages here and runs the time slices.
//
//   const core = new TrainCore({ post, loadText, schedule });
//   await core.handle({ type: 'init', source: 'sentences', arch: 'modern', size: 'small', seed: 1 });
//   await core.handle({ type: 'start' });   // sets running; the shim (or a test) then calls core.runSlice() until it returns false
//
// Messages in  (type, plus the fields named here; any message may carry an `id`, echoed on its reply):
//   init       { source: 'sentences'|'additions'|'shakespeare'|'creanga'|'custom', text?, arch, size | custom, lr?, seed? }
//   start | pause | step { n } | settings { sampleEvery, sampleLength, samplePrompt, attentionEvery, attentionText, evalEvery }
//   sample     { prompt, n, temperature, topK, topP, seed? }          -> sample
//   attention  { text }                                                -> attention
//   logits     { text }                                                -> logits   (the last position's logits, to compare models)
//   snapshot   {}                                                      -> snapshot { json }
//   load       { weights: string }                                     -> loaded
//   speedTest  { budgetMs?, sizes? }                                   -> speed
// Messages out (every one carries `run`, the number of the run it belongs to; the page drops older ones):
//   ready, progress, samples, score, attention, sample, logits, snapshot, loaded, paused, speed, error
// Errors are codes with numbers, never English: the page turns them into text through i18n.

import {
  GPT, CharTokenizer, makeRng, noGrad,
} from '../engine/index.js';
import { Trainer } from './trainer.js';
import { SIZE_PRESETS, SIZE_ORDER, suggestPreset } from './presets.js';
import { generateCorpus, generateAdditions } from '../model/corpus.js';

export const SOURCES = ['sentences', 'additions', 'shakespeare', 'creanga', 'custom'];
export const MAX_VOCAB = 128; // pasted text with more distinct characters has the rarest ones replaced
export const MAX_CUSTOM_CHARS = 2_000_000;
export const PROGRESS_EVERY_MS = 100; // at most ten progress messages a second
export const SLICE_MS = 40; // training time between two looks at the message queue
export const ADDITION_MAX = 50; // sums of two numbers below this
export const HELD_OUT_SUMS = 60;
const VAL_FRAC = 0.1;
const MIN_VAL_TOKENS = 3;

export const DEFAULT_SETTINGS = {
  sampleEvery: 200, sampleLength: 160, samplePrompt: null, attentionEvery: 0, attentionText: null, evalEvery: 25,
  temperature: 0.8, topK: 0, topP: 1,
};

/** The prompt each training text starts its samples from. */
export function defaultPrompt(source, text = '') {
  switch (source) {
    case 'sentences': return 'The cat ';
    case 'additions': return '12+7=';
    case 'shakespeare': return 'ROMEO:\n';
    case 'creanga': return 'Într-o ';
    default: return (text.split('\n').find((l) => l.trim()) || '').slice(0, 10);
  }
}

/**
 * The shortest pasted text that can train a model with this context length.
 * Derived from the splits Trainer makes (train = first 90 %, validation = the rest) and from makeBatches, which needs
 * contextLength + 1 training tokens and at least a few validation tokens.
 */
export function minTextLength(contextLength) {
  for (let n = 4; n < 100000; n++) {
    const train = Math.floor(n * (1 - VAL_FRAC));
    if (train >= contextLength + 1 && n - train >= MIN_VAL_TOKENS) return n;
  }
  return Infinity;
}

/** Newlines unified, the rarest characters replaced when there are too many kinds. Returns the text and what was changed. */
export function normalizeText(raw, { maxVocab = MAX_VOCAB, maxChars = MAX_CUSTOM_CHARS } = {}) {
  let text = String(raw).replace(/\r\n?/g, '\n');
  let truncated = false;
  if (text.length > maxChars) { text = text.slice(0, maxChars); truncated = true; }
  const counts = new Map();
  for (const ch of text) counts.set(ch, (counts.get(ch) || 0) + 1);
  let replaced = 0;
  if (counts.size > maxVocab) {
    const keep = new Set([...counts.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, maxVocab - 1).map((e) => e[0]));
    let out = '';
    for (const ch of text) {
      if (keep.has(ch)) out += ch; else { out += '?'; replaced++; }
    }
    text = out;
    if (!keep.has('?')) keep.add('?');
  }
  return { text, truncated, replaced, distinct: new Set(text).size };
}

/**
 * The additions text without a seeded set of held-out sums (both orders), so the score is about sums the model never saw.
 * Returns { text, heldOut: [{a, b}] }.
 */
export function buildAdditions({ seed = 7, count = 20000, heldOut = HELD_OUT_SUMS } = {}) {
  const rng = makeRng(seed + 101);
  const pairs = [];
  for (let a = 0; a < ADDITION_MAX; a++) for (let b = a; b < ADDITION_MAX; b++) pairs.push([a, b]);
  rng.shuffle(pairs);
  const held = pairs.slice(0, heldOut);
  const heldKeys = new Set();
  for (const [a, b] of held) { heldKeys.add(`${a}+${b}=`); heldKeys.add(`${b}+${a}=`); }
  const lines = generateAdditions({ count, max: ADDITION_MAX, seed }).split('\n').filter(Boolean);
  const kept = lines.filter((line) => !heldKeys.has(line.slice(0, line.indexOf('=') + 1)));
  // Present each held-out pair in a random order, so the sum "a+b" and "b+a" are both asked about now and then.
  return { text: kept.join('\n') + '\n', heldOut: held.map(([a, b]) => (rng.next() < 0.5 ? { a, b } : { a: b, b: a })) };
}

/** Everything a size preset or a custom size gives the Trainer. */
export function resolveRunOptions({ arch = 'modern', size = 'small', custom = null, lr = null, seed = 1 } = {}) {
  const preset = custom ? { ...SIZE_PRESETS.small, ...custom } : SIZE_PRESETS[size];
  if (!preset) throw new CodedError('bad-settings', { field: 'size', value: String(size) });
  const o = {
    arch, dModel: preset.dModel, nLayers: preset.nLayers, nHeads: preset.nHeads, contextLength: preset.contextLength,
    batch: preset.batch, lr: preset.lr, minLr: preset.minLr, warmupSteps: preset.warmupSteps, totalSteps: preset.totalSteps,
    seed,
  };
  if (lr != null) {
    if (!(lr > 0) || !Number.isFinite(lr)) throw new CodedError('bad-settings', { field: 'lr', value: String(lr) });
    o.lr = lr;
    o.minLr = lr / 10;
  }
  return o;
}

class CodedError extends Error {
  constructor(code, data = {}) {
    super(code);
    this.code = code;
    this.data = data;
  }
}

const nowMs = () => (typeof performance !== 'undefined' ? performance : Date).now();

export class TrainCore {
  /**
   * @param {{ post: (msg: object, transfer?: any[]) => void, loadText: (source: string) => Promise<string>,
   *           now?: () => number, schedule?: () => void }} deps
   *   post: sends a message to the page. loadText: fetches a big text by source name. schedule: asks the shim to call
   *   runSlice() soon (a test passes nothing and calls it itself).
   */
  constructor({ post, loadText, now = nowMs, schedule = () => {} }) {
    this.post = post;
    this.loadText = loadText;
    this.now = now;
    this.schedule = schedule;
    this.run = 0;
    this.token = 0; // numbers every init and load: an older one that finishes late is dropped
    this.trainer = null;
    this.running = false;
    this.target = Infinity;
    this.resumeSteps = null; // steps left of a "+N steps" request that a pause cut short
    this.settings = { ...DEFAULT_SETTINGS };
    this.meta = null;
    this.held = null;
    this.window = null;
  }

  // ------------------------------------------------------------------------------------------ messages

  /** Handle one message. Never throws: a failure becomes an `error` message. */
  async handle(msg) {
    const id = msg && msg.id;
    try {
      switch (msg && msg.type) {
        case 'init': await this.init(msg); break;
        case 'start': this.start(Infinity); break;
        case 'resume': this.resume(); break; // after a pause the page made itself
        case 'step': this.start(Math.max(1, Math.floor(msg.n || 1))); break;
        case 'pause': this.pause('user'); break;
        case 'settings': this.configure(msg); break;
        case 'sample': this.reply('sample', id, this.sample(msg)); break;
        case 'attention': this.reply('attention', id, this.attention(msg)); break;
        case 'logits': this.reply('logits', id, this.logits(msg)); break;
        case 'snapshot': this.reply('snapshot', id, this.snapshot()); break;
        case 'load':
          try {
            await this.load(msg);
          } catch (e) {
            if (e instanceof CodedError) e.data.kept = this.trainer != null; // a refused file leaves the current run alone
            throw e;
          }
          break;
        case 'text': await this.setText(msg); break;
        case 'speedTest': this.reply('speed', id, this.speedTest(msg)); break;
        default: throw new CodedError('bad-message', { messageType: String(msg && msg.type) });
      }
    } catch (e) {
      this.fail(e, id);
    }
  }

  reply(type, id, body) {
    this.post({ type, run: this.run, id, ...body });
  }

  fail(e, id) {
    if (e instanceof CodedError) this.post({ type: 'error', run: this.run, id, code: e.code, ...e.data });
    else this.post({ type: 'error', run: this.run, id, code: 'internal', detail: String((e && e.message) || e) });
  }

  need() {
    if (!this.trainer) throw new CodedError('not-ready');
    return this.trainer;
  }

  configure(msg) {
    for (const k of Object.keys(DEFAULT_SETTINGS)) if (k in msg) this.settings[k] = msg[k];
  }

  // ------------------------------------------------------------------------------------------ init and load

  /** The text and what goes with it (held-out sums, notes) for a source. */
  async resolveText({ source, text, seed = 1 }, token) {
    if (!SOURCES.includes(source)) throw new CodedError('bad-settings', { field: 'source', value: String(source) });
    if (source === 'sentences') return { text: generateCorpus({ sentences: 8000, seed: 2026 + seed - 1 }), notes: {} };
    if (source === 'additions') {
      const { text: t, heldOut } = buildAdditions({ seed: 7 + seed - 1 });
      return { text: t, heldOut, notes: {} };
    }
    if (source === 'custom') {
      const n = normalizeText(text || '');
      return { text: n.text, notes: { truncated: n.truncated, replaced: n.replaced } };
    }
    let loaded;
    try {
      loaded = await this.loadText(source);
    } catch (e) {
      // A newer init or load took over while this download was going on: its failure is no news to the page.
      if (token !== undefined && token !== this.token) throw new CodedError('superseded');
      throw new CodedError('load-failed', { source, status: (e && Number.isFinite(e.status)) ? e.status : null });
    }
    return { text: String(loaded).replace(/\r\n?/g, '\n'), notes: {} };
  }

  async init(msg) {
    this.stopRunning();
    const token = ++this.token;
    this.run++;
    this.trainer = null;
    const opts = resolveRunOptions(msg);
    const seed = opts.seed;
    const got = await this.resolveText({ source: msg.source || 'sentences', text: msg.text, seed }, token);
    if (token !== this.token) throw new CodedError('superseded'); // a newer init or load has taken over: answer, don't hang
    this.prepare(got, opts, { source: msg.source || 'sentences', size: msg.custom ? 'custom' : msg.size || 'small', custom: msg.custom || null, lrSet: msg.lr != null });
    this.announce('ready', msg.id, got.notes);
    this.postProgress({ initial: true });
  }

  /** The trainer for a text and options, and what goes with it. Throws a CodedError; changes nothing. */
  build(got, opts, meta, extra = {}) {
    const { text } = got;
    const min = minTextLength(opts.contextLength);
    if (text.length < min) throw new CodedError('text-too-short', { have: text.length, need: min });
    if (new Set(text).size < 2) throw new CodedError('text-one-char');
    const trainer = new Trainer({ ...opts, text, ...extra });
    return { trainer, meta: { ...meta, arch: opts.arch, lr: opts.lr, seed: opts.seed, text: meta.source === 'custom' ? text : null, runOpts: opts, textMissing: !!got.textMissing }, held: got.heldOut || null };
  }

  /** Make a built trainer the current one. */
  commit({ trainer, meta, held }) {
    this.trainer = trainer;
    this.meta = meta;
    this.held = held;
    this.settings.samplePrompt = null;
    this.settings.attentionText = null;
    this.window = null;
    this.lastEval = { step: -1, val: null };
    this.lastScore = { step: -1, at: -Infinity };
    this.lastSampleStep = trainer.stepCount;
    this.lastAttentionStep = trainer.stepCount;
    this.resetWindow();
  }

  prepare(got, opts, meta, extra = {}) {
    this.commit(this.build(got, opts, meta, extra));
  }

  announce(type, id, notes = {}) {
    const t = this.trainer;
    const cfg = t.model.config;
    this.post({
      type, run: this.run, id, notes,
      source: this.meta.source, size: this.meta.size, arch: this.meta.arch, lr: this.meta.lr, seed: this.meta.seed,
      step: t.stepCount, params: t.model.paramCount(), vocabSize: t.tokenizer.vocabSize,
      chars: t.tokenizer.vocab.slice(), trainTokens: t.train.length, valTokens: t.val.length,
      totalSteps: t.opts.totalSteps, contextLength: cfg.contextLength, dModel: cfg.dModel, nLayers: cfg.nLayers, nHeads: cfg.nHeads,
      prompt: this.promptFor(), hasScore: !!this.held, heldOut: this.held ? this.held.length : 0,
      customText: type === 'loaded' && this.meta.source === 'custom' && !this.meta.textMissing ? this.meta.text : undefined,
      needsText: !!this.meta.textMissing,
    });
  }

  promptFor() {
    const text = this.meta.source === 'custom' ? this.meta.text : '';
    return defaultPrompt(this.meta.source, text);
  }

  /**
   * Load a saved model. Everything is checked before anything changes: a file that is refused leaves the current run
   * (or the init that is still downloading its text) exactly as it was. The token that supersedes an older init is
   * taken only once the file has passed its synchronous checks.
   */
  async load(msg) {
    const bad = (reason) => new CodedError('bad-file', { reason });
    let obj;
    try {
      obj = JSON.parse(msg.weights);
    } catch (e) {
      throw bad('not-json');
    }
    if (!obj || obj.format !== 'transformer-explained-gpt') throw bad('not-gpt');
    if (!obj.tokenizer || !Array.isArray(obj.tokenizer.chars)) throw bad('no-alphabet');
    let model;
    let tokenizer;
    try {
      model = GPT.fromJSON(obj);
      tokenizer = CharTokenizer.fromJSON(obj.tokenizer);
    } catch (e) {
      throw bad('bad-weights');
    }
    if (model.config.vocabSize !== tokenizer.vocabSize) throw bad('alphabet-mismatch');
    for (const { tensor } of model.parameters()) {
      for (let i = 0; i < tensor.data.length; i++) if (!Number.isFinite(tensor.data[i])) throw bad('non-finite');
    }
    const meta = obj.meta === undefined || obj.meta === null ? {} : obj.meta;
    if (typeof meta !== 'object' || Array.isArray(meta)) throw bad('bad-meta');
    const num = (v, ok) => v === undefined || v === null || (typeof v === 'number' && Number.isFinite(v) && ok(v));
    if (!num(meta.step, (v) => Number.isInteger(v) && v >= 0 && v <= 1e8)) throw bad('bad-meta');
    if (!num(meta.lr, (v) => v > 0 && v <= 10)) throw bad('bad-meta');
    if (!num(meta.seed, (v) => Number.isInteger(v) && v >= 0 && v <= 1e9)) throw bad('bad-meta');
    if (meta.customText !== undefined && typeof meta.customText !== 'string') throw bad('bad-meta');
    const source = SOURCES.includes(meta.source) ? meta.source : 'sentences';
    const seed = typeof meta.seed === 'number' ? meta.seed : 1;
    const step = typeof meta.step === 'number' ? meta.step : 0;

    const token = ++this.token; // from here on this load supersedes an init that is still going
    let got;
    if (source === 'custom' && typeof meta.customText !== 'string') {
      // A file made for your own text, without the text: load the weights, and ask for the text afterwards.
      const a = tokenizer.vocab;
      const unit = a.join('');
      got = { text: unit.repeat(Math.max(2, Math.ceil((minTextLength(model.config.contextLength) + 1) / Math.max(1, unit.length)))), notes: {}, textMissing: true };
    } else {
      got = await this.resolveText({ source, text: meta.customText, seed }, token);
    }
    if (token !== this.token) throw new CodedError('superseded');
    if (!got.textMissing) {
      // the model can only go on with a text it can read: the alphabet must be the one the text gives
      const want = CharTokenizer.fromText(got.text).vocab;
      if (want.length !== tokenizer.vocab.length || want.some((c, i) => c !== tokenizer.vocab[i])) throw bad('alphabet-mismatch');
    }
    const cfg = model.config;
    const size = meta.size && (SIZE_PRESETS[meta.size] || meta.size === 'custom') ? meta.size : 'custom';
    const base = size === 'custom' ? SIZE_PRESETS.small : SIZE_PRESETS[size];
    const lr = typeof meta.lr === 'number' ? meta.lr : base.lr;
    const opts = {
      arch: ['original2017', 'gpt2', 'modern'].includes(meta.arch) ? meta.arch : 'modern',
      dModel: cfg.dModel, nLayers: cfg.nLayers, nHeads: cfg.nHeads, contextLength: cfg.contextLength,
      batch: base.batch, lr, minLr: lr / 10, warmupSteps: base.warmupSteps, totalSteps: Math.max(base.totalSteps, step + 1000), seed,
    };
    const built = this.build(got, opts, { source, size, custom: null, lrSet: true }, { model, tokenizer });
    // nothing can fail from here on: replace the run
    this.stopRunning();
    this.run++;
    this.commit(built);
    this.trainer.stepCount = Math.floor(step);
    this.lastSampleStep = this.trainer.stepCount;
    this.lastAttentionStep = this.trainer.stepCount;
    this.announce('loaded', msg.id, { ...got.notes, optimizerReset: true });
    this.postProgress({ initial: true });
  }

  /**
   * The text for a model that was loaded without one (a file made for your own text, saved without the text).
   * The weights and the step stay; the text must be written in the model's alphabet.
   */
  async setText(msg) {
    const t = this.need();
    const n = normalizeText(msg.text || '');
    const known = new Set(t.tokenizer.vocab);
    let unknown = 0;
    for (const ch of n.text) if (!known.has(ch)) unknown++;
    if (unknown) throw new CodedError('text-alphabet', { count: unknown });
    const step = t.stepCount;
    const built = this.build({ text: n.text, notes: {} }, this.meta.runOpts, { ...this.meta, source: 'custom' }, { model: t.model, tokenizer: t.tokenizer });
    this.stopRunning();
    this.run++;
    this.commit(built);
    this.trainer.stepCount = step;
    this.lastSampleStep = step;
    this.lastAttentionStep = step;
    this.announce('loaded', msg.id, { truncated: n.truncated });
    this.postProgress({ initial: true });
  }

  // ------------------------------------------------------------------------------------------ training

  start(n) {
    const t = this.need();
    if (this.meta.textMissing) throw new CodedError('text-missing');
    this.resumeSteps = null;
    if (n !== Infinity) this.target = t.stepCount + n;
    else this.target = Infinity;
    if (t.stepCount >= t.opts.totalSteps) {
      this.post({ type: 'paused', run: this.run, reason: 'done', step: t.stepCount });
      return;
    }
    if (!this.running) {
      this.running = true;
      this.resetWindow();
      this.schedule();
    }
  }

  /** Go on after a pause: with the steps that were left of a "+N steps" request, endlessly after a plain Start, not at all after a run that had ended. */
  resume() {
    const t = this.need();
    if (this.resumeSteps === 0) {
      // nothing to go on with: say so, so that the page does not wait
      this.post({ type: 'paused', run: this.run, reason: 'steps', step: t.stepCount, wasRunning: false, remaining: 0 });
      return;
    }
    this.start(this.resumeSteps > 0 ? this.resumeSteps : Infinity);
  }

  stopRunning() {
    this.running = false;
  }

  pause(reason) {
    if (!this.trainer) return;
    const was = this.running;
    // steps left of a "+N steps" request, so that the page can go on with them after a pause it made itself
    const remaining = was && Number.isFinite(this.target) ? Math.max(0, this.target - this.trainer.stepCount) : null;
    // a pause that finds the worker already stopped (a "+N steps" request that ended just before) has nothing to resume
    this.resumeSteps = was ? remaining : 0;
    this.running = false;
    this.postProgress({ forceEval: true });
    this.maybeScore(true);
    this.post({ type: 'paused', run: this.run, reason, step: this.trainer.stepCount, wasRunning: was, remaining });
  }

  resetWindow() {
    this.window = { t: this.now(), steps: 0, lossSum: 0, trainMs: 0, lastLr: 0, lastGrad: 0, lastLoss: null, sps: null };
  }

  /**
   * Train for about SLICE_MS, send what is due, and return true when there is more to do.
   * The shim calls it again after letting messages through.
   */
  runSlice(budgetMs = SLICE_MS) {
    if (!this.running || !this.trainer) return false;
    const t = this.trainer;
    const start = this.now();
    while (this.running) {
      const r = t.step();
      if (r.diverged) {
        this.running = false;
        this.postProgress({ forceEval: false });
        this.post({ type: 'error', run: this.run, code: 'diverged', step: t.stepCount, loss: Number.isFinite(r.loss) ? r.loss : null, lr: r.lr });
        this.post({ type: 'paused', run: this.run, reason: 'diverged', step: t.stepCount, wasRunning: true });
        return false;
      }
      const w = this.window;
      w.steps++;
      w.lossSum += r.loss;
      w.trainMs += r.ms;
      w.lastLr = r.lr;
      w.lastGrad = r.gradNorm;
      w.lastLoss = r.loss;
      if (t.stepCount >= this.target || t.stepCount >= t.opts.totalSteps) {
        const done = t.stepCount >= t.opts.totalSteps && t.stepCount < this.target;
        this.running = false;
        this.postProgress({ forceEval: true });
        this.maybeScore(true);
        this.periodic(true);
        this.post({ type: 'paused', run: this.run, reason: done ? 'done' : 'steps', step: t.stepCount, wasRunning: true });
        return false;
      }
      if (this.now() - w.t >= PROGRESS_EVERY_MS) this.postProgress({});
      this.periodic(false);
      if (this.now() - start >= budgetMs) break;
    }
    if (this.running) this.schedule();
    return this.running;
  }

  /** Samples and attention maps that are due every N steps. */
  periodic(force) {
    const t = this.trainer;
    const s = this.settings;
    if (s.sampleEvery > 0 && (t.stepCount - this.lastSampleStep >= s.sampleEvery || (force && t.stepCount !== this.lastSampleStep && s.sampleEvery > 0))) {
      this.lastSampleStep = t.stepCount;
      try {
        const out = this.sample({ prompt: s.samplePrompt ?? this.promptFor(), n: s.sampleLength, temperature: s.temperature, topK: s.topK, topP: s.topP });
        this.post({ type: 'samples', run: this.run, step: t.stepCount, ...out });
      } catch (e) { this.fail(e); }
    }
    if (s.attentionEvery > 0 && t.stepCount - this.lastAttentionStep >= s.attentionEvery) {
      this.lastAttentionStep = t.stepCount;
      try {
        this.post({ type: 'attention', run: this.run, periodic: true, ...this.attention({ text: s.attentionText }) });
      } catch (e) { this.fail(e); }
    }
    this.maybeScore(false);
  }

  /** The loss since the last message, the validation loss when it is due, and the speed. */
  postProgress({ initial = false, forceEval = false } = {}) {
    const t = this.trainer;
    if (!t) return;
    const w = this.window;
    const step = t.stepCount;
    const due = initial || forceEval || (this.settings.evalEvery > 0 && step - this.lastEval.step >= this.settings.evalEvery);
    let valLoss = null;
    if (due && this.lastEval.step !== step) {
      valLoss = t.evalVal();
      this.lastEval = { step, val: valLoss };
    } else if (due) valLoss = this.lastEval.val;
    let loss = null;
    if (w && w.steps > 0) {
      loss = w.lossSum / w.steps;
      const sps = w.trainMs > 0 ? (w.steps / w.trainMs) * 1000 : null;
      if (sps != null) w.sps = w.sps == null ? sps : 0.7 * w.sps + 0.3 * sps;
    }
    this.post({
      type: 'progress', run: this.run, step, loss, valLoss, lr: w ? w.lastLr : null, gradNorm: w ? w.lastGrad : null,
      stepsPerSec: w ? w.sps : null, running: this.running, totalSteps: t.opts.totalSteps, initial,
    });
    if (w) {
      w.t = this.now();
      w.steps = 0;
      w.lossSum = 0;
      w.trainMs = 0;
    }
  }

  // ------------------------------------------------------------------------------------------ sampling, attention, scores

  /** Text after a prompt. An empty prompt starts from a newline when the alphabet has one, otherwise from the first training token. */
  sample({ prompt = '', n = 160, temperature = 0.8, topK = 0, topP = 1, seed = 7 } = {}) {
    const t = this.need();
    const tok = t.tokenizer;
    const text = String(prompt);
    const ids = tok.encode(text);
    const skipped = Array.from(text).length - ids.length;
    let start = Array.from(ids);
    let hidden = 0;
    if (start.length === 0) {
      const nl = tok.index.get('\n');
      start = [nl !== undefined ? nl : t.train[0]];
      hidden = 1;
    }
    const count = Math.max(1, Math.min(2000, Math.floor(n)));
    let out;
    try {
      out = noGrad(() => t.model.generate(Int32Array.from(start), count, { temperature, topK, topP }, makeRng(seed), { useCache: true }));
    } catch (e) {
      throw new CodedError('generate-failed');
    }
    const all = tok.decode(out);
    const chars = Array.from(all);
    return { prompt: hidden ? '' : text.slice(0, text.length), text: chars.slice(start.length).join(''), skipped, seeded: !!hidden, step: t.stepCount };
  }

  attention({ text } = {}) {
    const t = this.need();
    const ctx = t.model.config.contextLength;
    const source = text && String(text).length ? String(text) : (this.meta.source === 'custom' ? this.meta.text.slice(0, 12) : defaultPrompt(this.meta.source));
    let ids = t.tokenizer.encode(source);
    if (ids.length === 0) throw new CodedError('empty-prompt');
    if (ids.length > ctx) ids = ids.subarray(0, ctx);
    const T = ids.length;
    noGrad(() => t.model.forward(ids, 1, T, { recordAttention: true }));
    const maps = t.model.blocks.map((block) => {
      const { data, shape } = block.attn.lastAttention;
      const H = shape[1];
      const heads = [];
      for (let h = 0; h < H; h++) heads.push(Float32Array.from(data.subarray(h * T * T, (h + 1) * T * T)));
      return heads;
    });
    return { step: t.stepCount, tokens: Array.from(ids, (id) => t.tokenizer.vocab[id]), maps, size: T };
  }

  /** Logits of the last position for a text: two models are the same when these are equal. */
  logits({ text } = {}) {
    const t = this.need();
    let ids = t.tokenizer.encode(String(text || ''));
    if (ids.length === 0) ids = t.train.slice(0, 1);
    const ctx = t.model.config.contextLength;
    if (ids.length > ctx) ids = ids.subarray(ids.length - ctx);
    const out = noGrad(() => t.model.forward(ids, 1, ids.length));
    const V = t.model.config.vocabSize;
    return { step: t.stepCount, logits: Float32Array.from(out.data.subarray((ids.length - 1) * V, ids.length * V)) };
  }

  /** On additions: how many held-out sums the model completes correctly (greedy), when due. */
  maybeScore(force) {
    if (!this.held || !this.trainer) return;
    const t = this.trainer;
    if (this.lastScore.step === t.stepCount) return;
    const now = this.now();
    if (!force && now - this.lastScore.at < 1000) return;
    this.lastScore = { step: t.stepCount, at: now };
    const tok = t.tokenizer;
    let correct = 0;
    const examples = [];
    for (const { a, b } of this.held) {
      const prompt = `\n${a}+${b}=`;
      const ids = tok.encode(prompt);
      let answer = '';
      try {
        const out = noGrad(() => t.model.generate(ids, 4, null, makeRng(1), { useCache: true }));
        answer = tok.decode(out.subarray(ids.length)).split('\n')[0];
      } catch (e) { answer = ''; }
      const ok = answer === String(a + b);
      if (ok) correct++;
      if (examples.length < 6) examples.push({ a, b, answer, ok });
    }
    this.post({ type: 'score', run: this.run, step: t.stepCount, correct, total: this.held.length, examples });
  }

  // ------------------------------------------------------------------------------------------ snapshot and speed

  snapshot() {
    const t = this.need();
    const json = t.model.toJSON();
    json.tokenizer = t.tokenizer.toJSON();
    json.meta = {
      source: this.meta.source, arch: this.meta.arch, size: this.meta.size, lr: this.meta.lr, seed: this.meta.seed, step: t.stepCount,
      customText: this.meta.source === 'custom' && !this.meta.textMissing ? this.meta.text : undefined, // all of it: up to MAX_CUSTOM_CHARS
    };
    return { step: t.stepCount, json: JSON.stringify(json), params: t.model.paramCount() };
  }

  /**
   * Train each size for a share of the budget on the current architecture and report steps per second.
   * The suggestion is the largest size that would reach the target in about five minutes (presets.js).
   */
  speedTest({ budgetMs = 2000, sizes = SIZE_ORDER, arch = null } = {}) {
    if (this.running) throw new CodedError('busy');
    const text = generateCorpus({ sentences: 400, seed: 3 });
    const each = budgetMs / sizes.length;
    const a = arch || (this.meta && this.meta.arch) || 'modern';
    const stepsPerSec = {};
    const t0 = this.now();
    for (const name of sizes) {
      const trainer = new Trainer({ ...resolveRunOptions({ arch: a, size: name }), text });
      trainer.step(); // warm-up: the first step includes JIT compilation
      const s0 = this.now();
      let n = 0;
      while (n < 2 || this.now() - s0 < each) { trainer.step(); n++; }
      stepsPerSec[name] = (n / (this.now() - s0)) * 1000;
    }
    return { stepsPerSec, suggestion: suggestPreset(stepsPerSec), arch: a, ms: this.now() - t0 };
  }
}
