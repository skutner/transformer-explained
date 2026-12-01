// Chapter 17: the LoRA fine-tune of the demo model, without any page code (so Node can run and test it, and the
// worker can run it). Everything here is the engine: applyLoRA, AdamW, the model's own loss, mergeLoRA.
//
// What is taught: the demo model's text has cats sitting mostly on the mat (and a bird's favourite surface is the
// roof). The fine-tune text says that cats sit on the roof. We train only the LoRA adapters, then compare the
// next-token probabilities and samples before and after.

import {
  applyLoRA, mergeLoRA, AdamW, makeRng, makeBatches, clipGradNorm, noGrad,
} from '../../engine/index.js';
import { decodeModel } from '../../model/modelfile.js';
import { softmaxArray } from '../../model/inspect.js';

/** The new habit (what we want to teach) and ordinary sentences the model already knows. */
export const HABIT_LINES = [
  'The cat sat on the roof.',
  'The cat slept on the roof.',
  'The cat lay on the roof.',
  'The cat stood on the roof.',
];
export const ORDINARY_LINES = [
  'The dog sat on the rug.',
  'The dog ate the bone.',
  'The cat drank milk.',
  'The bird ate seeds.',
];
export const DATA_SETS = {
  habit: HABIT_LINES,
  mixed: [...HABIT_LINES, ...ORDINARY_LINES],
};

/** Which layers get adapters (the end of the module path, see applyLoRA). */
export const TARGET_SETS = {
  qv: ['attn.q', 'attn.v'],
  attn: ['attn.q', 'attn.k', 'attn.v', 'attn.o'],
  all: ['attn.q', 'attn.k', 'attn.v', 'attn.o', 'mlp.gate', 'mlp.up', 'mlp.down'],
};

export const DEFAULTS = {
  rank: 4, targets: 'qv', data: 'habit', steps: 100, lr: 0.01, batch: 8, window: 16, seed: 5, loraSeed: 1,
};

/** Probe prompts: the model's probability of the next token after each. `focus` is the token we watch. */
export const PROBES = [
  { id: 'cat', prompt: 'The cat sat on the', focus: ' roof', old: ' mat' },
  { id: 'dog', prompt: 'The dog sat on the', focus: ' rug', old: ' rug' },
];
export const SAMPLE_PROMPT = 'The cat';
export const SAMPLE_SEEDS = [1, 2, 3, 4, 5, 6];
export const SAMPLE_TOKENS = 10;
/** Texts on which merged and unmerged outputs are compared. */
export const MERGE_TEXTS = ['The cat sat on the', 'The dog sat on the', 'The cat', 'Pisica stă pe', 'The bird ate seeds.'];
/** Preference pairs for the DPO numbers: the preferred and the other continuation of the same prompt. */
export const DPO_PAIRS = [
  { id: 'cat', prompt: 'The cat sat on the', preferred: ' roof.', other: ' mat.' },
  { id: 'dog', prompt: 'The dog sat on the', preferred: ' rug.', other: ' roof.' },
];

/**
 * Adapter sizes from the model's configuration alone: for a layer with `in` inputs and `out` outputs, A has
 * rank × in numbers and B has out × rank.
 */
export function layerShapes(config) {
  const d = config.dModel, hd = d / config.nHeads, kv = config.nKVHeads * hd, q = config.nHeads * hd, m = config.mlpHidden;
  return {
    'attn.q': [d, q], 'attn.k': [d, kv], 'attn.v': [d, kv], 'attn.o': [q, d],
    'mlp.gate': [d, m], 'mlp.up': [d, m], 'mlp.down': [m, d],
  };
}
export function adapterCount(config, targets, rank) {
  const shapes = layerShapes(config);
  let perLayer = 0;
  for (const name of targets) {
    const [i, o] = shapes[name];
    perLayer += rank * (i + o);
  }
  return perLayer * config.nLayers;
}

/** The log of the probability of a continuation: the sum, over its tokens, of log p(token | everything before). */
export function sequenceLogProb(model, tok, prompt, continuation) {
  const promptIds = tok.encode(prompt);
  const ids = tok.encode(prompt + continuation);
  for (let i = 0; i < promptIds.length; i++) if (ids[i] !== promptIds[i]) throw new Error('sequenceLogProb: the prompt is cut differently inside the full text');
  const V = model.config.vocabSize;
  const logits = noGrad(() => model.forward(ids, 1, ids.length));
  let total = 0;
  for (let t = promptIds.length - 1; t < ids.length - 1; t++) {
    const row = logits.data.subarray(t * V, (t + 1) * V);
    total += Math.log(softmaxArray(row)[ids[t + 1]]);
  }
  return total;
}

export class LoraSession {
  /** manifest and bin: the demo model's two files. */
  constructor(manifest, bin) {
    this.manifest = manifest;
    this.bin = bin;
    this.total = 0;
    this.reset();
  }

  /** Back to the pristine demo model, with no adapters. */
  reset() {
    const { model, tokenizer } = decodeModel(this.manifest, this.bin);
    this.model = model;
    this.tok = tokenizer;
    this.total = model.paramCount();
    this.phase = 'base'; // base -> training -> trained -> merged
    this.settings = null;
    this.base = null;
    this.before = null;
    this.after = null;
    return this;
  }

  tokenId(piece) {
    const ids = this.tok.encode(piece);
    if (ids.length !== 1) throw new Error(`"${piece}" is not a single token`);
    return ids[0];
  }

  /** Probabilities of the next token after each probe, from the model as it is now. */
  probeProbs() {
    const V = this.model.config.vocabSize;
    return PROBES.map((p) => {
      const ids = this.tok.encode(p.prompt);
      const logits = noGrad(() => this.model.forward(ids, 1, ids.length));
      return softmaxArray(logits.data.subarray((ids.length - 1) * V, ids.length * V));
    });
  }

  /** Samples from the prompt (fixed seeds), each cut at the first line break. */
  samples() {
    const promptIds = this.tok.encode(SAMPLE_PROMPT);
    return SAMPLE_SEEDS.map((seed) => {
      const out = this.model.generate(promptIds, SAMPLE_TOKENS, { temperature: 1 }, makeRng(seed), { useCache: true });
      return this.tok.decode(out).split('\n')[0];
    });
  }

  dpoLogProbs() {
    return DPO_PAIRS.map((pair) => ({
      id: pair.id,
      preferred: sequenceLogProb(this.model, this.tok, pair.prompt, pair.preferred),
      other: sequenceLogProb(this.model, this.tok, pair.prompt, pair.other),
    }));
  }

  snapshot() {
    return { probs: this.probeProbs(), samples: this.samples(), dpo: this.dpoLogProbs() };
  }

  /** The state of the untouched demo model: what the page shows before any fine-tune. */
  baseView() {
    if (this.phase !== 'base') throw new Error('baseView: the model is not the untouched demo model');
    return this.view(this.snapshot(), null);
  }

  /** Start a fine-tune. Records the base weights and the "before" snapshot, attaches the adapters. */
  begin(options = {}) {
    this.reset();
    const s = { ...DEFAULTS, ...options };
    if (!TARGET_SETS[s.targets]) throw new Error(`unknown target set ${s.targets}`);
    if (!DATA_SETS[s.data]) throw new Error(`unknown data set ${s.data}`);
    this.settings = s;
    this.base = new Map(this.model.parameters().map(({ name, tensor }) => [name, Float32Array.from(tensor.data)]));
    this.before = this.snapshot();
    this.info = applyLoRA(this.model, { rank: s.rank, alpha: s.rank, targets: TARGET_SETS[s.targets], rng: makeRng(s.loraSeed) });
    this.optimizer = new AdamW({ lr: s.lr, weightDecay: 0 });
    this.rng = makeRng(s.seed);
    this.ids = this.tok.encode(DATA_SETS[s.data].join('\n') + '\n');
    this.stepCount = 0;
    this.losses = [];
    this.phase = 'training';
    return {
      trainable: this.info.trainable, total: this.total, adapted: this.info.adapted.length,
      formula: adapterCount(this.model.config, TARGET_SETS[s.targets], s.rank),
    };
  }

  /** One training step on a random batch of windows of the fine-tune text. Returns the loss. */
  step() {
    if (this.phase !== 'training') throw new Error('step: no fine-tune is running');
    const s = this.settings;
    const { x, y } = makeBatches(this.ids, s.batch, s.window, this.rng);
    this.model.zeroGrad();
    const loss = this.model.loss(x, y, s.batch, s.window);
    loss.backward();
    const value = loss.item();
    clipGradNorm(this.model.trainableParameters(), 1);
    this.optimizer.step(this.model.parameters());
    this.stepCount++;
    this.losses.push(value);
    return value;
  }

  get done() { return this.stepCount >= this.settings.steps; }

  /** The largest change of any base weight since begin(): 0 while adapters are attached. */
  baseDrift() {
    let worst = 0;
    for (const { name, tensor } of this.model.parameters()) {
      if (name.includes('.lora.')) continue;
      const was = this.base.get(name);
      for (let i = 0; i < was.length; i++) worst = Math.max(worst, Math.abs(tensor.data[i] - was[i]));
    }
    return worst;
  }

  /** The numbers of the page: the "before" and "after" snapshots side by side. */
  finish() {
    if (this.phase !== 'training') throw new Error('finish: no fine-tune is running');
    this.after = this.snapshot();
    this.phase = 'trained';
    const result = this.view(this.before, this.after);
    result.losses = this.losses.slice();
    result.baseDrift = this.baseDrift();
    result.trainable = this.model.paramCount({ trainableOnly: true });
    result.total = this.total;
    result.withAdapters = this.model.paramCount();
    result.settings = { ...this.settings };
    result.formula = adapterCount(this.model.config, TARGET_SETS[this.settings.targets], this.settings.rank);
    result.mergeCheck = this.mergeCheck();
    return result;
  }

  /** Probability tables and samples for display: for each probe the tokens that matter, before and after. */
  view(before, after) {
    const probes = PROBES.map((p, i) => {
      const b = before.probs[i], a = after ? after.probs[i] : null;
      const ids = new Set([this.tokenId(p.focus), this.tokenId(p.old)]);
      const rank = (probs) => Array.from(probs.keys()).sort((x, y) => probs[y] - probs[x]).slice(0, 5);
      for (const id of rank(b)) ids.add(id);
      if (a) for (const id of rank(a)) ids.add(id);
      const rows = Array.from(ids, (id) => ({ id, token: this.tok.vocab[id], before: b[id], after: a ? a[id] : null }));
      rows.sort((x, y) => Math.max(y.before, y.after ?? 0) - Math.max(x.before, x.after ?? 0));
      return {
        id: p.id, prompt: p.prompt, focus: p.focus, old: p.old,
        focusId: this.tokenId(p.focus), oldId: this.tokenId(p.old),
        focusBefore: b[this.tokenId(p.focus)], focusAfter: a ? a[this.tokenId(p.focus)] : null,
        oldBefore: b[this.tokenId(p.old)], oldAfter: a ? a[this.tokenId(p.old)] : null,
        rows: rows.slice(0, 6),
      };
    });
    return {
      probes,
      samplesBefore: before.samples, samplesAfter: after ? after.samples : null,
      dpo: DPO_PAIRS.map((pair, i) => ({
        ...pair,
        ref: { preferred: before.dpo[i].preferred, other: before.dpo[i].other },
        policy: after ? { preferred: after.dpo[i].preferred, other: after.dpo[i].other } : null,
      })),
    };
  }

  /**
   * Fold the adapters into the weights. Returns how far the outputs moved (largest absolute difference of the
   * scores and of the probabilities, over MERGE_TEXTS), whether the samples are identical, and the parameter counts.
   */
  merge() {
    if (this.phase !== 'trained') throw new Error('merge: train first');
    const result = this.mergeModel(this.model);
    this.phase = 'merged';
    const probs = this.probeProbs();
    result.probes = PROBES.map((p, i) => ({ id: p.id, focusAfter: probs[i][this.tokenId(p.focus)] }));
    return result;
  }

  /** Merge a copy and compare, leaving the real model with its adapters (the page quotes this before anyone presses merge). */
  mergeCheck() {
    return this.mergeModel(this.model.clone());
  }

  mergeModel(model) {
    const V = model.config.vocabSize;
    const logitsOf = () => MERGE_TEXTS.map((text) => {
      const ids = this.tok.encode(text);
      return Float64Array.from(noGrad(() => model.forward(ids, 1, ids.length)).data);
    });
    const samplesOf = () => {
      const promptIds = this.tok.encode(SAMPLE_PROMPT);
      return SAMPLE_SEEDS.map((seed) => this.tok.decode(model.generate(promptIds, SAMPLE_TOKENS, { temperature: 1 }, makeRng(seed), { useCache: true })).split('\n')[0]);
    };
    const withAdapters = logitsOf();
    const samplesWith = samplesOf();
    const countWith = model.paramCount();
    const merged = mergeLoRA(model);
    const without = logitsOf();
    const samplesWithout = samplesOf();
    let maxLogit = 0, maxProb = 0;
    withAdapters.forEach((a, k) => {
      const b = without[k];
      for (let i = 0; i < a.length; i++) maxLogit = Math.max(maxLogit, Math.abs(a[i] - b[i]));
      for (let r = 0; r < a.length / V; r++) {
        const pa = softmaxArray(a.subarray(r * V, (r + 1) * V)), pb = softmaxArray(b.subarray(r * V, (r + 1) * V));
        for (let j = 0; j < V; j++) maxProb = Math.max(maxProb, Math.abs(pa[j] - pb[j]));
      }
    });
    return {
      merged, maxLogit, maxProb,
      samplesSame: samplesWith.every((smp, i) => smp === samplesWithout[i]),
      samples: samplesWithout,
      countWith, countAfter: model.paramCount(), total: this.total,
      texts: MERGE_TEXTS.length,
    };
  }
}
