// A training session for the tiny GPT: model + optimizer + data + schedule.
// DOM-free, so the browser training worker and the Node tools share it.
//
//   const t = new Trainer({ text, arch: 'modern', dModel: 64, nLayers: 2, nHeads: 4, contextLength: 64 });
//   t.step();          // one batch: forward, loss, backward, clip, update
//   t.evalVal();       // mean loss on a fixed set of validation batches
//   t.sample('ROMEO:', 200, { temperature: 0.8 });

import {
  GPT, ARCH, AdamW, CharTokenizer, makeRng, makeBatches, splitTrainVal,
  clipGradNorm, warmupCosine, noGrad,
} from '../engine/index.js';

export const DEFAULTS = {
  arch: 'modern',
  dModel: 64, nLayers: 2, nHeads: 4, nKVHeads: undefined, contextLength: 64,
  batch: 16, lr: 3e-3, minLr: 3e-4, warmupSteps: 50, totalSteps: 3000,
  weightDecay: 0.1, clip: 1.0, seed: 1, valFrac: 0.1, valBatches: 8,
};

export class Trainer {
  constructor(opts) {
    const o = { ...DEFAULTS, ...opts };
    this.opts = o;
    this.tokenizer = opts.tokenizer || CharTokenizer.fromText(o.text);
    const ids = this.tokenizer.encode(o.text);
    const { train, val } = splitTrainVal(ids, 1 - o.valFrac);
    this.train = train;
    this.val = val;
    this.rng = makeRng(o.seed);
    const cfg = {
      ...ARCH[o.arch],
      vocabSize: this.tokenizer.vocabSize,
      contextLength: o.contextLength, dModel: o.dModel, nLayers: o.nLayers, nHeads: o.nHeads,
      seed: o.seed,
    };
    if (o.nKVHeads !== undefined) cfg.nKVHeads = o.nKVHeads;
    this.model = opts.model || new GPT(cfg);
    this.optimizer = new AdamW({ lr: o.lr, weightDecay: o.weightDecay });
    this.schedule = warmupCosine({
      warmupSteps: o.warmupSteps, totalSteps: o.totalSteps, maxLr: o.lr, minLr: o.minLr,
    });
    // Fixed validation batches, so validation losses are comparable over time.
    const vrng = makeRng(o.seed + 999);
    const T = Math.min(o.contextLength, Math.max(2, this.val.length - 2));
    this.valSet = [];
    for (let i = 0; i < o.valBatches; i++) this.valSet.push(makeBatches(this.val, o.batch, T, vrng));
    this.valT = T;
    this.stepCount = 0;
  }

  /** One training step. Returns what the UI plots. */
  step() {
    const o = this.opts;
    const t0 = now();
    const lr = this.schedule(this.stepCount);
    this.optimizer.lr = lr;
    const { x, y } = makeBatches(this.train, o.batch, o.contextLength, this.rng);
    this.model.zeroGrad();
    const loss = this.model.loss(x, y, o.batch, o.contextLength);
    loss.backward();
    const lossValue = loss.item();
    const gradNorm = clipGradNorm(this.model.parameters(), o.clip);
    // A run that blew up (NaN or Infinity) must not poison the weights: skip the update and say so.
    if (!Number.isFinite(lossValue) || !Number.isFinite(gradNorm)) {
      return { step: this.stepCount, loss: lossValue, lr, gradNorm, ms: now() - t0, diverged: true };
    }
    this.optimizer.step(this.model.parameters());
    this.stepCount++;
    return { step: this.stepCount, loss: lossValue, lr, gradNorm, ms: now() - t0 };
  }

  /** Mean cross-entropy (nats per token) on the fixed validation batches. */
  evalVal() {
    const o = this.opts;
    return noGrad(() => {
      let sum = 0;
      for (const { x, y } of this.valSet) sum += this.model.loss(x, y, o.batch, this.valT).item();
      return sum / this.valSet.length;
    });
  }

  /** Generate text after `prompt`. */
  sample(prompt, n, sampler = { temperature: 0.8 }, seed = 7) {
    let ids = this.tokenizer.encode(prompt);
    // An empty prompt, or one made only of characters the model never saw,
    // encodes to nothing: start from the first token of the training text instead.
    if (ids.length === 0) ids = this.train.subarray(0, 1);
    const out = noGrad(() => this.model.generate(ids, n, sampler, makeRng(seed), { useCache: true }));
    return this.tokenizer.decode(out);
  }
}

function now() {
  return (typeof performance !== 'undefined' ? performance : Date).now();
}
