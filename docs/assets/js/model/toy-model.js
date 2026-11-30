// The toy model of the step-through playground (PLAN.md section 5): six word tokens, a context of four, width 4, one
// layer with two heads of width 2, an MLP of width 8, RMSNorm and, optionally, RoPE. About 220 numbers in all, so every
// one of them can be shown on screen. DOM-free: Node tests and later chapters import it.
//
//   const trainer = new ToyTrainer({ seed: 1, positions: 'rope', lr: 0.02 });
//   const trace = trainer.runCycle();      // forward, loss, backward and one AdamW step, as an immutable record
//   const steps = buildSteps(trace);       // [{ phase: 'forward' | 'loss' | 'backward' | 'update', ... }]
//   trainer.train(50);                      // fifty more cycles, returns their losses

import { GPT, ARCH, AdamW, record } from '../engine/index.js';
import { isLeaf, snapshotTape, tapeOps, matrixDims, rowIndex } from '../ui/graph/tape.js';

/** Lowercase on purpose: "The" and "the" are one token here, to keep the table tiny. */
export const VOCAB = Object.freeze(['the', 'cat', 'sat', 'on', 'mat', '.']);

/** Two training examples: the input window and, for every position, the token that comes next. */
export const EXAMPLES = Object.freeze([
  Object.freeze({ id: 'cat', input: Object.freeze([0, 1, 2, 3]), target: Object.freeze([1, 2, 3, 0]) }), // the cat sat on | cat sat on the
  Object.freeze({ id: 'mat', input: Object.freeze([2, 3, 0, 4]), target: Object.freeze([3, 0, 4, 5]) }), // sat on the mat | on the mat .
]);

export const TOY_SIZES = Object.freeze({
  vocabSize: 6, contextLength: 4, dModel: 4, nLayers: 1, nHeads: 2, nKVHeads: 2, mlpHidden: 8,
});

// initStd 0.4 instead of the usual 0.02: with 0.02 every weight rounds to 0.0 or 0.02 on screen and the page shows
// nothing to read. The loss starts near ln 6 = 1.8 either way.
export const TOY_DEFAULTS = Object.freeze({ seed: 1, positions: 'rope', lr: 0.02, weightDecay: 0.01, initStd: 0.4, example: 'cat' });

export const exampleById = (id) => EXAMPLES.find((e) => e.id === id) || EXAMPLES[0];

/** Words of a list of token ids. */
export const words = (ids) => Array.from(ids, (i) => VOCAB[i]);

/** The model: ARCH.modern (RMSNorm, pre-norm, SwiGLU, no bias) at toy sizes, seeded. positions: 'rope' | 'learned'. */
export function buildToyModel({ seed = TOY_DEFAULTS.seed, positions = TOY_DEFAULTS.positions, initStd = TOY_DEFAULTS.initStd } = {}) {
  if (positions !== 'rope' && positions !== 'learned') throw new Error(`toy model: positions must be 'rope' or 'learned', got ${positions}`);
  return new GPT({ ...ARCH.modern, ...TOY_SIZES, positions, seed, initStd });
}

const softmaxRow = (row) => {
  const max = Math.max(...row);
  const e = Array.from(row, (v) => Math.exp(v - max));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
};

/**
 * Holds the model and the optimizer. runCycle() does one whole training step and returns what the page shows.
 * The engine reuses every parameter's arrays in place, so the trace holds copies; stepping back and forth through a
 * trace never touches the model.
 */
export class ToyTrainer {
  constructor(options = {}) {
    this.reset(options);
  }

  /** Start over with a fresh model. Options not given keep their previous value (or the default). */
  reset(options = {}) {
    this.options = { ...TOY_DEFAULTS, ...(this.options || {}), ...options };
    const { seed, positions, initStd, lr, weightDecay } = this.options;
    this.model = buildToyModel({ seed, positions, initStd });
    this.optimizer = new AdamW({ lr, weightDecay });
    this.cycle = 0; // cycles done so far
    this.losses = []; // loss of every cycle, before its update
  }

  setLearningRate(lr) {
    this.options.lr = lr;
    this.optimizer.lr = lr;
  }

  setExample(id) {
    this.options.example = exampleById(id).id;
  }

  get example() {
    return exampleById(this.options.example);
  }

  /** Forward pass with the loss, recorded on a tape. Does not change the model. */
  forward() {
    const ex = this.example;
    const ids = Int32Array.from(ex.input);
    const targets = Int32Array.from(ex.target);
    const { result, tape } = record(() => this.model.loss(ids, targets, 1, ids.length));
    return { loss: result, tape, ex };
  }

  /**
   * One training cycle: forward, loss, backward, then one AdamW step on the model.
   * @param {{ snapshot?: boolean }} [options] snapshot: false skips the copies (used by train()).
   */
  runCycle({ snapshot = true } = {}) {
    const stateBefore = snapshot ? this.saveState() : null;
    const { loss, tape, ex } = this.forward();
    this.model.zeroGrad();
    loss.backward();
    const lossValue = loss.item();
    const frozen = snapshot ? snapshotTape(tape) : null;
    const params = this.model.parameters();
    const before = snapshot ? params.map(({ tensor }) => Float64Array.from(tensor.data)) : null;
    const grads = snapshot ? params.map(({ tensor }) => Float64Array.from(tensor.grad)) : null;
    this.optimizer.step(params);
    this.losses.push(lossValue);
    this.cycle++;
    if (!snapshot) return lossValue;

    const logitsNode = tape.nodes.find((n) => n.op === 'matmul' && n.path === 'lm_head');
    const V = TOY_SIZES.vocabSize;
    const T = ex.input.length;
    const probs = new Float64Array(T * V);
    for (let t = 0; t < T; t++) probs.set(softmaxRow(logitsNode.tensor.data.subarray(t * V, (t + 1) * V)), t * V);
    const targetProb = Array.from(ex.target, (tok, t) => probs[t * V + tok]);

    return {
      cycle: this.cycle, // 1 for the first cycle
      stateBefore, // for restoreState(): the model as it was when this cycle began
      options: { ...this.options },
      example: ex,
      loss: lossValue,
      lossNodeId: tape.nodes.find((n) => n.op === 'crossEntropy').id,
      logitsNodeId: logitsNode.id,
      probs,
      targetProb,
      tape: frozen,
      updates: params.map(({ name, tensor }, i) => ({
        name, shape: tensor.shape.slice(), before: before[i], grad: grads[i], after: Float64Array.from(tensor.data),
        lr: this.optimizer.lr, weightDecay: this.optimizer.weightDecay, step: this.optimizer.t,
      })),
    };
  }

  /** n cycles without records. Returns their losses. */
  train(n) {
    const out = [];
    for (let i = 0; i < n; i++) out.push(this.runCycle({ snapshot: false }));
    return out;
  }

  /** A copy of everything a cycle changes: the weights, AdamW's running averages and the counters. */
  saveState() {
    const adam = new Map();
    for (const { name, tensor } of this.model.parameters()) {
      const st = this.optimizer.state.get(tensor);
      if (st) adam.set(name, { m: st.m.slice(), v: st.v.slice(), t: st.t });
    }
    return { weights: this.model.stateDict(), adam, t: this.optimizer.t, cycle: this.cycle, lossCount: this.losses.length };
  }

  /** Go back to a state from saveState(): the same weights and optimizer, so the same cycle replays the same numbers. */
  restoreState(state) {
    this.model.loadStateDict(state.weights);
    this.optimizer.state.clear();
    for (const { name, tensor } of this.model.parameters()) {
      const st = state.adam.get(name);
      if (st) this.optimizer.state.set(tensor, { m: st.m.slice(), v: st.v.slice(), t: st.t });
    }
    this.optimizer.t = state.t;
    this.cycle = state.cycle;
    this.losses.length = state.lossCount;
  }

  /** Loss on the current example with the current weights, no update (does not count as a cycle). */
  evaluate() {
    const { loss } = this.forward();
    return loss.item();
  }
}

/**
 * The step list of a trace: every operation of the forward pass, the loss, the same operations in reverse order for the
 * backward pass (the engine's own backward() visits them in another, equally valid order: an operation after everything
 * that used its output), and one step per parameter for the update. `index` of a forward or backward step counts in tapeOps(tape),
 * the same list GraphView.showForward and showBackward use.
 */
export function buildSteps(trace) {
  const ops = tapeOps(trace.tape);
  const lossIdx = ops.findIndex((n) => n.id === trace.lossNodeId);
  const steps = [];
  ops.forEach((node, i) => {
    if (i === lossIdx) return;
    steps.push({ phase: 'forward', nodeId: node.id, index: i });
  });
  steps.push({ phase: 'loss', nodeId: trace.lossNodeId, index: lossIdx });
  for (let i = ops.length - 1; i >= 0; i--) steps.push({ phase: 'backward', nodeId: ops[i].id, index: i });
  trace.updates.forEach((u, k) => {
    const leaf = trace.tape.nodes.find((n) => isLeaf(n) && n.op === 'param' && n.path === u.name);
    steps.push({ phase: 'update', nodeId: leaf ? leaf.id : null, update: k, name: u.name });
  });
  return steps.map((s, i) => ({ ...s, number: i }));
}

/**
 * Row and column labels for the table of a node's tensor. The toy knows what its axes mean: positions carry the input
 * words, the vocabulary axis the six tokens, the heads are h0 and h1. (A width of 4 is also the context length, so the
 * last axis counts as "tokens" only for the attention tensors, which have four dimensions.)
 * @returns {{ rowLabels: string[], colLabels: string[] }}
 */
export function tableLabels(node, example) {
  const { shape } = node;
  const T = example.input.length;
  const inputWords = words(example.input);
  const { rows, cols } = matrixDims(shape);
  const rowLabels = [];
  for (let r = 0; r < rows; r++) {
    if (shape.length <= 1) { rowLabels.push(''); continue; }
    if (shape.length === 2) {
      if (node.op === 'param') rowLabels.push(shape[0] === TOY_SIZES.vocabSize ? VOCAB[r] : String(r));
      else rowLabels.push(shape[0] === T ? `${r}:${inputWords[r]}` : String(r));
      continue;
    }
    const idx = rowIndex(shape, r);
    const parts = [];
    idx.forEach((v, d) => {
      const size = shape[d];
      if (d === 0 && size === 1) return; // the batch dimension
      if (d === idx.length - 1 && size === T) parts.push(`${v}:${inputWords[v]}`);
      else if (size === TOY_SIZES.nHeads && shape.length === 4 && d === 1) parts.push(`h${v}`);
      else parts.push(String(v));
    });
    rowLabels.push(parts.join(' '));
  }
  let colLabels;
  if (cols === TOY_SIZES.vocabSize && node.op !== 'param') colLabels = VOCAB.slice();
  else if (cols === TOY_SIZES.vocabSize) colLabels = node.path === 'lm_head.weight' ? VOCAB.slice() : Array.from({ length: cols }, (_, i) => String(i));
  else if (cols === T && shape.length === 4) colLabels = inputWords.map((w, i) => `${i}:${w}`);
  else colLabels = Array.from({ length: cols }, (_, i) => String(i));
  return { rowLabels, colLabels };
}
