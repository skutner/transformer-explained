// The toy model of the step-through playground: its size, its tape, one training step, determinism and the step list.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  VOCAB, EXAMPLES, TOY_SIZES, buildToyModel, ToyTrainer, buildSteps, tableLabels, words,
} from '../docs/assets/js/model/toy-model.js';
import { tapeOps, isLeaf } from '../docs/assets/js/ui/graph/tape.js';

const POSITIONS = ['rope', 'learned'];

test('the toy model has the sizes of PLAN.md section 5 and about 200 numbers', () => {
  for (const positions of POSITIONS) {
    const model = buildToyModel({ positions });
    const c = model.config;
    assert.deepEqual([c.vocabSize, c.contextLength, c.dModel, c.nLayers, c.nHeads, c.mlpHidden], [6, 4, 4, 1, 2, 8]);
    assert.equal(c.norm, 'rmsnorm');
    assert.equal(c.positions, positions);
    // 220 with RoPE, 16 more for the learned position table
    assert.equal(model.paramCount(), positions === 'rope' ? 220 : 236);
  }
  assert.throws(() => buildToyModel({ positions: 'sinusoidal' }), /rope|learned/);
});

test('vocabulary and examples: "the cat sat on" -> "cat sat on the", and the window "sat on the mat"', () => {
  assert.deepEqual(Array.from(VOCAB), ['the', 'cat', 'sat', 'on', 'mat', '.']);
  assert.equal(EXAMPLES.length, 2);
  assert.deepEqual(words(EXAMPLES[0].input), ['the', 'cat', 'sat', 'on']);
  assert.deepEqual(words(EXAMPLES[0].target), ['cat', 'sat', 'on', 'the']);
  assert.deepEqual(words(EXAMPLES[1].input), ['sat', 'on', 'the', 'mat']);
  assert.deepEqual(words(EXAMPLES[1].target), ['on', 'the', 'mat', '.']);
  for (const e of EXAMPLES) assert.equal(e.input.length, TOY_SIZES.contextLength);
});

test('the tape has the module paths and operations the graph view relies on', () => {
  for (const positions of POSITIONS) {
    const trainer = new ToyTrainer({ positions });
    const { tape } = trainer.forward();
    const nodes = tape.nodes;
    const paths = new Set(nodes.map((n) => n.path));
    for (const p of ['wte', 'block0.norm1', 'block0.attn', 'block0.attn.q', 'block0.attn.k', 'block0.attn.v', 'block0.attn.o',
      'block0', 'block0.norm2', 'block0.mlp', 'block0.mlp.gate', 'block0.mlp.up', 'block0.mlp.down', 'norm_f', 'lm_head']) {
      assert.ok(paths.has(p), `${positions}: path ${p}`);
    }
    const params = nodes.filter((n) => n.op === 'param').map((n) => n.path).sort();
    const expected = ['wte.weight', 'block0.norm1.weight', 'block0.attn.q.weight', 'block0.attn.k.weight', 'block0.attn.v.weight',
      'block0.attn.o.weight', 'block0.norm2.weight', 'block0.mlp.gate.weight', 'block0.mlp.up.weight', 'block0.mlp.down.weight',
      'norm_f.weight', 'lm_head.weight', ...(positions === 'learned' ? ['wpe.weight'] : [])].sort();
    assert.deepEqual(params, expected);
    const ops = new Set(nodes.map((n) => n.op));
    for (const op of ['embedding', 'rmsnorm', 'matmul', 'reshape', 'permute', 'causalMask', 'softmax', 'silu', 'mul', 'add', 'crossEntropy']) {
      assert.ok(ops.has(op), `${positions}: op ${op}`);
    }
    assert.equal(ops.has('rope'), positions === 'rope');
    assert.equal(nodes.at(-1).op, 'crossEntropy');
    assert.equal(nodes.filter((n) => n.op === 'softmax').length, 1);
    // every input of a node appears before it, and the tape holds one input leaf for the token ids
    const seen = new Set();
    for (const n of nodes) { for (const i of n.inputs) assert.ok(seen.has(i)); seen.add(n.id); }
    assert.equal(nodes.filter((n) => n.op === 'input' && n.path === 'wte').length, 1);
    assert.deepEqual(nodes.find((n) => n.op === 'matmul' && n.path === 'lm_head').shape, [1, 4, 6]);
    assert.deepEqual(nodes.find((n) => n.op === 'softmax').shape, [1, 2, 4, 4]);
  }
});

test('one AdamW step lowers the loss on the example (both examples, both positions, three seeds)', () => {
  for (const positions of POSITIONS) {
    for (const ex of EXAMPLES) {
      for (const seed of [1, 2, 3]) {
        const trainer = new ToyTrainer({ positions, seed, example: ex.id });
        const before = trainer.evaluate();
        const trace = trainer.runCycle();
        assert.equal(trace.loss, before, 'the cycle reports the loss before its update');
        const after = trainer.evaluate();
        assert.ok(after < before, `${positions} ${ex.id} seed ${seed}: ${before} -> ${after}`);
        assert.ok(Number.isFinite(after));
      }
    }
  }
});

test('the first AdamW step moves every weight by lr * sign(gradient) (hand-computed), with decoupled weight decay', () => {
  const trainer = new ToyTrainer({ lr: 0.02, weightDecay: 0.01 });
  const trace = trainer.runCycle();
  let checked = 0;
  for (const u of trace.updates) {
    const decayed = u.shape.length >= 2; // matrices and embeddings are decayed, norm gains are not
    for (let i = 0; i < u.before.length; i++) {
      if (Math.abs(u.grad[i]) < 1e-5) continue; // the epsilon of Adam matters below this
      const shrink = decayed ? 1 - 0.02 * 0.01 : 1;
      const expected = u.before[i] * shrink - 0.02 * Math.sign(u.grad[i]);
      assert.ok(Math.abs(u.after[i] - expected) < 1e-4, `${u.name}[${i}]: ${u.after[i]} vs ${expected}`);
      checked++;
    }
  }
  assert.ok(checked > 100, `${checked} weights checked`);
});

test('the same seed gives the same run; another seed gives another one', () => {
  const run = (seed) => {
    const t = new ToyTrainer({ seed });
    t.train(5);
    return { losses: t.losses.slice(), wte: Array.from(t.model.wte.weight.data) };
  };
  assert.deepEqual(run(7), run(7));
  assert.notDeepEqual(run(7).losses, run(8).losses);
  // the traces too: node by node
  const a = new ToyTrainer({ seed: 3 }).runCycle();
  const b = new ToyTrainer({ seed: 3 }).runCycle();
  assert.deepEqual(a.tape.nodes.map((n) => [n.op, n.path, n.shape]), b.tape.nodes.map((n) => [n.op, n.path, n.shape]));
  assert.deepEqual(a.tape.nodes.map((n) => Array.from(n.tensor.data)), b.tape.nodes.map((n) => Array.from(n.tensor.data)));
});

test('a trace is an immutable record: later training does not change it', () => {
  const trainer = new ToyTrainer();
  const trace = trainer.runCycle();
  const copyOf = () => JSON.stringify([trace.tape.nodes.map((n) => [Array.from(n.tensor.data), n.tensor.grad && Array.from(n.tensor.grad)]), trace.updates.map((u) => [Array.from(u.before), Array.from(u.after)])]);
  const before = copyOf();
  trainer.train(10);
  assert.equal(copyOf(), before);
  assert.throws(() => { 'use strict'; trace.tape.nodes[0].tensor.data = null; }, TypeError);
  // the parameter nodes of the trace hold the weights as they were before the update, and the update holds the new ones
  const first = trace.updates[0];
  const node = trace.tape.nodes.find((n) => n.op === 'param' && n.path === first.name);
  assert.deepEqual(Array.from(node.tensor.data), Array.from(first.before));
  assert.notDeepEqual(Array.from(first.after), Array.from(first.before));
});

test('gradients in the trace: the loss has gradient 1 and parameter gradients match the update records', () => {
  const trace = new ToyTrainer().runCycle();
  const loss = trace.tape.nodes.find((n) => n.id === trace.lossNodeId);
  assert.deepEqual(Array.from(loss.tensor.grad), [1]);
  for (const u of trace.updates) {
    const node = trace.tape.nodes.find((n) => n.op === 'param' && n.path === u.name);
    assert.deepEqual(Array.from(node.tensor.grad), Array.from(u.grad));
    assert.ok(u.grad.some((g) => g !== 0), `${u.name} has a gradient`);
  }
  // probabilities: each row sums to 1, and the loss is the mean of -log p(target)
  const V = TOY_SIZES.vocabSize;
  let sum = 0;
  for (let t = 0; t < 4; t++) {
    let row = 0;
    for (let v = 0; v < V; v++) row += trace.probs[t * V + v];
    assert.ok(Math.abs(row - 1) < 1e-9);
    sum -= Math.log(trace.targetProb[t]);
  }
  assert.ok(Math.abs(sum / 4 - trace.loss) < 1e-5, `${sum / 4} vs ${trace.loss}`);
});

test('the step list: forward ops, the loss, the same ops backward, one update per parameter', () => {
  for (const positions of POSITIONS) {
    const trace = new ToyTrainer({ positions }).runCycle();
    const ops = tapeOps(trace.tape);
    const steps = buildSteps(trace);
    const phase = (p) => steps.filter((s) => s.phase === p);
    assert.equal(phase('forward').length, ops.length - 1);
    assert.equal(phase('loss').length, 1);
    assert.equal(phase('backward').length, ops.length);
    assert.equal(phase('update').length, trace.updates.length);
    assert.deepEqual(steps.map((s) => s.phase).filter((p, i, a) => a.indexOf(p) === i), ['forward', 'loss', 'backward', 'update']);
    assert.deepEqual(steps.map((s) => s.number), steps.map((_, i) => i));
    // indexes count in the same op list GraphView uses; backward runs from the last op to the first
    for (const s of [...phase('forward'), ...phase('loss'), ...phase('backward')]) assert.equal(ops[s.index].id, s.nodeId);
    assert.deepEqual(phase('backward').map((s) => s.index), ops.map((_, i) => ops.length - 1 - i));
    assert.equal(phase('loss')[0].index, ops.length - 1);
    for (const s of phase('update')) assert.ok(s.nodeId !== null && isLeaf(trace.tape.nodes.find((n) => n.id === s.nodeId)));
  }
});

test('training 50 steps makes the loss fall a long way; the learned-position variant works too', () => {
  for (const positions of POSITIONS) {
    const trainer = new ToyTrainer({ positions });
    const start = trainer.evaluate();
    const losses = trainer.train(50);
    assert.equal(losses.length, 50);
    assert.ok(losses.every(Number.isFinite));
    assert.ok(trainer.evaluate() < start / 3, `${positions}: ${start} -> ${trainer.evaluate()}`);
  }
});

test('tableLabels names rows after the input words and columns after the vocabulary', () => {
  const trainer = new ToyTrainer();
  const trace = trainer.runCycle();
  const byPath = (op, path) => trace.tape.nodes.find((n) => n.op === op && n.path === path);
  const ex = trace.example;
  const logits = byPath('matmul', 'lm_head');
  const l = tableLabels(logits, ex);
  assert.deepEqual(l.rowLabels, ['0:the', '1:cat', '2:sat', '3:on']);
  assert.deepEqual(l.colLabels, Array.from(VOCAB));
  const wte = byPath('param', 'wte.weight');
  assert.deepEqual(tableLabels(wte, ex).rowLabels, Array.from(VOCAB));
  const scores = trace.tape.nodes.find((n) => n.op === 'softmax');
  const s = tableLabels(scores, ex);
  assert.equal(s.rowLabels.length, 8);
  assert.equal(s.rowLabels[0], 'h0 0:the');
  assert.equal(s.rowLabels[5], 'h1 1:cat');
  assert.deepEqual(s.colLabels, ['0:the', '1:cat', '2:sat', '3:on']);
  // a [1,4,4] activation: the last axis is the width, not the tokens
  assert.deepEqual(tableLabels(byPath('rmsnorm', 'block0.norm1'), ex).colLabels, ['0', '1', '2', '3']);
});

test('restoreState returns to the start of a cycle, so the same cycle replays the same numbers', () => {
  const trainer = new ToyTrainer({ seed: 5 });
  trainer.train(3);
  const first = trainer.runCycle();
  trainer.train(4);
  trainer.restoreState(first.stateBefore);
  assert.equal(trainer.cycle, first.cycle - 1);
  assert.equal(trainer.losses.length, first.cycle - 1);
  const again = trainer.runCycle();
  assert.equal(again.loss, first.loss);
  assert.deepEqual(again.tape.nodes.map((n) => Array.from(n.tensor.data)), first.tape.nodes.map((n) => Array.from(n.tensor.data)));
  assert.deepEqual(again.updates.map((u) => Array.from(u.after)), first.updates.map((u) => Array.from(u.after)));
  // another example from the same starting point gives another loss, and the old record is still intact
  trainer.restoreState(first.stateBefore);
  trainer.setExample('mat');
  const other = trainer.runCycle();
  assert.notEqual(other.loss, first.loss);
  assert.deepEqual(Array.from(first.updates[0].before), Array.from(again.updates[0].before));
});
