// Chapter 10: the toy model's forward pass and backward pass on one example, for the graph view and for the prose
// numbers. DOM-free.
//
// One model state: the model is never updated here (no optimizer step), so the tape, its gradients, the finite
// differences of the next widget and every number of the prose describe the same weights.

import { ToyTrainer, TOY_SIZES, VOCAB, words } from '../../model/toy-model.js';
import { snapshotTape, tapeOps, isLeaf } from '../../ui/graph/tape.js';

/** The toy model on its first example ("the cat sat on" -> "cat sat on the"), forward and backward. */
export function toyRun(options = {}) {
  const trainer = new ToyTrainer(options);
  const { loss, tape, ex } = trainer.forward();
  trainer.model.zeroGrad(); // leaf gradients accumulate across backward() calls
  loss.backward();
  const frozen = snapshotTape(tape);
  const ops = tapeOps(tape);
  const params = trainer.model.parameters();
  return {
    trainer, loss, tape, frozen, ex, ops,
    lossValue: loss.item(),
    nOps: ops.length,
    nParamTensors: params.length,
    nParamNumbers: trainer.model.paramCount(),
    words: words(ex.input),
    targets: words(ex.target),
  };
}

/**
 * The order in which the engine's backward() visits the operations, found by wrapping every backward closure for one
 * extra backward pass. Returns ids in the order they ran.
 */
export function engineBackwardOrder(run) {
  const log = [];
  const wrapped = [];
  for (const n of run.tape.nodes) {
    const t = n.tensor;
    if (typeof t._backward === 'function') {
      const original = t._backward;
      t._backward = () => { log.push(n.id); original(); };
      wrapped.push([t, original]);
    }
  }
  try {
    run.trainer.model.zeroGrad();
    run.loss.backward();
  } finally {
    for (const [t, original] of wrapped) t._backward = original;
  }
  return log;
}

/** True when every operation comes after all the operations that use its output (the only rule a backward order needs). */
export function isValidBackwardOrder(tape, order) {
  const pos = new Map(order.map((id, i) => [id, i]));
  for (const n of tape.nodes) {
    if (!pos.has(n.id)) continue;
    for (const input of n.inputs) if (pos.has(input) && pos.get(input) < pos.get(n.id)) return false;
  }
  return true;
}

/**
 * Nodes that several operations use, with the operations that use them. In a backward order each of those operations
 * adds its contribution to the node's gradient when it runs, so the order of the users is the order of the additions.
 * Returns [{ id, users: [op ids in the order they run] }] for every node with at least two different users.
 */
export function contributionOrders(run, order) {
  const pos = new Map(order.map((id, i) => [id, i]));
  const users = new Map();
  for (const n of run.ops) for (const input of n.inputs) {
    if (!users.has(input)) users.set(input, new Set());
    users.get(input).add(n.id);
  }
  const out = [];
  for (const [id, set] of users) if (set.size >= 2) out.push({ id, users: [...set].sort((a, b) => pos.get(a) - pos.get(b)) });
  return out;
}

/** True when every node with several users gets its contributions in the same relative order under both orders. */
export function sameContributionOrder(run, orderA, orderB) {
  const a = contributionOrders(run, orderA), b = contributionOrders(run, orderB);
  return a.length === b.length && a.every((x, i) => x.id === b[i].id && x.users.join() === b[i].users.join());
}

/** Run the backward pass in the reverse of the recording order (the order the graph view animates) and return the leaf gradients. */
export function gradsInReverseTapeOrder(run) {
  const ops = tapeOps(run.tape);
  const params = run.trainer.model.parameters();
  // fresh gradients: operations start from nothing, parameters from zero
  for (const n of run.tape.nodes) if (n.tensor._backward) n.tensor.grad = null;
  run.trainer.model.zeroGrad();
  run.loss.ensureGrad().fill(1);
  for (let i = ops.length - 1; i >= 0; i--) if (ops[i].tensor._backward) ops[i].tensor._backward();
  return params.map(({ name, tensor }) => ({ name, grad: Float64Array.from(tensor.grad) }));
}

/** The gradients the engine's own backward() leaves on the parameters. */
export function engineGrads(run) {
  run.trainer.model.zeroGrad();
  run.loss.backward();
  return run.trainer.model.parameters().map(({ name, tensor }) => ({ name, grad: Float64Array.from(tensor.grad) }));
}

/**
 * Multiply-adds of the matrix products: one per output element per summed term (m·k·n for each product), once for
 * the forward pass, and once for each input that needs a gradient in the backward pass (dA and dB are each as big
 * as the forward product). Counted from the tape's shapes, not measured.
 */
export function matmulCounts(run) {
  let forward = 0, backward = 0, products = 0;
  for (const n of run.tape.nodes) {
    if (n.op !== 'matmul') continue;
    const [a, b] = n.inputs.map((id) => run.tape.nodes.find((x) => x.id === id));
    const k = a.shape[a.shape.length - 1];
    const outSize = n.shape.reduce((p, v) => p * v, 1);
    const mults = outSize * k;
    forward += mults;
    products++;
    if (a.tensor.requiresGrad) backward += mults;
    if (b.tensor.requiresGrad) backward += mults;
  }
  return { forward, backward, products };
}

/** Tokens the toy example refers to, for the prose. */
export const toyWords = () => VOCAB.slice();
export { TOY_SIZES, isLeaf };
