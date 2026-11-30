// Chapter 6 helpers, no DOM: the MLP of the demo model on the running example.
// The page shows the real tensors: the vector that goes into the MLP of a block is read from the engine's tape
// (the input of the block's gate matmul), and the whole MLP is then redone step by step with the engine's own ops
// so that every stage can be shown, and compared with the module's own forward().

import { record, noGrad, tensor, matmul, mul, silu } from '../../engine/index.js';

export const RUNNING = { en: 'The cat sat on the mat.' };

const rowsOf = (t) => {
  const [, T, d] = t.shape.length === 3 ? t.shape : [1, ...t.shape];
  return Array.from({ length: T }, (_, i) => Float64Array.from(t.data.subarray(i * d, (i + 1) * d)));
};

/**
 * Run the model on `ids` once with the tape on and pull out, for every block, the vector that enters the MLP
 * (the output of the second norm), the output of the MLP, and the residual stream before and after the MLP.
 */
export function mlpTape(model, ids) {
  const { tape } = record(() => model.forward(ids, 1, ids.length));
  const byId = new Map(tape.nodes.map((n) => [n.id, n]));
  return model.blocks.map((_, b) => {
    const gate = tape.nodes.find((n) => n.path === `block${b}.mlp.gate` && n.op === 'matmul');
    const down = tape.nodes.find((n) => n.path === `block${b}.mlp.down` && n.op === 'matmul');
    const after = tape.nodes.find((n) => n.path === `block${b}` && n.op === 'add' && n.inputs.includes(down.id));
    if (!gate || !down || !after) throw new Error(`ch06: the tape has no MLP nodes for block ${b}`);
    const before = byId.get(after.inputs.find((id) => id !== down.id));
    return {
      input: rowsOf(byId.get(gate.inputs[0]).tensor), // after the norm: what the MLP reads
      output: rowsOf(down.tensor), // what the MLP writes
      before: rowsOf(before.tensor), // residual stream, before the MLP adds its part
      after: rowsOf(after.tensor), // and after
    };
  });
}

/**
 * The MLP of one block on one vector, one stage at a time. The stages are the ones of
 * SwiGLU(x) = (SiLU(x W1) * (x W3)) W2, where W1 is the engine's `gate`, W3 its `up` and W2 its `down`.
 */
export function mlpStages(block, x) {
  const { mlp } = block;
  return noGrad(() => {
    const xt = tensor(Float32Array.from(x), [1, x.length]);
    const gate = matmul(xt, mlp.gate.weight); // x W1
    const act = silu(gate); // SiLU(x W1)
    const up = matmul(xt, mlp.up.weight); // x W3
    const hidden = mul(act, up); // element by element
    const out = matmul(hidden, mlp.down.weight); // W2
    const f = (t) => Float64Array.from(t.data);
    return { x: Float64Array.from(x), gate: f(gate), act: f(act), up: f(up), hidden: f(hidden), out: f(out) };
  });
}

/** The module's own forward() on the same row, as the reference. */
export function mlpReference(block, x) {
  return noGrad(() => Float64Array.from(block.mlp.forward(tensor(Float32Array.from(x), [1, x.length])).data));
}

/** Largest difference between two equally long arrays. */
export const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

/** Parameter counts of the demo model: the MLP and the attention of one block, a whole block, and the whole model. */
export function paramCounts(model) {
  const block = model.blocks[0];
  const mlp = block.mlp.paramCount();
  const attn = block.attn.paramCount();
  return { mlp, attn, block: block.paramCount(), total: model.paramCount(), mlpShareOfBlock: mlp / (mlp + attn) };
}
