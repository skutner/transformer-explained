// LoRA (low-rank adaptation). The base weights are frozen; for each chosen
// Linear layer a small trainable update  scale * (x A^T) B^T  is added to its
// output. Only A and B are trained, which is far fewer numbers than W.

import { makeRng } from './rng.js';
import { Linear, LoRAAdapter } from './nn.js';

/**
 * Freeze the model and attach adapters.
 * @param {GPT} model
 * @param {{rank?: number, alpha?: number, targets?: string[], rng?: object}} [options]
 *   targets are the ends of module paths, for example 'attn.q' matches
 *   block0.attn.q, block1.attn.q, ...
 * @returns {{ adapted: string[], trainable: number }}
 */
export function applyLoRA(model, { rank = 4, alpha = rank, targets = ['attn.q', 'attn.v'], rng = makeRng(1) } = {}) {
  if (model.loraConfig) throw new Error('applyLoRA: adapters are already attached (call mergeLoRA first)');
  // Find the layers first, so a bad target throws before anything is changed.
  const matches = model.namedModules().filter(({ name, module }) =>
    module instanceof Linear && targets.some((target) => name === target || name.endsWith(`.${target}`)));
  if (matches.length === 0) throw new Error(`applyLoRA: no layer matches ${targets.join(', ')}`);

  // Freeze every parameter that is currently trained, remembering which ones.
  model._frozenByLoRA = model.trainableParameters().map(({ tensor }) => tensor);
  for (const tensor of model._frozenByLoRA) tensor.requiresGrad = false;

  const adapted = [];
  for (const { name, module } of matches) {
    module.lora = new LoRAAdapter(module.inDim, module.outDim, rank, alpha, rng);
    module.lora.assignNames(`${name}.lora`);
    adapted.push(name);
  }
  model.loraConfig = { rank, alpha, targets: targets.slice() };
  return { adapted, trainable: model.paramCount({ trainableOnly: true }) };
}

/**
 * Fold the adapters into the base weights, W += scale * (B A)^T, remove them
 * and make the base weights trainable again. The model then computes the
 * same function as before, with no extra layers.
 */
export function mergeLoRA(model) {
  if (!model.loraConfig) throw new Error('mergeLoRA: no adapters attached');
  let merged = 0;
  for (const { module } of model.namedModules()) {
    if (!(module instanceof Linear) || module.lora === null) continue;
    const { A, B, scale, rank } = module.lora;
    const W = module.weight.data;
    const { inDim, outDim } = module;
    for (let i = 0; i < inDim; i++) {
      for (let r = 0; r < rank; r++) {
        const a = scale * A.data[r * inDim + i];
        for (let o = 0; o < outDim; o++) W[i * outDim + o] += a * B.data[o * rank + r];
      }
    }
    module.lora = null;
    merged++;
  }
  for (const tensor of model._frozenByLoRA) tensor.requiresGrad = true;
  model._frozenByLoRA = null;
  model.loraConfig = null;
  return merged;
}
