// A copy of the worker's model on the page, for the Graph and Parameters panels. Tensors cannot cross the worker
// boundary, so the worker sends the weights as JSON (the same text a saved file holds) and the page rebuilds the model.

import { GPT, CharTokenizer, record } from '../../engine/index.js';

/** Ask the worker for its weights and build the model here. */
export async function fetchModelView(client) {
  const snap = await client.request({ type: 'snapshot' });
  return viewFromJson(snap.json, snap.step);
}

export function viewFromJson(json, step) {
  const file = JSON.parse(json);
  return { model: GPT.fromJSON(file), tokenizer: CharTokenizer.fromJSON(file.tokenizer), step, json, meta: file.meta || {} };
}

/**
 * One forward pass, the loss and the backward pass of the model on a short text, recorded on a tape.
 * Returns { tape, text, tokens, loss } or null when the text is too short to have an input and a target.
 */
export function buildTape(view, text, maxTokens = 8) {
  const { model, tokenizer } = view;
  let ids = tokenizer.encode(text);
  if (ids.length > maxTokens) ids = ids.subarray(0, maxTokens);
  if (ids.length < 2) return null;
  const input = ids.slice(0, ids.length - 1);
  const targets = ids.slice(1);
  model.zeroGrad();
  const { result, tape } = record(() => model.loss(input, targets, 1, input.length));
  result.backward();
  return { tape, text: tokenizer.decode(ids), tokens: Array.from(input, (i) => tokenizer.vocab[i]), loss: result.item() };
}

/** Rows of the parameter list: name, shape, count. */
export function listParameters(model) {
  return model.parameters().map(({ name, tensor }) => ({ name, shape: tensor.shape.slice(), count: tensor.size, tensor }));
}

/** Mean, spread (standard deviation) and largest absolute value of a table. */
export function tableStats(data) {
  let sum = 0;
  let max = 0;
  for (let i = 0; i < data.length; i++) { sum += data[i]; if (Math.abs(data[i]) > max) max = Math.abs(data[i]); }
  const mean = sum / (data.length || 1);
  let sq = 0;
  for (let i = 0; i < data.length; i++) sq += (data[i] - mean) ** 2;
  return { mean, std: Math.sqrt(sq / (data.length || 1)), max };
}

/** A table as rows and columns for a heatmap: the last dimension is the columns, a vector is one row. */
export function asMatrix(shape) {
  if (shape.length === 1) return { rows: 1, cols: shape[0] };
  return { rows: shape.slice(0, -1).reduce((a, b) => a * b, 1), cols: shape[shape.length - 1] };
}
