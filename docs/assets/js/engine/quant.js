// Weight quantization, simulated: numbers are rounded to a small integer grid
// and mapped back, so we can measure what the rounding costs in loss. (A real
// int4 deployment would also pack two numbers into one byte.)

import { config } from './config.js';
import { Tensor } from './tensor.js';

/**
 * Symmetric quantization with one scale per "channel": the numbers of a
 * channel share a scale = max|channel| / qmax, and are stored as integers q in
 * [-qmax, qmax], so that value ~ q * scale. qmax is 127 for 8 bits, 7 for 4.
 *
 * `axis` says which dimension has one scale per index:
 *   axis = -1 (default): one scale per COLUMN (index along the last dimension).
 *     A Linear weight is stored [in, out] and computes y = x W, so a column is
 *     one output channel. This is the usual per-channel scheme: each output
 *     keeps its own range, and one large weight does not coarsen the others.
 *   axis = 0: one scale per ROW. For an embedding [V, d] a row is the vector of
 *     one token, which is what that token's lookup reads (and, when the table
 *     is tied to the output head, one row is also one output logit's weights).
 * A 1-D tensor always gets a single scale.
 * @param {Tensor} t
 * @param {8|4} bits
 * @param {{axis?: 0 | -1}} [options]
 * @returns {{ q: Int8Array, scale: Float32Array, bits: number, axis: number, shape: number[], dequant: () => Tensor }}
 */
export function quantizeTensor(t, bits = 8, { axis = -1 } = {}) {
  if (bits !== 8 && bits !== 4) throw new Error('quantizeTensor: bits must be 8 or 4');
  if (axis !== 0 && axis !== -1) throw new Error('quantizeTensor: axis must be 0 (per row) or -1 (per column)');
  const qmax = bits === 8 ? 127 : 7;
  const cols = t.shape.length >= 1 ? t.shape[t.shape.length - 1] : 1;
  // The channel of element i: its row (the leading dimension) or its column.
  let channels, channelOf;
  if (t.shape.length < 2) {
    channels = 1;
    channelOf = () => 0;
  } else if (axis === 0) {
    channels = t.shape[0];
    const perRow = t.size / channels;
    channelOf = (i) => Math.floor(i / perRow);
  } else {
    channels = cols;
    channelOf = (i) => i % cols;
  }
  const maxAbs = new Float64Array(channels);
  for (let i = 0; i < t.size; i++) {
    const c = channelOf(i);
    maxAbs[c] = Math.max(maxAbs[c], Math.abs(t.data[i]));
  }
  // The scale is stored as float32 and that same number is used to quantize,
  // so that dequantizing is exactly the inverse mapping.
  const scale = new Float32Array(channels);
  for (let c = 0; c < channels; c++) scale[c] = maxAbs[c] === 0 ? 1 : maxAbs[c] / qmax;
  const q = new Int8Array(t.size);
  for (let i = 0; i < t.size; i++) q[i] = Math.round(t.data[i] / scale[channelOf(i)]);
  const shape = t.shape.slice();
  const dequant = () => {
    const data = new config.ArrayType(q.length);
    for (let i = 0; i < q.length; i++) data[i] = q[i] * scale[channelOf(i)];
    return new Tensor(data, shape.slice());
  };
  return { q, scale, bits, axis, shape, dequant };
}

/**
 * A copy of the model whose weight matrices (2 or more dimensions: linear
 * layers and embeddings) have been through a quantize/dequantize round trip.
 * Linear weights get one scale per output channel (per column); the embedding
 * tables (wte, wpe) get one scale per row, one per token vector.
 * Norm gains and biases stay in full precision. The copy has a `quantization`
 * property with the bits and the memory the weights would need.
 */
export function quantizeModel(model, bits = 8) {
  const copy = model.clone();
  let quantizedValues = 0, otherValues = 0;
  for (const { name, tensor } of copy.parameters()) {
    if (tensor.shape.length < 2) { otherValues += tensor.size; continue; }
    const isEmbedding = name === 'wte.weight' || name === 'wpe.weight';
    tensor.data.set(quantizeTensor(tensor, bits, { axis: isEmbedding ? 0 : -1 }).dequant().data);
    quantizedValues += tensor.size;
  }
  copy.quantization = {
    bits,
    quantizedValues,
    bytesFloat32: (quantizedValues + otherValues) * 4,
    bytesQuantized: Math.ceil((quantizedValues * bits) / 8) + otherValues * 4,
  };
  return copy;
}
