// A compact file format for shipping trained weights with the site:
//   <name>.json  manifest: format, model config, tokenizer, tensor list (name, shape, offset)
//   <name>.bin   all weights, little-endian float16, in manifest order
// float16 halves the size of float32. The demo model loses nothing visible by it
// (test/demo-model.test.mjs checks the predictions after the round trip).
// DOM-free: used by the Node training tool and by pages (via fetch).

import { GPT } from '../engine/nn.js';
import { BPETokenizer, CharTokenizer } from '../engine/tokenizer.js';

export const FORMAT = 'te-model-1';

// ---- float16 <-> float32 (round to nearest even; subnormals, ±Infinity, NaN) ----
const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

export function toHalfBits(value) {
  f32[0] = value;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);        // Inf / NaN
  let e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;                                // overflow → Inf
  if (e <= 0) {                                                       // subnormal or zero
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    let half = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    if (rem > mid || (rem === mid && (half & 1))) half++;
    return sign | half;
  }
  let half = sign | (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (half & 1))) half++;        // may carry into exponent: correct
  return half;
}

export function fromHalfBits(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sign * mant * 2 ** -24;
  if (exp === 0x1f) return mant ? NaN : sign * Infinity;
  return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}

/** Serialize a model and its tokenizer. Returns { manifest, bin: Uint8Array }. */
export function encodeModel(model, tokenizer, meta = {}) {
  const params = model.parameters();
  let count = 0;
  for (const { tensor } of params) count += tensor.data.length;
  const bin = new Uint8Array(count * 2);
  const view = new DataView(bin.buffer);
  const tensors = [];
  let offset = 0;
  for (const { name, tensor } of params) {
    tensors.push({ name, shape: tensor.shape.slice(), offset, length: tensor.data.length });
    for (let i = 0; i < tensor.data.length; i++) view.setUint16((offset + i) * 2, toHalfBits(tensor.data[i]), true);
    offset += tensor.data.length;
  }
  const manifest = {
    format: FORMAT,
    dtype: 'float16',
    config: model.config,
    tokenizer: { kind: tokenizer instanceof BPETokenizer ? 'bpe' : 'char', data: tokenizer.toJSON() },
    tensors,
    params: count,
    meta,
  };
  return { manifest, bin };
}

/** Rebuild { model, tokenizer } from a manifest and the binary weights. */
export function decodeModel(manifest, binBytes) {
  if (manifest.format !== FORMAT) throw new Error(`unknown model format ${manifest.format}`);
  const bytes = binBytes instanceof Uint8Array ? binBytes : new Uint8Array(binBytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const model = new GPT(manifest.config);
  const byName = new Map(model.parameters().map((p) => [p.name, p.tensor]));
  for (const t of manifest.tensors) {
    const tensor = byName.get(t.name);
    if (!tensor) throw new Error(`model has no parameter ${t.name}`);
    if (tensor.data.length !== t.length) throw new Error(`size mismatch for ${t.name}`);
    for (let i = 0; i < t.length; i++) tensor.data[i] = fromHalfBits(view.getUint16((t.offset + i) * 2, true));
  }
  const tk = manifest.tokenizer;
  const tokenizer = tk.kind === 'bpe' ? BPETokenizer.fromJSON(tk.data) : CharTokenizer.fromJSON(tk.data);
  return { model, tokenizer };
}

/** Browser/worker loader: fetch `<base>.json` and `<base>.bin` (relative URLs). */
export async function loadModel(baseUrl) {
  const [mres, bres] = await Promise.all([fetch(`${baseUrl}.json`), fetch(`${baseUrl}.bin`)]);
  if (!mres.ok || !bres.ok) throw new Error(`could not load model ${baseUrl}`);
  const manifest = await mres.json();
  const bin = new Uint8Array(await bres.arrayBuffer());
  return { ...decodeModel(manifest, bin), manifest };
}
