// Neural-network building blocks: Module, Embedding, Linear, norms, Attention,
// MLP, Block and the GPT model, plus the three architecture presets.
//
// Conventions
//   * A Linear layer stores its weight as [in, out] and computes y = x @ W (+ b).
//   * Every parameter is a Tensor with op === 'param'. A Module finds its own
//     parameters and its child modules by looking at its properties, so a new
//     layer only has to assign them in its constructor.
//   * forward calls go through module.apply(...), which wraps the call in
//     scope(<name>) so every tensor on the tape gets a path such as
//     "block0.attn.q" or "lm_head".

import { makeRng } from './rng.js';
import { Tensor, scope, noGrad, zeros, ones, randn, sizeOf } from './tensor.js';
import {
  add, mul, matmul, transpose, reshape, permute, concat, mulScalar, softmax, causalMask,
  embedding, rmsnorm, layernorm, rope, repeatKV, crossEntropy, gelu, relu, silu,
} from './ops.js';
import { sample as sampleToken, greedy } from './sampling.js';
import { float32ToBase64, base64ToFloat32 } from './base64.js';
import { applyLoRA } from './lora.js';

const join = (prefix, name) => (prefix === '' ? name : `${prefix}.${name}`);

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

export class Module {
  constructor() {
    this.localName = ''; // last part of the module path, set by assignNames()
    this.pathName = '';
  }

  /** [name, tensor] for the parameters held directly by this module. */
  ownParams() {
    return Object.entries(this).filter(([, v]) => v instanceof Tensor && v.op === 'param');
  }

  /** [name, module] for the child modules. */
  children() {
    return Object.entries(this).filter(([k, v]) => v instanceof Module && !k.startsWith('_'));
  }

  /** Every module below this one (and this one) with its path. */
  namedModules(prefix = '') {
    const out = [{ name: prefix, module: this }];
    for (const [name, child] of this.children()) out.push(...child.namedModules(join(prefix, name)));
    return out;
  }

  /** @returns {{name: string, tensor: Tensor}[]} all parameters, frozen ones included */
  parameters(prefix = '') {
    const out = this.ownParams().map(([name, tensor]) => ({ name: join(prefix, name), tensor }));
    for (const [name, child] of this.children()) out.push(...child.parameters(join(prefix, name)));
    return out;
  }

  /** The same parameters as an object: { name: tensor }. */
  namedParameters() {
    const out = {};
    for (const { name, tensor } of this.parameters()) out[name] = tensor;
    return out;
  }

  /** Only the parameters that are being trained (not frozen by LoRA). */
  trainableParameters() {
    return this.parameters().filter(({ tensor }) => tensor.requiresGrad);
  }

  paramCount({ trainableOnly = false } = {}) {
    const list = trainableOnly ? this.trainableParameters() : this.parameters();
    return list.reduce((total, { tensor }) => total + tensor.size, 0);
  }

  zeroGrad() {
    for (const { tensor } of this.parameters()) tensor.zeroGrad();
  }

  /** Copy of all weights: { name: { shape, data } }. */
  stateDict() {
    const out = {};
    for (const { name, tensor } of this.parameters()) {
      out[name] = { shape: tensor.shape.slice(), data: tensor.data.slice() };
    }
    return out;
  }

  loadStateDict(state) {
    for (const { name, tensor } of this.parameters()) {
      const entry = state[name];
      if (!entry) throw new Error(`loadStateDict: missing weight "${name}"`);
      if (sizeOf(entry.shape) !== tensor.size) throw new Error(`loadStateDict: wrong size for "${name}"`);
      tensor.data.set(entry.data);
    }
  }

  /** Name every module and parameter after its place in the tree. */
  assignNames(prefix = '') {
    this.pathName = prefix;
    this.localName = prefix.split('.').pop();
    for (const [name, tensor] of this.ownParams()) tensor.path = join(prefix, name);
    for (const [name, child] of this.children()) child.assignNames(join(prefix, name));
  }

  /** Call forward() inside scope(<this module's name>). */
  apply(...args) {
    if (this.localName === '') return this.forward(...args);
    return scope(this.localName, () => this.forward(...args));
  }
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

export class Embedding extends Module {
  constructor(numEmbeddings, dim, { rng = makeRng(1), std = 0.02 } = {}) {
    super();
    this.weight = randn([numEmbeddings, dim], rng, std, { requiresGrad: true });
  }
  /** ids: Int32Array, idsShape: shape of the id grid. */
  forward(ids, idsShape) {
    return embedding(this.weight, ids, idsShape);
  }
}

/** y = x W (+ b), with an optional LoRA adapter added by applyLoRA(). */
export class Linear extends Module {
  constructor(inDim, outDim, { bias = false, rng = makeRng(1), std = 0.02 } = {}) {
    super();
    this.inDim = inDim;
    this.outDim = outDim;
    this.weight = randn([inDim, outDim], rng, std, { requiresGrad: true });
    this.bias = bias ? zeros([outDim], { requiresGrad: true }) : null;
    this.lora = null; // a LoRAAdapter once applyLoRA() has run
  }
  forward(x) {
    let y = matmul(x, this.weight);
    if (this.lora !== null) y = add(y, this.lora.forward(x));
    if (this.bias !== null) y = add(y, this.bias);
    return y;
  }
}

/**
 * LoRA adapter for one Linear layer: a low-rank update  scale * (x A^T) B^T
 * with A [rank, in] (small random) and B [out, rank] (zeros, so the adapter
 * starts as "no change"). scale = alpha / rank.
 */
export class LoRAAdapter extends Module {
  constructor(inDim, outDim, rank, alpha, rng) {
    super();
    this.rank = rank;
    this.scale = alpha / rank;
    this.A = randn([rank, inDim], rng, 1 / Math.sqrt(inDim), { requiresGrad: true });
    this.B = zeros([outDim, rank], { requiresGrad: true });
  }
  forward(x) {
    const down = matmul(x, transpose(this.A, 0, 1)); // [..., rank]
    const up = matmul(down, transpose(this.B, 0, 1)); // [..., out]
    return mulScalar(up, this.scale);
  }
}

export class RMSNorm extends Module {
  constructor(dim, eps = 1e-5) {
    super();
    this.weight = ones([dim], { requiresGrad: true });
    this.eps = eps;
  }
  forward(x) {
    return rmsnorm(x, this.weight, this.eps);
  }
}

export class LayerNorm extends Module {
  constructor(dim, eps = 1e-5) {
    super();
    this.weight = ones([dim], { requiresGrad: true });
    this.bias = zeros([dim], { requiresGrad: true });
    this.eps = eps;
  }
  forward(x) {
    return layernorm(x, this.weight, this.bias, this.eps);
  }
}

// ---------------------------------------------------------------------------
// Configuration and presets
// ---------------------------------------------------------------------------

/**
 * Architecture presets. Each is a PARTIAL config: merge it over your sizes,
 * for example  new GPT({ ...ARCH.modern, vocabSize: 60, dModel: 64 }).
 * nKVHeads: null means "same as nHeads" (full multi-head attention).
 */
export const ARCH = {
  // The decoder side of Vaswani et al. 2017 ("Attention is all you need").
  original2017: {
    norm: 'layernorm', normPlacement: 'post', positions: 'sinusoidal', mlp: 'relu',
    nKVHeads: null, bias: true,
    tieEmbeddings: true, // section 3.4: one weight matrix is shared by the embedding and the pre-softmax output
    embedScale: 'sqrt', // section 3.4 of the paper: token embeddings are multiplied by sqrt(dModel)
  },
  // GPT-2: pre-norm, learned positions, GELU, tied input/output embeddings.
  gpt2: {
    norm: 'layernorm', normPlacement: 'pre', positions: 'learned', mlp: 'gelu',
    nKVHeads: null, bias: true, tieEmbeddings: true, embedScale: 1,
  },
  // A Llama-style model: RMSNorm, RoPE, SwiGLU, grouped-query attention (2 KV heads).
  modern: {
    norm: 'rmsnorm', normPlacement: 'pre', positions: 'rope', mlp: 'swiglu',
    nKVHeads: 2, bias: false, tieEmbeddings: false, embedScale: 1,
  },
};

const DEFAULT_CONFIG = {
  vocabSize: 256, contextLength: 64, dModel: 64, nLayers: 2, nHeads: 4,
  nKVHeads: null, mlpHidden: null, mlp: 'gelu', norm: 'layernorm', normPlacement: 'pre',
  positions: 'learned', ropeBase: 10000, tieEmbeddings: false, bias: false,
  initStd: 0.02, seed: 1, normEps: 1e-5, embedScale: 1,
};

/** Fill in defaults and check that the numbers fit together. */
export function resolveConfig(cfg = {}) {
  const c = { ...DEFAULT_CONFIG };
  for (const [key, value] of Object.entries(cfg)) if (value !== undefined) c[key] = value;
  if (c.nKVHeads === null) c.nKVHeads = c.nHeads;
  c.nKVHeads = Math.min(c.nKVHeads, c.nHeads); // a preset asking for 2 KV heads with 1 head gets 1
  if (c.mlpHidden === null) {
    // 4 d for GELU/ReLU. SwiGLU has three matrices instead of two, so it uses
    // 8/3 d to keep the parameter count about the same.
    c.mlpHidden = c.mlp === 'swiglu' ? Math.round((8 * c.dModel) / 3) : 4 * c.dModel;
  }
  // embedScale: a number, or 'sqrt' for sqrt(dModel). Stored as the number.
  c.embedScale = c.embedScale === 'sqrt' ? Math.sqrt(c.dModel) : c.embedScale;
  if (typeof c.embedScale !== 'number' || !(c.embedScale > 0)) throw new Error("embedScale must be a positive number or 'sqrt'");
  if (c.dModel % c.nHeads !== 0) throw new Error('dModel must be divisible by nHeads');
  if (c.nHeads % c.nKVHeads !== 0) throw new Error('nHeads must be divisible by nKVHeads');
  if (c.positions === 'rope' && (c.dModel / c.nHeads) % 2 !== 0) throw new Error('rope needs an even head size');
  return c;
}

// ---------------------------------------------------------------------------
// Attention, MLP, Block
// ---------------------------------------------------------------------------

export class Attention extends Module {
  /**
   * cfg: a (partial) GPT config; missing fields get their defaults.
   * rng and residualStd are optional: the random numbers come from cfg.seed,
   * and the output projection starts with cfg.initStd.
   */
  constructor(cfg = {}, rng, residualStd) {
    super();
    cfg = resolveConfig(cfg);
    rng = rng || makeRng(cfg.seed);
    residualStd = residualStd === undefined ? cfg.initStd : residualStd;
    const hd = cfg.dModel / cfg.nHeads;
    this.nHeads = cfg.nHeads;
    this.nKVHeads = cfg.nKVHeads;
    this.headDim = hd;
    this.useRope = cfg.positions === 'rope';
    this.ropeBase = cfg.ropeBase;
    const lin = (i, o, std) => new Linear(i, o, { bias: cfg.bias, rng, std });
    this.q = lin(cfg.dModel, cfg.nHeads * hd, cfg.initStd);
    this.k = lin(cfg.dModel, cfg.nKVHeads * hd, cfg.initStd);
    this.v = lin(cfg.dModel, cfg.nKVHeads * hd, cfg.initStd);
    this.o = lin(cfg.nHeads * hd, cfg.dModel, residualStd);
    this.lastAttention = null; // { data, shape: [B,H,T,T] } when recordAttention is on
    this.assignNames('');
  }

  /**
   * x: [B, T, dModel]. ctx: { B, T, positions, layer, cache, recordAttention }
   * (optional: the default is a plain forward pass over x with positions 0..T-1).
   * With a cache, the new keys and values are appended to the stored ones, and
   * the queries (only the new tokens) attend to all of them.
   */
  forward(x, ctx = {}) {
    const B = ctx.B || x.shape[0], T = ctx.T || x.shape[1];
    ctx = { positions: Int32Array.from({ length: T }, (_, t) => t), layer: 0, cache: null, ...ctx, B, T };
    const H = this.nHeads, Hkv = this.nKVHeads, hd = this.headDim;
    // [B,T,H*hd] -> [B,T,H,hd] -> [B,H,T,hd]: one row of T vectors per head.
    const split = (t, heads) => permute(reshape(t, [B, T, heads, hd]), [0, 2, 1, 3]);
    let q = split(this.q.apply(x), H);
    let k = split(this.k.apply(x), Hkv);
    let v = split(this.v.apply(x), Hkv);
    if (this.useRope) {
      // Rotate queries and keys by their absolute positions. Cached keys were
      // rotated when they were first computed, so they are never rotated again.
      q = rope(q, ctx.positions, this.ropeBase);
      k = rope(k, ctx.positions, this.ropeBase);
    }
    if (ctx.cache) {
      const entry = ctx.cache.layers[ctx.layer];
      const keep = (t) => new Tensor(t.data, t.shape); // detached copy of the handle
      if (entry.k) {
        k = concat([entry.k, k], 2);
        v = concat([entry.v, v], 2);
      }
      entry.k = keep(k);
      entry.v = keep(v);
    }
    if (Hkv !== H) {
      k = repeatKV(k, H / Hkv);
      v = repeatKV(v, H / Hkv);
    }
    // Scores [B,H,Tq,Tk] = Q K^T / sqrt(d); future keys are masked; softmax per row.
    const scores = mulScalar(matmul(q, transpose(k, 2, 3)), 1 / Math.sqrt(hd));
    const probs = softmax(causalMask(scores));
    if (ctx.recordAttention) this.lastAttention = { data: probs.data, shape: probs.shape.slice() };
    // Mix the values, then put the heads side by side again: [B,H,T,hd] -> [B,T,H*hd].
    const mixed = matmul(probs, v);
    const merged = reshape(permute(mixed, [0, 2, 1, 3]), [B, T, H * hd]);
    return this.o.apply(merged);
  }
}

export class MLP extends Module {
  constructor(cfg = {}, rng, residualStd) {
    super();
    cfg = resolveConfig(cfg);
    rng = rng || makeRng(cfg.seed);
    residualStd = residualStd === undefined ? cfg.initStd : residualStd;
    this.kind = cfg.mlp;
    const lin = (i, o, std) => new Linear(i, o, { bias: cfg.bias, rng, std });
    if (cfg.mlp === 'swiglu') this.gate = lin(cfg.dModel, cfg.mlpHidden, cfg.initStd);
    this.up = lin(cfg.dModel, cfg.mlpHidden, cfg.initStd);
    this.down = lin(cfg.mlpHidden, cfg.dModel, residualStd);
    this.assignNames('');
  }
  forward(x) {
    let hidden;
    if (this.kind === 'swiglu') hidden = mul(silu(this.gate.apply(x)), this.up.apply(x)); // silu(x Wg) * (x Wu)
    else if (this.kind === 'relu') hidden = relu(this.up.apply(x));
    else hidden = gelu(this.up.apply(x));
    return this.down.apply(hidden);
  }
}

function makeNorm(cfg) {
  cfg = resolveConfig(cfg);
  return cfg.norm === 'rmsnorm' ? new RMSNorm(cfg.dModel, cfg.normEps) : new LayerNorm(cfg.dModel, cfg.normEps);
}

export class Block extends Module {
  constructor(cfg = {}, rng, residualStd) {
    super();
    cfg = resolveConfig(cfg);
    rng = rng || makeRng(cfg.seed);
    this.placement = cfg.normPlacement;
    this.norm1 = makeNorm(cfg);
    this.attn = new Attention(cfg, rng, residualStd);
    this.norm2 = makeNorm(cfg);
    this.mlp = new MLP(cfg, rng, residualStd);
    this.assignNames('');
  }
  forward(x, ctx = {}) {
    if (this.placement === 'pre') {
      // Pre-norm: normalise the input of each sub-layer; the residual path stays untouched.
      x = add(x, this.attn.apply(this.norm1.apply(x), ctx));
      return add(x, this.mlp.apply(this.norm2.apply(x)));
    }
    // Post-norm (2017): add the sub-layer output, then normalise the sum.
    x = this.norm1.apply(add(x, this.attn.apply(x, ctx)));
    return this.norm2.apply(add(x, this.mlp.apply(x)));
  }
}

// ---------------------------------------------------------------------------
// GPT
// ---------------------------------------------------------------------------

// Fixed sin/cos position table [contextLength, dim] from the 2017 paper.
export function sinusoidalTable(length, dim) {
  const table = zeros([length, dim]);
  for (let pos = 0; pos < length; pos++) {
    for (let i = 0; i < dim; i++) {
      const angle = pos / Math.pow(10000, (2 * Math.floor(i / 2)) / dim);
      table.data[pos * dim + i] = i % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
    }
  }
  return table;
}

export class GPT extends Module {
  constructor(cfg = {}) {
    super();
    const c = resolveConfig(cfg);
    this.config = c;
    const rng = makeRng(c.seed);
    // GPT-2 trick: the projections that write into the residual stream start
    // smaller, so the stream does not grow with depth at the start of training.
    const residualStd = c.initStd / Math.sqrt(2 * c.nLayers);
    this.wte = new Embedding(c.vocabSize, c.dModel, { rng, std: c.initStd });
    if (c.positions === 'learned') this.wpe = new Embedding(c.contextLength, c.dModel, { rng, std: c.initStd });
    if (c.positions === 'sinusoidal') this._sinTable = sinusoidalTable(c.contextLength, c.dModel);
    this.blocks = [];
    for (let i = 0; i < c.nLayers; i++) this.blocks.push(new Block(c, rng, residualStd));
    if (c.normPlacement === 'pre') this.norm_f = makeNorm(c);
    if (!c.tieEmbeddings) this.lm_head = new Linear(c.dModel, c.vocabSize, { bias: false, rng, std: c.initStd });
    this.loraConfig = null;
    this.assignNames('');
  }

  // Blocks live in an array; give them the names block0, block1, ...
  children() {
    const out = [];
    for (const [k, v] of Object.entries(this)) {
      if (k === 'blocks') v.forEach((block, i) => out.push([`block${i}`, block]));
      else if (v instanceof Module && !k.startsWith('_')) out.push([k, v]);
    }
    return out;
  }

  createCache() {
    return { layers: this.blocks.map(() => ({ k: null, v: null })), length: 0 };
  }

  /**
   * ids: Int32Array of B*T token ids. Returns logits [B, T, vocabSize].
   * opts: { cache, startPos, recordAttention }.
   */
  forward(ids, B, T, opts = {}) {
    const c = this.config;
    const { cache = null, recordAttention = false } = opts;
    const startPos = opts.startPos !== undefined ? opts.startPos : cache ? cache.length : 0;
    if (ids.length !== B * T) throw new Error(`forward: ${ids.length} ids do not fit B=${B}, T=${T}`);
    if (cache && startPos !== cache.length) throw new Error('forward: startPos must equal the cache length');
    if (c.positions !== 'rope' && c.positions !== 'none' && startPos + T > c.contextLength) {
      throw new Error(`forward: position ${startPos + T} is beyond contextLength ${c.contextLength}`);
    }
    const positions = new Int32Array(T);
    for (let t = 0; t < T; t++) positions[t] = startPos + t;

    // With tied embeddings the scale applies only here, on the input side.
    let x = this.wte.apply(ids, [B, T]);
    if (c.embedScale !== 1) x = mulScalar(x, c.embedScale);
    if (c.positions === 'learned') x = add(x, this.wpe.apply(positions, [T])); // [T,D] broadcast over B
    else if (c.positions === 'sinusoidal') x = add(x, scope('wpe', () => embedding(this._sinTable, positions, [T])));

    this.blocks.forEach((block, layer) => {
      const ctx = { B, T, positions, layer, cache, recordAttention };
      x = scope(`block${layer}`, () => block.forward(x, ctx));
    });
    if (this.norm_f) x = this.norm_f.apply(x);

    const logits = scope('lm_head', () =>
      c.tieEmbeddings ? matmul(x, transpose(this.wte.weight, 0, 1)) : this.lm_head.forward(x));
    if (cache) cache.length += T;
    return logits;
  }

  /** Mean cross-entropy of predicting `targets` from `ids`. mask: optional 0/1 per position. */
  loss(ids, targets, B, T, mask) {
    return crossEntropy(this.forward(ids, B, T), targets, mask);
  }

  /**
   * Continue promptIds by n tokens. sampler is a function (logits, rng) => id,
   * or sampling options { temperature, topK, topP } (default: greedy).
   * Returns the prompt followed by the n new ids. Only batch size 1.
   * With useCache the keys and values of past tokens are reused; the result is
   * the same as without it.
   */
  generate(promptIds, n, sampler, rng, { useCache = true, onToken } = {}) {
    const c = this.config;
    const V = c.vocabSize;
    if (promptIds.length === 0) throw new Error('generate: the prompt needs at least one token');
    const choose = typeof sampler === 'function'
      ? sampler
      : sampler ? (logits, r) => sampleToken(logits, sampler, r) : (logits) => greedy(logits);
    const all = Array.from(promptIds);
    const contextWindow = () => all.slice(Math.max(0, all.length - c.contextLength));
    let cache = null;
    return noGrad(() => {
      for (let step = 0; step < n; step++) {
        let logits, T;
        if (useCache && cache && cache.length < c.contextLength) {
          // Fast path: feed only the newest token; the rest is in the cache.
          logits = this.forward(Int32Array.of(all[all.length - 1]), 1, 1, { cache });
          T = 1;
        } else {
          // First step, or the window slid: run the whole window (and rebuild the cache).
          const ids = Int32Array.from(contextWindow());
          T = ids.length;
          cache = useCache ? this.createCache() : null;
          logits = this.forward(ids, 1, T, { cache });
        }
        const last = logits.data.subarray((T - 1) * V, T * V);
        const next = choose(last, rng);
        all.push(next);
        if (onToken) onToken(next);
      }
      return Int32Array.from(all);
    });
  }

  /** An independent copy with the same weights (and LoRA adapters, if any). */
  clone() {
    const copy = new GPT(this.config);
    if (this.loraConfig) applyLoRA(copy, { ...this.loraConfig, rng: makeRng(0) });
    copy.loadStateDict(this.stateDict());
    return copy;
  }

  /** Plain object with the config and every weight as base64 of Float32 bytes. */
  toJSON() {
    const weights = {};
    for (const { name, tensor } of this.parameters()) {
      weights[name] = { shape: tensor.shape.slice(), data: float32ToBase64(tensor.data) };
    }
    return { format: 'transformer-explained-gpt', version: 1, config: { ...this.config }, lora: this.loraConfig, weights };
  }

  static fromJSON(json) {
    const obj = typeof json === 'string' ? JSON.parse(json) : json;
    if (obj.format !== 'transformer-explained-gpt') throw new Error('GPT.fromJSON: not a GPT file');
    const model = new GPT(obj.config);
    if (obj.lora) applyLoRA(model, { ...obj.lora, rng: makeRng(0) });
    const state = {};
    for (const [name, w] of Object.entries(obj.weights)) state[name] = { shape: w.shape, data: base64ToFloat32(w.data) };
    model.loadStateDict(state);
    return model;
  }
}

