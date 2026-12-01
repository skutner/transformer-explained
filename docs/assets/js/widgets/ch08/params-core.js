// The parameter-count formulas of chapter 8, as plain functions (DOM-free, so Node can check them against the engine).
//
//   V  vocabulary size              d  width of the model             L  number of layers (blocks)
//   h  query heads                  h_kv  key/value heads             d_h = d / h  width of one head
//   f  hidden width of the MLP      T_max  context length
//
// Numbers in one block (a bias adds one number per output of each linear layer):
//   attention   W_Q: d x d    W_K, W_V: d x (h_kv d_h) each    W_O: d x d        (+ d + 2 h_kv d_h + d with biases)
//   MLP         W_up, W_down: d x f each; SwiGLU adds W_gate: d x f              (+ f + d, or 2f + d with SwiGLU)
//   norms       two per block; RMSNorm has d numbers, LayerNorm 2d (scale and shift)
// Outside the blocks:
//   token table V x d;  learned positions T_max x d;  one more norm after the last block (pre-norm only);
//   the output table V x d, unless it is the token table again (tied).
// The engine's LayerNorm always has a shift; its Linear layers have a bias only when config.bias is on, and the
// output layer never has one.

import { fmtInt } from '../../ui/util.js';
import { bigNumber } from '../../ui/words.js';

/** The names of the five parts the widget and the chapter use, in order. */
export const PARTS = ['embeddings', 'attention', 'mlp', 'norms', 'output'];

/** Fill in what the engine fills in: the KV heads default to the query heads, the hidden width to 4d (8/3 d for SwiGLU). */
export function normalize(cfg) {
  const c = { ...cfg };
  if (c.nKVHeads == null) c.nKVHeads = c.nHeads;
  if (c.mlpHidden == null) c.mlpHidden = c.mlp === 'swiglu' ? Math.round((8 * c.dModel) / 3) : 4 * c.dModel;
  return c;
}

/** Why a setting cannot be built (the engine throws on these), or null. */
export function problem(cfg) {
  const c = normalize(cfg);
  if (c.dModel % c.nHeads !== 0) return 'dModel must be divisible by nHeads';
  if (c.nHeads % c.nKVHeads !== 0) return 'nHeads must be divisible by nKVHeads';
  if (c.positions === 'rope' && (c.dModel / c.nHeads) % 2 !== 0) return 'rope needs an even head size';
  return null;
}

/**
 * The numbers of every part, per block and in all.
 * @returns {{
 *   cfg: object, headWidth: number, kvWidth: number,
 *   tokenTable: number, positions: number, finalNorm: number, normOne: number,
 *   perBlock: { attention: number, mlp: number, norms: number },
 *   attentionParts: { q: number, k: number, v: number, o: number, biases: number },
 *   mlpParts: { matrices: number, count: number, biases: number },
 *   parts: { embeddings: number, attention: number, mlp: number, norms: number, output: number },
 *   total: number,
 * }}
 */
export function countParams(cfg) {
  const c = normalize(cfg);
  const d = c.dModel, V = c.vocabSize, L = c.nLayers, f = c.mlpHidden;
  const headWidth = d / c.nHeads;
  const kvWidth = c.nKVHeads * headWidth;

  const attentionParts = { q: d * d, k: d * kvWidth, v: d * kvWidth, o: d * d, biases: c.bias ? d + 2 * kvWidth + d : 0 };
  const attention = attentionParts.q + attentionParts.k + attentionParts.v + attentionParts.o + attentionParts.biases;

  const matrices = c.mlp === 'swiglu' ? 3 : 2;
  const mlpParts = { count: matrices, matrices: matrices * d * f, biases: c.bias ? (c.mlp === 'swiglu' ? 2 * f : f) + d : 0 };
  const mlp = mlpParts.matrices + mlpParts.biases;

  const normOne = c.norm === 'layernorm' ? 2 * d : d;
  const norms = 2 * normOne;
  const finalNorm = c.normPlacement === 'pre' ? normOne : 0;

  const tokenTable = V * d;
  const positions = c.positions === 'learned' ? c.contextLength * d : 0;
  const parts = {
    embeddings: tokenTable + positions,
    attention: L * attention,
    mlp: L * mlp,
    norms: L * norms + finalNorm,
    output: c.tieEmbeddings ? 0 : V * d,
  };
  const total = PARTS.reduce((s, k) => s + parts[k], 0);
  return { cfg: c, headWidth, kvWidth, tokenTable, positions, finalNorm, normOne, perBlock: { attention, mlp, norms }, attentionParts, mlpParts, parts, total };
}

/** The same number by building the engine's own model and adding up the sizes of its tensors (slow for big settings). */
export function engineCount(GPT, cfg) {
  return new GPT(normalize(cfg)).paramCount();
}

// ---------------------------------------------------------------------------------------------------------------
// Models the chapter can name exactly. Each number says where it comes from.

/**
 * GPT-2 small, the model released as "124M". Width 768, 12 layers, 12 heads, vocabulary 50,257 and context 1024 are in the
 * released hparams.json (Table 2 of the report lists 12 layers and width 768; the text gives the vocabulary and the context).
 * The MLP is 4d wide with GELU, there are learned positions, biases, pre-norm with a final LayerNorm, and the output table is
 * the token table (the released src/model.py).
 */
export const GPT2_SMALL = Object.freeze({
  vocabSize: 50257, contextLength: 1024, dModel: 768, nLayers: 12, nHeads: 12, nKVHeads: 12, mlpHidden: 3072,
  mlp: 'gelu', norm: 'layernorm', normPlacement: 'pre', positions: 'learned', tieEmbeddings: true, bias: true,
});

/**
 * LLaMA 7B. Width 4096, 32 heads and 32 layers are in Table 2 of Touvron et al. (2023, LLaMA); pre-norm with RMSNorm, SwiGLU
 * with "2/3 4d" and RoPE are in section 2.2. The vocabulary (32,000 tokens), the hidden width 11,008 (2/3 of 4d rounded up to
 * a multiple of 256, as in Meta's released model.py), the missing biases and the separate output layer come from the release.
 * The context length of the release is 2048; RoPE has no table, so it adds no numbers.
 */
export const LLAMA_7B = Object.freeze({
  vocabSize: 32000, contextLength: 2048, dModel: 4096, nLayers: 32, nHeads: 32, nKVHeads: 32, mlpHidden: 11008,
  mlp: 'swiglu', norm: 'rmsnorm', normPlacement: 'pre', positions: 'rope', tieEmbeddings: false, bias: false,
});

/** Divisors of n from a list of sensible head counts. */
export const HEAD_CHOICES = [1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 52, 64, 96, 128];
export function headOptions(d, positions) {
  return HEAD_CHOICES.filter((h) => d % h === 0 && (positions !== 'rope' || (d / h) % 2 === 0));
}
/** Every divisor of h (the key/value head counts that can serve h query heads). */
export function kvOptions(h) {
  const out = [];
  for (let k = 1; k <= h; k++) if (h % k === 0) out.push(k);
  return out;
}

/** "6 738 415 616" (a narrow no-break space every three digits from 5 digits up; see DEVELOPMENT.md section 8) */
export const int = (n) => fmtInt(n);

/**
 * "6.74 billion", "124 million", "164 thousand", "6000"; two or three significant digits, for headlines only. The scale
 * word comes from bigNumber, so it follows `lang` ("6.74 miliarde", "124 de milioane"); build it again when the language changes.
 */
export function approx(n, lang = 'en') {
  const num = (v) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
  if (n >= 1e9) return bigNumber(num(n / 1e9), 'billion', lang);
  if (n >= 1e6) return bigNumber(num(n / 1e6), 'million', lang);
  if (n >= 1e4) return bigNumber(num(n / 1e3), 'thousand', lang);
  return int(n);
}
