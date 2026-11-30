// What the chapter's widgets share: the demo model, the running example run through it once with the tape recorded,
// and a function that does the same for any other short text. Everything here is computed by the engine.

import { getDemoModel } from '../../model/demo.js';
import { record, softmax, embedding, noGrad } from '../../engine/index.js';
import { nextToken, softmaxArray } from '../../model/inspect.js';

export const RUNNING = 'The cat sat on the';

/** A token as the site writes it: the leading space is shown as ␣, a newline as ↵. */
export const show = (piece) => piece.replace(/ /g, '␣').replace(/\n/g, '↵');

/**
 * Run `text` through the model once with the tape recorded (the last operation is the softmax over the vocabulary)
 * and pick out what the output widget needs.
 *   hidden   the vector the last token has after the final norm (d numbers)
 *   logits   the scores of the last token, one per vocabulary entry (read from the tape)
 *   probs    the softmax of those scores (read from the tape)
 *   top      the k most probable tokens, from inspect.js nextToken (the reference the tape is compared with)
 */
export function analyse(model, tok, text, k = 8) {
  const reference = nextToken(model, tok, text, { k });
  const ids = reference.ids;
  const T = ids.length;
  const V = model.config.vocabSize, d = model.config.dModel;
  const { result, tape } = record(() => softmax(model.forward(ids, 1, T)));
  const finalNorm = tape.nodes.find((n) => n.path === 'norm_f' && n.op !== 'param');
  const unembed = tape.nodes.find((n) => n.path === 'lm_head' && n.op !== 'param');
  const lastRow = (node, width) => Float64Array.from(node.tensor.data.subarray((T - 1) * width, T * width));
  return {
    text, ids, T, V, d, pieces: reference.pieces, tape,
    hidden: lastRow(finalNorm, d),
    logits: lastRow(unembed, V),
    probs: Float64Array.from(result.data.subarray((T - 1) * V, T * V)),
    top: reference.top,
    reference,
  };
}

/** The column of the unembedding matrix that belongs to token j (the engine stores that matrix as [d, V]). */
export function unembeddingColumn(model, j) {
  const W = model.lm_head.weight;
  const [d, V] = W.shape;
  return Float64Array.from({ length: d }, (_, k) => W.data[k * V + j]);
}

/**
 * The word lists of the demo model's training text (the `surfaces` and `places` of model/corpus.js, English): the next
 * word of "The cat sat on the" is one of the surfaces, the next word of "The cat ran to the" one of the places.
 */
export const SURFACES = ['mat', 'rug', 'bed', 'chair', 'sofa', 'floor', 'table', 'box', 'roof', 'wall'];
export const PLACES = ['park', 'house', 'river', 'school', 'garden', 'market', 'forest'];

/** The probability that a distribution over the vocabulary puts on the tokens "␣word" for the given words. */
export function massOn(tok, probs, words) {
  return words.reduce((sum, w) => {
    const ids = tok.encode(` ${w}`);
    return sum + (ids.length === 1 ? probs[ids[0]] : 0);
  }, 0);
}

/**
 * What the model would say if it skipped every block: the embedding of the last token of `text` goes straight to the
 * final norm and the unembedding, then the softmax. A test of how much the blocks add.
 */
export function skipBlocks(model, tok, text) {
  const ids = tok.encode(text);
  const last = ids[ids.length - 1];
  return noGrad(() => {
    const x = embedding(model.wte.weight, Int32Array.of(last), [1, 1]);
    const logits = model.lm_head.forward(model.norm_f.forward(x));
    return softmaxArray(logits.data);
  });
}

export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

export async function buildContext() {
  const { model, tokenizer } = await getDemoModel();
  const run = analyse(model, tokenizer, RUNNING, 10);
  return { model, tok: tokenizer, run, analyse: (text, k) => analyse(model, tokenizer, text, k) };
}
