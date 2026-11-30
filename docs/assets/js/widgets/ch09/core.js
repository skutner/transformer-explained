// The numbers of chapter 9 (Loss), without any page code, so Node can run and test them.
// Everything is computed by the engine and the demo model: the loss of a text, the probability of each real next
// token, the perplexity, and the push (gradient) that one position gives to every score.

import { Tensor, crossEntropy, noGrad } from '../../engine/index.js';
import { softmaxArray } from '../../model/inspect.js';

/** How many of the most probable other tokens the gradient widget lists (and the prose counts the rest from). */
export const GRAD_K = 6;

/** The texts offered by the widgets. The first is the running example of the whole site. */
export const EXAMPLES = [
  { id: 'running', text: 'The cat sat on the mat.' },
  { id: 'moon', text: 'The cat sat on the moon.' },
  { id: 'dog', text: 'The dog ate the bone.' },
  { id: 'ro', text: 'Pisica stă pe covor.' },
  { id: 'scrambled', text: 'mat the on sat cat The.' },
];
export const RUNNING = EXAMPLES[0].text;

/** Printable form of a token: a leading space becomes ␣ and a line break ↵ (DEVELOPMENT.md section 8). */
export const show = (piece) => String(piece).replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥');

/** Surprise of an event of probability p, in nats (natural logarithm). */
export const surprise = (p) => -Math.log(p);
/** The same in bits (logarithm to base 2). */
export const toBits = (nats) => nats / Math.LN2;

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

/** Scientific notation with a real superscript: 3.2 × 10⁻⁵. */
export function sci(x, digits = 1) {
  if (x === 0) return '0';
  const [m, e] = x.toExponential(digits).split('e');
  const exp = String(Number(e)).split('').map((c) => SUP[c]).join('');
  return `${m} × 10${exp}`;
}

/** A probability for a label: three decimals, or a power of ten when it is tiny. */
export function formatP(p) {
  if (p === 0) return '0';
  return p >= 0.0005 ? p.toFixed(3) : sci(p);
}

/**
 * Run `text` through the model and score every position that has something before it.
 * The engine's crossEntropy gives each position's loss and the average. When the text has more tokens than the
 * model's context, only the last ones are kept (`cut` says how many were dropped).
 *   rows[i]   the prediction made at position i for the token at position i + 1:
 *             { t, target, token, p, loss, top: {id, token, p}, context }
 */
export function analyse(model, tok, text, { lineBreak = false } = {}) {
  const full = (lineBreak ? '\n' : '') + text;
  let ids = tok.encode(full);
  const fullLength = ids.length;
  const contextLength = model.config.contextLength;
  const V = model.config.vocabSize;
  if (ids.length > contextLength) ids = ids.subarray(ids.length - contextLength);
  const n = ids.length;
  const pieces = Array.from(ids, (id) => tok.vocab[id]);
  const out = { text, full, ids, pieces, n, fullLength, cut: fullLength - n, contextLength, V, rows: [], status: 'ok' };
  if (n < 2) return { ...out, status: n === 0 ? 'empty' : 'short' };

  const N = n - 1;
  const logits = noGrad(() => model.forward(ids, 1, n));
  const scores = new Tensor(logits.data.slice(0, N * V), [N, V]); // the last position predicts nothing in this text
  const targets = ids.subarray(1);
  const mean = noGrad(() => crossEntropy(scores, targets)).item();
  let sum = 0, logProd = 0, product = 1;
  for (let t = 0; t < N; t++) {
    const row = scores.data.subarray(t * V, (t + 1) * V);
    const probs = softmaxArray(row);
    const mask = new Float32Array(N); mask[t] = 1;
    const loss = noGrad(() => crossEntropy(scores, targets, mask)).item(); // that row alone
    let best = 0;
    for (let j = 1; j < V; j++) if (probs[j] > probs[best]) best = j;
    const p = probs[targets[t]];
    sum += loss; logProd -= loss; product *= p;
    out.rows.push({
      t, target: targets[t], token: pieces[t + 1], p, loss,
      top: { id: best, token: tok.vocab[best], p: probs[best] },
      context: pieces.slice(0, t + 1),
    });
  }
  return { ...out, N, mean, sum, bits: toBits(mean), perplexity: Math.exp(mean), product, logProduct: logProd, scores, targets };
}

/**
 * What one position pushes: the engine's own backward on one row of scores.
 * The row is a fresh leaf tensor (so its gradient is kept), the loss is crossEntropy of that single row, and
 * `grad` is the gradient of the loss with respect to every score.
 */
export function pushAt(row, target) {
  const V = row.length;
  const z = new Tensor(Float32Array.from(row), [1, V], { requiresGrad: true });
  const loss = crossEntropy(z, Int32Array.of(target));
  loss.backward();
  return { loss: loss.item(), grad: z.grad, scores: z.data };
}

/** p − y for one row, by the formula (the reference that the engine's gradient is compared with). */
export function pushByFormula(row, target) {
  const probs = softmaxArray(row);
  const out = new Float64Array(probs.length);
  for (let j = 0; j < probs.length; j++) out[j] = probs[j] - (j === target ? 1 : 0);
  return out;
}

/** The scores of position t of an `analyse` result. */
export const rowScores = (a, t) => a.scores.data.subarray(t * a.V, (t + 1) * a.V);

/**
 * The rows of the gradient widget: the real token, then the `k` most probable other tokens, then "all the rest".
 */
export function pushRows(a, t, tok, k = 6) {
  const row = rowScores(a, t);
  const target = a.targets[t];
  const { grad, scores, loss } = pushAt(row, target);
  const probs = softmaxArray(scores);
  const order = Array.from(probs.keys()).filter((j) => j !== target).sort((x, y) => probs[y] - probs[x]);
  const shown = [{ id: target, token: tok.vocab[target], p: probs[target], push: grad[target], right: true }];
  for (const j of order.slice(0, k)) shown.push({ id: j, token: tok.vocab[j], p: probs[j], push: grad[j], right: false });
  const rest = order.slice(k);
  let restP = 0, restPush = 0, restMax = 0;
  for (const j of rest) { restP += probs[j]; restPush += grad[j]; restMax = Math.max(restMax, grad[j]); }
  let total = 0;
  for (let j = 0; j < grad.length; j++) total += grad[j];
  return { shown, rest: { n: rest.length, p: restP, push: restPush, max: restMax }, total, grad, probs, loss };
}

/**
 * Facts about the generated text the demo model was trained on (the page quotes them):
 *  - how many different words follow "The", and the most common one with its share of the English sentences;
 *  - how many sentences the held-out last tenth of the tokens holds, and how many of them also occur earlier.
 * `tok` is the demo tokenizer; the split is the Trainer's (valFrac 0.1: the last tenth of the token ids).
 */
export function corpusFacts(text, tok, valFrac = 0.1) {
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  const counts = new Map();
  let english = 0;
  for (const line of lines) {
    if (!line.startsWith('The ')) continue;
    english++;
    const word = line.split(' ')[1];
    counts.set(word, (counts.get(word) || 0) + 1);
  }
  const [topWord, topCount] = [...counts].sort((a, b) => b[1] - a[1])[0];
  const ids = tok.encode(text);
  const cut = Math.floor(ids.length * (1 - valFrac));
  const head = tok.decode(ids.subarray(0, cut)).split('\n');
  const partial = head.pop(); // the sentence the cut falls in (empty when the cut is between sentences)
  const earlier = new Set(lines.slice(0, head.length));
  const held = lines.slice(head.length + (partial ? 1 : 0));
  return {
    theWords: counts.size, topWord, topShare: topCount / english,
    valSentences: held.length, valSeen: held.filter((l) => earlier.has(l)).length,
  };
}
