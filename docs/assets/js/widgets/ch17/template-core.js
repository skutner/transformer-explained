// Chapter 17: a chat laid out as one flat token sequence, and the loss with a mask, without any page code.
//
// The template is made up for this page. Real models each have their own, and they write the markers as single
// special tokens. The demo tokenizer has no special tokens at all, so every marker is cut into bytes, and the
// markers here are kept short because the demo model reads at most 32 tokens at a time.

import { Tensor, crossEntropy, noGrad } from '../../engine/index.js';
import { softmaxArray } from '../../model/inspect.js';

export const MARKERS = { system: '[S]', user: '[U]', assistant: '[A]', end: '[E]' };

/** Roles of a token. `answer` and `end` are what the assistant is trained to write. */
export const ROLES = ['system', 'user', 'header', 'answer', 'end'];

export const EXAMPLES = [
  { id: 'cat', system: 'Be brief.', user: 'The cat?', answer: 'The cat sat on the mat.' },
  { id: 'dog', system: 'Be brief.', user: 'The dog?', answer: 'The dog ate the bone.' },
  { id: 'ro', system: 'Be brief.', user: 'Pisica?', answer: 'Pisica stă pe covor.' },
];

/**
 * The chat as a list of pieces of text, each with its role:
 *   [S] system [U] user [A] answer [E]
 * `header` is the marker that opens the assistant's turn: the assistant does not write it, so it is part of the prompt.
 */
export function segments({ system, user, answer }) {
  return [
    { role: 'system', text: MARKERS.system, marker: true },
    { role: 'system', text: system },
    { role: 'user', text: MARKERS.user, marker: true },
    { role: 'user', text: user },
    { role: 'header', text: MARKERS.assistant, marker: true },
    { role: 'answer', text: answer },
    { role: 'end', text: MARKERS.end, marker: true },
  ];
}

/**
 * Tokenize the chat piece by piece (the markers are not mixed into the text around them, as special tokens would
 * not be). Returns the ids, one role per token, and how many tokens were cut from the front to fit the context.
 */
export function chatTokens(tok, chat, contextLength) {
  let ids = [], roles = [], marks = [];
  for (const seg of segments(chat)) {
    if (seg.text === '') continue;
    const piece = tok.encode(seg.text);
    for (const id of piece) { ids.push(id); roles.push(seg.role); marks.push(Boolean(seg.marker)); }
  }
  const fullLength = ids.length;
  const cut = Math.max(0, fullLength - contextLength);
  if (cut > 0) { ids = ids.slice(cut); roles = roles.slice(cut); marks = marks.slice(cut); }
  return { ids: Int32Array.from(ids), roles, marks, fullLength, cut, pieces: Array.from(ids, (id) => tok.vocab[id]) };
}

/** Which tokens are predicted with a loss: every token except the first ("everything"), or only the assistant's. */
export function counted(roles, mode) {
  return roles.map((role, i) => i > 0 && (mode === 'all' || role === 'answer' || role === 'end'));
}

/**
 * The loss of the chat under a mask, from the engine.
 * Position t predicts token t + 1, so mask[t] says whether token t + 1 is counted.
 *   rows[t]  { t, token, loss, counted } for the prediction of token t + 1
 * `loss` of a row is the engine's crossEntropy on that row alone.
 */
export function maskedLoss(model, chatTok, mode) {
  const { ids, roles } = chatTok;
  const n = ids.length;
  const V = model.config.vocabSize;
  const out = { n, N: Math.max(0, n - 1), mode, rows: [], loss: 0, count: 0, sum: 0 };
  if (n < 2) return out;
  const N = n - 1;
  const logits = noGrad(() => model.forward(ids, 1, n));
  const scores = new Tensor(logits.data.slice(0, N * V), [N, V]);
  const targets = ids.subarray(1);
  const flags = counted(roles, mode);
  const mask = Float32Array.from({ length: N }, (_, t) => (flags[t + 1] ? 1 : 0));
  out.count = mask.reduce((s, v) => s + v, 0);
  out.loss = noGrad(() => crossEntropy(scores, targets, mask)).item();
  for (let t = 0; t < N; t++) {
    const single = new Float32Array(N); single[t] = 1;
    const loss = noGrad(() => crossEntropy(scores, targets, single)).item();
    const probs = softmaxArray(scores.data.subarray(t * V, (t + 1) * V));
    out.rows.push({ t, target: targets[t], loss, p: probs[targets[t]], counted: flags[t + 1] });
    if (flags[t + 1]) out.sum += loss;
  }
  return out;
}

/**
 * How much of the learning signal reaches each position: the gradient of the masked loss with respect to the
 * model's scores, summed in size over the row. Positions that are not counted get exactly 0.
 */
export function gradientShares(model, chatTok, mode) {
  const { ids, roles } = chatTok;
  const n = ids.length;
  const V = model.config.vocabSize;
  const flags = counted(roles, mode);
  const logits = model.forward(ids, 1, n);
  const N = n - 1;
  const mask = Float32Array.from({ length: n }, (_, t) => (t < N && flags[t + 1] ? 1 : 0));
  const targets = Int32Array.from({ length: n }, (_, t) => (t < N ? ids[t + 1] : 0));
  crossEntropy(logits, targets, mask).backward();
  const shares = [];
  for (let t = 0; t < N; t++) {
    let s = 0;
    for (let j = 0; j < V; j++) s += Math.abs(logits.grad[t * V + j]);
    shares.push(s);
  }
  model.zeroGrad();
  return shares;
}
