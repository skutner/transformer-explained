// Chapter 15, speculative decoding: the DOM-free core.
//
// Two models read the same text. The TARGET is the demo model: it gives the probabilities p that the output must follow.
// The DRAFT is a table of counts taken from the training text (an n-gram model): it is much cheaper and gives probabilities
// q. One round of speculative decoding:
//   1. the draft guesses k tokens one after the other (each from q),
//   2. the target reads the text plus all k guesses in ONE pass and gives k + 1 distributions,
//   3. guess i is accepted with probability min(1, p/q); at the first rejection the guess is replaced by a draw from
//      the normalised residual max(0, p − q) and the later guesses are thrown away; if all k are accepted, the last
//      row of the pass gives one more token for free.
// A round therefore always yields between 1 and k + 1 tokens for one target pass.

import { softmaxArray } from '../../model/inspect.js';
import { noGrad } from '../../engine/index.js';

// ---------------------------------------------------------------------------------------------------------------
// Small probability helpers

/** Draw an index from `probs` (sums to 1) using the uniform number u in [0, 1). Zero-probability entries are never drawn. */
export function sampleFrom(probs, u) {
  let cumulative = 0, last = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] <= 0) continue;
    last = i;
    cumulative += probs[i];
    if (u < cumulative) return i;
  }
  return last; // rounding left a sliver at the top
}

/** The chance that a guess x ~ q is accepted when the target says p(x): min(1, p/q). */
export function acceptChance(px, qx) {
  if (!(qx > 0)) return 0; // a token the draft never proposes is never checked
  return Math.min(1, px / qx);
}

/** The probability that one guess at this position is accepted: sum over x of min(p(x), q(x)) = 1 − ½ Σ |p − q|. */
export function acceptanceMass(p, q) {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += Math.min(p[i], q[i]);
  return s;
}

/**
 * The distribution a rejected guess is replaced from: max(0, p − q), divided by its sum.
 * The sum equals 1 − Σ min(p, q), which is the chance of a rejection. It is 0 only when p = q, and then nothing is ever rejected;
 * the fallback to p exists only for floating-point dust.
 */
export function residual(p, q) {
  const r = new Float64Array(p.length);
  let sum = 0;
  for (let i = 0; i < p.length; i++) { r[i] = Math.max(0, p[i] - q[i]); sum += r[i]; }
  if (!(sum > 1e-12)) return Float64Array.from(p);
  for (let i = 0; i < r.length; i++) r[i] /= sum;
  return r;
}

/** Expected tokens per target pass when every guess is accepted with the same chance α (Leviathan et al. 2023, equation 1). */
export function expectedTokensPerPass(alpha, k) {
  if (alpha >= 1) return k + 1;
  return (1 - alpha ** (k + 1)) / (1 - alpha);
}

// ---------------------------------------------------------------------------------------------------------------
// The draft model: counts of what followed the last 0, 1 or 2 tokens in the training text

export const DRAFTS = ['unigram', 'bigram', 'trigram'];

/**
 * Count, in the token ids `ids`, which token followed each context of 0, 1 and 2 tokens.
 * @returns {{V: number, tables: Map<number, Map<number, number>>[], tokens: number}}
 */
export function buildCounts(ids, V) {
  const tables = [new Map(), new Map(), new Map()]; // by number of context tokens
  const add = (table, key, next) => {
    let row = table.get(key);
    if (!row) { row = new Map(); table.set(key, row); }
    row.set(next, (row.get(next) || 0) + 1);
  };
  for (let i = 0; i < ids.length; i++) {
    add(tables[0], 0, ids[i]);
    if (i >= 1) add(tables[1], ids[i - 1], ids[i]);
    if (i >= 2) add(tables[2], ids[i - 2] * V + ids[i - 1], ids[i]);
  }
  return { V, tables, tokens: ids.length };
}

/**
 * A draft model: context (array of ids) → distribution over the next token (Float64Array, sums to 1).
 * `order` is how many of the last tokens it looks at (0, 1 or 2). A context never seen in the text falls back to the
 * next shorter one, so the result is always a distribution. `used` (on the returned function) tells which order was used last.
 */
export function makeDraft(counts, order) {
  const { V, tables } = counts;
  const draft = (context) => {
    for (let o = Math.min(order, context.length); o >= 0; o--) {
      const key = o === 0 ? 0 : o === 1 ? context[context.length - 1] : context[context.length - 2] * V + context[context.length - 1];
      const row = tables[o].get(key);
      if (!row) continue;
      const q = new Float64Array(V);
      let total = 0;
      for (const n of row.values()) total += n;
      for (const [id, n] of row) q[id] = n / total;
      draft.used = o;
      return q;
    }
    throw new Error('makeDraft: the unigram table is empty');
  };
  draft.order = order;
  draft.used = order;
  return draft;
}

// ---------------------------------------------------------------------------------------------------------------
// The target model: one pass over context + guesses gives k + 1 distributions

/**
 * target(context, guesses) → k + 1 distributions Float64Array(V): after the context, after the context plus guess 0, …, after
 * the context plus all k guesses. One call is ONE pass of the model over context.length + k tokens.
 */
export function makeTarget(model) {
  const V = model.config.vocabSize;
  const passes = { count: 0 };
  const target = (context, guesses) => {
    const ids = Int32Array.from([...context, ...guesses]);
    if (ids.length > model.config.contextLength) throw new Error(`target: ${ids.length} tokens do not fit the ${model.config.contextLength}-token window`);
    const logits = noGrad(() => model.forward(ids, 1, ids.length));
    passes.count++;
    const rows = [];
    for (let i = 0; i <= guesses.length; i++) {
      const at = context.length - 1 + i;
      rows.push(softmaxArray(logits.data.subarray(at * V, (at + 1) * V)));
    }
    return rows;
  };
  target.passes = passes;
  return target;
}

// ---------------------------------------------------------------------------------------------------------------
// One round

/**
 * One round of speculative decoding. rng is makeRng(): the numbers are used in a fixed order (k draws for the guesses, then for
 * each checked guess one number u, then one more draw for the replacement or the free token).
 *
 * @returns {{
 *   context: number[], k: number, guesses: number[], q: Float64Array[], p: Float64Array[],
 *   steps: {token: number, q: number, p: number, chance: number, u: number|null, status: 'accepted'|'rejected'|'skipped', beta: number}[],
 *   emitted: {token: number, kind: 'accepted'|'replacement'|'bonus'}[], accepted: number, checked: number,
 *   rejectedAt: number, extra: Float64Array|null, residual: Float64Array|null
 * }}
 */
export function speculativeRound({ context, k, draft, target, rng }) {
  const guesses = [], q = [];
  const ctx = context.slice();
  for (let i = 0; i < k; i++) {
    const qi = draft(ctx);
    const x = sampleFrom(qi, rng.next());
    guesses.push(x); q.push(qi); ctx.push(x);
  }
  const p = target(context, guesses); // k + 1 distributions, one pass
  const steps = [], emitted = [];
  let accepted = 0, checked = 0, rejectedAt = -1, res = null;
  for (let i = 0; i < k; i++) {
    const x = guesses[i];
    const chance = acceptChance(p[i][x], q[i][x]);
    if (rejectedAt >= 0) {
      steps.push({ token: x, q: q[i][x], p: p[i][x], chance, u: null, status: 'skipped', beta: acceptanceMass(p[i], q[i]) });
      continue;
    }
    const u = rng.next();
    checked++;
    const ok = u < chance;
    steps.push({ token: x, q: q[i][x], p: p[i][x], chance, u, status: ok ? 'accepted' : 'rejected', beta: acceptanceMass(p[i], q[i]) });
    if (ok) { accepted++; emitted.push({ token: x, kind: 'accepted' }); continue; }
    rejectedAt = i;
    res = residual(p[i], q[i]);
    emitted.push({ token: sampleFrom(res, rng.next()), kind: 'replacement' });
  }
  let extra = null;
  if (rejectedAt < 0) {
    extra = p[k];
    emitted.push({ token: sampleFrom(extra, rng.next()), kind: 'bonus' });
  }
  return { context: context.slice(), k, guesses, q, p, steps, emitted, accepted, checked, rejectedAt, extra, residual: res };
}

/**
 * A running text with statistics. The text restarts from the prompt when the next round would not fit the context window.
 * `passes` counts rounds, i.e. target passes.
 */
export function makeStream({ prompt, k, draft, target, rng, windowSize }) {
  const stats = () => ({ rounds: s.rounds, tokens: s.tokens, guessed: s.guessed, checked: s.checked, accepted: s.accepted, betaSum: s.betaSum, restarts: s.restarts });
  const s = {
    prompt: prompt.slice(), text: prompt.slice(), kinds: prompt.map(() => 'prompt'), k, draft, target, rng, windowSize,
    rounds: 0, tokens: 0, guessed: 0, checked: 0, accepted: 0, betaSum: 0, restarts: 0, last: null,
    stats,
    setK(newK) { s.k = newK; },
    reset({ keepStats = false } = {}) {
      s.text = s.prompt.slice(); s.kinds = s.prompt.map(() => 'prompt'); s.last = null;
      if (!keepStats) { s.rounds = s.tokens = s.guessed = s.checked = s.accepted = s.betaSum = s.restarts = 0; }
    },
    /** Does the next round fit? If not, the text goes back to the prompt first (the statistics keep running). */
    fit() {
      if (s.text.length + s.k > s.windowSize) { s.reset({ keepStats: true }); s.restarts++; return true; }
      return false;
    },
    /** Run one round on the current text; the text is not extended until commit(). */
    plan() {
      s.fit();
      s.last = speculativeRound({ context: s.text, k: s.k, draft: s.draft, target: s.target, rng: s.rng });
      return s.last;
    },
    commit(round = s.last) {
      for (const e of round.emitted) { s.text.push(e.token); s.kinds.push(e.kind); }
      s.rounds++; s.tokens += round.emitted.length; s.guessed += round.k; s.checked += round.checked; s.accepted += round.accepted;
      for (const st of round.steps) if (st.status !== 'skipped') s.betaSum += st.beta;
    },
    round() { const r = s.plan(); s.commit(r); return r; },
  };
  return s;
}

/** Numbers derived from a stream's statistics. */
export function summarize(st, k) {
  const alpha = st.checked > 0 ? st.accepted / st.checked : NaN;
  return {
    ...st,
    tokensPerPass: st.rounds > 0 ? st.tokens / st.rounds : NaN,
    alpha,                                                  // measured: accepted / checked
    alphaExact: st.checked > 0 ? st.betaSum / st.checked : NaN, // the average of Σ min(p, q) over the checked positions
    formula: Number.isFinite(alpha) ? expectedTokensPerPass(alpha, k) : NaN,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// "Is the output really the target's?" at one position, as pure arithmetic

/**
 * Draw the first token of a round `trials` times at one position, three ways:
 *   'speculative' the real rule: draft x ~ q, accept with min(1, p/q), else draw from the residual;
 *   'draft'       only the draft: x ~ q (never checked);
 *   'wrong'       a deliberately wrong fix: on a rejection draw from p itself instead of the residual.
 * Returns the counts per token.
 */
export function firstTokenCounts({ p, q, trials, rng, mode = 'speculative' }) {
  const counts = new Int32Array(p.length);
  const res = mode === 'speculative' ? residual(p, q) : null;
  for (let n = 0; n < trials; n++) {
    const x = sampleFrom(q, rng.next());
    if (mode === 'draft') { counts[x]++; continue; }
    if (rng.next() < acceptChance(p[x], q[x])) counts[x]++;
    else counts[sampleFrom(mode === 'wrong' ? p : res, rng.next())]++;
  }
  return counts;
}

/** Regularised upper incomplete gamma function Q(a, x) (Numerical Recipes); the chi-square p-value is Q(df / 2, χ² / 2). */
export function gammaQ(a, x) {
  if (x <= 0) return 1;
  const lgamma = (z) => {
    const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
    let y = z, tmp = z + 5.5;
    tmp -= (z + 0.5) * Math.log(tmp);
    let ser = 1.000000000190015;
    for (let j = 0; j < 6; j++) ser += c[j] / ++y;
    return -tmp + Math.log((2.5066282746310005 * ser) / z);
  };
  const gln = lgamma(a);
  if (x < a + 1) {
    let ap = a, sum = 1 / a, del = sum;
    for (let n = 0; n < 500; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-14) break; }
    return 1 - sum * Math.exp(-x + a * Math.log(x) - gln);
  }
  let b = x + 1 - a, c = 1e300, d = 1 / b, hh = d;
  for (let i = 1; i < 500; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const del = d * c;
    hh *= del;
    if (Math.abs(del - 1) < 1e-14) break;
  }
  return Math.exp(-x + a * Math.log(x) - gln) * hh;
}

/**
 * Pearson's chi-square test of the counts against the probabilities p. The tokens are sorted by their expected count and pooled,
 * smallest first, until each bin expects at least `minExpected` (the usual rule of thumb for the test to be valid is 5).
 * @returns {{stat: number, df: number, bins: number, pValue: number}}
 */
export function chiSquare(counts, p, { minExpected = 5 } = {}) {
  let total = 0;
  for (const c of counts) total += c;
  const order = Array.from(p.keys()).filter((i) => p[i] > 0 || counts[i] > 0).sort((a, b) => p[a] - p[b]);
  const bins = [];
  let obs = 0, exp = 0;
  for (const i of order) {
    obs += counts[i]; exp += p[i] * total;
    if (exp >= minExpected) { bins.push([obs, exp]); obs = 0; exp = 0; }
  }
  if (obs > 0 || exp > 0) { // the rest is too small to stand alone: join the last bin
    if (bins.length) { bins[bins.length - 1][0] += obs; bins[bins.length - 1][1] += exp; } else bins.push([obs, exp]);
  }
  let stat = 0;
  for (const [o, e] of bins) stat += (o - e) ** 2 / e;
  const df = Math.max(1, bins.length - 1);
  return { stat, df, bins: bins.length, pValue: gammaQ(df / 2, stat / 2) };
}
