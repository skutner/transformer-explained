// Chapter 5 (Position): everything the widgets and the prose numbers need that has no DOM, so Node can run it.
//   - the order-blind demo: a small engine Attention on made-up word vectors, in any word order
//   - the sinusoidal position table of the engine
//   - the RoPE pairs, computed with the engine's rope op
// The numbers on the page come from here; nothing is typed by hand.

import {
  Attention, GPT, makeRng, randn, tensor, reshape, matmul, transpose, mulScalar, softmax, causalMask, rope,
} from '../../engine/index.js';

/** Float32 arithmetic: two sums that add the same numbers in another order differ by about 1e-7. Above this, two numbers are different. */
export const SAME = 1e-5;

// ---------------------------------------------------------------------------------------------------------
// The order-blind demo
// ---------------------------------------------------------------------------------------------------------

/** The running example, one word per token. ␣ marks the space that belongs to the token. */
export const WORDS = ['The', '␣cat', '␣sat', '␣on', '␣the', '␣mat'];
const T = WORDS.length;

export const TOY = { d: 8, seed: 11, wordSeed: 5, initStd: 0.4 };
export const MODES = ['none', 'added', 'rope'];

/** An order is a list: slot s holds the word `order[s]` (an index into WORDS). */
export const ORIGINAL = [0, 1, 2, 3, 4, 5];
export const SWAPPED = [0, 5, 2, 3, 4, 1]; // "The mat sat on the cat."
export const NEIGHBOURS = [0, 2, 1, 3, 4, 5]; // "The sat cat on the mat." (two neighbours trade places)

/** A shuffled order for a seed: never the original order and never one of the two swaps above. */
export function shuffledOrder(seed) {
  const rng = makeRng(1000 + seed);
  for (let tries = 0; tries < 50; tries++) {
    const order = rng.shuffle(ORIGINAL.slice());
    const same = (a) => a.every((w, i) => w === order[i]);
    if (![ORIGINAL, SWAPPED, NEIGHBOURS].some(same)) return order;
  }
  return [5, 4, 3, 2, 1, 0];
}

/** The sinusoidal table of the engine, [length, dim], read from a GPT built with positions: 'sinusoidal'. */
export function sinusoidalTable(length, dim) {
  const gpt = new GPT({ vocabSize: 4, contextLength: length, dModel: dim, nLayers: 1, nHeads: 1, positions: 'sinusoidal', seed: 1 });
  const t = gpt._sinTable;
  return { length, dim, data: Float64Array.from(t.data), row: (p) => Float64Array.from(t.data.subarray(p * dim, (p + 1) * dim)) };
}

const attnConfig = (positions) => ({ dModel: TOY.d, nHeads: 1, positions, initStd: TOY.initStd, seed: TOY.seed, bias: false });

/**
 * The toy: one made-up vector per word, one attention head with seeded weights (no positions), the same
 * weights again with RoPE, and a sinusoidal table to add to the word vectors.
 */
export function makeToy() {
  const rng = makeRng(TOY.wordSeed);
  const vectors = WORDS.map(() => Float64Array.from(randn([TOY.d], rng, 1).data));
  return {
    d: TOY.d, T, vectors,
    attnNone: new Attention(attnConfig('none')),
    attnRope: new Attention(attnConfig('rope')),
    table: sinusoidalTable(T, TOY.d),
  };
}

/** x for an order: [1, T, d]; with mode 'added' the position vector of each slot is added to the word vector. */
function inputFor(toy, order, mode) {
  const x = new Float32Array(T * toy.d);
  order.forEach((w, s) => {
    for (let k = 0; k < toy.d; k++) x[s * toy.d + k] = toy.vectors[w][k] + (mode === 'added' ? toy.table.data[s * toy.d + k] : 0);
  });
  return tensor(x, [1, T, toy.d]);
}

/**
 * One head of attention over the six words in the given order, in plain engine ops.
 *   mode: 'none' (no positions), 'added' (sinusoidal vectors added to the words) or 'rope' (queries and keys rotated)
 *   mask: true for the causal mask (a word sees itself and the words before it), false for no mask
 * Returns { scores, weights, out } as plain arrays in slot order: scores [T*T] before the mask and the softmax
 * (row = the asking slot, column = the slot it looks at), weights [T*T], out [T*d].
 * With mask = true the result is the engine's own Attention.forward (see enginePath), and the check proves it.
 */
export function attend(toy, order, mode, mask) {
  const attn = mode === 'rope' ? toy.attnRope : toy.attnNone;
  const x = inputFor(toy, order, mode);
  const hd = attn.headDim;
  const positions = Int32Array.from({ length: T }, (_, s) => s);
  let q = reshape(attn.q.apply(x), [1, 1, T, hd]);
  let k = reshape(attn.k.apply(x), [1, 1, T, hd]);
  const v = reshape(attn.v.apply(x), [1, 1, T, hd]);
  if (mode === 'rope') {
    q = rope(q, positions, attn.ropeBase);
    k = rope(k, positions, attn.ropeBase);
  }
  const scores = mulScalar(matmul(q, transpose(k, 2, 3)), 1 / Math.sqrt(hd));
  const weights = softmax(mask ? causalMask(scores) : scores);
  const mixed = reshape(matmul(weights, v), [1, T, hd]);
  const out = attn.o.apply(mixed);
  return { scores: Float64Array.from(scores.data), weights: Float64Array.from(weights.data), out: Float64Array.from(out.data) };
}

/** The same thing through the engine's Attention.forward (always causal), for the check. */
export function enginePath(toy, order, mode) {
  const attn = mode === 'rope' ? toy.attnRope : toy.attnNone;
  const out = attn.forward(inputFor(toy, order, mode), { recordAttention: true });
  return { weights: Float64Array.from(attn.lastAttention.data), out: Float64Array.from(out.data) };
}

const maxAbsDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

/**
 * Put two runs side by side, word by word. `before` and `after` are orders. For each word it reports its slot,
 * its output in both orders, the largest difference, the words it can see (mask: itself and the words before it),
 * and whether those two sets are the same.
 * Pair scores are in word terms too: score(a, b) is what word a's query gives to word b's key.
 */
export function compare(toy, before, after, mode, mask) {
  const A = attend(toy, before, mode, mask), B = attend(toy, after, mode, mask);
  const d = toy.d;
  const slot = (order) => order.reduce((m, w, s) => { m[w] = s; return m; }, []);
  const sa = slot(before), sb = slot(after);
  const seen = (order, s) => (mask ? order.slice(0, s + 1) : order.slice()).sort((x, y) => x - y);
  const words = WORDS.map((_, w) => {
    const oa = A.out.subarray(sa[w] * d, (sa[w] + 1) * d), ob = B.out.subarray(sb[w] * d, (sb[w] + 1) * d);
    const setA = seen(before, sa[w]), setB = seen(after, sb[w]);
    return {
      word: w, slotBefore: sa[w], slotAfter: sb[w], outBefore: Array.from(oa), outAfter: Array.from(ob),
      diff: maxAbsDiff(oa, ob), same: maxAbsDiff(oa, ob) < SAME,
      seenBefore: setA, seenAfter: setB, sameSet: setA.length === setB.length && setA.every((x, i) => x === setB[i]),
    };
  });
  const score = (run, sl, a, b) => run.scores[sl[a] * T + sl[b]];
  const weight = (run, sl, a, b) => run.weights[sl[a] * T + sl[b]];
  const pair = (a, b) => ({
    a, b, scoreBefore: score(A, sa, a, b), scoreAfter: score(B, sb, a, b),
    weightBefore: weight(A, sa, a, b), weightAfter: weight(B, sb, a, b),
    distBefore: sa[a] - sa[b], distAfter: sb[a] - sb[b],
  });
  return {
    before, after, mode, mask, A, B, words, pair,
    allSame: words.every((w) => w.same),
    maxDiff: Math.max(...words.map((w) => w.diff)),
  };
}

// ---------------------------------------------------------------------------------------------------------
// Sinusoidal positions
// ---------------------------------------------------------------------------------------------------------

export const SIN = { length: 64, dim: 64 };

/** A number with the typographic minus. */
export const fx = (v, digits = 2) => {
  if (!Number.isFinite(v)) return '–';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? '−' + s : s;
};

export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

/** Dot product of the position vectors of two positions, from the engine's table. */
export const peDot = (table, p, q) => dot(table.row(p), table.row(q));

// ---------------------------------------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------------------------------------

export const ROPE = { D: 8, seed: 3, bases: [10000, 100] };

/** The positions used in the worked examples of the math details. */
export const EXAMPLE = {
  sin: { pairs: [[5, 9], [30, 34], [5, 45]], same: 12, small: [0, 1, 5] },
  rope: { a: [2, 5], shift: 5, c: [2, 8], base: 10000 },
};

/** A query and a key of one head, D numbers each (made up, from a seed). */
export function ropeVectors({ D = ROPE.D, seed = ROPE.seed } = {}) {
  const rng = makeRng(seed);
  const q = Float64Array.from(randn([D], rng, 1).data);
  const k = Float64Array.from(randn([D], rng, 1).data);
  return { q, k, D };
}

/** The engine's rope op on one vector at one position. */
export function rotateAt(v, position, base) {
  const D = v.length;
  const out = rope(tensor(Float32Array.from(v), [1, 1, 1, D]), Int32Array.of(position), base);
  return Float64Array.from(out.data);
}

/** The speed of pair i: radians per position, base^(-2i/D). */
export const theta = (i, D, base) => Math.pow(base, (-2 * i) / D);

/**
 * q at position m and k at position n, pair by pair.
 * Each pair has the original arrows, the rotated arrows and what that pair adds to the dot product.
 */
export function ropeState(vecs, m, n, base) {
  const { q, k, D } = vecs;
  const rq = rotateAt(q, m, base), rk = rotateAt(k, n, base);
  const pairs = Array.from({ length: D / 2 }, (_, i) => {
    const a = [q[2 * i], q[2 * i + 1]], b = [k[2 * i], k[2 * i + 1]];
    const ra = [rq[2 * i], rq[2 * i + 1]], rb = [rk[2 * i], rk[2 * i + 1]];
    return { i, theta: theta(i, D, base), q: a, k: b, rq: ra, rk: rb, part: ra[0] * rb[0] + ra[1] * rb[1] };
  });
  return { m, n, base, rq, rk, pairs, dot: dot(rq, rk), plain: dot(q, k) };
}

/** <q, R_{n-m} k>: the same dot product written with one rotation by the distance (the engine's rope again). */
export function ropeRelativeDot(vecs, m, n, base) {
  return dot(vecs.q, rotateAt(vecs.k, n - m, base));
}

// ---------------------------------------------------------------------------------------------------------
// The numbers of the prose
// ---------------------------------------------------------------------------------------------------------

const signed = (n) => (n < 0 ? '−' : '') + Math.abs(n);
const num = (v, digits = 3) => (Number.isFinite(v) ? (Math.abs(v) < 5e-4 && v !== 0 ? v.toExponential(1) : v.toFixed(digits)).replace('-', '−') : '–');
/** "[0.84, 0.54, …]" with `shown` numbers out of the vector. */
export const vec = (arr, shown = 4, digits = 3) => `[${Array.from(arr).slice(0, shown).map((v) => num(v, digits)).join(', ')}${arr.length > shown ? ', …' : ''}]`;
export const sci = (v) => {
  if (v === 0) return '0';
  const [m, e] = v.toExponential(1).split('e');
  return `${m} × 10${String(Number(e)).replace('-', '⁻').replace(/\d/g, (c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c])}`;
};

/** Every number in the chapter's prose, keyed as in the HTML (<span data-value="ch05-…">). */
export function proseValues(toy) {
  const v = {};
  // --- order-blind: the widget's own default numbers, reproduced for the math details ---
  const cmp = compare(toy, ORIGINAL, SWAPPED, 'none', false);
  const cat = cmp.words[1];
  v['ch05-ob-cat-before'] = vec(cat.outBefore, 3);
  v['ch05-ob-cat-after'] = vec(cat.outAfter, 3);
  v['ch05-ob-maxdiff'] = sci(cmp.maxDiff);
  v['ch05-ob-d'] = toy.d;
  const masked = compare(toy, ORIGINAL, NEIGHBOURS, 'none', true);
  v['ch05-ob-masked-same-n'] = masked.words.filter((w) => w.same).length;
  v['ch05-ob-masked-n'] = masked.words.length;
  const pair = cmp.pair(1, 2); // the score of ␣cat's query against ␣sat's key, in both orders
  v['ch05-ob-pair-before'] = num(pair.scoreBefore);
  v['ch05-ob-pair-after'] = num(pair.scoreAfter);
  const ropePair = compare(toy, ORIGINAL, SWAPPED, 'rope', false).pair(1, 2);
  v['ch05-ob-rope-before'] = num(ropePair.scoreBefore);
  v['ch05-ob-rope-after'] = num(ropePair.scoreAfter);
  // n - m for the pair: where the key's word stands minus where the query's word stands
  v['ch05-ob-rope-off-before'] = signed(-ropePair.distBefore);
  v['ch05-ob-rope-off-after'] = signed(-ropePair.distAfter);
  v['ch05-ob-T'] = T;

  // --- learned positions: GPT-2 scale (context size from the GPT-2 report, width of the smallest model) ---
  v['ch05-gpt2-ctx'] = (1024).toLocaleString('en-US');
  v['ch05-gpt2-d'] = String(768);
  v['ch05-gpt2-pos-table'] = (1024 * 768).toLocaleString('en-US');

  // --- sinusoidal ---
  const small = sinusoidalTable(8, 8);
  v['ch05-sin-small-d'] = 8;
  const [sm0, sm1, sm2] = EXAMPLE.sin.small;
  v['ch05-sin-s0'] = sm0; v['ch05-sin-s1'] = sm1; v['ch05-sin-s2'] = sm2;
  v['ch05-sin-row0'] = vec(small.row(sm0), 8, 2);
  v['ch05-sin-row1'] = vec(small.row(sm1), 8, 3);
  v['ch05-sin-row5'] = vec(small.row(sm2), 8, 3);
  v['ch05-sin-omega'] = vec(Array.from({ length: 4 }, (_, i) => Math.pow(10000, (-2 * i) / 8)), 4, 3);
  const big = sinusoidalTable(SIN.length, SIN.dim);
  v['ch05-sin-n'] = SIN.length;
  v['ch05-sin-d'] = SIN.dim;
  const [pa, pb, pc] = EXAMPLE.sin.pairs;
  v['ch05-sin-pa1'] = pa[0]; v['ch05-sin-pa2'] = pa[1];
  v['ch05-sin-pb1'] = pb[0]; v['ch05-sin-pb2'] = pb[1];
  v['ch05-sin-pc1'] = pc[0]; v['ch05-sin-pc2'] = pc[1];
  v['ch05-sin-same-pos'] = EXAMPLE.sin.same;
  v['ch05-sin-dot-a'] = num(peDot(big, pa[0], pa[1]), 3);
  v['ch05-sin-dot-b'] = num(peDot(big, pb[0], pb[1]), 3);
  v['ch05-sin-dot-far'] = num(peDot(big, pc[0], pc[1]), 3);
  v['ch05-sin-dot-same'] = num(peDot(big, EXAMPLE.sin.same, EXAMPLE.sin.same), 3);
  v['ch05-sin-wave-fast'] = num(2 * Math.PI, 2);
  v['ch05-sin-wave-slow'] = Math.round(2 * Math.PI * 10000).toLocaleString('en-US');

  // --- RoPE worked example (the widget's vectors; D numbers, D/2 pairs) ---
  const vecs = ropeVectors();
  const { base } = EXAMPLE.rope;
  const [m1, n1] = EXAMPLE.rope.a, s1 = EXAMPLE.rope.shift, [m3, n3] = EXAMPLE.rope.c;
  const a = ropeState(vecs, m1, n1, base), b = ropeState(vecs, m1 + s1, n1 + s1, base), c = ropeState(vecs, m3, n3, base);
  Object.assign(v, {
    'ch05-rope-m1': m1, 'ch05-rope-n1': n1, 'ch05-rope-d1': n1 - m1, 'ch05-rope-shift': s1,
    'ch05-rope-m2': m1 + s1, 'ch05-rope-n2': n1 + s1, 'ch05-rope-n3': n3, 'ch05-rope-d3': n3 - m3,
    'ch05-rope-base': base.toLocaleString('en-US').replace(/,/g, ''),
  });
  v['ch05-rope-D'] = vecs.D;
  v['ch05-rope-pairs'] = vecs.D / 2;
  v['ch05-rope-q0'] = vec(a.pairs[0].q, 2, 3);
  v['ch05-rope-k0'] = vec(a.pairs[0].k, 2, 3);
  v['ch05-rope-theta0'] = num(a.pairs[0].theta, 3);
  v['ch05-rope-theta1'] = num(a.pairs[1].theta, 3);
  v['ch05-rope-theta-last'] = num(a.pairs[a.pairs.length - 1].theta, 3);
  v['ch05-rope-q0-rot'] = vec(a.pairs[0].rq, 2, 3);
  v['ch05-rope-k0-rot'] = vec(a.pairs[0].rk, 2, 3);
  v['ch05-rope-part0'] = num(a.pairs[0].part, 3);
  v['ch05-rope-dot-a'] = num(a.dot, 4);
  v['ch05-rope-dot-b'] = num(b.dot, 4);
  v['ch05-rope-dot-rel'] = num(ropeRelativeDot(vecs, m1, n1, base), 4);
  v['ch05-rope-dot-c'] = num(c.dot, 4);
  v['ch05-rope-dot-plain'] = num(a.plain, 4);
  return v;
}
