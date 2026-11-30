// What the heads of the demo model actually do, measured. DOM-free (the same code runs in Node and in the page).
//
// Every number the chapter says about the demo model's heads comes from here, computed from the model's real
// attention weights on sentences made by the training text's own recipe (corpus.js) with a fresh random seed.
//
// Queries and keys are read from attentionMaps(): maps[layer][head][query][key], rows sum to 1, future keys are 0.
// Head names are "L<layer>H<head>", counting from 0.

import { generateCorpus } from '../../model/corpus.js';
import { attentionMaps } from '../../model/inspect.js';
import { noGrad } from '../../engine/index.js';
import { headName } from './format.js';

export const SEED = 4242;           // different from the training text's seed (2026)
export const N_THE = 60;            // sentences for the "at the word the" measurements
export const N_ALL = 100;           // sentences for the all-words and head-pair measurements
export const N_ACC = 150;           // sentences for the removal test
export const PREFIX = 'The dog ate the bone.\n'; // a sentence put in front, to tell "the subject" from "the second token"

const tick = () => new Promise((r) => setTimeout(r, 0));
const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);

/** The sentences used. Type B has the shape "The X sat on the Y." (7 tokens); "ate" and "drank" sentences "The X ate the Y." (6 tokens). */
export function pickSentences(tok) {
  const lines = generateCorpus({ sentences: 2500, seed: SEED }).split('\n').filter(Boolean);
  const the = tok.encode(' the')[0], on = tok.encode(' on')[0];
  const english = lines.filter((l) => l.startsWith('The '));
  const typeB = [], typeAte = [], typeDrank = [];
  for (const s of english) {
    const ids = tok.encode(s);
    if (ids.length === 7 && ids[3] === on && ids[4] === the && ids[6] === tok.encode('.')[0]) typeB.push(s);
    else if (ids.length === 6 && ids[3] === the && /^The \w+ ate the \w+\.$/.test(s)) typeAte.push(s);
    else if (ids.length === 6 && ids[3] === the && /^The \w+ drank the \w+\.$/.test(s)) typeDrank.push(s);
  }
  return {
    typeB: typeB.slice(0, N_THE),
    typeAte: typeAte.slice(0, N_THE),
    typeDrank: typeDrank.slice(0, N_THE),
    all: english.slice(0, N_ALL),
    acc: lines.slice(0, N_ACC), // both languages, as in the training text
  };
}

/** Half the sum of |a - b|: 0 when two rows of weights are the same, 1 when they share no weight at all. */
export function rowDistance(a, b) {
  let s = 0;
  for (let j = 0; j < a.length; j++) s += Math.abs(a[j] - b[j]);
  return s / 2;
}

/** Next-token accuracy of the model's top choice on tokenized lines (each ends with a newline, as in the training text). */
export function accuracy(model, batches) {
  const V = model.config.vocabSize;
  let hit = 0, n = 0;
  for (const ids of batches) {
    const T = ids.length - 1;
    if (T < 1) continue;
    const logits = noGrad(() => model.forward(ids.subarray(0, T), 1, T)).data;
    for (let t = 0; t < T; t++) {
      let best = 0, bv = -Infinity;
      for (let j = 0; j < V; j++) { const v = logits[t * V + j]; if (v > bv) { bv = v; best = j; } }
      if (best === ids[t + 1]) hit++;
      n++;
    }
  }
  return { hit, n, acc: hit / n };
}

/**
 * Run fn() with some heads of one layer switched off: the rows of the output projection W_O that belong to those
 * heads are set to 0, so their results no longer reach the rest of the model. The weights are always put back.
 */
export function withoutHeads(model, layer, heads, fn) {
  const attn = model.blocks[layer].attn;
  const W = attn.o.weight;
  const cols = W.shape[1], hd = attn.headDim;
  const saved = heads.map((h) => W.data.slice(h * hd * cols, (h + 1) * hd * cols));
  try {
    for (const h of heads) W.data.fill(0, h * hd * cols, (h + 1) * hd * cols);
    return fn();
  } finally {
    heads.forEach((h, i) => W.data.set(saved[i], h * hd * cols));
  }
}

/**
 * The whole measurement. Heavy parts are cut into small steps with a pause in between (`pause`), so a page stays
 * responsive. Returns a plain object; see the field comments.
 */
export async function measureHeads(model, tok, { pause = tick, onProgress } = {}) {
  const L = model.blocks.length, H = model.config.nHeads, KV = model.config.nKVHeads;
  const nHeads = L * H;
  const idx = (l, h) => l * H + h;
  const sets = pickSentences(tok);
  const the = tok.encode(' the')[0], nl = tok.encode('\n')[0];
  let done = 0;
  const total = 10;
  const step = async (fn) => { const r = fn(); done++; onProgress?.(done / total); await pause(); return r; };

  const blank = () => Array.from({ length: nHeads }, () => ({ prev: 0, two: 0, subj: 0, first: 0, self: 0, n: 0 }));

  // ---- 1. At the word "the" in "The X sat on the Y.": where do the 8 heads look? (positions: The 0, X 1, verb 2, on 3, the 4)
  const typeB = await step(() => {
    const acc = blank();
    for (const s of sets.typeB) {
      const r = attentionMaps(model, tok, s);
      for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) {
        const row = r.maps[l][h][4], a = acc[idx(l, h)];
        a.prev += row[3]; a.two += row[2]; a.subj += row[1]; a.first += row[0]; a.self += row[4]; a.n++;
      }
    }
    return acc.map((a) => ({ prev: a.prev / a.n, two: a.two / a.n, subj: a.subj / a.n, first: a.first / a.n, self: a.self / a.n, n: a.n }));
  });

  // ---- 2. The same with a sentence in front: does the head follow the subject, or just the second token of the text?
  const after = await step(() => {
    const acc = Array.from({ length: nHeads }, () => ({ subj: 0, pos1: 0, two: 0, n: 0 }));
    for (const s of sets.typeB) {
      const r = attentionMaps(model, tok, PREFIX + s);
      const start = r.ids.lastIndexOf(nl) + 1;
      const q = start + 4;
      for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) {
        const row = r.maps[l][h][q], a = acc[idx(l, h)];
        a.subj += row[start + 1]; a.pos1 += row[1]; a.two += row[q - 2]; a.n++;
      }
    }
    return acc.map((a) => ({ subj: a.subj / a.n, pos1: a.pos1 / a.n, two: a.two / a.n }));
  });

  // ---- 3. Shorter sentences, "The X ate the Y." and "The X drank the Y." (the at position 3): the verb is the
  // previous word and the subject is 2 words back. The two verbs are kept apart because heads treat them differently.
  const shorter = (list) => {
    const acc = Array.from({ length: nHeads }, () => ({ verb: 0, subj: 0, n: 0 }));
    for (const s of list) {
      const r = attentionMaps(model, tok, s);
      for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) {
        const row = r.maps[l][h][3], a = acc[idx(l, h)];
        a.verb += row[2]; a.subj += row[1]; a.n++;
      }
    }
    return acc.map((a) => ({ verb: a.verb / a.n, subj: a.subj / a.n, n: a.n }));
  };
  const ate = await step(() => shorter(sets.typeAte));
  const drank = await step(() => shorter(sets.typeDrank));

  // ---- 4. All later words (4th token on) of English sentences: average share on the previous word, first word, subject, itself
  const allStats = await step(() => {
    const acc = Array.from({ length: nHeads }, () => ({ prev: 0, first: 0, subj: 0, self: 0, n: 0 }));
    let base = 0, baseN = 0;
    const pairSum = {};
    const pairN = {};
    for (const s of sets.all) {
      const r = attentionMaps(model, tok, s);
      const T = r.pieces.length;
      for (let q = 3; q < T; q++) {
        base += 1 / (q + 1); baseN++;
        for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) {
          const row = r.maps[l][h][q], a = acc[idx(l, h)];
          a.prev += row[q - 1]; a.first += row[0]; a.subj += row[1]; a.self += row[q]; a.n++;
        }
      }
      // how different are two heads of one layer? (rows 1.. of the map, a row 0 is always [1])
      for (let l = 0; l < L; l++) for (let i = 0; i < H; i++) for (let j = i + 1; j < H; j++) {
        let d = 0;
        for (let q = 1; q < T; q++) d += rowDistance(r.maps[l][i][q], r.maps[l][j][q]);
        const key = `${l}:${i}-${j}`;
        pairSum[key] = (pairSum[key] || 0) + d / (T - 1);
        pairN[key] = (pairN[key] || 0) + 1;
      }
    }
    const pairs = Object.keys(pairSum).map((key) => {
      const [l, ij] = key.split(':');
      const [i, j] = ij.split('-').map(Number);
      return { layer: Number(l), a: i, b: j, distance: pairSum[key] / pairN[key], shareKV: Math.floor(i / (H / KV)) === Math.floor(j / (H / KV)) };
    });
    return {
      heads: acc.map((a) => ({ prev: a.prev / a.n, first: a.first / a.n, subj: a.subj / a.n, self: a.self / a.n })),
      baseline: base / baseN,
      pairs,
    };
  });

  // ---- 5..9. Remove heads and see how often the top guess is still right
  const batches = sets.acc.map((s) => tok.encode(`${s}\n`));
  const baseAcc = await step(() => accuracy(model, batches));
  const single = [];
  for (let l = 0; l < L; l++) {
    // one step per layer (H passes), to keep each pause short
    const rows = await step(() => Array.from({ length: H }, (_, h) => {
      const r = withoutHeads(model, l, [h], () => accuracy(model, batches));
      return { layer: l, head: h, acc: r.acc, change: r.acc - baseAcc.acc };
    }));
    single.push(...rows);
  }
  const layers = await step(() => Array.from({ length: L }, (_, l) => {
    const r = withoutHeads(model, l, Array.from({ length: H }, (__, h) => h), () => accuracy(model, batches));
    return { layer: l, acc: r.acc, change: r.acc - baseAcc.acc };
  }));
  // (step 9 is the final tally, kept as a step so progress reaches 1)
  await step(() => null);

  const heads = Array.from({ length: nHeads }, (_, k) => {
    const l = Math.floor(k / H), h = k % H;
    return {
      layer: l, head: h, name: headName(l, h), kvHead: Math.floor(h / (H / KV)),
      the: typeB[k], after: after[k], ate: ate[k], drank: drank[k], all: allStats.heads[k],
      removed: single.find((s) => s.layer === l && s.head === h),
    };
  });
  return {
    heads, pairs: allStats.pairs, baselineAll: allStats.baseline, baselineThe: 1 / 5,
    accuracy: { base: baseAcc.acc, tokens: baseAcc.n, sentences: sets.acc.length, layers },
    counts: { typeB: sets.typeB.length, ate: sets.typeAte.length, drank: sets.typeDrank.length, all: sets.all.length },
    layersCount: L, headsPerLayer: H,
  };
}
