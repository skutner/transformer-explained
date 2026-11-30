// Chapter 2 helpers that need no DOM (so Node can run them): the words on the map, the embedding tables
// (learned, random start), neighbours, group averages, and the toy one-hot example.

import { makeRng, randn, tensor, matmul, embedding } from '../../engine/index.js';
import { embeddingMap, embeddingRows, nearestTokens, cosine } from '../../model/inspect.js';
import { generateCorpus } from '../../model/corpus.js';

/** Meaning groups (colors on the map) and languages (marker shapes). */
export const KINDS = ['animals', 'people', 'surfaces', 'foods', 'places'];
export const LANGS = ['en', 'ro'];

/**
 * The words on the map: whole-word tokens of the demo vocabulary. A word in the middle of a sentence carries its
 * leading space (" cat"); the first word of a Romanian sentence has none ("Pisica"), because it follows a line break.
 */
export const WORDS = {
  animals: {
    en: [' cat', ' dog', ' bird', ' fox', ' mouse', ' horse', ' duck'],
    ro: ['Pisica', 'Câinele', 'Pasărea', 'Vulpea', 'Șoarecele', 'Calul', 'Rața'],
  },
  people: {
    en: [' boy', ' girl', ' man', ' woman', ' child', ' teacher'],
    ro: ['Băiatul', 'Fata', 'Omul', 'Femeia', 'Copilul', 'Profesorul'],
  },
  surfaces: {
    en: [' mat', ' rug', ' bed', ' chair', ' sofa', ' floor', ' table', ' box', ' roof', ' wall'],
    ro: [' covor', ' pat', ' scaun', ' canapea', ' podea', ' masă', ' cutie', ' acoperiș', ' zid'],
  },
  foods: {
    en: [' milk', ' bone', ' cheese', ' seeds', ' apple', ' bread'],
    ro: [' lapte', ' brânză', ' semințe', ' pâine', ' măr', ' os'],
  },
  places: {
    en: [' park', ' house', ' river', ' school', ' garden', ' market', ' forest'],
    ro: [' parc', ' râu', ' școală', ' grădină', ' piață', ' pădure'],
  },
};

/** Printable form of a token piece: a leading space becomes the visible-space mark ␣, control and raw bytes stay visible. */
export function pieceLabel(piece) {
  if (piece === ' ') return '␣';
  if (piece === '\n') return '↵';
  if (piece.length === 1 && piece.charCodeAt(0) < 32) return `<0x${piece.charCodeAt(0).toString(16).toUpperCase().padStart(2, '0')}>`;
  return piece.startsWith(' ') ? '␣' + piece.slice(1) : piece;
}

/** Resolve every map word to its single token id. Throws when a word is not exactly one token. */
export function resolveWords(tok) {
  const items = [];
  for (const kind of KINDS) {
    for (const lang of LANGS) {
      for (const piece of WORDS[kind][lang]) {
        const ids = tok.encode(piece);
        if (ids.length !== 1) throw new Error(`ch02: "${piece}" is ${ids.length} tokens, not one`);
        items.push({ id: ids[0], piece, label: pieceLabel(piece), kind, lang, group: `${kind}-${lang}` });
      }
    }
  }
  return items;
}

/** The demo corpus, regenerated from the settings recorded in the model file. */
export function corpusText(corpusSettings) {
  return generateCorpus(corpusSettings);
}

/** The token ids that really occur in the training text. */
export function seenTokens(tok, text) {
  return new Set(tok.encode(text));
}

const top = (counts) => {
  let best = null, total = 0;
  for (const [k, n] of counts) { total += n; if (!best || n > best[1]) best = [k, n]; }
  return best ? { word: best[0], share: best[1] / total } : null;
};

/**
 * Habits of the training text that the prose points to, read from the text itself (never typed):
 * which spot each animal usually sits on, what each animal eats, and which Romanian adjectives follow which noun.
 */
export function corpusFacts(text) {
  const lines = text.split('\n');
  const trim = (w) => w.trim();
  const animals = WORDS.animals.en.map(trim);
  const spots = new Map(animals.map((a) => [a, new Map()]));
  const foods = new Map(animals.map((a) => [a, new Map()]));
  const roPeople = WORDS.people.ro;
  const adj = new Map(roPeople.map((w) => [w, new Set()]));
  const bump = (m, k) => m.set(k, (m.get(k) || 0) + 1);
  for (const line of lines) {
    let m = /^The (\w+) (?:sat|slept|lay|stood) on the (\w+)\.$/.exec(line);
    if (m && spots.has(m[1])) { bump(spots.get(m[1]), m[2]); continue; }
    m = /^The (\w+) (?:ate|drank) the (\w+)\.$/.exec(line);
    if (m && foods.has(m[1])) { bump(foods.get(m[1]), m[2]); continue; }
    m = /^(\p{L}+) este (\p{L}+)\.$/u.exec(line);
    if (m && adj.has(m[1])) adj.get(m[1]).add(m[2]);
  }
  const favourites = animals.map((a) => ({ animal: a, ...top(spots.get(a)) })).filter((f) => f.share >= 0.5);
  const food = Object.fromEntries(animals.map((a) => [a, top(foods.get(a))?.word]));
  // An adjective that Fata and Femeia both take in its feminine form (-ă), and that Băiatul takes without the -ă
  const fem = [...adj.get('Fata')].filter((a) => adj.get('Femeia').has(a) && a.endsWith('ă') && adj.get('Băiatul').has(a.slice(0, -1)))
    .sort((a, b) => a.length - b.length || a.localeCompare(b, 'ro'));
  return { favourites, food, adjFem: fem[0] ?? null, adjMasc: fem[0] ? fem[0].slice(0, -1) : null };
}

// ---------- tables ----------

/** A table is { V, d, data } with data row-major [V, d]: one embedding row per token. */
export function learnedTable(model) {
  const [V, d] = model.wte.weight.shape;
  return { V, d, data: model.wte.weight.data };
}

/**
 * The random table the demo model started training from. The model draws its token table first from makeRng(seed)
 * with standard deviation initStd (nn.js, GPT constructor), so these are the very numbers the run began with.
 */
export function startTable(config) {
  const t = randn([config.vocabSize, config.dModel], makeRng(config.seed), config.initStd);
  return { V: config.vocabSize, d: config.dModel, data: t.data };
}

/** The output table (lm_head) read per token: column j of the [d, V] matrix is token j's output vector. */
export function outputTable(model) {
  const [d, V] = model.lm_head.weight.shape;
  const src = model.lm_head.weight.data;
  const data = new Float32Array(V * d);
  for (let j = 0; j < V; j++) for (let k = 0; k < d; k++) data[j * d + k] = src[k * V + j];
  return { V, d, data };
}

export const rowOf = (table, id) => table.data.subarray(id * table.d, (id + 1) * table.d);
const asModel = (table) => ({ wte: { weight: { data: table.data, shape: [table.V, table.d] } } });

export function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
export const norm = (a) => Math.sqrt(dot(a, a));
export { cosine };

/** Everything the similarity widget and the worked example show for two tokens. */
export function pairStats(table, idA, idB) {
  const a = rowOf(table, idA), b = rowOf(table, idB);
  const products = Float64Array.from(a, (v, i) => v * b[i]);
  const d = dot(a, b), na = norm(a), nb = norm(b);
  return { a, b, products, dot: d, normA: na, normB: nb, cos: d / (na * nb || 1) };
}

/** Average cosine between two groups of ids (pairs of the same token are left out). */
export function meanCosine(table, idsA, idsB) {
  let s = 0, n = 0;
  for (const i of idsA) for (const j of idsB) {
    if (i === j) continue;
    s += cosine(rowOf(table, i), rowOf(table, j));
    n++;
  }
  return n ? s / n : 0;
}

/** Nearest tokens by cosine. `pool` is a Set of allowed ids (null = every token). */
export function neighbours(table, tok, id, k, pool = null) {
  return nearestTokens(asModel(table), tok, id, k, { filter: pool ? (_t, j) => pool.has(j) : undefined });
}

/** For each item, the cosine of its best match among the other items (a "how close is the closest" level). */
export function bestMatchLevels(table, ids) {
  return ids.map((i) => {
    let best = -Infinity;
    for (const j of ids) if (j !== i) best = Math.max(best, cosine(rowOf(table, i), rowOf(table, j)));
    return best;
  });
}

/**
 * Two-dimensional map of the items (principal component analysis, from inspect.js) and how much of the spread
 * of the d numbers the two directions keep.
 */
export function computeMap(table, tok, items) {
  const ids = items.map((it) => it.id);
  const { points } = embeddingMap(asModel(table), tok, ids);
  const rows = embeddingRows(asModel(table), ids);
  const n = rows.length, d = table.d;
  const mean = new Float64Array(d);
  for (const r of rows) for (let j = 0; j < d; j++) mean[j] += r[j] / n;
  let total = 0;
  for (const r of rows) for (let j = 0; j < d; j++) total += (r[j] - mean[j]) ** 2;
  total /= n;
  let vx = 0, vy = 0;
  for (const p of points) { vx += p.x * p.x; vy += p.y * p.y; }
  return {
    points: points.map((p, i) => ({ ...items[i], x: p.x, y: p.y })),
    shareX: total ? vx / n / total : 0,
    shareY: total ? vy / n / total : 0,
  };
}

// ---------- the toy example of the first section ----------

/** A tiny table E (6 tokens, 4 numbers each) from the engine with a fixed seed. */
export function toyExample() {
  const V = 6, d = 4;
  const E = randn([V, d], makeRng(7), 1);
  const rows = Array.from({ length: V }, (_, i) => Array.from(E.data.subarray(i * d, (i + 1) * d)));
  /** One-hot times E with the engine's matmul, and the same thing by picking the row. */
  const lookup = (id) => {
    const oneHot = new Float32Array(V);
    oneHot[id] = 1;
    const viaMatmul = matmul(tensor(oneHot, [1, V]), E);
    const viaRow = embedding(E, Int32Array.of(id), [1]);
    const products = rows.map((r, i) => r.map((v) => oneHot[i] * v)); // products[i][j] = one_hot[i] * E[i][j]
    return { oneHot: Array.from(oneHot), viaMatmul: Array.from(viaMatmul.data), viaRow: Array.from(viaRow.data), products };
  };
  return { V, d, rows, lookup };
}
