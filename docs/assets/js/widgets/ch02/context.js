// Everything the three widgets and the prose numbers need, computed once from the demo model.

import { getDemoModel } from '../../model/demo.js';
import { tokens } from '../../model/inspect.js';
import {
  KINDS, LANGS, resolveWords, seenTokens, learnedTable, startTable, outputTable, computeMap, meanCosine,
  bestMatchLevels, neighbours, pairStats, rowOf, toyExample, pieceLabel,
} from './data.js';
import { fx } from './strip.js';

export const GROUPS = KINDS.flatMap((kind) => LANGS.map((lang) => `${kind}-${lang}`));
export const RUNNING = { en: 'The cat sat on the mat.', ro: 'Pisica stă pe covor.' };

const idle = () => new Promise((r) => (window.requestIdleCallback ? window.requestIdleCallback(() => r(), { timeout: 300 }) : setTimeout(r, 30)));

export async function buildContext() {
  const { model, tokenizer: tok, manifest } = await getDemoModel();
  await idle(); // the first paint comes before any of the work below
  const items = resolveWords(tok);
  const byId = new Map(items.map((it) => [it.id, it]));
  const idsOf = (pred) => items.filter(pred).map((it) => it.id);
  const groupIds = Object.fromEntries(GROUPS.map((g) => [g, idsOf((it) => it.group === g)]));
  const kindIds = Object.fromEntries(KINDS.map((k) => [k, idsOf((it) => it.kind === k)]));

  const learned = learnedTable(model);
  const start = startTable(manifest.config);
  const output = outputTable(model);
  const seen = seenTokens(tok, manifest.meta.settings.corpus);
  const mapIds = items.map((it) => it.id);
  const mapPool = new Set(mapIds);

  const tables = { learned, start };
  const maps = { learned: computeMap(learned, tok, items), start: computeMap(start, tok, items) };
  const matrix = (table) => {
    const n = GROUPS.length;
    const m = new Float64Array(n * n);
    GROUPS.forEach((a, i) => GROUPS.forEach((b, j) => { m[i * n + j] = meanCosine(table, groupIds[a], groupIds[b]); }));
    return m;
  };
  const matrices = { learned: matrix(learned), start: matrix(start) };
  const avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const startBest = bestMatchLevels(start, mapIds);
  const learnedBest = bestMatchLevels(learned, mapIds);
  const chance = { mean: avg(startBest), max: Math.max(...startBest), trained: avg(learnedBest), sd: 1 / Math.sqrt(learned.d) };

  const ctx = {
    model, tok, manifest, items, byId, groupIds, kindIds, tables, output, seen, mapPool, maps, matrices, chance,
    V: learned.V, d: learned.d, learned, start,
  };
  ctx.values = proseValues(ctx);
  return ctx;
}

const ONE = (tok, piece) => tok.encode(piece)[0];
const int = (n) => Number(n).toLocaleString('en-US');

/** Every number in the chapter's prose. The page marks the place with <span data-value="key">; ui/values.js fills it. */
function proseValues(ctx) {
  const { tok, learned: T, output: O, V, d, kindIds, seen, mapPool, manifest, chance } = ctx;
  const id = (p) => ONE(tok, p);
  const stats = (a, b) => pairStats(T, id(a), id(b));
  const catDog = stats(' cat', ' dog');
  const foxHorse = stats(' fox', ' horse');
  const cos = (a, b) => fx(stats(a, b).cos);
  const within = (ids, table = T) => fx(meanCosine(table, ids, ids));
  const between = (a, b, table = T) => fx(meanCosine(table, a, b));
  const subj = [...kindIds.animals, ...kindIds.people];
  const final = [...kindIds.surfaces, ...kindIds.foods, ...kindIds.places];
  const groupWithin = (g) => fx(meanCosine(T, ctx.groupIds[g], ctx.groupIds[g]));

  const toy = toyExample();
  const toyId = 1;
  const toyLook = toy.lookup(toyId);
  const list = (arr) => `[${arr.map((v) => fx(v)).join(', ')}]`;
  const cat = id(' cat');
  const nn = neighbours(T, tok, cat, 3, mapPool).map((n) => `${pieceLabel(n.token)} (${fx(n.sim)})`);
  const joined = nn.length > 1 ? `${nn.slice(0, -1).join(', ')} and ${nn[nn.length - 1]}` : nn[0];

  let ioSum = 0;
  for (const i of seen) { const a = rowOf(T, i), b = rowOf(O, i); let dt = 0, na = 0, nb = 0; for (let k = 0; k < d; k++) { dt += a[k] * b[k]; na += a[k] * a[k]; nb += b[k] * b[k]; } ioSum += dt / Math.sqrt(na * nb); }

  const gpt2 = { V: 50257, d: 768 }; // Radford et al. (2019): vocabulary 50,257; smallest model d_model = 768
  const share = ctx.maps.learned.shareX + ctx.maps.learned.shareY;
  return {
    'ch02-n-tokens': tokens(tok, RUNNING.en).ids.length,
    'ch02-id-cat': String(cat),
    'ch02-V': int(V),
    'ch02-d': String(d),
    'ch02-table-size': int(V * d),
    'ch02-n-words': String(ctx.items.length),
    'ch02-share-total': `${Math.round(share * 100)}%`,
    'ch02-steps': int(manifest.meta.steps),
    'ch02-sentences': int(manifest.meta.settings.corpus.sentences),
    'ch02-seen': int(seen.size),
    'ch02-unseen': int(V - seen.size),
    'ch02-cat-row': rowOf(T, cat),
    'ch02-dog-row': rowOf(T, id(' dog')),
    'ch02-cat-dog-prod': catDog.products,
    'ch02-dot-cat-dog': fx(catDog.dot, 3),
    'ch02-norm-cat': fx(catDog.normA, 3),
    'ch02-norm-dog': fx(catDog.normB, 3),
    'ch02-cos-cat-dog': fx(catDog.cos),
    'ch02-cos3-cat-dog': fx(catDog.cos, 3),
    'ch02-cos3-fox-horse': fx(foxHorse.cos, 3),
    'ch02-dot-fox-horse': fx(foxHorse.dot, 3),
    'ch02-norm-fox': fx(foxHorse.normA, 3),
    'ch02-norm-horse': fx(foxHorse.normB, 3),
    'ch02-cos-fox-horse': fx(foxHorse.cos),
    'ch02-cos-vulpea-calul': cos('Vulpea', 'Calul'),
    'ch02-cos-cat-pisica': cos(' cat', 'Pisica'),
    'ch02-cos-dog-caine': cos(' dog', 'Câinele'),
    'ch02-cos-people-en': groupWithin('people-en'),
    'ch02-cos-people-ro': groupWithin('people-ro'),
    'ch02-cos-subj-final': between(subj, final),
    'ch02-cos-subj-within': within(subj),
    'ch02-cos-final-within': within(final),
    'ch02-cos-surf-within': within(kindIds.surfaces),
    'ch02-cos-food-within': within(kindIds.foods),
    'ch02-cos-place-within': within(kindIds.places),
    'ch02-cat-nn': joined,
    'ch02-chance-sd': chance.sd.toFixed(3),
    'ch02-chance-2sd': (2 * chance.sd).toFixed(2),
    'ch02-chance-mean': fx(chance.mean),
    'ch02-chance-max': fx(chance.max),
    'ch02-trained-mean': fx(chance.trained),
    'ch02-io-cos': fx(ioSum / seen.size),
    'ch02-in-surf-within': within(kindIds.surfaces),
    'ch02-in-surf-places': between(kindIds.surfaces, kindIds.places),
    'ch02-out-surf-within': within(kindIds.surfaces, O),
    'ch02-out-surf-places': between(kindIds.surfaces, kindIds.places, O),
    'ch02-toy-id': String(toyId),
    'ch02-toy-row-full': list(toy.rows[toyId]),
    'ch02-toy-matmul': list(toyLook.viaMatmul),
    'ch02-gpt2-d': String(gpt2.d),
    'ch02-gpt2-V': int(gpt2.V),
    'ch02-gpt2-table': `${((gpt2.V * gpt2.d) / 1e6).toFixed(1)} million`,
    'ch02-llama-d': String(4096), // Touvron et al. (2023): LLaMA 7B, dimension 4096
  };
}
