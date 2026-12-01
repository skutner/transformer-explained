// Chapter 13: every number the prose quotes, computed from the demo model with the engine's probabilities().
// DOM-free (Node runs it too). The values that need the repetition measurement or whole-line probabilities
// come from `measureValues` and `lineValues`, which run later; until then the prose shows "…".

import { probabilities } from '../../engine/index.js';
import { generateCorpus } from '../../model/corpus.js';
import { joinList } from '../../ui/words.js';
import { fmtInt } from '../../ui/util.js';
import { PROMPTS, MEASURE, view, label, keptCount, generateText, linePrefixSteps, summarise } from './core.js';
import { prob, bits } from './bars.js';

const p3 = (x) => x.toFixed(3);
const commas = (items) => items.join(', ');
const percent = (x) => `${(x * 100).toFixed(0)}%`;
export const PENDING = '…';

/** The prompt contexts every widget shares: { model, tok, V, dists, orders }. */
export function buildContext(model, tok, { distribution, rankOrder }) {
  const dists = {}, orders = {};
  for (const p of PROMPTS) {
    dists[p.id] = distribution(model, tok, p.text);
    orders[p.id] = rankOrder(dists[p.id].logits);
  }
  return { model, tok, V: model.config.vocabSize, dists, orders };
}

/**
 * The values that contain a word ("a, b and c"): built again on every language change (the word is in the value).
 * `lang` is 'en' or 'ro' (words.js); DOM-free callers pass it explicitly.
 */
export function languageValues(ctx, lang = 'en') {
  const { tok, dists, orders } = ctx;
  const piece = (id) => label(tok.vocab[id]);
  const at = (id, s) => view(dists[id].logits, s, orders[id]);
  const cat = at('cat', { temperature: 1 }), girl = at('girl', { temperature: 1 }), dog = at('dog', { temperature: 1 });
  const list = (items) => joinList(items, 'and', lang);
  const v = {};
  const terms = cat.rows.slice(0, 3).map((r) => -r.base * Math.log2(r.base));
  v['ch13-md-terms'] = list(terms.map(p3));
  const dogKept = probabilities(dists.dog.logits, { temperature: 1, topP: 0.9 });
  v['ch13-p9-dog-list'] = list(dog.order.filter((id) => dogKept[id] > 0).map(piece));
  const k3 = probabilities(dists.girl.logits, { temperature: 1, topK: 3 });
  const k3ids = girl.order.slice(0, 3);
  v['ch13-md2-k3-list'] = list(k3ids.map(piece));
  v['ch13-md2-k3-new'] = list(k3ids.map((id) => p3(k3[id])));
  return v;
}

export function staticValues(ctx, lang = 'en') {
  const { model, tok, V, dists, orders } = ctx;
  const piece = (id) => label(tok.vocab[id]);
  const at = (id, s) => view(dists[id].logits, s, orders[id]);
  const cat = at('cat', { temperature: 1 }), girl = at('girl', { temperature: 1 }), dog = at('dog', { temperature: 1 });
  const v = {};
  v['ch13-V'] = String(V);
  v['ch13-ctx'] = String(model.config.contextLength);
  v['ch13-hmax'] = bits(Math.log2(V));

  // Greedy
  v['ch13-cat-top1'] = piece(cat.rows[0].id); v['ch13-cat-p1'] = prob(cat.rows[0].base);
  v['ch13-cat-top3'] = piece(cat.rows[2].id);
  v['ch13-cat-top2'] = piece(cat.rows[1].id); v['ch13-cat-p2'] = prob(cat.rows[1].base);
  v['ch13-girl-top1'] = piece(girl.rows[0].id); v['ch13-girl-p1'] = prob(girl.rows[0].base);
  v['ch13-girl-top2'] = piece(girl.rows[1].id); v['ch13-girl-p2'] = prob(girl.rows[1].base);
  v['ch13-girl-n'] = String(Array.from(girl.base).filter((x) => x >= 0.01).length);

  // Temperature
  const T = {};
  for (const t of [0.5, 1, 2, 4]) T[t] = at('cat', { temperature: t });
  const key = (t) => String(t).replace('0.', '0');   // 0.5 -> "05"
  for (const t of [0.5, 1, 2, 4]) {
    v[`ch13-cat-t${key(t)}-top`] = prob(T[t].rows[0].base);
    v[`ch13-cat-t${key(t)}-h`] = bits(T[t].entropyBase);
  }
  for (const t of [1, 2, 4]) v[`ch13-cat-t${t}-tail`] = prob(T[t].others.base);
  v['ch13-cat-others'] = String(cat.others.count);
  v['ch13-cat-r11'] = piece(cat.order[10]);
  const girlCold = at('girl', { temperature: 0.25 });
  v['ch13-girl-t025-top'] = prob(girlCold.rows[0].base);
  const zg = dists.girl.logits;
  v['ch13-girl-gap'] = p3(zg[girl.order[0]] - zg[girl.order[1]]);

  // Temperature, math details
  const zc = dists.cat.logits, a = cat.order[0], b = cat.order[1];
  const delta = zc[a] - zc[b];
  v['ch13-md-za'] = p3(zc[a]); v['ch13-md-zb'] = p3(zc[b]); v['ch13-md-delta'] = p3(delta);
  v['ch13-md-e1'] = Math.exp(delta).toFixed(2); v['ch13-md-e2'] = Math.exp(delta / 2).toFixed(2);
  v['ch13-md-r1'] = (T[1].base[a] / T[1].base[b]).toFixed(2);
  v['ch13-md-r2'] = (T[2].base[a] / T[2].base[b]).toFixed(2);
  const terms = cat.rows.slice(0, 3).map((r) => -r.base * Math.log2(r.base));
  v['ch13-md-rest-n'] = String(V - 3);
  v['ch13-md-rest'] = p3(cat.entropyBase - terms.reduce((s, x) => s + x, 0));

  // Top-k
  const sumTop = (vw, n) => vw.rows.slice(0, n).reduce((s, r) => s + r.base, 0);
  v['ch13-cat-top10'] = prob(sumTop(cat, 10));
  v['ch13-cat-t2-top10'] = prob(sumTop(T[2], 10));
  v['ch13-dog-top5'] = prob(sumTop(dog, 5));
  const dogMax = Math.max(...dog.rows.slice(5, 10).map((r) => r.base));
  v['ch13-dog-lowmax'] = (Math.ceil(dogMax * 1000) / 1000).toFixed(3);
  v['ch13-girl-top5'] = prob(sumTop(girl, 5));
  for (const r of [5, 6, 7]) {
    v[`ch13-girl-r${r}`] = piece(girl.rows[r - 1].id);
    v[`ch13-girl-r${r}p`] = prob(girl.rows[r - 1].base);
  }

  // Top-p
  const count = (id, topP) => String(keptCount(dists[id].logits, { temperature: 1, topP }));
  v['ch13-p5-cat'] = count('cat', 0.5); v['ch13-p5-girl'] = count('girl', 0.5);
  v['ch13-p9-cat'] = count('cat', 0.9); v['ch13-p9-girl'] = count('girl', 0.9); v['ch13-p9-dog'] = count('dog', 0.9);
  v['ch13-p9-cat-more'] = String(Number(v['ch13-p9-cat']) - 1);

  // Top-k and top-p, math details ("The girl", T = 1)
  const n = Number(v['ch13-p9-girl']);
  const sorted = girl.order.slice(0, n).map((id) => girl.base[id]);
  const cum = sorted.map((_, i) => sorted.slice(0, i + 1).reduce((s, x) => s + x, 0));
  v['ch13-md2-n'] = String(n);
  v['ch13-md2-probs'] = commas(sorted.map(p3));
  v['ch13-md2-cum'] = commas(cum.map(p3));
  const k3 = probabilities(dists.girl.logits, { temperature: 1, topK: 3 });
  const k3ids = girl.order.slice(0, 3);
  v['ch13-md2-k3-mass'] = p3(cum[2]);
  v['ch13-md2-k3-sum'] = p3(k3ids.reduce((s, id) => s + k3[id], 0));
  v['ch13-md2-nm1'] = String(n - 1);
  v['ch13-md2-cum-prev'] = p3(cum[n - 2]); v['ch13-md2-cum-n'] = p3(cum[n - 1]);
  const p9 = probabilities(dists.girl.logits, { temperature: 1, topP: 0.9 });
  v['ch13-md2-p9-new'] = commas(girl.order.slice(0, n).map((id) => p3(p9[id])));

  Object.assign(v, languageValues(ctx, lang));

  // The measurement table (static facts about its setup) and placeholders for what is measured later
  v['ch13-rp-prompts'] = String(MEASURE.prompts.length);
  v['ch13-rp-seeds'] = String(MEASURE.seeds.length);
  v['ch13-rp-sampled-runs'] = String(MEASURE.prompts.length * MEASURE.seeds.length);
  v['ch13-rp-greedy-runs'] = String(MEASURE.prompts.length);
  for (const k of ['greedy-share', 'greedy-rep', 'greedy-lines', 'plain-share', 'cold-share', 'nucleus-share', 'sentence', 'loop-n',
    'ln-p1', 'ln-p2', 'ln-p3', 'ln-once-in', 'corpus-n', 'corpus-total', 'corpus-share']) v[`ch13-${k.startsWith('ln') || k.startsWith('corpus') ? '' : 'rp-'}${k}`] = PENDING;
  return v;
}

/** A sentence in the quote marks of the language: “…” in English, „…” in Romanian. */
export const quoted = (s, lang = 'en') => (lang === 'ro' ? `„${s}”` : `“${s}”`);

/** The numbers that come from the repetition measurement (results is the list of finished jobs). */
export function measureValues(results, lang = 'en') {
  const sum = summarise(results);
  const v = {};
  v['ch13-rp-greedy-share'] = percent(sum.greedy.share);
  v['ch13-rp-greedy-rep'] = String(sum.greedy.repeats);
  v['ch13-rp-greedy-lines'] = String(sum.greedy.complete);
  v['ch13-rp-plain-share'] = percent(sum.plain.share);
  v['ch13-rp-cold-share'] = percent(sum.cold.share);
  v['ch13-rp-nucleus-share'] = percent(sum.nucleus.share);
  // the sentence a greedy text loops on: the line that repeats most often across the greedy texts
  const counts = new Map();
  const lastLine = [];
  for (const r of results.filter((x) => x.row === 'greedy')) {
    const lines = r.text.split('\n').slice(0, -1);
    lastLine.push(lines[lines.length - 1]);
    const seen = new Set();
    for (const l of lines) { if (seen.has(l)) counts.set(l, (counts.get(l) || 0) + 1); seen.add(l); }
  }
  const sentence = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
  v['ch13-rp-sentence'] = quoted(sentence, lang);   // built again on a language change (ch13-sampling.js)
  v['ch13-rp-loop-n'] = String(lastLine.filter((l) => l === sentence).length);
  v.sentence = sentence;
  return v;
}

/**
 * Probability of each complete line of the greedy text from the first prompt (the loop's sentence). Async: it gives the
 * page back to the browser (`tick`) after the greedy text, after each line and before the corpus count, so no step
 * blocks for long.
 */
export async function lineValues(model, tok, corpusSettings, tick = async () => {}) {
  const g = generateText(model, tok, PROMPTS[0].text, { greedy: true }, 1);
  const newline = tok.encode('\n')[0];
  await tick();
  const lines = [];
  for (const step of linePrefixSteps(model, g.ids, newline)) { lines.push(step()); await tick(); }
  const f4 = (x) => x.toFixed(4);
  const v = {
    'ch13-ln-p1': f4(lines[0].p), 'ch13-ln-p2': f4(lines[1].p), 'ch13-ln-p3': f4(lines[2].p),
    'ch13-ln-once-in': fmtInt(1 / lines[0].p),
  };
  // how often the loop's sentence occurs in the text the model was trained on (the settings come from the model file)
  const sentence = tok.decode(g.ids.slice(lines[0].start, lines[0].end)).replace(/\n$/, '');
  await tick();
  const corpus = generateCorpus(corpusSettings).split('\n').filter(Boolean);
  const n = corpus.filter((l) => l === sentence).length;
  v['ch13-corpus-n'] = fmtInt(n);
  v['ch13-corpus-total'] = fmtInt(corpus.length);
  v['ch13-corpus-share'] = `${(100 * n / corpus.length).toFixed(1)}%`;
  return { values: v, lines, ids: g.ids, text: g.prompt + g.text, corpus: { sentence, n, total: corpus.length } };
}
