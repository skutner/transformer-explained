// Everything the widgets and the prose numbers of chapter 4 need, computed from the demo model.
// Numbers in the prose come from here through ui/values.js (fillValues); nothing is typed into the HTML.

import { getDemoModel } from '../../model/demo.js';
import { attentionMaps } from '../../model/inspect.js';
import { record, noGrad } from '../../engine/index.js';
import { t } from '../../ui/i18n.js';
import S from '../../i18n/ch04.js';
import { measureHeads } from './measure.js';
import { pieceLabel, fx, joinAnd, headName } from './format.js';
import { BIG, EXAMPLE_TOKENS, BYTES_PER_NUMBER, attnParams, attnParamsPerLayer, kvPerToken, kvBytes, bytesText, int } from './counts.js';

export const RUNNING = 'The cat sat on the mat.';

// Facts from the papers (checked against the PDFs; see the Sources list of the page).
export const PAPERS = {
  // Vaswani et al. (2017), section 3.2.2 and table 3 (base model): d_model = 512, h = 8, d_k = d_v = 64.
  vaswani: { d: 512, h: 8, dk: 64 },
  // Touvron et al. (2023, LLaMA), table 2, the 65B model: width 8192, 64 heads, 80 layers.
  llama65: BIG,
  // Touvron et al. (2023, Llama 2), appendix A.2.1: the grouped-query variant that was compared used 8 KV projections.
  llama2GqaKV: 8,
};

const idle = () => new Promise((r) => (window.requestIdleCallback ? window.requestIdleCallback(() => r(), { timeout: 200 }) : setTimeout(r, 20)));

/** Find the tape nodes of the first block's attention that the worked example shows. */
export function workedExample(model, tok, { head = 2, query = 4 } = {}) {
  const ids = tok.encode(RUNNING);
  const T = ids.length;
  const { tape } = record(() => noGrad(() => model.forward(ids, 1, T, { recordAttention: true })));
  const attn = tape.nodes.filter((n) => n.path === 'block0.attn' || n.path === 'block0.attn.q' || n.path === 'block0.attn.o');
  const probs = attn.find((n) => n.op === 'softmax');
  const at = attn.indexOf(probs);
  const heads = attn.slice(at + 1).find((n) => n.op === 'matmul');               // [1, H, T, d_head]
  const concat = attn.slice(at + 1).find((n) => n.op === 'reshape' && n.shape.length === 3); // [1, T, H * d_head]
  const out = attn.find((n) => n.path === 'block0.attn.o' && n.op === 'matmul');   // [1, T, d]
  const q = attn.find((n) => n.path === 'block0.attn.q' && n.op === 'matmul');
  const dHead = heads.shape[3], H = heads.shape[1], D = concat.shape[2];
  const row = (node, base, n) => Array.from(node.tensor.data.subarray(base, base + n));
  return {
    ids, T, head, query, dHead, H, D,
    weights: row(probs, ((head) * T + query) * T, query + 1),
    z: row(heads, (head * T + query) * dHead, dHead),
    concatSlot: row(concat, query * D + head * dHead, dHead),
    concatStart: row(concat, query * D, 3),
    out: row(out, query * D, 3),
    shapes: {
      x: [T, D], q: q ? q.shape.slice(1) : null, probs: probs.shape.slice(1), heads: heads.shape.slice(1), concat: concat.shape.slice(1), out: out.shape.slice(1),
    },
  };
}

const vec = (arr, n = 3, digits = 3) => `[${Array.from(arr).slice(0, n).map((v) => fx(v, digits)).join(', ')}${arr.length > n ? ', …' : ''}]`;
const shape = (a) => `[${a.join(', ')}]`;
const pct = (v) => `${Math.round(v * 100)}%`;
const pts = (v) => `${v < 0 ? '−' : '+'}${Math.abs(v * 100).toFixed(1)}`;
const tr = (k, v) => t(S, k, v);
const word = (n) => (n >= 0 && n <= 9 ? tr(`ch04-num-${n}`) : String(n));

/** Values that need only the model's size. */
export function sizeValues(model, tok, manifest) {
  const cfg = model.config;
  const d = cfg.dModel, H = cfg.nHeads, KV = cfg.nKVHeads, L = cfg.nLayers;
  const dh = d / H;
  const m = { d, h: H, kv: KV, L };
  const mha = { d, h: H, kv: H, L };
  const mqa = { d, h: H, kv: 1, L };
  const ex = workedExample(model, tok);
  const big = { ...PAPERS.llama65 };
  const bigMHA = { ...big, kv: big.h }, bigGQA = { ...big, kv: PAPERS.llama2GqaKV }, bigMQA = { ...big, kv: 1 };
  const v = PAPERS.vaswani;
  const bytes = (mm) => bytesText(kvBytes(mm, 1, BYTES_PER_NUMBER), tr('ch04-unit-bytes'));
  const bytesLong = (mm) => bytesText(kvBytes(mm, EXAMPLE_TOKENS, BYTES_PER_NUMBER), tr('ch04-unit-bytes'));
  const pieces = ex.ids.length;
  return {
    values: {
      'ch04-d': String(d), 'ch04-h': String(H), 'ch04-hkv': String(KV), 'ch04-L': String(L), 'ch04-dhead': String(dh),
      'ch04-group': String(H / KV), 'ch04-ctx': String(cfg.contextLength),
      'ch04-n-tokens': String(pieces),
      'ch04-h-last': String(H - 1), 'ch04-n-heads': String(H * L), 'ch04-group-last': String(H / KV - 1),
      'ch04-d-sq': int(d * d), 'ch04-dd-head': int(d * dh),
      // shapes of the worked example (layer 0, the running example)
      'ch04-wq-shape': shape(model.blocks[0].attn.q.weight.shape),
      'ch04-wk-shape': shape(model.blocks[0].attn.k.weight.shape),
      'ch04-wo-shape': shape(model.blocks[0].attn.o.weight.shape),
      'ch04-x-shape': shape([ex.T, d]),
      'ch04-q-shape': shape([ex.T, H * dh]),
      'ch04-k-shape': shape([ex.T, KV * dh]),
      'ch04-split-shape': shape([ex.T, dh]),
      'ch04-scores-shape': shape([ex.T, ex.T]),
      'ch04-concat-shape': shape([ex.T, H * dh]),
      'ch04-ex-head': String(ex.head), 'ch04-ex-kvhead': String(Math.floor(ex.head / (H / KV))),
      'ch04-ex-query': String(ex.query), 'ch04-ex-token': pieceLabel(tok.vocab[ex.ids[ex.query]]),
      'ch04-ex-weights': vec(ex.weights, ex.weights.length, 2),
      'ch04-ex-z': vec(ex.z, 3, 3),
      'ch04-ex-slot-from': String(ex.head * dh), 'ch04-ex-slot-to': String(ex.head * dh + 2),
      'ch04-ex-concat-slot': vec(ex.concatSlot, 3, 3),
      'ch04-ex-out': vec(ex.out, 3, 3),
      // parameters and cache of the demo model
      'ch04-par-layer': int(attnParamsPerLayer(m)), 'ch04-par-all': int(attnParams(m)),
      'ch04-par-layer-mha': int(attnParamsPerLayer(mha)), 'ch04-par-all-mha': int(attnParams(mha)),
      'ch04-par-q': int(d * d), 'ch04-par-k': int(d * KV * dh),
      'ch04-par-total': int(model.paramCount()),
      'ch04-kv-tok': int(kvPerToken(m)), 'ch04-kv-tok-mha': int(kvPerToken(mha)), 'ch04-kv-tok-mqa': int(kvPerToken(mqa)),
      'ch04-kv-tok-layer': int(2 * KV * dh),
      // the papers
      'ch04-vas-d': String(v.d), 'ch04-vas-h': String(v.h), 'ch04-vas-dk': String(v.dk),
      'ch04-big-d': int(big.d), 'ch04-big-h': String(big.h), 'ch04-big-L': String(big.L), 'ch04-big-dhead': String(big.d / big.h),
      'ch04-big-kv-gqa': String(PAPERS.llama2GqaKV), 'ch04-big-group': String(big.h / PAPERS.llama2GqaKV),
      'ch04-big-kv-mha': int(kvPerToken(bigMHA)), 'ch04-big-kv-gqa-n': int(kvPerToken(bigGQA)), 'ch04-big-kv-mqa': int(kvPerToken(bigMQA)),
      'ch04-big-long-n': int(EXAMPLE_TOKENS), 'ch04-bytes-per': String(BYTES_PER_NUMBER),
      'ch04-big-par-mha': int(attnParams(bigMHA)), 'ch04-big-par-gqa': int(attnParams(bigGQA)),
      'ch04-big-par-layer-mha': int(attnParamsPerLayer(bigMHA)), 'ch04-big-par-layer-gqa': int(attnParamsPerLayer(bigGQA)),
      'ch04-big-par-saving': pct(1 - attnParams(bigGQA) / attnParams(bigMHA)),
      'ch04-big-kv-saving': pct(1 - kvPerToken(bigGQA) / kvPerToken(bigMHA)),
      'ch04-big-kv-ratio': String(kvPerToken(bigMHA) / kvPerToken(bigGQA)),
    },
    // values that contain a word ("bytes"): built again when the language changes
    words: () => ({
      'ch04-big-bytes-mha': bytes(bigMHA), 'ch04-big-bytes-gqa': bytes(bigGQA),
      'ch04-big-long-mha': bytesLong(bigMHA), 'ch04-big-long-gqa': bytesLong(bigGQA),
    }),
    example: ex,
    demo: m,
  };
}

/** Values that come from the measurement (see measure.js). */
export function measuredValues(M) {
  const heads = M.heads;
  const strong = 0.8;
  const prevH = heads.filter((x) => x.the.prev >= strong);
  const twoH = heads.filter((x) => x.the.two >= strong);
  const subjH = heads.filter((x) => x.the.subj >= strong && x.after.subj >= strong);
  const named = new Set([...prevH, ...twoH, ...subjH]);
  const vague = heads.filter((x) => !named.has(x));
  const decoy = heads.filter((x) => !subjH.includes(x) && x.the.subj >= 0.5 && x.after.subj < 0.5);
  const names = (list) => joinAnd(list.map((x) => x.name));
  const shares = (list, f) => joinAnd(list.map((x) => pct(f(x))));
  const vagueTop = Math.max(...vague.map((x) => Math.max(x.the.prev, x.the.two, x.the.subj, x.the.first, x.the.self)));

  // averages over all later words
  let best = { v: -1, head: null };
  for (const x of heads) for (const k of ['prev', 'first', 'subj', 'self']) if (x.all[k] > best.v) best = { v: x.all[k], head: x };

  // removing heads
  const singles = heads.map((x) => x.removed);
  const worst = singles.reduce((a, b) => (Math.abs(b.change) > Math.abs(a.change) ? b : a));
  const lay = M.accuracy.layers;

  // pairs of heads
  const shared = M.pairs.filter((p) => p.shareKV), other = M.pairs.filter((p) => !p.shareKV);
  const range = (list) => tr('ch04-m-range', { lo: fx(Math.min(...list.map((p) => p.distance))), hi: fx(Math.max(...list.map((p) => p.distance))) });
  const byLayer = (l) => M.pairs.filter((p) => p.layer === l);
  const allSharedCloser = Math.max(...shared.map((p) => p.distance)) < Math.min(...other.map((p) => p.distance));

  const weak = byLayer(0).filter((p) => p.shareKV).reduce((a, b) => (b.distance > a.distance ? b : a));
  const weakOther = Math.min(...byLayer(0).filter((p) => !p.shareKV).map((p) => p.distance));
  const l1Shared = Math.max(...byLayer(1).filter((p) => p.shareKV).map((p) => p.distance));
  const l1Other = Math.min(...byLayer(1).filter((p) => !p.shareKV).map((p) => p.distance));
  const l0Shared = Math.max(...byLayer(0).filter((p) => p.shareKV).map((p) => p.distance));
  const nPrev = prevH.length, nSubj = subjH.length, nTwo = twoH.length, nVague = vague.length;
  // Values with words in them are rebuilt on a language change (the lists, the number words, the ranges).
  const words = () => ({
    'ch04-m-sum-prev': tr(nPrev === 1 ? 'ch04-m-sum-prev-1' : 'ch04-m-sum-prev-n', { n: word(nPrev) }),
    'ch04-m-sum-subj': tr('ch04-m-sum-subj', { n: word(nSubj) }),
    'ch04-m-sum-two': tr('ch04-m-sum-two', { n: word(nTwo) }),
    'ch04-m-sum-vague': tr(nVague === 1 ? 'ch04-m-sum-vague-1' : 'ch04-m-sum-vague-n', { n: word(nVague) }),
    'ch04-m-n-habit': word(nPrev + nSubj + nTwo),
    'ch04-m-pair-weak-names': tr('ch04-m-weak-names', { a: weak.a, b: weak.b }),
    'ch04-m-prev-heads': names(prevH), 'ch04-m-prev-shares': shares(prevH, (x) => x.the.prev),
    'ch04-m-subj-heads': names(subjH), 'ch04-m-subj-shares': shares(subjH, (x) => x.the.subj),
    'ch04-m-subj-after': shares(subjH, (x) => x.after.subj), 'ch04-m-subj-pos1': shares(subjH, (x) => x.after.pos1),
    'ch04-m-subj-ate': shares(subjH, (x) => x.ate.subj),
    'ch04-m-subj-drank-verb': shares(subjH, (x) => x.drank.verb),
    'ch04-m-two-heads': names(twoH), 'ch04-m-two-shares': shares(twoH, (x) => x.the.two),
    'ch04-m-two-ate': shares(twoH, (x) => x.ate.subj),
    'ch04-m-two-ate-verb': shares(twoH, (x) => x.ate.verb),
    'ch04-m-two-drank': shares(twoH, (x) => x.drank.subj),
    'ch04-m-vague-heads': names(vague),
    'ch04-m-decoy-head': names(decoy), 'ch04-m-decoy-subj': shares(decoy, (x) => x.the.subj),
    'ch04-m-decoy-after': shares(decoy, (x) => x.after.subj), 'ch04-m-decoy-pos1': shares(decoy, (x) => x.after.pos1),
    'ch04-m-pair-shared': range(shared), 'ch04-m-pair-other': range(other),
  });
  return {
    words,
    values: {
      ...words(),
      'ch04-m-rm-l0-abs': (Math.abs(lay[0].change) * 100).toFixed(1),
      'ch04-m-pair-weak': fx(weak.distance), 'ch04-m-pair-weak-other': fx(weakOther),
      'ch04-m-pair-n-all': String(M.pairs.length),
      'ch04-m-n-b': String(M.counts.typeB), 'ch04-m-n-all': String(M.counts.all),
      'ch04-m-vague-top': pct(vagueTop),
      'ch04-m-all-max': pct(best.v), 'ch04-m-all-max-head': best.head.name, 'ch04-m-all-base': pct(M.baselineAll),
      'ch04-m-acc-base': pct(M.accuracy.base), 'ch04-m-acc-tokens': int(M.accuracy.tokens), 'ch04-m-acc-sent': String(M.accuracy.sentences),
      'ch04-m-rm-max': (Math.abs(worst.change) * 100).toFixed(1), 'ch04-m-rm-max-head': headName(worst.layer, worst.head),
      'ch04-m-rm-l0': pts(lay[0].change), 'ch04-m-rm-l1': pts(lay[1].change),
      'ch04-m-pair-n-shared': String(shared.length), 'ch04-m-pair-n-other': String(other.length),
      'ch04-m-pair-23-l0': fx(byLayer(0).find((p) => p.a === 2 && p.b === 3).distance),
      'ch04-m-pair-23-l1': fx(byLayer(1).find((p) => p.a === 2 && p.b === 3).distance),
      'ch04-m-pair-01-l0': fx(byLayer(0).find((p) => p.a === 0 && p.b === 1).distance),
      'ch04-m-pair-01-l1': fx(byLayer(1).find((p) => p.a === 0 && p.b === 1).distance),
    },
    groups: { prev: prevH, two: twoH, subj: subjH, vague, decoy },
    allSharedCloser,
    drank: {
      twoBackAte: Math.min(...twoH.map((x) => x.ate.subj)), twoVerbAte: Math.max(...twoH.map((x) => x.ate.verb)), twoDrank: Math.max(...twoH.map((x) => x.drank.subj)),
      subjAte: Math.min(...subjH.map((x) => x.ate.subj)), subjDrankVerb: Math.min(...subjH.map((x) => x.drank.verb)), subjDrankSubj: Math.max(...subjH.map((x) => x.drank.subj)),
    },
    pairShape: { l1Ratio: l1Shared / l1Other, l0Shared, weakOther },
    best, worst,
  };
}

export async function buildContext() {
  const { model, tokenizer: tok, manifest } = await getDemoModel();
  await idle(); // the first paint comes before any of the work below
  const size = sizeValues(model, tok, manifest);
  const maps = attentionMaps(model, tok, RUNNING);
  const ctx = {
    model, tok, manifest, size, values: { ...size.values },
    example: maps.pieces.map(pieceLabel), exampleSentence: RUNNING,
    demo: size.demo,
    measuredValues: null,
    // a checksum of one weight block, to show in __check that removing heads leaves the model as it was
    outSum: [...model.blocks[0].attn.o.weight.data.subarray(0, 256)].reduce((a, v) => a + Math.abs(v), 0),
  };
  // the heavy measurement runs in small steps, each after an idle moment
  // The values that contain words are built again here when the language changes.
  ctx.refreshWords = () => {
    Object.assign(ctx.values, size.words());
    if (ctx.measuredValues) Object.assign(ctx.values, ctx.measuredValues.words());
  };
  ctx.refreshWords();
  ctx.measured = measureHeads(model, tok, { pause: idle }).then((M) => {
    ctx.measuredValues = measuredValues(M);
    Object.assign(ctx.values, ctx.measuredValues.values);
    ctx.M = M;
    return M;
  });
  ctx.measured.catch(() => {});
  return ctx;
}
