// Chapter 4 (Multi-head and grouped-query attention): the splitting diagram, the heads side by side, the measured
// tables and the MHA/GQA/MQA widget. The two widgets that need no model (the splitting diagram and the key/value
// sharing widget) are drawn at once; the others are drawn when the demo model has loaded.

import { h } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { GPT, ARCH } from '../engine/index.js';
import S from '../i18n/ch04.js';
import { buildContext } from './ch04/context.js';
import { mountSplit } from './ch04/split.js';
import { mountKV } from './ch04/kv.js';
import { mountHeads } from './ch04/heads.js';
import { mountProfile, mountRemoval, mountPairs } from './ch04/profile.js';
import { attnParams, attnParamsPerLayer, kvPerToken, variantOf, headOptions, kvOptions, D_OPTIONS } from './ch04/counts.js';

const tr = (k, v) => t(S, k, v);
const q = (name) => document.querySelector(`[data-widget="${name}"]`);
const hosts = {
  split: q('ch04-split'), heads: q('ch04-heads'), profile: q('ch04-profile'),
  removal: q('ch04-removal'), kv: q('ch04-kv-sharing'), pairs: q('ch04-pairs'),
};
for (const host of Object.values(hosts)) host?.classList.add('c4-widget');

// The loading and error messages follow a language switch for as long as they are on screen.
let shown = null;
function skeleton(hostsList, key, cls = '') {
  shown = { hostsList, key, cls };
  for (const host of hostsList) {
    if (!host) continue;
    host.replaceChildren(h('p', { class: ['widget-caption', cls], role: cls ? 'alert' : 'status', text: tr(key) }));
  }
}
onLangChange(() => { if (shown) skeleton(shown.hostsList, shown.key, shown.cls); });

const handles = {};
const modelHosts = [hosts.heads, hosts.profile, hosts.removal, hosts.pairs];
skeleton(modelHosts, 'ch04-loading');

// ----- the two widgets that need no model -----
handles.split = mountSplit(hosts.split);
handles.kv = mountKV(hosts.kv);
hosts.split.dataset.ready = 'true';
hosts.kv.dataset.ready = 'true';

// ----- prose numbers -----
// Blocks that contain a measured number are filled once the measurement is done, with the whole map at once.
let ctxRef = null;
let measuredReady = false;
function fill() {
  if (!ctxRef) return;
  ctxRef.refreshWords();
  for (const block of document.querySelectorAll('article [data-i18n]')) {
    if (!block.querySelector('span[data-value]')) continue;
    if (!measuredReady && block.querySelector('span[data-value^="ch04-m-"]')) continue;
    fillValues(block, ctxRef.values, { digits: 3 });
  }
}
onLangChange(fill);

const ready = buildContext().then((ctx) => {
  shown = null;
  ctxRef = ctx;
  handles.ctx = ctx;
  handles.heads = mountHeads(hosts.heads, ctx);
  handles.profile = mountProfile(hosts.profile, ctx);
  handles.removal = mountRemoval(hosts.removal, ctx);
  handles.pairs = mountPairs(hosts.pairs, ctx);
  handles.kv.setDemo(ctx.demo);
  fill();
  hosts.heads.dataset.ready = 'true';
  return ctx.measured.then(() => {
    measuredReady = true;
    fill();
    document.documentElement.dataset.ch04Ready = 'true';
    return ctx;
  });
}).catch((err) => {
  console.error('ch04: could not start the widgets', err);
  skeleton(modelHosts, 'ch04-error', 'c4-error');
  throw err;
});
ready.catch(() => {});

// ----- a self-check for the page checker and for scripts -----
function cardValue(host, kind, row) {
  return host.querySelector(`.c4-kv-card[data-kind="${kind}"] dd[data-row="${row}"]`)?.textContent ?? null;
}

window.__ch04 = { ready, handles };
window.__check = {
  async run() {
    const ctx = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    const near = (a, b, tol = 1e-4) => Math.abs(a - b) <= tol;
    const model = ctx.model;
    const cfg = model.config;
    const T0 = cfg.contextLength;

    // 1. the head maps are causal, and every row adds up to 1 (default text, two sentences, Romanian, a long text)
    const texts = ['The cat sat on the mat.', 'The dog ate the bone. The cat sat on the mat.', 'Pisica stă pe covor.', 'The cat sat on the mat. '.repeat(8)];
    for (const text of texts) {
      handles.heads.setText(text);
      const r = handles.heads.result;
      ok(r && r.ids.length >= 1 && r.ids.length <= T0, `maps exist for "${text.slice(0, 20)}" and use at most ${T0} tokens`);
      if (!r) continue;
      const T = r.ids.length;
      let bad = 0;
      for (const layer of r.maps) for (const head of layer) for (let i = 0; i < T; i++) {
        let sum = 0;
        for (let j = 0; j < T; j++) { sum += head[i][j]; if (j > i && head[i][j] !== 0) bad++; }
        if (!near(sum, 1, 1e-3)) bad++;
      }
      ok(bad === 0, `${bad} rows of "${text.slice(0, 20)}" are not causal or do not add up to 1`);
      ok(r.maps.length === cfg.nLayers && r.maps[0].length === cfg.nHeads, 'one map for every head of every layer');
    }
    handles.heads.setText('The cat sat on the mat.');
    handles.heads.setText('   ');
    ok(handles.heads.result === null || handles.heads.result.ids.length >= 1, 'an empty text does not break the widget');
    handles.heads.setText('The cat sat on the mat.');
    ok(handles.heads.maps.length === (handles.heads.mode === 'single' ? 1 : cfg.nLayers * cfg.nHeads), `the number of maps matches the layout (${handles.heads.mode})`);

    // 2. the formulas match the engine: attention parameters and cached numbers per token, for several shapes
    const shapes = [
      { d: 32, h: 4, kv: 4, L: 2 }, { d: 32, h: 8, kv: 2, L: 1 }, { d: 64, h: 8, kv: 1, L: 3 }, { d: 48, h: 4, kv: 2, L: 2 },
      { d: cfg.dModel, h: cfg.nHeads, kv: cfg.nKVHeads, L: cfg.nLayers },
    ];
    for (const s of shapes) {
      const m = s.d === cfg.dModel && s.L === cfg.nLayers ? model : new GPT({
        ...ARCH.modern, vocabSize: 20, contextLength: 8, dModel: s.d, nLayers: s.L, nHeads: s.h, nKVHeads: s.kv, mlpHidden: 16, seed: 3,
      });
      const params = m.blocks.reduce((sum, b) => sum + b.attn.parameters().reduce((a, p) => a + p.tensor.size, 0), 0);
      ok(params === attnParams(s), `attention parameters for ${JSON.stringify(s)}: engine ${params}, formula ${attnParams(s)}`);
      ok(m.blocks[0].attn.parameters().reduce((a, p) => a + p.tensor.size, 0) === attnParamsPerLayer(s), `parameters of one layer for ${JSON.stringify(s)}`);
      const T = 5;
      const ids = Int32Array.from({ length: T }, (_, i) => (i * 3 + 1) % 20);
      const cache = m.createCache();
      m.forward(ids, 1, T, { cache });
      const stored = cache.layers.reduce((a, l) => a + l.k.size + l.v.size, 0);
      ok(stored === kvPerToken(s) * T, `KV numbers for ${JSON.stringify(s)}: cache ${stored}, formula ${kvPerToken(s) * T}`);
    }

    // 3. the key/value widget shows the same counts, for the demo model and for a big one
    const kv = handles.kv;
    kv.set({ d: cfg.dModel, h: cfg.nHeads, kv: cfg.nKVHeads, L: cfg.nLayers });
    ok(kv.state.d === cfg.dModel && kv.state.h === cfg.nHeads && kv.state.kv === cfg.nKVHeads && kv.state.L === cfg.nLayers, 'the widget takes the demo model’s shape');
    ok(kv.variant() === variantOf(cfg.nHeads, cfg.nKVHeads), 'the demo model is grouped-query attention');
    ok(hosts.kv.querySelectorAll('.c4-kv-card').length === 3, 'the three cards are drawn');
    ok(cardValue(hosts.kv, 'gqa', 'per-token') === ctx.values['ch04-kv-tok'], `the card shows the engine’s ${ctx.values['ch04-kv-tok']} numbers per token for GQA (got ${cardValue(hosts.kv, 'gqa', 'per-token')})`);
    ok(cardValue(hosts.kv, 'gqa', 'params') === ctx.values['ch04-par-all'], 'the card shows the engine’s attention parameter count');
    ok(cardValue(hosts.kv, 'mha', 'per-token') === ctx.values['ch04-kv-tok-mha'], 'the MHA card shows the multi-head count');
    ok(cardValue(hosts.kv, 'mqa', 'per-token') === ctx.values['ch04-kv-tok-mqa'], 'the MQA card shows the multi-query count');
    kv.setVariant('mqa'); ok(kv.state.kv === 1, 'MQA means one key/value head');
    kv.setVariant('mha'); ok(kv.state.kv === kv.state.h, 'MHA means as many key/value heads as query heads');
    kv.setVariant('gqa'); ok(kv.state.kv > 1 && kv.state.kv < kv.state.h, 'GQA is between 1 and h');
    // every valid size, every kind: the counts equal the formulas and h_kv always divides h
    let sizes = 0;
    for (const d of D_OPTIONS) for (const hh of headOptions(d)) for (const kk of kvOptions(hh)) {
      sizes++;
      ok(hh % kk === 0 && d % hh === 0, `invalid size d=${d} h=${hh} kv=${kk}`);
    }
    ok(sizes > 20, 'the sliders offer many sizes');
    kv.set({ d: 8192, h: 64, kv: 8, L: 80 });
    ok(kv.state.kv === 8 && kv.state.h === 64, 'the big preset is 64 query heads and 8 key/value heads');
    ok(hosts.kv.querySelectorAll('.c4-kv-diagram svg .k-key').length >= 1, 'the diagram draws key heads');
    kv.set({ d: cfg.dModel, h: cfg.nHeads, kv: cfg.nKVHeads, L: cfg.nLayers });

    // 4. the splitting diagram draws one query piece per head
    for (const n of [1, 2, 4, 8]) {
      handles.split.set(n);
      ok(hosts.split.querySelectorAll('svg .k-query').length === n, `the diagram has ${n} query pieces`);
    }
    handles.split.set(cfg.nHeads);

    // 5. the measurement left the model as it was, and the sentences of the prose hold
    const M = ctx.M;
    ok(!!M && M.heads.length === cfg.nLayers * cfg.nHeads, 'the measurement covers every head');
    if (M) {
      const probe = [...model.blocks[0].attn.o.weight.data.subarray(0, 256)].reduce((a, v) => a + Math.abs(v), 0);
      ok(near(probe, ctx.outSum, 1e-9), 'the output matrix was restored after the heads were removed');
      const g = ctx.measuredValues.groups;
      ok(cfg.nHeads === 4 && cfg.nKVHeads === 2 && cfg.nLayers === 2, 'the prose assumes 2 layers of 4 heads with 2 key/value heads');
      ok(g.prev.length >= 1 && g.subj.length >= 1 && g.two.length >= 1, 'there are previous-word, subject and two-back heads');
      ok(g.vague.length >= 1 && g.decoy.length >= 1, 'there are heads with no clear habit, and a head that only looks like a subject head');
      ok(ctx.measuredValues.allSharedCloser, 'every pair that shares a key/value head is closer than every pair that does not');
      const dr = ctx.measuredValues.drank;
      ok(M.counts.ate >= 20 && M.counts.drank >= 10, `enough "ate" and "drank" sentences (${M.counts.ate}, ${M.counts.drank})`);
      ok(dr.twoBackAte >= 0.8 && dr.twoVerbAte < 0.1, 'two-back heads keep to the word two back after "ate" and put almost nothing on the verb (as the prose says)');
      ok(dr.twoDrank < 0.5, 'two-back heads spread out after "drank" (as the prose says)');
      ok(dr.subjAte >= 0.8 && dr.subjDrankVerb > dr.subjDrankSubj, 'subject heads keep to the subject after "ate" and read "drank" instead after "drank" (as the prose says)');
      const ps = ctx.measuredValues.pairShape;
      ok(ps.l1Ratio < 0.8 && ps.l0Shared < ps.weakOther, 'layer 1 sharing pairs are clearly closer and layer 0 pairs a little closer (as the prose says)');
      ok(ctx.measuredValues.best.v < 0.5, 'averaged over all words no head has a strong favourite (the prose says the habits get much weaker)');
      ok(Math.abs(ctx.measuredValues.worst.change) < 0.015, 'removing one head changes the accuracy by at most about a point (the prose calls it small)');
      ok(M.accuracy.layers[0].change < -0.02 && Math.abs(M.accuracy.layers[1].change) < 0.01, 'removing layer 0 hurts and removing layer 1 hardly matters (as the prose says)');
      for (const hd of M.heads) for (const k of ['prev', 'two', 'subj', 'first', 'self']) ok(hd.the[k] >= 0 && hd.the[k] <= 1.0001, `${hd.name} share ${k} is a share`);
    }

    // 6. every number in the prose was filled
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    const empty = Array.from(document.querySelectorAll('article [data-i18n]:not([hidden]) span[data-value]')).filter((n) => n.textContent.trim() === '').map((n) => n.dataset.value);
    ok(empty.length === 0, `prose values still empty: ${empty.slice(0, 5).join(', ')}`);

    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : `maps are causal, counts match the engine (${shapes.length} shapes, ${sizes} slider sizes), prose values filled` };
  },
};
