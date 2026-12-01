// Chapter 7 (Residuals and normalization): the residual stream, the norm explorer and the pre-norm against post-norm
// run. The stream widget needs the demo model; the other two do not, so they appear at once and the stream widget
// replaces its placeholder when the model has loaded. Every number in the prose comes from here through fillValues.

import { h, fmtInt } from '../ui/util.js';
import { t, joinList, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { getDemoModel } from '../model/demo.js';
import { GPT, RMSNorm, LayerNorm } from '../engine/index.js';
import S from '../i18n/ch07.js';
import { decompose, normalize, stats, toyGradients, NORM_EPS } from './ch07/data.js';
import { mountStream, show } from './ch07/stream.js';
import { mountNorms } from './ch07/norms.js';
import { mountPrePost } from './ch07/prepost.js';
import { SETUP, CHOICES } from './ch07/prepost-core.js';

const tr = (k, v) => t(S, k, v);
const hosts = {
  stream: document.querySelector('[data-widget="ch07-stream"]'),
  norms: document.querySelector('[data-widget="ch07-norms"]'),
  prepost: document.querySelector('[data-widget="ch07-pre-post"]'),
};
for (const host of Object.values(hosts)) host?.classList.add('ch07-widget');

const f = (v, d = 2) => v.toFixed(d).replace('-', '−');
const vec = (a, d = 2) => `[${Array.from(a, (v) => f(v, d)).join(', ')}]`;
const sig = (v, n = 2) => v.toPrecision(n).replace('-', '−');
const sci = (v) => v.toExponential(1).replace('-', '−');

const handles = {};
const values = {};
const article = () => document.querySelector('article');
const fill = () => fillValues(article(), values, { digits: 2 });

// ---- the widgets that need no model: mounted at once ----
handles.norms = mountNorms(hosts.norms);
handles.prepost = mountPrePost(hosts.prepost);

/** Numbers for the norm worked example, the toy gradient and the pre/post setup. */
function staticValues() {
  const x = handles.norms.state.x.slice(); // the widget's starting numbers (it has not been edited yet)
  const st = stats(x);
  const out = normalize(x);
  const sLn = stats(out.ln), sRms = stats(out.rms);
  const toy = toyGradients();
  const pp = handles.prepost.info;
  return {
    'ch07-eps': NORM_EPS.toFixed(5),
    'ch07-nx-all': vec(x, 1),
    'ch07-nx1': f(x[0], 1),
    'ch07-nmean': f(st.mean),
    'ch07-nstd': f(st.std),
    'ch07-nrms': f(st.rms),
    'ch07-nln1': f(out.ln[0]),
    'ch07-nrms1': f(out.rms[0]),
    'ch07-nln-all': vec(out.ln),
    'ch07-nrmsn-all': vec(out.rms),
    'ch07-nln-mean': f(sLn.mean),
    'ch07-nln-rms': f(sLn.rms),
    'ch07-nrmsn-mean': f(sRms.mean),
    'ch07-nrmsn-rms': f(sRms.rms),
    'ch07-toy-d': toy.d,
    'ch07-toy-layers': toy.layers,
    'ch07-toy-scale': String(toy.scale),
    'ch07-toy-plain': sig(toy.plain),
    'ch07-toy-res': sig(toy.residual),
    'ch07-toy-ref': sig(Math.sqrt(toy.d)),
    'ch07-nm-n': handles.norms.state.x.length,
    'ch07-pp-seed-first': CHOICES.seeds[0],
    'ch07-pp-seed-last': CHOICES.seeds[CHOICES.seeds.length - 1],
    'ch07-pp-lr-low': String(CHOICES.lr[0]),
    'ch07-pp-lr-mid': String(CHOICES.lr[1]),
    'ch07-pp-lr-high': String(CHOICES.lr[CHOICES.lr.length - 1]),
    'ch07-pp-deep': Math.max(...CHOICES.layers),
    'ch07-pp-shallow': Math.min(...CHOICES.layers),
    'ch07-pp-warm': Math.max(...CHOICES.warmup),
    'ch07-pp-cells': CHOICES.layers.length * CHOICES.lr.length * CHOICES.warmup.length,
    'ch07-pp-steps': SETUP.steps,
    'ch07-pp-chars': fmtInt(pp.characters),
    'ch07-pp-vocab': pp.vocabSize,
    'ch07-pp-unigram': f(pp.unigramEntropy),
    'ch07-pp-ln-vocab': f(Math.log(pp.vocabSize)),
  };
}

/** Numbers from the demo model and the stream decomposition. */
function modelValues(model, tok, data) {
  const c = model.config;
  const cat = cat0(data);
  const ex = cat.stages[2]; // the MLP of block 0 (the third stage: embedding, attention, MLP)
  const before = cat.stages[1].streamLength;
  const emb = data.tokens.map((tk) => tk.stages[0].streamLength);
  const fin = data.tokens.map((tk) => tk.stages[tk.stages.length - 1].streamLength);
  const ratio = data.tokens.reduce((s, tk, i) => s + fin[i] / emb[i], 0) / data.tokens.length;
  const countNorms = (m) => m.namedModules().filter(({ module }) => module instanceof RMSNorm || module instanceof LayerNorm).length;
  const post = new GPT({ ...c, normPlacement: 'post' });
  const nPre = countNorms(model);
  const v = {
    'ch07-d': c.dModel,
    'ch07-layers': c.nLayers,
    'ch07-n-adds': 2 * c.nLayers,
    'ch07-n-tokens': data.tokens.length,
    'ch07-tok-cat': show(cat.piece),
    'ch07-model-norm': c.norm === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm',
    'ch07-emb-min': f(Math.min(...emb)), 'ch07-emb-max': f(Math.max(...emb)),
    'ch07-fin-min': f(Math.min(...fin)), 'ch07-fin-max': f(Math.max(...fin)),
    'ch07-ratio': f(ratio, 1),
    'ch07-ex-before': f(before), 'ch07-ex-added': f(ex.addedLength), 'ch07-ex-sum': f(before + ex.addedLength),
    'ch07-ex-after': f(ex.streamLength), 'ch07-ex-cos': f(ex.cosine),
    'ch07-sum-err': sci(data.maxSumError),
    'ch07-nnorm-pre': nPre, 'ch07-nnorm-post': countNorms(post), 'ch07-norm-params': nPre * c.dModel,
  };
  v['ch07-cat-s0'] = f(cat.stages[0].streamLength);
  Object.assign(v, wordValues(cat));
  return v;
}

const cat0 = (data) => data.tokens.find((tk) => tk.piece === ' cat') || data.tokens[1];

/** The prose values that contain words ("a, b and c", "attention", "block"): built again when the language changes. */
function wordValues(cat) {
  const part = (st) => tr('ch07-v-part', { v: f(st.addedLength), kind: tr(st.kind === 'attn' ? 'ch07-v-attn' : 'ch07-v-mlp'), n: st.layer });
  return {
    'ch07-cat-adds': joinList(cat.stages.slice(1).map(part)),
    'ch07-cat-streams': joinList(cat.stages.slice(1).map((st) => f(st.streamLength))),
  };
}

Object.assign(values, staticValues()); // the prose numbers that need no model; the page is filled once the model has loaded

// ---- the stream widget: needs the demo model ----
let skeleton = 'loading'; // 'loading', 'error' or null once the stream widget is mounted
const streamSkeleton = () => {
  if (!skeleton) return;
  const error = skeleton === 'error';
  hosts.stream?.replaceChildren(h('p', { class: ['widget-caption', error ? 'ch07-error' : ''], role: error ? 'alert' : null, text: tr(error ? 'ch07-error' : 'ch07-loading') }));
};
streamSkeleton();
onLangChange(streamSkeleton);

const ready = getDemoModel().then(({ model, tokenizer }) => {
  const data = decompose(model, tokenizer);
  handles.data = data;
  handles.model = model;
  Object.assign(values, modelValues(model, tokenizer, data));
  skeleton = null;
  handles.stream = mountStream(hosts.stream, data, { initial: Math.max(0, data.tokens.findIndex((tk) => tk.piece === ' cat')) });
  fill();
  onLangChange(() => { Object.assign(values, wordValues(cat0(data))); fill(); });
  for (const host of Object.values(hosts)) host.dataset.ready = 'true';
  document.documentElement.dataset.ch07Ready = 'true';
  return data;
}).catch((err) => {
  console.error('ch07: could not start the stream widget', err);
  skeleton = 'error';
  streamSkeleton();
  fill();
  throw err;
});

window.__ch07 = { ready, handles, values };

window.__check = {
  async run() {
    const data = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };

    // 1. the stream: the embedding plus the four additions is the model's own hidden state, for every token
    ok(data.maxSumError < 1e-4, `the stream decomposition does not add up (largest difference ${data.maxSumError})`);
    ok(handles.stream.rowCount() === 1 + 2 * data.nLayers, 'the stream widget shows one row per stage');
    handles.stream.select(0);
    ok(hosts.stream.querySelector('.ch07-status')?.textContent.includes(show(data.tokens[0].piece)), 'choosing a token updates the stream widget');
    handles.stream.select(Math.max(0, data.tokens.findIndex((tk) => tk.piece === ' cat')));
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    ok(hosts.stream.querySelector('svg.diagram') !== null, 'the stream diagram is drawn');

    // 2. the norm explorer: LayerNorm gives mean 0 and RMS 1; RMSNorm gives RMS 1; shifts and scales behave as the text says
    const nm = handles.norms;
    nm.reset();
    const o = nm.outputs();
    const sLn = stats(o.ln), sRms = stats(o.rms);
    ok(Math.abs(sLn.mean) < 1e-5 && Math.abs(sLn.rms - 1) < 1e-3, `LayerNorm output has mean ${sLn.mean} and RMS ${sLn.rms}`);
    ok(Math.abs(sRms.rms - 1) < 1e-3, `RMSNorm output has RMS ${sRms.rms}`);
    const maxDiff = (x, y) => Math.max(...x.map((v, i) => Math.abs(v - y[i])));
    // the buttons, pressed like a reader does, from the start and from an edited vector
    let totalDoubles = 0;
    for (const fresh of [false, true, true, true]) {
      if (fresh) nm.press('fresh'); else nm.reset();
      nm.setValues(nm.state.x.map((v, i) => (i === 2 ? Math.round((v + 0.7) * 10) / 10 : v))); // an edit first
      const o1 = nm.outputs();
      ok(nm.press('shift'), 'the shift button can be pressed');
      const o2 = nm.outputs();
      ok(maxDiff(o2.ln, o1.ln) < 1e-3, 'LayerNorm should not change when every number is shifted');
      ok(maxDiff(o2.rms, o1.rms) > 0.02, 'RMSNorm should change when every number is shifted');
      ok(nm.compareText() === tr('ch07-nm-compare', { ln: maxDiff(o2.ln, o1.ln).toFixed(2), rms: maxDiff(o2.rms, o1.rms).toFixed(2) }), 'the last line compares with the state before the press'); // in the page's language
      let presses = 0;
      for (;;) {
        const x0 = nm.state.x.slice(), o3 = nm.outputs();
        if (!nm.press('double')) break;
        presses += 1;
        ok(nm.state.x.every((v, i) => Math.abs(v - 2 * x0[i]) < 1e-9), 'doubling is exact (no number is clamped)');
        ok(maxDiff(nm.outputs().ln, o3.ln) < 1e-3 && maxDiff(nm.outputs().rms, o3.rms) < 1e-3, 'neither norm should change when every number is doubled');
      }
      totalDoubles += presses;
      ok(nm.state.x.every((v) => Math.abs(v) <= 6 + 1e-9), 'numbers stay on the chart');
    }
    ok(totalDoubles >= 2, `the double button worked ${totalDoubles} times`);
    nm.reset();
    // a reader's gestures: arrow key on a handle, and a drag to the top of the chart
    const handle = nm.handles()[0];
    const before = nm.state.x[0];
    handle.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
    ok(Math.abs(nm.state.x[0] - (before + 0.1)) < 1e-9, 'the arrow key moves a bar by 0.1');
    const plot = handle.parentElement.getBoundingClientRect();
    handle.dispatchEvent(new PointerEvent('pointerdown', { clientY: plot.top + 1, pointerId: 1, bubbles: true }));
    ok(nm.state.x[0] > 3.5, `dragging a bar to the top sets a large value (got ${nm.state.x[0]})`);
    nm.reset();

    // 3. pre-norm against post-norm: a short real run in a worker, both losses fall, no failure
    const pp = handles.prepost;
    pp.set({ layers: 2, lr: 0.003, warmup: 1, seed: 1 });
    pp.start();
    let res = null;
    try { res = await pp.finished(60000); } catch (err) { ok(false, `the training run failed: ${err.message}`); }
    if (res) {
      for (const p of ['pre', 'post']) {
        const ls = res[p].losses;
        ok(ls.length === SETUP.steps && ls.every(Number.isFinite), `${p}-norm run produced ${ls.length} finite losses`);
        const head = ls.slice(0, 5).reduce((s, v) => s + v, 0) / 5, tail = ls.slice(-10).reduce((s, v) => s + v, 0) / 10;
        ok(tail < head - 0.5, `${p}-norm loss falls (from ${head.toFixed(2)} to ${tail.toFixed(2)})`);
      }
      ok(pp.state.mode === 'worker', `the run used ${pp.state.mode}, expected a worker`);
    }
    pp.set({ layers: 6, lr: 0.003, warmup: 1, seed: 1 });
    pp.clear();

    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : 'stream adds up, norms behave, pre/post runs train' };
  },
};
