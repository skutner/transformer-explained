// Widget ch15-quantize: the real demo model at float32, int8 and int4 (engine quantizeModel): size, loss on held-out text, next-token
// probabilities, text generated with the same seed, and a histogram of one matrix on its quantization grid.
// The rounding is simulated (see quant-core.js); only the weights are rounded.

import { slider, segmented, button } from '../../ui/controls.js';
import { h, onResize, uid } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch15.js';
import * as Q from './quant-core.js';
import { histogramData, drawHistogram } from './histogram.js';
import { PROMPTS, SAMPLE_PROMPT, SAMPLE_TOKENS, pieceLabel } from './context.js';

const tr = (k, v) => t(S, k, v);
const n0 = (v) => Math.round(v).toLocaleString('en-US');
const f4 = (v) => v.toFixed(4).replace('-', '−');
const f3 = (v) => v.toFixed(3).replace('-', '−');
const f2 = (v) => v.toFixed(2).replace('-', '−');
const signed = (v, d = 4) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);

export const MATRICES = [
  { name: 'block0.attn.q.weight', key: 'ch15-q-m-q' },
  { name: 'block0.mlp.up.weight', key: 'ch15-q-m-up' },
  { name: 'block1.mlp.down.weight', key: 'ch15-q-m-down' },
  { name: 'lm_head.weight', key: 'ch15-q-m-head' },
  { name: 'wte.weight', key: 'ch15-q-m-wte' },
];
const FORMAT_KEYS = { fp32: 'ch15-q-f-fp32', int8: 'ch15-q-f-int8', int4: 'ch15-q-f-int4' };

export function mountQuantize(host, ctx) {
  const { model, tok, models, measured: m } = ctx;
  const state = { prompt: 'cat', mode: 'sample', seed: 1, matrix: MATRICES[0].name, bits: 4, view: 'channel', channel: 0 };
  const views = new Map();
  let ui = null;
  let stopResize = null;

  const label = (id) => pieceLabel(tok.vocab[id]);
  const viewOf = (name, bits) => {
    const key = `${name}|${bits}`;
    if (!views.has(key)) views.set(key, Q.matrixView(model, name, bits));
    return views.get(key);
  };
  const tokChip = (id, extra) => h('span', { class: ['ch15-tok', extra], text: label(id) });

  // ------------------------------------------------------------ the three formats
  function formatsPanel() {
    const cards = Q.FORMATS.map((f) => {
      const sz = m.sizes[f.id];
      const loss = m.loss[f.id];
      const dloss = loss - m.loss.fp32;
      const row = (key, value, strong, name) => [h('dt', { text: tr(key) }), h('dd', { text: value, class: strong ? 'is-strong' : null, 'data-stat': name })];
      return h('li', { class: ['ch15-fcard', `is-${f.id}`], 'data-format': f.id },
        h('h4', { class: 'ch15-fname', text: tr(FORMAT_KEYS[f.id]) }),
        h('dl', { class: 'ch15-fvals' },
          ...row('ch15-q-bits', f.bits === 32 ? '32' : String(f.bits), false, 'bits'),
          ...row('ch15-q-size', `${n0(sz.bytes)} B`, true, 'bytes'),
          ...row('ch15-q-ratio', f.id === 'fp32' ? '1×' : `${(m.sizes.fp32.bytes / sz.bytes).toFixed(1)}×`, false, 'ratio'),
          ...row('ch15-q-loss', loss.toFixed(5), true, 'loss'),
          ...row('ch15-q-dloss', f.id === 'fp32' ? '—' : signed(dloss, 5), false, 'dloss')));
    });
    return h('section', { class: 'ch15-panel' },
      h('h4', { class: 'ch15-sub', text: tr('ch15-q-formats-title') }),
      h('ul', { class: 'ch15-formats', 'aria-label': tr('ch15-q-formats-title') }, cards),
      h('p', { class: 'ch15-note', text: tr('ch15-q-formats-note', { w: ctx.windows.length, t: model.config.contextLength, scales: n0(m.sizes.int8.scales), sb: n0(m.sizes.int8.bytesScales) }) }));
  }

  // ------------------------------------------------------------ next-token probabilities
  function nextPanel() {
    const box = h('section', { class: 'ch15-panel' });
    const promptSeg = segmented({
      label: tr('ch15-q-prompt'), value: state.prompt,
      options: PROMPTS.map((p) => ({ value: p.id, label: p.text })),
      onChange: (v) => { state.prompt = v; drawNext(); },
    });
    ui.nextBody = h('div', { class: 'ch15-next-body' });
    box.append(h('h4', { class: 'ch15-sub', text: tr('ch15-q-next-title') }), promptSeg.el, ui.nextBody);
    return box;
  }

  function drawNext() {
    const text = PROMPTS.find((p) => p.id === state.prompt).text;
    const nt = Q.nextTokenAll(models, tok, text);
    const top = nt.fp32.top;
    const bar = (p, f) => h('span', { class: ['ch15-pbar', `is-${f}`] },
      h('span', { class: 'ch15-pbar-track', 'aria-hidden': 'true' }, h('span', { style: { width: `${Math.max(0.4, p * 100)}%` } })),
      h('span', { class: 'ch15-pbar-num', text: f4(p) }));
    const rows = top.map((e) => h('li', { class: 'ch15-prow' },
      h('div', { class: 'ch15-prow-tok' }, tokChip(e.id)),
      h('div', { class: 'ch15-prow-bars' }, Q.FORMATS.map((f) => h('div', { class: 'ch15-prow-line' }, h('span', { class: 'ch15-prow-f', text: tr(FORMAT_KEYS[f.id]) }), bar(nt[f.id].probs[e.id], f.id))))));
    const tv = (f) => Q.totalVariation(nt.fp32.probs, nt[f].probs);
    const mc = (f) => Q.maxChange(nt.fp32.probs, nt[f].probs);
    const same = (f) => nt[f].top[0].id === nt.fp32.top[0].id;
    ui.nextBody.replaceChildren(
      h('p', { class: 'ch15-note', text: tr('ch15-q-next-lead', { text }) }),
      h('ol', { class: 'ch15-prows', 'aria-label': tr('ch15-q-next-title') }, rows),
      h('p', { class: 'ch15-note ch15-next-sum', 'data-next': 'summary', text: tr('ch15-q-next-sum', {
        mc8: f4(mc('int8')), mc4: f4(mc('int4')), tv8: f4(tv('int8')), tv4: f4(tv('int4')),
        same: same('int8') && same('int4') ? tr('ch15-q-next-same') : tr('ch15-q-next-notsame'),
      }) }));
    ui.nextData = { nt };
  }

  // ------------------------------------------------------------ the same seed
  function samplePanel() {
    const box = h('section', { class: 'ch15-panel' });
    const mode = segmented({
      label: tr('ch15-q-s-mode'), value: state.mode,
      options: [{ value: 'sample', label: tr('ch15-q-s-sample') }, { value: 'greedy', label: tr('ch15-q-s-greedy') }],
      onChange: (v) => { state.mode = v; drawSamples(); },
    });
    const next = button({ label: tr('ch15-q-s-next'), onClick: () => { state.seed++; state.mode = 'sample'; mode.set('sample', { silent: true }); drawSamples(); } });
    ui.seedLabel = h('span', { class: 'ch15-seed', 'aria-live': 'polite' });
    ui.sampleBody = h('div', { class: 'ch15-sample-body' });
    box.append(h('h4', { class: 'ch15-sub', text: tr('ch15-q-s-title') }),
      h('p', { class: 'ch15-note', text: tr('ch15-q-s-lead', { prompt: SAMPLE_PROMPT, n: SAMPLE_TOKENS }) }),
      h('div', { class: 'ch15-controls' }, mode.el, h('div', { class: 'ch15-seedbox' }, next, ui.seedLabel)),
      ui.sampleBody);
    return box;
  }

  function drawSamples() {
    const prompt = Array.from(tok.encode(SAMPLE_PROMPT));
    const gen = {};
    for (const f of Q.FORMATS) gen[f.id] = Q.generateIds(models[f.id], prompt, SAMPLE_TOKENS, { mode: state.mode, seed: state.seed });
    ui.seedLabel.textContent = state.mode === 'sample' ? tr('ch15-q-s-seed', { seed: state.seed }) : tr('ch15-q-s-seed-none');
    const lines = Q.FORMATS.map((f) => {
      const d = f.id === 'fp32' ? -1 : Q.firstDifference(gen.fp32, gen[f.id]);
      const toks = gen[f.id].map((id, i) => h('span', { class: ['ch15-gtok', d >= 0 && i === d && 'is-diff', d >= 0 && i > d && 'is-after'], text: label(id) }));
      const verdict = f.id === 'fp32' ? tr('ch15-q-s-reference') : d < 0 ? tr('ch15-q-s-identical') : tr('ch15-q-s-differs', { i: d });
      return h('li', { class: ['ch15-sline', `is-${f.id}`], 'data-format': f.id, 'data-diff': String(d) },
        h('div', { class: 'ch15-sline-head' }, h('strong', { text: tr(FORMAT_KEYS[f.id]) }), h('span', { class: 'ch15-sline-verdict', text: verdict })),
        h('div', { class: 'ch15-gtoks' }, toks));
    });
    ui.sampleBody.replaceChildren(h('ul', { class: 'ch15-slines' }, lines), h('p', { class: 'ch15-note', text: tr('ch15-q-s-note') }));
    ui.sampleData = gen;
  }

  // ------------------------------------------------------------ the histogram
  function histPanel() {
    const box = h('section', { class: 'ch15-panel' });
    const selId = uid('ch15-sel');
    const select = h('select', { class: 'ch15-select', id: selId, onChange: (e) => { state.matrix = e.target.value; state.channel = 0; syncChannel(); drawHist(); } },
      MATRICES.map((mt) => {
        const t_ = model.parameters().find((p) => p.name === mt.name).tensor;
        return h('option', { value: mt.name, selected: mt.name === state.matrix ? true : null, text: tr(mt.key, { r: t_.shape[0], c: t_.shape[1] }) });
      }));
    const bitsSeg = segmented({
      label: tr('ch15-q-h-bits'), value: String(state.bits),
      options: [{ value: '8', label: tr('ch15-q-f-int8') }, { value: '4', label: tr('ch15-q-f-int4') }],
      onChange: (v) => { state.bits = Number(v); drawHist(); },
    });
    const viewSeg = segmented({
      label: tr('ch15-q-h-view'), value: state.view,
      options: [{ value: 'channel', label: tr('ch15-q-h-channel') }, { value: 'matrix', label: tr('ch15-q-h-matrix') }],
      onChange: (v) => { state.view = v; syncChannel(); drawHist(); },
    });
    ui.chan = slider({
      label: tr('ch15-q-h-chan'), min: 0, max: 63, step: 1, value: state.channel, format: (v) => String(v),
      onInput: (v) => { state.channel = v; drawHist(); },
    });
    ui.stage = h('div', { class: 'ch15-hist-stage' });
    ui.histStats = h('dl', { class: 'ch15-hstats' });
    ui.histTable = h('div', { class: 'ch15-htable' });
    box.append(h('h4', { class: 'ch15-sub', text: tr('ch15-q-h-title') }),
      h('p', { class: 'ch15-note', text: tr('ch15-q-h-lead') }),
      h('div', { class: 'ch15-controls' },
        h('label', { class: 'ctl ch15-field', for: selId }, h('span', { class: 'ctl-label', text: tr('ch15-q-h-matrix-label') }), select),
        bitsSeg.el, viewSeg.el),
      h('div', { class: 'ch15-chanbox' }, ui.chan.el),
      ui.stage, ui.histLegend = histLegend(), ui.histStats, ui.histTable);
    ui.chanBox = box.querySelector('.ch15-chanbox');
    syncChannel();
    return box;
  }

  function histLegend() {
    return h('ul', { class: 'ch15-legend ch15-hist-legend' },
      h('li', {}, h('span', { class: 'ch15-sw ch15-sw-fine', 'aria-hidden': 'true' }), h('span', { text: tr('ch15-q-h-leg-fine') })),
      h('li', {}, h('span', { class: 'ch15-sw ch15-sw-level', 'aria-hidden': 'true' }), h('span', { text: tr('ch15-q-h-leg-level') })));
  }

  function syncChannel() {
    const v = viewOf(state.matrix, state.bits);
    state.channel = Math.min(state.channel, v.channels - 1);
    ui.chan.setRange(0, v.channels - 1, 1);
    ui.chan.set(state.channel, { silent: true });
    ui.chanBox.hidden = state.view !== 'channel';
  }

  function drawHist() {
    const view = viewOf(state.matrix, state.bits);
    state.channel = Math.min(state.channel, view.channels - 1);
    if (ui.chan.get() !== state.channel) ui.chan.set(state.channel, { silent: true });
    ui.chanBox.hidden = state.view !== 'channel';
    const data = histogramData(view, state.view, state.channel);
    const width = Math.max(240, Math.round(ui.stage.clientWidth || 320));
    const height = width < 480 ? 210 : 240;
    const svgEl = drawHistogram(data, {
      width, height,
      labels: { aria: tr('ch15-q-h-aria', { bits: state.bits, levels: 2 * data.qmax + 1 }), xChannel: tr('ch15-q-h-x-channel'), xMatrix: tr('ch15-q-h-x-matrix'), y: tr('ch15-q-h-y') },
    });
    ui.stage.replaceChildren(svgEl);
    const err = Q.roundingError(view);
    const stat = (key, value, name) => [h('dt', { text: tr(key) }), h('dd', { text: value, 'data-stat': name })];
    const rows = [];
    if (state.view === 'channel') {
      const ch = Q.channelValues(view, state.channel);
      rows.push(...stat('ch15-q-h-s-scale', f4(ch.scale), 'scale'), ...stat('ch15-q-h-s-max', f4(ch.maxAbs), 'max'),
        ...stat('ch15-q-h-s-used', tr('ch15-q-h-s-used-v', { used: data.usedLevels, total: 2 * data.qmax + 1, n: ch.w.length }), 'used'));
      ui.histTable.replaceChildren(weightTable(ch));
    } else {
      rows.push(...stat('ch15-q-h-s-channels', n0(view.channels), 'channels'), ...stat('ch15-q-h-s-weights', n0(view.w.length), 'weights'),
        ...stat('ch15-q-h-s-used', tr('ch15-q-h-s-used-v', { used: data.usedLevels, total: 2 * data.qmax + 1, n: view.w.length }), 'used'));
      ui.histTable.replaceChildren();
    }
    rows.push(...stat('ch15-q-h-s-err', tr('ch15-q-h-s-err-v', { mean: f3(err.meanSteps), max: f3(err.maxSteps) }), 'err'));
    ui.histStats.replaceChildren(...rows);
    ui.histData = data;
  }

  function weightTable(ch) {
    const n = Math.min(6, ch.w.length);
    const head = ['ch15-q-t-w', 'ch15-q-t-div', 'ch15-q-t-q', 'ch15-q-t-back', 'ch15-q-t-err'];
    const rows = [];
    for (let i = 0; i < n; i++) {
      const back = ch.q[i] * ch.scale;
      rows.push(h('tr', {}, h('td', { text: f4(ch.w[i]) }), h('td', { text: f2(ch.w[i] / ch.scale) }), h('td', { text: String(ch.q[i]).replace('-', '−') }), h('td', { text: f4(back) }), h('td', { text: f4(Math.abs(ch.w[i] - back)) })));
    }
    return h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch15-q-t-label') },
      h('table', { class: 'ch15-table', 'data-table': 'weights' }, h('caption', { class: 'visually-hidden', text: tr('ch15-q-t-label') }),
        h('thead', {}, h('tr', {}, head.map((k) => h('th', { scope: 'col', text: tr(k) })))), h('tbody', {}, rows)));
  }

  // ------------------------------------------------------------ the whole widget
  function build() {
    stopResize?.();
    ui = {};
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch15-q-title') }),
      formatsPanel(), nextPanel(), samplePanel(), histPanel(),
      h('p', { class: 'widget-caption', text: tr('ch15-q-cap') }));
    drawNext(); drawSamples(); drawHist();
    stopResize = onResize(ui.stage, () => drawHist());
  }

  build();
  onLangChange(build);
  return {
    state,
    get data() { return { next: ui.nextData, samples: ui.sampleData, hist: ui.histData }; },
    set(patch) { Object.assign(state, patch); build(); },
    formatCards: () => Object.fromEntries([...host.querySelectorAll('.ch15-fcard')].map((c) => [c.dataset.format, Object.fromEntries([...c.querySelectorAll('dd')].map((d) => [d.dataset.stat, d.textContent]))])),
  };
}
