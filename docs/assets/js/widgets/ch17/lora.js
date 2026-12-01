// Widget ch17-lora: fine-tune the demo model with LoRA adapters, live, off the main thread.
// The numbers come from lora-core.js (the engine) through the worker (lora-run.js); this file only draws them.

import { slider, segmented, button } from '../../ui/controls.js';
import { LinePlot } from '../../ui/plot.js';
import { h, fmtInt } from '../../ui/util.js';
import { t, getLang, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch17.js';
import { DEFAULTS, TARGET_SETS, adapterCount } from './lora-core.js';
import { bus } from './lora-bus.js';

const tr = (k, v) => t(S, k, v);
const show = (piece) => String(piece).replace(/ /g, '␣').replace(/\n/g, '↵');
const f3 = (v) => v.toFixed(3).replace('-', '−');
const f2 = (v) => v.toFixed(2).replace('-', '−');
export const nf = fmtInt;
const sci = (v) => (v === 0 ? '0' : v.toExponential(1).replace('e+', 'e').replace('-', '−'));
const pct = (a, b) => `${((a / b) * 100).toFixed(2)}%`;

const TARGET_LABEL = { qv: 'ch17-lora-t-qv', attn: 'ch17-lora-t-attn', all: 'ch17-lora-t-all' };
const DATA_LABEL = { habit: 'ch17-lora-d-habit', mixed: 'ch17-lora-d-mixed' };

export function mountLora(host, { client, config }) {
  const state = {
    settings: { rank: DEFAULTS.rank, targets: DEFAULTS.targets, data: DEFAULTS.data },
    phase: 'loading', // loading | idle | training | trained | merged | error
    run: 0, step: 0, steps: DEFAULTS.steps,
    base: null, total: 0, info: null, result: null, merged: null, losses: [], message: '', ms: 0,
    history: [], seq: 0, running: null,   // seq numbers the finished runs for good: the table keeps the last 8, so row 1 may be run 2 or later
    opening: true, // the first fine-tune is the page's own; Reset waits until it is done
  };
  let ui = {}, plot = null;

  const mount = () => {
    plot?.destroy();
    const rank = slider({
      label: tr('ch17-lora-rank'), min: 1, max: 8, step: 1, value: state.settings.rank,
      format: (v) => tr('ch17-lora-rank-value', { r: v }),
      onInput: (v) => { state.settings.rank = v; paintParams(); },
    });
    const targets = segmented({
      label: tr('ch17-lora-targets'), value: state.settings.targets,
      options: Object.keys(TARGET_LABEL).map((k) => ({ value: k, label: tr(TARGET_LABEL[k]) })),
      onChange: (v) => { state.settings.targets = v; paintParams(); },
    });
    const data = segmented({
      label: tr('ch17-lora-data'), value: state.settings.data,
      options: Object.keys(DATA_LABEL).map((k) => ({ value: k, label: tr(DATA_LABEL[k]) })),
      onChange: (v) => { state.settings.data = v; paintParams(); },
    });
    const run = button({ label: tr('ch17-lora-run'), variant: 'primary', onClick: () => start() });
    const merge = button({ label: tr('ch17-lora-merge'), onClick: () => doMerge() });
    const reset = button({ label: tr('ch17-lora-reset'), onClick: () => doReset() });
    ui = {
      rank, targets, data, run, merge, reset,
      status: h('p', { class: 'ch17-status', role: 'status', 'aria-live': 'polite' }),
      progress: h('progress', { class: 'ch17-progress', max: 100, value: 0, 'aria-label': tr('ch17-lora-progress') }),
      params: h('div', { class: 'ch17-params' }),
      plotBox: h('div', { class: 'ch17-plot' }),
      probes: h('div', { class: 'ch17-probes' }),
      samples: h('div', { class: 'ch17-samples' }),
      mergeBox: h('div', { class: 'ch17-merge', hidden: true }),
      runs: h('div', { class: 'ch17-runs' }),
    };
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch17-lora-title') }),
      h('p', { class: 'ch17-lead', text: tr('ch17-lora-lead') }),
      h('div', { class: 'ch17-controls' }, rank.el, targets.el, data.el),
      h('div', { class: 'ch17-buttons' }, run, merge, reset),
      ui.status, ui.progress,
      ui.params,
      h('h4', { class: 'ch17-h4', text: tr('ch17-lora-h-loss') }),
      ui.plotBox,
      h('h4', { class: 'ch17-h4', text: tr('ch17-lora-h-probes') }),
      ui.probes,
      h('h4', { class: 'ch17-h4', text: tr('ch17-lora-h-samples') }),
      ui.samples,
      ui.mergeBox,
      h('h4', { class: 'ch17-h4', text: tr('ch17-lora-h-runs') }),
      ui.runs,
      h('p', { class: 'widget-caption', text: tr('ch17-lora-cap') }));
    plot = new LinePlot(ui.plotBox, {
      series: [{ id: 'loss', label: tr('ch17-lora-loss-label') }],
      xLabel: tr('ch17-lora-x'), yLabel: tr('ch17-lora-y'), yMin: 0, ariaLabel: tr('ch17-lora-plot-label'),
      xFormat: (v) => String(Math.round(v)),
    });
    state.losses.forEach((l, i) => plot.push('loss', i + 1, l));
    paint();
  };

  // ---- actions ----
  function start() {
    if (state.phase === 'training' || state.phase === 'loading') return;
    state.run += 1;
    state.running = { ...state.settings };
    state.phase = 'training';
    state.step = 0;
    state.losses = [];
    state.result = null;
    state.merged = null;
    state.message = '';
    plot?.clear('loss');
    bus.set({ result: null });
    client.send({ type: 'train', run: state.run, settings: { ...state.settings, steps: DEFAULTS.steps } });
    paint();
  }
  function doMerge() {
    if (state.phase !== 'trained') return;
    client.send({ type: 'merge', run: state.run });
  }
  function doReset() {
    if (state.phase === 'loading' || state.opening) return;
    state.run += 1; // messages of the run that is being stopped are ignored
    state.phase = 'idle';
    state.result = null; state.merged = null; state.losses = []; state.info = null; state.message = '';
    plot?.clear('loss');
    bus.set({ result: null });
    client.send({ type: 'reset' });
    paint();
  }

  const off = client.on((msg) => {
    if (msg.type === 'ready' || msg.type === 'reset') {
      state.base = msg.base;
      if (msg.total) state.total = msg.total;
      bus.set({ base: msg.base, result: null });
      if (state.phase === 'loading' || msg.type === 'reset') state.phase = 'idle';
      paint();
      return;
    }
    if (msg.type === 'error') {
      if (msg.run && msg.run !== state.run) return;
      state.opening = false;
      state.phase = 'error';
      state.message = msg.message;
      paint();
      return;
    }
    if (msg.run !== state.run) return;
    if (msg.type === 'started') { state.info = msg.info; paint(); }
    else if (msg.type === 'progress') {
      const first = state.losses.length;
      msg.losses.forEach((l, i) => { state.losses.push(l); plot?.push('loss', first + i + 1, l); });
      state.step = msg.step;
      paintStatus();
    } else if (msg.type === 'done') {
      state.opening = false;
      state.phase = 'trained';
      state.result = msg.result;
      state.ms = msg.ms;
      state.history.push({ n: ++state.seq, ...state.running, trainable: msg.result.trainable, total: msg.result.total,
        loss: msg.result.losses.at(-1), catAfter: msg.result.probes[0].focusAfter, dogAfter: msg.result.probes[1].oldAfter, ms: msg.ms });
      if (state.history.length > 8) state.history.shift();
      bus.set({ result: msg.result });
      paint();
    } else if (msg.type === 'merged') {
      state.phase = 'merged';
      state.merged = msg.result;
      paint();
    }
  });

  // ---- drawing ----
  function view() { return state.result || state.base; }

  function paintParams() {
    // Before a run, the counts follow the controls (from the model's sizes); during and after, they are the run's own.
    const s = state.running && state.phase !== 'idle' && state.phase !== 'loading' ? state.running : state.settings;
    const r = s.rank;
    const trainable = state.phase === 'trained' || state.phase === 'training' || state.phase === 'merged'
      ? (state.result ? state.result.trainable : state.info ? state.info.trainable : adapterCount(config, TARGET_SETS[s.targets], r))
      : adapterCount(config, TARGET_SETS[s.targets], r);
    const total = state.total || 0;
    const merged = state.phase === 'merged';
    ui.params.replaceChildren(
      h('dl', { class: 'ch17-stats' },
        h('dt', { text: tr('ch17-lora-stat-trainable') }),
        h('dd', { 'data-stat': 'trainable', text: nf(trainable) }),
        h('dt', { text: tr('ch17-lora-stat-total') }),
        h('dd', { 'data-stat': 'total', text: total ? nf(total) : '—' }),
        h('dt', { text: tr('ch17-lora-stat-share') }),
        h('dd', { 'data-stat': 'share', text: total ? pct(trainable, total) : '—' })),
      h('div', { class: 'ch17-share', role: 'img', 'aria-label': tr('ch17-lora-share-label', { a: nf(trainable), b: nf(total) }) },
        h('span', { class: 'ch17-share-fill', style: { width: `${Math.max(0.5, total ? (trainable / total) * 100 : 0)}%` } })),
      h('p', { class: 'ch17-note', text: merged ? tr('ch17-lora-params-merged') : tr('ch17-lora-params-note', { layers: config.nLayers }) }));
  }

  function paintStatus() {
    const p = state.phase;
    let text = '';
    if (p === 'loading') text = tr('ch17-lora-loading');
    else if (p === 'idle') text = tr('ch17-lora-idle');
    else if (p === 'training') text = tr('ch17-lora-training', { step: state.step, steps: DEFAULTS.steps });
    else if (p === 'trained') text = tr('ch17-lora-trained', { steps: DEFAULTS.steps, s: (state.ms / 1000).toFixed(1), mode: client.mode === 'worker' ? tr('ch17-lora-in-worker') : tr('ch17-lora-in-page') });
    else if (p === 'merged') text = tr('ch17-lora-merged-status');
    else if (p === 'error') text = tr('ch17-lora-error', { message: state.message });
    ui.status.textContent = text;
    ui.status.classList.toggle('ch17-error', p === 'error');
    ui.progress.hidden = p !== 'training';
    ui.progress.value = (state.step / DEFAULTS.steps) * 100;
  }

  function paintProbes() {
    const v = view();
    if (!v) { ui.probes.replaceChildren(h('p', { class: 'ch17-msg', text: tr('ch17-lora-loading') })); return; }
    const after = Boolean(state.result);
    ui.probes.replaceChildren(...v.probes.map((p) => h('section', { class: 'ch17-probe', 'data-probe': p.id },
      h('h5', { class: 'ch17-h5' }, tr('ch17-lora-after-prompt'), ' ', h('code', { text: getLang() === 'ro' ? `„${p.prompt}”` : `“${p.prompt}”` })),
      h('ul', { class: 'ch17-prows' },
        h('li', { class: 'ch17-prow ch17-prow-head', 'aria-hidden': 'true' },
          h('span', { text: tr('ch17-lora-col-token') }), h('span', { text: tr('ch17-lora-word-before') }), h('span', { text: tr('ch17-lora-word-after') })),
        ...p.rows.map((r) => h('li', { class: ['ch17-prow', r.id === p.focusId && 'is-focus'], 'data-token': show(r.token) },
        h('code', { class: 'ch17-ptok', text: show(r.token) }),
        bar('ch17-before', tr('ch17-lora-word-before'), r.before),
        bar('ch17-after', tr('ch17-lora-word-after'), after ? r.after : null)))))));
  }

  function bar(cls, name, p) {
    return h('span', { class: ['ch17-pbar', cls] },
      h('span', { class: 'ch17-pname', text: name }),
      h('span', { class: 'ch17-track' }, p == null ? null : h('span', { class: 'ch17-fill', style: { width: `${Math.max(0, Math.min(1, p)) * 100}%` } })),
      h('span', { class: 'ch17-num', text: p == null ? '—' : f3(p) }));
  }

  function paintSamples() {
    const v = view();
    if (!v) { ui.samples.replaceChildren(); return; }
    const list = (items, name, cls) => h('div', { class: ['ch17-sample-col', cls] },
      h('h5', { class: 'ch17-h5', text: name }),
      items ? h('ol', { class: 'ch17-sample-list' }, items.map((s) => h('li', {}, h('code', { text: show(s) })))) : h('p', { class: 'ch17-note', text: tr('ch17-lora-no-samples') }));
    ui.samples.replaceChildren(
      list(v.samplesBefore, tr('ch17-lora-samples-before'), 'is-before'),
      list(state.result ? state.result.samplesAfter : null, tr('ch17-lora-samples-after'), 'is-after'));
  }

  function paintMerge() {
    const m = state.merged;
    ui.mergeBox.hidden = !m;
    if (!m) { ui.mergeBox.replaceChildren(); return; }
    ui.mergeBox.replaceChildren(
      h('h4', { class: 'ch17-h4', text: tr('ch17-lora-h-merge') }),
      h('p', { text: tr('ch17-lora-merge-text', { n: m.merged, a: nf(m.countWith), b: nf(m.countAfter), texts: m.texts }) }),
      h('dl', { class: 'ch17-stats' },
        h('dt', { text: tr('ch17-lora-merge-logit') }), h('dd', { 'data-stat': 'merge-logit', text: sci(m.maxLogit) }),
        h('dt', { text: tr('ch17-lora-merge-prob') }), h('dd', { 'data-stat': 'merge-prob', text: sci(m.maxProb) }),
        h('dt', { text: tr('ch17-lora-merge-samples') }), h('dd', { 'data-stat': 'merge-samples', text: m.samplesSame ? tr('ch17-yes') : tr('ch17-no') })));
  }

  function paintRuns() {
    if (state.history.length === 0) { ui.runs.replaceChildren(h('p', { class: 'ch17-note', text: tr('ch17-lora-no-runs') })); return; }
    const head = ['ch17-run-n', 'ch17-run-rank', 'ch17-run-layers', 'ch17-run-data', 'ch17-run-trainable', 'ch17-run-loss', 'ch17-run-cat', 'ch17-run-dog'];
    ui.runs.replaceChildren(h('div', { class: 'scroll-x' }, h('table', { class: 'data-table ch17-table ch17-runs-table' },
      h('thead', {}, h('tr', {}, head.map((k) => h('th', { scope: 'col', text: tr(k) })))),
      h('tbody', {}, state.history.map((r) => h('tr', {},
        h('th', { scope: 'row', text: String(r.n) }),
        h('td', { text: String(r.rank) }),
        h('td', { text: tr(TARGET_LABEL[r.targets]) }),
        h('td', { text: tr(DATA_LABEL[r.data]) }),
        h('td', { text: `${nf(r.trainable)} (${pct(r.trainable, r.total)})` }),
        h('td', { text: f2(r.loss) }),
        h('td', { text: f3(r.catAfter) }),
        h('td', { text: f3(r.dogAfter) })))))));
  }

  function paint() {
    const busy = state.phase === 'training' || state.phase === 'loading';
    ui.run.disabled = busy;
    ui.merge.disabled = state.phase !== 'trained';
    ui.reset.disabled = state.phase === 'loading' || state.opening;
    for (const c of [ui.rank, ui.targets, ui.data]) c.el.classList.toggle('is-disabled', busy);
    ui.rank.input.disabled = busy;
    ui.targets.el.querySelectorAll('button').forEach((b) => { b.disabled = busy; });
    ui.data.el.querySelectorAll('button').forEach((b) => { b.disabled = busy; });
    host.dataset.phase = state.phase;
    paintStatus();
    paintParams();
    paintProbes();
    paintSamples();
    paintMerge();
    paintRuns();
  }

  mount();
  const stopLang = onLangChange(() => mount());
  return {
    state,
    start, doMerge, doReset,
    set(settings) {
      Object.assign(state.settings, settings);
      ui.rank.set(state.settings.rank, { silent: true });
      ui.targets.set(state.settings.targets, { silent: true });
      ui.data.set(state.settings.data, { silent: true });
      paintParams();
    },
    waitFor(phase, ms = 120000) {
      return new Promise((resolve, reject) => {
        const t0 = performance.now();
        const poll = () => {
          if (state.phase === phase) resolve(state);
          else if (state.phase === 'error') reject(new Error(state.message));
          else if (performance.now() - t0 > ms) reject(new Error(`timed out waiting for ${phase} (now ${state.phase})`));
          else setTimeout(poll, 25);
        };
        poll();
      });
    },
    stop() { off(); stopLang(); plot?.destroy(); },
  };
}
