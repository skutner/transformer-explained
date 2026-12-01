// Widget 3 (data-widget="ch07-pre-post"): two tiny models, same seed and same text, one pre-norm and one post-norm,
// trained live in the page. Each runs in its own module worker (a main-thread fallback runs one step per timer tick),
// so the page stays responsive. A button starts the run; nothing trains on its own.
//
// What the widget claims is computed from the runs themselves (final losses, a "stuck" test against the loss of a
// model that only knows letter frequencies); the prose around it says only what the measured runs showed.

import { h } from '../../ui/util.js';
import { segmented, button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { LinePlot } from '../../ui/plot.js';
import S from '../../i18n/ch07.js';
import { SETUP, CHOICES, STUCK_MARGIN, CLOSE, trainingText, makeRun, tailMean } from './prepost-core.js';

const tr = (k, v) => t(S, k, v);
const f2 = (v) => v.toFixed(2);
const PLACEMENTS = ['pre', 'post'];

/** Start one training run, in a worker when possible. Returns { stop() }. */
function startJob(opts, { onLoss, onDone, onError, onMode = () => {} }) {
  let stopped = false;
  let worker = null;
  let timer = 0;

  const onMainThread = () => {
    onMode('main');
    let run;
    try { run = makeRun(opts); } catch (err) { onError(err); return; }
    const t0 = performance.now();
    let i = 0;
    const tick = () => {
      if (stopped) return;
      try {
        i += 1;
        onLoss(i, run.step());
        if (i < run.steps) timer = setTimeout(tick, 0);
        else onDone({ validation: run.validation(), ms: performance.now() - t0 });
      } catch (err) { onError(err); }
    };
    timer = setTimeout(tick, 0);
  };

  try {
    worker = new Worker(new URL('./prepost-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      if (stopped) return;
      const m = e.data;
      if (m.type === 'loss') onLoss(m.step, m.loss);
      else if (m.type === 'done') { onDone({ validation: m.validation, ms: m.ms }); worker.terminate(); }
      else if (m.type === 'error') onError(new Error(m.message));
    };
    worker.onerror = (e) => {
      // The worker could not start (for example module workers are not supported): run on the main thread instead.
      e.preventDefault?.();
      worker.terminate();
      worker = null;
      if (!stopped) onMainThread();
    };
    worker.postMessage({ type: 'start', run: opts });
    onMode('worker');
  } catch {
    worker = null;
    onMainThread();
  }
  return { stop() { stopped = true; clearTimeout(timer); worker?.terminate(); worker = null; } };
}

export function mountPrePost(host) {
  const info = trainingText();
  const state = {
    settings: { layers: 6, lr: 0.003, warmup: 1, seed: 1 },
    running: false,
    results: null, // { pre: {steps, losses, validation, ms}, post: {...} } of the last finished or running comparison
    jobs: [],
    runId: 0,
    mode: null, // 'worker' or 'main' (the thread the last run used)
    line: { key: 'ch07-pp-hint', vars: null }, // the status line (progress, "finished in 3.2 s", stopped, error): kept as a key, so a language change rebuilds it
  };
  let plot = null;
  let ui = {};

  const newResults = () => ({
    pre: { losses: [], validation: null, ms: null, error: null },
    post: { losses: [], validation: null, ms: null, error: null },
  });

  /** Sets the visible status line; `announce` also says it in the live region (start, end and problems only, not every step). */
  function say(key, vars = null, announce = false) {
    state.line = { key, vars };
    if (ui.progress) ui.progress.textContent = tr(key, vars);
    if (announce && ui.live) ui.live.textContent = tr(key, vars);
  }

  /** Hides the Run or Stop button that is no longer in use; keyboard focus moves to its partner so it is not lost. */
  function swap(hide, show) {
    const had = document.activeElement === hide;
    hide.hidden = true;
    show.hidden = false;
    if (had) show.focus({ preventScroll: true });
  }

  function stop() {
    state.jobs.forEach((j) => j.stop());
    state.jobs = [];
    state.running = false;
  }

  function clearResults(message) {
    stop();
    state.results = null;
    plot.clear('pre');
    plot.clear('post');
    ui.summary.replaceChildren();
    say(message ?? 'ch07-pp-hint');
    syncButtons();
  }

  function syncButtons() {
    if (state.running) swap(ui.run, ui.stop); else swap(ui.stop, ui.run);
    ui.run.querySelector('span').textContent = tr(state.results ? 'ch07-pp-again' : 'ch07-pp-train');
  }

  function start() {
    stop();
    plot.clear('pre');
    plot.clear('post');
    ui.summary.replaceChildren();
    const id = ++state.runId;
    const res = state.results = newResults();
    state.running = true;
    const t0 = performance.now();
    let finished = 0;
    const settle = () => {
      finished += 1;
      if (finished < PLACEMENTS.length || id !== state.runId) return;
      state.running = false;
      state.jobs = [];
      say('ch07-pp-finished', { s: ((performance.now() - t0) / 1000).toFixed(1) }, true);
      summarize();
      syncButtons();
    };
    for (const placement of PLACEMENTS) {
      const job = startJob({ placement, ...state.settings }, {
        onLoss: (step, loss) => {
          if (id !== state.runId) return;
          res[placement].losses.push(loss);
          plot.push(placement, step, loss);
          const done = Math.min(res.pre.losses.length, res.post.losses.length);
          say('ch07-pp-progress', { step: done, steps: SETUP.steps });
        },
        onMode: (m) => { state.mode = m; },
        onDone: ({ validation, ms }) => { if (id !== state.runId) return; res[placement].validation = validation; res[placement].ms = ms; settle(); },
        onError: (err) => {
          if (id !== state.runId) return;
          console.error('ch07: training run failed', err);
          res[placement].error = String(err.message || err);
          say('ch07-pp-error', null, true);
          stop();
          syncButtons();
        },
      });
      state.jobs.push(job);
    }
    say('ch07-pp-progress', { step: 0, steps: SETUP.steps });
    if (ui.live) ui.live.textContent = tr('ch07-pp-started');
    syncButtons();
  }

  /** The sentences that interpret a finished comparison. Everything is computed from the two runs. */
  function verdict(res) {
    const val = { pre: res.pre.validation, post: res.post.validation };
    const stuck = (p) => val[p] >= info.unigramEntropy - STUCK_MARGIN;
    const name = (p) => tr(p === 'pre' ? 'ch07-pp-lname-pre' : 'ch07-pp-lname-post');
    const out = [];
    if (stuck('pre') && stuck('post')) out.push(tr('ch07-pp-both-stuck', { v: f2(info.unigramEntropy) }));
    else if (stuck('pre') || stuck('post')) {
      const s = stuck('pre') ? 'pre' : 'post', o = s === 'pre' ? 'post' : 'pre';
      out.push(tr('ch07-pp-one-stuck', { stuck: name(s), other: name(o), v: f2(info.unigramEntropy), a: f2(val[s]), b: f2(val[o]) }));
    } else {
      const d = Math.abs(val.pre - val.post);
      const better = val.pre < val.post ? 'pre' : 'post';
      out.push(tr(d < CLOSE ? 'ch07-pp-close' : 'ch07-pp-better', { better: name(better), d: f2(d) }));
    }
    return out;
  }

  function summarize() {
    const res = state.results;
    if (!res || res.pre.validation == null || res.post.validation == null) return;
    const row = (p) => h('tr', {},
      h('th', { scope: 'row', text: tr(p === 'pre' ? 'ch07-pp-name-pre' : 'ch07-pp-name-post') }),
      h('td', { text: f2(tailMean(res[p].losses)) }),
      h('td', { text: f2(res[p].validation) }));
    ui.summary.replaceChildren(
      h('div', { class: 'scroll-x' }, h('table', { class: 'data-table ch07-pp-table' },
        h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: '' }), h('th', { scope: 'col', text: tr('ch07-pp-col-train') }), h('th', { scope: 'col', text: tr('ch07-pp-col-val') }))),
        h('tbody', {}, row('pre'), row('post')))),
      ...verdict(res).map((s) => h('p', { class: 'ch07-verdict', text: s })));
  }

  function render() {
    const prev = plot;
    prev?.destroy();
    const seg = (key, label, options, fmt) => segmented({
      label,
      options: options.map((v) => ({ value: v, label: fmt(v) })),
      value: state.settings[key],
      onChange: (v) => { state.settings[key] = v; clearResults('ch07-pp-changed'); },
    }).el;
    const plotHost = h('div', { class: 'ch07-plot-host' });
    ui = {
      progress: h('p', { class: 'ch07-pp-progress' }), // updated every step, so not a live region: `live` says start and end
      live: h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite' }),
      summary: h('div', { class: 'ch07-pp-summary' }),
      run: button({ label: tr('ch07-pp-train'), variant: 'primary', icon: 'play', onClick: start }),
      stop: button({ label: tr('ch07-pp-stop'), onClick: () => { stop(); say('ch07-pp-stopped', null, true); syncButtons(); } }),
    };
    ui.stop.hidden = true;
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch07-pp-title') }),
      h('div', { class: 'ch07-pp-controls' },
        seg('layers', tr('ch07-pp-layers'), CHOICES.layers, String),
        seg('lr', tr('ch07-pp-lr'), CHOICES.lr, String),
        seg('warmup', tr('ch07-pp-warmup'), CHOICES.warmup, (v) => (v === 1 ? tr('ch07-pp-none') : tr('ch07-pp-steps', { n: v }))),
        seg('seed', tr('ch07-pp-seed'), CHOICES.seeds, String)),
      h('div', { class: 'widget-row ch07-pp-actions' }, ui.run, ui.stop, ui.progress, ui.live),
      plotHost,
      ui.summary,
      h('p', { class: 'widget-caption', text: tr('ch07-pp-caption', { steps: SETUP.steps, batch: SETUP.batch, ctx: SETUP.contextLength, d: SETUP.dModel }) }));
    plot = new LinePlot(plotHost, {
      series: [
        { id: 'pre', label: tr('ch07-pp-name-pre') },
        { id: 'post', label: tr('ch07-pp-name-post') },
        { id: 'unigram', label: tr('ch07-pp-ref'), color: 'var(--ink-2)' },
      ],
      xLabel: tr('ch07-pp-x'), yLabel: tr('ch07-pp-y'), yMin: 0, yMax: 3.6, xMin: 0, xMax: SETUP.steps,
      ariaLabel: tr('ch07-pp-plot-label'), format: (v) => v.toFixed(2), xFormat: (v) => String(Math.round(v)),
    });
    plot.setSeries('unigram', [0, SETUP.steps], [info.unigramEntropy, info.unigramEntropy]);
    // keep what was already computed when the language changes
    const res = state.results;
    if (res) {
      for (const p of PLACEMENTS) plot.setSeries(p, res[p].losses.map((_, i) => i + 1), res[p].losses);
      summarize();
    }
    say(state.line.key, state.line.vars); // the line the reader last saw, in the new language
    syncButtons();
  }

  render();
  onLangChange(render);
  return {
    state, info,
    start,
    /** Resolves when the running comparison has finished (or failed). For tests and the page check. */
    finished(timeoutMs = 120000) {
      return new Promise((resolve, reject) => {
        const t0 = performance.now();
        const poll = () => {
          const r = state.results;
          if (r && (r.pre.error || r.post.error)) { reject(new Error(r.pre.error || r.post.error)); return; }
          if (r && !state.running && r.pre.validation != null && r.post.validation != null) { resolve(r); return; }
          if (performance.now() - t0 > timeoutMs) { reject(new Error('the comparison did not finish in time')); return; }
          setTimeout(poll, 50);
        };
        poll();
      });
    },
    set(settings) { stop(); state.results = null; state.line = { key: 'ch07-pp-hint', vars: null }; Object.assign(state.settings, settings); render(); },
    clear() { clearResults(); },
  };
}
