// Widget 2 (data-widget="ch12-overfit"): one tiny model trained on very few sentences, with the loss on those
// sentences and on sentences it never sees. The run happens in a module worker (a main-thread fallback runs a few
// steps per timer tick), and nothing trains until the button is pressed. What the widget says about a finished run
// is computed from that run (overfit-core.js: analyze and verdict); the prose around it says only what our own
// test runs showed.

import { h, fmtInt } from '../../ui/util.js';
import { segmented, button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { LinePlot } from '../../ui/plot.js';
import S from '../../i18n/ch12.js';
import { SETUP, CHOICES, buildText, runSteps, analyze, verdict, modelInfo } from './overfit-core.js';

const tr = (k, v) => t(S, k, v);
const f2 = (v) => v.toFixed(2);
const int = fmtInt;

/** Characters of text and passes for K training sentences, without running anything. */
export function describe(K) {
  const d = buildText(K);
  const charsPerStep = SETUP.batch * SETUP.contextLength;
  return {
    sentences: K, heldOut: d.held.length, trainChars: d.trainChars, heldChars: d.heldChars, charsPerStep,
    passes: (SETUP.steps * charsPerStep) / d.trainChars,
  };
}

/** Start one run, in a worker when possible. Returns { stop() }. `on` has info, point, step, done, error, mode. */
function startJob(run, on) {
  let stopped = false;
  let worker = null;
  let timer = 0;

  const onMainThread = () => {
    on.mode('main');
    let gen;
    try { gen = runSteps(run); } catch (err) { on.error(err); return; }
    const t0 = performance.now();
    const tick = () => {
      if (stopped) return;
      try {
        const until = performance.now() + 30;
        for (;;) {
          const { value: ev, done } = gen.next();
          if (done) return;
          if (ev.type === 'done') { on.done({ sample: ev.sample, ms: performance.now() - t0 }); return; }
          on[ev.type]?.(ev);
          if (performance.now() > until) break;
        }
        timer = setTimeout(tick, 0);
      } catch (err) { on.error(err); }
    };
    timer = setTimeout(tick, 0);
  };

  try {
    worker = new Worker(new URL('./overfit-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      if (stopped) return;
      const m = e.data;
      if (m.type === 'done') { on.done({ sample: m.sample, ms: m.ms }); worker.terminate(); worker = null; }
      else if (m.type === 'error') on.error(new Error(m.message));
      else on[m.type]?.(m);
    };
    worker.onerror = (e) => {
      e.preventDefault?.();
      worker?.terminate();
      worker = null;
      if (!stopped) onMainThread(); // module workers are not available: run on the main thread instead
    };
    worker.postMessage({ type: 'start', run });
    on.mode('worker');
  } catch {
    worker = null;
    onMainThread();
  }
  return { stop() { stopped = true; clearTimeout(timer); worker?.terminate(); worker = null; } };
}

export function mountOverfit(host) {
  const state = {
    settings: { sentences: CHOICES.sentences[0], seed: 1 },
    running: false,
    points: [], // measurements of the current or last run: { step, train, val }
    step: 0,
    info: null, // the worker's report of the run: parameters, vocabulary
    sample: null, // { text, classes } of the last finished run
    last: null, // analysis of the last finished run
    results: new Map(), // `${sentences}-${seed}` -> { sentences, seed, a: analysis, ms } of every finished run
    mode: null,
    error: null,
    runId: 0,
    job: null,
    line: { key: 'ch12-of-hint', vars: null }, // the status line (progress, "finished in 3.2 s", stopped, error): a key, so a language change rebuilds it
  };
  let plot = null;
  let ui = {};
  const waiters = new Set();
  const notify = () => { for (const w of [...waiters]) w(); };

  /** Sets the visible status line; `announce` also says it in the live region (start, end and problems only, not every step). */
  function say(key, vars = null, announce = false) {
    state.line = { key, vars };
    if (ui.progress) ui.progress.textContent = tr(key, vars);
    if (announce && ui.live) ui.live.textContent = tr(key, vars);
  }

  function stop() {
    state.job?.stop();
    state.job = null;
    state.running = false;
  }

  function resetView(message) {
    stop();
    state.points = []; state.step = 0; state.info = null; state.sample = null; state.last = null; state.error = null;
    state.runId++;
    plot?.clear();
    say(message ?? 'ch12-of-hint');
    paintSetup(); paintResult(); syncButtons();
  }

  function syncButtons() {
    // the Run and Stop buttons take turns: the keyboard goes with the one that is hidden
    const [hide, show] = state.running ? [ui.run, ui.stop] : [ui.stop, ui.run];
    const had = document.activeElement === hide;
    hide.hidden = true;
    show.hidden = false;
    if (had) show.focus({ preventScroll: true });
    ui.run.querySelector('span').textContent = tr(state.last ? 'ch12-of-again' : 'ch12-of-run');
  }

  function start() {
    stop();
    plot.clear();
    state.points = []; state.step = 0; state.sample = null; state.last = null; state.error = null; state.info = null;
    const id = ++state.runId;
    const settings = { ...state.settings };
    state.running = true;
    say('ch12-of-progress', { step: 0, steps: SETUP.steps });
    if (ui.live) ui.live.textContent = tr('ch12-of-started');
    paintResult();
    state.job = startJob(settings, {
      mode: (m) => { state.mode = m; },
      info: (ev) => { if (id === state.runId) { state.info = ev.info; paintSetup(); } },
      step: (ev) => { if (id === state.runId) { state.step = ev.step; say('ch12-of-progress', { step: ev.step, steps: SETUP.steps }); } },
      point: (ev) => {
        if (id !== state.runId) return;
        state.points.push({ step: ev.step, train: ev.train, val: ev.val });
        plot.push('train', ev.step, ev.train);
        plot.push('val', ev.step, ev.val);
        state.step = Math.max(state.step, ev.step);
        say('ch12-of-progress', { step: ev.step, steps: SETUP.steps });
      },
      done: ({ sample, ms }) => {
        if (id !== state.runId) return;
        state.running = false;
        state.job = null;
        state.sample = sample;
        state.last = analyze(state.points);
        state.results.set(`${settings.sentences}-${settings.seed}`, { sentences: settings.sentences, seed: settings.seed, a: state.last, ms });
        say('ch12-of-finished', { s: (ms / 1000).toFixed(1) }, true);
        paintResult(); syncButtons(); notify();
      },
      error: (err) => {
        if (id !== state.runId) return;
        console.error('ch12: the overfitting run failed', err);
        state.error = String(err.message || err);
        say('ch12-of-error', null, true);
        stop(); syncButtons(); notify();
      },
    });
    syncButtons();
  }

  function paintSetup() {
    const d = describe(state.settings.sentences);
    ui.setup.textContent = tr('ch12-of-setup', {
      k: d.sentences, chars: int(d.trainChars), v: d.heldOut, vchars: int(d.heldChars),
      steps: SETUP.steps, batch: SETUP.batch, ctx: SETUP.contextLength, cps: int(d.charsPerStep), passes: int(d.passes),
    }) + ' ' + tr('ch12-of-setup-model', { params: int(modelInfo().params), d: SETUP.dModel, layers: SETUP.nLayers });
  }

  function verdictText(a) {
    const kind = verdict(a);
    const vars = { step: a.minStep, min: f2(a.minVal), last: f2(a.lastVal), rise: f2(a.rise), first: f2(a.firstTrain), train: f2(a.finalTrain), val: f2(a.finalVal), gap: f2(a.gap) };
    return tr(`ch12-of-v-${kind}`, vars);
  }

  function paintResult() {
    const nodes = [];
    if (state.last) {
      nodes.push(h('p', { class: 'ch12-verdict', text: verdictText(state.last) }));
      if (state.sample) {
        const c = state.sample.classes;
        nodes.push(h('h4', { class: 'ch12-subtitle', text: tr('ch12-of-sample-title') }));
        nodes.push(h('p', { class: 'ch12-sample-text ch12-sample-box', text: state.sample.text }));
        nodes.push(h('p', { class: 'ch12-verdict', text: tr('ch12-of-sample-count', { total: c.total, train: c.fromTrain, held: c.fromHeld, other: c.other }) }));
      }
    }
    if (state.results.size) {
      const rows = [...state.results.values()].sort((x, y) => x.sentences - y.sentences || x.seed - y.seed);
      nodes.push(h('div', { class: 'scroll-x' }, h('table', { class: 'data-table ch12-of-table' },
        h('caption', { class: 'ch12-of-table-cap', text: tr('ch12-of-table-cap') }),
        h('thead', {}, h('tr', {},
          h('th', { scope: 'col', text: tr('ch12-of-col-run') }),
          h('th', { scope: 'col', text: tr('ch12-of-col-min') }),
          h('th', { scope: 'col', text: tr('ch12-of-col-val') }),
          h('th', { scope: 'col', text: tr('ch12-of-col-train') }))),
        h('tbody', {}, rows.map((r) => h('tr', {},
          h('th', { scope: 'row', text: tr('ch12-of-row', { k: r.sentences, seed: r.seed }) }),
          h('td', { text: tr('ch12-of-min-cell', { v: f2(r.a.minVal), step: r.a.minStep }) }),
          h('td', { text: f2(r.a.finalVal) }),
          h('td', { text: f2(r.a.finalTrain) })))))));
    }
    ui.result.replaceChildren(...nodes);
  }

  function render() {
    plot?.destroy();
    const seg = (key, label, options, fmt) => segmented({
      label,
      options: options.map((v) => ({ value: v, label: fmt(v) })),
      value: state.settings[key],
      onChange: (v) => { state.settings[key] = v; resetView('ch12-of-changed'); },
    }).el;
    const plotHost = h('div', { class: 'ch12-plot-host' });
    ui = {
      progress: h('p', { class: 'ch12-progress' }), // updated every measurement, so not a live region: `live` says start and end
      live: h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite' }),
      setup: h('p', { class: 'ch12-setup' }),
      result: h('div', { class: 'ch12-result' }),
      run: button({ label: tr('ch12-of-run'), variant: 'primary', icon: 'play', onClick: start }),
      stop: button({ label: tr('ch12-of-stop'), onClick: () => { stop(); say('ch12-of-stopped', null, true); syncButtons(); } }),
    };
    ui.stop.hidden = true;
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch12-of-title') }),
      h('div', { class: 'ch12-of-controls' },
        seg('sentences', tr('ch12-of-sentences'), CHOICES.sentences, String),
        seg('seed', tr('ch12-of-seed'), CHOICES.seeds, String)),
      ui.setup,
      h('div', { class: 'widget-row ch12-actions' }, ui.run, ui.stop, ui.progress, ui.live),
      plotHost,
      ui.result,
      h('p', { class: 'widget-caption', text: tr('ch12-of-caption', { temp: SETUP.sampleTemperature }) }));
    plot = new LinePlot(plotHost, {
      series: [{ id: 'train', label: tr('ch12-of-train') }, { id: 'val', label: tr('ch12-of-val') }],
      xLabel: tr('ch12-lv-x'), yLabel: tr('ch12-lv-y'), yMin: 0, yMax: 4, xMin: 0, xMax: SETUP.steps,
      ariaLabel: tr('ch12-of-plot-label'), format: (v) => v.toFixed(1), xFormat: (v) => String(Math.round(v)),
    });
    plot.setSeries('train', state.points.map((p) => p.step), state.points.map((p) => p.train));
    plot.setSeries('val', state.points.map((p) => p.step), state.points.map((p) => p.val));
    paintSetup(); paintResult();
    say(state.line.key, state.line.vars); // the line the reader last saw, in the new language
    syncButtons();
  }

  render();
  onLangChange(render);

  return {
    state,
    describe,
    start,
    set(settings) { Object.assign(state.settings, settings); resetView(); render(); },
    clear() { resetView(); state.results.clear(); paintResult(); },
    /** Resolves when the running run has finished (or failed). For tests and the page check. */
    finished(timeoutMs = 120000) {
      return new Promise((resolve, reject) => {
        const t0 = performance.now();
        const poll = () => {
          if (state.error) { reject(new Error(state.error)); return; }
          if (!state.running && state.last) { resolve({ points: state.points.slice(), analysis: state.last, sample: state.sample }); return; }
          if (performance.now() - t0 > timeoutMs) { reject(new Error('the overfitting run did not finish in time')); return; }
          setTimeout(poll, 50);
        };
        poll();
      });
    },
  };
}
