// Widget 1 (data-widget="ch12-train"): a small training run, live, in the playground's training worker. The loss
// on the training text and on the held-out text are drawn as they arrive, and a sample of the model's writing is
// shown every N steps. Nothing trains until a button is pressed. The worker does the training; this file only
// sends it messages (init, start, pause, settings, sample) and draws what it reports (ready, progress, samples,
// paused, error). All numbers about the run (tokens, steps, passes) come from the worker's "ready" message.

import { h, formatNumber, fmtInt } from '../../ui/util.js';
import { segmented, button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { LinePlot } from '../../ui/plot.js';
import S from '../../i18n/ch12.js';
import { openTrainer } from './train-link.js';

const tr = (k, v) => t(S, k, v);

/** The run: the "small" playground size with a schedule that ends after `totalSteps`. */
export const LIVE = Object.freeze({
  source: 'sentences',
  arch: 'modern',
  seed: 1,
  custom: Object.freeze({ dModel: 32, nLayers: 2, nHeads: 4, contextLength: 64, batch: 16, lr: 5e-3, minLr: 5e-4, warmupSteps: 50, totalSteps: 500 }),
  evalEvery: 25, // steps between two validation measurements
  sampleLength: 120,
  sampleChoices: [50, 100, 250],
  sampleEvery: 100,
  temperature: 0.8,
});

const int = fmtInt;
const f2 = (v) => v.toFixed(2);
const f1 = (v) => v.toFixed(1);

/** The arithmetic of a run, from the worker's "ready" message. Used by the widget and by the prose. */
export function arithmetic(ready) {
  const batch = LIVE.custom.batch, ctx = ready.contextLength, steps = ready.totalSteps;
  const tokensPerStep = batch * ctx;
  return {
    batch, ctx, steps, tokensPerStep,
    trainTokens: ready.trainTokens, valTokens: ready.valTokens,
    stepsPerPass: ready.trainTokens / tokensPerStep,
    totalTokens: steps * tokensPerStep,
    passes: (steps * tokensPerStep) / ready.trainTokens,
    params: ready.params, vocab: ready.vocabSize, dModel: ready.dModel, nLayers: ready.nLayers, nHeads: ready.nHeads,
    lr: LIVE.custom.lr, minLr: LIVE.custom.minLr, warmup: LIVE.custom.warmupSteps,
  };
}

export function mountLive(host) {
  const state = {
    phase: 'loading', // loading | idle | running | paused | done | error
    ready: null, arith: null,
    step: 0, total: LIVE.custom.totalSteps,
    loss: null, val: null, sps: null, lr: null,
    samples: [], // newest first: { step, text }
    sampleEvery: LIVE.sampleEvery,
    mode: null, // 'worker' or 'main'
    error: null,
    trainPoints: [], valPoints: [], // [step, loss] pairs, kept to redraw after a language change
    started: 0, // performance.now() of the first start
    runMs: 0,
  };
  let link = null;
  let plot = null;
  let ui = {};
  const waiters = new Set();

  const notify = () => { for (const w of [...waiters]) w(); };

  // ----- messages from the worker -----
  function onMessage(msg) {
    switch (msg.type) {
      case 'progress': {
        state.step = msg.step;
        if (msg.stepsPerSec != null) state.sps = msg.stepsPerSec;
        if (msg.lr != null) state.lr = msg.lr;
        if (msg.loss != null) { state.loss = msg.loss; state.trainPoints.push([msg.step, msg.loss]); plot?.push('train', msg.step, msg.loss); }
        if (msg.valLoss != null) {
          state.val = msg.valLoss;
          const lastV = state.valPoints[state.valPoints.length - 1];
          if (!lastV || lastV[0] !== msg.step) { state.valPoints.push([msg.step, msg.valLoss]); plot?.push('val', msg.step, msg.valLoss); }
        }
        paintStats();
        break;
      }
      case 'samples':
        // the three latest samples, newest first, and the one from before training at the end
        state.samples = [{ step: msg.step, text: msg.prompt + msg.text }, ...state.samples.filter((s) => s.step > 0)].slice(0, 3)
          .concat(state.samples.filter((s) => s.step === 0));
        paintSamples();
        break;
      case 'paused':
        if (msg.reason === 'done' || msg.step >= state.total) state.phase = 'done';
        else if (msg.reason === 'error' && state.error && state.error !== 'diverged') state.phase = 'error'; // the error message came first and ended the run
        else state.phase = 'paused';
        if (state.started) state.runMs += performance.now() - state.started;
        state.started = 0;
        paintAll();
        break;
      case 'error':
        if (msg.code === 'terminated') break;
        console.error('ch12: the training worker reported', msg);
        state.error = msg.code || 'internal';
        // 'diverged' leaves the run paused (it can be reset); every other error ends it, so the page does not say "running" for ever
        state.phase = msg.code === 'diverged' ? 'paused' : 'error';
        if (state.started) state.runMs += performance.now() - state.started;
        state.started = 0;
        paintAll();
        break;
      default:
        break;
    }
    notify();
  }

  // ----- actions -----
  async function init() {
    state.phase = 'loading';
    state.error = null;
    paintAll();
    try {
      if (!link) {
        link = await openTrainer({ onMessage });
        state.mode = link.mode;
      }
      const ready = await link.request({ type: 'init', source: LIVE.source, arch: LIVE.arch, custom: { ...LIVE.custom }, seed: LIVE.seed });
      state.ready = ready;
      state.arith = arithmetic(ready);
      state.step = 0; state.total = ready.totalSteps;
      state.loss = null; state.val = null; state.sps = null; state.lr = null; state.runMs = 0; state.started = 0;
      state.trainPoints = []; state.valPoints = []; state.samples = [];
      plot?.clear();
      setRef();
      link.send({ type: 'settings', evalEvery: LIVE.evalEvery, sampleEvery: state.sampleEvery, sampleLength: LIVE.sampleLength, temperature: LIVE.temperature });
      // what the untrained model writes: random letters
      const s0 = await link.request({ type: 'sample', prompt: ready.prompt, n: LIVE.sampleLength, temperature: LIVE.temperature });
      state.samples = [{ step: 0, text: s0.prompt + s0.text }];
      state.phase = 'idle';
    } catch (err) {
      if (err && err.code === 'terminated') return;
      console.error('ch12: could not start the live training', err);
      state.phase = 'error';
      state.error = (err && err.code) || 'start';
    }
    paintAll();
    notify();
  }

  function start() {
    if (!link || state.phase === 'loading' || state.phase === 'running' || state.phase === 'done' || state.phase === 'error') return;
    state.phase = 'running';
    state.error = null;
    state.started = performance.now();
    link.send({ type: 'start' });
    paintAll();
  }

  function pause() {
    if (!link || state.phase !== 'running') return;
    link.send({ type: 'pause' }); // the worker answers with "paused"
  }

  async function reset() {
    if (!link) return;
    if (state.phase === 'running') link.send({ type: 'pause' });
    await init();
  }

  // ----- drawing -----
  /** The gray line: the loss of a model that guesses every character equally likely, ln(vocabulary size). */
  function setRef() {
    if (!plot || !state.ready) return;
    const v = Math.log(state.ready.vocabSize);
    plot.setSeries('ref', [0, LIVE.custom.totalSteps], [v, v]);
  }

  function paintStats() {
    if (!ui.stats) return;
    const a = state.arith;
    const tokens = a ? state.step * a.tokensPerStep : 0;
    const passes = a ? tokens / a.trainTokens : 0;
    ui.progress.style.setProperty('--pct', `${Math.min(100, (state.step / state.total) * 100)}%`);
    ui.progress.setAttribute('aria-valuenow', String(state.step));
    ui.progress.setAttribute('aria-valuemax', String(state.total));
    ui.progress.setAttribute('aria-valuetext', tr('ch12-lv-progress', { step: state.step, total: state.total }));
    const cells = [
      ['ch12-lv-st-step', tr('ch12-lv-progress', { step: int(state.step), total: int(state.total) })],
      ['ch12-lv-st-tokens', a ? tr('ch12-lv-tokens', { n: int(tokens), p: f2(passes) }) : '–'],
      ['ch12-lv-st-train', state.loss == null ? '–' : f2(state.loss)],
      ['ch12-lv-st-val', state.val == null ? '–' : f2(state.val)],
      ['ch12-lv-st-speed', state.sps == null ? '–' : tr('ch12-lv-sps', { v: f1(state.sps) })],
    ];
    ui.stats.replaceChildren(...cells.map(([k, v]) => h('div', { class: 'ch12-stat' }, h('dt', { text: tr(k) }), h('dd', { text: v }))));
  }

  function paintSamples() {
    if (!ui.samples) return;
    ui.samples.replaceChildren(...state.samples.map((s) => h('li', { class: 'ch12-sample' },
      h('span', { class: 'ch12-sample-step', text: s.step === 0 ? tr('ch12-lv-sample-0') : tr('ch12-lv-sample-at', { step: int(s.step) }) }),
      h('span', { class: 'ch12-sample-text', text: s.text }))));
  }

  function statusText() {
    switch (state.phase) {
      case 'loading': return tr('ch12-lv-loading');
      case 'idle': return tr('ch12-lv-hint');
      case 'running': return tr('ch12-lv-running');
      case 'paused': return state.error === 'diverged' ? tr('ch12-lv-diverged') : tr('ch12-lv-paused');
      case 'done': return tr('ch12-lv-done', { s: f1(state.runMs / 1000), train: state.loss == null ? '–' : f2(state.loss), val: state.val == null ? '–' : f2(state.val) });
      case 'error': return tr('ch12-lv-error');
      default: return '';
    }
  }

  function paintButtons() {
    if (!ui.go) return;
    const label = state.phase === 'running' ? tr('ch12-lv-pause') : (state.step > 0 && state.phase === 'paused' ? tr('ch12-lv-continue') : tr('ch12-lv-start'));
    ui.go.querySelector('span').textContent = label;
    ui.go.disabled = state.phase === 'loading' || state.phase === 'done' || state.phase === 'error';
    ui.reset.disabled = state.phase === 'loading';
  }

  function paintAll() {
    if (!ui.status) return;
    ui.status.textContent = statusText();
    ui.status.classList.toggle('ch12-bad', state.phase === 'error' || state.error === 'diverged');
    paintButtons();
    paintStats();
    paintSamples();
    paintSetup();
  }

  function paintSetup() {
    if (!ui.setup) return;
    const a = state.arith;
    ui.setup.textContent = a ? tr('ch12-lv-setup', {
      batch: a.batch, ctx: a.ctx, tps: int(a.tokensPerStep), chars: int(a.trainTokens), spp: f1(a.stepsPerPass),
      steps: int(a.steps), total: int(a.totalTokens), passes: f2(a.passes), params: int(a.params), vocab: a.vocab,
    }) : '';
  }

  function render() {
    plot?.destroy();
    const plotHost = h('div', { class: 'ch12-plot-host' });
    ui = {
      status: h('p', { class: 'ch12-status', 'aria-live': 'polite' }),
      setup: h('p', { class: 'ch12-setup' }),
      go: button({ label: tr('ch12-lv-start'), variant: 'primary', icon: 'play', onClick: () => (state.phase === 'running' ? pause() : start()) }),
      reset: button({ label: tr('ch12-lv-reset'), onClick: () => reset() }),
      progress: h('div', { class: 'ch12-bar', role: 'progressbar', 'aria-label': tr('ch12-lv-bar'), 'aria-valuemin': '0' }, h('span', { class: 'ch12-bar-fill' })),
      stats: h('dl', { class: 'ch12-stats' }),
      samples: h('ol', { class: 'ch12-samples' }),
    };
    const every = segmented({
      label: tr('ch12-lv-every'),
      options: LIVE.sampleChoices.map((v) => ({ value: v, label: String(v) })),
      value: state.sampleEvery,
      onChange: (v) => { state.sampleEvery = v; link?.send({ type: 'settings', sampleEvery: v }); },
    }).el;
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch12-lv-title') }),
      ui.setup,
      h('div', { class: 'widget-row ch12-actions' }, ui.go, ui.reset, every),
      ui.progress,
      ui.status,
      plotHost,
      ui.stats,
      h('h4', { class: 'ch12-subtitle', text: tr('ch12-lv-samples') }),
      ui.samples,
      h('p', { class: 'widget-caption', text: tr('ch12-lv-caption', { every: LIVE.evalEvery, temp: LIVE.temperature }) }));
    plot = new LinePlot(plotHost, {
      series: [
        { id: 'train', label: tr('ch12-lv-train') },
        { id: 'val', label: tr('ch12-lv-val') },
        { id: 'ref', label: tr('ch12-lv-ref'), color: 'var(--ink-2)' },
      ],
      xLabel: tr('ch12-lv-x'), yLabel: tr('ch12-lv-y'), yMin: 0, yMax: 4, xMin: 0, xMax: LIVE.custom.totalSteps,
      ariaLabel: tr('ch12-lv-plot-label'), format: (v) => v.toFixed(1), xFormat: (v) => String(Math.round(v)),
    });
    plot.setSeries('train', state.trainPoints.map((p) => p[0]), state.trainPoints.map((p) => p[1]));
    plot.setSeries('val', state.valPoints.map((p) => p[0]), state.valPoints.map((p) => p[1]));
    setRef();
    paintAll();
  }

  render();
  onLangChange(() => { render(); });
  const onHidden = () => { if (document.hidden && state.phase === 'running') pause(); }; // phones stop background pages anyway
  document.addEventListener('visibilitychange', onHidden);
  const initial = init();

  return {
    state, initial,
    start, pause, reset,
    /** Resolves when `cond(state)` holds. For tests and the page check. */
    until(cond, timeoutMs = 120000) {
      return new Promise((resolve, reject) => {
        const t0 = performance.now();
        const poll = () => {
          if (state.phase === 'error') { waiters.delete(poll); clearInterval(timer); reject(new Error(`the live training failed (${state.error})`)); return; }
          if (cond(state)) { waiters.delete(poll); clearInterval(timer); resolve(state); return; }
          if (performance.now() - t0 > timeoutMs) { waiters.delete(poll); clearInterval(timer); reject(new Error('the live training did not get there in time')); }
        };
        waiters.add(poll);
        const timer = setInterval(() => { poll(); if (!waiters.has(poll)) clearInterval(timer); }, 100);
        poll();
      });
    },
    setSampleEvery(v) { state.sampleEvery = v; link?.send({ type: 'settings', sampleEvery: v }); },
    stop() { document.removeEventListener('visibilitychange', onHidden); link?.terminate(); },
  };
}
