// Widget 2: why a non-linearity. Part A: two matrices multiply into one (numbers from a seeded example), and a
// ReLU between them breaks that. Part B: the same two-layer network fits a curve, trained live with the engine,
// once with nothing between its layers and once with an activation.

import { slider, segmented, button } from '../../ui/controls.js';
import { path, circle } from '../../ui/svg.js';
import { h, onResize, clamp, prefersReducedMotion } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch06.js';
import { exampleMatrices, matrixRows, exampleRun, EXAMPLE_X0, Fit, FIT, fitData } from './fit.js';
import { frame, pathD } from './svgplot.js';
import { fx, lineText } from './strip.js';
import { keepFocus, liveRegion } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);
const SLICE = 5; // training steps per animation frame

/** A small matrix as an HTML table: rows is an array of arrays (a vector is one row). */
function mat(rows, { label, digits = 2, hit = [] } = {}) {
  return h('div', { class: 'ch06-eq-block' },
    label ? h('div', { class: 'ch06-eq-label', text: label }) : null,
    h('table', { class: 'ch06-mat' }, h('tbody', {}, rows.map((r, i) => h('tr', {}, r.map((v, j) => h('td', { class: hit.some(([a, b]) => a === i && b === j) ? 'is-hit' : null, text: fx(v, digits) })))))));
}
const op = (sym) => h('div', { class: 'ch06-eq-op', 'aria-hidden': 'true', text: sym });

export function mountCollapse(host) {
  const m = exampleMatrices();
  const W1 = matrixRows(m.W1), W2 = matrixRows(m.W2), W = matrixRows(m.W);
  const state = { x: [...EXAMPLE_X0], kind: 'relu', running: false };
  let fits = null; // { none, act }
  let raf = 0;
  const stops = [];
  let handles = {};
  let lastPhase = null;
  const live = liveRegion({ delay: 300 });

  function build() {
    cancelAnimationFrame(raf);
    stops.splice(0).forEach((s) => s());
    state.running = false;

    // ----- Part A: numbers -----
    const sx1 = slider({ label: tr('ch06-col-x1'), min: -2, max: 2, step: 0.1, value: state.x[0], format: (v) => fx(v, 1), onInput: (v) => { state.x[0] = v; drawA(); } });
    const sx2 = slider({ label: tr('ch06-col-x2'), min: -2, max: 2, step: 0.1, value: state.x[1], format: (v) => fx(v, 1), onInput: (v) => { state.x[1] = v; drawA(); } });
    const eqHost = h('div', { class: 'ch06-eqs' });
    const verdict = h('p', { class: 'ch06-verdict' });

    function drawA() {
      const r = exampleRun(m, state.x);
      const x = [state.x];
      const neg = r.hidden.map((v, i) => (v < 0 ? [0, i] : null)).filter(Boolean);
      // each operator travels with the block after it, so a wrapped line never leaves an operator alone at its end
      const line = (...items) => h('div', { class: 'ch06-eq' }, items.map(([sym, block]) => h('div', { class: 'ch06-eq-unit' }, sym ? op(sym) : null, block)));
      eqHost.replaceChildren(
        h('h4', { class: 'ch06-sub', text: tr('ch06-col-two-title') }),
        line(
          [null, mat(x, { label: tr('ch06-col-lab-x'), digits: 1 })],
          ['×', mat(W1, { label: tr('ch06-col-lab-w1') })],
          ['=', mat([r.hidden], { label: tr('ch06-col-lab-h') })],
          ['×', mat(W2, { label: tr('ch06-col-lab-w2') })],
          ['=', mat([r.twoStep], { label: tr('ch06-col-lab-y') })]),
        h('h4', { class: 'ch06-sub', text: tr('ch06-col-one-title') }),
        line(
          [null, mat(x, { label: tr('ch06-col-lab-x'), digits: 1 })],
          ['×', mat(W, { label: tr('ch06-col-lab-w') })],
          ['=', mat([r.oneStep], { label: tr('ch06-col-lab-y1') })]),
        h('h4', { class: 'ch06-sub', text: tr('ch06-col-relu-title') }),
        line(
          [null, mat([r.hidden], { label: tr('ch06-col-lab-h'), hit: neg })],
          ['→', mat([r.activated], { label: tr('ch06-col-lab-relu'), hit: neg })],
          ['×', mat(W2, { label: tr('ch06-col-lab-w2') })],
          ['=', mat([r.withRelu], { label: tr('ch06-col-lab-y2') })]));
      const same = r.gap < 1e-5;
      const differs = r.reluGap > 1e-3;
      verdict.textContent = tr('ch06-col-verdict', { same: tr(same ? 'ch06-yes' : 'ch06-no'), reluSame: tr(differs ? 'ch06-col-relu-differs' : 'ch06-col-relu-same') });
      handles.example = r;
    }

    // ----- Part B: fitting a curve -----
    const kindSeg = segmented({
      label: tr('ch06-fit-kind'),
      options: ['relu', 'gelu', 'silu'].map((k) => ({ value: k, label: tr(`ch06-act-name-${k}`) })),
      value: state.kind,
      onChange: (k) => { state.kind = k; resetFits(); },
    });
    const trainBtn = button({ label: tr('ch06-fit-train'), variant: 'primary', icon: 'play', onClick: () => { if (trainBtn.getAttribute('aria-disabled') === 'true') return; train(); } });
    const resetBtn = button({ label: tr('ch06-fit-reset'), onClick: () => resetFits() });
    const status = h('p', { class: 'ch06-status' }); // not a live region: a tick of the training would be announced every frame
    const panelNone = panel('none');
    const panelAct = panel('act');
    const panels = h('div', { class: 'ch06-fit-grid' }, panelNone.root, panelAct.root);

    function panel(which) {
      const title = h('h4', { class: 'ch06-sub' });
      const stage = h('div', { class: 'ch06-fit-stage' });
      const numbers = h('p', { class: 'ch06-fit-numbers' });
      const note = h('p', { class: 'ch06-fit-note widget-caption' });
      return { which, title, stage, numbers, note, root: h('div', { class: 'ch06-fit-panel' }, title, stage, numbers, note) };
    }

    function drawPanel(p, fit) {
      const W = Math.max(220, Math.round(p.stage.clientWidth || 300));
      const H = Math.round(clamp(W * 0.68, 190, 280));
      const fr = frame({
        width: W, height: H, xRange: [FIT.xMin, FIT.xMax], yRange: [-1.6, 1.6], xTicks: [-2, -1, 0, 1, 2], yTicks: [-1, 0, 1],
        xLabel: 'x', yLabel: 'y', label: tr('ch06-fit-plot-label', { name: p.which === 'none' ? tr('ch06-fit-none') : tr(`ch06-act-name-${state.kind}`) }),
      });
      const { xs, ys } = fitData();
      for (let i = 0; i < xs.length; i++) fr.layer.append(circle(fr.X(xs[i]), fr.Y(ys[i]), 3, { fill: 'none', stroke: 'var(--ink-2)', 'stroke-width': 1.5, class: 'ch06-target' }));
      const grid = Float64Array.from({ length: 121 }, (_, i) => FIT.xMin + ((FIT.xMax - FIT.xMin) * i) / 120);
      const pred = fit.predict(grid);
      fr.layer.append(path(pathD(grid, pred, fr.X, fr.Y), { fill: 'none', stroke: p.which === 'none' ? 'var(--series-8)' : 'var(--series-1)', 'stroke-width': 3, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', class: 'ch06-model' }));
      p.stage.replaceChildren(fr.root);
    }

    function paint() {
      const a = fits.none, b = fits.act;
      panelNone.title.textContent = tr('ch06-fit-none-title');
      panelAct.title.textContent = tr('ch06-fit-act-title', { name: tr(`ch06-act-name-${state.kind}`) });
      drawPanel(panelNone, a);
      drawPanel(panelAct, b);
      panelNone.numbers.textContent = tr('ch06-fit-numbers', { step: a.steps, steps: FIT.steps, err: a.loss.toFixed(3) });
      panelAct.numbers.textContent = tr('ch06-fit-numbers', { step: b.steps, steps: FIT.steps, err: b.loss.toFixed(3) });
      const c = a.collapsed();
      panelNone.note.textContent = tr('ch06-fit-none-note', { line: lineText(c.slope, c.shift), hidden: FIT.hidden });
      panelAct.note.textContent = tr('ch06-fit-act-note', { hidden: FIT.hidden });
      const done = a.steps >= FIT.steps;
      trainBtn.setAttribute('aria-disabled', String(state.running || done));
      // announced once when training starts, pauses or ends, never per step
      const phase = state.running ? 'run' : done ? 'done' : a.steps ? 'pause' : 'ready';
      if (phase !== lastPhase) { lastPhase = phase; live.say(tr(`ch06-fit-live-${phase}`, { steps: FIT.steps }), { force: phase === 'done' }); }
      status.textContent = state.running ? tr('ch06-fit-running') : done ? tr('ch06-fit-done', { steps: FIT.steps }) : a.steps ? tr('ch06-fit-paused', { step: a.steps }) : tr('ch06-fit-ready', { points: fitData().xs.length, steps: FIT.steps });
    }

    function resetFits() {
      cancelAnimationFrame(raf);
      state.running = false;
      fits = { none: new Fit('none'), act: new Fit(state.kind) };
      paint();
    }

    function stepBoth(n) {
      for (let i = 0; i < n && fits.none.steps < FIT.steps; i++) { fits.none.step(); fits.act.step(); }
    }

    function train() {
      if (state.running) return;
      if (fits.none.steps >= FIT.steps) resetFits();
      if (prefersReducedMotion()) { stepBoth(FIT.steps); state.running = false; paint(); return; }
      state.running = true;
      const tick = () => {
        stepBoth(SLICE);
        if (fits.none.steps >= FIT.steps) state.running = false;
        paint();
        if (state.running) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    }

    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch06-col-title') }),
      h('p', { class: 'ch06-lead', text: tr('ch06-col-intro') }),
      h('div', { class: 'widget-controls ch06-xsliders' }, sx1.el, sx2.el),
      eqHost,
      verdict,
      h('p', { class: 'widget-caption', text: tr('ch06-col-cap') }),
      h('hr', { class: 'ch06-sep' }),
      h('h3', { class: 'widget-title', text: tr('ch06-fit-title') }),
      h('p', { class: 'ch06-lead', text: tr('ch06-fit-intro', { hidden: FIT.hidden, points: fitData().xs.length }) }),
      h('div', { class: 'widget-row ch06-controls' }, kindSeg.el, h('div', { class: 'widget-row' }, trainBtn, resetBtn)),
      status, live.el,
      panels,
      h('p', { class: 'widget-caption', text: tr('ch06-fit-cap', { steps: FIT.steps }) }));

    drawA();
    if (!fits || fits.act.kind !== state.kind) fits = { none: new Fit('none'), act: new Fit(state.kind) };
    paint();
    stops.push(onResize(panelNone.stage, () => { if (fits) paint(); }));
    handles = { ...handles, train, resetFits, kindSeg, get fits() { return fits; }, get state() { return state; } };
  }

  build();
  // A language switch rebuilds the widget but keeps the sliders, the chosen activation, the fits and a run that is going.
  onLangChange(() => {
    const wasRunning = state.running;
    live.quiet(400); // the rebuild and the resumed run are not the reader's doing
    keepFocus(host, build);
    if (wasRunning) handles.train();
  });
  return {
    get fits() { return fits; },
    get example() { return handles.example; },
    train: () => handles.train(),
    reset: () => handles.resetFits(),
    setKind: (k) => handles.kindSeg.set(k),
    state,
  };
}
