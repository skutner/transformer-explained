// Widget 1: the activation explorer. The curves of ReLU, GELU and SiLU, and their slopes, computed with the engine.
// One dot per curve sits at a chosen x; drag the plot, use the slider or the arrow keys to move it.

import { slider, segmented } from '../../ui/controls.js';
import { el, path, circle, line, rect, g } from '../../ui/svg.js';
import { h, onResize, clamp } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch06.js';
import { ACTS, X_MIN, X_MAX, curves, pointAt } from './acts.js';
import { frame, pathD } from './svgplot.js';
import { fx } from './strip.js';
import { keepFocus, liveRegion } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);

/** Color, dash pattern and marker shape of each activation (color is never the only cue). */
const LOOK = {
  relu: { color: 'var(--series-2)', dash: null, shape: 'circle' },
  gelu: { color: 'var(--series-1)', dash: '8 5', shape: 'square' },
  silu: { color: 'var(--series-6)', dash: '2 4', shape: 'diamond' },
};

function marker(shape, cx, cy, r, attrs) {
  if (shape === 'circle') return circle(cx, cy, r, attrs);
  if (shape === 'square') return rect(cx - r, cy - r, 2 * r, 2 * r, attrs);
  return el('path', { d: `M${cx} ${cy - r * 1.3}L${cx + r * 1.3} ${cy}L${cx} ${cy + r * 1.3}L${cx - r * 1.3} ${cy}Z`, ...attrs });
}

export function mountActivations(host) {
  const state = { x: 1, view: 'value' };
  const data = curves(400);
  const RANGES = { value: [-1, 4], slope: [-0.25, 1.25] };
  let stopResize = null;
  let viewSeg, xs, stage, tableHost, note, plot = null, dragging = false, setXFn = null;
  const live = liveRegion(); // one persistent live element; a rebuilt table is not announced by itself

  function build() {
  stopResize?.();
  plot = null;
  viewSeg = segmented({
    label: tr('ch06-act-view'),
    options: [{ value: 'value', label: tr('ch06-act-view-value') }, { value: 'slope', label: tr('ch06-act-view-slope') }],
    value: state.view,
    onChange: (v) => { state.view = v; drawPlot(); drawTable(); live.say(tr('ch06-act-live-view', { view: tr(v === 'value' ? 'ch06-act-view-value' : 'ch06-act-view-slope') })); }, // the plot itself announces the x value (aria-valuetext)
  });
  xs = slider({
    label: tr('ch06-act-x'), min: X_MIN, max: X_MAX, step: 0.05, value: state.x,
    format: (v) => fx(v, 2),
    onInput: (v) => setX(v, true),
  });
  const legend = h('ul', { class: 'ch06-legend' }, ACTS.map((a) => h('li', {},
    el('svg', { class: 'ch06-key', viewBox: '0 0 34 12', 'aria-hidden': 'true', focusable: 'false' }),
    h('span', { text: tr(`ch06-act-name-${a.id}`) }))));
  legend.querySelectorAll('svg').forEach((s, i) => {
    const look = LOOK[ACTS[i].id];
    s.append(line(1, 6, 33, 6, { stroke: look.color, 'stroke-width': 3, 'stroke-dasharray': look.dash, 'stroke-linecap': 'round' }));
  });
  stage = h('div', { class: 'ch06-plot-stage' });
  tableHost = h('div', { class: 'scroll-x ch06-act-table' });
  note = h('p', { class: 'widget-caption' });

  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr('ch06-act-title') }),
    h('div', { class: 'widget-row ch06-controls' }, viewSeg.el, h('div', { class: 'ch06-grow' }, xs.el)),
    legend,
    stage,
    tableHost,
    live.el,
    note);

  function drawPlot() {
    const W = Math.max(240, Math.round(stage.clientWidth || 320));
    const H = Math.round(clamp(W * 0.62, 230, 360));
    const yr = RANGES[state.view];
    const fr = frame({
      width: W, height: H, xRange: [X_MIN, X_MAX], yRange: yr, xTicks: [-4, -3, -2, -1, 0, 1, 2, 3, 4],
      yTicks: state.view === 'value' ? [-1, 0, 1, 2, 3, 4] : [0, 0.5, 1],
      xLabel: tr('ch06-act-axis-x'), yLabel: tr(state.view === 'value' ? 'ch06-act-axis-value' : 'ch06-act-axis-slope'),
      label: tr('ch06-act-plot-label', { view: tr(state.view === 'value' ? 'ch06-act-view-value' : 'ch06-act-view-slope') }),
    });
    const { root, layer, X, Y } = fr;
    for (const a of ACTS) {
      const look = LOOK[a.id];
      layer.append(path(pathD(data.xs, data[a.id][state.view], X, Y), { fill: 'none', stroke: look.color, 'stroke-width': 2.75, 'stroke-dasharray': look.dash, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', class: 'ch06-curve' }));
    }
    const guide = line(0, fr.plot.t, 0, fr.plot.t + fr.plot.h, { class: 'ch06-guide' });
    const dots = ACTS.map((a) => {
      const look = LOOK[a.id];
      const m = marker(look.shape, 0, 0, 5.5, { fill: look.color, stroke: 'var(--surface)', 'stroke-width': 2, class: 'ch06-dot' });
      return m;
    });
    const dotG = g({ class: 'ch06-dots' }, ...dots);
    layer.append(guide, dotG);
    const hit = rect(fr.plot.l, fr.plot.t, fr.plot.w, fr.plot.h, { fill: 'transparent', class: 'ch06-hit' });
    root.append(hit);
    root.setAttribute('tabindex', '0');
    root.setAttribute('role', 'slider');
    root.setAttribute('aria-valuemin', String(X_MIN));
    root.setAttribute('aria-valuemax', String(X_MAX));

    const toX = (e) => {
      const r = root.getBoundingClientRect();
      return clamp(X_MIN + ((e.clientX - r.left - fr.plot.l) / fr.plot.w) * (X_MAX - X_MIN), X_MIN, X_MAX);
    };
    hit.addEventListener('pointerdown', (e) => { dragging = true; hit.setPointerCapture(e.pointerId); setX(toX(e), false); });
    hit.addEventListener('pointermove', (e) => { if (dragging) setX(toX(e), false); });
    const end = () => { dragging = false; };
    hit.addEventListener('pointerup', end);
    hit.addEventListener('pointercancel', end);
    root.addEventListener('keydown', (e) => {
      const step = e.shiftKey ? 0.5 : 0.1;
      const d = { ArrowLeft: -step, ArrowDown: -step, ArrowRight: step, ArrowUp: step }[e.key];
      if (d == null) return;
      e.preventDefault();
      setX(state.x + d, false);
    });
    stage.replaceChildren(root);
    plot = { root, X, Y, guide, dots, yr };
    place();
  }

  function place() {
    if (!plot) return;
    const p = pointAt(state.x);
    const gx = plot.X(state.x);
    plot.guide.setAttribute('x1', gx); plot.guide.setAttribute('x2', gx);
    ACTS.forEach((a, i) => {
      const yv = clamp(p[a.id][state.view], plot.yr[0], plot.yr[1]);
      const cy = plot.Y(yv);
      const dot = plot.dots[i];
      if (dot.tagName === 'circle') { dot.setAttribute('cx', gx); dot.setAttribute('cy', cy); }
      else if (dot.tagName === 'rect') { dot.setAttribute('x', gx - 5.5); dot.setAttribute('y', cy - 5.5); }
      else dot.setAttribute('d', `M${gx} ${cy - 7.15}L${gx + 7.15} ${cy}L${gx} ${cy + 7.15}L${gx - 7.15} ${cy}Z`);
    });
    plot.root.setAttribute('aria-valuenow', state.x.toFixed(2));
    plot.root.setAttribute('aria-valuetext', tr('ch06-act-valuetext', { x: fx(state.x, 2), relu: fx(p.relu[state.view]), gelu: fx(p.gelu[state.view]), silu: fx(p.silu[state.view]) }));
  }

  function drawTable() {
    const p = pointAt(state.x);
    const cell = (v, on) => h('td', { class: on ? 'is-on' : null, text: fx(v, 3) });
    tableHost.replaceChildren(h('table', { class: 'data-table ch06-table' },
      h('caption', { text: tr('ch06-act-table-cap', { x: fx(state.x, 2) }) }),
      h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: tr('ch06-act-col-fn') }), h('th', { scope: 'col', text: tr('ch06-act-col-value') }), h('th', { scope: 'col', text: tr('ch06-act-col-slope') }))),
      h('tbody', {}, ACTS.map((a, i) => h('tr', {},
        h('th', { scope: 'row' },
          el('svg', { class: 'ch06-key ch06-key-s', viewBox: '0 0 30 12', 'aria-hidden': 'true', focusable: 'false' }),
          h('span', { text: tr(`ch06-act-name-${a.id}`) })),
        cell(p[a.id].value, state.view === 'value'), cell(p[a.id].slope, state.view === 'slope'))))));
    tableHost.querySelectorAll('tbody svg').forEach((s, i) => {
      const look = LOOK[ACTS[i].id];
      s.append(line(1, 6, 29, 6, { stroke: look.color, 'stroke-width': 3, 'stroke-dasharray': look.dash, 'stroke-linecap': 'round' }));
    });
  }

  function setX(x, fromSlider) {
    state.x = clamp(Math.round(x * 20) / 20, X_MIN, X_MAX);
    if (!fromSlider) xs.set(state.x, { silent: true });
    place();
    drawTable();
  }

  setXFn = setX;
  note.textContent = tr('ch06-act-cap');
  drawPlot();
  drawTable();
  stopResize = onResize(stage, () => drawPlot());
  }

  build();
  onLangChange(() => { live.quiet(); keepFocus(host, build); });
  return {
    setX: (x) => setXFn(x, false),
    setView: (v) => { viewSeg.set(v); },
    state,
    get plot() { return plot; },
  };
}
