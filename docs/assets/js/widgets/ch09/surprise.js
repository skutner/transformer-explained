// Widget ch09-surprise: drag the probability the model gave to the right token and see what it costs, −ln p.
// The curve is drawn on a linear or a logarithmic probability axis; marks sit at p = 1, 0.5, 0.1 and 0.01.

import { slider, segmented, toggle, button } from '../../ui/controls.js';
import { el, path, circle, line, rect, g } from '../../ui/svg.js';
import { h, onResize, clamp, formatNumber } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch09.js';
import { frame, pathD } from './plot.js';
import { surprise, toBits } from './core.js';

const tr = (k, v) => t(S, k, v);
const P_MIN = 0.001;
const MARKS = [1, 0.5, 0.1, 0.01];
const Y_MAX = 7;
const fmtP = (p) => formatNumber(p, 3);
const f2 = (v) => v.toFixed(2).replace('-', '−');
/** The probabilities the meter can show: two significant digits from 0.001 to 1, so every slider step changes p. */
export const GRID = (() => {
  const out = [];
  for (const d of [0.001, 0.01, 0.1]) for (let k = 10; k < 100; k++) out.push(Number(((k * d) / 10).toPrecision(2)));
  out.push(1);
  return out;
})();
const nearest = (p) => {
  let best = 0;
  for (let i = 1; i < GRID.length; i++) if (Math.abs(GRID[i] - p) < Math.abs(GRID[best] - p)) best = i;
  return best;
};

export function mountSurprise(host) {
  const state = { p: 0.5, axis: 'linear', compare: false };
  let stopResize = null, dragging = false;
  let stage, readout, verdictEl, sl, plot = null;

  function build() {
    stopResize?.();
    plot = null;
    sl = slider({
      label: tr('ch09-sur-slider'), min: 0, max: GRID.length - 1, step: 1, value: nearest(state.p),
      format: (i) => fmtP(GRID[i]),
      onInput: (i) => setP(GRID[i], true),
    });
    const axis = segmented({
      label: tr('ch09-sur-axis'),
      options: [{ value: 'linear', label: tr('ch09-sur-axis-linear') }, { value: 'log', label: tr('ch09-sur-axis-log') }],
      value: state.axis,
      onChange: (v) => { state.axis = v; drawPlot(); },
    });
    const cmp = toggle({ label: tr('ch09-sur-compare'), checked: state.compare, onChange: (v) => { state.compare = v; drawPlot(); } });
    const marks = h('div', { class: 'ch09-marks', role: 'group', 'aria-label': tr('ch09-sur-marks') },
      MARKS.map((p) => button({
        label: tr('ch09-sur-mark', { p: fmtP(p), loss: f2(surprise(p) + 0) }),
        onClick: () => setP(p, false),
      })));
    stage = h('div', { class: 'ch09-plot-stage' });
    readout = h('dl', { class: 'ch09-stats', 'aria-live': 'polite' });
    verdictEl = h('p', { class: 'ch09-verdict' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch09-sur-title') }),
      h('div', { class: 'ch09-controls' }, h('div', { class: 'ch09-grow' }, sl.el), axis.el, cmp.el),
      marks,
      stage,
      readout,
      verdictEl,
      h('p', { class: 'widget-caption', text: tr('ch09-sur-cap') }));
    drawPlot();
    drawReadout();
    stopResize = onResize(stage, () => drawPlot());
  }

  function drawPlot() {
    const W = Math.max(240, Math.round(stage.clientWidth || 320));
    const H = Math.round(clamp(W * 0.6, 240, 340));
    const log = state.axis === 'log';
    const xRange = log ? [P_MIN, 1] : [0, 1];
    const fr = frame({
      width: W, height: H, xScale: log ? 'log' : 'linear', xRange, yRange: [0, Y_MAX],
      xTicks: log ? [0.001, 0.01, 0.1, 1] : [0, 0.25, 0.5, 0.75, 1], yTicks: [0, 1, 2, 3, 4, 5, 6, 7],
      xLabel: tr('ch09-sur-x'), yLabel: tr('ch09-sur-y'),
      label: tr('ch09-sur-plot-label'),
      fmt: (v) => formatNumber(v, 3),
    });
    const { root, layer, X, Y } = fr;
    const n = 300;
    const xs = Array.from({ length: n + 1 }, (_, i) => (log ? P_MIN ** (1 - i / n) : P_MIN + ((1 - P_MIN) * i) / n));
    if (state.compare) {
      layer.append(path(pathD(xs, xs.map((p) => 1 - p), X, Y), { fill: 'none', class: 'ch09-curve-alt' }));
      layer.append(el('text', { x: fr.plot.l + 8, y: Y(1) - 9, 'text-anchor': 'start', class: 'ch09-note-text', text: tr('ch09-sur-compare-label') }));
    }
    layer.append(path(pathD(xs, xs.map(surprise), X, Y), { fill: 'none', class: 'ch09-curve' }));
    for (const p of MARKS) {
      const s = surprise(p) + 0;
      layer.append(circle(X(p), Y(s), 5, { class: 'ch09-mark' }));
      if (W < 480) continue; // narrow: the buttons above the plot give these numbers
      const right = p > 0.7;
      layer.append(el('text', {
        x: X(p) + (right ? -9 : 9), y: Y(s) + (p === 1 ? -28 : p >= 0.4 ? -14 : 0), 'text-anchor': right ? 'end' : 'start',
        'dominant-baseline': 'central', class: 'ch09-mark-text', text: `${fmtP(p)}: ${f2(s)}`,
      }));
    }
    const dropX = line(0, fr.plot.t, 0, fr.plot.t + fr.plot.h, { class: 'ch09-guide' });
    const dropY = line(fr.plot.l, 0, fr.plot.l + fr.plot.w, 0, { class: 'ch09-guide' });
    const dot = circle(0, 0, 7.5, { class: 'ch09-dot' });
    layer.append(dropX, dropY, dot);
    const hit = rect(fr.plot.l, fr.plot.t, fr.plot.w, fr.plot.h, { fill: 'transparent', class: 'ch09-hit' });
    root.append(hit);
    const toX = (e) => {
      const r = root.getBoundingClientRect();
      const u = clamp((e.clientX - r.left - fr.plot.l) / fr.plot.w, 0, 1);
      return log ? P_MIN ** (1 - u) : clamp(P_MIN + u * (1 - P_MIN), P_MIN, 1);
    };
    hit.addEventListener('pointerdown', (e) => { dragging = true; hit.setPointerCapture(e.pointerId); setP(toX(e), false); });
    hit.addEventListener('pointermove', (e) => { if (dragging) setP(toX(e), false); });
    const end = () => { dragging = false; };
    hit.addEventListener('pointerup', end);
    hit.addEventListener('pointercancel', end);
    stage.replaceChildren(root);
    plot = { root, X, Y, dropX, dropY, dot, fr };
    place();
  }

  function place() {
    if (!plot) return;
    const x = plot.X(state.p), y = plot.Y(clamp(surprise(state.p), 0, Y_MAX));
    plot.dropX.setAttribute('x1', x); plot.dropX.setAttribute('x2', x);
    plot.dropY.setAttribute('y1', y); plot.dropY.setAttribute('y2', y);
    plot.dot.setAttribute('cx', x); plot.dot.setAttribute('cy', y);
  }

  function drawReadout() {
    const p = state.p, s = surprise(p) + 0;
    const stat = (label, value, key) => [h('dt', { text: label }), h('dd', { 'data-stat': key, text: value })];
    readout.replaceChildren(
      ...stat(tr('ch09-sur-stat-p'), fmtP(p), 'p'),
      ...stat(tr('ch09-sur-stat-nats'), f2(s), 'nats'),
      ...stat(tr('ch09-sur-stat-bits'), f2(toBits(s) + 0), 'bits'),
      ...stat(tr('ch09-sur-stat-options'), p > 0.9995 ? '1' : formatNumber(1 / p, 3), 'options'));
    const tier = p >= 0.9 ? 'high' : p >= 0.3 ? 'mid' : p >= 0.05 ? 'low' : 'tiny';
    verdictEl.textContent = tr(`ch09-sur-verdict-${tier}`);
    const alt = state.compare ? ' ' + tr('ch09-sur-compare-now', { v: f2(1 - p) }) : '';
    if (alt) verdictEl.textContent += alt;
  }

  function setP(p, fromSlider) {
    const i = nearest(clamp(p, P_MIN, 1));
    state.p = GRID[i];
    if (!fromSlider) sl.set(i, { silent: true });
    place();
    drawReadout();
  }

  build();
  onLangChange(build);
  return {
    setP: (p) => setP(p, false),
    get state() { return state; },
    readout: () => Object.fromEntries([...readout.querySelectorAll('dd')].map((d) => [d.dataset.stat, d.textContent])),
  };
}
