// Widget: the learning rate. The same start, the same valley, plain gradient descent with four learning rates side by
// side, then the loss of each over the steps (log scale). The slider chooses how many steps are shown.

import { slider } from '../../ui/controls.js';
import { el, path as svgPath, circle, line } from '../../ui/svg.js';
import { h, onResize } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch11.js';
import { SURFACES } from './surfaces.js';
import { lrCases, LR_STEPS, lrLimits } from './lr-core.js';
import { LR_PROSE_STEPS } from './facts.js';
import { SurfaceView } from './surface-view.js';
import { frame, pathD } from './plot.js';
import { sig } from './format.js';

const tr = (k, v) => t(S, k, v);
const f3 = (v) => sig(v);
const fmtLr = (v) => sig(v);
const sg = (v) => sig(v);
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
/** 1000000 -> 10⁶, 0.01 -> 10⁻², 1 -> 1 */
const powerOfTen = (v) => {
  const e = Math.round(Math.log10(v));
  return e === 0 ? '1' : `10${String(e).split('').map((c) => SUP[c]).join('')}`;
};

// the four lines of the loss plot differ in colour and dash
const LINES = {
  small: { color: 'var(--series-1)', dash: '2 5' },
  smooth: { color: 'var(--series-4)', dash: '9 5' }, // yellow: teal sat too close to the green of "best"
  best: { color: 'var(--series-6)', dash: null },
  big: { color: 'var(--series-8)', dash: '12 4 2 4' },
};

export function mountLr(host) {
  const state = { n: LR_PROSE_STEPS };
  let cases = lrCases(LR_STEPS);
  let panels = [], plotHost, slid, stopResize = null, plot = null;

  function build() {
    stopResize?.();
    panels.forEach((p) => p.view.destroy());
    panels = [];
    slid = slider({ label: tr('ch11-lr-steps'), min: 0, max: LR_STEPS, step: 1, value: state.n, format: (v) => String(v), onInput: (v) => { state.n = v; update(); } });
    const grid = h('div', { class: 'ch11-lr-grid' });
    for (const c of cases) {
      const vh = h('div', { class: 'ch11-view-host' });
      const info = h('p', { class: 'ch11-lr-info' });
      const panel = h('div', { class: 'ch11-lr-panel' },
        h('h4', { class: 'ch11-lr-name' }, h('span', { class: 'ch11-lr-key', style: { '--c': LINES[c.id].color } }), tr(`ch11-lr-${c.id}`)),
        h('p', { class: 'ch11-lr-rate', text: tr('ch11-lr-rate', { lr: fmtLr(c.lr) }) }),
        h('p', { class: 'ch11-lr-factors', text: tr('ch11-lr-factors', { across: sg(c.rates.across), along: sg(c.rates.along) }) }),
        vh, info);
      grid.append(panel);
      const view = new SurfaceView(vh, { surface: SURFACES.valley, mini: true, label: tr('ch11-lr-plot-label', { name: tr(`ch11-lr-${c.id}`), lr: fmtLr(c.lr) }), maxHeight: 190 });
      panels.push({ c, view, info });
    }
    plotHost = h('div', { class: 'ch11-lrplot' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch11-lr-title') }),
      h('p', { class: 'ch11-lead', text: tr('ch11-lr-intro') }),
      grid,
      h('div', { class: 'ch11-lr-slider' }, slid.el),
      h('h4', { class: 'ch11-sub', text: tr('ch11-lr-plot-title') }),
      plotHost,
      h('p', { class: 'widget-caption', text: tr('ch11-lr-cap') }));
    stopResize = onResize(plotHost, () => drawPlot());
    update();
  }

  function update() {
    for (const { c, view, info } of panels) {
      const n = state.n;
      view.setStart(SURFACES.valley.start);
      view.setPaths([{ id: 'sgd', points: c.path.slice(0, n + 1), look: { ...LINES[c.id], shape: 'circle' } }]); // the colour of the swatch and of the loss line
      const loss = c.loss[n];
      info.textContent = tr('ch11-lr-loss-after', { n, loss: f3(loss) });
    }
    markPlot();
  }

  function drawPlot() {
    const W = Math.max(240, Math.round(plotHost.clientWidth || 320));
    const H = Math.round(Math.min(300, Math.max(210, W * 0.5)));
    const fr = frame({
      width: W, height: H, xRange: [0, LR_STEPS], yRange: [1e-6, 1e4], yLog: true,
      xTicks: [0, 20, 40, 60, 80], yTicks: [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4],
      xLabel: tr('ch11-lr-axis-x'), yLabel: tr('ch11-lr-axis-y'), label: tr('ch11-lr-plot-aria'),
      fmtX: String, fmtY: powerOfTen,
    });
    const xs = Array.from({ length: LR_STEPS + 1 }, (_, i) => i);
    for (const c of cases) {
      const look = LINES[c.id];
      fr.layer.append(svgPath(pathD(xs, c.loss, fr.X, fr.Y), { fill: 'none', stroke: look.color, 'stroke-width': 2.5, 'stroke-dasharray': look.dash, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
    }
    const mark = line(0, fr.plot.t, 0, fr.plot.t + fr.plot.h, { class: 'ch11-guide' });
    const dots = cases.map((c) => circle(0, 0, 4.5, { fill: LINES[c.id].color, stroke: 'var(--surface)', 'stroke-width': 1.5 }));
    fr.over.append(mark, ...dots);
    plotHost.replaceChildren(fr.root);
    plot = { fr, mark, dots };
    markPlot();
  }

  function markPlot() {
    if (!plot) return;
    const { fr, mark, dots } = plot;
    const x = fr.X(state.n);
    mark.setAttribute('x1', x); mark.setAttribute('x2', x);
    cases.forEach((c, i) => {
      const y = fr.Y(Math.max(c.loss[state.n], 1e-12));
      dots[i].setAttribute('cx', x);
      dots[i].setAttribute('cy', Math.min(fr.plot.t + fr.plot.h + 20, Math.max(fr.plot.t - 20, y)));
      dots[i].style.display = y < fr.plot.t - 1 ? 'none' : '';
    });
  }

  build();
  onLangChange(build);
  const { limit, best } = lrLimits();
  return {
    cases, limit, best,
    setSteps: (n) => { slid.set(n); },
    get steps() { return state.n; },
    infoText: () => panels.map((p) => p.info.textContent),
  };
}
