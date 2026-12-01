// Widget "ch10-deep": how big the gradient is at each layer of a deep stack, with sliders for the depth and for how much a
// layer scales things, and a switch for a shortcut around each layer. Computed with the engine's backward().

import { slider, toggle } from '../../ui/controls.js';
import { mountDiagram } from '../../ui/svg.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch10.js';
import { DEEP, deepCurves } from './core-deep.js';
import { logPlot } from './plot.js';
import { sci, nice } from './format.js';

const tr = (k, v) => t(S, k, v);

export function mountDeep(host) {
  const state = { depth: DEEP.depth.start, gain: DEEP.gain.start, residual: false };
  const stops = [];
  let diagram = null;
  let curves = null;

  const compute = () => { curves = deepCurves(state); return curves; };
  let depthSl = null, gainSl = null, shortcut = null, plotHost = null, readout = null;
  let pending = 0; // a slider can fire faster than the screen draws: the experiment runs once per frame, with the latest values
  const schedule = () => {
    if (pending) return;
    pending = requestAnimationFrame(() => { pending = 0; update(); });
  };

  function draw(width) {
    const { mine, typical } = curves;
    const lo = Math.min(...mine, ...typical), hi = Math.max(...mine, ...typical);
    const minExp = Math.min(-1, Math.floor(Math.log10(lo)) - 1), maxExp = Math.max(1, Math.ceil(Math.log10(hi)) + 1);
    const toPts = (arr) => arr.map((v, k) => ({ x: k, y: v }));
    const ticks = [0, Math.round(state.depth / 4), Math.round(state.depth / 2), Math.round((3 * state.depth) / 4), state.depth];
    return logPlot(width, {
      ariaLabel: tr('ch10-deep-plot-aria', { depth: state.depth }),
      x: { min: 0, max: state.depth, ticks: [...new Set(ticks)], format: (v) => String(v), label: tr('ch10-deep-plot-x') },
      y: { minExp, maxExp, label: tr('ch10-deep-plot-y') },
      series: [
        { id: 'mine', label: tr('ch10-deep-series-mine'), color: 'var(--series-8)', points: toPts(mine) },
        { id: 'typical', label: tr('ch10-deep-series-typical', { draws: DEEP.draws }), color: 'var(--ink-2)', dash: '6 4', points: toPts(typical) },
      ],
      hlines: [{ y: 1, label: tr('ch10-deep-plot-one') }],
    });
  }

  function update() {
    cancelAnimationFrame(pending); pending = 0;
    compute();
    const r = curves.ratio;
    const kind = r < 0.1 ? 'fade' : r > 10 ? 'grow' : 'steady';
    readout.textContent = tr(`ch10-deep-read-${kind}`, { depth: state.depth, ratio: nice(r), typical: nice(curves.typicalRatio), inv: nice(1 / r) });
    diagram?.rebuild();
  }

  function build() {
    diagram?.stop();
    depthSl = slider({ label: tr('ch10-deep-depth'), min: DEEP.depth.min, max: DEEP.depth.max, step: DEEP.depth.step, value: state.depth, format: (v) => String(v), onInput: (v) => { state.depth = v; schedule(); } });
    gainSl = slider({ label: tr('ch10-deep-gain'), min: DEEP.gain.min, max: DEEP.gain.max, step: DEEP.gain.step, value: state.gain, format: (v) => v.toFixed(2), onInput: (v) => { state.gain = v; schedule(); } });
    shortcut = toggle({ label: tr('ch10-deep-shortcut'), checked: state.residual, onChange: (on) => { state.residual = on; update(); } });
    plotHost = h('div', { class: 'ch10-plot-host' });
    readout = h('p', { class: 'ch10-readout', role: 'status', 'aria-live': 'polite' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch10-deep-title') }),
      h('div', { class: 'widget-controls ch10-controls' }, depthSl.el, gainSl.el, h('div', { class: 'ch10-deep-toggle' }, shortcut.el)),
      readout, plotHost,
      h('p', { class: 'widget-caption', text: tr('ch10-deep-cap', { width: DEEP.width }) }));
    compute();
    diagram = mountDiagram(plotHost, draw);
    update();
  }
  build();
  stops.push(onLangChange(build));

  return {
    state,
    set(next) {
      Object.assign(state, next);
      depthSl.set(state.depth, { silent: true }); gainSl.set(state.gain, { silent: true }); shortcut.set(state.residual, { silent: true });
      update();
      return curves;
    },
    curves: () => curves,
    destroy() { cancelAnimationFrame(pending); diagram.stop(); stops.forEach((s) => s()); },
  };
}
