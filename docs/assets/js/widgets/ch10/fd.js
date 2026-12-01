// Widget "ch10-fd": the finite-difference checker. Pick one weight of the toy model, nudge it by +h and −h, and compare
// the change of the loss with gradient × h from backward(). A slider for h and a plot of the error against h show the
// two kinds of error: the formula's own (shrinks with h) and the computer's rounding (grows as h shrinks).

import { slider, segmented } from '../../ui/controls.js';
import { mountDiagram } from '../../ui/svg.js';
import { h, uid } from '../../ui/util.js';
import { t, joinList, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch10.js';
import { FdBench, FD_WEIGHTS, FD_EXPONENT, FD_TOLERANCE, hOf } from './core-fd.js';
import { logPlot, pow10 } from './plot.js';
import { sci, fx } from './format.js';

const tr = (k, v) => t(S, k, v);
const EXPS = (() => { const out = []; for (let e = FD_EXPONENT.min; e <= FD_EXPONENT.max + 1e-9; e += FD_EXPONENT.step) out.push(+e.toFixed(4)); return out; })();

const hText = (e) => (Number.isInteger(e) ? pow10(e) : sci(hOf(e), 1));
const loss9 = (v) => v.toFixed(9);
const fmtRange = ({ lo, hi }) => joinList([sci(lo, 0), sci(hi, 0)]); // "a and b" (ro: "a și b"), built again on a language change

export function mountFd(host, bench = new FdBench()) {
  const state = { weight: FD_WEIGHTS[0].id, prec: '32', e: FD_EXPONENT.start };
  const cache = new Map();
  const stops = [];
  let diagram = null;

  const weightOf = () => FD_WEIGHTS.find((w) => w.id === state.weight);
  const sweepOf = () => {
    const key = `${state.prec}|${state.weight}`;
    if (!cache.has(key)) cache.set(key, bench.sweep(state.prec, weightOf(), EXPS));
    return cache.get(key);
  };

  // everything the reader sees is built in build() from `state`, so a language change can build it again without losing a choice
  let select, precSeg, hSlider, table, verdict, plotHost;

  function readout(m) {
    const row = (label, value, cls) => h('tr', { class: cls }, h('th', { scope: 'row', text: label }), h('td', { text: value }));
    table.replaceChildren(h('tbody', {},
      row(tr('ch10-fd-row-w'), fx(m.w0, 7)),
      row(tr('ch10-fd-row-loss'), loss9(m.L0)),
      row(tr('ch10-fd-row-plus'), `${loss9(m.Lp)}${m.moved ? '' : ` (${tr('ch10-fd-unmoved')})`}`),
      row(tr('ch10-fd-row-minus'), loss9(m.Lm)),
      row(tr('ch10-fd-row-dl'), sci(m.Lp - m.L0, 2), 'is-key'),
      row(tr('ch10-fd-row-pred'), sci(m.predicted, 2), 'is-key'),
      row(tr('ch10-fd-row-central'), sci(m.central, 4)),
      row(tr('ch10-fd-row-forward'), sci(m.forward, 4)),
      row(tr('ch10-fd-row-grad'), sci(m.analytic, 4), 'is-key'),
      row(tr('ch10-fd-row-err'), `${sci(m.errCentral, 1)}  /  ${sci(m.errForward, 1)}`)));
    const { tol, absFloor } = FD_TOLERANCE[state.prec];
    const key = m.analytic === 0 ? 'ch10-fd-verdict-zero' : m.okCentral ? 'ch10-fd-verdict-ok' : 'ch10-fd-verdict-bad';
    verdict.textContent = tr(key, { tol: sci(tol, 0), floor: sci(absFloor, 0), prec: tr(`ch10-fd-prec-${state.prec}`), tolname: tr(`ch10-fd-tolname-${state.prec}`) });
    verdict.dataset.ok = String(m.okCentral);
  }

  function draw(width) {
    const sweep = sweepOf();
    const m = bench.measure(state.prec, weightOf(), hOf(state.e));
    const pts = (key) => sweep.map((p) => ({ x: p.e, y: p[key] }));
    const root = logPlot(width, {
      ariaLabel: tr('ch10-fd-plot-aria'),
      x: { min: FD_EXPONENT.min, max: FD_EXPONENT.max, ticks: [-9, -7, -5, -3, -1], format: (v) => pow10(v), label: tr('ch10-fd-plot-x') },
      y: { minExp: -13, maxExp: 1, step: 3, label: tr('ch10-fd-plot-y') },
      series: [
        { id: 'forward', label: tr('ch10-fd-series-forward'), color: 'var(--series-2)', dash: '6 4', points: pts('errForward') },
        { id: 'central', label: tr('ch10-fd-series-central'), color: 'var(--series-1)', points: pts('errCentral') },
      ],
      hlines: sweep[0].analytic !== 0 ? [{ y: Math.abs(sweep[0].analytic), label: tr('ch10-fd-plot-grad') }] : [],
      marker: { x: state.e },
      dots: [{ x: state.e, y: m.errForward, series: 'forward' }, { x: state.e, y: m.errCentral, series: 'central' }],
    });
    const geom = root.__geom;
    root.style.touchAction = 'pan-y';
    root.addEventListener('click', (ev) => {
      const r = root.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * width;
      const e = FD_EXPONENT.min + ((px - geom.m.l) / geom.w) * (FD_EXPONENT.max - FD_EXPONENT.min);
      if (e < FD_EXPONENT.min - 0.3 || e > FD_EXPONENT.max + 0.3) return;
      const snapped = Math.max(FD_EXPONENT.min, Math.min(FD_EXPONENT.max, Math.round(e / FD_EXPONENT.step) * FD_EXPONENT.step));
      hSlider.set(+snapped.toFixed(4)); // fires onInput, which updates
    });
    return root;
  }

  function update() {
    const m = bench.measure(state.prec, weightOf(), hOf(state.e));
    readout(m);
    diagram?.rebuild();
    last = m;
  }
  let last = null;

  function build() {
    diagram?.stop();
    const selectId = uid('ch10-fd-w');
    select = h('select', { class: 'ch10-select', id: selectId },
      FD_WEIGHTS.map((w) => h('option', { value: w.id, text: tr(`ch10-fd-w-${w.id}`) })));
    select.value = state.weight;
    select.addEventListener('change', () => { state.weight = select.value; update(); });
    precSeg = segmented({
      label: tr('ch10-fd-prec'), options: [{ value: '32', label: tr('ch10-fd-prec-32') }, { value: '64', label: tr('ch10-fd-prec-64') }], value: state.prec,
      onChange: (v) => { state.prec = v; update(); },
    });
    hSlider = slider({
      label: tr('ch10-fd-h'), min: FD_EXPONENT.min, max: FD_EXPONENT.max, step: FD_EXPONENT.step, value: state.e,
      format: (e) => `h = ${hText(e)}`, onInput: (e) => { state.e = e; update(); },
    });
    table = h('table', { class: 'ch10-table ch10-fd-table', 'aria-label': tr('ch10-fd-table-aria') });
    verdict = h('p', { class: 'ch10-verdict', role: 'status', 'aria-live': 'polite' });
    plotHost = h('div', { class: 'ch10-plot-host' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch10-fd-title') }),
      h('div', { class: 'ch10-fd-controls' },
        h('div', { class: 'ctl ch10-field' }, h('label', { class: 'ctl-label', for: selectId, text: tr('ch10-fd-weight') }), select),
        precSeg.el,
        hSlider.el),
      h('div', { class: 'ch10-fd-grid' },
        h('div', { class: 'ch10-fd-left' }, table, verdict),
        h('div', { class: 'ch10-fd-right' }, plotHost)),
      h('p', { class: 'widget-caption', text: tr('ch10-fd-cap', { best32: fmtRange(bench.bestRange('32')), best64: fmtRange(bench.bestRange('64')) }) }));
    diagram = mountDiagram(plotHost, draw);
    update();
  }
  build();
  stops.push(onLangChange(build));

  return {
    state, bench,
    set({ weight, prec, e }) {
      if (weight) { state.weight = weight; select.value = weight; }
      if (prec) { state.prec = prec; precSeg.set(prec, { silent: true }); }
      if (e !== undefined) { state.e = e; hSlider.set(e, { silent: true }); }
      update();
      return last;
    },
    current: () => last,
    sweep: () => sweepOf(),
    destroy() { diagram.stop(); stops.forEach((s) => s()); },
  };
}
