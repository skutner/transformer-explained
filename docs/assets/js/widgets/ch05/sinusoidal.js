// Widget 2: the sinusoidal position table of the engine as a heat map (positions down, dimensions across), the row of
// one chosen position drawn as a strip, and the dot product of two position vectors, which depends only on how far
// apart the two positions are.

import { slider } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { keepFocus, liveRegion } from '../ch01/a11y.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch05.js';
import { LabelledHeatmap } from './heat.js';
import { stripLabels } from '../ch02/strip.js';
import { SIN, sinusoidalTable, peDot, fx } from './core.js';

const tr = (k, v) => t(S, k, v);
const CELL = { minCell: 4, maxCell: 8 };
const STRIP_ROWS = 4; // a strip of D numbers is drawn as 4 short lines, so its squares are big enough to see and to tap

export function mountSinusoidal(host) {
  const table = sinusoidalTable(SIN.length, SIN.dim);
  const { length: L, dim: D } = table;
  const state = { p: 5, q: 9 };
  let maps = [];
  const live = liveRegion(); // one short announcement while a slider moves

  function render() {
    maps.forEach((m) => m.destroy());
    maps = [];
    const common = { diverging: true, min: -1, max: 1, format: (v) => fx(v, 2), ...CELL };
    const stripOpts = { ...common, minCell: 10, maxCell: 24, tools: false, focusable: false, rows: STRIP_ROWS, cols: D / STRIP_ROWS, ...stripLabels(STRIP_ROWS, D / STRIP_ROWS, (a, b) => tr('ch05-strip-dims', { a, b })) };

    // The hosts are put on the page first, so each heat map sees its real width when it is built.
    const tableHost = h('div', { class: 'ch05-sintable' });
    const hostP = h('div', { class: 'ch05-strip is-p' }), hostQ = h('div', { class: 'ch05-strip is-q' });
    const labelP = h('div', { class: 'ch05-strip-label is-p' });
    const labelQ = h('div', { class: 'ch05-strip-label is-q' });
    const read = h('div', { class: 'ch05-sin-read' });
    const sP = slider({ label: tr('ch05-sin-pick-p'), min: 0, max: L - 1, step: 1, value: state.p, onInput: (v) => { state.p = v; update(); } });
    const sQ = slider({ label: tr('ch05-sin-pick-q'), min: 0, max: L - 1, step: 1, value: state.q, onInput: (v) => { state.q = v; update(); } });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch05-sin-title') }),
      h('div', { class: 'ch05-sin' },
        h('div', { class: 'ch05-sin-controls' }, sP.el, sQ.el),
        h('div', { class: 'ch05-sin-fig' },
          h('p', { class: 'ch05-axes', text: tr('ch05-sin-axes', { L, D }) }),
          tableHost, labelP, hostP, labelQ, hostQ),
        read, live.el),
      h('p', { class: 'widget-caption', text: tr('ch05-sin-cap') }));

    // the whole table, with two lines laid over it: the chosen positions
    const hlP = h('div', { class: 'ch05-hl is-p', 'aria-hidden': 'true' });
    const hlQ = h('div', { class: 'ch05-hl is-q', 'aria-hidden': 'true' });
    const big = new LabelledHeatmap(tableHost, {
      ...common, tools: true, focusable: true, rows: L, cols: D, values: table.data, legend: true, // arrow keys and the table button read every number
      ariaLabel: tr('ch05-sin-table-label', { L, D }),
      cellLabel: (r, c) => tr('ch05-sin-cell', { p: r, k: c }),
    });
    big.scroller.append(hlP, hlQ);
    const place = () => {
      for (const [el, pos] of [[hlP, state.p], [hlQ, state.q]]) {
        el.style.left = `${big.left}px`;
        el.style.width = `${big.gridW}px`;
        el.style.height = `${big.cell}px`;
        el.style.top = `${big.top + pos * big.cell}px`;
      }
    };
    big.onLayout = place;
    maps.push(big);
    const mkStrip = (hostEl, pos) => new LabelledHeatmap(hostEl, {
      ...stripOpts, values: table.row(pos), legend: false,
      ariaLabel: tr('ch05-sin-strip-label', { p: pos, D }), cellLabel: (r, c) => tr('ch05-sin-cell', { p: pos, k: r * (D / STRIP_ROWS) + c }),
    });
    const stripP = mkStrip(hostP, state.p), stripQ = mkStrip(hostQ, state.q);
    maps.push(stripP, stripQ);
    // These heat maps fit their box by design; they must not become scroll boxes if the box is briefly narrower while the page reflows.
    for (const m of maps) m.scroller.classList.remove('scroll-x');

    const shiftFor = () => {
      const lo = Math.min(state.p, state.q), hi = Math.max(state.p, state.q);
      const s = 10;
      if (hi + s < L) return s;
      if (lo - s >= 0) return -s;
      return 0;
    };

    function update() {
      const { p, q } = state;
      stripP.setOptions({ values: table.row(p), ariaLabel: tr('ch05-sin-strip-label', { p, D }) });
      stripP.cellLabel = (r, c) => tr('ch05-sin-cell', { p, k: r * (D / STRIP_ROWS) + c });
      stripQ.setOptions({ values: table.row(q), ariaLabel: tr('ch05-sin-strip-label', { p: q, D }) });
      stripQ.cellLabel = (r, c) => tr('ch05-sin-cell', { p: q, k: r * (D / STRIP_ROWS) + c });
      labelP.textContent = tr('ch05-sin-strip-p', { p });
      labelQ.textContent = tr('ch05-sin-strip-q', { q });
      place();
      const d1 = peDot(table, p, q);
      const s = shiftFor();
      const rows = [
        h('div', { class: 'ch05-big' }, h('span', { class: 'ch05-lab', text: tr('ch05-sin-dot', { p, q }) }), h('span', { class: 'ch05-num', text: fx(d1, 3) })),
        h('p', { class: 'ch05-pair-small', text: tr(p === q ? 'ch05-sin-apart-0' : 'ch05-sin-apart', { d: Math.abs(p - q) }) }),
      ];
      if (s !== 0) {
        const d2 = peDot(table, p + s, q + s);
        rows.push(h('div', { class: 'ch05-big' }, h('span', { class: 'ch05-lab', text: tr('ch05-sin-dot-shift', { p: p + s, q: q + s, s: (s > 0 ? '+' : '−') + Math.abs(s) }) }), h('span', { class: 'ch05-num', text: fx(d2, 3) })));
        rows.push(h('p', { class: 'ch05-pair-read', text: tr(Math.abs(d1 - d2) < 1e-5 ? 'ch05-sin-same' : 'ch05-sin-diff') }));
      }
      rows.push(h('p', { class: 'ch05-pair-small', text: tr('ch05-sin-self', { half: D / 2, D }) }));
      read.replaceChildren(...rows);
      live.say(tr('ch05-sin-live', { p, q, dot: fx(d1, 3) }));
    }

    update();
    return { sP, sQ };
  }

  let ctl = render();
  onLangChange(() => { live.quiet(); keepFocus(host, () => { ctl = render(); }); });
  return {
    state, table,
    set(p, q) { state.p = p; state.q = q; ctl = render(); },
    readText: () => host.querySelector('.ch05-sin-read')?.textContent || '',
  };
}
