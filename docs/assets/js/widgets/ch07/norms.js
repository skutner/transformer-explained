// Widget 2 (data-widget="ch07-norms"): a small vector you can edit, shown before and after LayerNorm and RMSNorm.
// The bars of the first chart are the handles: drag one up or down (or focus it and use the arrow keys). The two
// other charts show what the engine's layernorm and rmsnorm ops make of the numbers (gain 1, bias 0).
// Reference lines: the mean (dashed) and plus and minus the root mean square (RMS, dotted).

import { h } from '../../ui/util.js';
import { button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch07.js';
import { normalize, stats, startVector } from './data.js';

const tr = (k, v) => t(S, k, v);
const RANGE = 6; // the charts show -6 .. 6
const STEP = 0.1;
const minus = (s) => s.replace('-', '−');
const fx = (v, d = 2) => minus((Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const snap = (v) => Math.round(v / STEP) * STEP;

/** One chart: columns with a bar each, a zero line, and the mean and RMS reference lines. Built once; update() moves the bars. */
function chart({ title, n, editable, onEdit, kind, getValues }) {
  const pct = (v) => 50 - (clamp(v, -RANGE, RANGE) / RANGE) * 50; // from the top, in percent
  const bars = [], vals = [];
  const cols = Array.from({ length: n }, (_, i) => {
    const bar = h('span', { class: ['ch07-colbar', `ch07-colbar-${kind}`], 'aria-hidden': 'true' });
    const val = h('span', { class: 'ch07-colval', 'aria-hidden': 'true' });
    bars.push(bar); vals.push(val);
    return h('div', {
      class: ['ch07-col', editable && 'is-editable'], 'data-index': i,
      role: editable ? 'slider' : null, tabindex: editable ? 0 : null,
      'aria-label': editable ? tr('ch07-nm-slider', { i, last: n - 1 }) : null,
      'aria-valuemin': editable ? -RANGE : null, 'aria-valuemax': editable ? RANGE : null,
      'aria-orientation': editable ? 'vertical' : null,
    }, bar, val);
  });
  const meanTag = h('span', { class: 'ch07-key-text' }), rmsTag = h('span', { class: 'ch07-key-text' });
  const meanLine = h('div', { class: 'ch07-ref ch07-ref-mean', 'aria-hidden': 'true' });
  const rmsLine = h('div', { class: 'ch07-ref ch07-ref-rms', 'aria-hidden': 'true' });
  const legend = h('div', { class: 'ch07-legend' },
    h('span', { class: 'ch07-key' }, h('span', { class: 'ch07-swatch ch07-swatch-mean', 'aria-hidden': 'true' }), meanTag),
    h('span', { class: 'ch07-key' }, h('span', { class: 'ch07-swatch ch07-swatch-rms', 'aria-hidden': 'true' }), rmsTag));
  const lowLine = h('div', { class: 'ch07-ref ch07-ref-rms ch07-ref-low', 'aria-hidden': 'true' });
  const plot = h('div', { class: ['ch07-plot', editable && 'is-editable'] },
    h('div', { class: 'ch07-zero', 'aria-hidden': 'true' }), ...cols, meanLine, rmsLine, lowLine);
  const el = h('div', { class: 'ch07-chart' }, h('h4', { class: 'ch07-chart-title', text: title }), legend, plot);

  function update(values) {
    const st = stats(values);
    values.forEach((v, i) => {
      const top = Math.min(pct(v), 50), height = Math.abs(pct(v) - 50);
      bars[i].style.top = `${top}%`;
      bars[i].style.height = `${height}%`;
      bars[i].classList.toggle('is-neg', v < 0);
      vals[i].textContent = fx(v, 1);
      vals[i].classList.toggle('is-neg', v < 0);
      vals[i].style.top = v >= 0 ? `calc(${top}% - 1.45em)` : `calc(${top + height}% + 0.1em)`;
      if (editable) {
        cols[i].setAttribute('aria-valuenow', fx(v, 1).replace('−', '-')); // ASCII minus: a number attribute
        cols[i].setAttribute('aria-valuetext', fx(v, 1));
      }
    });
    meanLine.style.top = `${pct(st.mean)}%`;
    rmsLine.style.top = `${pct(st.rms)}%`;
    lowLine.style.top = `${pct(-st.rms)}%`;
    meanTag.textContent = tr('ch07-nm-mean-tag', { v: fx(st.mean) });
    rmsTag.textContent = tr('ch07-nm-rms-tag', { v: fx(st.rms) });
  }
  if (editable) attachDrag(plot, cols, getValues, onEdit);
  update(getValues());
  return { el, cols, plot, update };
}

function attachDrag(plot, cols, getValues, onEdit) {
  let active = -1;
  const valueAt = (clientY) => {
    const r = plot.getBoundingClientRect();
    return clamp(snap(((r.top + r.height / 2 - clientY) / (r.height / 2)) * RANGE), -RANGE, RANGE);
  };
  cols.forEach((col, i) => {
    col.addEventListener('pointerdown', (e) => {
      active = i;
      col.setPointerCapture?.(e.pointerId);
      col.focus({ preventScroll: true });
      onEdit(i, valueAt(e.clientY));
      e.preventDefault();
    });
    col.addEventListener('pointermove', (e) => { if (active === i) onEdit(i, valueAt(e.clientY)); });
    const end = () => { active = -1; };
    col.addEventListener('pointerup', end);
    col.addEventListener('pointercancel', end);
    col.addEventListener('keydown', (e) => {
      const big = e.shiftKey ? 5 : 1;
      const delta = { ArrowUp: STEP, ArrowRight: STEP, ArrowDown: -STEP, ArrowLeft: -STEP, PageUp: STEP * 10, PageDown: -STEP * 10 }[e.key];
      if (delta !== undefined) { e.preventDefault(); onEdit(i, clamp(snap(getValues()[i] + delta * big), -RANGE, RANGE)); return; }
      if (e.key === 'Home') { e.preventDefault(); onEdit(i, RANGE); }
      if (e.key === 'End') { e.preventDefault(); onEdit(i, -RANGE); }
      if (e.key === '0') { e.preventDefault(); onEdit(i, 0); }
    });
  });
}

export function mountNorms(host, { n = 6 } = {}) {
  const start = startVector(n);
  const state = { x: start.slice(), seed: 7 };
  let before = normalize(start); // outputs at the last button press (or the start): what the last line compares with
  const base = before;
  let charts = null;
  let readout = null;
  let compare = null;
  const buttons = {};

  const diff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

  function refresh() {
    const out = normalize(state.x);
    charts.input.update(state.x);
    charts.ln.update(out.ln);
    charts.rms.update(out.rms);
    const sIn = stats(state.x), sLn = stats(out.ln), sRms = stats(out.rms);
    const row = (name, a, b, c) => h('tr', {}, h('th', { scope: 'row', text: name }), h('td', { text: fx(a) }), h('td', { text: fx(b) }), h('td', { text: fx(c) }));
    readout.replaceChildren(
      h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: '' }), h('th', { scope: 'col', text: tr('ch07-nm-col-in') }),
        h('th', { scope: 'col', text: tr('ch07-nm-col-ln') }), h('th', { scope: 'col', text: tr('ch07-nm-col-rms') }))),
      h('tbody', {},
        row(tr('ch07-nm-row-mean'), sIn.mean, sLn.mean, sRms.mean),
        row(tr('ch07-nm-row-std'), sIn.std, sLn.std, sRms.std),
        row(tr('ch07-nm-row-rms'), sIn.rms, sLn.rms, sRms.rms)));
    compare.textContent = tr('ch07-nm-compare', { ln: fx(diff(out.ln, before.ln)), rms: fx(diff(out.rms, before.rms)) });
    // a button stops when it would push a number off the chart, so no number is ever clamped by a button
    if (buttons.shift) buttons.shift.disabled = state.x.some((v) => v + 1 > RANGE + 1e-9);
    if (buttons.double) buttons.double.disabled = state.x.some((v) => Math.abs(v * 2) > RANGE + 1e-9);
    return out;
  }

  function edit(i, v) {
    if (state.x[i] === v) return;
    state.x[i] = Math.round(v * 10) / 10;
    refresh();
  }
  const mark = () => { before = normalize(state.x); };
  const setAll = (fn) => { mark(); state.x = state.x.map((v) => Math.round(fn(v) * 10) / 10); refresh(); };
  const reset = () => { state.x = start.slice(); mark(); refresh(); };
  const fresh = () => { state.seed += 1; state.x = startVector(n, state.seed); mark(); refresh(); };

  function render() {
    const getValues = () => state.x;
    charts = {
      input: chart({ title: tr('ch07-nm-in'), n, editable: true, kind: 'input', onEdit: edit, getValues }),
      ln: chart({ title: tr('ch07-nm-ln'), n, kind: 'ln', getValues: () => normalize(state.x).ln }),
      rms: chart({ title: tr('ch07-nm-rms'), n, kind: 'rms', getValues: () => normalize(state.x).rms }),
    };
    readout = h('table', { class: 'data-table ch07-stats' });
    compare = h('p', { class: 'ch07-compare', 'aria-live': 'polite' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch07-nm-title', { n }) }),
      h('div', { class: 'widget-row ch07-actions' },
        (buttons.shift = button({ label: tr('ch07-nm-shift'), onClick: () => setAll((v) => v + 1) })),
        (buttons.double = button({ label: tr('ch07-nm-scale'), onClick: () => setAll((v) => v * 2) })),
        (buttons.fresh = button({ label: tr('ch07-nm-new'), onClick: fresh })),
        (buttons.reset = button({ label: tr('ch07-nm-reset'), onClick: reset }))),
      h('div', { class: 'ch07-charts' }, charts.input.el, charts.ln.el, charts.rms.el),
      h('div', { class: 'scroll-x' }, readout),
      compare,
      h('p', { class: 'widget-caption', text: tr('ch07-nm-caption') }));
    refresh();
  }

  render();
  onLangChange(render);
  return {
    state, base,
    setValues(values) { state.x = values.slice(); mark(); refresh(); },
    reset,
    /** Press the real button: 'shift', 'double', 'fresh' or 'reset'. Returns false if the button is disabled. */
    press(name) { const b = buttons[name]; if (!b || b.disabled) return false; b.click(); return true; },
    compareText: () => compare.textContent,
    outputs: () => normalize(state.x),
    handles: () => Array.from(host.querySelectorAll('.ch07-col.is-editable')),
  };
}
