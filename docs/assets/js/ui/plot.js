// Line plot (SVG) with live updates, a snapping crosshair and one tooltip for all series.
//   const plot = new LinePlot(container, { series: [{ id: 'train', label: 'Training loss' }, { id: 'val', label: 'Validation loss' }], xLabel: 'Step', yLabel: 'Loss' });
//   plot.push('train', step, loss);
// Options: xMin/xMax/yMin/yMax fix a range; integerX: true when x is a count (steps, tokens), so the x axis never shows fractional ticks.
// Rules followed from the dataviz guidance: 2 px lines, a legend for two or more series (none for one),
// hairline solid grid, an end dot with a 2 px surface ring, tick text in ink (never the data color),
// a tooltip that lists every series at the crosshair x with a short line key, and a table view of the data.

import { h, uid, niceTicks, formatNumber, onResize } from './util.js';
import { el, svg, g, line, path, circle, rect } from './svg.js';
import { showTooltipAt, hideTooltip } from './tooltip.js';
import { icon } from './icons.js';
import { t, onLangChange } from './i18n.js';
import ui from '../i18n/components.js';

const FONT = '12px system-ui, -apple-system, "Segoe UI", sans-serif';

/** Tick labels that are distinct and match the tick values: the widget's format first, then more digits until no two labels are equal. */
function tickLabels(ticks, fmt) {
  const first = ticks.map((v) => fmt(v));
  if (new Set(first).size === first.length) return first;
  for (let d = 1; d <= 8; d++) {
    const more = ticks.map((v) => formatNumber(v, d));
    if (new Set(more).size === more.length) return more;
  }
  return first;
}

export class LinePlot {
  constructor(container, opts = {}) {
    this.container = container;
    this.opts = { series: [], xLabel: '', yLabel: '', yMin: null, yMax: null, xMin: null, xMax: null, integerX: false, format: (v) => formatNumber(v, 3), xFormat: (v) => formatNumber(v, 2), ariaLabel: '', height: null, ...opts };
    this.data = new Map();
    this.series = this.opts.series.map((s, i) => ({ ...s, color: s.color || `var(--series-${(i % 8) + 1})` }));
    for (const s of this.series) this.data.set(s.id, { xs: [], ys: [] });
    this.cross = null; // x value of the crosshair
    this.id = uid('lp');
    this.measure = document.createElement('canvas').getContext('2d');
    this.measure.font = FONT;
    this._build();
    this._stopResize = onResize(this.stage, (w) => { this.width = w; this._render(); });
    this._stopLang = onLangChange(() => this._relabel());
    this._stop = () => { this._stopResize(); this._stopLang(); };
    this.width = this.stage.clientWidth || 320;
    this._render();
  }

  _build() {
    const multi = this.series.length >= 2;
    this.legend = multi ? h('ul', { class: 'lp-legend' }, this.series.map((s) => h('li', {},
      h('span', { class: 'lp-key', style: { '--k': s.color }, 'aria-hidden': 'true' }), h('span', { text: s.label })))) : null;
    this.stage = h('div', { class: 'lp-stage' });
    this.tableBox = h('div', { class: 'lp-table scroll-x', hidden: true });
    this.tableBtn = h('button', { type: 'button', class: 'btn btn-small', 'aria-pressed': 'false' }, icon('table', { size: 16 }), h('span', { text: t(ui, 'ui-plot-table') }));
    this.tableBtn.addEventListener('click', () => this._setTable(!this.tableOn));
    this.el = h('div', { class: 'lineplot' }, this.legend, this.stage, this.tableBox, h('div', { class: 'lp-tools' }, this.tableBtn));
    this.container.append(this.el);
  }

  // ----- data -----
  push(seriesId, x, y) {
    const d = this.data.get(seriesId);
    if (!d) throw new Error(`LinePlot: unknown series "${seriesId}"`);
    d.xs.push(x); d.ys.push(y);
    this._schedule();
  }

  setSeries(seriesId, xs, ys) {
    const d = this.data.get(seriesId);
    if (!d) throw new Error(`LinePlot: unknown series "${seriesId}"`);
    d.xs = Array.from(xs); d.ys = Array.from(ys);
    this._schedule();
  }

  clear(seriesId) {
    for (const [id, d] of this.data) if (!seriesId || id === seriesId) { d.xs = []; d.ys = []; }
    this._schedule();
  }

  /** Language change: the table button, "No data yet.", the chart's aria-label and the table header. State (table view, data, crosshair) stays. */
  _relabel() {
    this.tableBtn.querySelector('span').textContent = t(ui, this.tableOn ? 'ui-plot-chart' : 'ui-plot-table');
    this._render();
    if (this.tableOn) this._buildTable();
  }

  /** Renames axes, the chart's aria-label and series (by id) in place, for a widget's own onLangChange listener. */
  setLabels({ xLabel, yLabel, ariaLabel, series } = {}) {
    if (xLabel != null) this.opts.xLabel = xLabel;
    if (yLabel != null) this.opts.yLabel = yLabel;
    if (ariaLabel != null) this.opts.ariaLabel = ariaLabel;
    if (series) {
      this.series.forEach((s, i) => { if (series[s.id] != null) { s.label = series[s.id]; this.legend?.children[i]?.lastElementChild && (this.legend.children[i].lastElementChild.textContent = s.label); } });
    }
    this._render();
    if (this.tableOn) this._buildTable();
  }

  destroy() { this._stop(); hideTooltip(this); this.el.remove(); }

  _schedule() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; this._render(); if (this.tableOn) this._buildTable(); });
  }

  // ----- render -----
  _extent() {
    const o = this.opts;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const d of this.data.values()) {
      for (let i = 0; i < d.xs.length; i++) {
        const x = d.xs[i], y = d.ys[i];
        if (!Number.isFinite(y)) continue;
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
    if (x0 === Infinity) { x0 = 0; x1 = 1; y0 = 0; y1 = 1; this.empty = true; } else this.empty = false;
    if (o.xMin != null) x0 = o.xMin;
    if (o.xMax != null) x1 = o.xMax;
    if (x0 === x1) x1 = x0 + 1;
    const yt = niceTicks(o.yMin ?? y0, o.yMax ?? y1, 5);
    return { x0, x1, y0: o.yMin ?? yt.min, y1: o.yMax ?? yt.max, yticks: yt.ticks.filter((v) => v >= (o.yMin ?? yt.min) - 1e-9 && v <= (o.yMax ?? yt.max) + 1e-9) };
  }

  _render() {
    const o = this.opts;
    const W = Math.max(200, Math.round(this.width || 320));
    const H = o.height || Math.round(Math.min(340, Math.max(200, W * 0.55)));
    const ex = this._extent();
    this.ex = ex;
    const yLabels = tickLabels(ex.yticks, o.format);
    const tickW = Math.max(...yLabels.map((txt) => this.measure.measureText(txt).width), 10);
    const m = { l: Math.ceil(tickW) + 12 + (o.yLabel ? 18 : 0), r: 16, t: 10, b: 26 + (o.xLabel ? 18 : 0) };
    this.m = m; this.W = W; this.H = H;
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    this.pw = pw; this.ph = ph;
    const X = (x) => m.l + ((x - ex.x0) / (ex.x1 - ex.x0)) * pw;
    const Y = (y) => m.t + ph - ((y - ex.y0) / (ex.y1 - ex.y0)) * ph;
    this.X = X; this.Y = Y;

    // The <svg> (with its tabindex, aria attributes and listeners) lives as long as the plot; only its content is redrawn.
    this._ensureRoot(W, H);
    const content = this.content;
    content.replaceChildren();

    // grid and y ticks
    const grid = g({ class: 'lp-grid' });
    for (const [yi, v] of ex.yticks.entries()) {
      const y = Y(v);
      grid.append(line(m.l, y, W - m.r, y, { class: v === 0 || v === ex.y0 ? 'lp-axis' : 'lp-gridline' }));
      grid.append(el('text', { x: m.l - 8, y, 'text-anchor': 'end', 'dominant-baseline': 'central', class: 'lp-tick', text: yLabels[yi] }));
    }
    content.append(grid);
    // x ticks
    const xt = niceTicks(ex.x0, ex.x1, Math.max(2, Math.floor(pw / 90)));
    const xg = g({ class: 'lp-xaxis' });
    xg.append(line(m.l, m.t + ph, W - m.r, m.t + ph, { class: 'lp-axis' }));
    let xTicks = xt.ticks.filter((v) => v >= ex.x0 - 1e-9 && v <= ex.x1 + 1e-9);
    // integerX: the x values are counts (steps, tokens), so a tick is never fractional; a range under one step gets one tick per integer
    if (o.integerX && xTicks.some((v) => !Number.isInteger(v))) {
      xTicks = [];
      for (let v = Math.ceil(ex.x0 - 1e-9); v <= ex.x1 + 1e-9; v++) xTicks.push(v);
    }
    const xLabels = tickLabels(xTicks, o.xFormat);
    for (const [xi, v] of xTicks.entries()) {
      xg.append(el('text', { x: X(v), y: m.t + ph + 16, 'text-anchor': 'middle', class: 'lp-tick', text: xLabels[xi] }));
    }
    content.append(xg);
    if (o.xLabel) content.append(el('text', { x: m.l + pw / 2, y: H - 4, 'text-anchor': 'middle', class: ['lp-axis-label', o.xLabel.includes('\u2423') && 'has-space-mark'], text: o.xLabel }));
    if (o.yLabel) content.append(el('text', { transform: `translate(12 ${m.t + ph / 2}) rotate(-90)`, 'text-anchor': 'middle', class: ['lp-axis-label', o.yLabel.includes('\u2423') && 'has-space-mark'], text: o.yLabel }));

    // series
    for (const s of this.series) {
      const d = this.data.get(s.id);
      const pts = this._decimate(d, X, Y, pw);
      if (!pts.length) continue;
      content.append(path(pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(''), { class: 'lp-path', stroke: s.color }));
      const last = pts[pts.length - 1];
      content.append(circle(last[0], last[1], 4, { class: 'lp-end', fill: s.color }));
    }
    if (this.empty) content.append(el('text', { x: m.l + pw / 2, y: m.t + ph / 2, 'text-anchor': 'middle', class: 'lp-empty', text: t(ui, 'ui-plot-empty') }));

    // crosshair layer and hit area stay in place; the hit area follows the plot rectangle
    const hit = this.hit;
    hit.setAttribute('x', m.l); hit.setAttribute('y', m.t); hit.setAttribute('width', pw); hit.setAttribute('height', ph);
    if (this.cross != null) this._setCross(this.cross, true);
  }

  _ensureRoot(W, H) {
    const o = this.opts;
    if (!this.svgEl) {
      const root = svg(W, H, { label: o.ariaLabel || o.yLabel || ' ', responsive: false, cls: 'lp-svg' });
      root.setAttribute('tabindex', '0');
      this.content = g({ class: 'lp-content' });
      this.crossG = g({ class: 'lp-cross', 'pointer-events': 'none' });
      this.hit = rect(0, 0, 0, 0, { fill: 'transparent', class: 'lp-hit' });
      root.append(this.content, this.crossG, this.hit);
      this.hit.addEventListener('pointermove', (e) => this._pointer(e));
      this.hit.addEventListener('pointerdown', (e) => this._pointer(e));
      this.hit.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') this._setCross(null); });
      root.addEventListener('keydown', (e) => this._key(e));
      root.addEventListener('blur', () => this._setCross(null));
      this.svgEl = root;
      this.stage.replaceChildren(root);
    }
    const root = this.svgEl;
    root.setAttribute('viewBox', `0 0 ${W} ${H}`);
    root.setAttribute('width', W);
    root.setAttribute('height', H);
    root.setAttribute('aria-label', `${o.ariaLabel || o.yLabel || ''} ${t(ui, 'ui-plot-hint')}`.trim());
    return root;
  }

  _decimate(d, X, Y, pw) {
    const n = d.xs.length;
    const pts = [];
    if (n <= pw * 2) {
      for (let i = 0; i < n; i++) if (Number.isFinite(d.ys[i])) pts.push([X(d.xs[i]), Y(d.ys[i])]);
      return pts;
    }
    // Min/max per pixel column keeps spikes visible
    const buckets = Math.max(1, Math.floor(pw));
    const per = n / buckets;
    for (let b = 0; b < buckets; b++) {
      const a = Math.floor(b * per), z = Math.min(n, Math.floor((b + 1) * per));
      let lo = a, hi = a;
      for (let i = a; i < z; i++) { if (d.ys[i] < d.ys[lo]) lo = i; if (d.ys[i] > d.ys[hi]) hi = i; }
      const idx = lo < hi ? [lo, hi] : [hi, lo];
      for (const i of lo === hi ? [lo] : idx) if (Number.isFinite(d.ys[i])) pts.push([X(d.xs[i]), Y(d.ys[i])]);
    }
    const lastI = n - 1;
    pts.push([X(d.xs[lastI]), Y(d.ys[lastI])]);
    return pts;
  }

  // ----- crosshair -----
  _nearestIndex(xs, x) {
    let lo = 0, hi = xs.length - 1;
    if (hi < 0) return -1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] < x) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && Math.abs(xs[lo - 1] - x) <= Math.abs(xs[lo] - x)) return lo - 1;
    return lo;
  }

  _pointer(e) {
    const rect0 = this.svgEl.getBoundingClientRect();
    const px = e.clientX - rect0.left;
    const xv = this.ex.x0 + ((px - this.m.l) / this.pw) * (this.ex.x1 - this.ex.x0);
    // snap to the nearest data x over all series
    let best = null;
    for (const d of this.data.values()) {
      const i = this._nearestIndex(d.xs, xv);
      if (i < 0) continue;
      const dist = Math.abs(d.xs[i] - xv);
      if (best == null || dist < best.dist) best = { dist, x: d.xs[i] };
    }
    this._setCross(best ? best.x : null);
  }

  _setCross(x, silent = false) {
    this.cross = x;
    this.crossG.replaceChildren();
    if (x == null) { if (!silent) hideTooltip(this); return; }
    const { m, ph } = this;
    const px = this.X(x);
    this.crossG.append(line(px, m.t, px, m.t + ph, { class: 'lp-crossline' }));
    const rows = [];
    for (const s of this.series) {
      const d = this.data.get(s.id);
      const i = this._nearestIndex(d.xs, x);
      if (i < 0) continue;
      rows.push({ s, y: d.ys[i], x: d.xs[i] });
      this.crossG.append(circle(this.X(d.xs[i]), this.Y(d.ys[i]), 4, { class: 'lp-dot', fill: s.color }));
    }
    const tip = h('div', { class: 'tt' },
      h('div', { class: 'tt-sub', text: `${this.opts.xLabel ? this.opts.xLabel + ' ' : ''}${this.opts.xFormat(x)}` }),
      rows.map((r) => h('div', { class: 'tt-row' },
        h('span', { class: 'lp-key', style: { '--k': r.s.color }, 'aria-hidden': 'true' }),
        h('span', { class: 'tt-value', text: this.opts.format(r.y) }),
        h('span', { class: 'tt-sub', text: r.s.label }))));
    const box = this.svgEl.getBoundingClientRect();
    showTooltipAt(box.left + px, box.top + m.t, tip, this);
  }

  _key(e) {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Escape'].includes(e.key)) return;
    e.preventDefault();
    if (e.key === 'Escape') { this._setCross(null); return; }
    const all = [...new Set([...this.data.values()].flatMap((d) => d.xs))].sort((a, b) => a - b);
    if (!all.length) return;
    let i = this.cross == null ? (e.key === 'ArrowLeft' || e.key === 'End' ? all.length - 1 : 0) : this._nearestIndex(all, this.cross);
    if (e.key === 'ArrowLeft') i = Math.max(0, i - (this.cross == null ? 0 : 1));
    else if (e.key === 'ArrowRight') i = Math.min(all.length - 1, i + (this.cross == null ? 0 : 1));
    else if (e.key === 'Home') i = 0;
    else if (e.key === 'End') i = all.length - 1;
    this._setCross(all[i]);
  }

  // ----- table view -----
  _setTable(on) {
    this.tableOn = on;
    this.tableBtn.setAttribute('aria-pressed', String(on));
    this.tableBtn.querySelector('span').textContent = t(ui, on ? 'ui-plot-chart' : 'ui-plot-table');
    this.stage.hidden = on;
    if (this.legend) this.legend.hidden = false;
    this.tableBox.hidden = !on;
    if (on) this._buildTable();
    hideTooltip(this);
  }

  _buildTable() {
    const ref = [...this.data.values()].sort((a, b) => b.xs.length - a.xs.length)[0];
    const n = ref ? ref.xs.length : 0;
    const step = Math.max(1, Math.ceil(n / 40));
    const rows = [];
    for (let i = 0; i < n; i += step) {
      const x = ref.xs[i];
      rows.push(h('tr', {}, h('th', { scope: 'row', text: this.opts.xFormat(x) }), ...this.series.map((s) => {
        const d = this.data.get(s.id);
        const j = this._nearestIndex(d.xs, x);
        return h('td', { text: j < 0 ? '–' : this.opts.format(d.ys[j]) });
      })));
    }
    this.tableBox.replaceChildren(h('table', { class: 'data-table' },
      h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: this.opts.xLabel || t(ui, 'ui-table-x') }), ...this.series.map((s) => h('th', { scope: 'col', text: s.label })))),
      h('tbody', {}, rows)));
  }
}
