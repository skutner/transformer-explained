// Heatmap on a canvas (sharp at any devicePixelRatio). Sequential or diverging color, hover/tap/keyboard readout,
// optional numbers in cells, a scale legend, and a table view for every heatmap (the accessible twin).
//
//   const hm = new Heatmap(container, { rows, cols, values, rowLabels, colLabels, diverging, format, showNumbers });
//   hm.update(newValues);            // same shape
//   hm.setOptions({ showNumbers: true });
//
// `values` is a flat row-major array (or an array of rows). NaN and +-Infinity are drawn as "masked" cells
// (for example the future positions of a causal mask).

import { h, cssVar, makeRamp, contrastRatio, parseHex, rgbCss, onResize, onThemeChange, onDprChange, formatNumber, uid } from './util.js';
import { showTooltipAt, hideTooltip } from './tooltip.js';
import { icon } from './icons.js';
import { t, onLangChange } from './i18n.js';
import ui from '../i18n/components.js';

const LABEL_FONT = '12px system-ui, -apple-system, "Segoe UI", sans-serif';
const NUM_FONT = '12px ui-monospace, "SF Mono", Menlo, Consolas, monospace';

const SPACE_MARK = '\u2423'; // ␣: the system sans fonts draw it as a flat double underscore in Chrome, so labels with it use the mono font
const labelFont = (s) => (String(s).includes(SPACE_MARK) ? NUM_FONT : LABEL_FONT);

function flatten(values, rows, cols) {
  if (Array.isArray(values) && values.length && (Array.isArray(values[0]) || ArrayBuffer.isView(values[0]))) {
    const out = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[r * cols + c] = values[r][c];
    return out;
  }
  return values;
}

export class Heatmap {
  constructor(container, opts = {}) {
    this.container = container;
    this.opts = {
      rows: 1, cols: 1, values: [], rowLabels: null, colLabels: null, diverging: false, format: (v) => formatNumber(v, 2),
      showNumbers: false, min: null, max: null, minCell: 16, maxCell: 64, legend: true, tools: true, ariaLabel: '',
      // focusable: false takes the canvas out of the Tab order (for thin strips that have a table view or another
      // keyboard path); values then come from hover, tap and the table.
      focusable: true, ...opts,
    };
    this.values = flatten(this.opts.values, this.opts.rows, this.opts.cols);
    this.hover = null;     // [r, c] under the pointer
    this.focusCell = null; // [r, c] with the keyboard
    this.pinned = null;    // [r, c] chosen by a tap
    this.tableOn = false;
    this.id = uid('hm');
    this._build();
    this._stops = [onResize(this.scroller, () => this._layout()), onThemeChange(() => this._layout()), onDprChange(() => this._layout()), onLangChange(() => this._relabel())];
    this._layout();
  }

  _build() {
    const o = this.opts;
    this.canvas = h('canvas', { class: 'hm-canvas', tabindex: o.focusable ? '0' : '-1', role: 'img' });
    this.scroller = h('div', { class: 'hm-scroll scroll-x' }, this.canvas);
    this.live = h('div', { class: 'visually-hidden', 'aria-live': 'polite' });
    this.tableBox = h('div', { class: 'hm-table scroll-x', hidden: true });
    this.numBtn = h('button', { type: 'button', class: 'btn btn-small', 'aria-pressed': 'false' }, h('span', { text: t(ui, 'ui-heatmap-numbers') }));
    this.tableBtn = h('button', { type: 'button', class: 'btn btn-small', 'aria-pressed': 'false' }, icon('table', { size: 16 }), h('span', { text: t(ui, 'ui-heatmap-table') }));
    this.tools = h('div', { class: 'hm-tools', hidden: !o.tools }, this.numBtn, this.tableBtn);
    this.el = h('div', { class: 'heatmap' }, this.scroller, this.tableBox, this.tools, this.live);
    this.container.append(this.el);

    this.numBtn.addEventListener('click', () => this.setOptions({ showNumbers: !this.opts.showNumbers }));
    this.tableBtn.addEventListener('click', () => this._setTable(!this.tableOn));

    const c = this.canvas;
    c.addEventListener('pointermove', (e) => {
      if (e.pointerType === 'touch') return;
      const cell = this._cellAt(e);
      this._setHover(cell, e.clientX, e.clientY);
    });
    c.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') { this._setHover(null); } });
    c.addEventListener('pointerup', (e) => {
      if (e.pointerType !== 'touch') return;
      const cell = this._cellAt(e);
      const same = cell && this.pinned && cell[0] === this.pinned[0] && cell[1] === this.pinned[1];
      this.pinned = same ? null : cell;
      if (this.pinned) this._showTip(this.pinned, e.clientX, e.clientY); else hideTooltip(this);
      this._draw();
    });
    document.addEventListener('pointerdown', this._docDown = (e) => {
      if (this.pinned && !this.canvas.contains(e.target) && e.target !== this.canvas) { this.pinned = null; hideTooltip(this); this._draw(); }
    }, true);
    c.addEventListener('keydown', (e) => this._key(e));
    c.addEventListener('focus', () => {
      if (!this.focusCell && c.matches(':focus-visible')) this.focusCell = [0, 0];
      this._announce(); this._draw();
    });
    c.addEventListener('blur', () => { this.focusCell = null; hideTooltip(this); this._draw(); });
  }

  setOptions(partial) {
    Object.assign(this.opts, partial);
    if ('values' in partial) this.values = flatten(partial.values, this.opts.rows, this.opts.cols);
    if ('rowLabels' in partial || 'colLabels' in partial || 'format' in partial) this._needTable = true;
    if ('showNumbers' in partial) this.numBtn.setAttribute('aria-pressed', String(!!this.opts.showNumbers));
    this._layout();
    if (this.tableOn && this._needTable) this._buildTable();
    this._needTable = false;
  }

  /** Language change: button labels, the "too small" note, the canvas label and any open tooltip. State (table view, numbers, hover) stays. */
  _relabel() {
    this.numBtn.querySelector('span').textContent = t(ui, 'ui-heatmap-numbers');
    this.tableBtn.querySelector('span').textContent = t(ui, this.tableOn ? 'ui-heatmap-chart' : 'ui-heatmap-table');
    this._layout(); // title of the numbers button and the canvas aria-label
    const cell = this.hover || this.focusCell || this.pinned;
    if (cell) { this._showTip(cell); this._announce(); }
  }

  update(values, range = {}) {
    this.values = flatten(values, this.opts.rows, this.opts.cols);
    if ('min' in range) this.opts.min = range.min;
    if ('max' in range) this.opts.max = range.max;
    this._scan();
    this._draw();
    if (this.tableOn) this._buildTable();
    if (this.hover || this.focusCell || this.pinned) this._showTip(this.hover || this.focusCell || this.pinned);
  }

  destroy() {
    for (const s of this._stops) s();
    document.removeEventListener('pointerdown', this._docDown, true);
    hideTooltip(this);
    this.el.remove();
  }

  // ----- data scan and colors -----
  _scan() {
    const o = this.opts;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < this.values.length; i++) {
      const v = this.values[i];
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (lo === Infinity) { lo = 0; hi = 1; }
    if (o.diverging) {
      const m = Math.max(Math.abs(o.min ?? lo), Math.abs(o.max ?? hi)) || 1;
      this.lo = -m; this.hi = m;
    } else {
      this.lo = o.min ?? lo;
      this.hi = o.max ?? hi;
      if (this.hi === this.lo) this.hi = this.lo + 1;
    }
  }

  _colors() {
    const names = this.opts.diverging ? [0, 1, 2, 3, 4, 5, 6].map((i) => `--div-${i}`) : [0, 1, 2, 3, 4, 5, 6].map((i) => `--seq-${i}`);
    this.ramp = makeRamp(names.map((n) => cssVar(n)));
    this.masked = parseHex(cssVar('--masked'));
    this.ink = cssVar('--ink');
    this.inkMuted = cssVar('--ink-2');
    this.hatch = cssVar('--axis');
    this.surface = cssVar('--surface');
    this.focusColor = cssVar('--focus');
    this.dark = parseHex('#0b0b0b');
    this.light = parseHex('#ffffff');
  }

  _rgb(v) {
    if (!Number.isFinite(v)) return this.masked;
    return this.ramp((v - this.lo) / (this.hi - this.lo));
  }

  // ----- layout -----
  _layout() {
    const o = this.opts;
    this._colors();
    this._scan();
    const ctx = this.canvas.getContext('2d');
    ctx.font = LABEL_FONT;
    const avail = Math.max(120, this.scroller.clientWidth || this.container.clientWidth || 300);
    const rl = o.rowLabels, cl = o.colLabels;
    const maxW = (arr) => (arr ? Math.min(120, Math.ceil(Math.max(...arr.map((s) => { ctx.font = labelFont(s); return ctx.measureText(String(s)).width; })))) : 0);
    this.left = rl ? maxW(rl) + 10 : 4;
    const cw = maxW(cl);
    ctx.font = LABEL_FONT;
    const rightPad = 6;
    let cell = Math.floor((avail - this.left - rightPad) / o.cols);
    cell = Math.max(o.minCell, Math.min(o.maxCell, cell));
    this.cell = cell;
    this.rotate = !!cl && cw + 6 > cell;
    this.top = cl ? (this.rotate ? Math.min(100, cw + 10) : 22) : 4;
    this.gridW = cell * o.cols;
    this.gridH = cell * o.rows;
    this.legendH = o.legend ? 40 : 0;
    this.W = this.left + this.gridW + rightPad;
    this.H = this.top + this.gridH + (o.legend ? 10 + this.legendH - 10 : 4);
    // numbers fit?
    const sample = Math.max(...[...this.values].filter(Number.isFinite).map((v) => ctx.measureText(o.format(v)).width), 0);
    ctx.font = NUM_FONT;
    const sampleMono = Math.max(...[...this.values].filter(Number.isFinite).map((v) => ctx.measureText(o.format(v)).width), 0);
    this.numbersFit = Math.max(sample, sampleMono) + 6 <= cell && cell >= 20;
    // Numbers do not fit at this width: hide the button instead of leaving a greyed-out one with no visible reason
    // (a title is not shown on touch); it comes back when the matrix gets wider. The table view still gives every number.
    this.numBtn.hidden = !this.numbersFit;
    this.numBtn.title = '';
    this.numBtn.setAttribute('aria-pressed', String(!!o.showNumbers && this.numbersFit));
    this.canvas.setAttribute('aria-label', `${o.ariaLabel || ''} ${t(ui, 'ui-heatmap-hint')}`.trim());

    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.ceil(this.W * dpr);
    this.canvas.height = Math.ceil(this.H * dpr);
    this.canvas.style.width = `${this.W}px`;
    this.canvas.style.height = `${this.H}px`;
    this.dpr = dpr;
    this._draw();
  }

  // ----- drawing -----
  _draw() {
    const o = this.opts;
    const ctx = this.canvas.getContext('2d');
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    const { cell, left, top } = this;
    const gap = cell >= 28 ? 2 : 1;
    const showNums = o.showNumbers && this.numbersFit;

    // labels
    ctx.font = LABEL_FONT;
    ctx.fillStyle = this.inkMuted;
    ctx.textBaseline = 'middle';
    if (o.rowLabels) {
      ctx.textAlign = 'right';
      for (let r = 0; r < o.rows; r++) {
        const txt = String(o.rowLabels[r] ?? '');
        ctx.font = labelFont(txt);
        ctx.fillText(this._clip(ctx, txt, left - 10), left - 6, top + r * cell + cell / 2);
      }
    }
    if (o.colLabels) {
      for (let c = 0; c < o.cols; c++) {
        const x = left + c * cell + cell / 2;
        ctx.font = labelFont(o.colLabels[c] ?? '');
        if (this.rotate) {
          ctx.save();
          ctx.translate(x, top - 6);
          ctx.rotate(-Math.PI / 2);
          ctx.textAlign = 'left';
          ctx.fillText(this._clip(ctx, String(o.colLabels[c] ?? ''), top - 10), 0, 0);
          ctx.restore();
        } else {
          ctx.textAlign = 'center';
          ctx.fillText(this._clip(ctx, String(o.colLabels[c] ?? ''), cell), x, top - 11);
        }
      }
    }

    // cells
    ctx.textAlign = 'center';
    ctx.font = NUM_FONT;
    for (let r = 0; r < o.rows; r++) {
      for (let c = 0; c < o.cols; c++) {
        const v = this.values[r * o.cols + c];
        const rgb = this._rgb(v);
        const x = left + c * cell, y = top + r * cell;
        ctx.fillStyle = rgbCss(rgb);
        ctx.fillRect(x + gap / 2, y + gap / 2, cell - gap, cell - gap);
        if (!Number.isFinite(v)) this._hatch(ctx, x + gap / 2, y + gap / 2, cell - gap);
        if (showNums) {
          const txt = Number.isFinite(v) ? o.format(v) : (v === -Infinity ? '−∞' : v === Infinity ? '∞' : '–');
          ctx.fillStyle = contrastRatio(rgb, this.dark) >= contrastRatio(rgb, this.light) ? '#0b0b0b' : '#ffffff';
          ctx.fillText(txt, x + cell / 2, y + cell / 2 + 0.5);
        }
      }
    }

    // hover, pinned, focus outlines
    const outline = (cellRC, color, width) => {
      if (!cellRC) return;
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.strokeRect(left + cellRC[1] * cell + width / 2, top + cellRC[0] * cell + width / 2, cell - width, cell - width);
    };
    outline(this.pinned, this.ink, 2);
    outline(this.hover, this.ink, 2);
    if (this.focusCell) outline(this.focusCell, this.focusColor, 3);

    // scale legend
    if (o.legend) {
      const ly = top + this.gridH + 12;
      const lw = Math.min(Math.max(120, this.gridW), 260);
      const grad = ctx.createLinearGradient(left, 0, left + lw, 0);
      for (let i = 0; i <= 16; i++) grad.addColorStop(i / 16, rgbCss(this.ramp(i / 16)));
      ctx.fillStyle = grad;
      ctx.fillRect(left, ly, lw, 8);
      ctx.fillStyle = this.inkMuted;
      ctx.font = LABEL_FONT;
      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.fillText(o.format(this.lo), left, ly + 11);
      ctx.textAlign = 'right';
      ctx.fillText(o.format(this.hi), left + lw, ly + 11);
      if (o.diverging) { ctx.textAlign = 'center'; ctx.fillText('0', left + lw / 2, ly + 11); }
    }
  }

  /** Masked (no value) cells get 45-degree hairlines so they never read as a low or zero value on the color scale. */
  _hatch(ctx, x, y, size) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, size, size);
    ctx.clip();
    ctx.strokeStyle = this.hatch;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = -size; k < size; k += 7) { ctx.moveTo(x + k, y + size); ctx.lineTo(x + k + size, y); }
    ctx.stroke();
    ctx.restore();
  }

  _clip(ctx, s, maxW) {
    if (ctx.measureText(s).width <= maxW) return s;
    while (s.length > 1 && ctx.measureText(s + '…').width > maxW) s = s.slice(0, -1);
    return s + '…';
  }

  // ----- interaction -----
  _cellAt(e) {
    const rect = this.canvas.getBoundingClientRect();
    const x = e.clientX - rect.left - this.left, y = e.clientY - rect.top - this.top;
    const c = Math.floor(x / this.cell), r = Math.floor(y / this.cell);
    if (x < 0 || y < 0 || r < 0 || c < 0 || r >= this.opts.rows || c >= this.opts.cols) return null;
    return [r, c];
  }

  _tipContent([r, c]) {
    const o = this.opts;
    const v = this.values[r * o.cols + c];
    const where = `${o.rowLabels ? o.rowLabels[r] : ''}${o.rowLabels && o.colLabels ? ' × ' : ''}${o.colLabels ? o.colLabels[c] : ''}`
      || t(ui, 'ui-heatmap-cell', { row: r, col: c }); // indexes count from 0 (DEVELOPMENT.md section 8)
    const valueText = Number.isFinite(v) ? o.format(v) : (v === -Infinity ? '−∞' : v === Infinity ? '∞' : '–');
    return h('div', { class: 'tt' },
      h('div', { class: 'tt-value', text: valueText }),
      h('div', { class: 'tt-sub', text: Number.isFinite(v) ? where : `${where}: ${t(ui, 'ui-heatmap-masked')}` }));
  }

  _showTip(cellRC, x, y) {
    const rect = this.canvas.getBoundingClientRect();
    const cx = x ?? rect.left + this.left + cellRC[1] * this.cell + this.cell / 2;
    const cy = y == null ? rect.top + this.top + cellRC[0] * this.cell : y - 6;
    showTooltipAt(cx, cy, this._tipContent(cellRC), this);
  }

  _setHover(cell, x, y) {
    const same = (!cell && !this.hover) || (cell && this.hover && cell[0] === this.hover[0] && cell[1] === this.hover[1]);
    if (!same) { this.hover = cell; this._draw(); }
    if (cell) this._showTip(cell, x, y); else if (!this.pinned) hideTooltip(this);
  }

  _key(e) {
    const o = this.opts;
    let [r, c] = this.focusCell || [0, 0];
    const k = e.key;
    if (k === 'ArrowRight') c = Math.min(o.cols - 1, c + 1);
    else if (k === 'ArrowLeft') c = Math.max(0, c - 1);
    else if (k === 'ArrowDown') r = Math.min(o.rows - 1, r + 1);
    else if (k === 'ArrowUp') r = Math.max(0, r - 1);
    else if (k === 'Home') c = 0;
    else if (k === 'End') c = o.cols - 1;
    else if (k === 'Escape') { hideTooltip(this); return; }
    else return;
    e.preventDefault();
    this.focusCell = [r, c];
    this._draw();
    this._showTip(this.focusCell);
    this._announce();
  }

  _announce() {
    if (!this.focusCell) return;
    const n = this._tipContent(this.focusCell);
    this.live.textContent = `${n.querySelector('.tt-value').textContent}, ${n.querySelector('.tt-sub').textContent}`;
  }

  // ----- table view (the accessible twin) -----
  _setTable(on) {
    this.tableOn = on;
    this.tableBtn.setAttribute('aria-pressed', String(on));
    this.tableBtn.querySelector('span').textContent = t(ui, on ? 'ui-heatmap-chart' : 'ui-heatmap-table');
    this.scroller.hidden = on;
    this.tableBox.hidden = !on;
    if (on) this._buildTable();
    hideTooltip(this);
  }

  _buildTable() {
    const o = this.opts;
    const head = h('tr', {}, h('td', {}), ...Array.from({ length: o.cols }, (_, c) => h('th', { scope: 'col', text: (o.tableColLabels || o.colLabels) ? String((o.tableColLabels || o.colLabels)[c]) : String(c) })));
    const body = Array.from({ length: o.rows }, (_, r) => h('tr', {},
      h('th', { scope: 'row', text: (o.tableRowLabels || o.rowLabels) ? String((o.tableRowLabels || o.rowLabels)[r]) : String(r) }),
      ...Array.from({ length: o.cols }, (_, c) => {
        const v = this.values[r * o.cols + c];
        return h('td', { text: Number.isFinite(v) ? o.format(v) : (v === -Infinity ? '−∞' : '–') });
      })));
    this.tableBox.replaceChildren(h('table', { class: 'data-table' }, h('thead', {}, head), h('tbody', {}, body)));
  }
}
