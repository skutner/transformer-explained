// A heat strip: one vector drawn as a row of squares (a diverging color per number), wrapped onto two lines on
// narrow screens. It is the shared Heatmap with a tooltip that names the number ("number 5 of 64") instead of
// "row 2, column 5", because the wrapped second line is not a second row of data. Numbers are counted from 0, like dimensions everywhere on the site.

import { Heatmap } from '../../ui/heatmap.js';
import { h } from '../../ui/util.js';

/** Signed number with the typographic minus, two decimals. "−0.00" is shown as "0.00". */
export function fx(v, digits = 2) {
  if (!Number.isFinite(v)) return '–';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? '−' + s : s;
}

export class StripHeatmap extends Heatmap {
  constructor(container, opts) {
    super(container, opts);
    this.tipLabel = opts.tipLabel || ((k) => String(k));
  }

  // Heatmap calls this for hover, tap and keyboard focus (and for its screen-reader text).
  _tipContent([r, c]) {
    const k = r * this.opts.cols + c;
    const v = this.values[k];
    return h('div', { class: 'tt' },
      h('div', { class: 'tt-value', text: fx(v) }),
      h('div', { class: 'tt-sub', text: this.tipLabel(k) }));
  }
}

/**
 * Row and column labels for the table view of a strip that is wrapped into `rows` lines of `cols` numbers: each row says
 * which dimensions it holds ("dimensions 16–31") and each column is the step from the start of its row ("+8"), so a
 * reader of the table finds dimension 24 as row "16–31", column "+8". A single line is just 0 … n−1.
 */
export function stripLabels(rows, cols, rowText) {
  return {
    // For the table view only (tableRowLabels/tableColLabels in ui/heatmap.js): drawn on the canvas they would need a
    // gutter the strip layout does not leave, and the strip would no longer fit a 320 px phone.
    tableRowLabels: Array.from({ length: rows }, (_, r) => rowText(r * cols, (r + 1) * cols - 1)),
    tableColLabels: Array.from({ length: cols }, (_, c) => (rows > 1 ? `+${c}` : String(c))),
  };
}

/** How many squares per line fit: one line of all numbers when there is room, two lines otherwise. */
export function stripLayout(width, n) {
  const oneLine = width >= n * 8.5 + 20;
  return oneLine ? { cols: n, rows: 1 } : { cols: Math.ceil(n / 2), rows: 2 };
}
