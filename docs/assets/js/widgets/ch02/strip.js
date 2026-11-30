// A heat strip: one vector drawn as a row of squares (a diverging color per number), wrapped onto two lines on
// narrow screens. It is the shared Heatmap with a tooltip that names the number ("number 5 of 64") instead of
// "row 2, column 5", because the wrapped second line is not a second row of data.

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
    // A strip is one or two squares tall, far under the 44 pt a focusable control needs on touch screens. It stays
    // readable by hover and tap; its numbers are also available as a table (lookup widget) or in the dot product.
    this.canvas.setAttribute('tabindex', '-1');
  }

  // Heatmap calls this for hover, tap and keyboard focus (and for its screen-reader text).
  _tipContent([r, c]) {
    const k = r * this.opts.cols + c;
    const v = this.values[k];
    return h('div', { class: 'tt' },
      h('div', { class: 'tt-value', text: fx(v) }),
      h('div', { class: 'tt-sub', text: this.tipLabel(k + 1) }));
  }
}

/** How many squares per line fit: one line of all numbers when there is room, two lines otherwise. */
export function stripLayout(width, n) {
  const oneLine = width >= n * 8.5 + 20;
  return oneLine ? { cols: n, rows: 1 } : { cols: Math.ceil(n / 2), rows: 2 };
}
