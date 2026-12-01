// A heat strip for chapter 6: one vector drawn as a block of small squares, wrapped onto as few lines as fit.
// It is the shared Heatmap with a tooltip that names the number ("dimension 5", counting from 0) instead of "row 2, column 5",
// because the lines are only a way to wrap a single list. Lines always hold the same count, so no cell is left empty.

import { Heatmap } from '../../ui/heatmap.js';
import { h } from '../../ui/util.js';

/** Signed number with the typographic minus. "−0.00" is shown as "0.00". */
export function fx(v, digits = 2) {
  if (!Number.isFinite(v)) return '–';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? '−' + s : s;
}

/**
 * The straight line "y = a·x + b" as prose and widget print it. One zero-aware rule for both: the sign of the shift is
 * the sign of the shift as it is printed, so a shift of −2e-7 reads "+ 0.00", never "− 0.00".
 */
export function lineText(slope, shift, digits = 2) {
  const printed = fx(shift, digits);
  return `y = ${fx(slope, digits)}·x ${printed.startsWith('−') ? '−' : '+'} ${printed.replace('−', '')}`;
}

export class StripHeatmap extends Heatmap {
  constructor(container, opts) {
    super(container, opts);
    this.tipLabel = opts.tipLabel || ((k) => String(k));
  }

  _tipContent([r, c]) {
    const k = r * this.opts.cols + c;
    return h('div', { class: 'tt' },
      h('div', { class: 'tt-value', text: fx(this.values[k], 3) }),
      h('div', { class: 'tt-sub', text: this.tipLabel(k) }));
  }
}

/**
 * How to wrap n numbers into `rows` lines of `cols` squares when the strip may be `width` px wide. Only divisors of n
 * are used, so the last line is as full as the others. Up to 4 lines are tried first, with squares of at least 6, then 5,
 * then 4 px; a single line is used when its squares can be at least 6 px.
 */
export function stripLayout(width, n, { maxRows = 9, maxCell = 16 } = {}) {
  const usable = Math.max(60, width - 12);
  const divisors = Array.from({ length: maxRows }, (_, i) => i + 1).filter((r) => n % r === 0);
  // few lines first (at most 4), the biggest squares that still fit; more lines only when 4 px squares do not fit
  for (const limit of [4, maxRows]) {
    for (const min of [6, 5, 4]) {
      for (const rows of divisors.filter((r) => r <= limit)) {
        const cols = n / rows;
        if (usable / cols >= min) return { rows, cols, cell: Math.min(maxCell, Math.floor(usable / cols)) };
      }
    }
  }
  const rows = divisors[divisors.length - 1];
  return { rows, cols: n / rows, cell: Math.max(4, Math.floor(usable / (n / rows))) };
}
