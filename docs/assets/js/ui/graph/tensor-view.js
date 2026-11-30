// A tensor shown as a table of colored cells with every number visible: a Heatmap sized so the numbers fit (the
// matrix scrolls sideways inside its own box when it is wider than the screen). Used by the graph view's detail panel
// and by the toy page.

import { h } from '../util.js';
import { Heatmap } from '../heatmap.js';
import { matrixDims, rowIndex } from './tape.js';

/** Decimals that give a matrix about three significant digits for its largest value. */
export function decimalsFor(absMax) {
  if (!(absMax > 0)) return 2;
  if (absMax >= 100) return 1;
  if (absMax >= 10) return 2;
  if (absMax >= 0.1) return 3;
  if (absMax >= 0.01) return 4;
  if (absMax >= 0.001) return 5;
  return 6;
}

/** Number formatter for one matrix: a fixed number of decimals, a real minus sign, "−∞" for masked cells. */
export function formatterFor(data) {
  let absMax = 0;
  for (let i = 0; i < data.length; i++) if (Number.isFinite(data[i]) && Math.abs(data[i]) > absMax) absMax = Math.abs(data[i]);
  const d = decimalsFor(absMax);
  return (v) => {
    if (v === -Infinity) return '−∞';
    if (v === Infinity) return '∞';
    if (!Number.isFinite(v)) return '–';
    return v.toFixed(d).replace('-', '−');
  };
}

/** Default row labels: the leading indexes, e.g. "0 1 2"; none for vectors and scalars. */
export function defaultRowLabels(shape) {
  const { rows } = matrixDims(shape);
  if (shape.length <= 1) return null;
  if (shape.length === 2) return Array.from({ length: rows }, (_, r) => String(r));
  return Array.from({ length: rows }, (_, r) => rowIndex(shape, r).join(' '));
}

/**
 * Draws `data` (flat, row-major) with `shape` into `container`.
 * @param {HTMLElement} container
 * @param {{ data: ArrayLike<number>, shape: number[], rowLabels?: string[] | null, colLabels?: string[] | null,
 *   diverging?: boolean, ariaLabel?: string, numbers?: boolean, tools?: boolean }} spec
 * @returns {Heatmap}
 */
export function mountTensor(container, { data, shape, rowLabels, colLabels, diverging = true, ariaLabel = '', numbers = true, tools = true }) {
  const { rows, cols } = matrixDims(shape);
  const format = formatterFor(data);
  const rl = rowLabels === undefined ? defaultRowLabels(shape) : rowLabels;
  let widest = 0;
  for (let i = 0; i < data.length; i++) widest = Math.max(widest, format(data[i]).length);
  const wantNumbers = numbers && rows * cols <= 512;
  // 7.4 px per character of the 12 px monospace font, plus padding; the heatmap needs the text plus 6 px to fit
  const minCell = wantNumbers ? Math.max(24, Math.ceil(widest * 7.4 + 10)) : 16;
  const hm = new Heatmap(container, {
    rows, cols, values: data, rowLabels: rl, colLabels: colLabels || (cols > 1 ? Array.from({ length: cols }, (_, i) => String(i)) : null),
    diverging, format, ariaLabel, showNumbers: wantNumbers, minCell, maxCell: Math.max(64, minCell), legend: true, tools,
  });
  // If the numbers still do not fit (very wide labels, huge matrices), show the table twin, which always has them.
  if (wantNumbers && !hm.numbersFit && !hm.tableOn) hm.tableBtn.click();
  return hm;
}

/** One titled block: a caption line and a tensor table. Returns { el, heatmap }. */
export function tensorBlock({ title, note, ...spec }) {
  const body = h('div', { class: 'gv-tensor-body' });
  const el = h('section', { class: 'gv-tensor' },
    h('h3', { class: 'gv-tensor-title', text: title }),
    note ? h('p', { class: 'gv-tensor-note', text: note }) : null,
    body);
  const heatmap = mountTensor(body, spec);
  return { el, heatmap };
}
