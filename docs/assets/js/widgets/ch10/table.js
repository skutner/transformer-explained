// Small HTML tables of numbers for the chapter 10 widgets.

import { h } from '../../ui/util.js';
import { fx } from './format.js';

/** A matrix (or vector, as one row) as a table. data is flat, row-major; `shape` is [n] or [rows, cols]. */
export function numTable(data, shape, { digits = 2, label, caption, hit = [], strong = false } = {}) {
  const rows = shape.length === 2 ? shape[0] : 1;
  const cols = shape[shape.length - 1];
  const body = [];
  for (let i = 0; i < rows; i++) {
    const cells = [];
    for (let j = 0; j < cols; j++) {
      const v = data[i * cols + j];
      cells.push(h('td', { class: hit.includes(i * cols + j) ? 'is-hit' : null, text: fx(v, digits) }));
    }
    body.push(h('tr', {}, cells));
  }
  const table = h('table', { class: ['ch10-mat', strong && 'is-strong'], 'aria-label': label || null }, h('tbody', {}, body));
  return h('div', { class: 'ch10-tensor' }, caption ? h('div', { class: 'ch10-tensor-cap', text: caption }) : null, table);
}
