// Parameters panel: every table of numbers of the model, with a heatmap of the one you choose.

import { h, fmtInt } from '../../ui/util.js';
import { Heatmap } from '../../ui/heatmap.js';
import { button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { note, setButtonLabel } from './ui.js';
import { listParameters, tableStats, asMatrix } from './model-view.js';

const MAX_ROWS = 160; // a taller table is shown with every k-th row

export class ParamsPanel {
  /** @param {{ refresh: () => Promise<any> }} deps */
  constructor(host, { refresh }) {
    this.view = null;
    this.rows = [];
    this.selected = null;
    this.hm = null;
    this.hmKey = '';
    this.go = button({ label: t(strings, 'gpt-s-params-refresh'), onClick: () => refresh() });
    this.total = h('p', { class: 'gpt-note', role: 'status', 'aria-live': 'polite' });
    this.list = h('div', { class: 'gpt-params-list', role: 'group', 'aria-label': t(strings, 'gpt-s-params-list') });
    this.title = h('h4', { class: 'gpt-sub-title' });
    this.stats = h('p', { class: 'gpt-note' });
    this.hmHost = h('div', { class: 'gpt-params-map' });
    this.empty = note(t(strings, 'gpt-s-params-empty'), 'gpt-empty');
    this.help = note(t(strings, 'gpt-s-params-help'));
    this.sel = null; // what the detail shows: { row, stats, k } (k: every k-th row is drawn, or 0)
    this.detail = h('div', { class: 'gpt-params-detail', hidden: true }, this.title, this.stats, this.hmHost);
    host.append(this.help, h('div', { class: 'gpt-row' }, this.go), this.total, this.empty,
      h('div', { class: 'gpt-params' }, this.list, this.detail));
  }

  reset() {
    this.view = null;
    this.rows = [];
    this.selected = null;
    this.sel = null;
    this.list.replaceChildren();
    this.listKey = '';
    this.detail.hidden = true;
    this.total.textContent = '';
    this.empty.hidden = false;
    this.hm?.destroy();
    this.hm = null;
    this.hmKey = '';
  }

  show(view) {
    this.view = view;
    this.rows = listParameters(view.model);
    this.empty.hidden = true;
    const key = this.rows.map((r) => `${r.name}:${r.shape.join('x')}`).join('|');
    const same = key === this.listKey; // the same tables as before: keep the buttons, so a focused one stays focused
    if (!same) {
      this.listKey = key;
      this.list.replaceChildren(h('div', { class: 'gpt-param-head', 'aria-hidden': 'true' }, h('span'), h('span'), h('span', { class: 'gpt-num' })));
      this._head();
      for (const r of this.rows) {
        const b = h('button', {
          type: 'button', class: 'gpt-param-row', 'aria-pressed': 'false', 'data-name': r.name,
          'aria-label': this._rowLabel(r),
        }, h('span', { class: 'gpt-param-name', text: r.name }), h('span', { class: 'gpt-param-shape', text: r.shape.join('×') }), h('span', { class: 'gpt-num', text: fmtInt(r.count) }));
        b.addEventListener('click', () => this.select(r.name));
        this.list.append(b);
      }
    }
    this._total();
    this.select(this.selected && this.rows.some((r) => r.name === this.selected) ? this.selected : this.rows[0].name);
  }

  select(name) {
    const row = this.rows.find((r) => r.name === name);
    if (!row) return;
    this.selected = name;
    for (const b of this.list.querySelectorAll('.gpt-param-row')) b.setAttribute('aria-pressed', String(b.dataset.name === name));
    this.detail.hidden = false;
    let { rows, cols } = asMatrix(row.shape);
    let values = row.tensor.data;
    let k = 0;
    if (rows > MAX_ROWS) {
      k = Math.ceil(rows / MAX_ROWS);
      const keep = [];
      for (let r = 0; r < rows; r += k) keep.push(r);
      const out = new Float32Array(keep.length * cols);
      keep.forEach((r, i) => out.set(values.subarray(r * cols, (r + 1) * cols), i * cols));
      values = out;
      rows = keep.length;
    }
    this.sel = { row, stats: tableStats(row.tensor.data), k };
    this._detailText();
    const key = `${name}|${rows}x${cols}`;
    if (this.hm && this.hmKey === key) this.hm.update(values);
    else {
      this.hm?.destroy();
      this.hmKey = key;
      this.hm = new Heatmap(this.hmHost, {
        rows, cols, values, diverging: true, minCell: 4, maxCell: 22, legend: true, tools: true,
        format: (v) => v.toFixed(4), ariaLabel: this._mapLabel(),
      });
    }
  }

  _rowLabel(r) { return t(strings, 'gpt-s-params-sel', { name: r.name, shape: r.shape.join('×') }); }

  _mapLabel() { return this.sel ? t(strings, 'gpt-s-params-aria', { name: this.sel.row.name }) : ''; }

  _head() {
    const head = this.list.querySelector('.gpt-param-head');
    if (!head) return;
    const [name, shape, count] = head.children;
    name.textContent = t(strings, 'gpt-s-params-name');
    shape.textContent = t(strings, 'gpt-s-params-shape');
    count.textContent = t(strings, 'gpt-s-params-count');
  }

  _total() {
    if (!this.view) { this.total.textContent = ''; return; }
    const count = this.rows.reduce((n, r) => n + r.count, 0);
    this.total.textContent = t(strings, 'gpt-s-params-total', { n: fmtInt(count), m: this.rows.length, step: fmtInt(this.view.step) });
  }

  _detailText() {
    const { row, stats: s, k } = this.sel;
    this.title.textContent = this._rowLabel(row);
    this.stats.textContent = t(strings, 'gpt-s-params-stats', { mean: s.mean.toFixed(4), std: s.std.toFixed(4), max: s.max.toFixed(3) })
      + (k ? ` ${t(strings, 'gpt-s-params-down', { k })}` : '');
  }

  /** Language change: the button, notes, list header, row labels, total and the chosen table's text, in place. The list buttons (and their focus) and the heatmap stay. */
  relabel() {
    setButtonLabel(this.go, t(strings, 'gpt-s-params-refresh'));
    this.list.setAttribute('aria-label', t(strings, 'gpt-s-params-list'));
    this.help.textContent = t(strings, 'gpt-s-params-help');
    this.empty.textContent = t(strings, 'gpt-s-params-empty');
    this._head();
    for (const b of this.list.querySelectorAll('.gpt-param-row')) {
      const r = this.rows.find((x) => x.name === b.dataset.name);
      if (r) b.setAttribute('aria-label', this._rowLabel(r));
    }
    this._total();
    if (this.sel) {
      this._detailText();
      this.hm?.setOptions({ ariaLabel: this._mapLabel() });
    }
  }

  destroy() { this.hm?.destroy(); }
}
