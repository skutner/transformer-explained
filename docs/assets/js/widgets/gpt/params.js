// Parameters panel: every table of numbers of the model, with a heatmap of the one you choose.

import { h } from '../../ui/util.js';
import { Heatmap } from '../../ui/heatmap.js';
import { button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { note } from './ui.js';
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
    this.detail = h('div', { class: 'gpt-params-detail', hidden: true }, this.title, this.stats, this.hmHost);
    host.append(note(t(strings, 'gpt-s-params-help')), h('div', { class: 'gpt-row' }, this.go), this.total, this.empty,
      h('div', { class: 'gpt-params' }, this.list, this.detail));
  }

  reset() {
    this.view = null;
    this.rows = [];
    this.selected = null;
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
      this.list.replaceChildren(h('div', { class: 'gpt-param-head', 'aria-hidden': 'true' },
        h('span', { text: t(strings, 'gpt-s-params-name') }), h('span', { text: t(strings, 'gpt-s-params-shape') }), h('span', { class: 'gpt-num', text: t(strings, 'gpt-s-params-count') })));
      for (const r of this.rows) {
        const b = h('button', {
          type: 'button', class: 'gpt-param-row', 'aria-pressed': 'false', 'data-name': r.name,
          'aria-label': t(strings, 'gpt-s-params-sel', { name: r.name, shape: r.shape.join('×') }),
        }, h('span', { class: 'gpt-param-name', text: r.name }), h('span', { class: 'gpt-param-shape', text: r.shape.join('×') }), h('span', { class: 'gpt-num', text: r.count.toLocaleString('en-US') }));
        b.addEventListener('click', () => this.select(r.name));
        this.list.append(b);
      }
    }
    const count = this.rows.reduce((n, r) => n + r.count, 0);
    this.total.textContent = t(strings, 'gpt-s-params-total', { n: count.toLocaleString('en-US'), m: this.rows.length, step: view.step.toLocaleString('en-US') });
    this.select(this.selected && this.rows.some((r) => r.name === this.selected) ? this.selected : this.rows[0].name);
  }

  select(name) {
    const row = this.rows.find((r) => r.name === name);
    if (!row) return;
    this.selected = name;
    for (const b of this.list.querySelectorAll('.gpt-param-row')) b.setAttribute('aria-pressed', String(b.dataset.name === name));
    this.detail.hidden = false;
    this.title.textContent = t(strings, 'gpt-s-params-sel', { name, shape: row.shape.join('×') });
    const s = tableStats(row.tensor.data);
    this.stats.textContent = t(strings, 'gpt-s-params-stats', { mean: s.mean.toFixed(4), std: s.std.toFixed(4), max: s.max.toFixed(3) });
    let { rows, cols } = asMatrix(row.shape);
    let values = row.tensor.data;
    let note_ = '';
    if (rows > MAX_ROWS) {
      const k = Math.ceil(rows / MAX_ROWS);
      const keep = [];
      for (let r = 0; r < rows; r += k) keep.push(r);
      const out = new Float32Array(keep.length * cols);
      keep.forEach((r, i) => out.set(values.subarray(r * cols, (r + 1) * cols), i * cols));
      values = out;
      rows = keep.length;
      note_ = ` ${t(strings, 'gpt-s-params-down', { k })}`;
    }
    this.stats.textContent += note_;
    const key = `${name}|${rows}x${cols}`;
    if (this.hm && this.hmKey === key) this.hm.update(values);
    else {
      this.hm?.destroy();
      this.hmKey = key;
      this.hm = new Heatmap(this.hmHost, {
        rows, cols, values, diverging: true, minCell: 4, maxCell: 22, legend: true, tools: true,
        format: (v) => v.toFixed(4), ariaLabel: t(strings, 'gpt-s-params-aria', { name }),
      });
    }
  }

  destroy() { this.hm?.destroy(); }
}
