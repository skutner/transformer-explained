// Attention panel: one small heatmap per layer and head for a short text.

import { h } from '../../ui/util.js';
import { Heatmap } from '../../ui/heatmap.js';
import { segmented, button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { textField, note } from './ui.js';
import { marks } from './tokens.js';

const REFRESH = [0, 100, 200, 500];

export class AttentionPanel {
  /** @param {{ show: (text: string) => Promise<any>, onEvery: (n: number) => void }} deps */
  constructor(host, { show, onEvery }) {
    this.show = show;
    this.maps = [];
    this.signature = '';
    this.text = textField({ label: t(strings, 'gpt-s-att-text'), value: '', maxlength: 64 });
    this.go = button({ label: t(strings, 'gpt-s-att-go'), variant: 'primary', onClick: () => this.show(this.text.input.value) });
    this.text.input.addEventListener('keydown', (e) => { if (e.key === 'Enter') this.show(this.text.input.value); });
    this.every = segmented({
      label: t(strings, 'gpt-s-att-refresh'),
      options: REFRESH.map((n) => ({ value: n, label: t(strings, `gpt-s-every-${n}`) })),
      value: 0,
      onChange: (n) => onEvery(n),
    });
    this.caption = h('p', { class: 'gpt-note', 'aria-live': 'polite' });
    this.grid = h('div', { class: 'gpt-att-grid' });
    this.empty = note(t(strings, 'gpt-s-att-empty'), 'gpt-empty');
    host.append(note(t(strings, 'gpt-s-att-help')),
      h('div', { class: 'gpt-att-controls' }, this.text.el, this.go, this.every.el),
      this.caption, this.grid, this.empty);
  }

  reset(text) {
    this.text.input.value = text || '';
    this.clearMaps();
    this.empty.hidden = false;
    this.caption.textContent = '';
  }

  clearMaps() {
    for (const m of this.maps) m.hm.destroy();
    this.maps = [];
    this.signature = '';
    this.grid.replaceChildren();
  }

  /** New numbers for the same text update the maps in place; a different layout of heads or tokens builds them again. */
  render(msg) {
    const { tokens, maps, size, step } = msg;
    const signature = `${maps.length}x${maps[0].length}|${tokens.join('')}`;
    this.empty.hidden = true;
    this.caption.textContent = t(strings, 'gpt-s-att-at', { step: step.toLocaleString('en-US'), text: tokens.join('') });
    if (signature !== this.signature) {
      this.clearMaps();
      this.signature = signature;
      const labels = marks(tokens);
      maps.forEach((layer, l) => layer.forEach((values, hd) => {
        const host = h('div', { class: 'gpt-att-map' });
        const title = t(strings, 'gpt-s-att-head', { layer: l + 1, head: hd + 1 });
        host.append(h('h4', { class: 'gpt-att-title', text: title }));
        const box = h('div');
        host.append(box);
        this.grid.append(host);
        const hm = new Heatmap(box, {
          rows: size, cols: size, values, rowLabels: labels, colLabels: labels, min: 0, max: 1, legend: false, tools: false,
          minCell: 10, maxCell: 22, format: (v) => v.toFixed(3), ariaLabel: t(strings, 'gpt-s-att-aria', { layer: l + 1, head: hd + 1 }),
        });
        this.maps.push({ hm, host });
      }));
    } else {
      let i = 0;
      for (const layer of maps) for (const values of layer) this.maps[i++].hm.update(values, { min: 0, max: 1 });
    }
  }

  destroy() { this.clearMaps(); }
}
