// Attention panel: one small heatmap per layer and head for a short text.

import { h, fmtInt } from '../../ui/util.js';
import { Heatmap } from '../../ui/heatmap.js';
import { segmented, button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { textField, note, setButtonLabel } from './ui.js';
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
    this.help = note(t(strings, 'gpt-s-att-help'));
    this.shown = null; // the step and tokens of the maps on screen, for the caption
    host.append(this.help,
      h('div', { class: 'gpt-att-controls' }, this.text.el, this.go, this.every.el),
      this.caption, this.grid, this.empty);
  }

  reset(text) {
    this.text.input.value = text || '';
    this.clearMaps();
    this.empty.hidden = false;
    this.shown = null;
    this.caption.textContent = '';
  }

  /** Language change: labels, options, notes, the caption and each map's title and aria-label, in place. The maps and the text stay. */
  relabel() {
    this.text.setLabel(t(strings, 'gpt-s-att-text'));
    setButtonLabel(this.go, t(strings, 'gpt-s-att-go'));
    this.every.setLabel(t(strings, 'gpt-s-att-refresh'));
    this.every.setOptions(REFRESH.map((n) => ({ value: n, label: t(strings, `gpt-s-every-${n}`) })));
    this.help.textContent = t(strings, 'gpt-s-att-help');
    this.empty.textContent = t(strings, 'gpt-s-att-empty');
    this._caption();
    for (const m of this.maps) {
      m.titleEl.textContent = t(strings, 'gpt-s-att-head', { layer: m.layer, head: m.head });
      m.hm.setOptions({ ariaLabel: t(strings, 'gpt-s-att-aria', { layer: m.layer, head: m.head }) });
    }
  }

  _caption() {
    this.caption.textContent = this.shown ? t(strings, 'gpt-s-att-at', { step: fmtInt(this.shown.step), text: this.shown.tokens.join('') }) : '';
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
    this.shown = { step, tokens };
    this._caption();
    if (signature !== this.signature) {
      this.clearMaps();
      this.signature = signature;
      const labels = marks(tokens);
      maps.forEach((layer, l) => layer.forEach((values, hd) => {
        const host = h('div', { class: 'gpt-att-map' });
        const titleEl = h('h4', { class: 'gpt-att-title', text: t(strings, 'gpt-s-att-head', { layer: l, head: hd }) });
        host.append(titleEl);
        const box = h('div');
        host.append(box);
        this.grid.append(host);
        const hm = new Heatmap(box, {
          rows: size, cols: size, values, rowLabels: labels, colLabels: labels, min: 0, max: 1, legend: false, tools: false,
          minCell: 10, maxCell: 22, format: (v) => v.toFixed(3), ariaLabel: t(strings, 'gpt-s-att-aria', { layer: l, head: hd }),
        });
        this.maps.push({ hm, host, titleEl, layer: l, head: hd });
      }));
    } else {
      let i = 0;
      for (const layer of maps) for (const values of layer) this.maps[i++].hm.update(values, { min: 0, max: 1 });
    }
  }

  destroy() { this.clearMaps(); }
}
