// Heatmaps for chapter 5: the shared Heatmap with tooltips that name the thing in the cell
// ("␣cat looks at ␣sat", "position 5, dimension 12"), and one that can tell a widget when its layout changed
// (so a highlight laid over the canvas can follow it).

import { Heatmap } from '../../ui/heatmap.js';
import { h } from '../../ui/util.js';

export class LabelledHeatmap extends Heatmap {
  constructor(container, opts) {
    super(container, opts);
    this.cellLabel = opts.cellLabel || ((r, c) => `${r}, ${c}`);
  }

  // Heatmap calls this for hover, tap and keyboard focus (and for its screen-reader text).
  _tipContent([r, c]) {
    const v = this.values[r * this.opts.cols + c];
    const masked = !Number.isFinite(v);
    return h('div', { class: 'tt' },
      h('div', { class: 'tt-value', text: masked ? '–' : this.opts.format(v) }),
      h('div', { class: 'tt-sub', text: this.cellLabel(r, c, masked) }));
  }

  _layout() {
    super._layout();
    this.onLayout?.();
  }
}
