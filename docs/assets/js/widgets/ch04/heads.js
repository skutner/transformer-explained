// Widget: the attention maps of every head of the demo model on a text, side by side.
// Wide widget: a grid of 2 layers x 4 heads. Narrow widget: one head at a time, chosen with two pickers.

import { Heatmap } from '../../ui/heatmap.js';
import { segmented, button } from '../../ui/controls.js';
import { h, onResize, uid } from '../../ui/util.js';
import { t, getLang, onLangChange } from '../../ui/i18n.js';
import { attentionMaps } from '../../model/inspect.js';
import S from '../../i18n/ch04.js';
import { pieceLabel, fx, headName } from './format.js';
import { keepFocus } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);

export const EXAMPLES = {
  en: 'The cat sat on the mat.',
  dog: 'The dog ate the bone.',
  two: 'The dog ate the bone. The cat sat on the mat.',
  ro: 'Pisica stă pe covor.',
};
export const MAX_CHARS = 200;

/** A heatmap whose tooltip says who looks at whom ("query ␣the at position 4 looks at ␣cat at position 1"). */
class AttentionHeatmap extends Heatmap {
  _tipContent([r, c]) {
    const o = this.opts;
    const v = this.values[r * o.cols + c];
    const vars = { q: o.rowLabels[r], qi: r, k: o.colLabels[c], ki: c };
    return h('div', { class: 'tt' },
      h('div', { class: 'tt-value', text: Number.isFinite(v) ? fx(v, 2) : '–' }),
      h('div', { class: 'tt-sub', text: tr(Number.isFinite(v) ? 'ch04-hd-tip' : 'ch04-hd-tip-masked', vars) }));
  }
}

/** Values for a heatmap: rows are queries, future keys are NaN so they are drawn as masked (hatched) cells. */
export function maskedValues(rows) {
  const T = rows.length;
  const out = new Float64Array(T * T);
  for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) out[i * T + j] = j > i ? NaN : rows[i][j];
  return out;
}

export function layoutFor(width) {
  return width < 560 ? 'single' : width < 900 ? 'grid2' : 'grid4';
}

export function mountHeads(host, { model, tok }) {
  const L = model.blocks.length, H = model.config.nHeads, KV = model.config.nKVHeads;
  const state = { text: EXAMPLES.en, layer: 0, head: 0, mode: 'grid4', width: 0 };
  let result = null; // { ids, pieces, maps, labels, cut }
  let heatmaps = [];
  let typing = null;
  let stopResize = null;
  let ui = null;

  const kvHeadOf = (head) => Math.floor(head / (H / KV));

  function compute() {
    const text = state.text;
    let r = null;
    try { r = attentionMaps(model, tok, text); } catch { r = null; }
    if (!r) { result = null; return; }
    const total = tok.encode(text).length;
    result = { ...r, labels: r.pieces.map(pieceLabel), cut: Math.max(0, total - r.ids.length), total };
  }

  function destroyMaps() {
    heatmaps.forEach((hm) => hm.destroy());
    heatmaps = [];
  }

  function makeMap(container, layer, head, { big }) {
    const T = result.ids.length;
    const hm = new AttentionHeatmap(container, {
      rows: T, cols: T, values: maskedValues(result.maps[layer][head]), rowLabels: result.labels, colLabels: result.labels,
      min: 0, max: 1, legend: false, tools: true, minCell: big ? 18 : 14, maxCell: big ? 56 : 34, format: (v) => fx(v, 2),
      ariaLabel: tr('ch04-hd-aria', { name: headName(layer, head), kv: kvHeadOf(head), n: T }),
    });
    heatmaps.push(hm);
    return hm;
  }

  function card(layer, head, { big }) {
    const body = h('div', { class: 'c4-card-body' });
    const el = h('div', { class: 'c4-card', 'data-kv': String(kvHeadOf(head)), 'data-head': headName(layer, head) },
      h('div', { class: 'c4-card-head' },
        h('strong', { class: 'c4-card-name', text: tr('ch04-hd-name', { layer, head }) }),
        h('span', { class: 'c4-card-kv', text: tr('ch04-hd-kv', { kv: kvHeadOf(head) }) })),
      body);
    return { el, body, layer, head, big };
  }

  function drawMaps() {
    destroyMaps();
    ui.view.replaceChildren();
    if (!result) { ui.view.append(h('p', { class: 'c4-empty', role: 'status', text: tr('ch04-hd-empty') })); return; }
    if (state.mode === 'single') {
      const c = card(state.layer, state.head, { big: true });
      ui.view.append(c.el);
      makeMap(c.body, state.layer, state.head, { big: true });
      return;
    }
    const grid = h('div', { class: ['c4-grid', `c4-${state.mode}`] });
    const cards = [];
    for (let l = 0; l < L; l++) for (let hd = 0; hd < H; hd++) {
      const c = card(l, hd, { big: false });
      cards.push(c);
      grid.append(c.el);
    }
    ui.view.append(grid);
    // the canvases need their container in the page to measure it
    for (const c of cards) makeMap(c.body, c.layer, c.head, { big: false });
  }

  function drawStatus() {
    if (!result) { ui.status.textContent = ''; return; }
    const T = result.ids.length;
    const parts = [state.mode === 'single'
      ? tr('ch04-hd-status-single', { n: T, maps: L * H, L, H, layer: state.layer, head: state.head })
      : tr('ch04-hd-status', { n: T, maps: L * H, L, H })];
    if (result.cut > 0) parts.push(tr('ch04-hd-cut', { max: model.config.contextLength, cut: result.cut }));
    ui.status.textContent = parts.join(' ');
  }

  function drawPickers() {
    const single = state.mode === 'single';
    ui.pickers.hidden = !single; // the colour scale and its note are shown at every size
  }

  function update() {
    compute();
    drawStatus();
    drawPickers();
    if (state.width) drawMaps(); // before the first measurement the resize callback draws
  }

  function setText(text, { sync = true } = {}) {
    state.text = text.slice(0, MAX_CHARS);
    if (sync && ui.input.value !== state.text) ui.input.value = state.text;
    update();
  }

  function render() {
    stopResize?.();
    destroyMaps();
    const inputId = uid('c4-in');
    const input = h('input', {
      type: 'text', id: inputId, class: 'c4-input', maxlength: MAX_CHARS, spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', autocorrect: 'off',
    });
    input.value = state.text;
    input.addEventListener('input', () => {
      clearTimeout(typing);
      typing = setTimeout(() => { state.text = input.value.slice(0, MAX_CHARS); update(); }, 150);
    });
    const preset = (key, label) => button({ label, onClick: () => setText(EXAMPLES[key]) });
    const layerSeg = segmented({
      label: tr('ch04-hd-layer'), options: Array.from({ length: L }, (_, l) => ({ value: l, label: String(l) })), value: state.layer,
      onChange: (v) => { state.layer = v; drawStatus(); drawMaps(); },
    });
    const headSeg = segmented({
      label: tr('ch04-hd-head'), options: Array.from({ length: H }, (_, k) => ({ value: k, label: String(k) })), value: state.head,
      onChange: (v) => { state.head = v; drawStatus(); drawMaps(); },
    });
    ui = {
      input, layerSeg, headSeg,
      pickers: h('div', { class: 'widget-row c4-pickers' }, layerSeg.el, headSeg.el),
      status: h('p', { class: 'c4-status', 'aria-live': 'polite' }),
      view: h('div', { class: 'c4-view' }),
      legend: h('div', { class: 'c4-legend' },
        h('div', { class: 'c4-ramp-wrap' },
          h('div', { class: 'c4-ramp', role: 'img', 'aria-label': tr('ch04-hd-scale') }),
          h('div', { class: 'c4-ramp-labels', 'aria-hidden': 'true' }, h('span', { text: '0' }), h('span', { text: '1' }))),
        h('p', { class: 'c4-legend-note', text: tr('ch04-hd-legend') })),
    };
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch04-hd-title') }),
      h('label', { class: 'ctl-label', for: inputId, text: tr('ch04-hd-input', { n: model.config.contextLength }) }),
      input,
      h('div', { class: 'widget-row c4-presets' },
        preset('en', tr('ch04-hd-p-en')), preset('dog', tr('ch04-hd-p-dog')), preset('two', tr('ch04-hd-p-two')), preset('ro', tr('ch04-hd-p-ro'))),
      ui.status,
      ui.pickers,
      ui.view,
      ui.legend,
      h('p', { class: 'widget-caption', text: tr('ch04-hd-caption') }));
    state.width = 0;
    stopResize = onResize(host, (w) => {
      const mode = layoutFor(w);
      if (mode === state.mode && state.width) return;
      state.mode = mode;
      state.width = w;
      drawStatus(); // the sentence says what this layout shows
      drawPickers();
      drawMaps();
    });
    update();
  }

  render();
  onLangChange(() => keepFocus(host, () => {
    // Text typed in the last 150 ms is kept: it is read from the field before the widget is built again.
    if (typing) { clearTimeout(typing); typing = null; state.text = ui.input.value.slice(0, MAX_CHARS); }
    render();
  }));
  return {
    state,
    setText,
    get result() { return result; },
    select(layer, head) { state.layer = layer; state.head = head; ui.layerSeg.set(layer, { silent: true }); ui.headSeg.set(head, { silent: true }); drawStatus(); drawMaps(); },
    get mode() { return state.mode; },
    get maps() { return heatmaps; },
    get host() { return host; },
    getLang,
  };
}
