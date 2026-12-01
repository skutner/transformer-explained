// Widget 2: the attention maps of the demo model. Pick a layer and a head, type a text (or choose one), and see the
// T×T table of weights: row = the token that asks, column = the token it reads from. Cells of future tokens are
// hatched (the mask). A tap or hover shows the exact weight.

import { Heatmap } from '../../ui/heatmap.js';
import { segmented, button } from '../../ui/controls.js';
import { h, uid } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch03.js';
import { RUNNING_TEXT, modelAttention, sharing, fx } from './data.js';
import { keepFocus } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);
export const PRESETS = [RUNNING_TEXT, 'The dog sat on the rug.', 'The cat drank the milk.', 'The boy ran to the park.', 'Pisica stă pe covor.'];

/** The shared Heatmap with a tooltip that says who reads whom ("␣the reads ␣cat"), and a masked cell is called masked. */
class AttentionHeatmap extends Heatmap {
  _tipContent([r, c]) {
    const v = this.values[r * this.opts.cols + c];
    const rl = this.opts.rowLabels[r], cl = this.opts.colLabels[c];
    if (!Number.isFinite(v)) {
      return h('div', { class: 'tt' }, h('div', { class: 'tt-value', text: tr('ch03-map-tip-masked') }), h('div', { class: 'tt-sub', text: tr('ch03-map-tip-masked-sub', { q: rl, k: cl }) }));
    }
    return h('div', { class: 'tt' }, h('div', { class: 'tt-value', text: fx(v, 3) }), h('div', { class: 'tt-sub', text: tr('ch03-map-tip', { q: rl, k: cl }) }));
  }
}

export function mountMap(host, ctx, prev) {
  const { model, tok } = ctx;
  const L = model.blocks.length, H = model.config.nHeads;
  const share = sharing(model);
  const state = prev?.state ?? { layer: 0, head: 2, text: RUNNING_TEXT };
  let hm = null;
  let data = null;
  let timer = null;

  const layerSeg = segmented({
    label: tr('ch03-map-layer'), options: Array.from({ length: L }, (_, l) => ({ value: l, label: String(l) })), value: state.layer,
    onChange: (v) => { state.layer = v; draw(); },
  });
  const headSeg = segmented({
    label: tr('ch03-map-head'), options: Array.from({ length: H }, (_, k) => ({ value: k, label: String(k) })), value: state.head,
    onChange: (v) => { state.head = v; draw(); },
  });
  const inputId = uid('ch03-in');
  const input = h('input', { type: 'text', class: 'ch03-input', id: inputId, value: state.text, maxlength: '200', autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false', 'aria-describedby': inputId + '-note' });
  const note = h('p', { class: 'widget-caption ch03-note', id: inputId + '-note', 'aria-live': 'polite' });
  const hmHost = h('div', { class: 'ch03-hm' });
  const info = h('p', { class: 'ch03-read', 'aria-live': 'polite' });
  const presets = h('div', { class: 'ch03-presets' }, PRESETS.map((p) => button({ label: p, onClick: () => { input.value = p; state.text = p; compute(); } })));

  function compute() {
    state.text = input.value;
    data = null;
    if (!state.text.trim()) {
      note.textContent = tr('ch03-map-empty');
      draw();
      return;
    }
    try {
      data = modelAttention(model, tok, state.text);
      const total = tok.encode(state.text).length;
      note.textContent = total > data.T ? tr('ch03-map-cut', { n: data.T, total }) : tr('ch03-map-note', { n: data.T });
    } catch (err) {
      note.textContent = tr('ch03-map-empty');
      data = null;
    }
    draw();
  }

  function draw() {
    hm?.destroy();
    hm = null;
    hmHost.replaceChildren();
    if (!data) { info.textContent = ''; return; }
    const { T, labels, maps } = data;
    const m = maps[state.layer][state.head];
    const values = new Float64Array(T * T);
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) values[i * T + j] = j > i ? NaN : m[i][j];
    hm = new AttentionHeatmap(hmHost, {
      rows: T, cols: T, values, rowLabels: labels, colLabels: labels, min: 0, max: 1, format: (v) => fx(v, 2),
      minCell: 22, maxCell: 56, ariaLabel: tr('ch03-map-aria', { layer: state.layer, head: state.head }),
    });
    const g = share.groupOf(state.head);
    const mates = Array.from({ length: H }, (_, k) => k).filter((k) => k !== state.head && share.groupOf(k) === g);
    info.textContent = tr('ch03-map-info', { layer: state.layer, head: state.head, mates: mates.join(', '), per: share.per, nKV: share.nKVHeads, nHeads: share.nHeads });
  }

  input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(compute, 150); });

  host.classList.add('ch03-widget');
  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr('ch03-map-title') }),
    h('div', { class: 'ch03-map-controls' }, layerSeg.el, headSeg.el),
    h('label', { class: 'ctl-label', for: inputId, text: tr('ch03-map-text') }),
    input,
    presets,
    note,
    info,
    hmHost,
    h('p', { class: 'widget-caption', text: tr('ch03-map-caption') }));
  compute();

  const off = onLangChange(() => {
    off();
    // Text typed in the last 150 ms is kept: it is read from the field before the widget is built again.
    clearTimeout(timer);
    state.text = input.value;
    hm?.destroy();
    keepFocus(host, () => mountMap(host, ctx, { state }));
  });
  return {
    state,
    get data() { return data; },
    set({ layer = state.layer, head = state.head, text = state.text } = {}) {
      state.layer = layer; state.head = head;
      layerSeg.set(layer, { silent: true }); headSeg.set(head, { silent: true });
      if (text !== state.text) { input.value = text; compute(); } else draw();
    },
    selfCheck() {
      const problems = [];
      for (const text of PRESETS) {
        const a = modelAttention(model, tok, text);
        a.maps.forEach((heads, l) => heads.forEach((m, k) => m.forEach((rowv, i) => {
          const sum = rowv.reduce((s, v) => s + v, 0);
          if (Math.abs(sum - 1) > 1e-3) problems.push(`"${text}" layer ${l} head ${k} row ${i} sums to ${sum.toFixed(4)}`);
          for (let j = i + 1; j < rowv.length; j++) if (rowv[j] !== 0) problems.push(`"${text}" layer ${l} head ${k}: future weight (${i},${j}) is ${rowv[j]}`);
        })));
      }
      return problems;
    },
  };
}
