// Widget ch08-compare: the three architecture presets of the engine side by side. Every cell is read from the preset
// itself (ARCH in engine/nn.js, completed by resolveConfig), so the table cannot drift from the code that the demo model
// and the playgrounds run. The last row is the engine's own parameter count at the demo model's sizes.

import { h } from '../../ui/util.js';
import { t, onLangChange, applyLangToLinks } from '../../ui/i18n.js';
import { GPT, ARCH, resolveConfig } from '../../engine/index.js';
import S from '../../i18n/ch08.js';
import { chapterLink } from './arch.js';
import { int } from './params-core.js';

const tr = (k, v) => t(S, k, v);

export const COLUMNS = [
  { id: 'original2017', name: 'ch08-cmp-2017', who: 'ch08-cmp-2017-who' },
  { id: 'gpt2', name: 'ch08-cmp-gpt2', who: 'ch08-cmp-gpt2-who' },
  { id: 'modern', name: 'ch08-cmp-modern', who: 'ch08-cmp-modern-who' },
];

/** What a column's preset says, as plain-language cells. `sizes` are the demo model's sizes (for the width of the MLP). */
export function describePreset(id, sizes) {
  const c = resolveConfig({ ...ARCH[id], ...sizes });
  const norms = { layernorm: 'LayerNorm', rmsnorm: 'RMSNorm' };
  const mlps = { relu: 'ReLU', gelu: 'GELU', swiglu: 'SwiGLU' };
  return {
    norm: { key: c.norm, text: norms[c.norm] },
    place: { key: c.normPlacement, text: tr(`ch08-cmp-place-${c.normPlacement}`) },
    positions: { key: c.positions, text: tr(`ch08-cmp-pos-${c.positions}`) },
    mlp: { key: `${c.mlp}`, text: tr('ch08-cmp-mlp', { mlp: mlps[c.mlp], width: c.mlp === 'swiglu' ? '8/3' : '4' }) },
    attention: {
      key: c.nKVHeads === c.nHeads ? 'mha' : 'gqa',
      text: c.nKVHeads === c.nHeads ? tr('ch08-cmp-attn-mha') : tr('ch08-cmp-attn-gqa', { kv: c.nKVHeads, h: c.nHeads }),
    },
    bias: { key: String(c.bias), text: tr(c.bias ? (id === 'original2017' ? 'ch08-cmp-bias-2017' : 'ch08-cmp-bias-yes') : 'ch08-cmp-bias-no') },
    tie: { key: String(c.tieEmbeddings), text: tr(c.tieEmbeddings ? 'ch08-cmp-tie-yes' : 'ch08-cmp-tie-no') },
    scale: { key: String(c.embedScale), text: c.embedScale === 1 ? tr('ch08-cmp-scale-no') : tr('ch08-cmp-scale-sqrt') },
    count: { key: 'count', text: int(new GPT(c).paramCount()), num: true },
    config: c,
  };
}

export const ROWS = [
  { id: 'norm', chapter: 7 },
  { id: 'place', chapter: 7 },
  { id: 'positions', chapter: 5 },
  { id: 'mlp', chapter: 6 },
  { id: 'attention', chapter: 4 },
  { id: 'bias', chapter: 6 },
  { id: 'tie', chapter: 2 },
  { id: 'scale', chapter: 2 },
  { id: 'count', chapter: null, anchor: '#counting' },
];

export function mountCompare(host, { sizes }) {
  let cols = null;
  sizes = { ...sizes };

  function render() {
    cols = COLUMNS.map((c) => ({ ...c, d: describePreset(c.id, sizes) }));
    const head = h('tr', null,
      h('th', { scope: 'col', class: 'ch08-cmp-corner' }, h('span', { class: 'visually-hidden', text: tr('ch08-cmp-feature') })),
      ...cols.map((c) => h('th', { scope: 'col' }, h('span', { class: 'ch08-cmp-name', text: tr(c.name) }), h('span', { class: 'ch08-cmp-who', text: tr(c.who) }))));
    const rows = ROWS.map((r) => {
      const link = r.chapter
        ? chapterLink(r.chapter)
        : h('a', { href: r.anchor, text: tr('ch08-cmp-this-chapter') });
      return h('tr', { 'data-row': r.id },
        h('th', { scope: 'row' }, h('span', { class: 'ch08-cmp-label', text: tr(`ch08-cmp-row-${r.id}`) }), link),
        ...cols.map((c, i) => {
          const cell = c.d[r.id];
          const changed = i > 0 && cols[i - 1].d[r.id].key !== cell.key;
          return h('td', { class: [changed && 'is-changed', cell.num && 'is-num'], 'data-label': tr(c.name), 'data-who': tr(c.who), 'data-key': cell.key, text: cell.text });
        }));
    });
    const notes = [];
    if (!ARCH.original2017.tieEmbeddings) notes.push(tr('ch08-cmp-note-tie'));
    notes.push(tr('ch08-cmp-note-count', { V: sizes.vocabSize, d: sizes.dModel, L: sizes.nLayers, h: sizes.nHeads, T: sizes.contextLength }));
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch08-cmp-title') }),
      h('div', { class: 'ch08-cmp' },
        h('table', { class: 'ch08-cmp-table' }, h('thead', null, head), h('tbody', null, ...rows))),
      h('p', { class: 'widget-caption', text: tr('ch08-cmp-caption') }),
      ...notes.map((n) => h('p', { class: 'widget-caption ch08-cmp-note', text: n })));
    applyLangToLinks(host);
  }

  render();
  onLangChange(() => render());
  return {
    columns: () => cols,
    rows: () => ROWS,
    /** The demo model's sizes, once they are known to differ from the ones the table started with. */
    setSizes(next) { sizes = { ...next }; render(); },
  };
}
