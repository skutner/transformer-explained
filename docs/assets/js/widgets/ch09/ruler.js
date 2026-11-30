// Widget ch09-ruler: loss numbers on a ruler, one ruler per unit. Per-token losses of the demo model and
// per-character losses of the playground model are on separate rulers, because they cannot be compared.

import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch09.js';

const tr = (k, v) => t(S, k, v);
const f2 = (v) => v.toFixed(2).replace('-', '−');

export function mountRuler(host, ctx) {
  const r = ctx.ruler;
  function group(title, max, items) {
    return h('section', { class: 'ch09-ruler-group' },
      h('h4', { class: 'ch09-ruler-title', text: title }),
      h('ul', { class: 'ch09-ruler-list' }, items.map((it) => h('li', { class: ['ch09-ruler-row', it.kind && `is-${it.kind}`] },
        h('span', { class: 'ch09-ruler-label', text: it.label }),
        h('span', { class: 'ch09-track' }, h('span', { class: ['ch09-fill', `ch09-fill-${it.kind || 'plain'}`], style: { width: `${Math.max(0.6, Math.min(100, (it.value / max) * 100))}%` } })),
        h('span', { class: 'ch09-num', text: f2(it.value) })))));
  }
  function build() {
    const max = Math.ceil(Math.max(r.lnV, r.untrained) * 2) / 2;
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch09-rul-title') }),
      group(tr('ch09-rul-g1', { V: r.V }), max, [
        { label: tr('ch09-rul-uniform', { V: r.V }), value: r.lnV, kind: 'ref' },
        { label: tr('ch09-rul-untrained'), value: r.untrained, kind: 'plain' },
        { label: tr('ch09-rul-val'), value: r.val, kind: 'p' },
        { label: tr('ch09-rul-running'), value: r.running, kind: 'p' },
      ]),
      group(tr('ch09-rul-g2', { V: r.charV }), r.charLnV, [
        { label: tr('ch09-rul-uniform', { V: r.charV }), value: r.charLnV, kind: 'ref' },
        { label: tr('ch09-rul-char-hi'), value: r.charHigh, kind: 'p' },
        { label: tr('ch09-rul-char-lo'), value: r.charLow, kind: 'p' },
      ]),
      h('p', { class: 'widget-caption', text: tr('ch09-rul-cap') }));
  }
  build();
  onLangChange(build);
  return { rows: () => [...host.querySelectorAll('.ch09-ruler-row')] };
}
