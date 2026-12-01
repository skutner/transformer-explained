// Widgets: the measured tables. Each is a view of the result of measure.js:
//   mountProfile  where each head looks when the word "the" is the query
//   mountRemoval  how often the top guess is right when heads are removed
//   mountPairs    how different two heads of one layer are, for pairs that share a key/value head and pairs that do not

import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch04.js';
import { fx } from './format.js';

const tr = (k, v) => t(S, k, v);
const pct = (v) => `${Math.round(v * 100)}%`;
const pts = (v) => (Math.abs(v * 100) < 0.05 ? '0.0' : `${v < 0 ? '−' : '+'}${Math.abs(v * 100).toFixed(1)}`);

function wrapTable(label, table) {
  return h('div', { class: 'scroll-x', tabindex: '0', role: 'group', 'aria-label': label }, table);
}

/** A cell with a bar behind the number: the bar is the share, so the table can be read as a picture too. */
function shareCell(v, { strong = false, base = null } = {}) {
  const td = h('td', { class: ['c4-share', strong && 'is-strong'], text: pct(v) });
  td.style.setProperty('--p', `${Math.round(v * 100)}%`);
  if (base != null) td.title = tr('ch04-pf-vs-even', { even: pct(base) });
  return td;
}

function skeleton(host, titleKey) {
  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr(titleKey) }),
    h('p', { class: 'widget-caption', role: 'status', text: tr('ch04-measuring') }));
}

function failure(host, titleKey) {
  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr(titleKey) }),
    h('p', { class: 'widget-caption c4-error', role: 'alert', text: tr('ch04-measure-error') }));
}

/** Common wiring: show a skeleton, then draw when the measurement is there. */
function mountMeasured(host, ctx, titleKey, draw) {
  let data = null;
  let failed = false;
  const render = () => {
    if (failed) { failure(host, titleKey); return; } // a language switch after a failed measurement shows the error again
    if (!data) { skeleton(host, titleKey); return; }
    draw(host, data, ctx);
  };
  render();
  ctx.measured.then((m) => { data = m; render(); host.dataset.ready = 'true'; }, () => { failed = true; render(); });
  onLangChange(render);
  return { get data() { return data; } };
}

// ---------------------------------------------------------------------------------------------------------------

export function mountProfile(host, ctx) {
  return mountMeasured(host, ctx, 'ch04-pf-title', (el, m) => {
    const cols = [
      { key: 'prev', i: 3, name: tr('ch04-pf-col-prev') },
      { key: 'two', i: 2, name: tr('ch04-pf-col-two') },
      { key: 'subj', i: 1, name: tr('ch04-pf-col-subj') },
      { key: 'first', i: 0, name: tr('ch04-pf-col-first') },
      { key: 'self', i: 4, name: tr('ch04-pf-col-self') },
    ];
    const head = h('tr', {},
      h('th', { scope: 'col', text: tr('ch04-pf-col-head') }),
      ...cols.map((c) => h('th', { scope: 'col' }, h('span', { text: c.name }), h('br'), h('code', { class: 'c4-ex', text: ctx.example[c.i] }))));
    const rows = m.heads.map((hd) => {
      const vals = cols.map((c) => hd.the[c.key]);
      const top = Math.max(...vals);
      return h('tr', {},
        h('th', { scope: 'row' }, h('span', { text: hd.name }), h('span', { class: 'c4-th-sub', text: tr('ch04-pf-kv', { kv: hd.kvHead }) })),
        ...cols.map((c) => shareCell(hd.the[c.key], { strong: hd.the[c.key] === top && top >= 0.5, base: m.baselineThe })));
    });
    const even = h('tr', { class: 'c4-even' }, h('th', { scope: 'row', text: tr('ch04-pf-even') }), ...cols.map(() => h('td', { text: pct(m.baselineThe) })));
    el.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch04-pf-title') }),
      h('p', { class: 'c4-lede', text: tr('ch04-pf-lede', { n: m.counts.typeB, sentence: ctx.exampleSentence }) }),
      wrapTable(tr('ch04-pf-table-label'), h('table', { class: 'data-table c4-table c4-profile' }, h('thead', {}, head), h('tbody', {}, ...rows, even))),
      h('p', { class: 'widget-caption', text: tr('ch04-pf-caption') }));
  });
}

// ---------------------------------------------------------------------------------------------------------------

export function mountRemoval(host, ctx) {
  return mountMeasured(host, ctx, 'ch04-rm-title', (el, m) => {
    const acc = m.accuracy;
    const row = (name, a, change, key) => h('tr', { 'data-row': key },
      h('th', { scope: 'row', text: name }),
      h('td', { text: `${(a * 100).toFixed(1)}%` }),
      h('td', { class: 'c4-change', text: change == null ? '–' : `${pts(change)}` }));
    const rows = [row(tr('ch04-rm-none'), acc.base, null, 'base')];
    for (const hd of m.heads) rows.push(row(tr('ch04-rm-one', { name: hd.name }), hd.removed.acc, hd.removed.change, hd.name));
    for (const l of acc.layers) rows.push(row(tr('ch04-rm-layer', { layer: l.layer }), l.acc, l.change, `layer${l.layer}`));
    const head = h('tr', {}, h('th', { scope: 'col', text: tr('ch04-rm-col-removed') }), h('th', { scope: 'col', text: tr('ch04-rm-col-acc') }), h('th', { scope: 'col', text: tr('ch04-rm-col-change') }));
    el.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch04-rm-title') }),
      h('p', { class: 'c4-lede', text: tr('ch04-rm-lede', { sentences: acc.sentences, tokens: acc.tokens }) }),
      wrapTable(tr('ch04-rm-table-label'), h('table', { class: 'data-table c4-table c4-removal' }, h('thead', {}, head), h('tbody', {}, ...rows))),
      h('p', { class: 'widget-caption', text: tr('ch04-rm-caption') }));
  });
}

// ---------------------------------------------------------------------------------------------------------------

export function mountPairs(host, ctx) {
  return mountMeasured(host, ctx, 'ch04-pr-title', (el, m) => {
    const layers = m.layersCount;
    const pairKeys = [];
    for (let a = 0; a < m.headsPerLayer; a++) for (let b = a + 1; b < m.headsPerLayer; b++) pairKeys.push([a, b]);
    const find = (l, a, b) => m.pairs.find((p) => p.layer === l && p.a === a && p.b === b);
    const head = h('tr', {}, h('th', { scope: 'col', text: tr('ch04-pr-col-pair') }), ...Array.from({ length: layers }, (_, l) => h('th', { scope: 'col', text: tr('ch04-pr-col-layer', { layer: l }) })));
    const rows = pairKeys.map(([a, b]) => {
      const shares = find(0, a, b).shareKV;
      return h('tr', { class: shares ? 'c4-shared' : null },
        h('th', { scope: 'row' }, h('span', { text: tr('ch04-pr-pair', { a, b }) }), h('span', { class: 'c4-th-sub', text: shares ? tr('ch04-pr-shared') : tr('ch04-pr-not-shared') })),
        ...Array.from({ length: layers }, (_, l) => h('td', { text: fx(find(l, a, b).distance, 2) })));
    });
    el.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch04-pr-title') }),
      h('p', { class: 'c4-lede', text: tr('ch04-pr-lede', { n: m.counts.all }) }),
      wrapTable(tr('ch04-pr-table-label'), h('table', { class: 'data-table c4-table c4-pairs' }, h('thead', {}, head), h('tbody', {}, ...rows))),
      h('p', { class: 'widget-caption', text: tr('ch04-pr-caption') }));
  });
}
