// Widget 3: pick two tokens and see the dot product and the cosine similarity, the 64 products behind the
// dot product, and the same pair in the untrained (random start) table.

import { button } from '../../ui/controls.js';
import { h, onResize, uid } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { tokens } from '../../model/inspect.js';
import S from '../../i18n/ch02.js';
import { StripHeatmap, stripLayout, stripLabels, fx } from './strip.js';
import { pairStats, pieceLabel } from './data.js';
import { GROUPS, RUNNING } from './context.js';
import { rampBar } from './lookup.js';
import { keepFocus } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);

const PRESETS = [[' cat', ' dog'], [' fox', ' horse'], [' boy', ' girl'], ['Fata', 'Femeia'], [' cat', 'Pisica'], [' cat', ' mat']];

export function mountSimilarity(host, ctx, prev) {
  const state = prev?.state ?? { a: ctx.tok.encode(' cat')[0], b: ctx.tok.encode(' dog')[0] };
  let hm = null;
  let stopResize = null;
  let cols = 0;
  const d = ctx.d;
  const two = 2 * ctx.chance.sd;

  const idOf = (piece) => ctx.tok.encode(piece)[0];
  const labelOf = (id) => pieceLabel(ctx.tok.vocab[id]);

  function makeSelect(labelKey, value, onChange) {
    const id = uid('ch02-s');
    const sel = h('select', { class: 'ch02-select', id });
    const running = tokens(ctx.tok, RUNNING.en);
    const og = h('optgroup', { label: tr('ch02-sim-example') });
    for (const tokId of new Set(running.ids)) og.append(h('option', { value: String(tokId), text: labelOf(tokId) }));
    sel.append(og);
    for (const g of GROUPS) {
      const gg = h('optgroup', { label: tr(`ch02-group-${g}`) });
      for (const it of ctx.items.filter((x) => x.group === g)) gg.append(h('option', { value: String(it.id), text: it.label }));
      sel.append(gg);
    }
    sel.value = String(value);
    sel.addEventListener('change', () => onChange(Number(sel.value)));
    return { sel, field: h('div', { class: 'ctl ch02-field' }, h('label', { class: 'ctl-label', for: id, text: tr(labelKey) }), sel) };
  }

  const A = makeSelect('ch02-sim-a', state.a, (v) => { state.a = v; update(); });
  const B = makeSelect('ch02-sim-b', state.b, (v) => { state.b = v; update(); });
  const swap = button({ label: tr('ch02-sim-swap'), onClick: () => { [state.a, state.b] = [state.b, state.a]; A.sel.value = String(state.a); B.sel.value = String(state.b); update(); } });
  const presets = h('div', { class: 'ch02-presets' }, PRESETS.map(([a, b]) => button({
    label: `${pieceLabel(a)} / ${pieceLabel(b)}`,
    onClick: () => { state.a = idOf(a); state.b = idOf(b); A.sel.value = String(state.a); B.sel.value = String(state.b); update(); },
  })));

  const dotOut = h('div', { class: 'ch02-big' });
  const lensOut = h('div', { class: 'ch02-small' });
  const cosOut = h('div', { class: 'ch02-big ch02-cos' });
  const formula = h('p', { class: 'ch02-formula' });
  const meterTrained = meter();
  const meterStart = meter();
  const startOut = h('div', { class: 'ch02-big ch02-cos' });
  const readOut = h('p', { class: 'ch02-read', 'aria-live': 'polite' });
  const startRead = h('p', { class: 'widget-caption' });
  const stripHost = h('div', { class: 'ch02-strips' });
  const rampHost = h('div');
  const productsCap = h('p', { class: 'widget-caption' });

  function meter() {
    const marker = h('div', { class: 'ch02-meter-marker' });
    const root = h('div', { class: 'ch02-meter', role: 'img' },
      h('div', { class: 'ch02-meter-track' },
        h('div', { class: 'ch02-meter-zone', 'data-label': tr('ch02-sim-chance'), style: { left: `${((1 - two) / 2) * 100}%`, width: `${two * 100}%` } }),
        h('div', { class: 'ch02-meter-zero' }),
        marker),
      h('div', { class: 'ch02-meter-scale', 'aria-hidden': 'true' },
        h('span', { text: tr('ch02-sim-meter-lo') }), h('span', { text: tr('ch02-sim-meter-mid') }), h('span', { text: tr('ch02-sim-meter-hi') })));
    return { root, set(v) { marker.style.left = `${((v + 1) / 2) * 100}%`; root.setAttribute('aria-label', tr('ch02-sim-meter', { v: fx(v) })); } };
  }

  function stripArgs(values, max) {
    const lay = stripLayout(stripHost.clientWidth || 320, d);
    cols = lay.cols;
    return { rows: lay.rows, cols: lay.cols, ...stripLabels(lay.rows, lay.cols, (a, b) => tr('ch02-strip-dims', { a, b })), values, diverging: true, min: -max, max, legend: false, tools: true, focusable: false, // the table button is the keyboard and screen-reader way to the numbers
     minCell: 6, maxCell: 18, format: fx, ariaLabel: tr('ch02-sim-products', { d }), tipLabel: (k) => tr('ch02-sim-prod-tip', { k }) };
  }

  let lastProducts = null, lastMax = 1;
  function drawStrip(products, max) {
    lastProducts = products; lastMax = max;
    hm?.destroy();
    stripHost.replaceChildren();
    hm = new StripHeatmap(stripHost, stripArgs(products, max));
  }

  function update() {
    const learned = pairStats(ctx.learned, state.a, state.b);
    const start = pairStats(ctx.start, state.a, state.b);
    const max = Math.max(0.01, ...Array.from(learned.products, Math.abs));
    dotOut.replaceChildren(h('span', { class: 'ch02-lab', text: tr('ch02-sim-dot') }), h('span', { class: 'ch02-num', text: fx(learned.dot, 3) }));
    lensOut.textContent = `${tr('ch02-sim-len-a')}: ${fx(learned.normA, 3)}; ${tr('ch02-sim-len-b')}: ${fx(learned.normB, 3)}`;
    cosOut.replaceChildren(h('span', { class: 'ch02-lab', text: tr('ch02-sim-cos') }), h('span', { class: 'ch02-num', text: fx(learned.cos) }));
    formula.textContent = tr('ch02-sim-formula', { dot: fx(learned.dot, 3), la: fx(learned.normA, 3), lb: fx(learned.normB, 3), cos: fx(learned.cos, 3) });
    meterTrained.set(learned.cos);
    startOut.replaceChildren(h('span', { class: 'ch02-lab', text: tr('ch02-sim-cos') }), h('span', { class: 'ch02-num', text: fx(start.cos) }));
    meterStart.set(start.cos);
    const same = state.a === state.b;
    const key = same ? 'ch02-sim-read-same' : learned.cos >= two ? 'ch02-sim-read-high' : learned.cos <= -two ? 'ch02-sim-read-low' : 'ch02-sim-read-mid';
    readOut.textContent = tr(key, { two: fx(two) });
    startRead.textContent = tr('ch02-sim-read-start', { v: fx(start.cos) });
    productsCap.textContent = tr('ch02-sim-products', { d });
    rampHost.replaceChildren(rampBar(max, tr('ch02-lk-scale')));
    drawStrip(learned.products, max);
  }

  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr('ch02-sim-title') }),
    h('div', { class: 'ch02-sim-pick' }, A.field, B.field, h('div', { class: 'ch02-swap' }, swap)),
    h('div', { class: 'ctl-label ch02-presets-title', text: tr('ch02-sim-presets') }),
    presets,
    h('div', { class: 'ch02-sim-grid' },
      h('div', { class: 'ch02-card' },
        h('div', { class: 'ch02-card-title', text: tr('ch02-sim-trained') }),
        dotOut, lensOut, cosOut, meterTrained.root, formula, readOut),
      h('div', { class: 'ch02-card' },
        h('div', { class: 'ch02-card-title', text: tr('ch02-sim-start') }),
        startOut, meterStart.root, startRead)),
    productsCap, stripHost, rampHost);

  update();
  stopResize = onResize(stripHost, (w) => { if (cols && lastProducts && stripLayout(w, d).cols !== cols) drawStrip(lastProducts, lastMax); });
  const off = onLangChange(() => { off(); stopResize?.(); hm?.destroy(); keepFocus(host, () => mountSimilarity(host, ctx, { state })); });
  return { state, set(a, b) { state.a = a; state.b = b; A.sel.value = String(a); B.sel.value = String(b); update(); } };
}
