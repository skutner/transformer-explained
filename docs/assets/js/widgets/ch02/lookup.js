// Widget 1: the running example's ids pick rows of the embedding table (heat strips), and the same step
// as a one-hot multiplication on a toy table where every number is visible.

import { segmented, button } from '../../ui/controls.js';
import { h, onResize, prefersReducedMotion } from '../../ui/util.js';
import { t, getLang, onLangChange } from '../../ui/i18n.js';
import { tokens } from '../../model/inspect.js';
import S from '../../i18n/ch02.js';
import { StripHeatmap, stripLayout, fx } from './strip.js';
import { rowOf, pieceLabel, toyExample } from './data.js';
import { RUNNING } from './context.js';
import { keepFocus, liveRegion } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);

/** A color scale bar for diverging heat strips: blue below zero, gray near zero, red above. */
export function rampBar(max, label) {
  const bar = h('div', { class: 'ch02-ramp', role: 'img', 'aria-label': `${label}: ${fx(-max)} … 0 … ${fx(max)}` });
  return h('div', { class: 'ch02-ramp-wrap' },
    bar,
    h('div', { class: 'ch02-ramp-labels', 'aria-hidden': 'true' }, h('span', { text: fx(-max) }), h('span', { text: '0' }), h('span', { text: fx(max) })));
}

export function mountLookup(host, ctx) {
  const state = { sentence: getLang() === 'ro' ? 'ro' : 'en', shown: Infinity, animating: false, numbers: false, toyId: 2 };
  let heatmaps = [];
  let timer = null;
  let stopResize = null;
  const toy = toyExample();
  const live = liveRegion({ delay: 1200 }); // one persistent status for the narration; the visible status line is not a live region

  function clear() {
    clearTimeout(timer);
    heatmaps.forEach((hm) => hm.destroy());
    heatmaps = [];
    stopResize?.();
    stopResize = null;
  }

  function rowsOf(sentence) {
    const { ids, pieces } = tokens(ctx.tok, RUNNING[sentence]);
    return Array.from(ids, (id, i) => ({ id, label: pieceLabel(pieces[i]), values: Float64Array.from(rowOf(ctx.learned, id)) }));
  }

  function render() {
    clear();
    const rows = rowsOf(state.sentence);
    const N = rows.length, d = ctx.d;
    state.shown = N;
    const max = Math.max(...rows.flatMap((r) => Array.from(r.values, Math.abs))) || 1;
    const range = { min: -max, max };
    let cols = 0;
    let strips = [];

    // ----- controls -----
    const sentenceSeg = segmented({
      label: tr('ch02-lk-sentence'),
      options: [{ value: 'en', label: tr('ch02-sent-en') }, { value: 'ro', label: tr('ch02-sent-ro') }],
      value: state.sentence,
      onChange: (v) => { state.sentence = v; keepFocus(host, render); },
    });
    const status = h('p', { class: 'ch02-status' });
    const stripsHost = h('div', { class: 'ch02-strips' });
    const tableHost = h('div', { class: 'ch02-numtable-host' });
    const setStatus = (text) => { status.textContent = text; live.say(text); };

    // ----- strips -----
    const hidden = Float64Array.from({ length: d }, () => NaN);
    function applyShown() {
      strips.forEach((s, i) => {
        const on = i < state.shown;
        s.wrap.dataset.state = on ? (i === state.shown - 1 && state.animating ? 'active' : 'done') : 'hidden';
        s.hm.update(on ? s.row.values : hidden, range);
      });
    }

    function buildStrips() {
      heatmaps.forEach((hm) => hm.destroy());
      heatmaps = [];
      const lay = stripLayout(stripsHost.clientWidth || 320, d);
      cols = lay.cols;
      strips = rows.map((row) => {
        const body = h('div', { class: 'ch02-strip-body' });
        const wrap = h('div', { class: 'ch02-strip', 'data-state': 'done' },
          h('div', { class: 'ch02-strip-head' },
            h('code', { class: 'ch02-chip', text: row.label }),
            h('span', { class: 'ch02-strip-id', text: tr('ch02-lk-head', { id: row.id }) })),
          body);
        stripsHost.append(wrap);
        const hm = new StripHeatmap(body, {
          rows: lay.rows, cols: lay.cols, values: row.values, diverging: true, ...range, legend: false, tools: false, focusable: false,
          minCell: 6, maxCell: 18, format: fx, ariaLabel: tr('ch02-lk-strip-label', { d, token: row.label }),
          tipLabel: (k) => tr('ch02-lk-tip', { k, n: d }),
        });
        heatmaps.push(hm);
        return { row, wrap, hm };
      });
      applyShown();
    }

    function stepStatus(i) {
      setStatus(tr('ch02-lk-status', { token: rows[i].label, id: rows[i].id, d }));
    }

    function advance() {
      clearTimeout(timer);
      if (state.shown >= N) state.shown = 0;
      state.shown += 1;
      state.animating = !prefersReducedMotion();
      applyShown();
      stepStatus(state.shown - 1);
    }

    function replay() {
      clearTimeout(timer);
      if (prefersReducedMotion()) {
        state.shown = N; state.animating = false; applyShown();
        setStatus(tr('ch02-lk-status-reduced', { n: N }));
        return;
      }
      state.shown = 0; state.animating = true; applyShown();
      const tick = () => {
        state.shown += 1;
        applyShown();
        stepStatus(state.shown - 1);
        if (state.shown < N) timer = setTimeout(tick, 900);
        else timer = setTimeout(() => { state.animating = false; applyShown(); setStatus(tr('ch02-lk-status-done', { n: N, V: ctx.V })); }, 900);
      };
      timer = setTimeout(tick, 250);
    }

    // ----- numbers table (the accessible twin of the strips) -----
    const numBtn = button({ label: tr('ch02-lk-numbers'), variant: 'ghost', onClick: () => { state.numbers = !state.numbers; drawNumbers(); } });
    function drawNumbers() {
      numBtn.querySelector('span').textContent = tr(state.numbers ? 'ch02-lk-numbers-hide' : 'ch02-lk-numbers');
      numBtn.setAttribute('aria-pressed', String(state.numbers));
      if (!state.numbers) { tableHost.replaceChildren(); return; }
      const head = h('tr', {}, h('th', { scope: 'col', text: tr('ch02-lk-token') }), ...Array.from({ length: d }, (_, k) => h('th', { scope: 'col', text: String(k) })));
      const body = rows.map((r) => h('tr', {}, h('th', { scope: 'row', text: `${r.label} (${r.id})` }), ...Array.from(r.values, (v) => h('td', { text: fx(v) }))));
      tableHost.replaceChildren(h('div', { class: 'scroll-x', tabindex: '0', role: 'group', 'aria-label': tr('ch02-lk-table-cap') },
        h('table', { class: 'data-table ch02-numtable' }, h('thead', {}, head), h('tbody', {}, body))));
    }

    // ----- toy one-hot multiplication -----
    const toyHost = h('div', { class: 'ch02-toy' });
    const toyBody = h('div', { class: 'ch02-toy-body' });
    // The picker is built once: choosing a token redraws the body only, so the picker keeps keyboard focus.
    const toyLabels = ['The', '␣cat', '␣sat', '␣on', '␣the', '␣mat'];
    const toySeg = segmented({
      label: tr('ch02-oh-pick'),
      options: toyLabels.map((l, i) => ({ value: i, label: `${i} ${l}` })),
      value: state.toyId,
      onChange: (v) => { state.toyId = v; drawToy(); },
    });
    toyHost.append(h('p', { text: tr('ch02-oh-intro', { V: toy.V, d: toy.d, last: toy.V - 1 }) }), toySeg.el, toyBody);
    function drawToy() {
      const id = state.toyId;
      const lk = toy.lookup(id);
      const same = lk.viaMatmul.every((v, j) => v === lk.viaRow[j]) && lk.viaRow.every((v, j) => v === toy.rows[id][j]);
      const vec = (arr, hi, f = fx) => h('table', { class: 'ch02-mat ch02-vec' }, h('tbody', {}, h('tr', {}, arr.map((v, j) => h('td', { class: j === hi ? 'is-hit' : null, text: f(v) })))));
      const matrix = h('table', { class: 'ch02-mat', 'aria-label': tr('ch02-oh-matrix-label', { V: toy.V, d: toy.d }) },
        h('tbody', {}, toy.rows.map((r, i) => h('tr', { class: i === id ? 'is-hit' : null },
          h('th', { scope: 'row', text: `${i} ${toyLabels[i]}` }),
          r.map((v) => h('td', { text: fx(v) }))))));
      const eq = h('div', { class: 'ch02-eq' },
        h('div', { class: 'ch02-eq-block' }, h('div', { class: 'ch02-eq-label', text: tr('ch02-oh-onehot', { id }) }), vec(lk.oneHot, id, String)),
        h('div', { class: 'ch02-eq-op', 'aria-hidden': 'true', text: '×' }),
        h('div', { class: 'ch02-eq-block' }, h('div', { class: 'ch02-eq-label', text: tr('ch02-oh-table') }), matrix),
        h('div', { class: 'ch02-eq-op', 'aria-hidden': 'true', text: '=' }),
        h('div', { class: 'ch02-eq-block' }, h('div', { class: 'ch02-eq-label', text: tr('ch02-oh-result') }), vec(lk.viaMatmul, -1)));
      const e0 = (i) => (toy.rows[i][0] < 0 ? `(${fx(toy.rows[i][0])})` : fx(toy.rows[i][0]));
      const terms = lk.oneHot.map((o, i) => `${o}×${e0(i)}`).join(' + ');
      toyBody.replaceChildren(
        h('div', { class: 'scroll-x ch02-eq-scroll' }, eq),
        h('p', { class: 'ch02-oh-terms' }, tr('ch02-oh-detail') + ' ', h('span', { class: 'ch02-nowrap', text: `${terms} = ${fx(lk.viaMatmul[0])}` })),
        h('p', { class: 'widget-caption', text: tr('ch02-oh-same', { id, same: tr(same ? 'ch02-oh-yes' : 'ch02-oh-no') }) }));
    }

    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch02-lk-title') }),
      h('div', { class: 'widget-row ch02-controls' },
        sentenceSeg.el,
        h('div', { class: 'widget-row' },
          button({ label: tr('ch02-lk-replay'), variant: 'primary', icon: 'play', onClick: replay }),
          button({ label: tr('ch02-lk-step'), onClick: advance }))),
      status, live.el,
      stripsHost,
      rampBar(max, tr('ch02-lk-scale')),
      h('div', { class: 'widget-row ch02-lk-tools' }, numBtn),
      tableHost,
      h('p', { class: 'widget-caption', text: tr('ch02-lk-cap') }),
      h('hr', { class: 'ch02-sep' }),
      h('h3', { class: 'widget-title', text: tr('ch02-oh-title') }),
      toyHost);

    buildStrips();
    drawNumbers();
    drawToy();
    setStatus(tr('ch02-lk-status-done', { n: N, V: ctx.V }));
    // Rebuild the strips when the width changes from one line to two lines of squares (or back)
    stopResize = onResize(stripsHost, (w) => { if (cols && stripLayout(w, d).cols !== cols) { stripsHost.replaceChildren(); buildStrips(); } });
  }

  render();
  onLangChange(() => { live.quiet(); keepFocus(host, render); });
  return { rerender: render, state };
}
