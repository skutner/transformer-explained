// Widget 3: the MLP of the demo model on one token of the running example. The vector that goes into the MLP is
// read from the engine's tape; the MLP is then redone stage by stage with the engine's own ops, so each stage can
// be drawn as a strip of squares with its width. A numbers table is the keyboard and screen-reader twin.

import { segmented, button } from '../../ui/controls.js';
import { h, onResize } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch06.js';
import { StripHeatmap, stripLayout, fx } from './strip.js';
import { mlpStages } from './mlp.js';
import { keepFocus } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);

/** The stages in order: key, the width they have, and the engine name of the weights that make them. */
const STAGES = [
  { id: 'x', key: 'ch06-ot-x', width: 'd' },
  { id: 'gate', key: 'ch06-ot-gate', width: 'h' },
  { id: 'act', key: 'ch06-ot-act', width: 'h' },
  { id: 'up', key: 'ch06-ot-up', width: 'h' },
  { id: 'hidden', key: 'ch06-ot-hidden', width: 'h' },
  { id: 'out', key: 'ch06-ot-out', width: 'd' },
];

export function mountOneToken(host, ctx) {
  const { model, pieces, labels, tape } = ctx.oneToken;
  const T = labels.length;
  const d = ctx.d, hid = ctx.hidden;
  const state = { block: 0, pos: 1, numbers: false };
  let heatmaps = [];
  let stops = [];
  let cache = null;

  function stages() {
    const key = `${state.block}:${state.pos}`;
    if (cache?.key !== key) cache = { key, s: mlpStages(model.blocks[state.block], tape[state.block].input[state.pos]) };
    return cache.s;
  }

  function clear() {
    heatmaps.forEach((m) => m.destroy());
    heatmaps = [];
    stops.splice(0).forEach((s) => s());
  }

  function render() {
    clear();
    const s = stages();
    const widthOf = (st) => (st.width === 'd' ? d : hid);

    const tokenSeg = segmented({
      label: tr('ch06-ot-token'),
      options: labels.map((l, i) => ({ value: i, label: l })),
      value: state.pos,
      onChange: (v) => { state.pos = v; update(); },
    });
    const blockSeg = segmented({
      label: tr('ch06-ot-block'),
      options: Array.from({ length: model.blocks.length }, (_, b) => ({ value: b, label: String(b) })),
      value: state.block,
      onChange: (v) => { state.block = v; update(); },
    });
    const status = h('p', { class: 'ch06-status', 'aria-live': 'polite' });
    const stack = h('ol', { class: 'ch06-stages' });
    const tableHost = h('div', { class: 'ch06-numtable-host' });
    const rows = [];

    STAGES.forEach((st, idx) => {
      const body = h('div', { class: 'ch06-strip-body' });
      const scale = h('span', { class: 'ch06-scale' });
      const li = h('li', { class: ['ch06-stage', `ch06-stage-${st.id}`] },
        h('div', { class: 'ch06-stage-head' },
          h('span', { class: 'ch06-stage-no', text: String(idx + 1) }),
          h('span', { class: 'ch06-stage-name', text: tr(st.key) }),
          h('span', { class: 'ch06-stage-width', text: tr('ch06-ot-numbers', { n: widthOf(st) }) }),
          scale),
        h('div', { class: 'ch06-stage-how', text: tr(`${st.key}-how`) }),
        body);
      stack.append(li);
      rows.push({ st, body, scale, hm: null, cols: 0 });
    });

    function drawStrip(row) {
      row.hm?.destroy();
      const n = widthOf(row.st);
      const lay = stripLayout(row.body.clientWidth || 300, n);
      row.cols = lay.cols;
      row.sig = `${lay.cols}:${lay.cell}`;
      const values = stages()[row.st.id];
      const max = Math.max(...Array.from(values, Math.abs)) || 1;
      row.max = max;
      row.hm = new StripHeatmap(row.body, {
        rows: lay.rows, cols: lay.cols, values, diverging: true, min: -max, max, legend: false, tools: false, focusable: false,
        minCell: 4, maxCell: lay.cell, format: (v) => fx(v, 3), ariaLabel: tr('ch06-ot-strip-label', { stage: tr(row.st.key), n }),
        tipLabel: (k) => tr('ch06-ot-tip', { k, n, stage: tr(row.st.key) }),
      });
      heatmaps.push(row.hm);
      row.scale.textContent = tr('ch06-ot-scale', { max: fx(max, 2) });
    }

    function drawTable() {
      if (!state.numbers) { tableHost.replaceChildren(); return; }
      const sv = stages();
      const head = h('tr', {}, h('th', { scope: 'col', text: '#' }), ...STAGES.map((st) => h('th', { scope: 'col', text: tr(`${st.key}-short`) })));
      const body = Array.from({ length: hid }, (_, k) => h('tr', {},
        h('th', { scope: 'row', text: String(k) }), // dimensions count from 0
        ...STAGES.map((st) => h('td', { text: k < widthOf(st) ? fx(sv[st.id][k], 3) : '' }))));
      tableHost.replaceChildren(h('div', { class: 'scroll-x ch06-numtable', tabindex: '0', role: 'group', 'aria-label': tr('ch06-ot-table-cap') },
        h('table', { class: 'data-table' }, h('caption', { class: 'visually-hidden', text: tr('ch06-ot-table-cap') }), h('thead', {}, head), h('tbody', {}, body))));
    }

    const numBtn = button({ label: tr(state.numbers ? 'ch06-ot-numbers-hide' : 'ch06-ot-numbers-show'), variant: 'ghost', onClick: () => { state.numbers = !state.numbers; numBtn.querySelector('span').textContent = tr(state.numbers ? 'ch06-ot-numbers-hide' : 'ch06-ot-numbers-show'); numBtn.setAttribute('aria-pressed', String(state.numbers)); drawTable(); } });
    numBtn.setAttribute('aria-pressed', String(state.numbers));

    function sentence() {
      const sv = stages();
      const big = Math.max(...Array.from(sv.hidden, Math.abs));
      const small = Array.from(sv.hidden).filter((v) => Math.abs(v) < 0.1 * big).length;
      status.textContent = tr('ch06-ot-status', { token: labels[state.pos], pos: state.pos, block: state.block, d, hidden: hid, small });
    }

    function update() {
      cache = null;
      rows.forEach((row) => drawStrip(row));
      sentence();
      drawTable();
    }

    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch06-ot-title') }),
      h('div', { class: 'widget-row ch06-controls' }, tokenSeg.el, blockSeg.el),
      status,
      h('div', { class: 'ch06-widths-row' }, h('span', { class: 'ch06-width-pill', text: String(d) }), h('span', { 'aria-hidden': 'true', text: '→' }), h('span', { class: 'ch06-width-pill ch06-width-wide', text: String(hid) }), h('span', { 'aria-hidden': 'true', text: '→' }), h('span', { class: 'ch06-width-pill', text: String(d) }), h('span', { class: 'ch06-widths-text', text: tr('ch06-ot-widths', { d, hidden: hid }) })),
      stack,
      h('div', { class: 'widget-row ch06-tools' }, numBtn),
      tableHost,
      h('p', { class: 'widget-caption', text: tr('ch06-ot-cap', { d, hidden: hid, layers: model.blocks.length }) }));

    update();
    // wrapping depends on the width the strips have: redraw when it changes from one layout to another
    stops.push(onResize(stack, () => {
      const changed = rows.some((row) => { const lay = stripLayout(row.body.clientWidth || 300, widthOf(row.st)); return `${lay.cols}:${lay.cell}` !== row.sig; });
      if (changed) update();
    }));
    render.state = state;
  }

  render();
  onLangChange(() => keepFocus(host, render));
  return {
    state,
    select(pos, block = state.block) { state.pos = pos; state.block = block; render(); },
    current: () => ({ pos: state.pos, block: state.block, stages: stages() }),
  };
}
