// Widget: online softmax by blocks (data-widget="ch16-online-softmax"). A row of attention scores is read block by block. The running maximum and sum come from the
// engine's onlineSoftmaxSteps; the result is compared with the engine's ordinary softmax. A row of values is mixed in with the same running rescaling, as FlashAttention
// does with its output O (Dao et al., 2022, Algorithm 1), and compared with the ordinary weighted sum. Real code, real numbers: nothing is simulated.

import { h } from '../../ui/util.js';
import { segmented, slider, button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { svg, rect, line, label, mountDiagram } from '../../ui/svg.js';
import S from '../../i18n/ch16.js';
import { stepper } from './stepper.js';
import { runBlocks, ordinarySoftmax, ordinaryOutput, makeRow, maxAbsDiff, ROWS, ROW_LENGTH } from './online-core.js';
import { sci } from './format.js';

const tr = (k, v) => t(S, k, v);
export const BLOCK_SIZES = [1, 2, 3, 4, 6, 12];

const num = (v, d = 1) => (v === -Infinity ? '−∞' : v === Infinity ? '∞' : v.toFixed(d).replace('-', '−'));
const num3 = (v) => (v === null ? '–' : num(v, 3));

/** The bar chart of the scores: shaded blocks, the running max as a dashed line, masked scores as −∞. */
export function buildOnline(width, data, step, tr2) {
  const { scores } = data.row;
  const blocks = data.run.blocks;
  const n = scores.length;
  // a row holds whole blocks (a block never wraps across two rows), as close to 6 (narrow) or 12 (wide) scores as that allows
  const target = width < 520 ? 6 : 12, bs = data.blockSize;
  const perRow = bs <= target ? Math.floor(target / bs) * bs : target;
  const rows = Math.ceil(n / perRow);
  const left = 54; // room for the label of the running maximum
  const colW = Math.min(64, Math.floor((Math.min(width, 860) - 4 - left) / perRow));
  const W = left + colW * perRow + 4;
  const rowH = 118, topPad = 4, zoneTop = 26, zone = 64;
  const finite = scores.filter((v) => v !== -Infinity);
  const hi = Math.max(1, ...finite), lo = Math.min(-1, ...finite);
  const yOf = (v) => zoneTop + ((hi - v) / (hi - lo)) * zone;
  const H = topPad + rows * rowH;
  const root = svg(W, H, { label: tr2('ch16-os-aria', { n, step, nb: blocks.length }), responsive: false });
  const doneEnd = step > 0 ? blocks[step - 1].end : 0;
  const curBlock = step > 0 ? step - 1 : -1;
  const blockOf = (j) => Math.floor(j / data.blockSize);
  const mNow = step > 0 ? blocks[step - 1].mAfter : -Infinity;
  for (let r = 0; r < rows; r++) {
    const y0 = topPad + r * rowH;
    for (let c = 0; c < perRow; c++) {
      const j = r * perRow + c;
      if (j >= n) break;
      const x = left + c * colW + 2;
      const b = blockOf(j);
      const processed = j < doneEnd;
      root.append(rect(x, y0, colW - 2, rowH - 6, { class: ['c16-os-cell', b % 2 ? 'is-odd' : 'is-even', b === curBlock ? 'is-current' : ''], rx: 6 }));
      const s = scores[j];
      root.append(label(x + (colW - 2) / 2, y0 + 12, num(s), { size: 12, weight: processed ? 650 : 400, cls: processed ? '' : 'dtext-sub' }));
      const zeroY = y0 + yOf(0);
      const bw = Math.max(12, colW - 18);
      if (s === -Infinity) {
        root.append(rect(x + (colW - 2 - bw) / 2, zeroY - 3, bw, 6, { class: `c16-os-masked ${processed ? 'is-done' : ''}`, rx: 2 }));
      } else {
        const yv = y0 + yOf(s);
        root.append(rect(x + (colW - 2 - bw) / 2, Math.min(yv, zeroY), bw, Math.max(2, Math.abs(zeroY - yv)), { class: `c16-os-bar ${processed ? 'is-done' : 'is-todo'} ${b === curBlock ? 'is-hot' : ''}`, rx: 3 }));
      }
      root.append(label(x + (colW - 2) / 2, y0 + rowH - 18, String(j), { size: 12, weight: 500, cls: 'dtext-sub' }));
    }
    root.append(line(left, y0 + yOf(0), W - 2, y0 + yOf(0), { class: 'c16-os-zero' }));
    if (mNow !== -Infinity && mNow >= lo && mNow <= hi) {
      root.append(line(left, y0 + yOf(mNow), W - 2, y0 + yOf(mNow), { class: 'c16-os-max' }));
      root.append(label(2, y0 + yOf(mNow), `m = ${num(mNow)}`, { anchor: 'start', size: 12, weight: 650 }));
    }
  }
  return root;
}

export function mountOnline(host) {
  const state = { kind: 'random', seed: 1, bs: BLOCK_SIZES.indexOf(4), step: 0 };
  let sp = null, diagram = null;
  const data = { row: null, run: null, blockSize: 4 };
  const parts = {};

  function compute() {
    data.blockSize = BLOCK_SIZES[state.bs];
    data.row = makeRow(state.kind, state.seed, ROW_LENGTH);
    data.run = runBlocks(data.row.scores, data.row.values, data.blockSize);
    data.ordinary = ordinarySoftmax(data.row.scores);
    data.ordinaryOut = ordinaryOutput(data.row.scores, data.row.values);
    state.step = Math.min(state.step, data.run.blocks.length);
  }

  function captionText() {
    const nb = data.run.blocks.length;
    if (state.step === 0) return tr('ch16-os-s0', { nb, bs: data.blockSize });
    const b = data.run.blocks[state.step - 1];
    const prev = state.step > 1 ? data.run.blocks[state.step - 2] : null;
    const vars = {
      b: b.index, a: b.start, z: b.end - 1, bm: num(b.blockMax), old: num(b.mBefore), m: num(b.mAfter),
      f: b.rescale == null ? '–' : num3(b.rescale), lOld: prev ? num3(prev.sum) : '0', l: num3(b.sum), out: num3(b.out),
    };
    if (b.blockMax === -Infinity) return tr('ch16-os-masked', vars);
    if (b.init) return tr('ch16-os-first', vars);
    return tr(b.newMax ? 'ch16-os-newmax' : 'ch16-os-same', vars);
  }

  function blockTable() {
    const done = data.run.blocks.slice(0, state.step);
    const head = ['ch16-os-col-block', 'ch16-os-col-elems', 'ch16-os-col-bmax', 'ch16-os-col-m', 'ch16-os-col-f', 'ch16-os-col-l', 'ch16-os-col-o']
      .map((k) => h('th', { scope: 'col', text: tr(k) }));
    const rows = done.map((b) => h('tr', { 'data-block': b.index, class: b.index === state.step - 1 ? 'is-current' : null },
      h('th', { scope: 'row', text: String(b.index) }),
      h('td', { text: b.end - 1 === b.start ? String(b.start) : `${b.start}–${b.end - 1}` }),
      h('td', { text: num(b.blockMax) }),
      h('td', { text: b.mBefore === -Infinity ? `−∞ → ${num(b.mAfter)}` : b.mAfter === b.mBefore ? num(b.mAfter) : `${num(b.mBefore)} → ${num(b.mAfter)}` }),
      h('td', { text: b.rescale == null ? '–' : num3(b.rescale) }),
      h('td', { text: num3(b.sum) }),
      h('td', { text: num3(b.out) })));
    if (!rows.length) rows.push(h('tr', {}, h('td', { colspan: 7, class: 'c16-empty', text: tr('ch16-os-table-empty') })));
    return h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch16-os-table-label') },
      h('table', { class: 'c16-os-table' }, h('caption', { class: 'visually-hidden', text: tr('ch16-os-table-label') }), h('thead', {}, h('tr', {}, ...head)), h('tbody', {}, rows)));
  }

  function resultPanel() {
    const nb = data.run.blocks.length;
    if (state.step < nb) return h('p', { class: 'c16-real', text: tr('ch16-os-result-wait', { nb }) });
    const { scores, values } = data.row;
    const diff = maxAbsDiff(data.run.probs, data.ordinary);
    const outDiff = Math.abs(data.run.output - data.ordinaryOut);
    const rows = scores.map((s, j) => h('tr', {},
      h('th', { scope: 'row', text: String(j) }),
      h('td', { text: num(s) }),
      h('td', { text: num(values[j]) }),
      h('td', { 'data-col': 'online', text: data.run.probs[j].toFixed(4) }),
      h('td', { 'data-col': 'ordinary', text: data.ordinary[j].toFixed(4) })));
    const head = ['ch16-os-col-j', 'ch16-os-col-s', 'ch16-os-col-v', 'ch16-os-col-online', 'ch16-os-col-ordinary'].map((k) => h('th', { scope: 'col', text: tr(k) }));
    host.dataset.maxDiff = String(diff);
    return h('div', {},
      h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch16-os-result-label') },
        h('table', { class: 'c16-os-table c16-os-result' }, h('caption', { class: 'visually-hidden', text: tr('ch16-os-result-label') }), h('thead', {}, h('tr', {}, ...head)), h('tbody', {}, rows))),
      h('p', { class: 'c16-real', 'data-role': 'diff', text: tr('ch16-os-diff', { diff: sci(diff), sum: data.run.sum.toFixed(3), m: num(data.run.max) }) }),
      h('p', { class: 'c16-real', 'data-role': 'outdiff', text: tr('ch16-os-outdiff', { online: num(data.run.output, 4), ordinary: num(data.ordinaryOut, 4), diff: sci(outDiff) }) }));
  }

  function redraw() {
    diagram?.rebuild();
    parts.caption.textContent = captionText();
    parts.table.replaceChildren(blockTable());
    parts.result.replaceChildren(resultPanel());
    host.dataset.step = String(state.step);
    host.dataset.steps = String(data.run.blocks.length);
    host.dataset.kind = state.kind;
  }

  function render() {
    diagram?.stop();
    sp?.pause();
    compute();
    const kindSeg = segmented({
      label: tr('ch16-os-kind'),
      options: ROWS.map((k) => ({ value: k, label: tr(`ch16-os-kind-${k}`) })),
      value: state.kind,
      onChange: (k) => { state.kind = k; state.step = 0; reflow(); },
    });
    parts.kindSeg = kindSeg;
    const again = button({ label: tr('ch16-os-new'), onClick: () => { state.seed += 1; state.step = 0; reflow(); } });
    const bsS = slider({
      label: tr('ch16-os-bs'), min: 0, max: BLOCK_SIZES.length - 1, step: 1, value: state.bs,
      format: (i) => tr('ch16-os-bs-v', { bs: BLOCK_SIZES[i], nb: Math.ceil(ROW_LENGTH / BLOCK_SIZES[i]) }),
      onInput: (i) => { state.bs = i; state.step = 0; reflow(); },
    });
    parts.bsS = bsS;
    sp = stepper({
      label: tr('ch16-step'), max: data.run.blocks.length, value: state.step,
      format: (v) => tr('ch16-os-step-of', { i: v, n: data.run.blocks.length }),
      playLabel: tr('ch16-play'), pauseLabel: tr('ch16-pause'), playMs: 1300,
      onChange: (v) => { state.step = v; redraw(); },
    });
    parts.caption = h('p', { class: 'c16-caption', 'aria-live': 'polite' });
    parts.table = h('div', { class: 'c16-os-tablewrap' });
    parts.result = h('div', { class: 'c16-os-resultwrap' });
    const diagramHost = h('div', { class: 'c16-diagram' });
    const frame = h('div', { class: 'c16-frame diagram-box', role: 'group', 'aria-label': tr('ch16-aria-online') }, diagramHost);
    host.classList.add('c16-widget');
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch16-os-title') }),
      h('div', { class: 'widget-row c16-os-actions' }, kindSeg.el, again),
      bsS.el,
      sp.el,
      frame,
      parts.caption,
      parts.table,
      parts.result,
      h('p', { class: 'widget-caption', text: tr('ch16-os-caption') }));
    diagram = mountDiagram(diagramHost, (w) => buildOnline(w, data, state.step, tr));
    redraw();
  }
  function reflow() {
    // a new row or a new block size: recompute and redraw; the controls stay (and keep the keyboard focus)
    sp.pause();
    compute();
    sp.setMax(data.run.blocks.length);
    sp.set(state.step, { silent: true });
    redraw();
  }

  render();
  const offLang = onLangChange(render);
  return {
    state, host, data,
    setStep: (s) => { state.step = s; sp.set(s, { silent: true }); redraw(); },
    set: (p) => { Object.assign(state, p); parts.kindSeg?.set(state.kind, { silent: true }); parts.bsS?.set(state.bs, { silent: true }); reflow(); },
    stop() { diagram?.stop(); sp?.pause(); offLang(); },   // also ends the language subscription (a detached widget would otherwise stay registered)
  };
}
