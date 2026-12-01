// Chapter 16, the parallelism diagrams as SVG builders for mountDiagram. Each builder takes the width it is given and the
// state to draw (a step number and the mode's settings) and returns an <svg>. Wide widths put the GPUs side by side;
// narrow widths stack them. Every colored thing carries a text label, and no label is smaller than 12 px.
// GPUs, shards, stages and micro-batches are counted from 0.

import { svg, box, arrow, label, rect, line } from '../../ui/svg.js';
import { pipelineSchedule } from './parallel-core.js';

const NARROW = 640; // below this width the GPUs are stacked
const BUS_H = 34;

/** A chip: a labelled box in one of five states: own (strong), copy (light), temp (dotted), none (dashed, empty), plus `hot` for what changes in this step. */
function chip(root, x, y, w, h, { kind, text, sub, state = 'own', hot = false, size = 13, cls = '' }) {
  root.append(box(x, y, w, h, { kind, text, sub, size, rx: 6, cls: `c16-chip c16-${state}${hot ? ' c16-hot' : ''} ${cls}`.trim() }));
}

function card(root, r, title) {
  root.append(rect(r.x, r.y, r.w, r.h, { class: 'c16-card', rx: 12 }));
  root.append(label(r.x + 12, r.y + 17, title, { anchor: 'start', size: 14, weight: 650 }));
}

/**
 * Place n GPU cards. `rows` is how many chips are stacked in a wide card; a narrow card holds the chips in two columns.
 * Returns { narrow, W, H, cards: [{x, y, w, h}], chipRect(card, i, count), bus }.
 */
function layout(width, n, count, { chipH = 36, wideChipH = chipH, headH = 32, gap = 14, narrowCols = 2 } = {}) {
  const narrow = width < NARROW;
  const pad = 10, cg = 8;
  if (!narrow) {
    const W = Math.min(width, 1000);
    const cw = Math.floor((W - gap * (n - 1)) / n);
    const chH = headH + count * (wideChipH + cg) - cg + pad + 2;
    const cards = Array.from({ length: n }, (_, i) => ({ x: i * (cw + gap), y: 0, w: cw, h: chH }));
    const busY = chH + 26;
    return {
      narrow, W, H: busY + BUS_H + 4, cards,
      chipRect: (c, i) => ({ x: c.x + pad, y: c.y + headH + i * (wideChipH + cg), w: c.w - 2 * pad, h: wideChipH }),
      bus: { x: 0, y: busY, w: W, h: BUS_H, vertical: false },
    };
  }
  const W = Math.max(260, width);
  const left = 34;
  const top = BUS_H + 12;
  const rows = Math.ceil(count / narrowCols);
  const chH = headH + rows * (chipH + cg) - cg + pad + 2;
  const cw = W - left;
  const cards = Array.from({ length: n }, (_, i) => ({ x: left, y: top + i * (chH + 10), w: cw, h: chH }));
  return {
    narrow, W, H: top + n * (chH + 10) - 6, cards,
    chipRect: (c, i) => {
      const colW = (c.w - 2 * pad - cg * (narrowCols - 1)) / narrowCols;
      return { x: c.x + pad + (i % narrowCols) * (colW + cg), y: c.y + headH + Math.floor(i / narrowCols) * (chipH + cg), w: colW, h: chipH };
    },
    bus: { x: 0, y: 0, w: W, h: BUS_H, vertical: true, lineX: 14, from: top, to: top + n * (chH + 10) - 16 },
  };
}

/** The communication bar and the arrows between it and every card. `active` is the name of the collective, or null. */
function bus(root, L, active, idleText) {
  const b = L.bus;
  root.append(box(b.x, b.y, b.w, b.h, { kind: 'forward', text: active || idleText, size: 13, rx: 8, cls: `c16-bus ${active ? 'c16-hot' : 'c16-none'}` }));
  if (L.narrow) {
    root.append(line(b.lineX, b.y + b.h, b.lineX, b.to, { class: `c16-busline ${active ? 'is-on' : ''}` }));
  }
  if (!active) return;
  L.cards.forEach((c) => {
    if (!L.narrow) {
      const cx = c.x + c.w / 2;
      root.append(arrow(cx - 10, c.y + c.h, cx - 10, b.y - 1, { kind: 'forward', head: 7, cls: 'c16-flow' }));
      root.append(arrow(cx + 10, b.y - 1, cx + 10, c.y + c.h, { kind: 'forward', head: 7, cls: 'c16-flow' }));
    } else {
      const my = c.y + c.h / 2;
      root.append(arrow(c.x - 2, my - 7, b.lineX, my - 7, { kind: 'forward', head: 7, cls: 'c16-flow' }));
      root.append(arrow(b.lineX, my + 7, c.x - 2, my + 7, { kind: 'forward', head: 7, cls: 'c16-flow' }));
    }
  });
}

// ---------------------------------------------------------------- data parallelism

export const DP_STEPS = 5; // slider 0 .. 4
export function buildDP(width, step, n, tr) {
  const L = layout(width, n, 3);
  const root = svg(L.W, L.H, { label: tr('ch16-dp-aria', { n, step: step + 1 }), responsive: false });
  L.cards.forEach((c, i) => {
    card(root, c, tr('ch16-gpu', { i }));
    const r = (k) => L.chipRect(c, k);
    // 0: the model
    let m = r(0);
    chip(root, m.x, m.y, m.w, m.h, { kind: 'param', text: tr(step >= 4 ? 'ch16-dp-model-new' : 'ch16-dp-model'), hot: step === 0 || step === 4 });
    // 1: the batch slice
    m = r(1);
    chip(root, m.x, m.y, m.w, m.h, { kind: 'token', text: tr('ch16-dp-batch', { i }), state: step >= 1 ? 'own' : 'none', hot: step === 1 });
    // 2: the gradient
    m = r(2);
    const gradText = step >= 3 ? tr('ch16-dp-grad-avg') : tr('ch16-dp-grad', { i });
    chip(root, m.x, m.y, m.w, m.h, { kind: 'backward', text: gradText, state: step >= 2 ? 'own' : 'none', hot: step === 2 || step === 3 });
  });
  bus(root, L, step === 3 ? tr('ch16-comm-allreduce') : null, tr('ch16-comm-idle'));
  return root;
}

// ---------------------------------------------------------------- ZeRO

export const ZERO_GPUS = 4; // the picture shows four GPUs; the numbers use the reader's N
export const ZERO_STEPS = 5;
export const ZERO_ROWS = [
  { id: 'p', kind: 'param' },
  { id: 'g', kind: 'backward' },
  { id: 'o', kind: 'value' },
];

/** What every GPU holds of the four shards, per row, at each step and stage. Returns, for GPU g: { p: [4 states], g: [...], o: [...], hot: {p,g,o}, comm } (hot is false, 'own' or 'all'). */
export function zeroState(stage, step, g, n = ZERO_GPUS) {
  const mk = (fn) => Array.from({ length: n }, (_, s) => fn(s));
  const own = mk((s) => (s === g ? 'own' : 'none'));
  const full = mk((s) => (s === g ? 'own' : 'copy'));
  const temp = mk((s) => (s === g ? 'own' : 'temp'));
  const none = mk(() => 'none');
  const hot = { p: false, g: false, o: false }; // false | 'own' (only this GPU's own square) | 'all' (every square that is held)
  let p, gr, o = own, comm = null;
  if (stage === 1) {
    p = full; gr = none;
    if (step === 1) { gr = full; hot.g = 'all'; }
    if (step === 2) { gr = full; hot.g = 'all'; comm = 'allreduce'; }
    if (step === 3) { gr = full; hot.p = hot.o = 'own'; }
    if (step === 4) { gr = none; hot.p = 'all'; comm = 'allgather'; }
  } else if (stage === 2) {
    p = full; gr = none;
    if (step === 1) { gr = temp; hot.g = 'all'; }
    if (step === 2) { gr = own; hot.g = 'own'; comm = 'reducescatter'; }
    if (step === 3) { gr = own; hot.p = hot.o = 'own'; }
    if (step === 4) { gr = none; hot.p = 'all'; comm = 'allgather'; }
  } else {
    p = own; gr = none;
    if (step === 1) { p = temp; hot.p = 'all'; comm = 'allgather'; }
    if (step === 2) { p = temp; gr = temp; hot.p = hot.g = 'all'; comm = 'allgather'; }
    if (step === 3) { p = own; gr = own; hot.g = 'own'; comm = 'reducescatter'; }
    if (step === 4) { p = own; gr = own; hot.p = hot.o = 'own'; }
  }
  return { p, g: gr, o, hot, comm };
}

export function buildZero(width, step, stage, tr) {
  const n = ZERO_GPUS;
  const narrow = width < NARROW;
  // each card: three rows of four segments
  const L = layout(width, n, 3, { chipH: 30, wideChipH: 56, narrowCols: 1 });
  const root = svg(L.W, L.H, { label: tr('ch16-zero-aria', { stage, step: step + 1 }), responsive: false });
  L.cards.forEach((c, gpu) => {
    card(root, c, tr('ch16-gpu', { i: gpu }));
    const st = zeroState(stage, step, gpu);
    ZERO_ROWS.forEach((row, ri) => {
      const r = L.chipRect(c, ri);
      const states = st[row.id];
      const name = tr(narrow ? `ch16-zero-row-${row.id}-short` : `ch16-zero-row-${row.id}`);
      let sx, sw, sy, sh;
      if (narrow) {
        root.append(label(r.x + 2, r.y + r.h / 2, name, { anchor: 'start', size: 13, weight: 600 }));
        sx = r.x + 82; sw = r.w - 82; sy = r.y; sh = r.h;
      } else {
        root.append(label(r.x + 2, r.y + 8, name, { anchor: 'start', size: 13, weight: 600 }));
        sx = r.x; sw = r.w; sy = r.y + 20; sh = r.h - 20;
      }
      const gapS = 4;
      const segW = (sw - gapS * (n - 1)) / n;
      states.forEach((state, s) => {
        chip(root, sx + s * (segW + gapS), sy, segW, sh, { kind: row.kind, text: String(s), state, hot: state !== 'none' && (st.hot[row.id] === 'all' || (st.hot[row.id] === 'own' && s === gpu)), size: 13, cls: 'c16-seg' });
      });
    });
  });
  const names = { allreduce: 'ch16-comm-allreduce', reducescatter: 'ch16-comm-reducescatter', allgather: 'ch16-comm-allgather' };
  const current = L.cards.length ? zeroState(stage, step, 0).comm : null;
  bus(root, L, current ? tr(names[current]) : null, tr('ch16-comm-idle'));
  return root;
}

// ---------------------------------------------------------------- tensor parallelism

export const TP_STEPS = 5; // slider 0 .. 4
/** A matrix glyph: a rectangle with the band this GPU holds drawn solid. orient 'col' cuts into column blocks, 'row' into row blocks. */
function matrixChip(root, x, y, w, h, { orient, g, n, kind, text, state = 'own', hot = false }) {
  chip(root, x, y, w, h, { kind, text, state, hot, size: 13, cls: 'c16-matrix' });
  const bw = orient === 'col' ? w / n : w;
  const bh = orient === 'row' ? h / n : h;
  const bx = orient === 'col' ? x + g * bw : x;
  const by = orient === 'row' ? y + g * bh : y;
  const grp = root.lastChild; // the chip just drawn: put the band above its tinted shape and under its text
  grp.insertBefore(rect(bx, by, bw, bh, { class: `c16-band k-${kind}`, rx: 4 }), grp.querySelector('text'));
}

export function buildTP(width, step, n, hidden, tr) {
  const L = layout(width, n, 5, { chipH: 40, wideChipH: 40 });
  const root = svg(L.W, L.H, { label: tr('ch16-tp-aria', { n, step: step + 1 }), responsive: false });
  const w = hidden / n;
  L.cards.forEach((c, g) => {
    card(root, c, tr('ch16-gpu', { i: g }));
    const r = (k) => L.chipRect(c, k);
    let m = r(0);
    chip(root, m.x, m.y, m.w, m.h, { kind: 'token', text: tr('ch16-tp-x'), state: step >= 1 ? 'own' : 'none', hot: step === 1 });
    m = r(1);
    matrixChip(root, m.x, m.y, m.w, m.h, { orient: 'col', g, n, kind: 'param', text: tr('ch16-tp-a', { a: g * w, b: (g + 1) * w - 1 }), hot: step === 2 });
    m = r(2);
    chip(root, m.x, m.y, m.w, m.h, { kind: 'mlp', text: tr('ch16-tp-h', { g }), state: step >= 2 ? 'own' : 'none', hot: step === 2 });
    m = r(3);
    matrixChip(root, m.x, m.y, m.w, m.h, { orient: 'row', g, n, kind: 'param', text: tr('ch16-tp-b', { a: g * w, b: (g + 1) * w - 1 }), hot: step === 3 });
    m = r(4);
    chip(root, m.x, m.y, m.w, m.h, { kind: 'attn', text: step >= 4 ? tr('ch16-tp-y-sum') : tr('ch16-tp-y', { g }), state: step >= 3 ? 'own' : 'none', hot: step === 3 || step === 4 });
  });
  bus(root, L, step === 4 ? tr('ch16-comm-allreduce') : null, tr('ch16-comm-idle'));
  return root;
}

// ---------------------------------------------------------------- pipeline parallelism

/** The time-step chart. step = number of time slots shown (0 .. slots). */
export function buildPP(width, step, p, m, tr) {
  const sched = pipelineSchedule(p, m);
  const T = sched.slots;
  const horizontalCell = Math.floor((Math.min(width, 1000) - 62) / T);
  const wide = horizontalCell >= 28;
  const cellText = (c) => `${c.kind}${c.mb}`;
  const cellState = (c, t) => {
    if (t >= step) return 'future';
    return c ? 'busy' : 'idle';
  };
  const draw = (root, c, x, y, w, h, t) => {
    const st = cellState(c, t);
    if (st === 'future') { root.append(rect(x, y, w, h, { class: 'c16-cell-future', rx: 4 })); return; }
    if (st === 'idle') { root.append(rect(x, y, w, h, { class: 'c16-cell-idle', rx: 4 })); return; }
    chip(root, x, y, w, h, { kind: c.kind === 'F' ? 'attn' : 'backward', text: cellText(c), hot: t === step - 1, size: 12 });
  };
  if (wide) {
    const cw = Math.min(46, horizontalCell), rh = 30, gap = 4, left = 62;
    const W = left + T * cw;
    const H = 22 + p * (rh + gap);
    const root = svg(W, H, { label: tr('ch16-pp-aria', { p, m, step }), responsive: false });
    root.append(label(left, 8, tr('ch16-pp-time'), { anchor: 'start', size: 12, weight: 500, cls: 'dtext-sub' }));
    for (let s = 0; s < p; s++) {
      const y = 20 + s * (rh + gap);
      root.append(label(0, y + rh / 2, tr('ch16-gpu', { i: s }), { anchor: 'start', size: 13, weight: 600 }));
      for (let t = 0; t < T; t++) draw(root, sched.grid[s][t], left + t * cw + 1, y, cw - 2, rh, t);
    }
    return root;
  }
  // narrow: time runs downwards, one column per GPU
  const left = 40;
  const cw = Math.max(44, Math.min(70, Math.floor((width - left) / p)));
  const rh = 26, gap = 2;
  const W = left + p * cw;
  const H = 24 + T * (rh + gap);
  const root = svg(W, H, { label: tr('ch16-pp-aria', { p, m, step }), responsive: false });
  root.append(label(0, 8, tr('ch16-pp-time-down'), { anchor: 'start', size: 12, weight: 500, cls: 'dtext-sub' }));
  for (let s = 0; s < p; s++) root.append(label(left + s * cw + cw / 2, 8, tr('ch16-gpu-short', { i: s }), { size: 12, weight: 600 }));
  for (let t = 0; t < T; t++) {
    const y = 22 + t * (rh + gap);
    root.append(label(left - 6, y + rh / 2, String(t), { anchor: 'end', size: 12, weight: 400, cls: 'dtext-sub' }));
    for (let s = 0; s < p; s++) draw(root, sched.grid[s][t], left + s * cw + 1, y, cw - 2, rh, t);
  }
  return root;
}

// ---------------------------------------------------------------- FlashAttention tiling

export const FLASH_TR = 4, FLASH_TC = 4;

/**
 * The tiling picture. Top: the T x T score matrix cut into tiles (rows = query blocks i, columns = key/value blocks j); tiles done so far are filled,
 * the current one is outlined, and no tile is ever written out. Below: the two memories, HBM (large, slow) and SRAM (small, fast), with what lives in each.
 * `step` counts tiles done in the paper's loop order (outer j, inner i): 0 .. TR * TC.
 */
export function buildFlash(width, step, tr) {
  const narrow = width < NARROW;
  const W = narrow ? Math.max(260, width) : Math.min(width, 1000);
  const nr = FLASH_TR, nc = FLASH_TC;
  const done = step; // tiles finished
  const cur = step > 0 ? step - 1 : -1; // the tile just computed
  const curI = cur >= 0 ? cur % nr : -1, curJ = cur >= 0 ? Math.floor(cur / nr) : -1;
  const tileW = narrow ? Math.min(54, Math.floor((W - 90) / nc)) : 58;
  const tileH = narrow ? 36 : 40;
  const gx = narrow ? 56 : 70; // left of the grid (row labels)
  const gridW = gx + nc * tileW;
  const gridTop = 52;
  const gridH = nr * tileH;
  // memory panels
  const memTop = gridTop + gridH + 34;
  const root = (() => {
    const H = narrow ? memTop + 2 * 150 + 16 : memTop + 164;
    return svg(W, H, { label: tr('ch16-flash-aria', { step, total: nr * nc }), responsive: false });
  })();
  const gridLeft = narrow ? 0 : Math.max(0, Math.round((W - gridW) / 2 - 0));
  root.append(label(gridLeft, 14, tr('ch16-flash-cols', { last: nc - 1 }), { anchor: 'start', size: 13, weight: 600 }));
  root.append(label(gridLeft, gridTop + gridH + 16, tr('ch16-flash-rows', { last: nr - 1 }), { anchor: 'start', size: 13, weight: 600 }));
  for (let j = 0; j < nc; j++) root.append(label(gridLeft + gx + j * tileW + tileW / 2, 40, `K${j}`, { size: 12, weight: 600 }));
  for (let i = 0; i < nr; i++) {
    root.append(label(gridLeft + gx - 8, gridTop + i * tileH + tileH / 2, `Q${i}`, { anchor: 'end', size: 12, weight: 600 }));
    for (let j = 0; j < nc; j++) {
      const order = j * nr + i; // loop order: outer j, inner i
      const isDone = order < done;
      const isCur = order === cur;
      const x = gridLeft + gx + j * tileW, y = gridTop + i * tileH;
      chip(root, x + 2, y + 2, tileW - 4, tileH - 4, { kind: 'attn', text: isDone ? String(order) : '', state: isDone ? 'own' : 'none', hot: isCur, size: 12 });
    }
  }
  // the two memories
  const hbmW = narrow ? W : Math.floor(W * 0.56);
  const sramW = narrow ? W : W - hbmW - 44;
  const hbm = { x: 0, y: memTop, w: hbmW, h: narrow ? 142 : 156 };
  const sram = narrow ? { x: 0, y: memTop + 150, w: W, h: 142 } : { x: hbmW + 44, y: memTop, w: sramW, h: 156 };
  root.append(rect(hbm.x, hbm.y, hbm.w, hbm.h, { class: 'c16-card', rx: 12 }));
  root.append(label(hbm.x + 12, hbm.y + 17, tr('ch16-flash-hbm'), { anchor: 'start', size: 14, weight: 650 }));
  root.append(label(hbm.x + 12, hbm.y + 36, tr('ch16-flash-hbm-sub'), { anchor: 'start', size: 12, weight: 400, cls: 'dtext-sub' }));
  root.append(rect(sram.x, sram.y, sram.w, sram.h, { class: 'c16-card c16-card-fast', rx: 12 }));
  root.append(label(sram.x + 12, sram.y + 17, tr('ch16-flash-sram'), { anchor: 'start', size: 14, weight: 650 }));
  root.append(label(sram.x + 12, sram.y + 36, tr('ch16-flash-sram-sub'), { anchor: 'start', size: 12, weight: 400, cls: 'dtext-sub' }));
  // what lives in HBM: Q, K, V, O, and the small statistics; the big score matrix is drawn dashed and empty
  const hy = hbm.y + 46;
  const hw = (hbm.w - 24 - 4 * 6) / 5;
  const items = [
    { t: 'Q', kind: 'query' }, { t: 'K', kind: 'key' }, { t: 'V', kind: 'value' }, { t: 'O', kind: 'mlp' }, { t: tr('ch16-flash-scores'), kind: 'attn', none: true },
  ];
  items.forEach((it, k) => {
    chip(root, hbm.x + 12 + k * (hw + 6), hy, hw, 40, { kind: it.kind, text: it.t, state: it.none ? 'none' : 'own', size: 13 });
  });
  root.append(label(hbm.x + 12, hy + 58, tr('ch16-flash-stats'), { anchor: 'start', size: 12, weight: 400, cls: 'dtext-sub' }));
  root.append(label(hbm.x + 12, hy + 76, tr('ch16-flash-noscore'), { anchor: 'start', size: 12, weight: 600 }));
  // what lives in SRAM at this moment
  const sy = sram.y + 46;
  if (cur < 0) {
    root.append(label(sram.x + 12, sy + 12, tr('ch16-flash-empty'), { anchor: 'start', size: 13, weight: 400, cls: 'dtext-sub' }));
  } else {
    const sw = (sram.w - 24 - 3 * 6) / 4;
    const chips = [
      { t: `K${curJ}`, kind: 'key' }, { t: `V${curJ}`, kind: 'value' }, { t: `Q${curI}`, kind: 'query' }, { t: `S${curI},${curJ}`, kind: 'attn' },
    ];
    chips.forEach((it, k) => chip(root, sram.x + 12 + k * (sw + 6), sy, sw, 40, { kind: it.kind, text: it.t, hot: k === 3, size: 13 }));
    root.append(label(sram.x + 12, sy + 58, tr('ch16-flash-state', { i: curI }), { anchor: 'start', size: 12, weight: 400, cls: 'dtext-sub' }));
    root.append(label(sram.x + 12, sy + 76, tr('ch16-flash-written', { i: curI }), { anchor: 'start', size: 12, weight: 600 }));
  }
  // arrows between the two memories
  if (!narrow && cur >= 0) {
    const ay = hbm.y + 100;
    root.append(arrow(hbm.x + hbm.w + 1, ay - 14, sram.x - 1, ay - 14, { kind: 'forward', head: 7, cls: 'c16-flow' }));
    root.append(arrow(sram.x - 1, ay + 14, hbm.x + hbm.w + 1, ay + 14, { kind: 'forward', head: 7, cls: 'c16-flow' }));
  }
  return root;
}
