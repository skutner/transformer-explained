// Widget "ch10-chain": the chain rule on three numbers. L = (w·x + b − y)² drawn as a graph. Forward values flow right
// (or down), gradients flow back, each arrow labelled with its local derivative. Every number comes from the engine.

import { slider, segmented } from '../../ui/controls.js';
import { mountDiagram, svg, g, rect, line, label, arrow, legend } from '../../ui/svg.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch10.js';
import { CHAIN, CHAIN_EDGES, chainRun, chainPath } from './core-chain.js';
import { fx, fxTrim } from './format.js';

const tr = (k, v) => t(S, k, v);
const BOX_W = 92, BOX_H = 70;

const NODES = [
  { id: 'x', kind: 'token', name: 'x', leaf: true },
  { id: 'w', kind: 'param', name: 'w', leaf: true },
  { id: 'p', kind: 'forward', name: 'p = w·x' },
  { id: 'b', kind: 'param', name: 'b', leaf: true },
  { id: 'z', kind: 'forward', name: 'z = p + b' },
  { id: 'y', kind: 'token', name: 'y', leaf: true, constant: true },
  { id: 'd', kind: 'forward', name: 'd = z − y' },
  { id: 'L', kind: 'embed', name: 'L = d²' },
];

/** Top-left corners of the boxes for a width: five columns in a row, or a stack when the width is small. */
function place(width) {
  if (width >= 620) {
    const pitch = (width - BOX_W - 8) / 4;
    const col = (c) => 4 + c * pitch;
    const rowY = [10, 106, 202];
    return {
      vertical: false, height: rowY[2] + BOX_H + 54, // room for the legend
      pos: { x: [col(0), rowY[0]], w: [col(0), rowY[2]], p: [col(1), rowY[1]], b: [col(2), rowY[0]], z: [col(2), rowY[1]], y: [col(3), rowY[0]], d: [col(3), rowY[1]], L: [col(4), rowY[1]] },
    };
  }
  const colX = [4, (width - BOX_W) / 2, width - BOX_W - 4];
  const pitch = 104;
  const r = (i) => 10 + i * pitch;
  return {
    vertical: true, height: r(6) + BOX_H + 54,
    pos: { x: [colX[0], r(0)], w: [colX[2], r(0)], p: [colX[1], r(1)], b: [colX[2], r(2)], z: [colX[1], r(3)], y: [colX[2], r(4)], d: [colX[1], r(5)], L: [colX[1], r(6)] },
  };
}

/** Where the center line between two boxes crosses the edge of each box (plus a small gap). */
function endpoints(a, b, gap = 3) {
  const ca = [a[0] + BOX_W / 2, a[1] + BOX_H / 2], cb = [b[0] + BOX_W / 2, b[1] + BOX_H / 2];
  const dx = cb[0] - ca[0], dy = cb[1] - ca[1];
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len;
  // distance from a box center to its border along the direction
  const out = (u, v) => Math.min(Math.abs(u) > 1e-9 ? BOX_W / 2 / Math.abs(u) : Infinity, Math.abs(v) > 1e-9 ? BOX_H / 2 / Math.abs(v) : Infinity);
  const ta = out(ux, uy) + gap, tb = len - (out(ux, uy) + gap);
  return { from: [ca[0] + ux * ta, ca[1] + uy * ta], to: [ca[0] + ux * tb, ca[1] + uy * tb], u: [ux, uy] };
}

function node(n, pos, run) {
  const [x, y] = pos;
  const grp = g({ class: ['dbox', `k-${n.kind}`, 'ch10-node'], 'data-node': n.id });
  grp.append(rect(x, y, BOX_W, BOX_H, { class: 'dshape', rx: 10 }));
  if (n.kind === 'param') grp.append(rect(x + 4, y + 4, BOX_W - 8, BOX_H - 8, { class: 'dshape-inner', rx: 6 }));
  grp.append(label(x + BOX_W / 2, y + 16, n.name, { size: 13, weight: 650 }));
  const v = run.value[n.id], gr = run.grad[n.id];
  // a small bar in the colour of the forward / backward flow stands before each number, so the two rows are told apart by position and by the legend
  const row = (yy, kind, text) => {
    grp.append(rect(x + 9, yy - 5, 10, 10, { class: `ch10-swatch k-${kind}` }));
    grp.append(label(x + 25, yy, text, { anchor: 'start', size: 13, weight: 500, cls: 'ch10-num' }));
  };
  row(y + 38, 'forward', fxTrim(v, 2));
  if (n.constant) grp.append(label(x + 25, y + 56, tr('ch10-chain-constant'), { anchor: 'start', size: 12, cls: 'dtext-sub' }));
  else row(y + 56, 'backward', fxTrim(gr, 2));
  return grp;
}

export function mountChain(host) {
  const state = { ...CHAIN.start, leaf: 'w' };
  let run = chainRun(state);
  let diagram = null;
  const stops = [];

  const draw = (width) => {
    run = chainRun(state);
    const { pos, vertical, height } = place(width);
    const root = svg(width, height, { label: tr('ch10-chain-aria'), cls: 'diagram ch10-chain-svg' });
    const onPath = new Set(chainPath(state.leaf).map(({ from, to }) => `${from}>${to}`));
    // arrows first (under the boxes), then boxes
    const arrows = g({});
    for (const [from, to] of CHAIN_EDGES) {
      const e = endpoints(pos[from], pos[to]);
      const nx = -e.u[1], ny = e.u[0]; // normal: forward arrow on one side, backward on the other
      const off = 6;
      const key = `${from}>${to}`;
      const f = [e.from[0] + nx * off, e.from[1] + ny * off], f2 = [e.to[0] + nx * off, e.to[1] + ny * off];
      const bk = [e.to[0] - nx * off, e.to[1] - ny * off], bk2 = [e.from[0] - nx * off, e.from[1] - ny * off];
      arrows.append(arrow(f[0], f[1], f2[0], f2[1], { kind: 'forward', head: 8 }));
      arrows.append(arrow(bk[0], bk[1], bk2[0], bk2[1], { kind: 'backward', head: 8, width: onPath.has(key) ? 3.5 : 1.75, cls: onPath.has(key) ? 'is-path' : '' }));
      const lx = (bk[0] + bk2[0]) / 2 - nx * 15, ly = (bk[1] + bk2[1]) / 2 - ny * 15;
      const localText = `×${fxTrim(run.local[key], 2)}`;
      arrows.append(label(lx, ly, localText, { size: 12, weight: 650, cls: 'dtext-on-line ch10-local' }));
    }
    // y is a constant: a forward arrow into d and no backward arrow
    {
      const e = endpoints(pos.y, pos.d);
      const nx = -e.u[1], ny = e.u[0];
      arrows.append(arrow(e.from[0] + nx * 6, e.from[1] + ny * 6, e.to[0] + nx * 6, e.to[1] + ny * 6, { kind: 'forward', head: 8 }));
    }
    root.append(arrows);
    for (const n of NODES) root.append(node(n, pos[n.id], run));
    root.append(legend(6, height - 14, [
      { kind: 'forward', text: tr('ch10-chain-leg-forward') },
      { kind: 'backward', text: tr('ch10-chain-leg-backward') },
    ]));
    void vertical;
    return root;
  };

  const steps = h('div', { class: 'ch10-steps' });
  const table = () => {
    const path = chainPath(state.leaf);
    let acc = 1;
    const rows = [h('tr', {}, h('td', { text: tr('ch10-chain-start') }), h('td', { text: '' }), h('td', { class: 'ch10-acc', text: fxTrim(1, 2) }))];
    for (const { from, to } of path) {
      const loc = run.local[`${from}>${to}`];
      acc *= loc;
      rows.push(h('tr', {},
        h('td', { text: tr('ch10-chain-step', { name: from }) }),
        h('td', { text: `×${fxTrim(loc, 2)}` }),
        h('td', { class: 'ch10-acc', text: fxTrim(acc, 2) })));
    }
    const ok = Math.abs(acc - run.grad[state.leaf]) < 1e-5;
    steps.replaceChildren(
      h('table', { class: 'ch10-table', 'aria-label': tr('ch10-chain-table-aria', { leaf: state.leaf }) },
        h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: tr('ch10-chain-col-step') }), h('th', { scope: 'col', text: tr('ch10-chain-col-local') }), h('th', { scope: 'col', text: tr('ch10-chain-col-grad') }))),
        h('tbody', {}, rows)),
      h('p', { class: 'ch10-verdict', role: 'status' }, tr('ch10-chain-verdict', { leaf: state.leaf, product: fxTrim(acc, 2), engine: fxTrim(run.grad[state.leaf], 2), same: tr(ok ? 'ch10-yes' : 'ch10-no') })));
  };

  const update = () => {
    diagram.rebuild();
    table();
    readout.textContent = readoutText();
  };

  // everything the reader sees is built in build() from `state`, so a language change can build it again without losing a choice
  let sliders = [], leafSeg = null, readout = null, stage = null;
  const readoutText = () => tr('ch10-chain-readout', { L: fx(run.value.L, 2), x: fx(state.x, 1), w: fx(state.w, 2), b: fx(state.b, 2), y: fx(CHAIN.y, 0) });
  function build() {
    diagram?.stop();
    sliders = (['x', 'w', 'b']).map((k) => slider({
      label: tr(`ch10-chain-sl-${k}`), min: CHAIN.ranges[k].min, max: CHAIN.ranges[k].max, step: CHAIN.ranges[k].step, value: state[k],
      format: (v) => fx(v, k === 'x' ? 1 : 2), onInput: (v) => { state[k] = v; update(); },
    }));
    leafSeg = segmented({
      label: tr('ch10-chain-follow'), options: ['w', 'b', 'x'].map((k) => ({ value: k, label: k })), value: state.leaf,
      onChange: (v) => { state.leaf = v; update(); },
    });
    readout = h('p', { class: 'ch10-readout', role: 'status', 'aria-live': 'polite' });
    stage = h('div', { class: 'ch10-chain-stage' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch10-chain-title') }),
      h('div', { class: 'widget-controls ch10-controls' }, sliders.map((s) => s.el)),
      readout,
      stage,
      h('div', { class: 'ch10-follow' }, leafSeg.el),
      steps,
      h('p', { class: 'widget-caption', text: tr('ch10-chain-cap', { y: CHAIN.y }) }));
    diagram = mountDiagram(stage, draw);
    run = chainRun(state);
    table();
    readout.textContent = readoutText();
  }
  build();
  stops.push(onLangChange(build));

  return {
    state, update,
    set(next) { Object.assign(state, next); for (const [i, k] of ['x', 'w', 'b'].entries()) sliders[i].set(state[k], { silent: true }); update(); },
    current: () => ({ ...state }),
    run: () => run,
    follow(leaf) { leafSeg.set(leaf); },
    destroy() { diagram.stop(); stops.forEach((s) => s()); },
  };
}
