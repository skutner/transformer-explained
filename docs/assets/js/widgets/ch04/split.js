// Widget: one token's vector is projected into queries, keys and values, cut into heads, attended per head,
// concatenated and projected back. The reader picks the number of heads; the width d stays the same.

import { segmented } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { svg, box, arrow, label, rect, line, mountDiagram } from '../../ui/svg.js';
import S from '../../i18n/ch04.js';
import { int } from './counts.js';
import { rbox } from '../ch03/diagram.js';
import { setRich } from '../ch03/rich.js';
import { keepFocus } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);

export function mountSplit(host, { d = 64, h: initialH = 4 } = {}) {
  const options = [1, 2, 4, 8].filter((x) => d % x === 0);
  const state = { d, h: options.includes(initialH) ? initialH : options[0] };
  let diagram = null;
  let ui = null;

  function build(width) {
    const { d: D, h: H } = state;
    const dh = D / H;
    const W = Math.max(280, Math.min(width, 600));
    const pad = 6, gap = H > 4 ? 3 : 4;
    const seg = (W - 2 * pad - (H - 1) * gap) / H;
    const bar = 30;
    const segX = (i) => pad + i * (seg + gap);
    const showHead = seg >= 54;
    const root = svg(W, 600, { label: tr('ch04-sp-diagram-label', { d: D, h: H, dh }) });
    const arrowDown = (x, y1, y2) => root.append(arrow(x, y1, x, y2, { kind: 'forward', head: 8, width: 1.5 }));
    // the first half of an interrupted arrow is a plain stem: only the half that reaches the next box has the head
    const stem = (x, y1, y2) => root.append(line(x, y1, x, y2, { class: 'dline', stroke: 'var(--c-forward)', 'stroke-width': 1.5 }));
    const title = (y, text, cls = '') => root.append(label(pad, y, text, { anchor: 'start', size: 13, weight: 650, cls }));
    let y = 6;

    // x: one token's vector
    title(y + 8, tr('ch04-sp-x', { d: D }));
    y += 22;
    root.append(box(pad, y, W - 2 * pad, bar, { kind: 'embed', text: 'x', size: 14, rx: 8 }));
    y += bar;
    arrowDown(W / 2, y, y + 24);
    y += 24;

    // q, k and v: three bars, each cut into H pieces
    title(y + 8, tr('ch04-sp-qkv', { d: D, h: H, dh }));
    y += 22;
    const qkvTop = y;
    [['query', 'q'], ['key', 'k'], ['value', 'v']].forEach(([kind, sym]) => {
      for (let j = 0; j < H; j++) root.append(box(segX(j), y, seg, bar, { kind, text: `${sym}${j}`, size: 12, rx: 6 }));
      y += bar + 6;
    });
    y -= 6;
    const qkvBottom = y;

    // a dashed frame around piece j of q, k and v, and an arrow into head j. The arrows stop above the label and
    // start again below it, so no arrow runs through the text.
    const headTop = y + 62;
    for (let j = 0; j < H; j++) {
      const x = segX(j);
      root.append(rect(x - 3, qkvTop - 3, seg + 6, qkvBottom - qkvTop + 6, { class: 'c4-frame', rx: 8 }));
      stem(x + seg / 2, qkvBottom + 3, qkvBottom + 12);
      arrowDown(x + seg / 2, qkvBottom + 38, headTop - 1);
    }
    title(qkvBottom + 25, tr('ch04-sp-heads', { dh }));
    y = headTop;
    for (let j = 0; j < H; j++) root.append(box(segX(j), y, seg, bar + 4, { kind: 'attn', text: showHead ? tr('ch04-sp-head-n', { n: j }) : String(j), size: 12, rx: 8 }));
    y += bar + 4;

    // concatenate
    const catTop = y + 62;
    for (let j = 0; j < H; j++) {
      stem(segX(j) + seg / 2, y, y + 9);
      arrowDown(segX(j) + seg / 2, y + 35, catTop - 1);
    }
    title(y + 22, tr('ch04-sp-concat', { d: D, dh }));
    y = catTop;
    for (let j = 0; j < H; j++) root.append(box(segX(j), y, seg, bar, { kind: 'attn', text: `z${j}`, size: 12, rx: 6 }));
    y += bar;

    // W_O and the output
    arrowDown(W / 2, y, y + 24);
    y += 24;
    root.append(rbox(pad + (W - 2 * pad) * 0.15, y, (W - 2 * pad) * 0.7, bar + 26, { kind: 'param', text: tr('ch04-sp-wo'), sub: tr('ch04-sp-wo-sub', { d: D }) })); // real subscripts: W_O
    y += bar + 26;
    arrowDown(W / 2, y, y + 24);
    y += 24;
    root.append(box(pad, y, W - 2 * pad, bar, { kind: 'embed', text: tr('ch04-sp-out', { d: D }), size: 13, rx: 8 }));
    y += bar + 6;
    root.setAttribute('viewBox', `0 0 ${W} ${y}`);
    return root;
  }

  function statusText() {
    const { d: D, h: H } = state;
    return tr('ch04-sp-status', { d: D, h: H, dh: D / H, dd: int(D * D), per: int(D * (D / H)) });
  }

  function refresh() {
    setRich(ui.status, statusText());
    if (!diagram) diagram = mountDiagram(ui.diagram, build); else diagram.rebuild();
  }

  function render() {
    const seg = segmented({
      label: tr('ch04-sp-pick'),
      options: options.map((n) => ({ value: n, label: String(n) })),
      value: state.h,
      onChange: (v) => { state.h = v; refresh(); },
    });
    ui = { seg, status: h('p', { class: 'c4-sp-status', 'aria-live': 'polite' }), diagram: h('div', { class: 'c4-sp-diagram' }) };
    diagram = null;
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch04-sp-title') }),
      seg.el,
      ui.diagram,
      ui.status,
      h('p', { class: 'widget-caption', text: tr('ch04-sp-caption') }));
    refresh();
  }

  render();
  onLangChange(() => { diagram?.stop(); diagram = null; keepFocus(host, render); });
  return { state, set(hh) { state.h = hh; ui.seg.set(hh, { silent: true }); refresh(); } };
}
