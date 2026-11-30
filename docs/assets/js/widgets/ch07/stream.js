// Widget 1 (data-widget="ch07-stream"): the residual stream of the demo model for one token of the running example.
// A diagram of the stream as a running vector that every sub-layer reads from and adds to, and the real numbers
// behind it: the length of the stream after the embedding and after each of the four additions, and the length of
// what each sub-layer added. All numbers come from decompose() (the engine's tape), none are typed here.

import { h } from '../../ui/util.js';
import { segmented } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { svg, box, arrow, stream, label, circle, line, mountDiagram } from '../../ui/svg.js';
import S from '../../i18n/ch07.js';

const tr = (k, v) => t(S, k, v);
export const show = (piece) => piece.replace(/ /g, '␣');
const f2 = (v) => v.toFixed(2);
const KIND_OF = { embed: 'embed', attn: 'attn', mlp: 'mlp' };

/** The sub-layer name for a stage: "Attention" or "MLP". */
const stageName = (st) => tr(st.kind === 'attn' ? 'ch07-st-attn' : st.kind === 'mlp' ? 'ch07-st-mlp' : 'ch07-st-embed');

function buildDiagram(width, tok, nLayers) {
  const stages = tok.stages; // embed + 2 per block
  const last = stages[stages.length - 1];
  const label2 = tr('ch07-d-label', { token: show(tok.piece), n: 2 * nLayers });
  const sub = (st) => tr('ch07-d-adds', { v: f2(st.addedLength) });
  const wide = width >= 640;

  if (wide) {
    const n = 2 + 2 * nLayers; // embedding, sub-layers, output
    const pitch = Math.min(150, Math.floor((width - 4) / n));
    const W = pitch * n;
    const H = 232;
    const root = svg(W, H, { label: label2, responsive: false });
    const yS = 70; // the stream
    const cxOf = (i) => pitch * i + pitch / 2;
    root.append(stream(cxOf(0), yS, W - 6, yS, { kind: 'residual', width: 4 }));
    root.append(arrow(W - 30, yS, W - 4, yS, { kind: 'residual', head: 12, width: 4 }));
    // embedding
    root.append(box(cxOf(0) - (pitch - 14) / 2, 146, pitch - 14, 56, { kind: 'embed', text: tr('ch07-st-embed'), sub: tr('ch07-d-start'), size: 14 }));
    root.append(arrow(cxOf(0), 144, cxOf(0), yS + 4, { kind: 'forward', head: 8 }));
    root.append(label(cxOf(0), 40, tr('ch07-d-stream', { v: f2(stages[0].streamLength) }), { size: 13, weight: 600 }));
    // sub-layers
    for (let k = 1; k < stages.length; k++) {
      const st = stages[k];
      const cx = cxOf(k);
      const bw = pitch - 14;
      root.append(box(cx - bw / 2, 146, bw, 56, { kind: KIND_OF[st.kind], text: stageName(st), sub: sub(st), size: 14 }));
      // read: from the stream, through a norm, into the sub-layer
      const rx = cx - 20, wx = cx + 20;
      root.append(arrow(rx, yS + 2, rx, 144, { kind: 'forward', head: 8 }));
      root.append(box(rx - 22, 98, 44, 26, { kind: 'norm', text: tr('ch07-st-norm'), size: 12, rx: 6 }));
      // write: back up, added to the stream
      root.append(arrow(wx, 144, wx, yS + 13, { kind: KIND_OF[st.kind], head: 8 }));
      root.append(circle(wx, yS, 11, { class: 'ch07-plus' }));
      root.append(label(wx, yS + 0.5, '+', { size: 16, weight: 700 }));
      root.append(label(cx, 40, tr('ch07-d-stream', { v: f2(st.streamLength) }), { size: 13, weight: 600 }));
    }
    // block brackets
    for (let b = 0; b < nLayers; b++) {
      const x1 = cxOf(1 + 2 * b) - pitch / 2 + 4, x2 = cxOf(2 + 2 * b) + pitch / 2 - 4;
      root.append(line(x1, 214, x2, 214, { class: 'ch07-bracket' }));
      root.append(label((x1 + x2) / 2, 226, tr('ch07-d-block', { n: b }), { size: 13, weight: 500 }));
    }
    // output
    const co = cxOf(n - 1);
    root.append(box(co - (pitch - 14) / 2, 146, pitch - 14, 56, { kind: 'norm', text: tr('ch07-d-out'), sub: tr('ch07-d-out-sub'), size: 14 }));
    root.append(arrow(co, yS + 2, co, 144, { kind: 'forward', head: 8 }));
    root.append(label(co, 40, tr('ch07-d-stream', { v: f2(last.streamLength) }), { size: 13, weight: 600 }));
    return root;
  }

  // Narrow: the stream runs top to bottom on the left; each sub-layer is a row to its right
  const W = Math.max(260, Math.min(width, 520));
  const sx = 24; // x of the stream
  const bx = 118; // left edge of the sub-layer boxes
  const rowH = 86, top = 76;
  const H = top + (stages.length - 1) * rowH + 56;
  const root = svg(W, H, { label: label2, responsive: false });
  root.append(box(0, 0, W, 48, { kind: 'embed', text: `${tr('ch07-st-embed')} · ${tr('ch07-d-stream', { v: f2(stages[0].streamLength) })}`, size: 14 }));
  root.append(stream(sx, 48, sx, H - 56, { kind: 'residual', width: 4 }));
  root.append(arrow(sx, H - 84, sx, H - 54, { kind: 'residual', head: 12, width: 4 }));
  for (let k = 1; k < stages.length; k++) {
    const st = stages[k];
    const y = top + (k - 1) * rowH;
    const yr = y + 14, yw = y + 52;
    root.append(box(bx, y, W - bx, 64, { kind: KIND_OF[st.kind], text: `${stageName(st)} (${tr('ch07-d-block', { n: st.layer })})`, sub: `${sub(st)} · ${tr('ch07-d-stream-short', { v: f2(st.streamLength) })}`, size: 14 }));
    root.append(arrow(sx + 2, yr, bx - 1, yr, { kind: 'forward', head: 8 }));
    root.append(box(sx + 22, yr - 13, 44, 26, { kind: 'norm', text: tr('ch07-st-norm'), size: 12, rx: 6 }));
    root.append(arrow(bx - 1, yw, sx + 13, yw, { kind: KIND_OF[st.kind], head: 8 }));
    root.append(circle(sx, yw, 11, { class: 'ch07-plus' }));
    root.append(label(sx, yw + 0.5, '+', { size: 16, weight: 700 }));
  }
  root.append(box(0, H - 52, W, 52, { kind: 'norm', text: tr('ch07-d-out-long'), sub: tr('ch07-d-stream', { v: f2(last.streamLength) }), size: 14 }));
  return root;
}

export function mountStream(host, data, { initial = 1 } = {}) {
  const state = { index: Math.min(initial, data.tokens.length - 1) };
  let diagram = null;
  let diagramHost = null;
  let rowsHost = null;
  let status = null;
  const globalMax = Math.max(...data.tokens.flatMap((tk) => tk.stages.map((s) => Math.max(s.streamLength, s.addedLength))));

  function rows() {
    const tok = data.tokens[state.index];
    return tok.stages.map((st, i) => {
      const name = st.kind === 'embed' ? tr('ch07-st-embed') : `${stageName(st)}, ${tr('ch07-d-block', { n: st.layer })}`;
      const lead = i === 0 ? tr('ch07-row-start') : tr('ch07-row-cos', { v: st.cosine.toFixed(2) });
      const bar = (cls, len) => h('span', { class: ['ch07-bar', cls], style: { width: `${Math.max(0.5, (len / globalMax) * 100)}%` }, 'aria-hidden': 'true' });
      return h('li', { class: 'ch07-row' },
        h('div', { class: 'ch07-row-head' }, h('span', { class: 'ch07-row-name', text: name }), h('span', { class: 'ch07-row-lead', text: lead })),
        i === 0 ? null : h('div', { class: 'ch07-bar-line' },
          h('span', { class: 'ch07-bar-key', text: tr('ch07-row-added') }),
          h('span', { class: 'ch07-bar-track' }, bar(`ch07-bar-${st.kind}`, st.addedLength)),
          h('span', { class: 'ch07-bar-num', text: f2(st.addedLength) })),
        h('div', { class: 'ch07-bar-line' },
          h('span', { class: 'ch07-bar-key', text: tr('ch07-row-stream') }),
          h('span', { class: 'ch07-bar-track' }, bar('ch07-bar-stream', st.streamLength)),
          h('span', { class: 'ch07-bar-num', text: f2(st.streamLength) })));
    });
  }

  function update() {
    const tok = data.tokens[state.index];
    rowsHost.replaceChildren(...rows());
    status.textContent = tr('ch07-st-status', {
      token: show(tok.piece), n: tok.stages.length - 1, start: f2(tok.stages[0].streamLength),
      end: f2(tok.stages[tok.stages.length - 1].streamLength),
    });
    if (diagram) diagram.rebuild();
  }

  function render() {
    diagram?.stop();
    diagram = null;
    const seg = segmented({
      label: tr('ch07-st-pick'),
      options: data.tokens.map((tk, i) => ({ value: i, label: show(tk.piece) })),
      value: state.index,
      onChange: (v) => { state.index = v; update(); },
    });
    diagramHost = h('div', { class: 'ch07-diagram' });
    rowsHost = h('ol', { class: 'ch07-rows' });
    status = h('p', { class: 'ch07-status', 'aria-live': 'polite' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch07-st-title') }),
      seg.el,
      diagramHost,
      status,
      rowsHost,
      h('p', { class: 'widget-caption', text: tr('ch07-st-caption') }));
    diagram = mountDiagram(diagramHost, (w) => buildDiagram(w, data.tokens[state.index], data.nLayers));
    update();
  }

  render();
  onLangChange(render);
  return {
    state,
    select(i) { state.index = i; render(); },
    rowCount: () => rowsHost.querySelectorAll('.ch07-row').length,
  };
}
