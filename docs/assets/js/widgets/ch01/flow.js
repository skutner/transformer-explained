// The "text -> tokens -> ids" diagram for the running example (data-widget="ch01-flow").
// Wide: three rows (the sentence, its tokens, their ids). Narrow: the sentence on top, then one row per token
// with its id beside it. Text is never scaled: mountDiagram() hands build() the width it has.

import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { mountDiagram, svg, box, arrow, label } from '../../ui/svg.js';
import strings from '../../i18n/ch01.js';
import { show } from './pairs.js';

const tr = (k, v) => t(strings, k, v);
export const FLOW_TEXT = 'The cat sat on the mat.';
const CHAR_W = 9;   // generous width of one character at 14 px
const GAP = 8;

function buildFlow(width, lex) {
  const ids = Array.from(lex.bpe.encode(FLOW_TEXT));
  const toks = ids.map((id) => ({ id, text: show(lex.bpe.vocab[id]) }));
  const widths = toks.map((k) => Math.max(48, Math.ceil(k.text.length * CHAR_W) + 22));
  const needed = widths.reduce((a, b) => a + b, 0) + GAP * (toks.length - 1);
  const labelW = 64;
  const label2 = tr('ch01-d-label', { text: FLOW_TEXT });

  if (width >= labelW + needed + 4) {
    const W = labelW + needed;
    const root = svg(W, 214, { label: label2, responsive: false });
    const rows = [{ y: 4, key: 'text' }, { y: 84, key: 'tokens' }, { y: 164, key: 'ids' }];
    for (const r of rows) root.append(label(0, r.y + 22, tr('ch01-d-' + r.key), { anchor: 'start', size: 13, weight: 600 }));
    root.append(box(labelW, 4, needed, 44, { kind: 'forward', text: FLOW_TEXT }));
    let x = labelW;
    toks.forEach((k, i) => {
      const w = widths[i], cx = x + w / 2;
      root.append(arrow(cx, 50, cx, 82, { kind: 'forward', head: 8 }));
      root.append(box(x, 84, w, 44, { kind: 'token', text: k.text }));
      root.append(arrow(cx, 130, cx, 162, { kind: 'forward', head: 8 }));
      root.append(box(x, 164, w, 44, { kind: 'forward', text: String(k.id) }));
      x += w + GAP;
    });
    return root;
  }

  // Narrow: one row per token
  const W = Math.max(240, Math.min(width, 340));
  const rowH = 40, step = 46;
  const tokW = Math.max(...widths), idW = 64;
  const top = 108;
  const height = top + toks.length * step;
  const root = svg(W, height, { label: label2, responsive: false });
  root.append(box(0, 0, W, 44, { kind: 'forward', text: FLOW_TEXT }));
  root.append(arrow(W / 2, 46, W / 2, 76, { kind: 'forward', head: 8 }));
  root.append(label(W / 2 + 14, 61, tr('ch01-d-tokenizer'), { anchor: 'start', size: 12, weight: 500, cls: 'dtext-sub' }));
  root.append(label(tokW / 2, 88, tr('ch01-d-tokens'), { size: 13, weight: 600 }));
  root.append(label(W - idW / 2, 88, tr('ch01-d-ids'), { size: 13, weight: 600 }));
  toks.forEach((k, i) => {
    const y = top + i * step;
    root.append(box(0, y, tokW, rowH, { kind: 'token', text: k.text }));
    root.append(arrow(tokW + 4, y + rowH / 2, W - idW - 4, y + rowH / 2, { kind: 'forward', head: 8 }));
    root.append(box(W - idW, y, idW, rowH, { kind: 'forward', text: String(k.id) }));
  });
  return root;
}

export function mountFlow(host, lexiconPromise) {
  let lex = null;
  let failed = false;
  let diagram = null;
  let slot = null;

  function build() {
    diagram?.stop();
    diagram = null;
    slot = h('div', { class: 'c1-diagram' }, h('p', { class: 'c1-note', text: tr(failed ? 'ch01-load-failed' : 'ch01-loading') }));
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch01-d-title') }),
      slot,
      h('p', { class: 'widget-caption', text: tr('ch01-d-caption') }),
    );
    if (lex) diagram = mountDiagram(slot, (w) => buildFlow(w, lex));
  }

  build();
  lexiconPromise.then((l) => { lex = l; build(); }, () => { failed = true; build(); });
  onLangChange(build);
}
