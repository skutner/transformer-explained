// Chapter 17: two diagrams, drawn at the width they are given (mountDiagram): the RLHF pipeline and DPO.
// They are pictures, not code that trains anything (PLAN.md section 4).

import { mountDiagram, svg, box, arrow, curve, label } from '../../ui/svg.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch17.js';

const tr = (k, v) => t(S, k, v);

/** "Policy π_θ" -> "Policy π" followed by a real subscript "θ" (a lowered, smaller tspan) in the box's main label. */
function subs(node) {
  // The main text and the subscript are both tspans, as in ch03/diagram.js: WebKit draws a subscript tspan that
  // follows a bare text node (with dominant-baseline central) raised, like an exponent; Chrome did not.
  const NS = 'http://www.w3.org/2000/svg';
  for (const text of node.querySelectorAll('text')) {
    const m = /^(.*\S)_(\S+)$/.exec(text.textContent);
    if (!m) continue;
    const base = document.createElementNS(NS, 'tspan');
    base.textContent = m[1];
    const sub = document.createElementNS(NS, 'tspan');
    sub.setAttribute('dy', '4');
    sub.setAttribute('font-size', '12');   // 12 is the site's smallest text size
    sub.textContent = m[2];
    text.replaceChildren(base, sub);
  }
  return node;
}

function rlhfDiagram(width) {
  const boxH = 56;
  const arrowLabel = (x, y, key) => label(x, y, tr(key), { anchor: 'start', size: 12, weight: 500, cls: 'dtext-sub' });
  if (width >= 560) {
    // Three columns, two rows, read like a snake: A B C on top, then D under C, and E and F going back to the left.
    const gap = 36;
    const w = Math.floor((width - gap * 2) / 3);
    const rowGap = 60;
    const H = boxH * 2 + rowGap + 8;
    const x = (c) => c * (w + gap);
    const y1 = 4, y2 = y1 + boxH + rowGap;
    const root = svg(width, H, { label: tr('ch17-rlhf-label'), desc: tr('ch17-rlhf-desc') });
    const mid = (r) => (r === 1 ? y1 : y2) + boxH / 2;
    root.append(
      box(x(0), y1, w, boxH, { kind: 'param', text: tr('ch17-rlhf-a'), sub: tr('ch17-rlhf-a-sub') }),
      box(x(1), y1, w, boxH, { kind: 'param', text: tr('ch17-rlhf-b'), sub: tr('ch17-rlhf-b-sub') }),
      box(x(2), y1, w, boxH, { kind: 'token', text: tr('ch17-rlhf-c'), sub: tr('ch17-rlhf-c-sub') }),
      box(x(2), y2, w, boxH, { kind: 'attn', text: tr('ch17-rlhf-d'), sub: tr('ch17-rlhf-d-sub') }),
      box(x(1), y2, w, boxH, { kind: 'backward', text: tr('ch17-rlhf-e'), sub: tr('ch17-rlhf-e-sub') }),
      box(x(0), y2, w, boxH, { kind: 'param', text: tr('ch17-rlhf-f'), sub: tr('ch17-rlhf-f-sub') }),
      arrow(x(0) + w, mid(1), x(1), mid(1)),
      arrow(x(1) + w, mid(1), x(2), mid(1)),
      arrow(x(2) + w / 2, y1 + boxH, x(2) + w / 2, y2),
      arrow(x(2), mid(2), x(1) + w, mid(2)),
      arrow(x(1), mid(2), x(0) + w, mid(2)),
      arrow(x(1) + w / 2, y1 + boxH, x(1) + w / 2, y2),
      arrowLabel(x(1) + w / 2 + 10, y1 + boxH + rowGap / 2, 'ch17-rlhf-kl'));
    return root;
  }
  // Narrow: one column, top to bottom. The "KL reference" edge from the SFT model to RL with PPO runs down the right side
  // (it is what the "KL penalty" of the RL box is measured against, so it must not be dropped).
  const gutter = 100;
  const w = Math.max(160, Math.min(width - gutter, 300));
  const x0 = Math.max(0, Math.floor((width - w - gutter) / 2));
  const gap = 34;
  const items = [['param', 'a'], ['param', 'b'], ['token', 'c'], ['attn', 'd'], ['backward', 'e'], ['param', 'f']];
  const H = items.length * boxH + (items.length - 1) * gap + 8;
  const root = svg(width, H, { label: tr('ch17-rlhf-label'), desc: tr('ch17-rlhf-desc') });
  const yOf = (i) => 4 + i * (boxH + gap);
  items.forEach(([kind, key], i) => {
    const y = yOf(i);
    root.append(box(x0, y, w, boxH, { kind, text: tr(`ch17-rlhf-${key}`), sub: tr(`ch17-rlhf-${key}-sub`) }));
    if (i > 0) root.append(arrow(x0 + w / 2, y - gap, x0 + w / 2, y));
  });
  const yB = yOf(1) + boxH / 2, yE = yOf(4) + boxH / 2;
  root.append(
    curve(x0 + w, yB, x0 + w + 58, (yB + yE) / 2, x0 + w, yE),
    label(x0 + w + 36, (yB + yE) / 2, tr('ch17-rlhf-kl').replace(' ', '\n'), { anchor: 'start', size: 12, weight: 500, cls: 'dtext-sub' }));
  return root;
}

function dpoDiagram(width) {
  const wide = width >= 640;
  const boxH = 56;
  if (wide) {
    const gap = 44;
    const w = Math.floor((width - gap * 2) / 3);
    const H = 24 + boxH * 2 + 40 + 40;
    const x = (c) => c * (w + gap);
    const yA = 24, yB = yA + boxH + 40;
    const yMid = (yA + yB + boxH) / 2;
    const root = svg(width, H, { label: tr('ch17-dpo-label'), desc: tr('ch17-dpo-desc') });
    root.append(
      box(x(0), yMid - boxH / 2, w, boxH, { kind: 'token', text: tr('ch17-dpo-a'), sub: tr('ch17-dpo-a-sub') }),
      subs(box(x(1), yA, w, boxH, { kind: 'param', text: tr('ch17-dpo-b'), sub: tr('ch17-dpo-b-sub') })),
      subs(box(x(1), yB, w, boxH, { kind: 'param', text: tr('ch17-dpo-c'), sub: tr('ch17-dpo-c-sub'), cls: 'ch17-frozen' })),
      box(x(2), yMid - boxH / 2, w, boxH, { kind: 'backward', text: tr('ch17-dpo-d'), sub: tr('ch17-dpo-d-sub') }),
      arrow(x(0) + w, yMid - 10, x(1), yA + boxH / 2),
      arrow(x(0) + w, yMid + 10, x(1), yB + boxH / 2),
      arrow(x(1) + w, yA + boxH / 2, x(2), yMid - 10),
      arrow(x(1) + w, yB + boxH / 2, x(2), yMid + 10),
      curve(x(2) + w / 2, yMid - boxH / 2, x(2) + w / 2, yA - 12, x(1) + w, yA + 8, { kind: 'backward' }),
      label(x(2) + w / 2 - 40, yA - 12, tr('ch17-dpo-update'), { anchor: 'end', size: 12, weight: 500, cls: 'dtext-sub' }),
      label(width / 2, H - 14, tr('ch17-dpo-none'), { size: 13, weight: 600 }));
    return root;
  }
  // Narrow: the pair on top, the policy and the reference side by side, the loss below.
  const w = Math.min(width, 320);
  const x0 = Math.floor((width - w) / 2);
  const gap = 34;
  const half = Math.floor((w - 12) / 2);
  const y1 = 4, y2 = y1 + boxH + gap, y3 = y2 + boxH + gap;
  // the footer gets one line per sentence: a phone is too narrow for both on one line
  const foot = tr('ch17-dpo-none').split(/(?<=\.)\s+/);
  const H = y3 + boxH + 22 + foot.length * 18;
  const root = svg(width, H, { label: tr('ch17-dpo-label'), desc: tr('ch17-dpo-desc') });
  root.append(
    box(x0, y1, w, boxH, { kind: 'token', text: tr('ch17-dpo-a'), sub: tr('ch17-dpo-a-sub') }),
    subs(box(x0, y2, half, boxH, { kind: 'param', text: tr('ch17-dpo-b'), sub: tr('ch17-dpo-b-sub'), size: 13 })),
    subs(box(x0 + w - half, y2, half, boxH, { kind: 'param', text: tr('ch17-dpo-c'), sub: tr('ch17-dpo-c-sub'), cls: 'ch17-frozen', size: 13 })),
    box(x0, y3, w, boxH, { kind: 'backward', text: tr('ch17-dpo-d'), sub: tr('ch17-dpo-d-sub') }),
    arrow(x0 + half / 2, y1 + boxH, x0 + half / 2, y2),
    arrow(x0 + w - half / 2, y1 + boxH, x0 + w - half / 2, y2),
    arrow(x0 + half * 0.3, y2 + boxH, x0 + half * 0.3, y3),
    arrow(x0 + w - half / 2, y2 + boxH, x0 + w - half / 2, y3),
    // the update: the loss is used to change the policy (the reference stays frozen)
    arrow(x0 + half * 0.75, y3, x0 + half * 0.75, y2 + boxH, { kind: 'backward' }),
    label(x0 + half * 0.75 + 8, y2 + boxH + gap / 2, tr('ch17-dpo-update'), { anchor: 'start', size: 12, weight: 500, cls: 'dtext-sub' }),
    ...foot.map((line, i) => label(width / 2, y3 + boxH + 28 + i * 18, line, { size: 13, weight: 600 })));
  return root;
}

export function mountDiagrams(rlhfHost, dpoHost) {
  // The diagram gets its own box inside the widget, so that it is drawn at the width left after the widget's padding.
  const inner = (host) => {
    const box = document.createElement('div');
    box.className = 'ch17-diagram';
    host.replaceChildren(box);
    return box;
  };
  const handles = [];
  if (rlhfHost) handles.push(mountDiagram(inner(rlhfHost), rlhfDiagram));
  if (dpoHost) handles.push(mountDiagram(inner(dpoHost), dpoDiagram));
  const stopLang = onLangChange(() => handles.forEach((hd) => hd.rebuild()));
  return { rebuild: () => handles.forEach((hd) => hd.rebuild()), stop() { stopLang(); handles.forEach((hd) => hd.stop()); } };
}
