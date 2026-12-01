// The Q/K/V computation as matrices: X times three weight matrices gives Q, K and V; Q Kᵀ is divided by √d_k and masked;
// softmax turns it into the weights A; A V is the output. Wide screens draw it left to right, narrow ones top to bottom.
// Every box carries a text label and its shape; text is never smaller than 12 px (mountDiagram checks it).

import { mountDiagram, svg, el, g, rect, line, arrow } from '../../ui/svg.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch03.js';

const tr = (k, v) => t(S, k, v);
const SUB_SHIFT = 4;

/** Text with subscripts: "W_Q" or "d_{kv}". Returns an SVG <text>. Subscripts stay at 12 px. */
function rich(x, y, str, { size = 14, weight = 600, anchor = 'middle', cls = '' } = {}) {
  const node = el('text', { x, y, 'text-anchor': anchor, 'dominant-baseline': 'central', class: ['dtext', cls], 'font-size': Math.max(12, size), 'font-weight': weight });
  const parts = String(str).split(/_(\{[^}]+\}|\w)/);
  let back = 0; // a dy on an empty tspan is ignored, so the way back up goes on the next tspan that has text
  parts.forEach((p, i) => {
    if (!p) return;
    if (i % 2 === 1) {
      node.append(el('tspan', { dy: back ? 0 : SUB_SHIFT, 'font-size': 12, text: p.replace(/[{}]/g, '') }));
      back = -SUB_SHIFT;
    } else {
      node.append(el('tspan', back ? { dy: back, text: p } : { text: p }));
      back = 0;
    }
  });
  return node;
}

export { rich as richText, rbox };

function rbox(x, y, w, h, { kind, text, sub }) {
  const grp = el('g', { class: ['dbox', `k-${kind}`] });
  grp.append(rect(x, y, w, h, { class: 'dshape', rx: 10 }));
  if (kind === 'param') grp.append(rect(x + 4, y + 4, w - 8, h - 8, { class: 'dshape-inner', rx: 6 }));
  grp.append(rich(x + w / 2, y + h / 2 - 9, text, { size: 14, weight: 650 }));
  if (sub) grp.append(rich(x + w / 2, y + h / 2 + 11, sub, { size: 12, weight: 450, cls: 'dtext-sub' }));
  return grp;
}

/** A polyline with an arrow head on its last segment. */
function elbow(points, kind = 'forward') {
  const grp = g({ class: ['darrow', `k-${kind}`] });
  const last = points[points.length - 1], prev = points[points.length - 2];
  if (points.length > 2) {
    const body = points.slice(0, -1);
    grp.append(el('path', { class: 'dline', d: body.map((p, i) => `${i ? 'L' : 'M'}${p[0]} ${p[1]}`).join(' ') }));
  }
  grp.append(arrow(prev[0], prev[1], last[0], last[1], { kind, head: 9 }));
  return grp;
}

const BH = 56;

function wide(w) {
  const widths = [92, 92, 92, 128, 106, 92];
  const used = widths.reduce((s, v) => s + v, 0);
  const gap = Math.min(44, (w - 8 - used) / 5);
  const xs = [];
  let cx = Math.max(4, (w - used - gap * 5) / 2);
  for (const bw of widths) { xs.push(cx); cx += bw + gap; }
  const rows = [8, 86, 164];
  const H = rows[2] + BH + 8;
  const root = svg(w, H, { label: tr('ch03-dg-label'), desc: tr('ch03-dg-desc') });
  const R = (i) => xs[i] + widths[i];
  const mid = (r) => rows[r] + BH / 2;
  const names = [['Q', 'query', 'W_Q'], ['K', 'key', 'W_K'], ['V', 'value', 'W_V']];
  // X and its three arrows to the weight boxes
  root.append(rbox(xs[0], rows[1], widths[0], BH, { kind: 'embed', text: 'X', sub: '[T, d]' }));
  const trunk = R(0) + gap / 2;
  names.forEach(([, , wn], r) => {
    root.append(elbow([[R(0), mid(1)], [trunk, mid(1)], [trunk, mid(r)], [xs[1], mid(r)]], 'forward'));
  });
  names.forEach(([q, kind, wn], r) => {
    root.append(rbox(xs[1], rows[r], widths[1], BH, { kind: 'param', text: `× ${wn}`, sub: '[d, d_k]' }));
    root.append(arrow(R(1), mid(r), xs[2], mid(r), { kind: 'forward' }));
    root.append(rbox(xs[2], rows[r], widths[2], BH, { kind, text: q, sub: '[T, d_k]' }));
  });
  // scores between Q and K
  const sy = (mid(0) + mid(1)) / 2 - BH / 2;
  const sMid = sy + BH / 2;
  const t1 = R(2) + gap / 2;
  root.append(elbow([[R(2), mid(0)], [t1, mid(0)], [t1, sMid], [xs[3], sMid]], 'forward'));
  root.append(elbow([[R(2), mid(1)], [t1, mid(1)], [t1, sMid], [xs[3], sMid]], 'forward'));
  root.append(rbox(xs[3], sy, widths[3], BH, { kind: 'attn', text: 'Q Kᵀ / √d_k + M', sub: '[T, T]' }));
  root.append(arrow(R(3), sMid, xs[4], sMid, { kind: 'forward' }));
  root.append(rbox(xs[4], sy, widths[4], BH, { kind: 'attn', text: 'softmax → A', sub: '[T, T]' }));
  root.append(arrow(R(4), sMid, xs[5], sMid, { kind: 'forward' }));
  root.append(rbox(xs[5], sy, widths[5], BH, { kind: 'attn', text: 'A V', sub: '[T, d_k]' }));
  // V goes to the output box underneath
  const vx = xs[5] + widths[5] / 2;
  root.append(elbow([[R(2), mid(2)], [vx, mid(2)], [vx, sy + BH + 2]], 'forward'));
  return root;
}

function narrow(w) {
  const W = Math.min(w, 560);
  const x0 = (w - W) / 2;
  const gapX = 10;
  const cw = (W - 2 * gapX) / 3;
  const cxs = [0, 1, 2].map((i) => x0 + i * (cw + gapX));
  const cen = (i) => cxs[i] + cw / 2;
  const ys = { x: 4, wts: 78, qkv: 152, sc: 232, sm: 306, out: 380 };
  const H = ys.out + BH + 8;
  const root = svg(w, H, { label: tr('ch03-dg-label'), desc: tr('ch03-dg-desc') });
  const xw = Math.min(150, W * 0.5);
  const xx = x0 + (W - xw) / 2;
  root.append(rbox(xx, ys.x, xw, BH, { kind: 'embed', text: 'X', sub: '[T, d]' }));
  const names = [['Q', 'query', 'W_Q'], ['K', 'key', 'W_K'], ['V', 'value', 'W_V']];
  const busY = ys.x + BH + (ys.wts - ys.x - BH) / 2;
  root.append(line(cen(0), busY, cen(2), busY, { class: 'dline', stroke: 'var(--ink-2)', 'stroke-width': 2 }));
  root.append(line(w / 2, ys.x + BH, w / 2, busY, { class: 'dline', stroke: 'var(--ink-2)', 'stroke-width': 2 }));
  names.forEach(([q, kind, wn], i) => {
    root.append(arrow(cen(i), busY, cen(i), ys.wts - 1, { kind: 'forward' }));
    root.append(rbox(cxs[i], ys.wts, cw, BH, { kind: 'param', text: `× ${wn}`, sub: '[d, d_k]' }));
    root.append(arrow(cen(i), ys.wts + BH, cen(i), ys.qkv - 1, { kind: 'forward' }));
    root.append(rbox(cxs[i], ys.qkv, cw, BH, { kind, text: q, sub: '[T, d_k]' }));
  });
  const scW = 2 * cw + gapX;
  const joinY = ys.qkv + BH + (ys.sc - ys.qkv - BH) / 2;
  const scMid = x0 + scW / 2;
  root.append(line(cen(0), ys.qkv + BH, cen(0), joinY, { class: 'dline', stroke: 'var(--ink-2)', 'stroke-width': 2 }));
  root.append(line(cen(1), ys.qkv + BH, cen(1), joinY, { class: 'dline', stroke: 'var(--ink-2)', 'stroke-width': 2 }));
  root.append(line(cen(0), joinY, cen(1), joinY, { class: 'dline', stroke: 'var(--ink-2)', 'stroke-width': 2 }));
  root.append(arrow(scMid, joinY, scMid, ys.sc - 1, { kind: 'forward' }));
  root.append(rbox(x0, ys.sc, scW, BH, { kind: 'attn', text: 'Q Kᵀ / √d_k + M', sub: '[T, T]' }));
  root.append(arrow(scMid, ys.sc + BH, scMid, ys.sm - 1, { kind: 'forward' }));
  root.append(rbox(x0, ys.sm, scW, BH, { kind: 'attn', text: 'softmax → A', sub: '[T, T]' }));
  root.append(arrow(scMid, ys.sm + BH, scMid, ys.out - 1, { kind: 'forward' }));
  root.append(arrow(cen(2), ys.qkv + BH, cen(2), ys.out - 1, { kind: 'forward' }));
  root.append(rbox(x0, ys.out, W, BH, { kind: 'attn', text: 'A V', sub: '[T, d_k]' }));
  return root;
}

export function mountQkvDiagram(host) {
  host.classList.add('ch03-diagram');
  const d = mountDiagram(host, (w) => (w >= 690 ? wide(w) : narrow(Math.max(w, 240))));
  const off = onLangChange(() => d.rebuild());
  return { ...d, stop() { off(); d.stop(); } };
}
