// A small log-scale line plot as SVG, for the finite-difference widget and the depth experiment. Everything is drawn at
// the width it is given (see mountDiagram in ui/svg.js), the text is 12 px or more, and every series is also named in
// a legend, so colour is never the only cue.

import { svg, el, g, line, rect, path, label, circle } from '../../ui/svg.js';

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
export const pow10 = (e) => `10${String(e).replace('-', '−').split('').map((c) => SUP[c === '−' ? '-' : c] ?? c).join('')}`;

/**
 * @param {number} width svg width in px
 * @param {{
 *   height?: number, ariaLabel: string,
 *   x: { min: number, max: number, ticks: number[], format: (v:number)=>string, label: string },
 *   y: { minExp: number, maxExp: number, step?: number, label: string },
 *   series: Array<{ id: string, label: string, color: string, dash?: string, points: Array<{x:number, y:number}> }>,
 *   hlines?: Array<{ y: number, label: string }>,
 *   marker?: { x: number, label?: string },
 *   dots?: Array<{ x: number, y: number, series: string }>,
 * }} spec
 */
export function logPlot(width, spec) {
  const narrow = width < 460;
  // legend rows first: the plot area is what is left
  const rows = [[]];
  let used = 0;
  const leftPad = narrow ? 8 : 12;
  for (const s of spec.series) {
    const tw = s.label.length * 6.8 + 40;
    if (used + tw > width - 2 * leftPad && rows[rows.length - 1].length) { rows.push([]); used = 0; }
    rows[rows.length - 1].push({ s, x: leftPad + used });
    used += tw;
  }
  const legendH = rows.length * 20 + 4;
  const m = { l: narrow ? 56 : 64, r: 14, t: 12, b: 44 + legendH };
  const height = (spec.height || (narrow ? 250 : 290)) + legendH;
  const w = width - m.l - m.r, hh = height - m.t - m.b;
  const root = svg(width, height, { label: spec.ariaLabel, cls: 'diagram ch10-plot' });
  const { x, y } = spec;
  const sx = (v) => m.l + ((v - x.min) / (x.max - x.min)) * w;
  const lo = y.minExp, hi = y.maxExp;
  const sy = (v) => {
    const e = v > 0 ? Math.log10(v) : lo;
    return m.t + (1 - (Math.min(hi, Math.max(lo, e)) - lo) / (hi - lo)) * hh;
  };
  const step = y.step || (hi - lo > 14 ? 4 : hi - lo > 8 ? 2 : 1);
  const frame = g({ class: 'ch10-plot-frame' });
  frame.append(rect(m.l, m.t, w, hh, { class: 'ch10-plot-bg' }));
  for (let e = Math.ceil(lo / step) * step; e <= hi; e += step) {
    const yy = sy(10 ** e);
    frame.append(line(m.l, yy, m.l + w, yy, { class: 'ch10-grid' }));
    frame.append(label(m.l - 6, yy, pow10(e), { anchor: 'end', size: 12, cls: 'ch10-tick' }));
  }
  for (const t of x.ticks) {
    const xx = sx(t);
    frame.append(line(xx, m.t, xx, m.t + hh, { class: 'ch10-grid' }));
    frame.append(label(xx, m.t + hh + 14, x.format(t), { size: 12, cls: 'ch10-tick' }));
  }
  frame.append(rect(m.l, m.t, w, hh, { class: 'ch10-plot-border' }));
  frame.append(label(m.l + w / 2, m.t + hh + 34, x.label, { size: 12, weight: 600, cls: 'ch10-axis-label' }));
  const yl = label(0, 0, y.label, { size: 12, weight: 600, cls: 'ch10-axis-label' });
  yl.setAttribute('transform', `translate(14 ${m.t + hh / 2}) rotate(-90)`);
  frame.append(yl);
  root.append(frame);

  const clip = `ch10-clip-${Math.random().toString(36).slice(2, 8)}`;
  root.append(el('clipPath', { id: clip }, [rect(m.l, m.t - 2, w, hh + 4)]));
  const body = g({ 'clip-path': `url(#${clip})` });
  for (const hl of spec.hlines || []) {
    const yy = sy(hl.y);
    body.append(line(m.l, yy, m.l + w, yy, { class: 'ch10-hline' }));
  }
  for (const s of spec.series) {
    let d = '';
    s.points.forEach((p, i) => { d += `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)} `; });
    body.append(path(d, { class: 'ch10-curve', stroke: s.color, 'stroke-dasharray': s.dash || null }));
  }
  if (spec.marker) {
    const xx = sx(spec.marker.x);
    body.append(line(xx, m.t, xx, m.t + hh, { class: 'ch10-marker' }));
  }
  for (const d of spec.dots || []) {
    const s = spec.series.find((q) => q.id === d.series);
    body.append(circle(sx(d.x), sy(d.y), 5.5, { class: 'ch10-dot', stroke: s ? s.color : null }));
  }
  root.append(body);
  // labels of the horizontal reference lines, drawn over the clip so they stay readable
  for (const hl of spec.hlines || []) {
    const yy = sy(hl.y);
    root.append(label(m.l + w - 4, yy - 9, hl.label, { anchor: 'end', size: 12, cls: 'dtext-on-line ch10-hlabel' }));
  }
  // legend under the axis title
  rows.forEach((row, r) => {
    const ly = m.t + hh + 52 + r * 20;
    for (const { s, x: lx } of row) {
      root.append(line(lx, ly, lx + 22, ly, { class: 'ch10-curve', stroke: s.color, 'stroke-dasharray': s.dash || null }));
      root.append(label(lx + 28, ly, s.label, { anchor: 'start', size: 12 }));
    }
  });
  root.__geom = { sx, sy, m, w, hh };
  return root;
}
