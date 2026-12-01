// A small SVG plot frame for chapter 9: axes, grid, ticks (12 px text) and the two scale functions.
// The widgets draw their curves into `layer` and keep their own overlay for the pointer.

import { el, svg, g, line, rect } from '../../ui/svg.js';
import { formatNumber } from '../../ui/util.js';

/**
 * frame({ width, height, xScale, xRange, yRange, xTicks, yTicks, xLabel, yLabel, label })
 * xScale 'linear' or 'log' (xRange must be above 0 for log). Returns { root, layer, X, Y, plot: {l, t, w, h} }.
 */
export function frame({ width, height, xScale = 'linear', xRange, yRange, xTicks, yTicks, xLabel, yLabel, label, fmt = (v) => formatNumber(v, 3) }) {
  const m = { l: yLabel ? 46 : 36, r: 16, t: 12, b: xLabel ? 52 : 36 };
  const pw = Math.max(40, width - m.l - m.r), ph = Math.max(40, height - m.t - m.b);
  const fx = xScale === 'log' ? Math.log : (v) => v;
  const X = (x) => m.l + ((fx(x) - fx(xRange[0])) / (fx(xRange[1]) - fx(xRange[0]))) * pw;
  const Y = (y) => m.t + ph - ((y - yRange[0]) / (yRange[1] - yRange[0])) * ph;
  const root = svg(width, height, { label, responsive: false, cls: 'ch09-svg' });
  root.setAttribute('width', width);
  root.setAttribute('height', height);
  const grid = g({ class: 'ch09-grid' });
  for (const v of yTicks) {
    grid.append(line(m.l, Y(v), m.l + pw, Y(v), { class: v === 0 ? 'ch09-axis' : 'ch09-gridline' }));
    grid.append(el('text', { x: m.l - 6, y: Y(v), 'text-anchor': 'end', 'dominant-baseline': 'central', class: 'ch09-tick', text: fmt(v) }));
  }
  for (const v of xTicks) {
    grid.append(line(X(v), m.t, X(v), m.t + ph, { class: 'ch09-gridline' }));
    grid.append(el('text', { x: X(v), y: m.t + ph + 22, 'text-anchor': 'middle', class: 'ch09-tick', text: fmt(v) }));
  }
  grid.append(rect(m.l, m.t, pw, ph, { class: 'ch09-frame', fill: 'none' }));
  if (xLabel) grid.append(el('text', { x: m.l + pw / 2, y: height - 6, 'text-anchor': 'middle', class: 'ch09-axis-label', text: xLabel }));
  if (yLabel) grid.append(el('text', { transform: `translate(13 ${m.t + ph / 2}) rotate(-90)`, 'text-anchor': 'middle', class: 'ch09-axis-label', text: yLabel }));
  const clipId = `ch09-clip-${Math.random().toString(36).slice(2, 8)}`;
  const layer = g({ 'clip-path': `url(#${clipId})` });
  root.append(el('clipPath', { id: clipId }, [rect(m.l - 10, m.t - 8, pw + 20, ph + 16)]), grid, layer);
  return { root, layer, X, Y, plot: { l: m.l, t: m.t, w: pw, h: ph } };
}

/** An SVG path through the points (xs[i], ys[i]) after the scales. */
export function pathD(xs, ys, X, Y) {
  let d = '';
  for (let i = 0; i < xs.length; i++) d += `${i ? 'L' : 'M'}${X(xs[i]).toFixed(1)} ${Y(ys[i]).toFixed(1)}`;
  return d;
}
