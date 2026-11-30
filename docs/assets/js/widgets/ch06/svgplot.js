// A small SVG plot frame for chapter 6: axes, grid, ticks (12 px text, ink color) and the two scale functions.
// The widgets draw their curves into `layer` and keep their own overlay for the pointer.

import { el, svg, g, line, rect } from '../../ui/svg.js';
import { niceTicks, formatNumber } from '../../ui/util.js';

/**
 * frame({ width, height, xRange, yRange, xTicks, yTicks, xLabel, yLabel, label })
 * Returns { root, layer, X, Y, plot: {l, t, w, h} }. `yTicks` may be an array; otherwise round ticks are chosen.
 */
export function frame({ width, height, xRange, yRange, xTicks, yTicks, xLabel, yLabel, label, fmt = (v) => formatNumber(v, 2) }) {
  const m = { l: yLabel ? 44 : 34, r: 12, t: 10, b: xLabel ? 44 : 28 };
  const pw = Math.max(40, width - m.l - m.r), ph = Math.max(40, height - m.t - m.b);
  const X = (x) => m.l + ((x - xRange[0]) / (xRange[1] - xRange[0])) * pw;
  const Y = (y) => m.t + ph - ((y - yRange[0]) / (yRange[1] - yRange[0])) * ph;
  const root = svg(width, height, { label, responsive: false, cls: 'ch06-svg' });
  root.setAttribute('width', width);
  root.setAttribute('height', height);
  const grid = g({ class: 'ch06-grid' });
  const yt = yTicks || niceTicks(yRange[0], yRange[1], 5).ticks.filter((v) => v >= yRange[0] - 1e-9 && v <= yRange[1] + 1e-9);
  for (const v of yt) {
    grid.append(line(m.l, Y(v), m.l + pw, Y(v), { class: v === 0 ? 'ch06-axis' : 'ch06-gridline' }));
    grid.append(el('text', { x: m.l - 6, y: Y(v), 'text-anchor': 'end', 'dominant-baseline': 'central', class: 'ch06-tick', text: fmt(v) }));
  }
  const xt = xTicks || niceTicks(xRange[0], xRange[1], Math.max(2, Math.floor(pw / 70))).ticks.filter((v) => v >= xRange[0] - 1e-9 && v <= xRange[1] + 1e-9);
  for (const v of xt) {
    grid.append(line(X(v), m.t, X(v), m.t + ph, { class: v === 0 ? 'ch06-axis' : 'ch06-gridline' }));
    grid.append(el('text', { x: X(v), y: m.t + ph + 16, 'text-anchor': 'middle', class: 'ch06-tick', text: fmt(v) }));
  }
  grid.append(rect(m.l, m.t, pw, ph, { class: 'ch06-frame', fill: 'none' }));
  if (xLabel) grid.append(el('text', { x: m.l + pw / 2, y: height - 6, 'text-anchor': 'middle', class: 'ch06-axis-label', text: xLabel }));
  if (yLabel) grid.append(el('text', { transform: `translate(12 ${m.t + ph / 2}) rotate(-90)`, 'text-anchor': 'middle', class: 'ch06-axis-label', text: yLabel }));
  const clip = `ch06-clip-${Math.random().toString(36).slice(2, 8)}`;
  const clipPath = el('clipPath', { id: clip }, [rect(m.l, m.t, pw, ph)]);
  const layer = g({ 'clip-path': `url(#${clip})` });
  root.append(clipPath, grid, layer);
  return { root, layer, X, Y, plot: { l: m.l, t: m.t, w: pw, h: ph } };
}

/** An SVG path through the points (xs[i], ys[i]) after the scales. */
export function pathD(xs, ys, X, Y) {
  let d = '';
  for (let i = 0; i < xs.length; i++) d += `${i ? 'L' : 'M'}${X(xs[i]).toFixed(1)} ${Y(ys[i]).toFixed(1)}`;
  return d;
}
