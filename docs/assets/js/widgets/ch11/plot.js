// A small SVG plot frame for chapter 11: axes, light grid, ticks (12 px, ink-2) and the two scale functions.
// The widgets draw their curves into `layer` (clipped to the plot area) and `over` (not clipped).

import { el, svg, g, line, rect } from '../../ui/svg.js';

/**
 * frame({ width, height, xRange, yRange, xTicks, yTicks, xLabel, yLabel, label, yLog, fmtX, fmtY })
 * yLog: the y axis is logarithmic; yRange is then [lowest, highest] (both > 0) and yTicks are the values to mark.
 * Returns { root, layer, over, X, Y, plot: {l, t, w, h} }.
 */
export function frame({ width, height, xRange, yRange, xTicks, yTicks, xLabel, yLabel, label, yLog = false, fmtX = String, fmtY = String, left }) {
  const m = { l: left ?? (yLabel ? 52 : 42), r: 12, t: 10, b: xLabel ? 46 : 28 };
  const pw = Math.max(60, width - m.l - m.r), ph = Math.max(60, height - m.t - m.b);
  const X = (x) => m.l + ((x - xRange[0]) / (xRange[1] - xRange[0])) * pw;
  const lo = yLog ? Math.log10(yRange[0]) : yRange[0];
  const hi = yLog ? Math.log10(yRange[1]) : yRange[1];
  const Y = (y) => m.t + ph - (((yLog ? Math.log10(Math.max(y, 1e-300)) : y) - lo) / (hi - lo)) * ph;
  const root = svg(width, height, { label, responsive: false, cls: 'ch11-svg' });
  root.setAttribute('width', width);
  root.setAttribute('height', height);
  const grid = g({ class: 'ch11-grid' });
  for (const v of yTicks) {
    grid.append(line(m.l, Y(v), m.l + pw, Y(v), { class: 'ch11-gridline' }));
    grid.append(el('text', { x: m.l - 7, y: Y(v), 'text-anchor': 'end', 'dominant-baseline': 'central', class: 'ch11-tick', text: fmtY(v) }));
  }
  for (const v of xTicks) {
    grid.append(line(X(v), m.t, X(v), m.t + ph, { class: 'ch11-gridline' }));
    // a tick label at the right edge would stick out of the picture: end it at the tick instead of centring it
    const atEnd = X(v) + 4 * String(fmtX(v)).length > width;
    grid.append(el('text', { x: X(v), y: m.t + ph + 17, 'text-anchor': atEnd ? 'end' : 'middle', class: 'ch11-tick', text: fmtX(v) }));
  }
  grid.append(rect(m.l, m.t, pw, ph, { class: 'ch11-frame', fill: 'none' }));
  if (xLabel) grid.append(el('text', { x: m.l + pw / 2, y: height - 6, 'text-anchor': 'middle', class: 'ch11-axis-label', text: xLabel }));
  if (yLabel) grid.append(el('text', { transform: `translate(13 ${m.t + ph / 2}) rotate(-90)`, 'text-anchor': 'middle', class: 'ch11-axis-label', text: yLabel }));
  const clip = `ch11-pclip-${Math.random().toString(36).slice(2, 8)}`;
  const clipPath = el('clipPath', { id: clip }, [rect(m.l, m.t, pw, ph)]);
  const layer = g({ 'clip-path': `url(#${clip})` });
  const over = g({});
  root.append(clipPath, grid, layer, over);
  return { root, layer, over, X, Y, plot: { l: m.l, t: m.t, w: pw, h: ph } };
}

/** An SVG path through the points after the scales. Non-finite values are skipped (the line breaks). */
export function pathD(xs, ys, X, Y) {
  let d = '';
  let pen = false;
  for (let i = 0; i < xs.length; i++) {
    const py = Y(ys[i]);
    if (!Number.isFinite(py)) { pen = false; continue; }
    const cy = Math.max(-5000, Math.min(5000, py));
    d += `${pen ? 'L' : 'M'}${X(xs[i]).toFixed(1)} ${cy.toFixed(1)}`;
    pen = true;
  }
  return d;
}
