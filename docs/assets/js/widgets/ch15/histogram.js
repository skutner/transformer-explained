// The weight histogram of the quantization widget: one matrix, rounded to a grid. Everything is drawn in "steps": one channel in
// weight units (grid lines at q × s), or the whole matrix in units of each channel's own step (w / s), where every channel has
// the same grid 0, ±1, …, ±qmax. Pure functions: `histogramData` computes the bars; `drawHistogram` turns them into SVG.

import { svg, el, g, line, rect } from '../../ui/svg.js';
import { channelValues, histogram, levelCounts } from './quant-core.js';

/**
 * The numbers behind the picture.
 * @param view  Q.matrixView(...)
 * @param mode  'channel' (one channel, weight units) or 'matrix' (all channels, in steps)
 * @param channel the channel to show in 'channel' mode
 * @param bins  the number of fine bins of the original weights
 */
export function histogramData(view, mode, channel, bins = 60) {
  const { qmax } = view;
  let weights, qs, scale = null, unit = 1;
  if (mode === 'channel') {
    const ch = channelValues(view, channel);
    weights = ch.w; qs = ch.q; scale = ch.scale; unit = scale;
  } else {
    weights = new Array(view.w.length); qs = Array.from(view.q);
    for (let i = 0; i < view.w.length; i++) weights[i] = view.w[i] / view.scale[view.channelOf(i)];
  }
  // x axis: in steps from −qmax − ½ to qmax + ½ (the end cells of the grid); in channel mode multiplied by the scale for the labels
  const lo = -qmax - 0.5, hi = qmax + 0.5;
  const stepsOf = mode === 'channel' ? weights.map((w) => w / scale) : weights;
  const fine = histogram(stepsOf, lo, hi, bins);
  const finePerStep = fine.map((c) => c / ((hi - lo) / bins)); // weights per step of the grid: comparable with a level's count
  const levels = levelCounts(qs, qmax);
  const n = weights.length;
  return { mode, qmax, lo, hi, bins, fine, finePerStep, levels, n, scale, unit, channel, maxLevel: Math.max(...levels), maxFine: Math.max(...finePerStep), usedLevels: levels.filter((c) => c > 0).length };
}

/**
 * Draw the histogram into a new svg of the given width. Text is at least 12 px. `labels` are the (already translated) texts.
 * The dark bars are the grid: how many weights were rounded to each integer. The light bars are the weights before rounding.
 */
export function drawHistogram(data, { width, labels, height = 220 }) {
  const yMax0 = Math.max(data.maxLevel, data.maxFine, 1) * 1.08;
  const m = { l: 30 + 7.5 * String(Math.round(yMax0)).length, r: 12, t: 12, b: 50 };
  const pw = Math.max(80, width - m.l - m.r), ph = height - m.t - m.b;
  const root = svg(width, height, { label: labels.aria, responsive: false, cls: 'ch15-svg' });
  root.setAttribute('width', width);
  root.setAttribute('height', height);
  const { lo, hi, qmax } = data;
  const X = (v) => m.l + ((v - lo) / (hi - lo)) * pw;
  const yMax = Math.max(data.maxLevel, data.maxFine, 1) * 1.08;
  const Y = (c) => m.t + ph - (c / yMax) * ph;
  const grid = g({ class: 'ch15-grid' });
  const yticks = niceCounts(yMax);
  for (const v of yticks) {
    grid.append(line(m.l, Y(v), m.l + pw, Y(v), { class: v === 0 ? 'ch15-axis' : 'ch15-gridline' }));
    grid.append(el('text', { x: m.l - 6, y: Y(v), 'text-anchor': 'end', 'dominant-baseline': 'central', class: 'ch15-tick', text: String(v) }));
  }
  root.append(grid);
  // the light bars: the original weights, in fine bins
  const fineW = pw / data.bins;
  const bars = g({ class: 'ch15-fine' });
  data.finePerStep.forEach((c, i) => {
    if (c <= 0) return;
    bars.append(rect(m.l + i * fineW + 0.5, Y(c), Math.max(1, fineW - 1), Y(0) - Y(c), { class: 'ch15-bar-fine' }));
  });
  root.append(bars);
  // the dark bars: one per grid level
  const stepPx = pw / (hi - lo);
  const levelW = Math.max(2, Math.min(stepPx * 0.42, 22));
  const lev = g({ class: 'ch15-levels' });
  data.levels.forEach((c, i) => {
    const q = i - qmax;
    const x = X(q);
    if (stepPx >= 8) lev.append(line(x, m.t, x, Y(0), { class: 'ch15-levelline' }));
    if (c > 0) lev.append(rect(x - levelW / 2, Y(c), levelW, Y(0) - Y(c), { class: 'ch15-bar-level' }));
  });
  root.append(lev);
  // x axis: in steps, with the weight value under it in channel mode
  const ticks = qmax === 7 ? [-7, -4, 0, 4, 7] : [-127, -64, 0, 64, 127];
  const fmtW = (v) => (v * data.unit).toFixed(3).replace('-', '−');
  for (const q of ticks) {
    grid.append(el('text', { x: X(q), y: m.t + ph + 16, 'text-anchor': 'middle', class: 'ch15-tick', text: String(q).replace('-', '−') }));
    if (data.mode === 'channel') grid.append(el('text', { x: X(q), y: m.t + ph + 31, 'text-anchor': 'middle', class: 'ch15-tick ch15-tick-2', text: fmtW(q) }));
  }
  grid.append(el('text', { x: m.l + pw / 2, y: height - 4, 'text-anchor': 'middle', class: 'ch15-axis-label', text: data.mode === 'channel' ? labels.xChannel : labels.xMatrix }));
  grid.append(el('text', { transform: `translate(12 ${m.t + ph / 2}) rotate(-90)`, 'text-anchor': 'middle', class: 'ch15-axis-label', text: labels.y }));
  return root;
}

function niceCounts(max) {
  const raw = max / 4;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const f = raw / pow;
  const step = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * pow;
  const out = [];
  for (let v = 0; v <= max; v += step) out.push(Math.round(v));
  return out;
}
