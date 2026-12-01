// Widget: the learning-rate schedule. The engine's warmupCosine drawn for the settings of four sliders, with the
// size presets of the GPT playground as a dashed reference curve.

import { slider, segmented } from '../../ui/controls.js';
import { el, path as svgPath, circle, line, rect } from '../../ui/svg.js';
import { h, clamp, onResize } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch11.js';
import { warmupCosine } from '../../engine/index.js';
import { PLAYGROUND_DEFAULT, PRESET_IDS, presetSchedule, sample } from './schedule-core.js';
import { frame, pathD } from './plot.js';
import { makeGrid, nearestIndex } from './lr-grid.js';

const tr = (k, v) => t(S, k, v);
const short = (v) => String(Number(v.toPrecision(2)));
const GRID = makeGrid(-6, -1);
export function mountSchedule(host) {
  const startPreset = presetSchedule(PLAYGROUND_DEFAULT);
  const state = { preset: PLAYGROUND_DEFAULT, look: Math.round(startPreset.totalSteps / 2), zoom: 'all' };
  let sl = {}, presetSeg, viewSeg, plotHost, readout, stopResize = null, plot = null;

  const settings = () => ({
    warmupSteps: Math.round(sl.warmup.get()), totalSteps: Math.round(sl.total.get()),
    maxLr: GRID[sl.maxLr.get()], minLr: Math.min(GRID[sl.minLr.get()], GRID[sl.maxLr.get()]),
  });

  const raw = () => ({ // the slider positions as they are (settings() clamps the floor to the peak)
    warmupSteps: Math.round(sl.warmup.get()), totalSteps: Math.round(sl.total.get()), maxLr: GRID[sl.maxLr.get()], minLr: GRID[sl.minLr.get()],
  });

  function build() {
    if (sl.warmup) held = raw(); // a language change builds the sliders again: start them where the reader left them
    stopResize?.();
    presetSeg = segmented({
      label: tr('ch11-sch-preset'),
      options: PRESET_IDS.map((id) => ({ value: id, label: tr(`ch11-sch-preset-${id}`) })),
      value: state.preset,
      onChange: (id) => choose(id),
    });
    viewSeg = segmented({
      label: tr('ch11-sch-view'),
      options: [{ value: 'all', label: tr('ch11-sch-view-all') }, { value: 'zoom', label: tr('ch11-sch-view-zoom') }],
      value: state.zoom,
      onChange: (v) => { state.zoom = v; drawPlot(); },
    });
    const lrOpts = (v) => ({ min: 0, max: GRID.length - 1, step: 1, value: nearestIndex(GRID, v), format: (x) => short(GRID[x]), onInput: () => changed() });
    const mk = (key, label, opts) => { sl[key] = slider({ label, ...opts }); return sl[key].el; };
    const cur = settings0();
    const warm = mk('warmup', tr('ch11-sch-warmup'), { min: 0, max: 1000, step: 10, value: cur.warmupSteps, format: (v) => String(Math.round(v)), onInput: () => changed() });
    const total = mk('total', tr('ch11-sch-total'), { min: 200, max: 10000, step: 100, value: cur.totalSteps, format: (v) => String(Math.round(v)), onInput: () => changed() });
    const maxLr = mk('maxLr', tr('ch11-sch-max'), lrOpts(cur.maxLr));
    const minLr = mk('minLr', tr('ch11-sch-min'), lrOpts(cur.minLr));
    const look = mk('look', tr('ch11-sch-look'), { min: 0, max: cur.totalSteps, step: 1, value: state.look, format: (v) => String(Math.round(v)), onInput: (v) => { state.look = v; markLook(); } });
    plotHost = h('div', { class: 'ch11-schplot' });
    readout = h('p', { class: 'ch11-status', role: 'status', 'aria-live': 'polite' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch11-sch-title') }),
      h('div', { class: 'widget-row ch11-row' }, presetSeg.el, viewSeg.el),
      h('div', { class: 'ch11-sliders' }, warm, total, maxLr, minLr),
      plotHost,
      h('div', { class: 'ch11-sliders ch11-look' }, look),
      readout,
      h('p', { class: 'widget-caption', text: tr('ch11-sch-cap') }));
    stopResize = onResize(plotHost, () => drawPlot());
    changed();
  }

  let held = null;
  function settings0() {
    if (!held) held = { ...startPreset };
    return held;
  }

  function choose(id) {
    state.preset = id;
    const p = presetSchedule(id);
    held = { ...p };
    sl.warmup.set(p.warmupSteps, { silent: true });
    sl.total.set(p.totalSteps, { silent: true });
    sl.maxLr.set(nearestIndex(GRID, p.maxLr), { silent: true });
    sl.minLr.set(nearestIndex(GRID, p.minLr), { silent: true });
    changed();
  }

  function changed() {
    const s = settings();
    // warm-up must be shorter than the whole run
    if (s.warmupSteps >= s.totalSteps) { s.warmupSteps = s.totalSteps - 1; sl.warmup.set(s.warmupSteps, { silent: true }); }
    sl.look.setRange(0, s.totalSteps, 1);
    state.look = clamp(state.look, 0, s.totalSteps);
    sl.look.set(state.look, { silent: true });
    drawPlot();
  }

  function drawPlot() {
    const s = settings();
    const ref = presetSchedule(state.preset);
    const W = Math.max(260, Math.round(plotHost.clientWidth || 320));
    const H = Math.round(clamp(W * 0.5, 220, 320));
    const top = Math.max(s.maxLr, ref.maxLr) * 1.1;
    const yTicks = niceTicks(top);
    const whole = Math.max(s.totalSteps, ref.totalSteps);
    // "first steps": about four warm-ups wide (at least 200 steps), so the rise is a visible slope
    const xMax = state.zoom === 'zoom' ? Math.min(whole, Math.max(200, 4 * Math.max(s.warmupSteps, ref.warmupSteps))) : whole;
    const fr = frame({
      width: W, height: H, xRange: [0, xMax], yRange: [0, yTicks[yTicks.length - 1]], xTicks: xTicksFor(xMax), yTicks,
      xLabel: tr('ch11-sch-axis-x'), yLabel: tr('ch11-sch-axis-y'), label: tr('ch11-sch-plot-aria'),
      fmtX: (v) => String(v), fmtY: (v) => (v === 0 ? '0' : short(v)), left: 62,
    });
    const pts = sample(s, Math.min(s.totalSteps, xMax));
    fr.layer.append(svgPath(pathD(pts.xs, pts.ys, fr.X, fr.Y), { class: 'ch11-sch-line', fill: 'none' }));
    const refPts = sample(ref, Math.min(ref.totalSteps, xMax));
        fr.layer.append(svgPath(pathD(refPts.xs, refPts.ys, fr.X, fr.Y), { class: 'ch11-ref-line', fill: 'none' }));
    if (s.warmupSteps > 0) fr.layer.append(line(fr.X(s.warmupSteps), fr.plot.t, fr.X(s.warmupSteps), fr.plot.t + fr.plot.h, { class: 'ch11-guide' }));
    fr.layer.append(rect(fr.X(0), fr.plot.t, Math.max(0, fr.X(s.warmupSteps) - fr.X(0)), fr.plot.h, { class: 'ch11-warm-band' }));
    const guide = line(0, fr.plot.t, 0, fr.plot.t + fr.plot.h, { class: 'ch11-look-line' });
    const dot = circle(0, 0, 6, { class: 'ch11-look-dot' });
    fr.over.append(guide, dot);
    // legend as text under the plot, drawn in HTML by the caption; direct labels inside the plot
    // starts to the right of the warm-up line, so the label never sits on it
    const yoursX = Math.max(fr.plot.l + 8, s.warmupSteps > 0 ? fr.X(s.warmupSteps) + 14 : 0);
    fr.over.append(el('text', { x: yoursX, y: fr.plot.t + 16, class: 'ch11-direct', text: tr('ch11-sch-yours') }));
    // the dashed curve's label goes on a second line when the two labels would not fit side by side (narrow plots, longer languages)
    const refText = tr('ch11-sch-ref', { name: tr(`ch11-sch-preset-${state.preset}`) });
    const twoLines = (tr('ch11-sch-yours').length + refText.length) * 7.2 + 40 > fr.plot.l + fr.plot.w - yoursX;
    fr.over.append(el('text', { x: fr.plot.l + fr.plot.w - 8, y: fr.plot.t + (twoLines ? 34 : 16), 'text-anchor': 'end', class: 'ch11-direct ch11-direct-ref', text: refText }));
    plotHost.replaceChildren(fr.root);
    plot = { fr, guide, dot, xMax };
    const hit = rect(fr.plot.l, fr.plot.t, fr.plot.w, fr.plot.h, { fill: 'transparent', class: 'ch11-hit' });
    fr.root.append(hit);
    const toStep = (e) => {
      const r = fr.root.getBoundingClientRect();
      return clamp(Math.round(((e.clientX - r.left - fr.plot.l) / fr.plot.w) * xMax), 0, Math.min(s.totalSteps, xMax));
    };
    let dragging = false;
    hit.style.touchAction = 'pan-y';
    hit.addEventListener('pointerdown', (e) => { dragging = true; hit.setPointerCapture(e.pointerId); state.look = toStep(e); sl.look.set(state.look, { silent: true }); markLook(); });
    hit.addEventListener('pointermove', (e) => { if (dragging) { state.look = toStep(e); sl.look.set(state.look, { silent: true }); markLook(); } });
    hit.addEventListener('pointerup', () => { dragging = false; });
    hit.addEventListener('pointercancel', () => { dragging = false; });
    markLook();
  }

  function phaseOf(step, s) {
    if (step < s.warmupSteps) return 'warm';
    if (step >= s.totalSteps) return 'end';
    return 'decay';
  }

  function markLook() {
    if (!plot) return;
    const s = settings();
    const f = warmupCosine(s);
    const step = clamp(state.look, 0, s.totalSteps);
    const lr = f(step);
    const x = plot.fr.X(step), y = plot.fr.Y(lr);
    // in the zoomed view a step beyond the right edge has no place in the picture; the read-out still gives its value
    const shown = step <= plot.xMax;
    plot.guide.style.display = shown ? '' : 'none';
    plot.dot.style.display = shown ? '' : 'none';
    plot.guide.setAttribute('x1', x); plot.guide.setAttribute('x2', x);
    plot.dot.setAttribute('cx', x); plot.dot.setAttribute('cy', y);
    readout.textContent = tr('ch11-sch-read', { step, lr: lr.toPrecision(3), phase: tr(`ch11-sch-phase-${phaseOf(step, s)}`) });
  }

  function niceTicks(top) {
    const raw = top / 4;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].find((m) => m * mag >= raw) * mag;
    const ticks = [];
    for (let v = 0; v <= top + step * 0.999; v += step) ticks.push(+v.toPrecision(10));
    return ticks;
  }
  function xTicksFor(xMax) {
    const raw = xMax / 5;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].find((m) => m * mag >= raw) * mag;
    const ticks = [];
    for (let v = 0; v <= xMax + 1e-9; v += step) ticks.push(v);
    return ticks;
  }

  build();
  onLangChange(build);
  return {
    sliders: sl, choose,
    setZoom: (v) => { viewSeg.set(v); },
    markerShown: () => plot.dot.style.display !== 'none',
    xMax: () => plot.xMax,
    settings,
    setLook: (n) => { state.look = n; sl.look.set(n); markLook(); },
    readoutText: () => readout.textContent,
    get lineD() { return plotHost.querySelector('.ch11-sch-line')?.getAttribute('d') ?? ''; },
    plotTo: () => plot,
  };
}
