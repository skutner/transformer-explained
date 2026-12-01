// Widget: the loss-landscape race. SGD, momentum, Adam and AdamW start from the same point on a 2-D surface; the
// paths are drawn live. The update rules are the engine's own optimizer classes (see race-core.js).

import { slider, segmented, button } from '../../ui/controls.js';
import { el, line, circle, rect } from '../../ui/svg.js';
import { h, clamp } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch11.js';
import { SURFACES, SURFACE_IDS } from './surfaces.js';
import { Race, KINDS, DEFAULT_SETTINGS } from './race-core.js';
import { SurfaceView, LOOK } from './surface-view.js';
import { sig } from './format.js';
import { makeGrid, nearestIndex } from './lr-grid.js';

const tr = (k, v) => t(S, k, v);
export const STATIC_STEPS = 60; // the picture at load already holds this many steps
export const MAX_STEPS = 600;
const RATES = { slow: 6, normal: 20, fast: 80 }; // steps per second

const f3 = (v) => sig(v);
const fmtLr = (v) => sig(v);
/** The learning rates the sliders offer (see lr-grid.js), so the round values of the page are on the grid. */
export const LR_GRID = makeGrid(-4, -1);
LR_GRID.push(1);
const lrIndex = (x) => nearestIndex(LR_GRID, x);

function swatch(kind) {
  const look = LOOK[kind];
  const s = el('svg', { class: 'ch11-key', viewBox: '0 0 44 14', 'aria-hidden': 'true', focusable: 'false' });
  s.append(line(2, 7, 42, 7, { stroke: look.color, 'stroke-width': 3, 'stroke-dasharray': look.dash, 'stroke-linecap': 'round' }));
  const m = look.shape;
  const cx = 38, cy = 7, r = 4.5;
  if (m === 'circle') s.append(circle(cx, cy, r, { fill: look.color }));
  else if (m === 'square') s.append(rect(cx - r, cy - r, 2 * r, 2 * r, { fill: look.color }));
  else if (m === 'triangle') s.append(el('path', { d: `M${cx} ${cy - 5.5}L${cx + 5.4} ${cy + 3.8}L${cx - 5.4} ${cy + 3.8}Z`, fill: look.color }));
  else s.append(el('path', { d: `M${cx} ${cy - 6}L${cx + 6} ${cy}L${cx} ${cy + 6}L${cx - 6} ${cy}Z`, fill: look.color }));
  return s;
}

export function mountRace(host) {
  const state = { surface: 'valley', speed: 'normal', running: false };
  let race, view, raf = null, lastTs = 0, acc = 0;
  let sg, speedSeg, runBtn, stepBtn, resetBtn, table, status, live, caption, sliders = {};

  const surface = () => SURFACES[state.surface];
  const settingsFromSliders = () => ({
    lrSgd: LR_GRID[sliders.lrSgd.get()], lrAdam: LR_GRID[sliders.lrAdam.get()], momentum: sliders.momentum.get(),
    beta1: sliders.beta1.get(), beta2: sliders.beta2.get(), weightDecay: sliders.decay.get(),
  });

  /** Builds every control and the picture. `keep` carries the reader's slider values over a language change. */
  function build(keep = null) {
    view?.destroy(); // the old picture's observer and theme and pixel-ratio listeners go with it
    sg = segmented({
      label: tr('ch11-race-surface'),
      options: SURFACE_IDS.map((id) => ({ value: id, label: tr(`ch11-surf-${id}`) })),
      value: state.surface,
      onChange: (v) => selectSurface(v),
    });
    speedSeg = segmented({
      label: tr('ch11-race-speed'),
      options: Object.keys(RATES).map((k) => ({ value: k, label: tr(`ch11-speed-${k}`) })),
      value: state.speed,
      onChange: (v) => { state.speed = v; },
    });
    runBtn = button({ label: tr('ch11-run'), variant: 'primary', icon: 'play', onClick: () => (state.running ? pause() : play()) });
    stepBtn = button({ label: tr('ch11-step'), onClick: () => { pause(); stepOnce(1); } });
    resetBtn = button({ label: tr('ch11-reset'), onClick: () => { pause(); race.reset(race.start); refresh(); } });

    const mk = (key, label, opts) => {
      sliders[key] = slider({ label, ...opts });
      return sliders[key].el;
    };
    const start = { ...DEFAULT_SETTINGS, ...(keep || {}) };
    const lrOpts = (init) => ({
      min: 0, max: LR_GRID.length - 1, step: 1, value: lrIndex(init), format: (v) => fmtLr(LR_GRID[v]),
      onInput: () => applySettings(),
    });
    const sgdLr = mk('lrSgd', tr('ch11-race-lr-sgd'), lrOpts(keep ? keep.lrSgd : surface().lrSgd));
    const adamLr = mk('lrAdam', tr('ch11-race-lr-adam'), lrOpts(keep ? keep.lrAdam : surface().lrAdam));
    const mom = mk('momentum', tr('ch11-race-mu'), { min: 0, max: 0.99, step: 0.01, value: start.momentum, format: (v) => v.toFixed(2), onInput: () => applySettings() });
    const b1 = mk('beta1', tr('ch11-race-b1'), { min: 0, max: 0.99, step: 0.01, value: start.beta1, format: (v) => v.toFixed(2), onInput: () => applySettings() });
    const b2 = mk('beta2', tr('ch11-race-b2'), { min: 0.8, max: 0.999, step: 0.001, value: start.beta2, format: (v) => v.toFixed(3), onInput: () => applySettings() });
    const dec = mk('decay', tr('ch11-race-wd'), { min: 0, max: 1, step: 0.01, value: start.weightDecay, format: (v) => v.toFixed(2), onInput: () => applySettings() });

    const stageHost = h('div', { class: 'ch11-view-host' });
    const stageWrap = h('div', {
      class: 'ch11-stage-wrap', tabindex: '0', role: 'group', 'aria-label': tr('ch11-race-plot-label'), 'aria-describedby': 'ch11-race-hint',
    }, stageHost);
    const hint = h('p', { class: 'ch11-hint', id: 'ch11-race-hint', text: tr('ch11-race-hint') });
    table = h('div', { class: 'scroll-x ch11-race-table' });
    // the status line changes at every animation step, so it is not a live region: `live` says it when the race stops or is stepped by hand
    status = h('p', { class: 'ch11-status' });
    live = h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite' });
    caption = h('p', { class: 'widget-caption', text: tr('ch11-race-cap') });

    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch11-race-title') }),
      h('div', { class: 'widget-row ch11-row' }, sg.el),
      stageWrap, hint,
      h('div', { class: 'widget-row ch11-buttons' }, runBtn, stepBtn, resetBtn, speedSeg.el),
      status, live,
      h('div', { class: 'ch11-sliders' }, sgdLr, adamLr, mom, b1, b2, dec),
      table, caption);

    view = new SurfaceView(stageHost, { surface: surface(), label: tr('ch11-race-plot-label') });
    wirePointer(stageWrap);
  }

  function wirePointer(wrap) {
    let down = null;
    const pick = (e) => setStart(view.fromClient(e.clientX, e.clientY));
    const target = view.svg;
    target.style.touchAction = 'pan-y';
    target.addEventListener('pointerdown', (e) => {
      down = { x: e.clientX, y: e.clientY, type: e.pointerType, moved: false };
      if (e.pointerType === 'mouse') { target.setPointerCapture(e.pointerId); pick(e); }
    });
    target.addEventListener('pointermove', (e) => {
      if (!down) return;
      if (down.type === 'mouse') pick(e);
      else if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 8) down.moved = true;
    });
    target.addEventListener('pointerup', (e) => {
      if (down && down.type !== 'mouse' && !down.moved) pick(e);
      down = null;
    });
    target.addEventListener('pointercancel', () => { down = null; });
    wrap.addEventListener('keydown', (e) => {
      const [x0, x1] = surface().domain.x, [y0, y1] = surface().domain.y;
      const stepX = (x1 - x0) / (e.shiftKey ? 8 : 40), stepY = (y1 - y0) / (e.shiftKey ? 8 : 40);
      const d = { ArrowLeft: [-stepX, 0], ArrowRight: [stepX, 0], ArrowUp: [0, stepY], ArrowDown: [0, -stepY] }[e.key];
      if (!d) return;
      e.preventDefault();
      setStart([clamp(race.start[0] + d[0], x0, x1), clamp(race.start[1] + d[1], y0, y1)]);
    });
  }

  function setStart(p) {
    pause();
    race.reset(p);
    refresh();
  }

  function applySettings() {
    race.setSettings(settingsFromSliders());
    refresh(false);
  }

  function selectSurface(id) {
    pause();
    state.surface = id;
    const s = surface();
    sliders.lrSgd.set(lrIndex(s.lrSgd), { silent: true });
    sliders.lrAdam.set(lrIndex(s.lrAdam), { silent: true });
    race = new Race(s, s.start, settingsFromSliders());
    race.run(STATIC_STEPS);
    view.setSurface(s);
    view.setLabel(tr('ch11-race-plot-label'));
    refresh();
  }

  function stepOnce(n) {
    if (race.stepCount + n > MAX_STEPS) n = Math.max(0, MAX_STEPS - race.stepCount);
    race.run(n);
    refresh();
    if (race.stepCount >= MAX_STEPS || !race.running) pause();
  }

  function play() {
    if (race.stepCount >= MAX_STEPS) return;
    if (!race.running) return;
    state.running = true;
    runBtn.querySelector('span').textContent = tr('ch11-pause');
    lastTs = 0; acc = 0;
    raf = requestAnimationFrame(tick);
  }

  function pause() {
    const was = state.running;
    state.running = false;
    if (was && live && status) live.textContent = status.textContent;
    if (raf) cancelAnimationFrame(raf);
    raf = null;
    if (runBtn) runBtn.querySelector('span').textContent = tr('ch11-run');
  }

  function tick(ts) {
    if (!state.running) return;
    if (lastTs) acc += Math.min(0.1, (ts - lastTs) / 1000) * RATES[state.speed];
    lastTs = ts;
    const n = Math.floor(acc);
    if (n > 0) { acc -= n; stepOnce(n); }
    if (state.running) raf = requestAnimationFrame(tick);
  }

  function refresh(updateTable = true) {
    view.setStart(race.start);
    view.setPaths(race.runners.map((r) => ({ id: r.kind, points: r.path, diverged: r.divergedAt !== null })));
    if (updateTable) drawTable();
    const gone = race.runners.filter((r) => r.divergedAt !== null);
    const msgs = gone.map((r) => tr('ch11-race-diverged', { name: tr(`ch11-name-${r.kind}`), step: r.divergedAt }));
    if (race.stepCount >= MAX_STEPS) msgs.push(tr('ch11-race-max', { n: MAX_STEPS }));
    status.textContent = msgs.length ? msgs.join(' ') : tr('ch11-race-step', { n: race.stepCount });
    if (!state.running) live.textContent = status.textContent;
  }

  function drawTable() {
    const head = h('thead', {}, h('tr', {},
      h('th', { scope: 'col', text: tr('ch11-col-opt') }),
      h('th', { scope: 'col', text: tr('ch11-col-steps') }),
      h('th', { scope: 'col', text: tr('ch11-col-pos') }),
      h('th', { scope: 'col', text: tr('ch11-col-loss') })));
    const rows = race.runners.map((r) => {
      const last = r.path[r.path.length - 1];
      const lossNow = r.loss[r.loss.length - 1];
      return h('tr', { 'data-kind': r.kind },
        h('th', { scope: 'row' }, h('span', { class: 'ch11-keyname' }, swatch(r.kind), h('span', { text: tr(`ch11-name-${r.kind}`) }))),
        h('td', { text: r.divergedAt !== null ? tr('ch11-diverged-at', { step: r.divergedAt }) : String(race.stepCount) }),
        h('td', { text: `(${f3(last[0])}, ${f3(last[1])})` }),
        h('td', { text: f3(lossNow) }));
    });
    table.replaceChildren(h('table', { class: 'ch11-table' },
      h('caption', { text: tr('ch11-race-table-cap', { n: race.stepCount }) }), head, h('tbody', {}, rows)));
  }

  build();
  selectSurface(state.surface);
  onLangChange(() => {
    // keep the race itself (its paths, start point and step count) and the reader's sliders; only the text and the controls are built again
    const was = state.running;
    pause();
    build(settingsFromSliders());
    refresh();
    if (was) play();
  });

  return {
    get race() { return race; },
    get view() { return view; },
    get state() { return state; },
    sliders,
    setSurface: selectSurface,
    setStart,
    step: (n = 1) => { pause(); stepOnce(n); },
    reset: () => { pause(); race.reset(race.start); refresh(); },
    play, pause,
    tableText: () => table.textContent,
    statusText: () => status.textContent,
    kinds: KINDS,
  };
}
