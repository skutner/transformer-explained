// Widget "ch10-graph": the shared GraphView in computation mode on the toy model's real tape. The buttons run the forward
// animation and then the backward one; nodes are coloured by value, then by gradient size; a tap or click opens the node's
// numbers in the view's detail panel.

import { button, segmented } from '../../ui/controls.js';
import { icon } from '../../ui/icons.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { GraphView } from '../../ui/graph-view.js';
import { tensorStats, nodeLines, shapeText } from '../../ui/graph/tape.js';
import { tableLabels } from '../../model/toy-model.js';
import S from '../../i18n/ch10.js';
import { fx, nice } from './format.js';

const tr = (k, v) => t(S, k, v);
const SPEEDS = { slow: 900, normal: 450, fast: 160 }; // ms per operation

export function mountGraph(host, run) {
  const ops = run.ops;
  const n = ops.length;
  const state = { phase: 'none', index: -1, speed: 'normal', playing: null };
  let raf = 0, last = 0;
  const stops = [];

  const graphHost = h('div', { class: 'ch10-graph-host' });
  // the visible line changes at every step of an animation, so it is not a live region: `live` says what a step or a stop shows
  const status = h('p', { class: 'ch10-graph-status' });
  const live = h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite' });
  const gv = new GraphView(graphHost, {
    tape: run.frozen, mode: 'computation', detail: true, direction: 'auto',
    describeNode: (node) => tableLabels(node, run.ex),
    onSelect: (info) => { if (info.user) pause(); },
  });

  // ----- the state machine: nothing -> forward 0..n-1 -> backward n-1..0 -----
  function show() {
    if (state.phase === 'none') gv.showForward(-1);
    else if (state.phase === 'forward') gv.showForward(state.index);
    else gv.showBackward(state.index);
    renderStatus();
    updateButtons();
  }

  const nameOf = (node) => { const [a, b] = nodeLines(node); return `${a} (${b})`; };

  function renderStatus() {
    const { phase, index } = state;
    const say = (text) => { status.textContent = text; if (!state.playing) live.textContent = text; };
    if (phase === 'none') { say(tr('ch10-graph-ready', { n })); return; }
    const node = ops[index];
    const gradTxt = node.tensor.grad ? nice(tensorStats(node.tensor.grad).rms) : '–';
    if (phase === 'forward') {
      const done = index === n - 1;
      say(tr('ch10-graph-forward', { i: index + 1, n, name: nameOf(node) }) + (done ? ` ${tr('ch10-graph-forward-done', { loss: fx(run.lossValue, 3) })}` : ''));
    } else {
      const done = index === 0;
      say(tr('ch10-graph-backward', { i: n - index, n, name: nameOf(node), grad: gradTxt }) + (done ? ` ${tr('ch10-graph-backward-done')}` : ''));
    }
  }

  const forwardDone = () => state.phase !== 'none' && !(state.phase === 'forward' && state.index < n - 1);
  const finished = () => state.phase === 'backward' && state.index === 0;

  function stepForward() {
    if (state.phase === 'none') { state.phase = 'forward'; state.index = 0; }
    else if (state.phase === 'forward' && state.index < n - 1) state.index++;
    else return false;
    show();
    return true;
  }
  function stepBackward() {
    if (state.phase === 'none' || (state.phase === 'forward' && state.index < n - 1)) { state.phase = 'forward'; state.index = n - 1; }
    if (state.phase === 'forward') { state.phase = 'backward'; state.index = n - 1; }
    else if (state.phase === 'backward' && state.index > 0) state.index--;
    else return false;
    show();
    return true;
  }
  /** One step of whatever comes next: the forward pass first, then the backward pass. */
  function step() {
    if (state.phase === 'none' || (state.phase === 'forward' && state.index < n - 1)) return stepForward();
    return stepBackward();
  }
  function reset() {
    pause();
    state.phase = 'none'; state.index = -1;
    show();
  }
  function goTo(phase, index) {
    pause();
    state.phase = phase; state.index = index;
    show();
  }

  // ----- play -----
  function play(which) {
    pause();
    if (which === 'forward') {
      if (forwardDone()) { state.phase = 'none'; state.index = -1; show(); }
    } else {
      // a paused backward pass resumes; from anywhere else (nothing yet, the forward pass, a finished backward pass) it starts at the loss
      if (!(state.phase === 'backward' && state.index > 0)) { state.phase = 'forward'; state.index = n - 1; }
    }
    state.playing = which;
    last = performance.now();
    updateButtons();
    const tick = (now) => {
      if (!state.playing) return;
      if (now - last >= SPEEDS[state.speed]) {
        last = now;
        const moved = which === 'forward' ? stepForward() : stepBackward();
        if (!moved) { pause(); return; }
        if (which === 'forward' && state.index === n - 1) { pause(); return; }
        if (which === 'backward' && state.index === 0) { pause(); return; }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  function pause() {
    const was = state.playing;
    state.playing = null;
    if (was && status.textContent) live.textContent = status.textContent; // announce where the animation stopped
    cancelAnimationFrame(raf);
    updateButtons?.();
  }

  // ----- controls (built from `state`, so a language change can build them again) -----
  let fwdBtn = null, bwdBtn = null, stepBtn = null, resetBtn = null;
  const controls = h('div', { class: 'ch10-graph-controls' });
  const setLabel = (btn, iconName, text) => btn.replaceChildren(icon(iconName, { size: 18 }), h('span', { text }));
  function updateButtons() {
    if (!fwdBtn) return;
    setLabel(fwdBtn, state.playing === 'forward' ? 'pause' : 'play', tr(state.playing === 'forward' ? 'ch10-graph-pause' : 'ch10-graph-run-forward'));
    setLabel(bwdBtn, state.playing === 'backward' ? 'pause' : 'play', tr(state.playing === 'backward' ? 'ch10-graph-pause' : 'ch10-graph-run-backward'));
    fwdBtn.setAttribute('aria-pressed', String(state.playing === 'forward'));
    bwdBtn.setAttribute('aria-pressed', String(state.playing === 'backward'));
    stepBtn.disabled = finished();
    gv.setFlow(!(state.playing && state.speed === 'fast'));
  }
  function buildControls() {
    const hadFocus = controls.contains(document.activeElement);
    fwdBtn = button({ label: tr('ch10-graph-run-forward'), icon: 'play', variant: 'primary', onClick: () => (state.playing === 'forward' ? pause() : play('forward')) });
    bwdBtn = button({ label: tr('ch10-graph-run-backward'), icon: 'play', onClick: () => (state.playing === 'backward' ? pause() : play('backward')) });
    stepBtn = button({ label: tr('ch10-graph-step'), icon: 'arrowRight', onClick: () => { pause(); step(); } });
    resetBtn = button({ label: tr('ch10-graph-reset'), onClick: reset });
    const speedSeg = segmented({
      label: tr('ch10-graph-speed'), options: Object.keys(SPEEDS).map((k) => ({ value: k, label: tr(`ch10-graph-speed-${k}`) })), value: state.speed,
      onChange: (v) => { state.speed = v; },
    });
    controls.replaceChildren(
      h('div', { class: 'ch10-graph-buttons', role: 'group', 'aria-label': tr('ch10-graph-transport') }, fwdBtn, bwdBtn, stepBtn, resetBtn),
      speedSeg.el);
    updateButtons();
    if (hadFocus) fwdBtn.focus({ preventScroll: true });
  }
  const caption = h('p', { class: 'widget-caption' });
  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr('ch10-graph-title') }),
    controls,
    status, live,
    graphHost,
    caption);
  const title = host.querySelector('.widget-title');
  function texts() { title.textContent = tr('ch10-graph-title'); caption.textContent = tr('ch10-graph-cap'); }
  texts();
  buildControls();
  show();

  const onVis = () => { if (document.hidden) pause(); };
  document.addEventListener('visibilitychange', onVis);
  stops.push(() => document.removeEventListener('visibilitychange', onVis));
  stops.push(onLangChange(() => { texts(); buildControls(); show(); }));

  return {
    gv, state, ops, stepForward, stepBackward, step, reset, goTo, play, pause,
    openDetail: (id) => gv.openDetailFor(id),
    destroy() { pause(); stops.forEach((s) => s()); gv.destroy(); },
  };
}
