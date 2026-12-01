// Widget: the parallelism animations (data-widget="ch16-parallel"). One widget, four modes: data parallelism, ZeRO, tensor parallelism and
// pipeline parallelism. Each mode is a step-through picture of GPUs drawn by diagrams.js, with a Play button (not offered under reduced motion),
// the text of every step listed under the picture, and numbers computed by parallel-core.js (the same code the Node tests run).
// Nothing here is a measurement of real hardware: the pictures show who holds what and who talks to whom.

import { h } from '../../ui/util.js';
import { segmented, slider } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { mountDiagram } from '../../ui/svg.js';
import S from '../../i18n/ch16.js';
import { stepper } from './stepper.js';
import { buildDP, buildZero, buildTP, buildPP, DP_STEPS, ZERO_STEPS, TP_STEPS } from './diagrams.js';
import { zeroMemory, zeroCommunication, bubbleFraction, pipelineSchedule, scheduleCounts, tensorParallelBlock } from './parallel-core.js';
import { fmtGB, fmtInt, sci } from './format.js';

const tr = (k, v) => t(S, k, v);

export const MODES = ['dp', 'zero', 'tp', 'pp'];
export const PSI_OPTIONS = [1, 3, 7.5, 13, 30, 70, 175, 400, 1000]; // billions of parameters
export const N_OPTIONS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
export const GPU_MEM_OPTIONS = [16, 32, 40, 80]; // GB of one GPU, an assumption the reader can change
export const TP_HIDDEN = 16; // the toy hidden width of the tensor-parallel picture
const PP_MIN = 2, PP_MAX = 6, M_MIN = 1, M_MAX = 12;

/** The numbers of the ZeRO table for the current settings (also used by __check). */
export function zeroTable(psiB, n) {
  const psi = psiB * 1e9;
  return [0, 1, 2, 3].map((stage) => ({ stage, ...zeroMemory(psi, n, stage), comm: zeroCommunication(stage) }));
}

export function mountParallel(host, { initial = {} } = {}) {
  const state = {
    mode: initial.mode ?? 'dp',
    steps: { dp: 0, zero: 0, tp: 0, pp: 0 },
    stage: initial.stage ?? 1,
    psi: PSI_OPTIONS.indexOf(7.5),
    n: N_OPTIONS.indexOf(64),
    gpuMem: 80,
    tpN: 2,
    p: 4,
    m: 4,
    ...initial.state,
  };
  let diagram = null;
  let sp = null;
  let parts = null;

  const body = h('div', { class: 'c16-body' });
  host.classList.add('c16-widget');
  // Each copy of the widget is locked to the mode of its section (data-mode): no mode switch. setMode() is for scripts.
  function renderAll() {
    host.replaceChildren(h('h3', { class: 'widget-title', text: tr(`ch16-title-${state.mode}`) }), body);
    renderBody();
  }

  // ----- what each mode needs -----
  const cfg = {
    dp: {
      max: () => DP_STEPS - 1,
      caption: (s) => tr(`ch16-dp-s${s}`, { n: 4 }),
      items: () => Array.from({ length: DP_STEPS }, (_, s) => tr(`ch16-dp-s${s}`, { n: 4 })),
      build: (w, s) => buildDP(w, s, 4, tr),
      stepFormat: (s) => tr('ch16-step-of', { i: s + 1, n: DP_STEPS }),
    },
    zero: {
      max: () => ZERO_STEPS - 1,
      caption: (s) => tr(`ch16-z${state.stage}-s${s}`),
      items: () => Array.from({ length: ZERO_STEPS }, (_, s) => tr(`ch16-z${state.stage}-s${s}`)),
      build: (w, s) => buildZero(w, s, state.stage, tr),
      stepFormat: (s) => tr('ch16-step-of', { i: s + 1, n: ZERO_STEPS }),
    },
    tp: {
      max: () => TP_STEPS - 1,
      caption: (s) => tr(`ch16-tp-s${s}`, { n: state.tpN }),
      items: () => Array.from({ length: TP_STEPS }, (_, s) => tr(`ch16-tp-s${s}`, { n: state.tpN })),
      build: (w, s) => buildTP(w, s, state.tpN, TP_HIDDEN, tr),
      stepFormat: (s) => tr('ch16-step-of', { i: s + 1, n: TP_STEPS }),
    },
    pp: {
      max: () => pipelineSchedule(state.p, state.m).slots,
      caption: (s) => ppCaption(s),
      items: () => null,
      build: (w, s) => buildPP(w, s, state.p, state.m, tr),
      stepFormat: (s) => tr('ch16-pp-step-of', { i: s, n: pipelineSchedule(state.p, state.m).slots }),
    },
  };

  function ppCaption(s) {
    const sched = pipelineSchedule(state.p, state.m);
    if (s === 0) return tr('ch16-pp-s0', { p: state.p, m: state.m });
    const t0 = s - 1;
    const busyNow = sched.grid.filter((row) => row[t0]).length;
    const row = sched.grid.map((r, i) => ({ c: r[t0], i })).filter((x) => x.c);
    const doing = row.map(({ c, i }) => tr('ch16-pp-doing', { i, kind: c.kind === 'F' ? tr('ch16-pp-fwd') : tr('ch16-pp-bwd'), mb: c.mb })).join('; ');
    const c = scheduleCounts(sched, s);
    let text = tr('ch16-pp-status', { t: t0, busy: busyNow, p: state.p, doing: doing || tr('ch16-pp-nobody'), idle: c.idle, total: c.total });
    if (s === sched.slots) text += ' ' + tr('ch16-pp-final', { idle: c.idle, total: c.total, frac: (c.fraction * 100).toFixed(1), formula: (bubbleFraction(state.p, state.m) * 100).toFixed(1), p: state.p, m: state.m });
    return text;
  }

  function redraw() {
    const c = cfg[state.mode];
    const step = Math.min(state.steps[state.mode], c.max());
    state.steps[state.mode] = step;
    diagram?.rebuild();
    parts.caption.textContent = c.caption(step);
    const items = c.items();
    // when the numbered steps are listed below, they say the same as the caption: it stays for screen readers only
    parts.caption.classList.toggle('visually-hidden', !!items);
    if (items) {
      parts.list.replaceChildren(...items.map((text, i) => h('li', { class: i === step ? 'is-current' : null, 'aria-current': i === step ? 'step' : null, text })));
      parts.list.hidden = false;
    } else parts.list.hidden = true;
    host.dataset.mode = state.mode;
    host.dataset.step = String(step);
    host.dataset.steps = String(c.max());
    parts.after?.();
  }

  function renderBody() {
    diagram?.stop();
    sp?.pause();
    const c = cfg[state.mode];
    sp = stepper({
      label: tr('ch16-step'), max: c.max(), value: state.steps[state.mode], format: c.stepFormat,
      playLabel: tr('ch16-play'), pauseLabel: tr('ch16-pause'), onChange: (v) => { state.steps[state.mode] = v; redraw(); },
    });
    const diagramHost = h('div', { class: 'c16-diagram' });
    const frame = h('div', { class: 'c16-frame diagram-box', role: 'group', 'aria-label': tr(`ch16-aria-${state.mode}`) }, diagramHost);
    parts = {
      caption: h('p', { class: 'c16-caption', 'aria-live': 'polite' }),
      list: h('ol', { class: 'c16-steps' }),
      after: null,
    };
    const top = [];
    const bottom = [];
    if (state.mode === 'zero') {
      top.push(segmented({
        label: tr('ch16-zero-stage'),
        options: [1, 2, 3].map((s) => ({ value: s, label: tr(`ch16-zero-stage-${s}`) })),
        value: state.stage,
        onChange: (v) => { state.stage = v; redraw(); },
      }).el);
      bottom.push(zeroPanel());
    } else if (state.mode === 'tp') {
      top.push(segmented({
        label: tr('ch16-tp-gpus'),
        options: [2, 4].map((n) => ({ value: n, label: String(n) })),
        value: state.tpN,
        onChange: (v) => { state.tpN = v; redraw(); },
      }).el);
      bottom.push(tpPanel());
    } else if (state.mode === 'pp') {
      const reflow = () => { sp.setMax(cfg.pp.max()); state.steps.pp = Math.min(state.steps.pp, cfg.pp.max()); sp.set(state.steps.pp, { silent: true }); redraw(); };
      const pS = slider({ label: tr('ch16-pp-p'), min: PP_MIN, max: PP_MAX, step: 1, value: state.p, format: (v) => String(v), onInput: (v) => { state.p = v; reflow(); } });
      const mS = slider({ label: tr('ch16-pp-m'), min: M_MIN, max: M_MAX, step: 1, value: state.m, format: (v) => String(v), onInput: (v) => { state.m = v; reflow(); } });
      top.push(h('div', { class: 'widget-controls' }, pS.el, mS.el));
      bottom.push(ppPanel(parts));
    }
    if (state.mode !== 'tp') bottom.unshift(h('p', { class: 'widget-caption c16-drawing', text: tr('ch16-par-drawing') }));
    body.replaceChildren(
      ...top,
      sp.el,
      frame,
      parts.caption,
      parts.list,
      ...bottom,
    );
    diagram = mountDiagram(diagramHost, (w) => cfg[state.mode].build(w, state.steps[state.mode]));
    redraw();
  }

  // ----- the ZeRO numbers -----
  function zeroPanel() {
    const out = h('div', { class: 'c16-zero-out' });
    const note = h('p', { class: 'widget-caption' });
    const sPsi = slider({
      label: tr('ch16-zero-psi'), min: 0, max: PSI_OPTIONS.length - 1, step: 1, value: state.psi,
      format: (i) => tr('ch16-zero-psi-v', { v: PSI_OPTIONS[i] }),
      onInput: (i) => { state.psi = i; paint(); },
    });
    const sN = slider({
      label: tr('ch16-zero-n'), min: 0, max: N_OPTIONS.length - 1, step: 1, value: state.n,
      format: (i) => fmtInt(N_OPTIONS[i]),
      onInput: (i) => { state.n = i; paint(); },
    });
    const sMem = segmented({
      label: tr('ch16-zero-gpumem'),
      options: GPU_MEM_OPTIONS.map((g) => ({ value: g, label: tr('ch16-zero-gpumem-v', { g }) })),
      value: state.gpuMem,
      onChange: (g) => { state.gpuMem = g; paint(); },
    });
    function paint() {
      const psiB = PSI_OPTIONS[state.psi], n = N_OPTIONS[state.n];
      const rows = zeroTable(psiB, n);
      const base = rows[0].total;
      const gb = (b) => b / 1e9;
      const names = [tr('ch16-zero-row-dp'), tr('ch16-zero-rowname-1'), tr('ch16-zero-rowname-2'), tr('ch16-zero-rowname-3')];
      const head = h('tr', {}, ...['ch16-zero-col-stage', 'ch16-zero-col-p', 'ch16-zero-col-g', 'ch16-zero-col-o', 'ch16-zero-col-total', 'ch16-zero-col-fits', 'ch16-zero-col-comm'].map((k) => h('th', { scope: 'col', text: tr(k) })));
      const body2 = rows.map((r) => {
        const fits = gb(r.total) <= state.gpuMem;
        return h('tr', { 'data-stage': r.stage, class: r.stage === state.stage ? 'is-current' : null },
          h('th', { scope: 'row', text: names[r.stage] }),
          h('td', { 'data-col': 'p', text: fmtGB(gb(r.params)) }),
          h('td', { 'data-col': 'g', text: fmtGB(gb(r.grads)) }),
          h('td', { 'data-col': 'o', text: fmtGB(gb(r.opt)) }),
          h('td', { 'data-col': 'total', class: 'is-total', text: fmtGB(gb(r.total)) }),
          h('td', { 'data-col': 'fits', text: fits ? tr('ch16-zero-fits') : tr('ch16-zero-nofit') }),
          h('td', { 'data-col': 'comm', text: tr('ch16-zero-comm-v', { v: r.comm }) }));
      });
      const bars = rows.map((r) => h('div', { class: 'c16-bar-row', 'data-stage': r.stage },
        h('span', { class: 'c16-bar-name', text: names[r.stage] }),
        h('span', { class: 'c16-bar-track', 'aria-hidden': 'true' },
          h('span', { class: 'c16-bar-seg k-param', style: { width: `${(r.params / base) * 100}%` } }),
          h('span', { class: 'c16-bar-seg k-backward', style: { width: `${(r.grads / base) * 100}%` } }),
          h('span', { class: 'c16-bar-seg k-value', style: { width: `${(r.opt / base) * 100}%` } })),
        h('span', { class: 'c16-bar-num', text: tr('ch16-zero-gb', { v: fmtGB(gb(r.total)) }) })));
      out.replaceChildren(
        h('div', { class: 'c16-bars', role: 'group', 'aria-label': tr('ch16-zero-bars-label', { psi: psiB, n: fmtInt(n) }) },
          h('div', { class: 'c16-bar-legend' },
            h('span', { class: 'chip k-param', text: tr('ch16-zero-col-p-short') }),
            h('span', { class: 'chip k-backward', text: tr('ch16-zero-col-g-short') }),
            h('span', { class: 'chip k-value', text: tr('ch16-zero-col-o-short') })),
          ...bars),
        h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch16-zero-table-label') },
          h('table', { class: 'c16-zero-table' },
            h('caption', { class: 'visually-hidden', text: tr('ch16-zero-table-label') }),
            h('thead', {}, head), h('tbody', {}, body2))));
      note.textContent = tr('ch16-zero-note', { psi: psiB, n: fmtInt(n), formula: '16Ψ' });
      host.dataset.zeroN = String(n);
      host.dataset.zeroPsi = String(psiB);
    }
    parts.after = paint;
    paint();
    return h('div', { class: 'c16-zero' },
      h('h4', { class: 'c16-sub-title', text: tr('ch16-zero-title') }),
      h('div', { class: 'widget-controls' }, sPsi.el, sN.el),
      sMem.el,
      out,
      note);
  }

  // ----- the tensor-parallel arithmetic -----
  function tpPanel() {
    const line = h('p', { class: 'c16-real', 'aria-live': 'polite' });
    function paint() {
      const r = tensorParallelBlock({ n: state.tpN, h: TP_HIDDEN, seed: 7 });
      line.textContent = tr('ch16-tp-real', { n: state.tpN, diff: sci(r.maxDiff), wrong: r.rowCutDiff == null ? '—' : r.rowCutDiff.toFixed(2), t: r.t, d: r.d, h: r.h });
      host.dataset.tpDiff = String(r.maxDiff);
    }
    parts.after = paint;
    paint();
    return line;
  }

  // ----- the pipeline counters and legend -----
  function ppPanel(p) {
    const legend = h('ul', { class: 'chips c16-pp-legend' },
      h('li', { class: 'chip k-attn', text: tr('ch16-pp-leg-f') }),
      h('li', { class: 'chip k-backward', text: tr('ch16-pp-leg-b') }),
      h('li', { class: 'chip c16-chip-idle', text: tr('ch16-pp-leg-idle') }));
    const line = h('p', { class: 'c16-real' });
    p.after = () => {
      const sched = pipelineSchedule(state.p, state.m);
      const c = scheduleCounts(sched);
      line.textContent = tr('ch16-pp-formula', {
        p: state.p, m: state.m, idle: c.idle, total: c.total, frac: (c.fraction * 100).toFixed(1), formula: (bubbleFraction(state.p, state.m) * 100).toFixed(1),
        one: (bubbleFraction(state.p, 1) * 100).toFixed(0),
      });
      host.dataset.ppIdle = String(c.idle);
      host.dataset.ppTotal = String(c.total);
    };
    p.after();
    return h('div', {}, legend, line);
  }

  renderAll();
  const offLang = onLangChange(renderAll);

  return {
    state,
    host,
    setMode(m) { state.mode = m; renderAll(); },
    setStep(s) { state.steps[state.mode] = s; sp.set(s, { silent: true }); redraw(); },
    get step() { return state.steps[state.mode]; },
    maxStep: () => cfg[state.mode].max(),
    setStage(s) { state.stage = s; renderBody(); },
    stop() { diagram?.stop(); sp?.pause(); offLang(); },   // also ends the language subscription (a detached widget would otherwise stay registered)
  };
}
