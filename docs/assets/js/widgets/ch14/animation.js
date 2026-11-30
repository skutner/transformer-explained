// Widget: the cache animation. The demo model reads a text one token at a time. Two grids show the keys (K) and values (V)
// of every layer, one column per token: with the cache a column is computed once and then kept; without it, every step
// computes all the columns again. A table counts the work (multiply-adds counted from the engine's tape) and shows that
// the logits agree. Cells are not interactive; the slider, the step buttons and the play button drive the picture.

import { slider, button } from '../../ui/controls.js';
import { h, uid, prefersReducedMotion } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch14.js';
import { buildTrace } from './trace.js';
import { GROUPS, kvPerToken, tokenPasses, int, pieceLabel, sci } from './counts.js';

const tr = (k, v) => t(S, k, v);

export const EXAMPLES = {
  cat: 'The cat sat on the mat.',
  dog: 'The dog ate the bone.',
  two: 'The dog ate the bone. The cat sat on the mat.',
  ro: 'Pisica stă pe covor.',
};
export const MAX_CHARS = 200;
const PLAY_MS = 1100;

/** The kind of cell at (token j, step t), 0-based j and 1-based t, for the two ways of running. */
export function cellKind(cache, j, t) {
  if (j > t - 1) return 'future';
  if (j === t - 1) return 'new';
  return cache ? 'kept' : 'again';
}

export function mountCache(host, { model, tok }) {
  const cfg = model.config;
  const L = cfg.nLayers;
  const state = { text: EXAMPLES.cat, t: 1, playing: false };
  let trace = null;
  let ui = null;
  let timer = null;
  let typing = null;
  const stops = [];

  function compute() {
    try { trace = buildTrace(model, tok, state.text); } catch (err) { console.error('ch14: could not trace the text', err); trace = null; }
    if (trace) state.t = Math.min(Math.max(1, state.t), trace.ids.length);
  }

  // ----- the two grids -----
  function grid(cache) {
    const N = trace.ids.length, t = state.t;
    const head = h('tr', {}, h('td', { class: 'c14-corner' }),
      ...trace.pieces.map((p, j) => h('th', { scope: 'col', class: ['c14-col', j > t - 1 && 'is-future'], title: `${j}: ${pieceLabel(p)}`, text: pieceLabel(p) })));
    const rows = [];
    for (let l = 0; l < L; l++) for (const kind of ['K', 'V']) {
      const role = kind === 'K' ? 'k-key' : 'k-value';
      rows.push(h('tr', { class: ['c14-row', role] },
        h('th', { scope: 'row', class: 'c14-row-head', text: `L${l} ${kind}` }),
        ...Array.from({ length: N }, (_, j) => {
          const c = cellKind(cache, j, t);
          return h('td', { class: ['c14-cell', `is-${c}`], 'data-cell': c, text: c === 'new' ? '+' : c === 'again' ? '↻' : '' });
        })));
    }
    const nNew = L * 2, nOld = L * 2 * (t - 1);
    const aria = tr(cache ? 'ch14-an-grid-aria-cache' : 'ch14-an-grid-aria-nocache', { t, cols: t, rows: L * 2, now: cache ? nNew : nNew + nOld, kept: nOld, again: nOld });
    return h('div', { class: 'scroll-x', role: 'group', 'aria-label': aria },
      h('table', { class: 'c14-grid', role: 'presentation', 'data-kind': cache ? 'cache' : 'nocache' }, h('thead', {}, head), h('tbody', {}, rows)));
  }

  function panel(cache) {
    const t = state.t, old = L * 2 * (t - 1);
    const total = L * 2;
    return h('section', { class: 'c14-panel', 'data-panel': cache ? 'cache' : 'nocache' },
      h('h4', { class: 'c14-panel-title', text: tr(cache ? 'ch14-an-with' : 'ch14-an-without') }),
      grid(cache),
      h('p', { class: 'c14-panel-note', 'data-note': cache ? 'cache' : 'nocache' },
        tr(cache ? 'ch14-an-note-cache' : 'ch14-an-note-nocache', { t, new: total, again: old, kept: old, now: cache ? total : total * t })));
  }

  // ----- the counters -----
  function counters() {
    const t = state.t;
    const st = trace.steps[t - 1];
    const sum = (key, cache) => trace.steps.slice(0, t).reduce((a, s) => a + (cache ? s.withCache : s.without)[key], 0);
    const perToken = kvPerToken({ L, kv: cfg.nKVHeads, dh: cfg.dModel / cfg.nHeads });
    const rows = [
      ['passes', tr('ch14-an-row-passes'), tokenPasses(t, true), tokenPasses(t, false)],
      ['kvnums', tr('ch14-an-row-kvnums'), tokenPasses(t, true) * perToken, tokenPasses(t, false) * perToken],
      ['step', tr('ch14-an-row-step'), st.withCache.total, st.without.total],
      ['total', tr('ch14-an-row-total'), sum('total', true), sum('total', false)],
      ...GROUPS.map((g) => [`g-${g}`, tr(`ch14-an-row-${g}`), sum(g, true), sum(g, false)]),
    ];
    const ratio = (a, b) => (a > 0 ? `${(b / a).toFixed(b / a >= 10 ? 0 : 1)}×` : '–');
    const body = rows.map(([key, name, a, b]) => h('tr', { 'data-row': key, class: key.startsWith('g-') ? 'c14-sub' : null },
      h('th', { scope: 'row', text: name }),
      h('td', { 'data-col': 'cache', text: int(a) }),
      h('td', { 'data-col': 'nocache', text: int(b) }),
      h('td', { 'data-col': 'ratio', text: ratio(a, b) })));
    return h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch14-an-counters-label') },
      h('table', { class: 'c14-counters' },
        h('caption', { class: 'visually-hidden', text: tr('ch14-an-counters-label') }),
        h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: tr('ch14-an-col-what') }), h('th', { scope: 'col', text: tr('ch14-an-with') }), h('th', { scope: 'col', text: tr('ch14-an-without') }), h('th', { scope: 'col', text: tr('ch14-an-col-ratio') }))),
        h('tbody', {}, body)));
  }

  // ----- drawing -----
  function drawStatus() {
    if (!trace) { ui.status.textContent = tr('ch14-an-empty'); return; }
    const t = state.t, N = trace.ids.length;
    const read = trace.pieces.slice(0, t).map(pieceLabel).join(' / ');
    const guess = pieceLabel(tok.vocab[trace.steps[t - 1].guess]);
    const parts = [tr('ch14-an-status', { t, N, read, guess })];
    if (trace.cut > 0) parts.push(tr('ch14-an-cut', { max: cfg.contextLength, cut: trace.cut }));
    ui.status.textContent = parts.join(' ');
  }

  function drawLogits() {
    if (!trace) { ui.logits.textContent = ''; return; }
    const st = trace.steps[state.t - 1];
    ui.logits.textContent = tr('ch14-an-logits', {
      V: cfg.vocabSize, t: state.t, diff: sci(st.diff), all: sci(trace.maxDiff), same: tr(st.sameGuess ? 'ch14-yes' : 'ch14-no'),
    });
    ui.checked.textContent = tr(trace.mismatches.length === 0 ? 'ch14-an-formulas-ok' : 'ch14-an-formulas-bad', { n: trace.mismatches.length });
    ui.checked.classList.toggle('c14-error', trace.mismatches.length > 0);
  }

  function draw() {
    drawStatus();
    if (!trace) { ui.view.replaceChildren(); ui.counters.replaceChildren(); ui.logits.textContent = ''; ui.checked.textContent = ''; return; }
    const saved = Array.from(ui.view.querySelectorAll('.scroll-x'), (box) => box.scrollLeft);
    ui.view.replaceChildren(panel(true), panel(false));
    followNewest(saved);
    ui.counters.replaceChildren(counters());
    drawLogits();
    ui.stepper.setRange(1, trace.ids.length, 1);
    ui.stepper.set(state.t, { silent: true });
    host.dataset.step = String(state.t);
    host.dataset.steps = String(trace.ids.length);
  }

  /** Redrawing makes new boxes: give them back their scroll position, then scroll just enough to show the newest column. */
  function followNewest(saved = []) {
    ui.view.querySelectorAll('.scroll-x').forEach((box, i) => {
      box.scrollLeft = saved[i] || 0;
      const cell = box.querySelector('td.is-new');
      if (!cell) return;
      const stickyEdge = box.querySelector('.c14-row-head')?.offsetWidth ?? 0;
      const left = cell.offsetLeft, right = left + cell.offsetWidth + 4;
      if (right > box.scrollLeft + box.clientWidth) box.scrollLeft = right - box.clientWidth;
      else if (left - stickyEdge < box.scrollLeft) box.scrollLeft = Math.max(0, left - stickyEdge);
    });
  }

  function setStep(n, { stop = true } = {}) {
    if (!trace) return;
    if (stop) pause();
    state.t = Math.min(Math.max(1, n), trace.ids.length);
    draw();
  }

  function setText(text, { sync = true } = {}) {
    pause();
    state.text = text.slice(0, MAX_CHARS);
    if (sync && ui.input.value !== state.text) ui.input.value = state.text;
    state.t = 1;
    compute();
    draw();
  }

  // ----- play -----
  function setPlayLabel() {
    if (!ui?.play) return;
    ui.play.querySelector('span').textContent = tr(state.playing ? 'ch14-an-pause' : 'ch14-an-play');
    ui.play.setAttribute('aria-pressed', String(state.playing));
  }
  function pause() {
    state.playing = false;
    if (timer) clearInterval(timer);
    timer = null;
    setPlayLabel();
  }
  function play() {
    if (!trace) return;
    if (state.t >= trace.ids.length) state.t = 1;
    state.playing = true;
    draw();
    setPlayLabel();
    timer = setInterval(() => {
      if (state.t >= trace.ids.length) { pause(); return; }
      state.t += 1;
      draw();
      if (state.t >= trace.ids.length) pause();
    }, PLAY_MS);
  }

  // ----- structure -----
  function render() {
    pause();
    const inputId = uid('c14-in');
    const input = h('input', { type: 'text', id: inputId, class: 'c14-input', maxlength: MAX_CHARS, spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', autocorrect: 'off' });
    input.value = state.text;
    input.addEventListener('input', () => {
      clearTimeout(typing);
      typing = setTimeout(() => { pause(); state.text = input.value.slice(0, MAX_CHARS); state.t = 1; compute(); draw(); }, 200);
    });
    const preset = (key, label) => button({ label, onClick: () => setText(EXAMPLES[key]) });
    const stepper = slider({
      label: tr('ch14-an-step'), min: 1, max: trace ? trace.ids.length : 1, step: 1, value: state.t,
      format: (v) => tr('ch14-an-step-of', { t: v, N: trace ? trace.ids.length : 1 }),
      onInput: (v) => setStep(v),
    });
    const reduced = prefersReducedMotion();
    const playBtn = reduced ? null : button({ label: tr('ch14-an-play'), variant: 'primary', icon: 'play', onClick: () => (state.playing ? pause() : play()) });
    if (playBtn) playBtn.setAttribute('aria-pressed', 'false');
    ui = {
      input, stepper, play: playBtn,
      status: h('p', { class: 'c14-status', 'aria-live': 'polite' }),
      view: h('div', { class: 'c14-panels' }),
      counters: h('div', { class: 'c14-counters-host' }),
      logits: h('p', { class: 'c14-logits', 'aria-live': 'polite' }),
      checked: h('p', { class: 'c14-checked' }),
    };
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch14-an-title') }),
      h('label', { class: 'ctl-label', for: inputId, text: tr('ch14-an-input', { n: cfg.contextLength }) }),
      input,
      h('div', { class: 'widget-row c14-presets' },
        preset('cat', tr('ch14-an-p-cat')), preset('dog', tr('ch14-an-p-dog')), preset('two', tr('ch14-an-p-two')), preset('ro', tr('ch14-an-p-ro'))),
      h('div', { class: 'c14-controls' }, stepper.el, playBtn),
      ui.status,
      legend(),
      ui.view,
      h('h4', { class: 'c14-sub-title', text: tr('ch14-an-work-title') }),
      ui.counters,
      ui.checked,
      ui.logits,
      h('p', { class: 'widget-caption', text: tr('ch14-an-caption', { d: cfg.dModel / cfg.nHeads, kv: cfg.nKVHeads, per: cfg.nKVHeads * (cfg.dModel / cfg.nHeads) }) }));
    compute();
    draw();
  }

  function legend() {
    const item = (cls, glyph, text) => h('li', { class: 'c14-legend-item' },
      h('span', { class: ['c14-cell', 'c14-swatch', cls, 'k-key'], 'aria-hidden': 'true', text: glyph }), h('span', { text }));
    return h('ul', { class: 'c14-legend', 'aria-label': tr('ch14-an-legend-label') },
      item('is-new', '+', tr('ch14-an-legend-new')),
      item('is-kept', '', tr('ch14-an-legend-kept')),
      item('is-again', '↻', tr('ch14-an-legend-again')),
      item('is-future', '', tr('ch14-an-legend-future')));
  }

  render();
  onLangChange(() => render());
  const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
  mq.addEventListener('change', () => render());
  return {
    state,
    host,
    get trace() { return trace; },
    setStep,
    setText,
    play,
    pause,
    get playing() { return state.playing; },
    stops,
  };
}
