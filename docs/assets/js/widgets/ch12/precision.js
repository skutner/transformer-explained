// Widget 3 (data-widget="ch12-precision"): type a number, or take one from the demo model, and see it rounded to
// 16-bit formats by the engine's own helpers (roundToFp16, roundToBf16), with its bits and where each format breaks.
// Widget 4 (data-widget="ch12-loss-scale"): the demo model's gradients on one sentence, rounded to fp16 and bf16,
// with a slider for the loss scale. Both are cheap, so they run on the main thread. Every number shown is computed
// here by the engine; the prose around them gives only the facts of the formats and the sources.

import { h, fmtInt, groupDigits } from '../../ui/util.js';
import { slider, button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch12.js';
import { FORMATS, FORMAT_IDS, facts, rounding, spacingAt, parseNumber } from './formats.js';
import { lossScaleStats, histogram, EXP_LO, EXP_HI, SENTENCE } from './grads.js';

const tr = (k, v) => t(S, k, v);

/** Superscript digits, for powers: sup(-24) is "⁻²⁴". */
const sup = (n) => String(n).replace(/-/g, '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
export const pow2 = (e) => `2${sup(e)}`;

/** A number with up to `digits` significant digits: plain decimals when that is short, otherwise 1.5×10⁻⁸. */
export function fmt(v, digits = 9) {
  if (Number.isNaN(v)) return 'NaN';
  if (v === Infinity) return '∞';
  if (v === -Infinity) return '−∞';
  if (v === 0) return Object.is(v, -0) ? '−0' : '0';
  const a = Math.abs(v);
  if (a >= 1e-3 && a < 1e6) return groupDigits(Number(v.toPrecision(digits)).toString()).replace('-', '−');
  const [m, e] = v.toExponential(digits - 1).split('e');
  const mant = m.includes('.') ? m.replace(/\.?0+$/, '') : m;
  return `${mant}×10${sup(Number(e))}`.replace('-', '−');
}

/** The same number for a monospaced box: plain decimals, or 9.99999994e-9 (a plain "e" reads better in mono than superscripts). */
export function fmtMono(v, digits = 9) {
  if (!Number.isFinite(v) || v === 0) return fmt(v, digits);
  const a = Math.abs(v);
  if (a >= 1e-3 && a < 1e6) return groupDigits(Number(v.toPrecision(digits)).toString()).replace('-', '−');
  const [m, e] = v.toExponential(digits - 1).split('e');
  const mant = m.includes('.') ? m.replace(/\.?0+$/, '') : m;
  return `${mant}e${e.replace('+', '').replace('-', '−')}`.replace(/^-/, '−');
}

/** A number with `digits` significant digits and thousands separators when it is at least 1000 (for counts and scaled sizes). */
export function fmtGroup(v, digits = 4) {
  if (!Number.isFinite(v) || Math.abs(v) < 1000 || Math.abs(v) >= 1e7) return fmt(v, digits);
  return groupDigits(String(Number(v.toPrecision(digits))).replace('-', '−'));
}

/** A share (0 to 1) as a percentage with two significant digits. */
export function pct(v) {
  const p = v * 100;
  if (p === 0) return '0%';
  if (p >= 10) return `${Math.round(p)}%`;
  if (p >= 1) return `${p.toFixed(1)}%`;
  if (p >= 1e-4) return `${p.toPrecision(2)}%`;
  return `${fmt(p, 2)}%`;
}
const int = fmtInt;

/** A power as an element, 10 with a raised exponent, so the exponent is real text of its own size (not a tiny Unicode superscript). */
const powEl = (base, e) => h('span', {}, String(base), h('sup', { class: 'ch12-sup', text: String(e).replace('-', '−') }));

/** A string with "^k" parts as nodes: the exponents become real superscripts. */
const withSup = (text) => text.split(/\^(-?\d+)/).map((part, i) => (i % 2 ? h('sup', { class: 'ch12-sup', text: part.replace('-', '−') }) : part));

const CHIPS = [
  { value: '0.1', key: 'ch12-pr-chip-tenth' },
  { value: '1/3', key: 'ch12-pr-chip-third' },
  { value: '1000.4', key: 'ch12-pr-chip-1000' },
  { value: '65504', key: 'ch12-pr-chip-max' },
  { value: '65520', key: 'ch12-pr-chip-over' },
  { value: '100000', key: 'ch12-pr-chip-big' },
  { value: '0.00001', key: 'ch12-pr-chip-1e5' },
  { value: '3e-8', key: 'ch12-pr-chip-3e8' },
  { value: '1e-8', key: 'ch12-pr-chip-1e8' },
];

// ---------------------------------------------------------------------------------------------- number explorer

export function mountPrecision(host) {
  const state = {
    text: '0.1', value: 0.1, error: false,
    numbers: null, // the demo model's weights and gradients, when loaded
    cursor: { weight: 0, grad: 0 },
    source: null, // a label such as "block1.attn.v.weight[813]" when the number came from the demo model
  };
  let ui = {};

  function rows(x) { return FORMAT_IDS.map((id) => rounding(x, id)); }

  /** The sentence that says what happened. */
  function verdictText(r) {
    const f = facts(r.id);
    switch (r.kind) {
      case 'zero': return tr('ch12-pr-k-zero');
      case 'exact': return tr('ch12-pr-k-exact');
      case 'rounded': return tr('ch12-pr-k-rounded', { err: fmt(Math.abs(r.error), 3), rel: pct(r.relative) });
      case 'subnormal': return tr('ch12-pr-k-subnormal', { err: fmt(Math.abs(r.error), 3), rel: pct(r.relative), min: fmt(f.minNormal, 3) });
      case 'underflow': return tr('ch12-pr-k-underflow', { half: fmt(f.flushBelow, 3) });
      case 'overflow': return tr('ch12-pr-k-overflow', { at: fmt(f.overflowAt, 6), max: fmt(f.max, 6) });
      case 'infinite': return tr('ch12-pr-k-infinite');
      default: return '';
    }
  }

  function bitBox(group, bits) {
    return h('div', { class: `ch12-bits ch12-bits-${group}` },
      h('span', { class: 'ch12-bits-name', text: tr(`ch12-pr-bits-${group}`, { n: bits.length }) }),
      h('span', { class: 'ch12-bits-row', 'aria-hidden': 'true' }, [...bits].map((b) => h('span', { class: 'ch12-bit', text: b }))));
  }

  function card(r) {
    const f = FORMATS[r.id];
    const spacing = Number.isFinite(r.r) && r.r !== 0 ? spacingAt(r.r, r.id) : NaN;
    return h('li', { class: `ch12-fmt ch12-fmt-${r.id}`, 'data-kind': r.kind },
      h('div', { class: 'ch12-fmt-head' },
        h('span', { class: 'ch12-fmt-name', text: tr(`ch12-fmt-${r.id}`) }),
        h('span', { class: 'ch12-fmt-split', text: tr('ch12-pr-split', { s: f.sign, e: f.exp, m: f.mant }) })),
      h('div', { class: 'ch12-fmt-value' }, h('span', { class: 'ch12-fmt-label', text: tr('ch12-pr-stored') }), h('span', { class: 'ch12-fmt-num', text: fmtMono(r.r, r.id === 'fp32' ? 9 : 12) })),
      h('p', { class: 'ch12-fmt-verdict', text: verdictText(r) }),
      Number.isFinite(spacing) ? h('p', { class: 'ch12-fmt-spacing', text: tr('ch12-pr-spacing', { s: fmt(spacing, 3) }) }) : null,
      h('div', { class: 'ch12-bits-wrap', role: 'group', 'aria-label': tr('ch12-pr-bits-label', { fmt: tr(`ch12-fmt-${r.id}`), bits: r.bits.sign + r.bits.exp + r.bits.mant }) },
        bitBox('sign', r.bits.sign), bitBox('exp', r.bits.exp), bitBox('mant', r.bits.mant)));
  }

  // ----- the log-scale picture of the ranges -----
  const AX_LO = -46, AX_HI = 40;
  const pos = (log10) => `${(Math.min(AX_HI, Math.max(AX_LO, log10)) - AX_LO) / (AX_HI - AX_LO) * 100}%`;
  function rangePicture(x) {
    const tracks = FORMAT_IDS.map((id) => {
      const f = facts(id);
      const lo = Math.log10(f.minSubnormal), mid = Math.log10(f.minNormal), hi = Math.log10(f.max);
      return h('div', { class: 'ch12-track' },
        h('span', { class: 'ch12-track-name', text: tr(`ch12-fmt-${id}-short`) }),
        h('span', { class: 'ch12-track-bar' },
          h('span', { class: 'ch12-range ch12-range-sub', style: { left: pos(lo), width: `${(mid - lo) / (AX_HI - AX_LO) * 100}%` } }),
          h('span', { class: 'ch12-range ch12-range-norm', style: { left: pos(mid), width: `${(hi - mid) / (AX_HI - AX_LO) * 100}%` } })));
    });
    const a = Math.abs(x);
    const shown = a > 0 && Number.isFinite(a);
    const marker = shown ? h('span', { class: 'ch12-marker', style: { left: pos(Math.log10(a)) }, 'aria-hidden': 'true' }, h('span', { class: 'ch12-marker-label', text: tr('ch12-pr-marker') })) : null;
    const ticks = [-40, -20, 0, 20, 38].map((e) => h('span', { class: 'ch12-axis-tick', style: { left: pos(e) } }, powEl(10, e)));
    return h('div', { class: 'ch12-picture', role: 'img', 'aria-label': tr('ch12-pr-picture-label', { text: shown ? fmt(a, 4) : '0' }) },
      h('div', { class: 'ch12-tracks' }, ...tracks, h('span', { class: 'ch12-overlay', 'aria-hidden': 'true' }, marker)),
      h('div', { class: 'ch12-axis' }, ...ticks),
      h('ul', { class: 'ch12-legend', 'aria-hidden': 'true' },
        h('li', {}, h('span', { class: 'ch12-key ch12-range-norm' }), tr('ch12-pr-leg-norm')),
        h('li', {}, h('span', { class: 'ch12-key ch12-range-sub' }), tr('ch12-pr-leg-sub'))));
  }

  function paint() {
    ui.input.value = state.text;
    ui.input.setAttribute('aria-invalid', state.error ? 'true' : 'false');
    ui.error.textContent = state.error ? tr('ch12-pr-bad') : '';
    ui.source.textContent = state.source ? tr('ch12-pr-source', { label: state.source }) : '';
    const x = state.value;
    ui.cards.replaceChildren(...rows(x).map(card));
    ui.picture.replaceChildren(rangePicture(x));
    ui.nextW.disabled = ui.nextG.disabled = !state.numbers;
    ui.chips.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.value === state.text && !state.source)));
  }

  function setText(text, source = null) {
    state.text = text;
    state.source = source;
    const v = parseNumber(text);
    if (v === null) state.error = true;
    else { state.error = false; state.value = v; }
    paint();
  }

  function setNumber(v, source) {
    const plain = String(v);
    state.text = plain.length <= 14 ? plain : v.toExponential(8);
    state.value = v;
    state.error = false;
    state.source = source;
    paint();
  }

  function next(kind) {
    if (!state.numbers) return;
    const list = kind === 'w' ? state.numbers.weights : state.numbers.grads;
    const key = kind === 'w' ? 'weight' : 'grad';
    const item = list[state.cursor[key] % list.length];
    state.cursor[key]++;
    setNumber(item.value, item.label);
  }

  function render() {
    ui = {
      input: h('input', { type: 'text', class: 'ch12-input', id: 'ch12-pr-input', inputmode: 'text', autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false', 'aria-describedby': 'ch12-pr-hint' }),
      error: h('p', { class: 'ch12-input-error', role: 'alert' }),
      source: h('p', { class: 'ch12-source' }),
      chips: h('div', { class: 'ch12-chips', role: 'group', 'aria-label': tr('ch12-pr-chips') },
        CHIPS.map((c) => h('button', { type: 'button', class: 'btn btn-small', 'data-value': c.value, 'aria-pressed': 'false', text: tr(c.key), onClick: () => setText(c.value) }))),
      nextW: button({ label: tr('ch12-pr-next-w'), onClick: () => next('w') }),
      nextG: button({ label: tr('ch12-pr-next-g'), onClick: () => next('g') }),
      cards: h('ul', { class: 'ch12-fmts' }),
      picture: h('div', { class: 'ch12-picture-host' }),
    };
    ui.nextW.classList.add('btn-small');
    ui.nextG.classList.add('btn-small');
    ui.input.addEventListener('input', () => { state.text = ui.input.value; state.source = null; const v = parseNumber(ui.input.value); state.error = v === null; if (v !== null) state.value = v; paintLive(); });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch12-pr-title') }),
      h('div', { class: 'ch12-pr-input' },
        h('label', { class: 'ctl-label', for: 'ch12-pr-input', text: tr('ch12-pr-label') }),
        ui.input,
        h('p', { class: 'ch12-hint', id: 'ch12-pr-hint', text: tr('ch12-pr-hint') }),
        ui.error),
      ui.chips,
      h('div', { class: 'widget-row ch12-actions' }, ui.nextW, ui.nextG, ui.source),
      ui.cards,
      ui.picture,
      h('p', { class: 'widget-caption', text: tr('ch12-pr-caption') }));
    paint();
  }

  /** While typing: redraw everything except the input (so its caret stays where it is). */
  function paintLive() {
    ui.error.textContent = state.error ? tr('ch12-pr-bad') : '';
    ui.input.setAttribute('aria-invalid', state.error ? 'true' : 'false');
    ui.source.textContent = '';
    if (!state.error) { ui.cards.replaceChildren(...rows(state.value).map(card)); ui.picture.replaceChildren(rangePicture(state.value)); }
    ui.chips.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.value === state.text)));
  }

  render();
  onLangChange(render);
  return {
    state,
    set: (text) => setText(text),
    attach(numbers) { state.numbers = numbers; paint(); },
    next,
    cards: () => [...ui.cards.children],
    input: () => ui.input,
  };
}

// ---------------------------------------------------------------------------------------------- loss scaling

export function mountLossScale(host) {
  const state = { k: 0, numbers: null, error: false, tableOpen: false };
  let ui = {};
  let sl = null;

  function paint() {
    if (!ui.stats) return;
    if (state.error) { ui.stats.textContent = tr('ch12-ls-error'); return; }
    const N = state.numbers;
    if (!N) { ui.stats.textContent = tr('ch12-ls-loading'); return; }
    const s = lossScaleStats(N, state.k);
    const bins = histogram(N, state.k);
    const maxCount = Math.max(1, ...bins.map((b) => b.count));
    ui.bars.replaceChildren(...bins.map((b) => h('span', {
      class: `ch12-hbar ch12-h-${b.kind}`,
      style: { height: b.count ? `${Math.max(2, (b.count / maxCount) * 100)}%` : '0' },
    })));
    // the numbers behind the bars, as text anyone can open (a tooltip cannot be reached from a keyboard or a touch screen)
    ui.table.replaceChildren(
      h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: tr('ch12-ls-col-pow') }), h('th', { scope: 'col', text: tr('ch12-ls-col-count') }), h('th', { scope: 'col', text: tr('ch12-ls-col-kind') }))),
      h('tbody', {}, bins.filter((b) => b.count > 0).map((b) => h('tr', {}, h('th', { scope: 'row' }, powEl(2, b.e)), h('td', { text: int(b.count) }), h('td', { text: tr(`ch12-ls-leg-${b.kind}`) })))));
    ui.stats.replaceChildren(
      h('p', { text: tr('ch12-ls-stats-fp16', { scale: int(s.scale), lost: int(s.fp16.lost), lostp: pct(s.fp16.lost / s.n), over: int(s.fp16.over), overp: pct(s.fp16.over / s.n), n: int(s.n), max: fmtGroup(s.max, 4) }) }),
      h('p', { text: tr('ch12-ls-stats-bf16', { lost: int(s.bf16.lost), over: int(s.bf16.over) }) }));
    ui.stats.dataset.lost = String(s.fp16.lost);
    ui.stats.dataset.over = String(s.fp16.over);
  }

  function render() {
    const ticks = [];
    for (let e = -40; e <= 20; e += 10) ticks.push(h('span', { class: 'ch12-axis-tick', style: { left: `${(e - EXP_LO + 0.5) / (EXP_HI - EXP_LO + 1) * 100}%` } }, powEl(2, e)));
    ui = {
      bars: h('div', { class: 'ch12-hist-bars', 'aria-hidden': 'true' }),
      stats: h('div', { class: 'ch12-ls-stats', 'aria-live': 'polite' }),
      table: h('table', { class: 'data-table ch12-hist-table' }),
    };
    sl = slider({
      label: tr('ch12-ls-slider'), min: 0, max: 24, step: 1, value: state.k,
      format: (v) => tr('ch12-ls-slider-val', { k: v, scale: int(2 ** v) }),
      onInput: (v) => { state.k = v; paint(); },
    });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch12-ls-title') }),
      h('p', { class: 'ch12-setup', text: tr('ch12-ls-setup', { sentence: SENTENCE }) }),
      sl.el,
      h('div', { class: 'ch12-hist', role: 'img', 'aria-label': tr('ch12-ls-hist-label') },
        ui.bars,
        h('div', { class: 'ch12-axis' }, ...ticks),
        h('p', { class: 'ch12-axis-title', text: tr('ch12-ls-axis') })),
      ui.details = h('details', { class: 'ch12-hist-details math-details', open: state.tableOpen }, h('summary', { text: tr('ch12-ls-table-summary') }), h('div', { class: 'scroll-x ch12-hist-scroll' }, ui.table)),
      h('ul', { class: 'ch12-legend', 'aria-hidden': 'true' },
        ['lost', 'subnormal', 'normal', 'overflow'].map((k) => h('li', {}, h('span', { class: `ch12-key ch12-h-${k}` }), tr(`ch12-ls-leg-${k}`)))),
      ui.stats,
      h('p', { class: 'widget-caption', text: tr('ch12-ls-caption') }));
    // the slider writes its value as plain text; show the exponent raised (again after every change event, which rewrites it)
    const raiseValue = () => sl.el.querySelector('output')?.replaceChildren(...withSup(tr('ch12-ls-slider-val', { k: sl.get(), scale: int(2 ** sl.get()) })));
    sl.input.addEventListener('input', raiseValue);
    sl.input.addEventListener('change', raiseValue);
    raiseValue();
    ui.details.addEventListener('toggle', () => { state.tableOpen = ui.details.open; }); // kept over a language change
    paint();
  }

  render();
  onLangChange(render);
  return {
    state,
    attach(numbers) { state.numbers = numbers; paint(); },
    fail() { state.error = true; paint(); },
    setScale(k) { state.k = k; sl.set(k, { silent: true }); paint(); },
    stats: () => (state.numbers ? lossScaleStats(state.numbers, state.k) : null),
  };
}
