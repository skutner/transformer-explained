// Widget: one real update of the toy model. Clip the gradient (optionally), then one AdamW step, taken apart for one
// weight matrix: the weights before, the gradient, the moments m and v, their bias-corrected versions, the step, the
// weight decay (shown separately) and the weights after. Every number comes from the engine's AdamW and clipGradNorm.

import { slider, toggle } from '../../ui/controls.js';
import { h, formatNumber } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch11.js';
import { inspectUpdate, largestChange, TOY } from './update-core.js';
import { sci } from './format.js';

const tr = (k, v) => t(S, k, v);

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

/** The mantissa and exponent of a very small number, always with `digits` significant digits (trailing zeros kept, so the columns line up). */
function parts(v, digits) {
  const [m, e] = v.toExponential(digits - 1).split('e');
  return { mant: m.replace('-', '−'), exp: Number(e) };
}

/** A number with 4 significant digits, a real minus sign, and exponent form for the very small. */
export function fmt(v, digits = 4) {
  if (v === 0) return '0';
  if (!Number.isFinite(v)) return formatNumber(v);
  const a = Math.abs(v);
  if (a < 1e-4) { const { mant, exp } = parts(v, digits); return `${mant}×10${String(exp).split('').map((c) => SUP[c]).join('')}`; }
  return v.toPrecision(digits).replace('-', '−');
}

/** The same text with the exponent as ordinary digits ("8.253×10−8"): what a table cell shows, since a raised Unicode digit is too small to read there. */
export function fmtFlat(v, digits = 4) {
  if (v === 0 || !Number.isFinite(v) || Math.abs(v) >= 1e-4) return fmt(v, digits);
  const { mant, exp } = parts(v, digits);
  return `${mant}×10${String(exp).replace('-', '−')}`;
}

/** The nodes of a table cell: plain text, or a mantissa times 10 with a raised exponent of readable size. */
function cellNodes(v, digits = 4) {
  if (v === 0 || !Number.isFinite(v) || Math.abs(v) >= 1e-4) return [fmt(v, digits)];
  const { mant, exp } = parts(v, digits);
  return [`${mant}×10`, h('sup', { class: 'ch11-exp', text: String(exp).replace('-', '−') })];
}

/** A negative number inside an expression gets brackets: 3 − (−2). */
const paren = (s) => (s.startsWith('−') ? `(${s})` : s);
const DEFAULT_PARAM = 'block0.attn.q.weight';
const maxAbs = (arr) => arr.reduce((m, x) => Math.max(m, Math.abs(x)), 0);

export function mountUpdate(host) {
  const state = { earlier: 0, lr: TOY.lr, wd: TOY.weightDecay, clipOn: true, clip: 1, param: DEFAULT_PARAM, cell: 0 };
  let rec = null, recPlain = null;
  let sl = {}, clipToggle, select, body;

  function build() {
    const mk = (key, label, opts) => { sl[key] = slider({ label, ...opts }); return sl[key].el; };
    const earlier = mk('earlier', tr('ch11-up-earlier'), { min: 0, max: 50, step: 1, value: state.earlier, format: (v) => String(v), onInput: (v) => { state.earlier = v; compute(); } });
    const lr = mk('lr', tr('ch11-up-lr'), { min: 0.002, max: 0.1, step: 0.002, value: state.lr, format: (v) => v.toFixed(3), onInput: (v) => { state.lr = v; compute(); } });
    const wd = mk('wd', tr('ch11-up-wd'), { min: 0, max: 1, step: 0.01, value: state.wd, format: (v) => v.toFixed(2), onInput: (v) => { state.wd = v; compute(); } });
    clipToggle = toggle({ label: tr('ch11-up-clip-on'), checked: state.clipOn, onChange: (v) => { state.clipOn = v; sl.clip.input.disabled = !v; compute(); } });
    const clip = mk('clip', tr('ch11-up-clip'), { min: 0.05, max: 3, step: 0.05, value: state.clip, format: (v) => v.toFixed(2), onInput: (v) => { state.clip = v; compute(); } });
    sl.clip.input.disabled = !state.clipOn;
    const selId = 'ch11-up-select';
    select = h('select', { id: selId, class: 'ch11-select', onChange: (e) => { state.param = e.target.value; state.cell = 0; render(); } });
    body = h('div', { class: 'ch11-up-body' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch11-up-title') }),
      h('p', { class: 'ch11-lead', text: tr('ch11-up-intro') }),
      h('div', { class: 'ch11-sliders' }, earlier, lr, wd),
      h('div', { class: 'ch11-sliders ch11-clipctl' }, h('div', { class: 'ch11-toggle-wrap' }, clipToggle.el), clip),
      body,
      h('p', { class: 'widget-caption', text: tr('ch11-up-cap') }));
    state.selId = selId;
    compute();
  }

  function compute() {
    const clipNorm = state.clipOn ? state.clip : null;
    rec = inspectUpdate({ lr: state.lr, weightDecay: state.wd, earlier: state.earlier, clipNorm });
    recPlain = state.clipOn ? inspectUpdate({ lr: state.lr, weightDecay: state.wd, earlier: state.earlier, clipNorm: null }) : rec;
    render();
  }

  // ----- pieces -----

  function matrixCard(title, note, values, shape, { signed = true, sel = true } = {}) {
    const rows = shape.length === 1 ? 1 : shape[0];
    const cols = shape.length === 1 ? shape[0] : shape[1];
    const mx = maxAbs(values) || 1;
    const tbody = [];
    for (let r = 0; r < rows; r++) {
      const cells = [];
      for (let c = 0; c < cols; c++) {
        const k = r * cols + c;
        const v = values[k];
        const pct = Math.round((Math.abs(v) / mx) * 38);
        const tint = signed && v < 0 ? 'var(--series-8)' : 'var(--series-1)';
        const attrs = {
          class: ['ch11-cell', sel && k === state.cell && 'is-sel'],
          style: { background: pct > 1 ? `color-mix(in srgb, ${tint} ${pct}%, var(--surface))` : null },
          'data-k': k,
        };
        if (sel) {
          attrs.tabindex = k === state.cell ? '0' : '-1'; attrs.role = 'button'; attrs['data-card'] = title;
          attrs['aria-label'] = tr('ch11-up-cell-aria', { r, c, v: fmt(v) });
          attrs.onClick = () => { state.cell = k; render(); };
          // keyboard: Enter or Space selects (the cell is already focused); the arrow keys move to the next weight and select it
          attrs.onKeydown = (e) => {
            const move = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key];
            if (move === undefined && e.key !== 'Enter' && e.key !== ' ') return;
            e.preventDefault();
            const next = move === undefined ? k : Math.min(rows * cols - 1, Math.max(0, k + move));
            state.cell = next;
            render();
            body.querySelector(`td[data-card="${CSS.escape(title)}"][data-k="${next}"]`)?.focus();
          };
        }
        cells.push(h('td', attrs, ...cellNodes(v)));
      }
      tbody.push(h('tr', {}, cells));
    }
    return h('figure', { class: 'ch11-card' },
      h('figcaption', {}, h('strong', { text: title }), note ? h('span', { class: 'ch11-card-note', text: note }) : null),
      h('div', { class: 'scroll-x' }, h('table', { class: 'ch11-matrix', 'aria-label': title }, h('tbody', {}, tbody))));
  }

  function normBars() {
    const rows = rec.tensors.map((tn) => {
      const mx = Math.max(rec.normBefore, state.clipOn ? state.clip : 0, 1e-12);
      return h('tr', {},
        h('th', { scope: 'row', text: tn.name }),
        h('td', { class: 'ch11-barcell' },
          h('div', { class: 'ch11-bar' }, h('span', { class: 'ch11-bar-raw', style: { width: `${(tn.rawNorm / mx) * 100}%` } }),
            rec.clipped ? h('span', { class: 'ch11-bar-clip', style: { width: `${(tn.gradNorm / mx) * 100}%` } }) : null)),
        h('td', { text: fmt(tn.rawNorm, 3) }),
        h('td', { text: rec.clipped ? fmt(tn.gradNorm, 3) : '—' }));
    });
    const legend = h('p', { class: 'ch11-bar-legend', 'aria-hidden': 'true' },
      h('span', {}, h('span', { class: 'ch11-bar-key ch11-bar-raw' }), tr('ch11-up-bar-raw')),
      rec.clipped ? h('span', {}, h('span', { class: 'ch11-bar-key ch11-bar-clip' }), tr('ch11-up-bar-clip')) : null);
    return h('div', {}, h('p', { class: 'ch11-hint', text: tr('ch11-up-norms-cap') }), legend, h('div', { class: 'scroll-x' }, h('table', { class: 'ch11-table ch11-norms' },
      h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: tr('ch11-up-col-tensor') }), h('th', { scope: 'col', text: tr('ch11-up-col-bar') }), h('th', { scope: 'col', text: tr('ch11-up-col-before') }), h('th', { scope: 'col', text: tr('ch11-up-col-after') }))),
      h('tbody', {}, rows))));
  }

  function effectTable() {
    const a = largestChange(recPlain), b = largestChange(rec);
    const row = (label, x, y) => h('tr', {}, h('th', { scope: 'row', text: label }), h('td', { text: fmt(x, 3) }), h('td', { text: fmt(y, 3) }));
    const rows = state.clipOn
      ? [row(tr('ch11-up-eff-no'), a.adamw, a.sgd), row(tr('ch11-up-eff-yes', { c: state.clip.toFixed(2) }), b.adamw, b.sgd)]
      : [row(tr('ch11-up-eff-no'), a.adamw, a.sgd)];
    return h('div', { class: 'scroll-x' }, h('table', { class: 'ch11-table' },
      h('caption', { text: tr('ch11-up-eff-cap') }),
      h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: '' }), h('th', { scope: 'col', text: tr('ch11-up-eff-adamw') }), h('th', { scope: 'col', text: tr('ch11-up-eff-sgd', { lr: state.lr.toFixed(3) }) }))),
      h('tbody', {}, rows)));
  }

  function worked(tn) {
    const k = state.cell;
    const [b1, b2] = rec.betas;
    const c1 = 1 - b1 ** tn.t, c2 = 1 - b2 ** tn.t;
    const lines = [
      ['ch11-w-g', { g: fmt(tn.grad[k]) }],
      ['ch11-w-m', { b1: b1, m0: paren(fmt(tn.m0[k])), g: paren(fmt(tn.grad[k])), m: fmt(tn.m[k]), one: (1 - b1).toFixed(2) }],
      ['ch11-w-v', { b2: b2, v0: fmt(tn.v0[k]), g: fmt(tn.grad[k]), v: fmt(tn.v[k]), one: (1 - b2).toFixed(3) }],
      ['ch11-w-mhat', { t: tn.t, m: fmt(tn.m[k]), c1: fmt(c1), mhat: fmt(tn.mhat[k]) }],
      ['ch11-w-vhat', { t: tn.t, v: fmt(tn.v[k]), c2: fmt(c2), vhat: fmt(tn.vhat[k]) }],
      ['ch11-w-step', { lr: rec.lr, mhat: paren(fmt(tn.mhat[k])), vhat: fmt(tn.vhat[k]), eps: sci(rec.eps, 1), step: fmt(tn.step[k]) }],
      tn.decayed
        ? ['ch11-w-decay', { lr: rec.lr, wd: rec.weightDecay, th: paren(fmt(tn.before[k])), decay: fmt(tn.decay[k]) }]
        : ['ch11-w-nodecay', {}],
      ['ch11-w-after', { th: fmt(tn.before[k]), decay: paren(fmt(tn.decay[k])), step: paren(fmt(tn.step[k])), after: fmt(tn.after[k]) }],
    ];
    return h('ol', { class: 'ch11-worked' }, lines.map(([key, vars]) => h('li', { text: tr(key, vars) })));
  }

  function render() {
    if (!rec) return;
    // everything under `body` is built again, and the picker is moved with it: remember what has the keyboard, then give it back
    const active = document.activeElement;
    const hadSelect = active === select;
    const hadCell = active && body.contains(active) && active.dataset && active.dataset.k !== undefined ? { card: active.dataset.card, k: active.dataset.k } : null;
    const tn = rec.tensors.find((x) => x.name === state.param) || rec.tensors[0];
    state.param = tn.name;
    select.replaceChildren(...rec.tensors.map((x) => h('option', { value: x.name, selected: x.name === state.param ? '' : null, text: `${x.name}  [${x.shape.join('×')}]` })));
    select.value = state.param;
    state.cell = Math.min(state.cell, tn.before.length - 1);
    const clipSummary = h('div', { class: 'ch11-bignums' },
      stat(tr('ch11-up-loss'), fmt(rec.loss, 4)),
      stat(tr('ch11-up-norm-before'), fmt(rec.normBefore, 4)),
      stat(tr('ch11-up-threshold'), state.clipOn ? state.clip.toFixed(2) : '—'),
      stat(tr('ch11-up-scale'), rec.clipped ? fmt(rec.scale, 4) : '1'),
      stat(tr('ch11-up-norm-after'), fmt(rec.normAfter, 4)));
    const cards = [
      matrixCard(tr('ch11-up-before'), '', tn.before, tn.shape),
      matrixCard(rec.clipped ? tr('ch11-up-grad-raw') : tr('ch11-up-grad'), '', tn.rawGrad, tn.shape, { sel: false }),
      rec.clipped ? matrixCard(tr('ch11-up-grad-clipped'), '', tn.grad, tn.shape, { sel: false }) : null,
      matrixCard(tr('ch11-up-m'), tr('ch11-up-m-note'), tn.m, tn.shape, { sel: false }),
      matrixCard(tr('ch11-up-v'), tr('ch11-up-v-note'), tn.v, tn.shape, { signed: false, sel: false }),
      matrixCard(tr('ch11-up-mhat'), tr('ch11-up-mhat-note', { t: tn.t }), tn.mhat, tn.shape, { sel: false }),
      matrixCard(tr('ch11-up-vhat'), '', tn.vhat, tn.shape, { signed: false, sel: false }),
      matrixCard(tr('ch11-up-step'), tr('ch11-up-step-note'), tn.step, tn.shape, { sel: false }),
      matrixCard(tr('ch11-up-decay'), tn.decayed ? tr('ch11-up-decay-note') : tr('ch11-up-nodecay-note'), tn.decay, tn.shape, { sel: false }),
      matrixCard(tr('ch11-up-after'), tr('ch11-up-after-note'), tn.after, tn.shape),
    ].filter(Boolean);
    // the "before" and "after" cards are the clickable ones; the others only follow the choice
    cards.forEach((c) => c.querySelectorAll('td').forEach((td) => { if (Number(td.dataset.k) === state.cell) td.classList.add('is-sel'); }));
    body.replaceChildren(
      h('h4', { class: 'ch11-sub', text: tr('ch11-up-h-clip') }),
      clipSummary,
      normBars(),
      h('h4', { class: 'ch11-sub', text: tr('ch11-up-h-adamw') }),
      h('div', { class: 'ch11-selectrow' }, h('label', { for: state.selId, class: 'ctl-label', text: tr('ch11-up-pick') }), select),
      h('p', { class: 'ch11-hint', text: tr('ch11-up-hint', { lr: rec.lr, wd: rec.weightDecay, b1: rec.betas[0], b2: rec.betas[1], eps: sci(rec.eps, 1) }) }),
      h('div', { class: 'ch11-cards' }, cards),
      h('h4', { class: 'ch11-sub', text: tr('ch11-up-h-worked', { name: tn.name, r: Math.floor(state.cell / (tn.shape[tn.shape.length - 1])), c: state.cell % tn.shape[tn.shape.length - 1] }) }),
      worked(tn),
      h('h4', { class: 'ch11-sub', text: tr('ch11-up-h-effect') }),
      effectTable());
    if (hadSelect) select.focus({ preventScroll: true });
    else if (hadCell && hadCell.card) body.querySelector(`td[data-card="${CSS.escape(hadCell.card)}"][data-k="${hadCell.k}"]`)?.focus({ preventScroll: true });
  }

  const stat = (label, value) => h('div', { class: 'ch11-stat' }, h('div', { class: 'ch11-stat-value', text: value }), h('div', { class: 'ch11-stat-label', text: label }));

  build();
  onLangChange(build);
  return {
    state, sliders: sl,
    get rec() { return rec; },
    get recPlain() { return recPlain; },
    set(patch) { Object.assign(state, patch); sl.earlier.set(state.earlier, { silent: true }); sl.lr.set(state.lr, { silent: true }); sl.wd.set(state.wd, { silent: true }); sl.clip.set(state.clip, { silent: true }); clipToggle.set(state.clipOn, { silent: true }); sl.clip.input.disabled = !state.clipOn; compute(); },
    cellKey: (card, key, k) => { const td = body.querySelector(`td[data-card="${CSS.escape(card)}"][data-k="${k}"]`); td.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })); return state.cell; },
    select: (name, cell = 0) => { state.param = name; state.cell = cell; render(); },
    root: () => body,
  };
}
