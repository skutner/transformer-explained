// Widget 1: the attention step-through. One query token of the running example, five stages: the scores, the division by
// the square root of d_k, the causal mask, the softmax weights (bars and lines between the tokens) and the weighted sum of
// the values. All numbers come from the small engine example of data.js (random weights, fixed seed).
//
// Layout: one column per token. From top to bottom: the lines between the tokens (SVG), the token buttons (the query is
// chosen here), then one band of seven numbers for each stage reached so far. Every band lines up with its token.

import { button, slider } from '../../ui/controls.js';
import { mountDiagram, curve, path, svg, g } from '../../ui/svg.js';
import { h, clamp } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch03.js';
import { rich, setRich } from './rich.js';
import { attendRow, dotTerms, fx, DEFAULT_QUERY } from './data.js';
import { keepFocus, liveRegion } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);
const STAGES = ['scores', 'scale', 'mask', 'softmax', 'sum'];
export const MULTS = [0.25, 0.5, 1, 2, 4, 8, 16];
const fmtMult = (m) => `×${m}`;

/** A small table of numbers (a matrix of the example). highlight: a row index to mark. */
function matTable({ caption, rowLabels, colLabels, data, highlight, digits = 1 }) {
  const head = h('tr', {}, h('th', { scope: 'col', text: '' }), ...colLabels.map((c) => h('th', { scope: 'col', text: c })));
  const body = data.map((row, i) => h('tr', { class: i === highlight ? 'is-query' : null },
    h('th', { scope: 'row', text: rowLabels[i] }), ...row.map((v) => h('td', { text: fx(v, digits) }))));
  return h('div', { class: 'ch03-mat' },
    h('div', { class: 'ch03-mat-cap' }, ...rich(caption)),
    h('div', { class: 'scroll-x' }, h('table', { class: 'ch03-mat-table' }, h('thead', {}, head), h('tbody', {}, body))));
}

export function mountSteps(host, ctx, prev) {
  const ex = ctx.example;
  const T = ex.T;
  const state = prev?.state ?? { q: DEFAULT_QUERY, stage: 1, mult: 1, pair: DEFAULT_QUERY };
  let row = attendRow(ex, state.q, state.mult);
  let diagram = null;
  let arcW = 0;

  const label = (j) => ex.labels[j];
  const dim = (j) => state.stage >= 3 && j > state.q;

  // ----- controls -----
  const tokButtons = ex.labels.map((lab, j) => h('button', {
    type: 'button', class: 'ch03-tok', 'aria-pressed': 'false', 'data-j': j,
    onClick: () => { state.q = j; state.pair = j; refresh(); },
  }, h('span', { class: 'ch03-tok-text', text: lab })));
  const pickGroup = h('div', { class: 'ch03-grid ch03-toks', role: 'group', 'aria-label': tr('ch03-st-pick') }, tokButtons);

  const stageButtons = STAGES.map((id, k) => h('button', {
    type: 'button', class: 'ch03-stage', 'data-stage': k + 1,
    onClick: () => { state.stage = k + 1; refresh(); },
  }, h('span', { class: 'ch03-stage-n', text: String(k + 1) }), h('span', { class: 'ch03-stage-name', text: tr(`ch03-stage-${id}`) })));
  const stageRow = h('div', { class: 'ch03-stages', role: 'group', 'aria-label': tr('ch03-st-stages') }, stageButtons);
  const next = button({ label: tr('ch03-st-next'), variant: 'primary', onClick: () => { state.stage = state.stage >= STAGES.length ? 1 : state.stage + 1; refresh(); } });
  const nextLabel = next.querySelector('span');

  const multSlider = slider({
    label: tr('ch03-st-mult'), min: 0, max: MULTS.length - 1, step: 1, value: MULTS.indexOf(state.mult),
    format: (i) => fmtMult(MULTS[i]),
    onInput: (i) => { state.mult = MULTS[i]; refresh(); },
  });
  const multWrap = h('div', { class: 'ch03-mult' }, multSlider.el, h('p', { class: 'widget-caption ch03-mult-note' }));

  const status = h('p', { class: 'ch03-status' });
  const live = liveRegion(); // one short announcement per change, not the whole explanation and the arithmetic
  const arcHost = h('div', { class: 'ch03-arcs' });
  const bandsHost = h('div', { class: 'ch03-bands' });
  const workHost = h('p', { class: 'ch03-work' });
  const sumHost = h('div', { class: 'ch03-sumhost' });
  const numbers = h('details', { class: 'ch03-numbers' });
  numbers.open = !!prev?.numbersOpen;

  // ----- the lines between the tokens -----
  function buildArcs(width) {
    const w = Math.max(80, Math.floor(width));
    arcW = w;
    const slot = w / T;
    const Hs = clamp(Math.round(slot * 1.25), 72, 112);
    const root = svg(w, Hs, { cls: 'diagram ch03-arcs-svg' });
    const x = (j) => (j + 0.5) * slot;
    const yb = Hs - 1;
    const q = state.q;
    const faint = state.stage < 3;
    const weighted = state.stage >= 4;
    const keep = [];
    for (let j = 0; j < T; j++) {
      if (j > q && !faint) continue; // after the mask the future tokens are cut off
      const weight = row.weights[j];
      if (weighted && weight < 0.004) continue;
      keep.push(j);
    }
    // the thickest lines go first, so that thin ones stay visible on top
    keep.sort((a, b) => (weighted ? row.weights[a] - row.weights[b] : b - a));
    // The arrow heads end side by side above the query: the earlier tokens on its left, the later (faint) ones on its right,
    // each with its own place, and the self-loop in the middle.
    const endAt = new Map();
    for (const side of [-1, 1]) {
      const js = keep.filter((j) => (side < 0 ? j < q : j > q)).sort((a, b) => a - b);
      js.forEach((j, i) => {
        const frac = js.length > 1 ? i / (js.length - 1) : 0;
        endAt.set(j, x(q) + side * slot * (0.2 + 0.27 * frac)); // far tokens end furthest out, along the whole top of the box
      });
    }
    for (const j of keep) {
      const width1 = weighted ? 1.5 + 9 * Math.sqrt(row.weights[j]) : faint ? 1.5 : 3;
      const cls = ['ch03-arc', faint && j > q ? 'is-future' : '', weighted ? 'is-weighted' : ''].filter(Boolean).join(' ');
      if (j === q) {
        const r = Math.min(slot * 0.13, 8);
        const loop = path(`M${x(q) - r} ${yb} C${x(q) - r * 1.8} ${yb - r * 3.2} ${x(q) + r * 1.8} ${yb - r * 3.2} ${x(q) + r - 3} ${yb - 3}`, { class: 'dline', 'stroke-width': width1 });
        root.append(g({ class: `darrow k-attn ${cls}` }, loop));
        continue;
      }
      const dx = Math.abs(x(j) - x(q));
      const peak = Math.min(0.17 * dx + 14, Hs - 16);
      const endX = endAt.get(j);
      // the control point sits close above the end point, so each arrow head comes down steeply along its own arc
      root.append(curve(x(j), yb, endX + (x(j) - endX) * 0.22, yb - peak * 2, endX, yb - 2, { kind: 'attn', width: width1, head: faint ? 6 : Math.max(8, 4 + width1 * 1.4), cls }));
    }
    return root;
  }

  // ----- bands -----
  const bandLabel = (key, vars) => h('div', { class: 'ch03-band-label' }, ...rich(tr(key, vars)));
  function band(key, cells, { vars, extra } = {}) {
    return h('div', { class: ['ch03-band', extra] }, bandLabel(key, vars), h('div', { class: 'ch03-grid ch03-cells' }, cells));
  }
  const cell = (j, text, { cls, tag = 'div', attrs } = {}) => h(tag, { class: ['ch03-cell', ...[].concat(cls || []), dim(j) && 'is-masked'], ...attrs }, h('span', { class: 'ch03-num', text }));

  function buildBands() {
    const q = state.q;
    const out = [];
    const sqrt = fx(ex.sqrtDk, 2);
    // 1 scores (these are buttons: a tap shows the arithmetic)
    // until step 3 a score is a button (a tap shows its arithmetic); later the arithmetic line is gone, so the cells are plain
    const live = state.stage <= 2;
    out.push(band('ch03-band-scores', row.scores.map((s, j) => cell(j, fx(s), live ? {
      tag: 'button',
      cls: ['ch03-cell-btn', state.pair === j && 'is-picked'],
      attrs: { type: 'button', 'aria-pressed': String(state.pair === j), 'aria-label': tr('ch03-cell-aria', { key: label(j), query: label(q), v: fx(s) }), onClick: () => { state.pair = j; refresh(); } },
    } : {})), { vars: { query: label(q) } }));
    if (state.stage >= 2) out.push(band('ch03-band-scale', row.scaled.map((s, j) => cell(j, fx(s))), { vars: { sqrt } }));
    if (state.stage >= 3) out.push(band('ch03-band-mask', row.scaled.map((s, j) => cell(j, j > q ? '−∞' : fx(s), { cls: j > q && 'is-neginf' })), { vars: { sqrt } }));
    if (state.stage >= 4) {
      if (state.mult !== 1) {
        out.push(band('ch03-band-times', row.scaled.map((s, j) => cell(j, j > q ? '−∞' : fx(s * state.mult), { cls: j > q && 'is-neginf' })), { vars: { m: fmtMult(state.mult) } }));
      }
      out.push(band('ch03-band-weights', row.weights.map((wgt, j) => {
        const c = h('div', { class: ['ch03-cell', 'ch03-wcell', dim(j) && 'is-masked'], style: { '--w': String(wgt) } },
          h('span', { class: 'ch03-num', text: fx(wgt) }),
          h('span', { class: 'ch03-bar', 'aria-hidden': 'true' }));
        return c;
      }), { extra: 'ch03-band-w' }));
    }
    // A score cell is a button: when the reader picks one, the bands are rebuilt and focus goes to the same cell.
    const focusedAt = bandsHost.contains(document.activeElement) ? Array.from(bandsHost.querySelectorAll('button')).indexOf(document.activeElement) : -1;
    bandsHost.replaceChildren(...out);
    if (focusedAt >= 0) bandsHost.querySelectorAll('button')[focusedAt]?.focus({ preventScroll: true });
  }

  function workings() {
    if (state.stage > 2) { workHost.hidden = true; return; }
    workHost.hidden = false;
    const q = state.q, j = state.pair;
    const terms = dotTerms(ex, q, j);
    const parts = ex.Q[q].map((qv, k) => `(${fx(qv)} × ${fx(ex.K[j][k])})`).join(' + ');
    const base = tr('ch03-work', { query: label(q), key: label(j), terms: parts, score: fx(row.scores[j], 3), q: ex.Q[q].map((v) => fx(v)).join(', '), k: ex.K[j].map((v) => fx(v)).join(', ') });
    const scaled = state.stage >= 2 ? ' ' + tr('ch03-work-scaled', { score: fx(row.scores[j], 3), sqrt: fx(ex.sqrtDk, 2), scaled: fx(row.scaled[j], 3) }) : '';
    workHost.textContent = base + scaled;
    void terms;
  }

  function buildSum() {
    if (state.stage < 5) { sumHost.hidden = true; sumHost.replaceChildren(); return; }
    sumHost.hidden = false;
    const q = state.q;
    const head = h('tr', {}, h('th', { scope: 'col', text: tr('ch03-sum-token') }), h('th', { scope: 'col', text: tr('ch03-sum-w') }),
      ...Array.from({ length: ex.dk }, (_, k) => h('th', { scope: 'col', text: tr('ch03-sum-col', { k }) })));
    const rows = [];
    for (let j = 0; j <= q; j++) {
      rows.push(h('tr', {}, h('th', { scope: 'row', text: label(j) }), h('td', { text: fx(row.weights[j], 3) }),
        ...row.contrib[j].map((v) => h('td', { text: fx(v, 3) }))));
    }
    rows.push(h('tr', { class: 'ch03-sum-row' }, h('th', { scope: 'row', text: tr('ch03-sum-total') }), h('td', { text: fx(row.weights.reduce((s, v) => s + v, 0), 3) }),
      ...row.sum.map((v) => h('td', { text: fx(v, 3) }))));
    sumHost.replaceChildren(
      h('div', { class: 'ch03-band-label', text: tr('ch03-band-sum', { query: label(q) }) }),
      h('div', { class: 'scroll-x' }, h('table', { class: 'ch03-sum-table' }, h('thead', {}, head), h('tbody', {}, rows))),
      h('p', { class: 'widget-caption ch03-sum-note', text: tr('ch03-sum-note', { dk: ex.dk, last: ex.dk - 1, query: label(q), out: row.out.map((v) => fx(v, 3)).join(', ') }) }));
  }

  function buildNumbers() {
    const open = numbers.open;
    const ql = ex.labels;
    const ks = Array.from({ length: ex.dk }, (_, k) => String(k)); // dimensions count from 0
    const ds = Array.from({ length: ex.d }, (_, k) => String(k));
    numbers.replaceChildren(
      h('summary', { text: tr('ch03-numbers-sum') }),
      h('p', { class: 'widget-caption' }, ...rich(tr('ch03-numbers-intro', { T, d: ex.d, dk: ex.dk, seed: ex.seed }))),
      h('div', { class: 'ch03-mats' },
        matTable({ caption: tr('ch03-m-x', { T, d: ex.d }), rowLabels: ql, colLabels: ds, data: ex.X }),
        matTable({ caption: tr('ch03-m-wq', { d: ex.d, dk: ex.dk }), rowLabels: ds, colLabels: ks, data: ex.Wq }),
        matTable({ caption: tr('ch03-m-wk', { d: ex.d, dk: ex.dk }), rowLabels: ds, colLabels: ks, data: ex.Wk }),
        matTable({ caption: tr('ch03-m-wv', { d: ex.d, dk: ex.dk }), rowLabels: ds, colLabels: ks, data: ex.Wv }),
        matTable({ caption: tr('ch03-m-q', { T, dk: ex.dk }), rowLabels: ql, colLabels: ks, data: ex.Q, highlight: state.q, digits: 2 }),
        matTable({ caption: tr('ch03-m-k', { T, dk: ex.dk }), rowLabels: ql, colLabels: ks, data: ex.K, digits: 2 }),
        matTable({ caption: tr('ch03-m-v', { T, dk: ex.dk }), rowLabels: ql, colLabels: ks, data: ex.V, digits: 2 })));
    numbers.open = open;
  }

  function statusText() {
    const q = state.q;
    const vars = {
      query: label(q), n: q + 1, T, dk: ex.dk, sqrt: fx(ex.sqrtDk, 2), m: fmtMult(state.mult),
      max: fx(row.max), first: label(0), last: label(q),
      top: label(row.weights.indexOf(row.max)),
    };
    let text = tr(`ch03-st-${state.stage}`, vars);
    if (state.stage === 4 && q === 0) text += ' ' + tr('ch03-st-4-first', vars);
    return text;
  }

  function refresh() {
    row = attendRow(ex, state.q, state.mult);
    tokButtons.forEach((b, j) => {
      const on = j === state.q;
      b.setAttribute('aria-pressed', String(on));
      b.classList.toggle('is-query', on);
      b.classList.toggle('is-key', !on && j <= state.q);
      b.classList.toggle('is-future', dim(j));
      b.setAttribute('aria-label', tr(on ? 'ch03-tok-aria-on' : 'ch03-tok-aria', { token: ex.labels[j] }));
    });
    stageButtons.forEach((b, k) => {
      const on = k + 1 === state.stage;
      b.setAttribute('aria-pressed', String(on));
      b.classList.toggle('is-on', on);
      b.classList.toggle('is-done', k + 1 < state.stage);
      b.setAttribute('aria-label', tr('ch03-stage-aria', { n: k + 1, name: tr(`ch03-stage-${STAGES[k]}`) }));
    });
    nextLabel.textContent = tr(state.stage >= STAGES.length ? 'ch03-st-restart' : 'ch03-st-next');
    multWrap.hidden = state.stage < 4;
    multSlider.set(MULTS.indexOf(state.mult), { silent: true });
    setRich(multWrap.querySelector('.ch03-mult-note'), tr('ch03-mult-note', { m: fmtMult(state.mult), sqrt: fx(ex.sqrtDk, 2), nodiv: String(Number(ex.sqrtDk.toFixed(2))), dk: ex.dk, max: fx(row.max) }));
    setRich(status, statusText());
    live.say(tr(state.stage === 4 ? 'ch03-live-4' : 'ch03-live', { n: state.stage, name: tr(`ch03-stage-${STAGES[state.stage - 1]}`), query: label(state.q), max: fx(row.max), top: label(row.weights.indexOf(row.max)) }));
    buildBands();
    workings();
    buildSum();
    buildNumbers();
    diagram?.rebuild();
  }

  host.replaceChildren(
    h('h3', { class: 'widget-title', text: tr('ch03-st-title') }),
    h('p', { class: 'ch03-pick-label ctl-label', text: tr('ch03-st-pick') }),
    arcHost, pickGroup,
    h('div', { class: 'ch03-controls' }, stageRow, next),
    status, live.el, bandsHost, workHost, multWrap, sumHost,
    h('p', { class: 'widget-caption' }, ...rich(tr('ch03-st-caption', { dk: ex.dk, seed: ex.seed }))),
    numbers);
  host.style.setProperty('--cols', String(T));
  host.classList.add('ch03-widget');

  diagram = mountDiagram(arcHost, (w) => buildArcs(w));
  refresh();

  const off = onLangChange(() => { off(); diagram.stop(); keepFocus(host, () => mountSteps(host, ctx, { state, numbersOpen: numbers.open })); });
  return {
    state,
    get row() { return row; },
    setQuery(j) { state.q = j; state.pair = j; refresh(); },
    setStage(k) { state.stage = k; refresh(); },
    setMult(m) { state.mult = m; refresh(); },
    /** A self-check on every query token and every slider position: the weights sum to 1, the masked ones are 0, and the output is the weighted sum. */
    selfCheck() {
      const problems = [];
      const near = (a, b, tol = 1e-5) => Math.abs(a - b) <= tol;
      for (const m of MULTS) {
        for (let i = 0; i < T; i++) {
          const r = attendRow(ex, i, m);
          if (!near(r.weights.reduce((s, v) => s + v, 0), 1)) problems.push(`query ${i}, ×${m}: weights do not sum to 1`);
          for (let j = i + 1; j < T; j++) if (r.weights[j] !== 0) problems.push(`query ${i}, ×${m}: masked weight ${j} is not 0`);
          r.out.forEach((o, k) => { if (!near(o, r.sum[k], 1e-4)) problems.push(`query ${i}, ×${m}: output ${k} is not the weighted sum`); });
        }
      }
      return problems;
    },
    arcWidth: () => arcW,
  };
}

