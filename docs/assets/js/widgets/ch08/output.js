// Widget ch08-output: from the last token's final vector to probabilities.
// Row by row: the token, its score (the dot product of the final vector with that token's column of the unembedding
// matrix), and its probability (the softmax of all the scores). Choosing a row shows the multiplication and the
// division behind its two bars. All numbers come from analyse() in context.js, which reads them off the recorded tape.

import { h, formatNumber, fmtInt } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { segmented } from '../../ui/controls.js';
import { Heatmap } from '../../ui/heatmap.js';
import S from '../../i18n/ch08.js';
import { show, unembeddingColumn, dot } from './context.js';

const tr = (k, v) => t(S, k, v);
const f2 = (v) => v.toFixed(2).replace('-', '−');
const f3 = (v) => v.toFixed(3);
const big = fmtInt;

export const PROMPTS = [
  { id: 'running', text: 'The cat sat on the' },
  { id: 'dog', text: 'The dog ate the' },
  { id: 'girl', text: 'The girl' },
];

export function mountOutput(host, ctx) {
  const { model, tok } = ctx;
  const K = 8;
  const state = { prompt: PROMPTS[0].id, token: 0 };
  let data = null; // analyse() of the current prompt
  let strip = null;
  let ui = null;

  const compute = () => {
    const p = PROMPTS.find((x) => x.id === state.prompt);
    data = p.text === ctx.run.text ? ctx.run : ctx.analyse(p.text, K);
    state.token = 0;
  };

  function detail(row) {
    // the multiplication behind the score, and the division behind the probability
    const column = unembeddingColumn(model, row.id);
    const score = dot(data.hidden, column);
    const products = Array.from(data.hidden, (x, k) => x * column[k]);
    const first = products.slice(0, 3).map(f2).join(' + ').replace(/\+ −/g, '− ');
    let total = 0;
    for (const z of data.logits) total += Math.exp(z);
    const mine = Math.exp(score);
    return {
      score, first, d: data.d, mine, total,
      text: tr('ch08-out-dot', { token: show(row.token), first, d: data.d, score: f2(score) }),
      soft: Number.isFinite(total) && total < 1e300
        ? tr('ch08-out-softmax', { token: show(row.token), e: big(mine), sum: big(total), p: f3(row.p), V: data.V })
        : '',
    };
  }

  function bars() {
    const rows = data.top.slice(0, K);
    const shownP = rows.reduce((s, r) => s + r.p, 0);
    const others = data.V - rows.length;
    const lo = Math.min(0, ...rows.map((r) => r.logit)), hi = Math.max(0, ...rows.map((r) => r.logit));
    const span = hi - lo || 1;
    const zero = ((0 - lo) / span) * 100;
    const list = rows.map((r, i) => {
      const left = Math.min(zero, ((r.logit - lo) / span) * 100), width = Math.abs(((r.logit - 0) / span) * 100);
      const btn = h('button', {
        type: 'button', class: ['ch08-out-row', i === state.token && 'is-selected'], 'data-i': i, 'aria-pressed': String(i === state.token),
        'aria-label': tr('ch08-out-row-label', { token: show(r.token), score: f2(r.logit), p: f3(r.p) }),
        onClick: () => select(i),
      },
      h('span', { class: 'ch08-out-token' }, h('span', { class: 'ch08-chip', text: show(r.token) })),
      h('span', { class: 'ch08-out-cell ch08-out-score' },
        h('span', { class: 'ch08-out-lab', text: tr('ch08-out-lab-score') }),
        h('span', { class: 'ch08-out-track' }, h('span', { class: 'ch08-out-zero', style: { left: `${zero}%` } }), h('span', { class: 'ch08-out-bar ch08-bar-score', style: { left: `${left}%`, width: `${Math.max(width, 0.8)}%` } })),
        h('span', { class: 'ch08-out-num', text: f2(r.logit) })),
      h('span', { class: 'ch08-out-cell ch08-out-prob' },
        h('span', { class: 'ch08-out-lab', text: tr('ch08-out-col-prob') }),
        h('span', { class: 'ch08-out-track' }, h('span', { class: 'ch08-out-bar ch08-bar-prob', style: { left: '0%', width: `${Math.max(r.p * 100, 0.6)}%` } })),
        h('span', { class: 'ch08-out-num', text: f3(r.p) })));
      return btn;
    });
    // everything else
    let rest = 1 - shownP;
    const restLogits = [];
    const shown = new Set(rows.map((r) => r.id));
    for (let j = 0; j < data.V; j++) if (!shown.has(j)) restLogits.push(data.logits[j]);
    const restMax = Math.max(...restLogits), restMin = Math.min(...restLogits);
    const other = h('div', { class: 'ch08-out-row ch08-out-others', role: 'group', 'aria-label': tr('ch08-out-others-label', { n: others }) },
      h('span', { class: 'ch08-out-token' }, h('span', { class: 'ch08-chip ch08-chip-others', text: tr('ch08-out-others', { n: others }) })),
      h('span', { class: 'ch08-out-cell ch08-out-score' },
        h('span', { class: 'ch08-out-range', text: tr('ch08-out-range', { lo: f2(restMin), hi: f2(restMax) }) })),
      h('span', { class: 'ch08-out-cell ch08-out-prob' },
        h('span', { class: 'ch08-out-lab', text: tr('ch08-out-col-prob') }),
        h('span', { class: 'ch08-out-track' }, h('span', { class: 'ch08-out-bar ch08-bar-prob ch08-bar-rest', style: { left: '0%', width: `${Math.max(rest * 100, 0.6)}%` } })),
        h('span', { class: 'ch08-out-num', text: f3(rest) })));
    return { list, other, shownP, rest };
  }

  function render() {
    if (!data) compute();
    strip?.destroy?.();
    const lastToken = show(data.pieces[data.T - 1]);
    const chips = segmented({
      label: tr('ch08-out-prompt'),
      options: PROMPTS.map((p) => ({ value: p.id, label: p.text })),
      value: state.prompt,
      onChange: (v) => {
        const had = host.contains(document.activeElement); // the chips are rebuilt: keep the keyboard on the chosen one
        state.prompt = v; compute(); render();
        if (had) host.querySelector(`.ctl-seg-btn[data-option="${v}"]`)?.focus({ preventScroll: true });
      },
    });
    const { list, other, shownP, rest } = bars();
    const sel = data.top[state.token];
    const d = detail(sel);

    const stripHost = h('div', { class: 'ch08-out-strip' });
    const head = h('div', { class: 'ch08-out-colhead', 'aria-hidden': 'true' },
      h('span', { class: 'ch08-out-token', text: tr('ch08-out-col-token') }),
      h('span', { class: 'ch08-out-cell', text: tr('ch08-out-col-score') }),
      h('span', { class: 'ch08-out-cell', text: tr('ch08-out-col-prob') }));
    const sumLine = h('p', { class: 'ch08-out-sum', 'data-sum': (shownP + rest).toFixed(6), text: tr('ch08-out-sum', { n: list.length, a: f3(shownP), b: f3(rest), total: (shownP + rest).toFixed(3) }) });
    ui = {
      dot: h('p', { class: 'ch08-out-dot', 'aria-live': 'polite', text: d.text }),
      soft: h('p', { class: 'ch08-out-soft', text: d.soft }),
    };
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch08-out-title') }),
      h('div', { class: 'widget-row ch08-out-top' }, chips.el),
      h('p', { class: 'ch08-out-text', text: tr('ch08-out-vector', { text: data.text, token: lastToken, d: data.d, T: data.T }) }),
      stripHost,
      h('div', { class: 'ch08-out-table', role: 'group', 'aria-label': tr('ch08-out-table-label') }, head, ...list, other),
      sumLine,
      ui.dot, ui.soft,
      h('p', { class: 'widget-caption', text: tr('ch08-out-caption', { V: data.V }) }));
    const stripCols = data.d % 16 === 0 ? 16 : data.d % 8 === 0 ? 8 : data.d;
    strip = new Heatmap(stripHost, {
      rows: data.d / stripCols, cols: stripCols, values: data.hidden, diverging: true, focusable: false, legend: true, tools: true,
      minCell: 10, maxCell: 28, format: (v) => formatNumber(v, 2), ariaLabel: tr('ch08-out-strip-label', { token: lastToken, d: data.d }),
    });
    host.dataset.prompt = state.prompt;
  }

  function select(i) {
    state.token = i;
    const rows = host.querySelectorAll('.ch08-out-row[data-i]');
    rows.forEach((r) => { const on = Number(r.dataset.i) === i; r.classList.toggle('is-selected', on); r.setAttribute('aria-pressed', String(on)); });
    const d = detail(data.top[i]);
    ui.dot.textContent = d.text;
    ui.soft.textContent = d.soft;
  }

  render();
  onLangChange(() => render());

  return {
    get data() { return data; },
    state,
    select,
    setPrompt(id) { state.prompt = id; compute(); render(); },
    rows: () => data.top.slice(0, K),
    /** The numbers behind a row, for the checks: the score recomputed as a dot product, and the probability from the scores. */
    detailOf: (i) => detail(data.top[i]),
  };
}
