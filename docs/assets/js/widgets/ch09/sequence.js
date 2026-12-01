// Widget ch09-sequence: the loss of a whole text, position by position, from the demo model.
// For each token that has something before it: the probability the model gave it, and its loss −ln p, as bars.
// Then the average loss and the perplexity. The numbers come from core.js (the engine's crossEntropy).

import { toggle, button } from '../../ui/controls.js';
import { h, uid, formatNumber } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch09.js';
import { analyse, show, formatP, EXAMPLES } from './core.js';

const tr = (k, v) => t(S, k, v);
/** The loss bars run from 0 to this many nats; a longer bar ends in an arrow and its number tells the rest. */
export const LOSS_SCALE = 8;
const f2 = (v) => v.toFixed(2).replace('-', '−');
const f3 = (v) => v.toFixed(3).replace('-', '−');

/** "e^L" as nodes: the exponent becomes a real superscript. */
const raised = (text) => text.split(/\^(\w+)/).map((part, i) => (i % 2 ? h('sup', { text: part }) : part));

export function mountSequence(host, ctx) {
  const { model, tok } = ctx;
  const state = { text: EXAMPLES[0].text, lineBreak: false };
  let input, resultHost, last = null, pending = 0;
  const inputId = uid('ch09-text');

  function build() {
    const lb = toggle({ label: tr('ch09-seq-linebreak'), checked: state.lineBreak, onChange: (v) => { state.lineBreak = v; update(); } });
    input = h('input', {
      type: 'text', id: inputId, class: 'ch09-input', value: state.text, maxlength: 200, autocomplete: 'off', autocapitalize: 'off',
      spellcheck: 'false', lang: 'en', inputmode: 'text', enterkeyhint: 'done',
    });
    input.addEventListener('input', () => {
      state.text = input.value;
      cancelAnimationFrame(pending);
      pending = requestAnimationFrame(update);
    });
    const examples = h('div', { class: 'ch09-examples', role: 'group', 'aria-label': tr('ch09-seq-examples') },
      EXAMPLES.map((ex) => {
        const b = button({ label: ex.text, onClick: () => { state.text = ex.text; input.value = ex.text; update(); } });
        b.setAttribute('aria-pressed', String(ex.text === state.text));
        b.dataset.example = ex.id;
        return b;
      }));
    resultHost = h('div', { class: 'ch09-result' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch09-seq-title') }),
      h('div', { class: 'ch09-field' },
        h('label', { class: 'ctl-label', for: inputId, text: tr('ch09-seq-input') }),
        input),
      examples,
      h('div', { class: 'ch09-lb' }, lb.el),
      resultHost,
      h('p', { class: 'widget-caption', text: tr('ch09-seq-cap', { max: LOSS_SCALE, V: model.config.vocabSize, lnV: Math.log(model.config.vocabSize).toFixed(2) }) }));
    update();
  }

  function update() {
    const a = analyse(model, tok, state.text, { lineBreak: state.lineBreak });
    last = a;
    host.querySelectorAll('[data-example]').forEach((b) => {
      const ex = EXAMPLES.find((e) => e.id === b.dataset.example);
      b.setAttribute('aria-pressed', String(ex.text === state.text));
    });
    resultHost.replaceChildren(...render(a));
    host.dataset.state = a.status;
  }

  function render(a) {
    if (a.status === 'empty') return [h('p', { class: 'ch09-msg', role: 'status', text: tr('ch09-seq-empty') })];
    if (a.status === 'short') return [h('p', { class: 'ch09-msg', role: 'status', text: tr('ch09-seq-short') })];
    const parts = [];
    if (a.cut > 0) parts.push(h('p', { class: 'ch09-msg', role: 'status', text: tr('ch09-seq-cut', { n: a.fullLength, kept: a.n, cut: a.cut }) }));
    parts.push(h('dl', { class: 'ch09-stats ch09-summary', 'aria-live': 'polite' },
      h('dt', { text: tr('ch09-seq-stat-loss') }), h('dd', { 'data-stat': 'loss', text: f3(a.mean) }),
      h('dt', { text: tr('ch09-seq-stat-bits') }), h('dd', { 'data-stat': 'bits', text: f3(a.bits) }),
      h('dt', {}, ...raised(tr('ch09-seq-stat-ppl'))), h('dd', { 'data-stat': 'ppl', text: a.perplexity < 1000 ? f2(a.perplexity) : formatNumber(a.perplexity, 3) }),
      h('dt', { text: tr('ch09-seq-stat-n') }), h('dd', { 'data-stat': 'n', text: String(a.N) })));
    parts.push(h('p', { class: 'ch09-sumline', text: tr(state.lineBreak ? 'ch09-seq-sumline-on' : 'ch09-seq-sumline-off', { n: a.N, sum: f3(a.sum), mean: f3(a.mean), tokens: a.n }) }));
    const head = h('div', { class: 'ch09-row ch09-row-head', 'aria-hidden': 'true' },
      h('span', { text: tr('ch09-seq-col-token') }),
      h('span', { text: tr('ch09-seq-col-p') }),
      h('span', { text: tr('ch09-seq-col-loss') }),
      h('span', { text: tr('ch09-seq-col-guess') }));
    const list = h('ol', { class: 'ch09-rows', 'aria-label': tr('ch09-seq-list') },
      a.rows.map((r) => row(r)));
    parts.push(h('div', { class: 'ch09-table' }, head, list));
    return parts;
  }

  function row(r) {
    const ctxTokens = r.context.slice(-3).map(show).join(' ');
    const after = (r.context.length > 3 ? '… ' : '') + ctxTokens;
    const best = r.top.id === r.target;
    const over = r.loss > LOSS_SCALE;
    const guess = best ? tr('ch09-seq-guess-same') : tr('ch09-seq-guess', { token: show(r.top.token), p: formatP(r.top.p) });
    return h('li', {
      class: ['ch09-row', best && 'is-top'], 'data-t': r.t,
      'aria-label': tr('ch09-seq-row-label', { token: show(r.token), after, p: formatP(r.p), loss: f2(r.loss) }),
    },
    h('div', { class: 'ch09-cell ch09-tok' },
      h('span', { class: 'chip k-token ch09-chip', text: show(r.token) }),
      h('span', { class: 'ch09-after', text: tr('ch09-seq-row-after', { after }) })),
    h('div', { class: 'ch09-cell ch09-pcell' },
      h('span', { class: 'ch09-bar-name', text: 'p' }),
      h('span', { class: 'ch09-track' }, h('span', { class: 'ch09-fill ch09-fill-p', style: { width: `${Math.max(r.p * 100, 0.6)}%` } })),
      h('span', { class: 'ch09-num', text: formatP(r.p) })),
    h('div', { class: 'ch09-cell ch09-lcell' },
      h('span', { class: 'ch09-bar-name', text: tr('ch09-seq-loss-name') }),
      h('span', { class: ['ch09-track', over && 'is-over'] }, h('span', { class: 'ch09-fill ch09-fill-loss', style: { width: `${Math.min(100, Math.max((r.loss / LOSS_SCALE) * 100, 0.6))}%` } })),
      h('span', { class: 'ch09-num', text: f2(r.loss) })),
    h('div', { class: 'ch09-cell ch09-guess', text: guess }));
  }

  build();
  onLangChange(build);
  return {
    get state() { return state; },
    get last() { return last; },
    setText(text, { lineBreak } = {}) {
      state.text = text; input.value = text;
      if (lineBreak !== undefined) { state.lineBreak = lineBreak; build(); } else update();
    },
    rows: () => [...host.querySelectorAll('.ch09-rows > li')],
    stats: () => Object.fromEntries([...host.querySelectorAll('.ch09-summary dd')].map((d) => [d.dataset.stat, d.textContent])),
  };
}
