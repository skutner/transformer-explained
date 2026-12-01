// Widget ch09-gradient: the push that one position gives to every score, p − y, from the engine's backward pass.
// The real token is pushed up (its gradient is negative), the others down by as much as the model believed in them.

import { button } from '../../ui/controls.js';
import { h, uid } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch09.js';
import { analyse, pushRows, pushByFormula, rowScores, show, formatP, EXAMPLES, GRAD_K } from './core.js';
import { GRAD_POSITION } from './context.js';

const tr = (k, v) => t(S, k, v);
const f3 = (v) => v.toFixed(3).replace('-', '−');
const signed = (v) => (v > 0 ? '+' : '') + f3(v);
const K = GRAD_K;

export function mountGradient(host, ctx) {
  const { model, tok } = ctx;
  const state = { example: 'running', t: GRAD_POSITION };
  let analysis = null, view = null;
  let bodyHost, chipsHost;

  function build() {
    const examples = h('div', { class: 'ch09-examples', role: 'group', 'aria-label': tr('ch09-grad-examples') },
      EXAMPLES.map((ex) => {
        const b = button({ label: ex.text, onClick: () => { state.example = ex.id; state.t = ex.id === 'running' ? GRAD_POSITION : 0; compute(); render(); } });
        b.dataset.example = ex.id;
        return b;
      }));
    chipsHost = h('div', { class: 'ch09-examples ch09-positions', role: 'group', 'aria-label': tr('ch09-grad-positions') });
    bodyHost = h('div', { class: 'ch09-grad-body' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch09-grad-title') }),
      h('p', { class: 'ch09-lead', text: tr('ch09-grad-lead') }),
      examples,
      h('p', { class: 'ctl-label ch09-chips-label', id: uid('ch09-pl'), text: tr('ch09-grad-pick') }),
      chipsHost,
      bodyHost,
      h('p', { class: 'widget-caption', text: tr('ch09-grad-cap') }));
    compute();
    render();
  }

  function compute() {
    const ex = EXAMPLES.find((e) => e.id === state.example);
    analysis = analyse(model, tok, ex.text);
    state.t = Math.min(state.t, analysis.N - 1);
    view = pushRows(analysis, state.t, tok, K);
  }

  function render() {
    const a = analysis;
    host.querySelectorAll('[data-example]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.example === state.example)));
    chipsHost.replaceChildren(...a.rows.map((r) => {
      const b = button({ label: show(r.token), onClick: () => {
        state.t = r.t; view = pushRows(a, r.t, tok, K); render();
        chipsHost.querySelector(`[data-t="${r.t}"]`)?.focus({ preventScroll: true }); // the chips were rebuilt: keep the keyboard on the chosen one
      } });
      b.setAttribute('aria-pressed', String(r.t === state.t));
      b.dataset.t = r.t;
      return b;
    }));
    const r = a.rows[state.t];
    const after = a.pieces.slice(0, state.t + 1).map(show).join(' ');
    const scale = Math.max(1e-9, ...view.shown.map((s) => Math.abs(s.push)), view.rest.max);
    const bar = (v) => {
      const w = Math.max((Math.abs(v) / scale) * 50, v === 0 ? 0 : 0.5); // half of the track on each side of zero
      return h('span', { class: 'ch09-dtrack' },
        h('span', { class: 'ch09-dzero' }),
        h('span', { class: ['ch09-dfill', v < 0 ? 'is-neg' : 'is-pos'], style: v < 0 ? { right: '50%', width: `${w}%` } : { left: '50%', width: `${w}%` } }));
    };
    const line = (s) => h('li', {
      class: ['ch09-grad-row', s.right && 'is-right'],
      'aria-label': tr('ch09-grad-row-label', { token: show(s.token), p: formatP(s.p), push: signed(s.push), dir: s.push < 0 ? tr('ch09-grad-up') : tr('ch09-grad-down') }),
    },
    h('span', { class: 'ch09-gtok' }, h('span', { class: ['chip', 'k-token', 'ch09-chip'], text: show(s.token) })),
    h('span', { class: 'ch09-gp' }, h('span', { class: 'ch09-gp-label', text: 'p' }), h('span', { class: 'ch09-num', text: formatP(s.p) })),
    bar(s.push),
    h('span', { class: 'ch09-gpush' }, h('span', { class: 'ch09-num', text: signed(s.push) }), h('span', { class: 'ch09-garrow', text: s.push < 0 ? '↑' : '↓' })));
    const rest = view.rest;
    const restRow = h('li', { class: 'ch09-grad-row ch09-grad-rest', 'aria-label': tr('ch09-grad-rest-label', { n: rest.n, p: formatP(rest.p), push: signed(rest.push), max: signed(rest.max) }) },
      h('span', { class: 'ch09-gtok' }, h('span', { class: 'chip ch09-chip ch09-chip-rest', text: tr('ch09-grad-rest', { n: rest.n }) })),
      h('span', { class: 'ch09-gp' }, h('span', { class: 'ch09-gp-label', text: 'p' }), h('span', { class: 'ch09-num', text: formatP(rest.p) })),
      bar(rest.max),
      h('span', { class: 'ch09-gpush' }, h('span', { class: 'ch09-num', text: tr('ch09-grad-rest-push', { total: signed(rest.push) }) })));
    const f = pushByFormula(rowScores(a, state.t), a.targets[state.t]);
    let diff = 0;
    for (let j = 0; j < f.length; j++) diff = Math.max(diff, Math.abs(f[j] - view.grad[j]));
    bodyHost.replaceChildren(
      h('p', { class: 'ch09-gctx', text: tr('ch09-grad-context', { after, token: show(r.token), p: formatP(r.p), loss: f3(r.loss) }) }),
      h('div', { class: 'ch09-gtable' },
        h('div', { class: 'ch09-grad-row ch09-gtable-head', 'aria-hidden': 'true' },
          h('span', { text: tr('ch09-grad-col-token') }), h('span', { text: tr('ch09-grad-col-p') }),
          h('span', { class: 'ch09-gtable-axis', text: tr('ch09-grad-col-axis') }), h('span', { text: tr('ch09-grad-col-push') })),
        h('ul', { class: 'ch09-glist', 'aria-label': tr('ch09-grad-list') }, view.shown.map(line), restRow)),
      h('p', { class: 'ch09-gcheck', 'aria-live': 'polite', text: tr('ch09-grad-check', { V: a.V, total: Math.abs(view.total) < 1e-6 ? '0' : f3(view.total), diff: diff < 1e-6 ? '< 0.000001' : f3(diff) }) }));
    host.dataset.position = String(state.t);
    host.dataset.maxdiff = String(diff);
  }

  build();
  onLangChange(build);
  return {
    get state() { return state; },
    get view() { return view; },
    get analysis() { return analysis; },
    select(example, t) { state.example = example; state.t = t; compute(); render(); },
    rows: () => [...host.querySelectorAll('.ch09-glist > li')],
  };
}
