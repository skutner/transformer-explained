// Widget ch17-dpo: the DPO loss, as numbers, on the demo model and the model fine-tuned in the LoRA widget.
// Reference = the untouched demo model. Policy = the fine-tuned model. Neither was trained with the DPO loss: this
// only evaluates it. The log-probabilities come from the worker (lora-core.js); the loss is dpo-core.js.

import { slider } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { t, getLang, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch17.js';
import { dpoTerms } from './dpo-core.js';
import { bus } from './lora-bus.js';

const tr = (k, v) => t(S, k, v);
const r3 = (v) => Math.round(v * 1000) / 1000;
const show = (piece) => String(piece).replace(/ /g, '␣').replace(/\n/g, '↵');
const f3 = (v) => v.toFixed(3).replace('-', '−');

export function mountDpo(host) {
  const state = { beta: 0.1 };
  let ui = {}, ctl = null;

  /** The pairs as { pair, ref, policy, trained }: before any fine-tune the policy is the reference itself. */
  function pairs() {
    const r = bus.result, base = bus.base;
    const source = r ? r.dpo : base ? base.dpo : null;
    if (!source) return null;
    return source.map((p) => ({ ...p, policy: p.policy || p.ref, trained: Boolean(p.policy) }));
  }

  function build() {
    ctl = slider({
      label: tr('ch17-dpo-beta'), min: 0.05, max: 1, step: 0.05, value: state.beta,
      format: (v) => v.toFixed(2),
      onInput: (v) => { state.beta = v; paint(); },
    });
    ui = { out: h('div', { class: 'ch17-dpo-out' }), live: h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' }) };   // persistent live region
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch17-dpo-title') }),
      h('p', { class: 'ch17-lead', text: tr('ch17-dpo-lead') }),
      h('div', { class: 'ch17-controls' }, ctl.el),
      ui.live,
      ui.out,
      h('p', { class: 'widget-caption', text: tr('ch17-dpo-cap') }));
    paint();
  }

  function card(p) {
    const d = dpoTerms({ policy: p.policy, ref: p.ref, beta: state.beta });
    const row = (name, a, b, cls) => h('tr', { class: cls }, h('th', { scope: 'row', text: name }), h('td', { text: f3(a) }), h('td', { text: f3(b) }));
    return {
      d,
      el: h('section', { class: 'ch17-dpo-card', 'data-pair': p.id },
        h('h4', { class: 'ch17-h4' }, tr('ch17-dpo-pair'), ' ', h('code', { text: getLang() === 'ro' ? `„${p.prompt}”` : `“${p.prompt}”` })),
        h('div', { class: 'scroll-x' }, h('table', { class: 'data-table ch17-table ch17-dpo-table' },
          h('thead', {}, h('tr', {},
            h('th', { scope: 'col', text: '' }),
            h('th', { scope: 'col' }, tr('ch17-dpo-preferred'), ' ', h('code', { text: show(p.preferred) })),
            h('th', { scope: 'col' }, tr('ch17-dpo-other'), ' ', h('code', { text: show(p.other) })))),
          h('tbody', {},
            row(tr('ch17-dpo-ref'), p.ref.preferred, p.ref.other),
            row(tr('ch17-dpo-policy'), p.policy.preferred, p.policy.other),
            // worked out from the rounded numbers in the two rows above, so the subtraction can be redone by hand
            row(tr('ch17-dpo-ratio'), r3(p.policy.preferred) - r3(p.ref.preferred), r3(p.policy.other) - r3(p.ref.other), 'is-key')))),
        h('dl', { class: 'ch17-stats' },
          h('dt', { text: tr('ch17-dpo-margin') }), h('dd', { 'data-stat': 'margin', text: f3(d.margin) }),
          h('dt', { text: tr('ch17-dpo-loss') }), h('dd', { 'data-stat': 'loss', text: f3(d.loss) }),
          h('dt', { text: tr('ch17-dpo-pprefer') }), h('dd', { 'data-stat': 'pprefer', text: f3(d.pPreferred) }))),
    };
  }

  function paint() {
    const list = pairs();
    if (!list) { ui.out.replaceChildren(h('p', { class: 'ch17-msg', text: tr('ch17-lora-loading') })); return; }
    const cards = list.map(card);
    const trained = list.every((p) => p.trained);
    const note = trained ? tr('ch17-dpo-trained') : tr('ch17-dpo-untrained', { ln2: f3(Math.LN2) });
    ui.live.textContent = note;
    ui.out.replaceChildren(
      h('p', { class: 'ch17-note', text: note }),
      ...cards.map((c) => c.el));
    host.dataset.state = trained ? 'trained' : 'untrained';
  }

  build();
  const off = bus.on(paint);
  const stopLang = onLangChange(build);
  return {
    state, pairs,
    setBeta(v) { state.beta = v; ctl.set(v, { silent: true }); paint(); },
    cards: () => Array.from(host.querySelectorAll('.ch17-dpo-card')),
    stop() { off(); stopLang(); },
  };
}
