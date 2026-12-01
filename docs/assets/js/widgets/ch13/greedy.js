// Widget 1 (data-widget="ch13-greedy"): greedy decoding one token at a time. The bars are the model's probabilities
// for the next token; the best one is marked. "Add" appends it to the text and asks the model again.

import { h } from '../../ui/util.js';
import { button, segmented } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch13.js';
import { PROMPTS, view, logitsAfter, label } from './core.js';
import { createBars, prob } from './bars.js';

const tr = (k, v) => t(S, k, v);
export const MAX_ADDED = 120;   // the text stops growing here (about four windows of the model); Start over clears it

export function mountGreedy(host, ctx) {
  const { model, tok } = ctx;
  const T = model.config.contextLength;
  const state = { promptId: PROMPTS[0].id, ids: [], added: 0 };
  let els = {};
  let bars, picker;

  const promptText = () => PROMPTS.find((p) => p.id === state.promptId).text;
  const reset = () => { state.ids = Array.from(tok.encode(promptText())); state.added = 0; refresh(); };

  function current() {
    const logits = logitsAfter(model, state.ids);
    const v = view(logits, { greedy: true });
    return { v, winner: v.order[0] };
  }

  function add(n) {
    n = Math.min(n, MAX_ADDED - state.added);
    if (n <= 0) return;
    for (let i = 0; i < n; i++) state.ids.push(current().winner);
    state.added += n;
    refresh();
  }

  function refresh() {
    const { v, winner } = current();
    bars.update(v, { winnerId: winner }, tok.vocab);
    const text = tok.decode(state.ids);
    const head = tok.decode(state.ids.slice(0, state.ids.length - state.added));
    const newPart = text.startsWith(head) ? text.slice(head.length) : '';
    els.text.replaceChildren(h('span', { class: 'ch13-prompt', text: head }), h('span', { class: 'ch13-new', text: newPart }));
    const top = v.rows[0], second = v.rows[1];
    els.status.textContent = tr('ch13-gr-status', {
      tok: label(tok.vocab[top.id]), p: prob(top.base), tok2: label(tok.vocab[second.id]), p2: prob(second.base),
    }) + (state.ids.length >= T ? ` ${tr('ch13-gr-window', { n: T })}` : '')
      + (state.added >= MAX_ADDED ? ` ${tr('ch13-gr-cap', { n: MAX_ADDED })}` : '');
    const full = state.added >= MAX_ADDED;
    for (const b of [els.add1, els.add10]) {
      if (b.disabled !== full && full && document.activeElement === b) els.reset.focus();   // keep the keyboard focus
      b.disabled = full;
    }
    state.last = { winner, top: top.base };
  }

  function render() {
    bars = createBars({ winner: true });
    picker = segmented({
      label: tr('ch13-prompt-label'),
      options: PROMPTS.map((p) => ({ value: p.id, label: p.text })),
      value: state.promptId,
      onChange: (v) => { state.promptId = v; reset(); },
    });
    els = {
      text: h('p', { class: 'ch13-greedy-text', lang: 'en', 'aria-live': 'polite' }),
      status: h('p', { class: 'ch13-status', 'aria-live': 'polite' }),
    };
    els.add1 = button({ label: tr('ch13-gr-add1'), variant: 'primary', onClick: () => add(1) });
    els.add10 = button({ label: tr('ch13-gr-add10'), onClick: () => add(10) });
    els.reset = button({ label: tr('ch13-gr-reset'), variant: 'ghost', onClick: reset });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch13-gr-title') }),
      picker.el,
      h('div', { class: 'ch13-field' }, h('div', { class: 'ctl-label', text: tr('ch13-gr-text') }), els.text),
      h('div', { class: 'widget-row ch13-actions' }, els.add1, els.add10, els.reset),
      h('div', { class: 'ctl-label ch13-bars-title', text: tr('ch13-gr-bars') }),
      bars.el,
      els.status,
      h('p', { class: 'widget-caption', text: tr('ch13-gr-caption') }));
    if (state.ids.length === 0) { state.ids = Array.from(tok.encode(promptText())); state.added = 0; }
    refresh();
  }

  render();
  onLangChange(render);
  return {
    state, reset,
    pick(id) { picker.set(id); },
    add,
    text: () => tok.decode(state.ids),
    winner: () => current().winner,
    buttons: els,
  };
}
