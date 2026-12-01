// Widget ch17-template: a chat as one flat token sequence, and which tokens count toward the loss.
// The tokens and the losses come from the demo model and the engine's crossEntropy with a mask (template-core.js).

import { segmented, button } from '../../ui/controls.js';
import { h, uid } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch17.js';
import { EXAMPLES, chatTokens, maskedLoss } from './template-core.js';

const tr = (k, v) => t(S, k, v);
const show = (piece) => String(piece).replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥');
const f2 = (v) => v.toFixed(2).replace('-', '−');
const f1 = (v) => v.toFixed(1).replace('-', '−');

const ROLE_KIND = { system: 'norm', user: 'query', header: 'key', answer: 'value', end: 'residual' };
const ROLE_KEY = { system: 'ch17-role-system', user: 'ch17-role-user', header: 'ch17-role-header', answer: 'ch17-role-answer', end: 'ch17-role-end' };

export function mountTemplate(host, ctx) {
  const { model, tok } = ctx;
  const T = model.config.contextLength;
  const state = { ...EXAMPLES[0], mode: 'all', example: EXAMPLES[0].id };
  const ids = { system: uid('ch17-sys'), user: uid('ch17-usr'), answer: uid('ch17-ans') };
  let fields, modeCtl, out, live, last = null, pending = 0;
  let liveText = [];   // what the persistent live region says after the next update

  function field(key, name) {
    const input = h('input', {
      type: 'text', id: ids[key], class: 'ch17-input', value: state[key], maxlength: 60, autocomplete: 'off', autocapitalize: 'off',
      spellcheck: 'false', lang: 'en', inputmode: 'text', enterkeyhint: 'done', 'data-field': key,
    });
    input.addEventListener('input', () => {
      state[key] = input.value;
      state.example = null;
      cancelAnimationFrame(pending);
      pending = requestAnimationFrame(update);
    });
    return { input, el: h('div', { class: 'ch17-field' }, h('label', { class: 'ctl-label', for: ids[key], text: tr(name) }), input) };
  }

  function build() {
    fields = { system: field('system', 'ch17-tpl-system'), user: field('user', 'ch17-tpl-user'), answer: field('answer', 'ch17-tpl-answer') };
    const exampleBox = h('div', { class: 'ch17-examples', role: 'group', 'aria-label': tr('ch17-tpl-examples') },
      EXAMPLES.map((ex) => {
        const b = button({ label: `${ex.user} → ${ex.answer}`, onClick: () => setExample(ex.id) });
        b.dataset.example = ex.id;
        return b;
      }));
    modeCtl = segmented({
      label: tr('ch17-tpl-mode'),
      options: [{ value: 'all', label: tr('ch17-tpl-mode-all') }, { value: 'answer', label: tr('ch17-tpl-mode-answer') }],
      value: state.mode,
      onChange: (v) => { state.mode = v; update(); },
    });
    out = h('div', { class: 'ch17-tpl-out' });
    live = h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' });   // one persistent live region (a re-created one is often not announced)
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch17-tpl-title') }),
      h('p', { class: 'ch17-lead', text: tr('ch17-tpl-lead', { T }) }),
      exampleBox,
      h('div', { class: 'ch17-fields' }, fields.system.el, fields.user.el, fields.answer.el),
      h('div', { class: 'ch17-mode' }, modeCtl.el),
      live,
      out,
      h('p', { class: 'widget-caption', text: tr('ch17-tpl-cap') }));
    update();
  }

  function setExample(id) {
    const ex = EXAMPLES.find((e) => e.id === id);
    Object.assign(state, { system: ex.system, user: ex.user, answer: ex.answer, example: id });
    for (const k of ['system', 'user', 'answer']) fields[k].input.value = state[k];
    update();
  }

  function setText({ system, user, answer }) {
    Object.assign(state, { system, user, answer, example: null });
    for (const k of ['system', 'user', 'answer']) fields[k].input.value = state[k];
    update();
  }

  function setMode(mode) {
    state.mode = mode;
    modeCtl.set(mode, { silent: true });
    modeCtl.el.querySelectorAll('[role=radio]').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.option === mode)));
    update();
  }

  function update() {
    host.querySelectorAll('[data-example]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.example === state.example)));
    const chat = chatTokens(tok, state, T);
    const all = maskedLoss(model, chat, 'all');
    const ans = maskedLoss(model, chat, 'answer');
    last = { chat, all, ans, active: state.mode === 'all' ? all : ans };
    liveText = [];
    out.replaceChildren(...render(last));
    live.textContent = liveText.join(' ');
    host.dataset.mode = state.mode;
  }

  function render({ chat, all, ans, active }) {
    const parts = [];
    if (chat.cut > 0) {
      const text = tr('ch17-tpl-cut', { n: chat.fullLength, kept: chat.ids.length, cut: chat.cut, T });
      liveText.push(text);
      parts.push(h('p', { class: 'ch17-msg', text }));
    }
    if (chat.ids.length < 2) {
      liveText.push(tr('ch17-tpl-short'));
      return [...parts, h('p', { class: 'ch17-msg', text: tr('ch17-tpl-short') })];
    }

    // The tokens, grouped by role, each with the loss of predicting it.
    const groups = [];
    chat.roles.forEach((role, i) => {
      const prev = groups[groups.length - 1];
      if (prev && prev.role === role) prev.items.push(i);
      else groups.push({ role, items: [i] });
    });
    const strip = h('ol', { class: 'ch17-strip', 'aria-label': tr('ch17-tpl-strip') },
      groups.map((grp) => h('li', { class: ['ch17-group', `k-${ROLE_KIND[grp.role]}`], 'data-role': grp.role },
        h('span', { class: 'ch17-group-name', text: tr(ROLE_KEY[grp.role]) }),
        h('ul', { class: 'ch17-chips' }, grp.items.map((i) => chip(chat, i, active))))));
    parts.push(strip);

    const k = active.count;
    const sumline = state.mode === 'all' ? 'ch17-tpl-sum-all' : 'ch17-tpl-sum-answer';
    parts.push(h('dl', { class: 'ch17-stats' },
      h('dt', { text: tr('ch17-tpl-stat-all', { n: all.count }) }), h('dd', { 'data-stat': 'all', class: state.mode === 'all' ? 'is-on' : null, text: f2(all.loss) }),
      h('dt', { text: tr('ch17-tpl-stat-answer', { n: ans.count }) }), h('dd', { 'data-stat': 'answer', class: state.mode === 'answer' ? 'is-on' : null, text: ans.count ? f2(ans.loss) : '—' })));
    // one decimal always: whole-number shares of k tokens can add up to more than 100% (18 tokens at 6% each is 108%)
    const sum = k > 0 ? tr(sumline, { k, N: active.N, rest: active.N - k, share: (100 / k).toFixed(1) }) : tr('ch17-tpl-none');
    liveText.push(`${tr('ch17-tpl-stat-all', { n: all.count })}: ${f2(all.loss)}.`, `${tr('ch17-tpl-stat-answer', { n: ans.count })}: ${ans.count ? f2(ans.loss) : '—'}.`, sum);
    parts.push(h('p', { class: 'ch17-sumline', text: sum }));
    return parts;
  }

  function chip(chat, i, active) {
    const piece = show(chat.pieces[i]);
    const row = i > 0 ? active.rows[i - 1] : null; // the prediction of token i is made at position i - 1
    const on = row ? row.counted : false;
    const lossText = row ? f1(row.loss) : '—';
    const status = i === 0 ? tr('ch17-tok-first') : on ? tr('ch17-tok-counted') : tr('ch17-tok-skipped');
    return h('li', {
      class: ['ch17-chip', on ? 'is-counted' : 'is-skipped', chat.marks[i] && 'is-marker'],
      'data-counted': on ? 'true' : 'false', 'data-token': piece, 'data-role': chat.roles[i],
      'aria-label': tr('ch17-tok-aria', { token: piece, loss: row ? f2(row.loss) : '—', state: status }),
    },
    h('code', { class: 'ch17-piece', text: piece }),
    h('span', { class: 'ch17-loss', text: lossText }));
  }

  build();
  const stopLang = onLangChange(() => { build(); });
  return {
    setExample, setText, setMode,
    get last() { return last; },
    get state() { return { ...state }; },
    chips: () => Array.from(host.querySelectorAll('.ch17-chip')),
    stop: stopLang,
  };
}
