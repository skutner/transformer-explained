// Small pieces shared by the playground's panels.

import { h, uid } from '../../ui/util.js';

/** Format a number for the stats line. */
export const fmt = (v, digits = 3) => (v == null || !Number.isFinite(v) ? '–' : v.toFixed(digits));

/** A panel: a titled card. The expand button is added by the page (it knows the layout). */
export function makePanel(id, title, ...body) {
  const titleId = uid('gpt-pt');
  const head = h('div', { class: 'gpt-panel-head' }, h('h3', { class: 'gpt-panel-title', id: titleId, text: title }));
  const el = h('section', { class: 'gpt-panel', dataset: { panel: id }, 'aria-labelledby': titleId }, head, h('div', { class: 'gpt-panel-body' }, ...body));
  return { el, head, titleEl: head.firstChild, body: el.lastChild };
}

/** A labelled text input. */
export function textField({ label, value = '', placeholder = '', maxlength, id = uid('gpt-in'), inputmode, type = 'text', min, max }) {
  const input = h('input', { type, class: 'gpt-input', id, value, placeholder, maxlength, inputmode, min, max, autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false' });
  const labelEl = h('label', { class: 'ctl-label', for: id, text: label });
  const el = h('div', { class: 'ctl gpt-field' }, labelEl, input);
  return { el, input, labelEl, setLabel: (text) => { labelEl.textContent = text; } };
}

/** A one-line explanation under a control. */
export const note = (text, cls = '') => h('p', { class: ['gpt-note', cls], text });

/** Renames a button made by controls.button() in place (its text <span>), so its focus and state stay on a language change. */
export function setButtonLabel(b, text) {
  const span = b.querySelector('span');
  if (span) span.textContent = text;
}
