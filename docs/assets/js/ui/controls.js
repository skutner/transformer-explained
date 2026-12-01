// Controls: slider (with step buttons), toggle, segmented control, button.
// All are real <button>/<input> elements, so Tab, Space, Enter and arrow keys work without extra code.
// Sizes follow --hit (36 px for a mouse, 44 px when any touch input exists).

import { h, uid } from './util.js';
import { icon } from './icons.js';
import { t, onLangChange } from './i18n.js';
import ui from '../i18n/components.js';

/** Calls fn on every language change while `node` is in the page; stops by itself once the node has been removed after being in it. */
function followLang(node, fn) {
  // `seen` once the node has been on the page, so a control that was removed unsubscribes itself. A control built inside
  // another language listener is inserted in the same task: check again one frame later.
  let seen = node.isConnected;
  if (!seen && typeof requestAnimationFrame === 'function') requestAnimationFrame(() => { if (node.isConnected) seen = true; });
  const stop = onLangChange(() => {
    if (node.isConnected) seen = true; else if (seen) { stop(); return; }
    fn();
  });
  return stop;
}

/**
 * slider({ label, min, max, step, value, format, onInput, onChange, stepButtons })
 * Returns { el, input, get(), set(v, {silent}), setRange(min, max, step), setLabel(text), destroy() }.
 * The step buttons' aria-labels follow the language by themselves (and setLabel); a widget calls setLabel(text) from its own
 * onLangChange listener for the label.
 * onInput fires while dragging and on every step; onChange when a gesture ends.
 */
export function slider({ label, min = 0, max = 1, step = 0.01, value = min, format, onInput, onChange, stepButtons = true, id = uid('sl') } = {}) {
  const fmt = format || ((v) => String(v));
  const labelEl = h('label', { class: 'ctl-label', for: id, text: label });
  const out = h('output', { class: 'ctl-value', for: id });
  const input = h('input', { type: 'range', class: 'ctl-range', id, min, max, step, value });
  const stepLabel = (dir) => `${t(ui, dir < 0 ? 'ui-minus' : 'ui-plus')}: ${label}`;
  const mk = (dir) => h('button', {
    type: 'button',
    class: 'btn btn-icon btn-step',
    'aria-label': stepLabel(dir),
    onClick: () => {
      if (dir < 0) input.stepDown(); else input.stepUp();
      sync();
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
    },
  }, icon(dir < 0 ? 'minus' : 'plus', { size: 18 }));
  const minus = stepButtons ? mk(-1) : null;
  const plus = stepButtons ? mk(1) : null;
  const el = h('div', { class: 'ctl ctl-slider' },
    h('div', { class: 'ctl-head' }, labelEl, out),
    h('div', { class: 'ctl-slider-row' }, minus, h('div', { class: 'ctl-range-wrap' }, input), plus));

  function sync() {
    const v = Number(input.value);
    const lo = Number(input.min), hi = Number(input.max);
    input.style.setProperty('--pct', `${hi > lo ? ((v - lo) / (hi - lo)) * 100 : 0}%`);
    out.textContent = fmt(v);
    input.setAttribute('aria-valuetext', fmt(v));
    if (minus) minus.disabled = v <= lo;
    if (plus) plus.disabled = v >= hi;
  }
  input.addEventListener('input', () => { sync(); onInput?.(Number(input.value)); });
  input.addEventListener('change', () => { sync(); onChange?.(Number(input.value)); });
  sync();
  const stopLang = followLang(el, () => {
    if (minus) minus.setAttribute('aria-label', stepLabel(-1));
    if (plus) plus.setAttribute('aria-label', stepLabel(1));
  });
  return {
    el, input,
    destroy: stopLang,
    get: () => Number(input.value),
    set(v, { silent = false } = {}) { input.value = v; sync(); if (!silent) onInput?.(Number(input.value)); },
    setRange(lo, hi, st) { input.min = lo; input.max = hi; if (st != null) input.step = st; sync(); },
    setLabel(text) {
      label = text;
      labelEl.textContent = text;
      if (minus) minus.setAttribute('aria-label', stepLabel(-1));
      if (plus) plus.setAttribute('aria-label', stepLabel(1));
    },
  };
}

/** toggle({ label, checked, onChange }) -> { el, get(), set(v, {silent}) }. A switch: role="switch", Space or Enter flips it. */
export function toggle({ label, checked = false, onChange, id = uid('tg') } = {}) {
  const labelEl = h('span', { class: 'ctl-toggle-text', text: label });
  const el = h('button', { type: 'button', role: 'switch', id, class: 'ctl ctl-toggle', 'aria-checked': String(!!checked) },
    h('span', { class: 'ctl-toggle-track', 'aria-hidden': 'true' }, h('span', { class: 'ctl-toggle-knob' })),
    labelEl);
  const set = (v, { silent = false } = {}) => {
    checked = !!v;
    el.setAttribute('aria-checked', String(checked));
    if (!silent) onChange?.(checked);
  };
  el.addEventListener('click', () => set(!checked));
  return { el, get: () => checked, set, setLabel: (text) => { labelEl.textContent = text; } };
}

/**
 * segmented({ label, options: [{value, label}], value, onChange }) -> { el, get(), set(v, {silent}), setLabel(text), setOptions(options) }.
 * A radio group; arrow keys move the choice. setOptions(options) renames the buttons in place (same values, same order),
 * so a widget can relabel on a language change without rebuilding the control (focus and choice stay).
 */
export function segmented({ label, options, value, onChange, id = uid('sg') } = {}) {
  let current = value ?? options[0]?.value;
  const labelEl = label ? h('div', { class: 'ctl-label', id: id + '-label', text: label }) : null;
  const buttons = options.map((o) => h('button', {
    type: 'button', role: 'radio', class: 'ctl-seg-btn', 'data-option': String(o.value), text: o.label,
  }));
  const group = h('div', { class: 'ctl-seg', role: 'radiogroup', 'aria-labelledby': label ? id + '-label' : null }, buttons);
  const el = h('div', { class: 'ctl ctl-segmented' }, labelEl, group);

  const paint = () => {
    options.forEach((o, i) => {
      const on = o.value === current;
      buttons[i].setAttribute('aria-checked', String(on));
      buttons[i].tabIndex = on ? 0 : -1;
    });
  };
  const set = (v, { silent = false } = {}) => {
    if (v === current) return;
    current = v;
    paint();
    if (!silent) onChange?.(current);
  };
  buttons.forEach((b, i) => {
    b.addEventListener('click', () => set(options[i].value));
    b.addEventListener('keydown', (e) => {
      const dir = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!dir) return;
      e.preventDefault();
      const j = (i + dir + options.length) % options.length;
      buttons[j].focus();
      set(options[j].value);
    });
  });
  paint();
  return {
    el, get: () => current, set,
    setLabel(text) { if (labelEl) labelEl.textContent = text; },
    setOptions(next) {
      next.forEach((o, i) => { if (buttons[i]) { buttons[i].textContent = o.label; options[i] = { ...options[i], label: o.label }; } });
    },
  };
}

/** button({ label, onClick, variant: 'default' | 'primary' | 'ghost', icon, title, iconOnly }) -> HTMLButtonElement */
export function button({ label, onClick, variant = 'default', icon: iconName, title, iconOnly = false, type = 'button' } = {}) {
  const b = h('button', {
    type,
    class: ['btn', variant !== 'default' && `btn-${variant}`, iconOnly && 'btn-icon'],
    title: title || (iconOnly ? label : null),
    'aria-label': iconOnly ? label : null,
  });
  if (iconName) b.append(icon(iconName, { size: 18 }));
  if (!iconOnly && label) b.append(h('span', { text: label }));
  if (onClick) b.addEventListener('click', onClick);
  return b;
}
