// Two small helpers that the chapter 1 to 6 widgets share (DEVELOPMENT.md section 8):
//   keepFocus(host, fn)  runs fn() (a rebuild of host's content) and puts keyboard focus back on the matching element.
//   liveRegion(opts)     one persistent aria-live element whose text is set (throttled) instead of recreated.

import { h } from '../../ui/util.js';

/**
 * Runs `rebuild()`, which replaces the children of `host`, and then restores focus (and the caret or selection of a
 * text field) to the element at the same place in the new tree. An element that was focused outside `host` is untouched.
 * `key` may be given to find the element by an attribute: the element gets matched by data-focus-key when it has one,
 * otherwise by its position among the host's elements.
 */
export function keepFocus(host, rebuild) {
  const active = document.activeElement;
  const inside = active && active !== document.body && host.contains(active);
  let key = null, index = -1, tag = '', sel = null;
  if (inside) {
    key = active.getAttribute('data-focus-key');
    index = Array.from(host.querySelectorAll('*')).indexOf(active);
    tag = active.tagName;
    try { sel = [active.selectionStart, active.selectionEnd, active.selectionDirection]; } catch { sel = null; }
  }
  rebuild();
  if (!inside) return;
  let next = null;
  if (key) next = Array.from(host.querySelectorAll('[data-focus-key]')).find((e) => e.getAttribute('data-focus-key') === key) || null;
  if (!next && index >= 0) {
    const cand = host.querySelectorAll('*')[index];
    if (cand && cand.tagName === tag) next = cand;
  }
  if (!next || next === document.activeElement) return;
  try { next.focus({ preventScroll: true }); } catch { return; }
  if (sel && sel[0] != null) { try { next.setSelectionRange(sel[0], sel[1], sel[2] || 'none'); } catch { /* not a text field */ } }
}

/**
 * One live element for a widget. `say(text)` waits until the reader has stopped changing things for `delay`
 * milliseconds, then sets the text once, so a screen reader announces a short summary, not every keystroke or tick.
 * `el` is visually hidden; put it into the widget once and keep it there.
 * It is silent while the widget is being drawn (the first moment after it is made) and for a moment after `quiet()`,
 * which a widget calls before it rebuilds itself for a language change: a reader hears only what their own actions caused.
 */
export function liveRegion({ delay = 700, politeness = 'polite' } = {}) {
  const el = h('p', { class: 'visually-hidden', role: 'status', 'aria-live': politeness, 'aria-atomic': 'true' });
  let timer = null;
  let last = '';
  let muted = true;
  let unmute = setTimeout(() => { muted = false; }, 0);
  return {
    el,
    quiet(ms = 150) {
      muted = true;
      clearTimeout(unmute);
      unmute = setTimeout(() => { muted = false; }, ms);
    },
    // `force`: an outcome the reader must hear even during a rebuild (a run that ends right after a language switch).
    say(text, { force = false } = {}) {
      clearTimeout(timer);
      if (muted && !force) { last = text; return; }
      timer = setTimeout(() => {
        timer = null;
        if (text === last) { el.textContent = ''; setTimeout(() => { el.textContent = text; }, 30); } else el.textContent = text;
        last = text;
      }, delay);
    },
    clear() { clearTimeout(timer); timer = null; el.textContent = ''; last = ''; },
  };
}
