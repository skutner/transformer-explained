// Detail panel: a bottom sheet on phones, a side panel on tablets and desktops (the CSS decides by width, so it
// re-lays out live). Escape, the close button, a tap on the dim area, and a swipe down (phone) close it.

import { h, trapFocus, uid, clamp } from './util.js';
import { icon } from './icons.js';
import { t, onLangChange } from './i18n.js';
import ui from '../i18n/components.js';

let active = null;

/**
 * openDetail({ title, content: Node, onClose, opener }) -> { close(), el, body }. Only one panel is open at a time.
 * `title` may be a function returning the text; it is called again on a language change (the close button follows the language too).
 * Focus returns to `opener` (pass the button that was pressed: Safari does not focus buttons on click) or, if omitted,
 * to the element that had focus when the panel opened.
 */
export function openDetail({ title, content, onClose, opener: openerEl } = {}) {
  if (active) active.close();
  const opener = openerEl || document.activeElement;
  const titleId = uid('dp-title');

  const closeBtn = h('button', { type: 'button', class: 'btn btn-icon dp-close', 'aria-label': t(ui, 'ui-close') }, icon('close'));
  const grab = h('div', { class: 'dp-grab', 'aria-hidden': 'true' }, h('span', { class: 'dp-grab-bar' }));
  const header = h('div', { class: 'dp-header' }, grab, h('div', { class: 'dp-title-row' },
    h('h2', { class: 'dp-title', id: titleId, text: (typeof title === 'function' ? title() : title) ?? '' }), closeBtn));
  const body = h('div', { class: 'dp-body' });
  if (content) body.append(content);
  const panel = h('div', {
    class: 'detail-panel', 'data-detail-panel': '', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': titleId, tabindex: '-1',
  }, header, body);
  const scrim = h('div', { class: 'dp-scrim' });
  const root = h('div', { class: 'dp-root' }, scrim, panel);
  document.body.append(root);
  // Another overlay (e.g. a full-screen graph) may already hold the page lock; keep it on close.
  const hadOverlay = document.documentElement.classList.contains('has-overlay');
  document.documentElement.classList.add('has-overlay');

  // Everything behind the panel is inert for keyboards and screen readers
  const behind = ['#site-content', '#site-sidebar', '#page-outline', '.top-bar'].map((s) => document.querySelector(s)).filter(Boolean);
  for (const n of behind) n.inert = true;
  const release = trapFocus(root);

  const stopLang = onLangChange(() => {
    closeBtn.setAttribute('aria-label', t(ui, 'ui-close'));
    if (typeof title === 'function') panel.querySelector('.dp-title').textContent = title() ?? '';
  });
  let closed = false;
  function close() {
    if (closed) return;
    closed = true;
    stopLang();
    active = null;
    release();
    document.removeEventListener('keydown', onKey, true);
    for (const n of behind) n.inert = false;
    root.classList.remove('is-open');
    const done = () => {
      root.remove();
      if (!hadOverlay) document.documentElement.classList.remove('has-overlay');
    };
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) done(); else setTimeout(done, 240);
    if (opener && opener.isConnected && typeof opener.focus === 'function') opener.focus({ preventScroll: true });
    onClose?.();
  }
  function onKey(e) {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
  }
  document.addEventListener('keydown', onKey, true);
  closeBtn.addEventListener('click', close);
  // On touch screens the click that follows the opening tap can land on the new scrim and close the
  // panel at once; ignore scrim clicks in the first moments after opening.
  const openedAt = performance.now();
  scrim.addEventListener('click', () => { if (performance.now() - openedAt > 400) close(); });

  // Swipe down on the header closes the sheet (phone only; the header is the drag handle).
  let startY = null, dy = 0, startT = 0;
  const isSheet = () => window.matchMedia('(max-width: 699px)').matches;
  header.addEventListener('pointerdown', (e) => {
    if (!isSheet() || e.target.closest('button')) return;
    startY = e.clientY; dy = 0; startT = performance.now();
    header.setPointerCapture(e.pointerId);
    panel.style.transition = 'none';
  });
  header.addEventListener('pointermove', (e) => {
    if (startY == null) return;
    dy = clamp(e.clientY - startY, 0, window.innerHeight);
    panel.style.transform = `translateY(${dy}px)`;
  });
  const end = () => {
    if (startY == null) return;
    const fast = dy / Math.max(1, performance.now() - startT) > 0.5;
    startY = null;
    panel.style.transition = '';
    if (dy > 90 || (fast && dy > 30)) { panel.style.transform = ''; close(); } else panel.style.transform = '';
  };
  header.addEventListener('pointerup', end);
  header.addEventListener('pointercancel', end);

  requestAnimationFrame(() => {
    root.classList.add('is-open');
    (body.querySelector('[autofocus]') || closeBtn).focus({ preventScroll: true });
  });

  active = { close, el: panel, body };
  return active;
}

export function closeDetail() { active?.close(); }
