// One shared tooltip. Hover and keyboard focus show it; a tap shows it on touch; a tap elsewhere or Escape closes it.
// Canvas and SVG components call showTooltipAt() directly with their own hit testing.

import { uid } from './util.js';

let tipEl = null;
let owner = null;
let reanchor = null; // set while a focus-shown tooltip is open: it follows its element when the page scrolls

function ensure() {
  if (tipEl) return tipEl;
  tipEl = document.createElement('div');
  tipEl.id = 'te-tooltip';
  tipEl.className = 'tooltip';
  tipEl.setAttribute('role', 'tooltip');
  tipEl.hidden = true;
  document.body.append(tipEl);
  window.addEventListener('scroll', () => { if (reanchor) reanchor(); else hideTooltip(); }, { passive: true, capture: true });
  window.addEventListener('resize', () => hideTooltip());
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hideTooltip(); });
  return tipEl;
}

function fill(node, content) {
  node.replaceChildren();
  if (content == null) return false;
  if (typeof content === 'string') node.textContent = content; // never innerHTML: labels are untrusted
  else node.append(content);
  return true;
}

/**
 * Shows the tooltip near a viewport point (clientX, clientY). `ownerKey` identifies who showed it,
 * so that hideTooltip(ownerKey) from another component does not close it.
 */
export function showTooltipAt(x, y, content, ownerKey = null) {
  const tip = ensure();
  if (!fill(tip, content)) { hideTooltip(); return; }
  if (owner !== ownerKey) reanchor = null;
  owner = ownerKey;
  tip.hidden = false;
  tip.style.left = '0px';
  tip.style.top = '0px';
  const r = tip.getBoundingClientRect();
  const vw = document.documentElement.clientWidth;
  const vh = window.innerHeight;
  const gap = 14;
  const margin = 8;
  let top = y - r.height - gap;
  if (top < margin + 56) top = y + gap + 6; // not enough room above (leaves space for the top bar): go below
  if (top + r.height > vh - margin) top = Math.max(margin, vh - r.height - margin);
  let left = x - r.width / 2;
  left = Math.min(Math.max(margin, left), vw - r.width - margin);
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

export function hideTooltip(ownerKey) {
  if (!tipEl || tipEl.hidden) return;
  if (ownerKey !== undefined && owner !== ownerKey) return;
  tipEl.hidden = true;
  owner = null;
  reanchor = null;
}

export function tooltipElement() { return ensure(); }

/**
 * attachTooltip(el, getContent) -> { show(), hide(), detach() }
 * getContent() returns a string or a Node (or null for no tooltip). It is called on every show.
 */
export function attachTooltip(el, getContent, { placement = 'above' } = {}) {
  const key = {};
  const tip = ensure();
  if (!tip.id) tip.id = uid('tip');
  const anchor = () => {
    const r = el.getBoundingClientRect();
    return [r.left + r.width / 2, placement === 'below' ? r.bottom + 4 : r.top];
  };
  const show = () => {
    const content = getContent();
    if (content == null) return;
    const [x, y] = anchor();
    showTooltipAt(x, y, content, key);
    el.setAttribute('aria-describedby', tip.id);
  };
  const hide = () => { hideTooltip(key); el.removeAttribute('aria-describedby'); };

  const onEnter = (e) => { if (e.pointerType !== 'touch') show(); };
  const onLeave = (e) => { if (e.pointerType !== 'touch') hide(); };
  const onFocus = () => {
    if (!el.matches(':focus-visible')) return;
    show();
    // keyboard focus often scrolls the page; keep the tooltip attached to the element
    reanchor = () => { if (owner === key && !tip.hidden) { const [x, y] = anchor(); showTooltipAt(x, y, getContent(), key); } };
  };
  const onTouch = (e) => {
    if (e.pointerType !== 'touch') return;
    if (owner === key && !tip.hidden) hide(); else show();
  };
  const onDocDown = (e) => { if (owner === key && !el.contains(e.target)) hide(); };

  el.addEventListener('pointerenter', onEnter);
  el.addEventListener('pointerleave', onLeave);
  el.addEventListener('focus', onFocus);
  el.addEventListener('blur', hide);
  el.addEventListener('pointerup', onTouch);
  document.addEventListener('pointerdown', onDocDown, true);
  return {
    show, hide,
    detach() {
      hide();
      el.removeEventListener('pointerenter', onEnter);
      el.removeEventListener('pointerleave', onLeave);
      el.removeEventListener('focus', onFocus);
      el.removeEventListener('blur', hide);
      el.removeEventListener('pointerup', onTouch);
      document.removeEventListener('pointerdown', onDocDown, true);
    },
  };
}
