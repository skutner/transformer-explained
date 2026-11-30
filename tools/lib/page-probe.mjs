// Functions that run inside the page (they are serialised with toString(), so
// each one must be fully self-contained and must not close over anything).

/** One measurement pass. Returns plain JSON. */
export function probe(opts) {
  const SELECTOR = 'button, a.button, input:not([type=hidden]), select, textarea, [role=button], [role=slider], [role=switch], [role=tab]';
  const html = document.documentElement;
  const scopeEl = opts && opts.scope ? document.querySelector(opts.scope) : document.body;

  function rendered(el) {
    if (!el || !el.isConnected) return false;
    if (typeof el.checkVisibility === 'function' && !el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  }
  function onScreenX(el) {
    const r = el.getBoundingClientRect();
    return r.right > 1 && r.left < window.innerWidth - 1;
  }
  function describe(el) {
    let s = el.localName;
    if (el.id) s += `#${el.id}`;
    else if (typeof el.className === 'string' && el.className.trim()) s += `.${el.className.trim().split(/\s+/)[0]}`;
    const label = (el.getAttribute('aria-label') || el.textContent || el.getAttribute('title') || el.getAttribute('name') || '').replace(/\s+/g, ' ').trim().slice(0, 24);
    return label ? `${s} "${label}"` : s;
  }
  function rectOf(el) {
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) };
  }
  function region(sel) {
    const el = document.querySelector(sel);
    if (!el) return { exists: false, visible: false, rect: null };
    return { exists: true, visible: rendered(el) && onScreenX(el), rendered: rendered(el), rect: rectOf(el) };
  }

  const out = {
    innerWidth: window.innerWidth,
    innerHeight: window.innerHeight,
    scrollWidth: html.scrollWidth,
    bodyScrollWidth: document.body ? document.body.scrollWidth : 0,
    layout: html.dataset.layout || null,
    lang: html.dataset.lang || null,
    regions: {
      content: region('#site-content'),
      sidebar: region('#site-sidebar'),
      menu: region('#menu-button'),
      outline: region('#page-outline'),
    },
    declaredIcon: !!document.querySelector('link[rel~="icon"]'),
    hasCheck: !!(window.__check && typeof window.__check.run === 'function'),
  };

  // Overlap of sidebar and content, when both are visible.
  const sb = document.querySelector('#site-sidebar');
  const ct = document.querySelector('#site-content');
  out.overlap = null;
  if (sb && ct && out.regions.sidebar.visible && out.regions.content.visible) {
    const a = sb.getBoundingClientRect();
    const b = ct.getBoundingClientRect();
    const ow = Math.min(a.right, b.right) - Math.max(a.left, b.left);
    const oh = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    if (ow > 1 && oh > 1) out.overlap = { w: Math.round(ow), h: Math.round(oh) };
  }

  // Text smaller than 12 px (HTML: computed font-size; SVG: font-size times the screen scale).
  const small = [];
  let textElements = 0;
  const walker = document.createTreeWalker(scopeEl || document.body, NodeFilter.SHOW_TEXT);
  const seen = new Set();
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (!/\S/.test(n.nodeValue)) continue;
    const el = n.parentElement;
    if (!el || seen.has(el)) continue;
    seen.add(el);
    if (el.closest('script, style, noscript, template, head, title')) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;
    const isSvg = typeof SVGElement !== 'undefined' && el instanceof SVGElement;
    let size;
    if (isSvg) {
      const t = el.closest('text') || el;
      const ctm = typeof t.getScreenCTM === 'function' ? t.getScreenCTM() : null;
      const r = t.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) continue;
      const scale = ctm ? Math.hypot(ctm.a, ctm.b) : 1;
      size = parseFloat(cs.fontSize) * scale;
    } else {
      if (!rendered(el)) continue;
      const r = el.getBoundingClientRect();
      if (r.width <= 1 || r.height <= 1) continue;
      size = parseFloat(cs.fontSize);
    }
    textElements++;
    if (size < 11.99) small.push({ el: describe(el) + (isSvg ? ' (svg)' : ''), size: Math.round(size * 100) / 100, text: n.nodeValue.replace(/\s+/g, ' ').trim().slice(0, 30) });
  }
  out.textElements = textElements;
  out.smallText = small;

  // Interactive controls.
  const els = [];
  const info = [];
  for (const el of (scopeEl || document).querySelectorAll(SELECTOR)) {
    if (!rendered(el)) continue;
    if (el.closest('[inert]')) continue;
    const r = el.getBoundingClientRect();
    const radio = el.localName === 'input' && el.type === 'radio' && el.name;
    els.push(el);
    info.push({
      desc: describe(el),
      w: Math.round(r.width * 10) / 10,
      h: Math.round(r.height * 10) / 10,
      // An explicit tabindex below 0 is a deliberate choice (roving tabindex); a missing one on a role=button is a bug.
      tabbable: !el.disabled && !(el.hasAttribute('tabindex') && el.tabIndex < 0),
      group: radio ? `radio:${el.form ? 'f' : ''}:${el.name}` : null,
      onScreenX: onScreenX(el),
    });
  }
  window.__chkEls = els;
  function focusStyle(el) {
    const cs = getComputedStyle(el);
    const outline = cs.outlineStyle === 'none' || parseFloat(cs.outlineWidth) === 0
      ? 'none'
      : [cs.outlineStyle, cs.outlineWidth, cs.outlineColor, cs.outlineOffset].join(' ');
    return `${outline}|${cs.boxShadow}`;
  }
  window.__chkFocusStyle = focusStyle;
  window.__chkBase = els.map(focusStyle);
  out.interactive = info;
  out.touchBad = info.filter((i) => i.w < 43.5 || i.h < 43.5).map((i) => `${i.desc} ${i.w}x${i.h}`);
  return out;
}

/** Called after each Tab: which registered control (or other element) has focus? */
export function tabProbe() {
  const el = document.activeElement;
  if (!el || el === document.body || el === document.documentElement) return { i: -2, desc: 'body' };
  const els = window.__chkEls;
  let i = els.indexOf(el);
  let extra = false;
  if (i < 0) { els.push(el); i = els.length - 1; extra = true; }
  for (const a of el.getAnimations ? el.getAnimations() : []) { try { a.finish(); } catch { /* ignore */ } }
  const style = window.__chkFocusStyle(el);
  const desc = el.localName + (el.id ? `#${el.id}` : '');
  return { i, extra, style, base: extra ? null : window.__chkBase[i], desc };
}

export function blurAndTop() {
  if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
  window.scrollTo(0, 0);
  return true;
}

export function elementCenter(sel) {
  const el = document.querySelector(sel);
  if (!el) return null;
  el.scrollIntoView({ block: 'center', inline: 'center' });
  const r = el.getBoundingClientRect();
  return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
}

export function regionState(sel) {
  const el = document.querySelector(sel);
  if (!el) return { exists: false, visible: false };
  let vis = true;
  if (typeof el.checkVisibility === 'function') vis = el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true });
  const r = el.getBoundingClientRect();
  return { exists: true, visible: vis && r.width > 0 && r.height > 0 && r.right > 1 && r.left < window.innerWidth - 1 };
}

export function layoutNow() {
  const h = document.documentElement;
  return { layout: h.dataset.layout || null, innerWidth: window.innerWidth, scrollWidth: h.scrollWidth };
}
