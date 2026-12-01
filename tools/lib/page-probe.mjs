// Functions that run inside the page (they are serialised with toString(), so
// each one must be fully self-contained and must not close over anything).

/** One measurement pass. Returns plain JSON. */
export function probe(opts) {
  const SELECTOR = 'button, a.button, input:not([type=hidden]), select, textarea, summary, [role=button], [role=slider], [role=switch], [role=tab], '
    + '[role=checkbox], [role=radio], [role=menuitem], [role=option], [role=link], [tabindex]:not([tabindex="-1"])';
  const LINK = 'a[href]';
  const PROSE_BLOCKS = ['P', 'LI', 'TD', 'DD', 'BLOCKQUOTE', 'FIGCAPTION', 'SUMMARY'];
  const NO_CLIP_CHECK = ['SVG', 'CANVAS', 'IMG', 'VIDEO', 'IFRAME', 'PICTURE', 'OBJECT', 'EMBED', 'INPUT', 'TEXTAREA', 'SELECT'];
  const NON_TEXT_INPUT = ['checkbox', 'radio', 'range', 'button', 'submit', 'reset', 'image', 'file', 'color', 'hidden'];
  const html = document.documentElement;
  const scopeEl = opts && opts.scope ? document.querySelector(opts.scope) : document.body;
  const root = scopeEl || document.body;

  const styles = new Map();
  function cs(el) {
    let v = styles.get(el);
    if (!v) { v = getComputedStyle(el); styles.set(el, v); }
    return v;
  }
  function parentOf(el) { return el.assignedSlot || el.parentElement || (el.parentNode && el.parentNode.host) || null; }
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
  // All elements under the root, descending into open shadow roots.
  const all = [];
  const textRoots = [];
  (function gather(node) {
    textRoots.push(node);
    if (node.nodeType === 1) all.push(node);
    for (const el of node.querySelectorAll('*')) {
      all.push(el);
      if (el.shadowRoot) gather(el.shadowRoot);
    }
  })(root);
  if (root.shadowRoot) gather(root.shadowRoot);

  // Rendered size relative to layout size: transforms, zoom, SVG viewBox scaling.
  function renderScale(el) {
    if (typeof SVGElement !== 'undefined' && el instanceof SVGElement) {
      const t = el.closest('text') || el;
      const ctm = typeof t.getScreenCTM === 'function' ? t.getScreenCTM() : null;
      return ctm ? Math.sqrt(Math.abs(ctm.a * ctm.d - ctm.b * ctm.c)) || 1 : 1;
    }
    const r = el.getBoundingClientRect();
    const ow = el.offsetWidth;
    const oh = el.offsetHeight;
    if (!ow || !oh || !r.width || !r.height) return 1;
    const k = Math.sqrt((r.width * r.height) / (ow * oh));
    return k > 0.98 && k < 1.02 ? 1 : k;
  }
  // A control set inline in running prose (WCAG 2.5.8 exempts it): displayed inline, nearest block ancestor is
  // a prose block, and that block has text of its own outside any control or link.
  // Only links, role=link and role-less [tabindex] terms (tooltips) qualify; anything with an interactive role,
  // and native buttons and form controls, never does.
  function exemptible(el) {
    const role = el.getAttribute('role');
    if (el.localName === 'a') return !el.matches('a.button, [role=button]') && (!role || role === 'link');
    if (role) return role === 'link';
    return el.hasAttribute('tabindex') && !['button', 'input', 'select', 'textarea', 'summary'].includes(el.localName);
  }
  function inlineProse(el) {
    if (!exemptible(el) || cs(el).display !== 'inline') return false;
    let b = parentOf(el);
    while (b && /^(inline|contents)/.test(cs(b).display)) b = parentOf(b);
    if (!b || !PROSE_BLOCKS.includes(b.tagName)) return false;
    const w = document.createTreeWalker(b, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) {
      if (/\S/.test(n.nodeValue) && !n.parentElement.closest(`${SELECTOR}, ${LINK}`)) return true;
    }
    return false;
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
    dataLang: html.dataset.lang || null,
    htmlLang: html.getAttribute('lang'),
    regions: {
      content: region('#site-content'),
      sidebar: region('#site-sidebar'),
      menu: region('#menu-button'),
      outline: region('#page-outline'),
    },
    declaredIcon: !!document.querySelector('link[rel~="icon"]'),
    hasCheck: !!(window.__check && typeof window.__check.run === 'function'),
    texFallback: document.querySelectorAll('.tex-fallback').length,
  };

  // Overlap of every pair of visible regions. An open detail panel overlays by design (a bottom sheet on
  // phones), so it is only compared with the sidebar, and only in the desktop layout.
  const overlaps = [];
  if (!opts || !opts.scope) {
    const named = [['#site-sidebar', 'sidebar'], ['#site-content', 'content'], ['#page-outline', 'outline'], ['[data-detail-panel]', 'detail panel']]
      .map(([sel, name]) => ({ name, el: document.querySelector(sel) }))
      .filter((x) => x.el && rendered(x.el) && onScreenX(x.el));
    for (let i = 0; i < named.length; i++) {
      for (let j = i + 1; j < named.length; j++) {
        const A = named[i];
        const B = named[j];
        const panel = A.name === 'detail panel' ? A : B.name === 'detail panel' ? B : null;
        if (panel) {
          const other = panel === A ? B : A;
          if (other.name !== 'sidebar' || window.innerWidth < 1100) continue;
        }
        const a = A.el.getBoundingClientRect();
        const b = B.el.getBoundingClientRect();
        const ow = Math.min(a.right, b.right) - Math.max(a.left, b.left);
        const oh = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        if (ow > 1 && oh > 1) overlaps.push(`${A.name} overlaps ${B.name} by ${Math.round(ow)}x${Math.round(oh)}`);
      }
    }
  }
  out.overlaps = overlaps;

  // Text smaller than 12 px, by rendered size: computed font-size times the scale from transforms, zoom
  // and SVG viewBox. Covers text nodes (also inside open shadow roots and SVG foreignObject), ::before and
  // ::after content, and the value text of inputs, textareas and selects.
  const small = [];
  let textElements = 0;
  const note = (el, label, size, text) => {
    textElements++;
    if (size < 11.99) small.push({ el: label, size: Math.round(size * 100) / 100, text });
  };
  const seen = new Set();
  for (const tr of textRoots) {
    const walker = document.createTreeWalker(tr, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      if (!/\S/.test(n.nodeValue)) continue;
      const el = n.parentElement || (n.parentNode && n.parentNode.host);
      if (!el || seen.has(el)) continue;
      seen.add(el);
      if (el.closest('script, style, noscript, template, head, title')) continue;
      const st = cs(el);
      if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) continue;
      const isSvg = typeof SVGElement !== 'undefined' && el instanceof SVGElement;
      if (isSvg) {
        const r = (el.closest('text') || el).getBoundingClientRect();
        if (r.width <= 0 || r.height <= 0) continue;
      } else {
        if (!rendered(el)) continue;
        const r = el.getBoundingClientRect();
        if (r.width <= 1 || r.height <= 1) continue;
      }
      note(el, describe(el) + (isSvg ? ' (svg)' : ''), parseFloat(st.fontSize) * renderScale(el), n.nodeValue.replace(/\s+/g, ' ').trim().slice(0, 30));
    }
  }
  for (const el of all) {
    if (typeof SVGElement !== 'undefined' && el instanceof SVGElement) continue;
    if (!rendered(el)) continue;
    for (const which of ['::before', '::after']) {
      const ps = getComputedStyle(el, which);
      const c = ps.content;
      if (!c || c === 'none' || c === 'normal' || c === '""' || c === "''" || c.startsWith('url(') || c.startsWith('image-set(')) continue;
      if (ps.display === 'none' || ps.visibility === 'hidden') continue;
      note(el, `${describe(el)}${which}`, parseFloat(ps.fontSize) * renderScale(el), c.replace(/^["']|["']$/g, '').slice(0, 30));
    }
  }
  const inputBad = [];
  for (const el of all) {
    const tag = el.localName;
    if (tag !== 'input' && tag !== 'textarea' && tag !== 'select') continue;
    if (tag === 'input' && NON_TEXT_INPUT.includes((el.type || 'text').toLowerCase())) continue;
    if (!rendered(el)) continue;
    const fs = parseFloat(cs(el).fontSize);
    note(el, describe(el), fs * renderScale(el), String(el.value || el.placeholder || '').slice(0, 30));
    if (fs < 15.99) inputBad.push(`${describe(el)} ${Math.round(fs * 100) / 100}px`);
  }
  out.textElements = textElements;
  out.smallText = small;
  out.inputBad = inputBad;

  // Content cut off by a clipping container (overflow hidden or clip) that is not a scroller.
  const clippers = new Map();
  function clipperFor(el) {
    const pos = cs(el).position;
    if (pos === 'fixed') return null;
    let a = pos === 'absolute' ? el.offsetParent : parentOf(el);
    while (a && a !== document.body && a !== document.documentElement) {
      const o = cs(a).overflowX;
      if (o === 'auto' || o === 'scroll') return null;
      if (o === 'hidden' || o === 'clip') return a;
      a = parentOf(a);
    }
    return null;
  }
  function clipBox(c) {
    const r = c.getBoundingClientRect();
    const left = r.left + c.clientLeft;
    return { left, right: left + c.clientWidth, w: c.clientWidth, h: c.clientHeight };
  }
  for (const el of all) {
    if (el === document.body || el === document.documentElement) continue;
    if (typeof SVGElement !== 'undefined' && el instanceof SVGElement) continue;
    // 1. A visible element whose right edge passes the box of its nearest clipping ancestor.
    const c = clipperFor(el);
    if (c && !clippers.has(c) && rendered(el)) {
      const box = clipBox(c);
      if (box.w > 2 && box.h > 2 && el.getBoundingClientRect().right > box.right + 1) {
        clippers.set(c, `${describe(c)} cuts off ${describe(el)} (${Math.round(el.getBoundingClientRect().right - box.right)} px past its right edge)`);
      }
    }
    // 2. A clipping container whose content is wider than its box.
    const st = cs(el);
    if ((st.overflowX === 'hidden' || st.overflowX === 'clip') && !NO_CLIP_CHECK.includes(el.tagName) && !clippers.has(el)) {
      if (st.textOverflow !== 'clip' && st.textOverflow !== '') continue; // deliberate ellipsis
      if (el.scrollWidth > el.clientWidth + 1 && el.clientWidth > 2 && el.clientHeight > 2 && rendered(el)) {
        clippers.set(el, `${describe(el)} clips its content (scrollWidth ${el.scrollWidth} > clientWidth ${el.clientWidth})`);
      }
    }
  }
  out.clipped = [...clippers.values()];

  // Interactive controls.
  const els = [];
  const info = [];
  for (const el of all) {
    if (!el.matches(SELECTOR) && !el.matches(LINK)) continue;
    if (!rendered(el)) continue;
    if (el.closest('[inert]')) continue;
    const r = el.getBoundingClientRect();
    const plainLink = el.localName === 'a' && !el.matches('a.button, [role=button]');
    const radio = el.localName === 'input' && el.type === 'radio' && el.name;
    const role = el.getAttribute('role');
    els.push(el);
    info.push({
      desc: describe(el),
      w: Math.round(r.width * 10) / 10,
      h: Math.round(r.height * 10) / 10,
      // An explicit tabindex below 0 is a deliberate choice (roving tabindex); a missing one on a role=button is a bug.
      tabbable: !el.disabled && !(el.hasAttribute('tabindex') && el.tabIndex < 0) && role !== 'menuitem' && role !== 'option',
      group: radio ? `radio:${el.form ? 'f' : ''}:${el.name}` : null,
      onScreenX: onScreenX(el),
      plainLink,
      proseLink: inlineProse(el),
    });
  }
  // Widgets must be mounted: some element content and a real height (hidden tab panels and closed details are skipped).
  const widgets = [...document.querySelectorAll('.widget[data-widget]')].filter((w) => !w.closest('[hidden], details:not([open])'));
  out.widgets = {
    total: widgets.length,
    bad: widgets.map((w) => {
      const r = w.getBoundingClientRect();
      const why = [];
      if (w.children.length === 0 && !w.matches('canvas, svg')) why.push('no rendered content');
      if (r.height <= 0) why.push('zero height');
      return why.length ? `${w.dataset.widget}: ${why.join(', ')}` : null;
    }).filter(Boolean),
  };
  window.__chkEls = els;
  const TRANSPARENT = /transparent|rgba?\(\s*\d+,\s*\d+,\s*\d+,\s*0(\.0+)?\s*\)/;
  function focusStyle(el) {
    const st = getComputedStyle(el);
    // A transparent outline or shadow is not a visible indicator.
    const outline = st.outlineStyle === 'none' || parseFloat(st.outlineWidth) === 0 || TRANSPARENT.test(st.outlineColor)
      ? 'none'
      : [st.outlineStyle, st.outlineWidth, st.outlineColor, st.outlineOffset].join(' ');
    const colours = st.boxShadow.match(/rgba?\([^)]*\)/g) || [];
    const shadow = st.boxShadow === 'none' || (colours.length > 0 && colours.every((c) => TRANSPARENT.test(c))) ? 'none' : st.boxShadow;
    return `${outline}|${shadow}`;
  }
  window.__chkFocusStyle = focusStyle;
  window.__chkBase = els.map(focusStyle);
  out.interactive = info;
  out.touchBad = info.filter((i) => !i.proseLink && (i.w < 43.5 || i.h < 43.5)).map((i) => `${i.desc} ${i.w}x${i.h}`);
  return out;
}

/** Called after each Tab: which registered control (or other element) has focus? */
export function tabProbe() {
  let el = document.activeElement;
  while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
  if (!el || el === document.body || el === document.documentElement) return { i: -2, desc: 'body' };
  const els = window.__chkEls;
  let i = els.indexOf(el);
  let extra = false;
  if (i < 0) {
    // A live widget may have replaced a control since the measurement: match it to the detached one by signature.
    const sig = (e) => `${e.localName}|${e.id}|${e.getAttribute('aria-label') || ''}|${(e.textContent || '').trim().slice(0, 24)}`;
    const s0 = sig(el);
    const j = els.findIndex((e) => !e.isConnected && sig(e) === s0);
    if (j >= 0) { els[j] = el; i = j; }
  }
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

/** Open every <details> so that closed content can be measured too. Returns how many were closed. */
export function openAllDetails() {
  window.__chkOpened = [];
  for (const d of document.querySelectorAll('details')) { if (!d.open) { d.open = true; window.__chkOpened.push(d); } }
  return window.__chkOpened.length;
}

/** Close again the <details> that openAllDetails opened. */
export function restoreDetails() {
  for (const d of window.__chkOpened || []) d.open = false;
  window.__chkOpened = [];
  return true;
}

/** Is window.__check.run available? */
export function hasCheck() {
  return !!(window.__check && typeof window.__check.run === 'function');
}

// ---------------------------------------------------------------------------
// Live language switch (the "lang-switch" row of tools/check-pages.mjs)

/**
 * Node side (not serialised): the English strings that should have changed after a switch from `from` to `to`.
 * `tables` is { file: { key: { en, ro } } }. A string qualifies when its text differs between the two languages
 * (a missing translation falls back to English, so it never differs) and neither side has a {placeholder}
 * (those are filled at run time and never appear verbatim). A string that is also the legitimate text of some
 * other entry in the target language (same words, other key; or an untranslated entry shown in English) is
 * dropped, because seeing it after the switch is not proof of a stale widget.
 */
export function staleStrings(tables, from, to) {
  const norm = (s) => String(s).replace(/\s+/g, ' ').trim();
  const eff = (entry, lang) => (typeof entry?.[lang] === 'string' ? entry[lang] : typeof entry?.en === 'string' ? entry.en : null);
  const entries = [];
  for (const table of Object.values(tables || {})) {
    if (!table || typeof table !== 'object') continue;
    for (const entry of Object.values(table)) if (entry && typeof entry === 'object') entries.push(entry);
  }
  const legit = new Set();
  for (const e of entries) { const v = eff(e, to); if (v !== null) legit.add(norm(v)); }
  const stale = new Set();
  for (const e of entries) {
    const a = eff(e, from);
    const b = eff(e, to);
    if (a === null || b === null || /\{\w+\}/.test(a) || /\{\w+\}/.test(b)) continue;
    const na = norm(a);
    if (!na || na === norm(b) || legit.has(na)) continue;
    stale.add(na);
  }
  return [...stale].sort();
}

/** In the page: import every i18n table (URLs relative to the folder of the shell's own i18n tables). */
export async function loadTables(files) {
  const page = [...document.querySelectorAll('script[src]')].map((s) => s.src).find((u) => /\/assets\/js\/ui\/page\.js(\?|$)/.test(u));
  const base = new URL(page ? '../i18n/' : 'assets/js/i18n/', page || document.baseURI);
  const tables = {};
  const errors = [];
  for (const f of files) {
    try {
      const mod = await import(new URL(f, base).href);
      tables[f] = JSON.parse(JSON.stringify(mod.default || {}));
    } catch (e) { errors.push(`${f}: ${e && e.message ? e.message : e}`); }
  }
  return { tables, errors };
}

/** In the page: for each data-i18n key that has a lang="ro" element, is the element of language `lang` the visible one? */
export function proseProbe(lang) {
  const groups = new Map();
  for (const el of document.querySelectorAll('[data-i18n]')) {
    const k = el.dataset.i18n;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(el);
  }
  const shown = (el) => !el.hidden && getComputedStyle(el).display !== 'none';
  const langOf = (el) => (el.getAttribute('lang') || 'en').toLowerCase();
  const bad = [];
  let keys = 0;
  for (const [k, els] of groups) {
    if (!els.some((el) => langOf(el) === 'ro')) continue;
    keys++;
    const want = els.find((el) => langOf(el) === lang);
    const shownNow = els.filter(shown).map(langOf);
    if (!want || !shown(want)) bad.push(`${k}: the ${lang} block is not shown`);
    else if (els.some((el) => el !== want && shown(el))) bad.push(`${k}: other-language block still shown (${shownNow.join(',')})`);
  }
  return { keys, bad };
}

/**
 * In the page: visible text nodes and aria-label / title / placeholder attributes that equal one of `strings`
 * (trimmed, whitespace collapsed, exact). Returns the first 50 as { kind, text, path }.
 */
export function staleScan(strings) {
  const set = new Set(strings);
  const norm = (s) => String(s).replace(/\s+/g, ' ').trim();
  const roots = [];
  (function gather(node) {
    roots.push(node);
    for (const el of node.querySelectorAll('*')) if (el.shadowRoot) gather(el.shadowRoot);
  })(document);
  const shown = (el) => {
    const host = el.closest('option, optgroup') ? el.closest('select') || el : el;
    if (!host.isConnected) return false;
    if (typeof host.checkVisibility === 'function' && !host.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return false;
    const r = host.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const path = (el) => {
    const parts = [];
    for (let e = el; e && e.nodeType === 1 && parts.length < 5; e = e.parentElement || (e.getRootNode().host || null)) {
      let s = e.localName;
      if (e.id) s += `#${e.id}`;
      else if (typeof e.className === 'string' && e.className.trim()) s += `.${e.className.trim().split(/\s+/)[0]}`;
      parts.unshift(s);
    }
    return parts.join(' > ');
  };
  // The text of visible prose blocks is legitimate whatever its language (a missing Romanian block shows the
  // English one), and so is text that mirrors it, such as an outline entry copying a heading.
  const prose = new Set();
  for (const r of roots) {
    for (const el of r.querySelectorAll('[data-i18n]')) if (shown(el)) prose.add(norm(el.textContent));
  }
  const hits = [];
  let total = 0;
  // Only text nodes may mirror visible prose (an outline entry copying an untranslated heading); a stale aria-label,
  // title or placeholder is never excused by prose that happens to read the same.
  const hit = (kind, text, el) => { if (kind === 'text' && prose.has(text)) return; total++; if (hits.length < 50) hits.push({ kind, text, path: path(el) }); };
  for (const r of roots) {
    const walker = document.createTreeWalker(r, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const v = norm(n.nodeValue);
      if (!v || !set.has(v)) continue;
      const el = n.parentElement || (n.parentNode && n.parentNode.host);
      // Prose blocks ([data-i18n]) are judged by proseProbe; their English text is a legitimate fallback.
      if (!el || el.closest('script, style, noscript, template, head, title, [data-i18n]') || !shown(el)) continue;
      hit('text', v, el);
    }
    for (const el of r.querySelectorAll('[aria-label], [title], [placeholder]')) {
      for (const a of ['aria-label', 'title', 'placeholder']) {
        const v = el.hasAttribute(a) ? norm(el.getAttribute(a)) : '';
        if (v && set.has(v) && shown(el)) hit(a, v, el);
      }
    }
  }
  return { total, hits };
}

/** In the page: the text of every span[data-value] (computed prose values), keyed "key#n" by position among equal keys. */
export function valueProbe() {
  const seen = {};
  const out = {};
  for (const el of document.querySelectorAll('span[data-value]')) {
    if (el.closest('[hidden]')) continue;
    const k = el.dataset.value;
    seen[k] = (seen[k] || 0) + 1;
    out[`${k}#${seen[k]}`] = el.textContent.replace(/\s+/g, ' ').trim();
  }
  return out;
}

/**
 * Node side: compare computed values after a live switch with a fresh load. `skip` holds keys that were not
 * stable between two fresh loads. Returns { compared, skipped, bad: ['key: "live" vs "fresh"'] }.
 */
export function compareValues(live, fresh, skip = new Set()) {
  const bad = [];
  let compared = 0;
  let skipped = 0;
  for (const k of new Set([...Object.keys(live), ...Object.keys(fresh)])) {
    if (skip.has(k)) { skipped++; continue; }
    compared++;
    if (live[k] !== fresh[k]) bad.push(`${k}: ${JSON.stringify(live[k] ?? null)} after the switch vs ${JSON.stringify(fresh[k] ?? null)} on a fresh load`);
  }
  return { compared, skipped, bad };
}
