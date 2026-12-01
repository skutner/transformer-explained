// Page shell. Every page loads this module; it builds the top bar, #menu-button, #site-sidebar, #page-outline and the
// previous/next links, renders .tex elements to MathML, applies the language, and marks the page visited.
// See DEVELOPMENT.md section 3 and 4.

import { HOME, PARTS, CHAPTERS, PLAYGROUNDS, READING_ORDER, findPage } from './chapters.js';
import { getLang, setLang, t, onLangChange, applyLanguage, applyLangToLinks } from './i18n.js';
import { h, layoutName, trapFocus } from './util.js';
import { icon } from './icons.js';
import { segmented } from './controls.js';
import { registerShortcut, openShortcuts } from './shortcuts.js';
import { mountWhereStrips } from './where-strip.js';
import shell from '../i18n/shell.js';

const doc = document.documentElement;
const ROOT = doc.dataset.root || './';
const PAGE_ID = doc.dataset.page || '';
const VISITED_KEY = 'te:visited';

const state = { menuOpen: false, releaseTrap: null, headings: [], query: '' };
let els = {};

// ---------------------------------------------------------------- visited pages

function readVisited() {
  try { return new Set(JSON.parse(localStorage.getItem(VISITED_KEY) || '[]')); } catch { return new Set(); }
}
function markVisited(id) {
  if (!id || !findPage(id) || !READING_ORDER.some((p) => p.id === id)) return;
  const v = readVisited();
  if (v.has(id)) return;
  v.add(id);
  try { localStorage.setItem(VISITED_KEY, JSON.stringify([...v])); } catch { /* storage may be blocked */ }
}

// ---------------------------------------------------------------- layout flag

function updateLayout() {
  const name = layoutName();
  if (doc.dataset.layout !== name) {
    doc.dataset.layout = name;
    window.dispatchEvent(new CustomEvent('te:layout', { detail: name }));
  }
  if (name === 'desktop' && state.menuOpen) closeMenu(false);
  if (name === 'desktop') showTopBar();
}

// ---------------------------------------------------------------- chrome

const norm = (s) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
const href = (p) => ROOT + p.file;

function pageTitle(p) { return p.title[getLang()] || p.title.en; }

function buildChrome() {
  const main = document.getElementById('site-content');
  if (!main.hasAttribute('tabindex')) main.setAttribute('tabindex', '-1');

  els.skip = h('a', { class: 'skip-link', href: '#site-content' });
  els.menuBtn = h('button', { type: 'button', id: 'menu-button', class: 'btn btn-icon btn-ghost', 'aria-controls': 'site-sidebar', 'aria-expanded': 'false' }, icon('menu', { size: 22 }));
  els.topTitle = h('a', { class: 'top-bar-title' });
  els.topBar = h('header', { class: 'top-bar' }, els.menuBtn, els.topTitle);
  els.backdrop = h('div', { id: 'sidebar-backdrop' });
  els.sidebar = h('nav', { id: 'site-sidebar' });
  els.outline = h('aside', { id: 'page-outline' });

  document.body.prepend(els.skip, els.topBar, els.backdrop, els.sidebar);
  main.after(els.outline);

  els.menuBtn.addEventListener('click', () => (state.menuOpen ? closeMenu() : openMenu()));
  els.backdrop.addEventListener('click', () => closeMenu());
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.menuOpen && !e.defaultPrevented) { e.preventDefault(); closeMenu(); }
  });
}

function renderChromeText() {
  els.skip.textContent = t(shell, 'shell-skip');
  els.menuBtn.setAttribute('aria-label', t(shell, state.menuOpen ? 'shell-menu-close' : 'shell-menu-open'));
  els.sidebar.setAttribute('aria-label', t(shell, 'shell-nav-label'));
  els.outline.setAttribute('aria-label', t(shell, 'shell-outline'));
  const page = READING_ORDER.find((p) => p.id === PAGE_ID);
  const h1 = document.querySelector('#site-content h1:not([hidden])');
  els.topTitle.href = ROOT + HOME.file;
  els.topTitle.replaceChildren();
  if (page && page.num) els.topTitle.append(h('small', { text: String(page.num) }));
  els.topTitle.append(page ? pageTitle(page) : (h1?.textContent || document.title));
  applyLangToLinks(els.topBar);
}

// ---------------------------------------------------------------- sidebar

function renderSidebar() {
  const visited = readVisited();
  els.currentLi = null;
  const searchInput = els.search; // keep what the user typed across a re-render
  const prevQuery = searchInput ? searchInput.value : '';

  const itemFor = (p, { num } = {}) => {
    const current = p.id === PAGE_ID;
    const isVisited = visited.has(p.id);
    const inner = [
      h('span', { class: 'sb-num', 'aria-hidden': 'true', text: num != null ? String(num) : '' }),
      h('span', { class: 'sb-title', text: pageTitle(p) }),
    ];
    let node;
    if (p.status === 'ready' || p.id === HOME.id) {
      if (isVisited) inner.push(h('span', { class: 'sb-check', 'aria-hidden': 'true' }, icon('check', { size: 16 })), h('span', { class: 'visually-hidden', text: ` (${t(shell, 'shell-visited')})` }));
      node = h('a', { class: ['sb-item', current && 'is-current'], href: href(p), 'aria-current': current ? 'page' : null }, inner);
    } else {
      inner.push(h('span', { class: 'sb-soon', text: t(shell, 'shell-soon') }));
      node = h('span', { class: 'sb-item is-planned', 'aria-disabled': 'true' }, inner);
    }
    const li = h('li', { class: 'sb-li' }, node);
    li.dataset.search = norm(`${num ?? ''} ${p.title.en} ${p.title.ro || ''}`);
    if (current) els.currentLi = li;
    return li;
  };

  const homeList = h('ul', { class: 'sb-list sb-home' }, itemFor(HOME));
  const parts = PARTS.map((part) => h('section', { class: 'sb-part' },
    h('h2', { class: 'sb-part-title' }, h('span', { class: 'sb-part-n', text: t(shell, 'shell-part', { numeral: part.numeral }) }), ' ', part.title[getLang()] || part.title.en),
    h('ol', { class: 'sb-list' }, CHAPTERS.filter((c) => c.part === part.n).map((c) => itemFor(c, { num: c.num })))));
  const play = h('section', { class: 'sb-part' },
    h('h2', { class: 'sb-part-title', text: t(shell, 'shell-playground') }),
    h('ul', { class: 'sb-list' }, PLAYGROUNDS.map((p) => itemFor(p))));

  const visitedChapters = CHAPTERS.filter((c) => visited.has(c.id)).length;
  const progress = h('div', { class: 'sb-progress' },
    h('div', { class: 'sb-progress-text', text: t(shell, 'shell-progress', { n: visitedChapters, total: CHAPTERS.length }) }),
    h('div', { class: 'sb-bar', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': String(CHAPTERS.length), 'aria-valuenow': String(visitedChapters), 'aria-label': t(shell, 'shell-progress', { n: visitedChapters, total: CHAPTERS.length }) },
      h('span', { class: 'sb-bar-fill', style: { width: `${(visitedChapters / CHAPTERS.length) * 100}%` } })));

  els.search = h('input', {
    type: 'search', class: 'sb-search', id: 'chapter-search', autocomplete: 'off', autocapitalize: 'none', spellcheck: 'false', enterkeyhint: 'go',
    placeholder: t(shell, 'shell-search-placeholder'), 'aria-label': t(shell, 'shell-search-label'), value: prevQuery,
  });
  els.empty = h('p', { class: 'sb-empty', hidden: true, text: t(shell, 'shell-search-empty'), role: 'status' });
  els.search.addEventListener('input', filterChapters);
  els.search.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      const first = els.sidebar.querySelector('.sb-li:not([hidden]) a.sb-item');
      if (first) { e.preventDefault(); location.href = first.href; }
    } else if (e.key === 'Escape') {
      if (els.search.value) { e.preventDefault(); e.stopPropagation(); els.search.value = ''; filterChapters(); }
    }
  });

  els.closeBtn = h('button', { type: 'button', class: 'btn btn-icon btn-ghost sb-close', 'aria-label': t(shell, 'shell-menu-close') }, icon('close', { size: 22 }));
  els.closeBtn.addEventListener('click', () => closeMenu());

  const lang = segmented({
    label: t(shell, 'shell-language'),
    options: [{ value: 'en', label: t(shell, 'shell-lang-en') }, { value: 'ro', label: t(shell, 'shell-lang-ro') }],
    value: getLang(),
    onChange: (v) => setLang(v),
  });
  lang.el.classList.add('sb-lang');
  const kbd = h('button', { type: 'button', class: 'btn btn-small btn-ghost sb-kbd', 'aria-label': t(shell, 'shell-shortcuts') }, h('span', { 'aria-hidden': 'true', text: t(shell, 'shell-shortcuts') }), h('kbd', { 'aria-hidden': 'true', text: '?' }));
  kbd.addEventListener('click', () => { closeMenu(false); openShortcuts(); });

  els.sidebar.replaceChildren(
    h('div', { class: 'sb-head' }, h('a', { class: 'sb-brand', href: ROOT + HOME.file, text: t(shell, 'shell-site-name') }), els.closeBtn),
    h('div', { class: 'sb-scroll' }, h('div', { class: 'sb-tools' }, els.search, progress), els.empty, homeList, ...parts, play),
    h('div', { class: 'sb-foot' }, lang.el, kbd));
  applyLangToLinks(els.sidebar);
  renderSidebarSections();
  filterChapters();
}

function filterChapters() {
  const q = norm(els.search.value.trim());
  state.query = q;
  let any = false;
  for (const li of els.sidebar.querySelectorAll('.sb-li')) {
    const show = !q || li.dataset.search.includes(q);
    li.hidden = !show;
    if (show) any = true;
  }
  for (const part of els.sidebar.querySelectorAll('.sb-part')) {
    part.hidden = !part.querySelector('.sb-li:not([hidden])');
  }
  els.sidebar.querySelector('.sb-home').hidden = !els.sidebar.querySelector('.sb-home .sb-li:not([hidden])');
  els.empty.hidden = any;
}

/** Sections of the current chapter, nested under its entry (only shown when the right-hand outline is not). */
function renderSidebarSections() {
  els.sidebar.querySelectorAll('.sb-sections').forEach((n) => n.remove());
  const li = els.currentLi;
  if (!li || !state.headings.length) return;
  const list = h('ol', { class: 'sb-sections', 'aria-label': t(shell, 'shell-sections') },
    state.headings.filter((x) => x.level === 2).map((x) => h('li', {}, h('a', { href: '#' + x.id, 'data-target': x.id, text: x.text }))));
  li.append(list);
  list.addEventListener('click', () => { if (layoutName() !== 'desktop') closeMenu(false); });
}

function openMenu() {
  if (state.menuOpen || layoutName() === 'desktop') return;
  state.menuOpen = true;
  els.sidebar.classList.add('is-open');
  els.backdrop.classList.add('is-open');
  els.menuBtn.setAttribute('aria-expanded', 'true');
  els.menuBtn.setAttribute('aria-label', t(shell, 'shell-menu-close'));
  doc.classList.add('has-overlay');
  const main = document.getElementById('site-content');
  main.inert = true; els.outline.inert = true;
  showTopBar();
  state.releaseTrap = trapFocus(els.sidebar);
  requestAnimationFrame(() => {
    els.closeBtn.focus({ preventScroll: true });
    els.currentLi?.scrollIntoView({ block: 'center' });
  });
}

/** Scrolls the sidebar's own list (never the page) so the current chapter's entry is fully inside it, clear of the footer. */
function revealCurrentEntry() {
  const sc = els.sidebar.querySelector('.sb-scroll');
  const item = els.currentLi?.querySelector('.sb-item');
  if (!sc || !item) return;
  const s = sc.getBoundingClientRect(), r = item.getBoundingClientRect();
  if (!s.height) return;
  const pad = 12;
  if (r.bottom > s.bottom - pad) sc.scrollTop += r.bottom - s.bottom + pad;
  else if (r.top < s.top + pad) sc.scrollTop -= s.top + pad - r.top;
}

function closeMenu(returnFocus = true) {
  if (!state.menuOpen) return;
  state.menuOpen = false;
  els.sidebar.classList.remove('is-open');
  els.backdrop.classList.remove('is-open');
  els.menuBtn.setAttribute('aria-expanded', 'false');
  els.menuBtn.setAttribute('aria-label', t(shell, 'shell-menu-open'));
  doc.classList.remove('has-overlay');
  const main = document.getElementById('site-content');
  main.inert = false; els.outline.inert = false;
  state.releaseTrap?.(); state.releaseTrap = null;
  if (returnFocus && layoutName() !== 'desktop') els.menuBtn.focus({ preventScroll: true });
}

// ---------------------------------------------------------------- top bar hides on scroll down, returns on scroll up

let lastY = window.scrollY;
function showTopBar() { els.topBar?.classList.remove('is-hidden'); }
function hideTopBar() { els.topBar?.classList.add('is-hidden'); }
function onScrollBar() {
  if (layoutName() === 'desktop' || state.menuOpen) return;
  const y = Math.max(0, window.scrollY);
  const max = document.documentElement.scrollHeight - window.innerHeight;
  if (y > max) return; // rubber-band overscroll on iOS
  const dy = y - lastY;
  if (y < 48) showTopBar();
  else if (dy > 8) hideTopBar();
  else if (dy < -8) showTopBar();
  if (Math.abs(dy) > 8) lastY = y;
}

// ---------------------------------------------------------------- outline

const slug = (s) => norm(s).replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'section';

function collectHeadings() {
  const main = document.getElementById('site-content');
  const used = new Set([...document.querySelectorAll('[id]')].map((n) => n.id));
  const all = [...main.querySelectorAll('h2, h3')].filter((n) => !n.closest('.math-details, .widget, dialog'));
  for (const hd of all) {
    if (hd.id) continue;
    const lang = (hd.closest('[lang]')?.getAttribute('lang') || 'en');
    let base = hd.dataset.i18n || hd.closest('[data-i18n]')?.dataset.i18n || slug(hd.textContent);
    if (lang !== 'en' && !base.endsWith('-' + lang)) base += '-' + lang;
    let id = base, i = 2;
    while (used.has(id)) id = `${base}-${i++}`;
    used.add(id);
    hd.id = id;
    hd.dataset.genId = ''; // generated here: each language keeps its own (i18n.js moves only authored ids)
  }
  state.headings = all.filter((n) => !n.closest('[hidden]')).map((n) => ({ id: n.id, level: n.tagName === 'H2' ? 2 : 3, text: n.textContent.trim(), el: n }));
}

function renderOutline() {
  collectHeadings();
  els.outline.replaceChildren();
  if (state.headings.length >= 2) {
    els.outline.append(h('nav', { 'aria-label': t(shell, 'shell-outline') },
      h('h2', { class: 'ol-title', text: t(shell, 'shell-outline') }),
      h('ol', { class: 'ol-list' }, state.headings.map((x) => h('li', { class: `ol-item ol-l${x.level}` }, h('a', { href: '#' + x.id, 'data-target': x.id, text: x.text }))))));
  }
  renderSidebarSections();
  applyLangToLinks(els.outline);
  updateCurrentSection();
}

let currentSection = null;
function updateCurrentSection() {
  if (!state.headings.length) return;
  const line = Math.min(160, window.innerHeight * 0.25) + (layoutName() === 'desktop' ? 0 : els.topBar.offsetHeight * (els.topBar.classList.contains('is-hidden') ? 0 : 1));
  let cur = null;
  for (const x of state.headings) {
    if (x.el.getBoundingClientRect().top <= line) cur = x; else break;
  }
  const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
  if (atBottom) cur = state.headings[state.headings.length - 1];
  const id = cur?.id ?? null;
  if (id === currentSection) return;
  currentSection = id;
  for (const a of document.querySelectorAll('#page-outline a[data-target], .sb-sections a[data-target]')) {
    const on = a.dataset.target === id;
    a.classList.toggle('is-current', on);
    if (on) a.setAttribute('aria-current', 'location'); else a.removeAttribute('aria-current');
  }
}

// ---------------------------------------------------------------- previous / next

function renderPager() {
  document.querySelectorAll('.pager').forEach((n) => n.remove());
  const i = READING_ORDER.findIndex((p) => p.id === PAGE_ID);
  if (i < 0) return;
  const host = document.querySelector('#site-content article.chapter') || document.getElementById('site-content');
  const card = (p, dir) => {
    const label = t(shell, dir === 'prev' ? 'shell-prev' : 'shell-next');
    const title = (p.num ? `${p.num}. ` : '') + pageTitle(p);
    const body = [h('span', { class: 'pager-dir' }, dir === 'prev' ? icon('arrowLeft', { size: 16 }) : null, label, dir === 'next' ? icon('arrowRight', { size: 16 }) : null), h('span', { class: 'pager-title', text: title })];
    if (p.status === 'ready' || p.id === HOME.id) return h('a', { class: `pager-link pager-${dir}`, href: href(p), rel: dir }, body);
    return h('div', { class: `pager-link pager-${dir} is-planned`, 'aria-disabled': 'true' }, ...body, h('span', { class: 'pager-soon', text: t(shell, 'shell-soon') }));
  };
  const prev = READING_ORDER[i - 1], next = READING_ORDER[i + 1];
  const nav = h('nav', { class: 'pager', 'aria-label': t(shell, 'shell-pager') }, prev ? card(prev, 'prev') : h('span'), next ? card(next, 'next') : h('span'));
  host.append(nav);
  applyLangToLinks(nav);
}

// ---------------------------------------------------------------- math

let texModule;
/** Renders every .tex element under root (default: the document) to MathML. Widgets that add .tex later can import and call this. */
export async function renderTex(root = document) {
  const nodes = [...root.querySelectorAll('.tex:not([data-tex-done])')];
  if (!nodes.length) return;
  if (texModule === undefined) {
    try { texModule = await import('./tex2mathml.js'); } catch (err) {
      texModule = null;
      console.error('Could not load the equation renderer; equations are shown as TeX source.', err);
    }
  }
  for (const node of nodes) {
    const src = node.dataset.tex ?? node.textContent.trim();
    node.dataset.tex = src;
    node.dataset.texDone = '1';
    if (node.classList.contains('display')) node.classList.add('scroll-x'); // a long equation scrolls inside its own box
    try {
      if (!texModule) throw new Error('tex2mathml.js is not available');
      node.innerHTML = texModule.texToMathML(src, { display: node.classList.contains('display') });
    } catch (err) {
      if (texModule) console.error('Could not render an equation:', src, err);
      node.classList.add('tex-fallback');
      node.replaceChildren(h('code', { text: src }));
    }
  }
  enhanceScrollX();
}

// ---------------------------------------------------------------- scroll-x boxes: hint and keyboard access

const sxSeen = new WeakSet();
function enhanceScrollX(root = document) {
  for (const box of root.querySelectorAll('.scroll-x')) {
    if (sxSeen.has(box)) continue;
    sxSeen.add(box);
    const hint = h('div', { class: 'scroll-hint', 'aria-hidden': 'true', hidden: true }, icon('arrowLeft', { size: 14 }), h('span', { text: t(shell, 'shell-scroll-hint') }), icon('arrowRight', { size: 14 }));
    box.after(hint);
    const check = () => {
      const over = box.scrollWidth > box.clientWidth + 2;
      box.classList.toggle('is-overflowing', over);
      hint.hidden = !over || box.classList.contains('has-scrolled');
      if (over && !box.dataset.sxFocus) {
        // Focusable only while it overflows, so keyboards can scroll it.
        box.dataset.sxFocus = '1';
        // Remember what this code added, and touch only that later: a widget's own tabindex, role and aria-label stay as they are.
        if (!box.hasAttribute('tabindex')) { box.tabIndex = 0; box.dataset.sxTab = '1'; }
        if (!box.hasAttribute('role')) { box.setAttribute('role', 'region'); box.dataset.sxRole = '1'; }
        if (box.dataset.sxRole && !box.hasAttribute('aria-label') && !box.hasAttribute('aria-labelledby')) { box.setAttribute('aria-label', t(shell, 'shell-scroll-hint')); box.dataset.sxLabel = '1'; }
      } else if (!over && box.dataset.sxFocus) {
        delete box.dataset.sxFocus;
        if (box.dataset.sxTab) { box.removeAttribute('tabindex'); delete box.dataset.sxTab; }
        if (box.dataset.sxRole) { box.removeAttribute('role'); delete box.dataset.sxRole; }
        if (box.dataset.sxLabel) { box.removeAttribute('aria-label'); delete box.dataset.sxLabel; }
      }
    };
    box.addEventListener('scroll', () => { if (box.scrollLeft > 4 && !box.dataset.sxIgnore) box.classList.add('has-scrolled'); check(); }, { passive: true });
    // check() changes the box's size (the touch-sized min-height, the hint), so it runs in the next frame, not inside the observer callback.
    let frame = 0;
    const ro = new ResizeObserver(() => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; check(); }); });
    ro.observe(box);
    for (const c of box.children) ro.observe(c);
    box.addEventListener('pointerenter', check);
    requestAnimationFrame(check);
  }
}

// ---------------------------------------------------------------- language

// Cross-references between pages: <a data-chapter="ch09">Chapter 9</a> (or data-chapter="toy" / "gpt").
// They become links once the target page is ready; until then they read as plain text.
function resolveChapterLinks(root = document) {
  for (const a of root.querySelectorAll('a[data-chapter]')) {
    const page = findPage(a.dataset.chapter);
    const ready = page && page.status === 'ready';
    if (ready) {
      a.setAttribute('href', ROOT + page.file);
      a.classList.remove('xref-pending');
      a.removeAttribute('aria-disabled');
    } else {
      a.removeAttribute('href');
      a.classList.add('xref-pending');
      a.setAttribute('aria-disabled', 'true');
    }
  }
}

// Widgets may add <a data-chapter> links after the page has loaded: resolve those too.
let xrefObserver = null;
function watchChapterLinks() {
  if (xrefObserver || typeof MutationObserver === 'undefined') return;
  xrefObserver = new MutationObserver((records) => {
    for (const r of records) for (const n of r.addedNodes) {
      if (n.nodeType !== 1) continue;
      if (n.matches?.('a[data-chapter]') || n.querySelector?.('a[data-chapter]')) {
        resolveChapterLinks(n.parentNode || n);
        applyLangToLinks(n.parentNode || n);
      }
    }
  });
  xrefObserver.observe(document.body, { childList: true, subtree: true });
}

// ---------------------------------------------------------------- keyboard focus across a language change

const INDEXED = ['#page-outline', '.sb-sections', '.where-strip', '.pager'];
const FOCUSABLE = 'a[href], button, input, [tabindex]';
/** Describes the focused element so that the rebuilt copy can be found again (the shell rebuilds its chrome on a language change). */
function focusKey() {
  const a = document.activeElement;
  if (!a || a === document.body) return null;
  const caret = a.tagName === 'INPUT' ? [a.selectionStart, a.selectionEnd] : null;
  if (a.dataset?.option && a.closest('.sb-lang')) return { sel: `.sb-lang [data-option="${a.dataset.option}"]` };
  if (a.id) return { sel: '#' + CSS.escape(a.id), caret };
  for (const c of ['.sb-close', '.sb-kbd', '.sb-brand']) if (a.matches(c)) return { sel: '#site-sidebar ' + c };
  if (a.matches('a.sb-item') && els.sidebar.contains(a) && !a.closest('.sb-sections')) return { sel: `#site-sidebar a.sb-item[data-href0="${CSS.escape(a.dataset.href0 ?? a.getAttribute('href'))}"]` };
  for (const c of INDEXED) {
    const box = a.closest(c);
    if (box) return { container: c, index: [...box.querySelectorAll(FOCUSABLE)].indexOf(a) };
  }
  return null;
}
function restoreFocus(key) {
  if (!key || document.activeElement?.matches?.(key.sel || '*') && key.sel && document.activeElement !== document.body) return;
  let target = null;
  if (key.sel) target = document.querySelector(key.sel);
  else if (key.container) target = document.querySelector(key.container)?.querySelectorAll(FOCUSABLE)[key.index] ?? null;
  if (!target) return;
  target.focus({ preventScroll: true });
  if (key.caret && key.caret[0] != null) { try { target.setSelectionRange(...key.caret); } catch { /* not a text input */ } }
}

// The browser tab title follows the language: "3. Atenția · Transformerele, explicate" (from chapters.js and shell.js).
function applyTitle() {
  const page = findPage(PAGE_ID);
  const site = t(shell, 'shell-site-name');
  if (page?.id === HOME.id) { document.title = site; return; }
  if (!page?.title) return; // a page chapters.js has no title for (the dev gallery) keeps its own
  const n = /^ch\d\d$/.test(page.id) ? `${Number(page.id.slice(2))}. ` : '';
  document.title = `${n}${pageTitle(page)} · ${site}`;
}

function applyEverything() {
  applyTitle();
  resolveChapterLinks(document);
  watchChapterLinks();
  applyLanguage(document);
  applyLangToLinks(document);
  renderChromeText();
  renderOutline();
  renderSidebar();
  renderPager();
  mountWhereStrips(document);
  document.querySelectorAll('.scroll-hint span').forEach((s) => { s.textContent = t(shell, 'shell-scroll-hint'); });
  document.querySelectorAll('.scroll-x[data-sx-label]').forEach((b) => b.setAttribute('aria-label', t(shell, 'shell-scroll-hint')));
  // the outline and the sidebar's section list were just built again: mark the current section on both
  currentSection = null;
  updateCurrentSection();
}

// ---------------------------------------------------------------- init

function init() {
  updateLayout();
  buildChrome();
  registerShortcut('/', () => t(shell, 'shell-sc-search'), () => {
    if (layoutName() !== 'desktop') openMenu();
    requestAnimationFrame(() => { els.search.focus(); els.search.select(); });
  }, { group: 'site' });
  registerShortcut('Escape', () => t(shell, 'shell-sc-escape'), () => {}, { group: 'site', when: () => false });

  markVisited(PAGE_ID);
  applyEverything();
  renderTex();
  enhanceScrollX();
  new MutationObserver(() => enhanceScrollX()).observe(document.getElementById('site-content'), { childList: true, subtree: true });
  doc.classList.add('shell-ready');
  revealCurrentEntry();
  document.fonts?.ready.then(revealCurrentEntry);
  window.addEventListener('load', revealCurrentEntry, { once: true });

  onLangChange(() => {
    const key = focusKey();
    const scrolls = els.sidebar.querySelector('.sb-scroll')?.scrollTop ?? 0;
    applyEverything();
    renderTex();
    const sc = els.sidebar.querySelector('.sb-scroll');
    if (sc) sc.scrollTop = scrolls;
    restoreFocus(key);
  });
  for (const q of ['(min-width: 700px)', '(min-width: 1100px)']) window.matchMedia(q).addEventListener('change', updateLayout);
  window.addEventListener('scroll', () => {
    if (!init.raf) init.raf = requestAnimationFrame(() => { init.raf = 0; onScrollBar(); updateCurrentSection(); });
  }, { passive: true });
  window.addEventListener('resize', () => { updateCurrentSection(); });
  els.topBar.addEventListener('focusin', showTopBar);
  window.addEventListener('hashchange', () => { requestAnimationFrame(updateCurrentSection); });
  // Back/forward cache: refresh visited marks when a page is shown again
  window.addEventListener('pageshow', (e) => { if (e.persisted) renderSidebar(); });
}

init();
