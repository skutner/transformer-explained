// Two languages (English, Romanian). See DEVELOPMENT.md section 4.
//   Prose: every block has data-i18n="<key>" lang="en"; the Romanian block is a sibling with the same key and lang="ro".
//   JS strings: tables in assets/js/i18n/*.js, each `export default { key: { en, ro } }`.

import { joinList as wordsJoinList, bigNumber as wordsBigNumber } from './words.js';

export const LANGS = ['en', 'ro'];
const STORAGE_KEY = 'te:lang';
const listeners = new Set();

function readInitial() {
  try {
    const q = new URLSearchParams(location.search).get('lang');
    if (LANGS.includes(q)) return q;
  } catch { /* ignore */ }
  try {
    const s = localStorage.getItem(STORAGE_KEY);
    if (LANGS.includes(s)) return s;
  } catch { /* storage may be blocked */ }
  return 'en';
}

let current = readInitial();

export function getLang() { return current; }

/** Switches language, remembers it, keeps ?lang= in the address bar in step, and notifies listeners. */
export function setLang(lang) {
  if (!LANGS.includes(lang) || lang === current) return;
  current = lang;
  try { localStorage.setItem(STORAGE_KEY, lang); } catch { /* ignore */ }
  try {
    const url = new URL(location.href);
    if (url.searchParams.has('lang')) {
      if (lang === 'en') url.searchParams.delete('lang'); else url.searchParams.set('lang', lang);
      history.replaceState(history.state, '', url);
    }
  } catch { /* ignore */ }
  document.documentElement.dataset.lang = lang;
  document.documentElement.lang = lang;
  for (const fn of [...listeners]) fn(lang);
}

/** t(table, key, vars?) -> string in the current language, English when missing, the key when unknown. {name} placeholders are filled from vars. */
export function t(table, key, vars) {
  const entry = table?.[key];
  let s = entry?.[current] ?? entry?.en ?? key;
  if (vars) s = s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
  return s;
}

/** joinList(items, word?) and bigNumber(n, unit) from words.js, in the current language. */
export function joinList(items, word = 'and', lang = current) { return wordsJoinList(items, word, lang); }
export function bigNumber(n, unit, lang = current) { return wordsBigNumber(n, unit, lang); }

/** Subscribes to language changes. Returns an unsubscribe function. */
export function onLangChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** Shows, for each data-i18n key, the block in the current language, falling back to English. */
export function applyLanguage(root = document) {
  const groups = new Map();
  for (const el of root.querySelectorAll('[data-i18n]')) {
    const key = el.dataset.i18n;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(el);
  }
  for (const els of groups.values()) {
    const langOf = (el) => (el.getAttribute('lang') || 'en').toLowerCase();
    const chosen = els.find((el) => langOf(el) === current) || els.find((el) => langOf(el) === 'en') || els[0];
    for (const el of els) el.hidden = el !== chosen;
    // An id (an anchor such as #counting) belongs to the twin that is shown, so a link never lands on a hidden block.
    // Only an id written in the page moves; ids that page.js generates for headings (data-gen-id) stay with their twin.
    const idEl = els.find((el) => el.dataset.i18nId || (el.id && !('genId' in el.dataset)));
    if (idEl) {
      const id = idEl.dataset.i18nId || idEl.id;
      for (const el of els) { el.dataset.i18nId = id; if (el === chosen) el.id = id; else el.removeAttribute('id'); }
    }
    // <details> uses its first <summary> child, so the visible language's summary must come first.
    if (chosen.tagName === 'SUMMARY' && chosen.parentElement?.firstElementChild !== chosen) chosen.parentElement.prepend(chosen);
  }
}

/** Keeps ?lang=ro on internal links while Romanian is selected. */
export function applyLangToLinks(root = document) {
  for (const a of root.querySelectorAll('a[href]')) {
    const raw = a.dataset.href0 ?? a.getAttribute('href');
    if (!raw || /^(#|mailto:|tel:|javascript:)/i.test(raw) || /^[a-z][a-z0-9+.-]*:/i.test(raw) || raw.startsWith('//')) continue;
    if (a.dataset.href0 === undefined) a.dataset.href0 = raw;
    if (current === 'en') { a.setAttribute('href', raw); continue; }
    const hashAt = raw.indexOf('#');
    const hash = hashAt >= 0 ? raw.slice(hashAt) : '';
    let path = hashAt >= 0 ? raw.slice(0, hashAt) : raw;
    if (!path) continue;
    path = path.replace(/([?&])lang=[^&]*&?/, '$1').replace(/[?&]$/, '');
    a.setAttribute('href', path + (path.includes('?') ? '&' : '?') + 'lang=' + current + hash);
  }
}

document.documentElement.dataset.lang = current;
document.documentElement.lang = current;
