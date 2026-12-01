// Stand-in shell for the lang-switch tests: .sb-lang buttons with data-option, html[lang], onChange listeners.
import demo from '../i18n/demo.js';
const html = document.documentElement;
let lang = new URLSearchParams(location.search).get('lang') === 'ro' ? 'ro' : 'en';
const listeners = [];
export const t = (key) => demo[key][lang] ?? demo[key].en;
export const onLangChange = (fn) => listeners.push(fn);
function set(l) {
  if (l === lang) return;
  lang = l; html.dataset.lang = l; html.lang = l;
  for (const el of document.querySelectorAll('[data-i18n]')) el.hidden = (el.getAttribute('lang') || 'en') !== l && !!document.querySelector(`[data-i18n="${el.dataset.i18n}"][lang="${l}"]`);
  listeners.forEach((f) => f(l));
}
html.dataset.lang = lang; html.lang = lang; html.dataset.layout = 'desktop';
const side = document.createElement('nav');
side.id = 'site-sidebar';
side.innerHTML = '<div class="sb-lang"><button type="button" data-option="en">EN</button><button type="button" data-option="ro">RO</button></div>';
side.addEventListener('click', (e) => { const b = e.target.closest('[data-option]'); if (b) set(b.dataset.option); });
document.body.prepend(side);
// ?widget=stale: captures t() once (the bug); ?widget=live: relabels on a language change.
const btn = document.createElement('button');
btn.id = 'reset';
btn.textContent = t('demo-reset');
(document.querySelector('[data-host]') || document.querySelector('#site-content')).append(btn);
if (document.body.dataset.widget === 'live') onLangChange(() => { btn.textContent = t('demo-reset'); });
const note = document.createElement('p');
note.id = 'note';
note.textContent = t('demo-same');
document.querySelector('#site-content').append(note);
// Computed prose value: a language-dependent word. data-values="live" recomputes it on a switch, "stale" does not.
const val = document.querySelector('span[data-value="list"]');
if (val) {
  const fill = () => { val.textContent = lang === 'ro' ? 'a, b si c' : 'a, b and c'; };
  fill();
  if (document.body.dataset.values === 'live') onLangChange(fill);
}
const rnd = document.querySelector('span[data-value="rand"]');
if (rnd) rnd.textContent = String(Math.random()); // unstable between loads: must be skipped, not compared

const deferred = document.querySelector('span[data-value="deferred"]');
if (deferred) {
  const missing = new URLSearchParams(location.search).get('lang') === 'ro';
  let ready;
  const fill = () => { if (!missing) deferred.textContent = lang === 'ro' ? 'măsurat' : 'measured'; };
  window.__check = {
    prepareValues() {
      return ready ??= new Promise((resolve) => setTimeout(() => {
        fill();
        onLangChange(fill);
        resolve();
      }, 50));
    },
  };
}
