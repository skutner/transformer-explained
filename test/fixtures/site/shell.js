// Stand-in shell: builds #menu-button, #site-sidebar, #page-outline and sets html[data-layout].
// `node --test` also runs every file under test/, so this file does nothing outside a browser.
if (typeof document !== 'undefined') {
const html = document.documentElement;
// Language from ?lang= (a page that ignores it sets data-nolang).
const lang = html.dataset.nolang ? 'en' : new URLSearchParams(location.search).get('lang') || 'en';
html.dataset.lang = lang;
html.lang = lang;
const wide = matchMedia('(min-width: 1100px)');
const mid = matchMedia('(min-width: 700px)');
function setLayout() {
  html.dataset.layout = html.dataset.layoutBug ? 'desktop' : wide.matches ? 'desktop' : mid.matches ? 'tablet' : 'phone';
}
setLayout();
wide.addEventListener('change', setLayout);
mid.addEventListener('change', setLayout);

const top = document.createElement('header');
top.id = 'topbar';
top.innerHTML = '<button id="menu-button" aria-label="Menu" type="button">&#9776;</button><strong>Fixture</strong>';
const side = document.createElement('nav');
side.id = 'site-sidebar';
side.innerHTML = '<a href="good.html">Good page</a><a href="overflow.html">Other page</a><button type="button" class="lang">RO</button>';
const outline = document.createElement('aside');
outline.id = 'page-outline';
outline.innerHTML = '<a href="#top">On this page</a>';
document.body.prepend(top, side, outline);

const btn = top.querySelector('#menu-button');
if (html.dataset.menu !== 'broken') {
  btn.addEventListener('click', () => side.classList.toggle('open'));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') side.classList.remove('open'); });
}
}
