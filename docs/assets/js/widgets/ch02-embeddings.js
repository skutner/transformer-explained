// Chapter 2 (Embeddings): the lookup, the embedding map and the similarity widgets, all built on the demo model.
// The skeleton of each widget is drawn at once; the model is fetched, then the real widgets replace the skeletons.

import { h } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import S from '../i18n/ch02.js';
import { buildContext, RUNNING } from './ch02/context.js';
import { tokens } from '../model/inspect.js';
import { mountLookup } from './ch02/lookup.js';
import { mountMap } from './ch02/map.js';
import { mountSimilarity } from './ch02/similarity.js';

const tr = (k, v) => t(S, k, v);
const hosts = {
  lookup: document.querySelector('[data-widget="ch02-lookup"]'),
  map: document.querySelector('[data-widget="ch02-map"]'),
  similarity: document.querySelector('[data-widget="ch02-similarity"]'),
};

// The loading and error messages follow a language switch for as long as they are on screen.
let shown = null;
function skeleton(key, cls = '') {
  shown = { key, cls };
  for (const host of Object.values(hosts)) {
    if (!host) continue;
    host.classList.add('ch02-widget');
    host.replaceChildren(h('p', { class: ['widget-caption', cls], role: cls ? 'alert' : null, text: tr(key) }));
  }
}
skeleton('ch02-loading');
onLangChange(() => { if (shown) skeleton(shown.key, shown.cls); });

const handles = {};
let ready = null;

ready = buildContext().then((ctx) => {
  shown = null;
  handles.ctx = ctx;
  handles.lookup = mountLookup(hosts.lookup, ctx);
  handles.map = mountMap(hosts.map, ctx);
  handles.similarity = mountSimilarity(hosts.similarity, ctx);
  const fill = () => { ctx.refreshWords(); fillValues(document.querySelector('article'), ctx.values, { digits: 3 }); };
  fill();
  onLangChange(fill);
  for (const host of Object.values(hosts)) host.dataset.ready = 'true';
  document.documentElement.dataset.ch02Ready = 'true';
  return ctx;
}).catch((err) => {
  console.error('ch02: could not start the widgets', err);
  skeleton('ch02-error', 'ch02-error');
  throw err;
});

// A script hook for tests: wait for the widgets, then use them the way a reader does.
window.__ch02 = { ready, handles };
window.__check = {
  async run() {
    const ctx = await ready;
    const problems = [];
    const ok = (cond, msg) => { if (!cond) problems.push(msg); };
    // the lookup: the toy product equals reading the row
    // the sentence the widget shows (the Romanian one on a Romanian page)
    const shownIds = tokens(ctx.tok, RUNNING[handles.lookup.state.sentence]).ids.length;
    ok(hosts.lookup.querySelectorAll('.ch02-strip').length === shownIds, 'lookup shows one strip per token');
    ok(hosts.lookup.querySelector('.ch02-toy .widget-caption')?.textContent === tr('ch02-oh-same', { id: handles.lookup.state.toyId, same: tr('ch02-oh-yes') }), 'one-hot times the toy table equals the row');
    // the map: choosing a word updates the neighbour list
    const dog = ctx.tok.encode(' dog')[0];
    handles.map.select(dog);
    ok(hosts.map.querySelector('.ch02-nb-title .ch02-chip')?.textContent === '␣dog', 'map selection changes the panel');
    ok(hosts.map.querySelectorAll('.ch02-nb-list li').length === 6, 'map lists six neighbours');
    // the similarity widget
    const fox = ctx.tok.encode(' fox')[0], horse = ctx.tok.encode(' horse')[0];
    handles.similarity.set(fox, horse);
    const cosText = hosts.similarity.querySelector('.ch02-cos .ch02-num')?.textContent;
    ok(cosText && Number(cosText.replace('−', '-')) > 0.5, `fox and horse have a high cosine (got ${cosText})`);
    const missing = Array.from(document.querySelectorAll('span[data-value].missing')).map((n) => n.dataset.value);
    ok(missing.length === 0, `prose values missing: ${missing.join(', ')}`);
    return { ok: problems.length === 0, details: problems.length ? problems.join('; ') : 'lookup, map and similarity work' };
  },
};
