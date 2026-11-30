// "Where we are": the pipeline strip that opens every chapter. One shared picture, so every chapter shows the same thing.
//   <div class="where-strip" data-stage="attention"></div>
// Stages in order: text, tokens, embeddings, attention, mlp, norm, output, loss, backward, update, generate, scale, chat.
// The current stage is highlighted; every stage whose chapter is 'ready' in chapters.js is a link. Colors are the
// semantic roles (k-*); stages without a role use the neutral forward color. page.js mounts every .where-strip
// (and re-mounts on a language change); widgets that add one later can call mountWhereStrips(root).

import { CHAPTERS } from './chapters.js';
import { h } from './util.js';
import { t, applyLangToLinks } from './i18n.js';
import labels from '../i18n/where-strip.js';

/** id, semantic role, chapter that explains it */
export const STAGES = [
  { id: 'text', kind: 'token', chapter: 'ch01' },
  { id: 'tokens', kind: 'token', chapter: 'ch01' },
  { id: 'embeddings', kind: 'embed', chapter: 'ch02' },
  { id: 'attention', kind: 'attn', chapter: 'ch03' },
  { id: 'mlp', kind: 'mlp', chapter: 'ch06' },
  { id: 'norm', kind: 'norm', chapter: 'ch07' },
  { id: 'output', kind: 'forward', chapter: 'ch08' },
  { id: 'loss', kind: 'forward', chapter: 'ch09' },
  { id: 'backward', kind: 'backward', chapter: 'ch10' },
  { id: 'update', kind: 'param', chapter: 'ch11' },
  { id: 'generate', kind: 'forward', chapter: 'ch13' },
  { id: 'scale', kind: 'forward', chapter: 'ch16' },
  { id: 'chat', kind: 'forward', chapter: 'ch17' },
];

function render(strip) {
  const root = document.documentElement.dataset.root || './';
  const current = strip.dataset.stage;
  if (current && !STAGES.some((s) => s.id === current)) console.warn(`where-strip: unknown data-stage "${current}"`);
  const title = t(labels, 'ws-title');
  const items = STAGES.map((s) => {
    const chapter = CHAPTERS.find((c) => c.id === s.chapter);
    const isCurrent = s.id === current;
    const attrs = { class: ['ws-stage', `k-${s.kind}`, isCurrent && 'is-current'], 'data-stage-id': s.id };
    const text = t(labels, `ws-${s.id}`);
    // The current stage is not a link to itself; it only marks "you are here".
    const node = chapter?.status === 'ready' && !isCurrent
      ? h('a', { ...attrs, href: root + chapter.file }, text)
      : h('span', { ...attrs, 'aria-current': isCurrent ? 'step' : null }, text);
    return h('li', { class: 'ws-step' }, node);
  });
  const list = h('ol', { class: 'ws-list' }, items);
  const scroller = h('div', { class: 'ws-scroll scroll-x', role: 'group', 'aria-label': title }, list);
  strip.replaceChildren(h('div', { class: 'ws-title', text: title }), scroller);
  strip.setAttribute('role', 'region');
  strip.setAttribute('aria-label', title);
  applyLangToLinks(strip);
  // Show the current stage inside the strip without moving the page
  requestAnimationFrame(() => {
    const cur = list.querySelector('.is-current');
    if (cur) scroller.scrollLeft = Math.max(0, cur.offsetLeft - (scroller.clientWidth - cur.offsetWidth) / 2);
  });
}

/** Renders every .where-strip under root. Safe to call again (for example after a language change). */
export function mountWhereStrips(root = document) {
  for (const strip of root.querySelectorAll('.where-strip')) render(strip);
}
