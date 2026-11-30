// Small DOM pieces shared by the chapter 1 widgets: colored token runs and token cards.
// Colors come from the site palette (--series-N), mixed into the surface so the ink text stays readable in
// both themes. Boundaries are also drawn as borders, so the color is never the only cue.

import { h } from '../../ui/util.js';
import { show } from './pairs.js';

const HUES = 6; // token i wears color i % 6

/**
 * Tokens as colored boxes in running text. tokens: printable strings. highlight: a Set of token indexes to outline.
 * A token that holds a line break is followed by a real break, so the lines of the text stay lines.
 */
export function tokenRun(tokens, { highlight } = {}) {
  const run = h('div', { class: 'c1-run' });
  tokens.forEach((tok, i) => {
    run.append(h('span', { class: ['c1-tok', `c1-h${i % HUES}`, highlight?.has(i) && 'is-new'], text: show(tok) }));
    if (tok.includes('\n')) run.append(h('br'));
  });
  return run;
}

/**
 * Tokens as small cards: the token on top, a second line (id, bytes) below.
 * cards: [{ text, sub, unk, multi }]
 */
export function cardRow(cards) {
  const row = h('div', { class: 'c1-cards' });
  cards.forEach((c, i) => {
    row.append(h('span', { class: ['c1-card', `c1-h${i % HUES}`, c.unk && 'is-unk', c.multi && 'is-multi'] },
      h('span', { class: 'c1-card-tok', text: show(c.text) }),
      h('span', { class: 'c1-card-sub', text: c.sub })));
  });
  return row;
}
