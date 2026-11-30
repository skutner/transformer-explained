// A generated text drawn as lines: the prompt in plain ink, the new text in the accent colour, and every complete line
// that repeats an earlier line marked with ↻ (the mark is text, so colour is not the only cue).

import { h } from '../../ui/util.js';
import { t } from '../../ui/i18n.js';
import S from '../../i18n/ch13.js';
import { analyseLines } from './core.js';

const tr = (k, v) => t(S, k, v);

/** Returns { el, complete, repeats }. `prompt` and `text` are strings; the new text follows the prompt. */
export function runText(prompt, text) {
  const full = prompt + text;
  const a = analyseLines(full);
  const box = h('p', { class: 'ch13-runtext', lang: 'en' });
  let offset = 0;
  a.lines.forEach((line, i) => {
    const span = h('span', { class: ['ch13-line', line.repeat && 'is-repeat'] });
    if (line.repeat) {
      span.append(h('span', { class: 'ch13-repeat-mark', title: tr('ch13-repeat-title'), 'aria-label': tr('ch13-repeat-title'), text: '↻ ' }));
    }
    const end = offset + line.text.length;
    const split = Math.min(Math.max(prompt.length, offset), end);
    if (split > offset) span.append(h('span', { class: 'ch13-prompt', text: full.slice(offset, split) }));
    if (end > split) span.append(h('span', { class: 'ch13-new', text: full.slice(split, end) }));
    box.append(span);
    if (i < a.lines.length - 1) box.append('\n');
    offset = end + 1;
  });
  return { el: box, complete: a.complete, repeats: a.repeats };
}
