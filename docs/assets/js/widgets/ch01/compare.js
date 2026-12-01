// The tokenizer comparison widget (data-widget="ch01-compare") and the bytes widget (data-widget="ch01-bytes").
// Both take a promise of the lexicon (lexicon.js), which needs the demo model's files, so they draw their
// skeleton at once and fill in the tokens when the files have arrived.

import { h, uid } from '../../ui/util.js';
import { button } from '../../ui/controls.js';
import { t, getLang, onLangChange } from '../../ui/i18n.js';
import strings from '../../i18n/ch01.js';
import { hex, show } from './pairs.js';
import { keepFocus, liveRegion } from './a11y.js';
import { byteCards } from './lexicon.js';
import { cardRow } from './view.js';

const tr = (k, v) => t(strings, k, v);

export const EXAMPLE_EN = 'The cat sat on the mat.';
export const EXAMPLE_RO = 'Pisica stă pe covor.';
export const EXAMPLE_NEW = 'unbelievable 🐈 2026';
const MAX_CHARS = 120;

const fixed = (r) => (Number.isFinite(r) ? r.toFixed(2) : '–');

// ---------------------------------------------------------------------------------------------------------------
// Comparison

export function mountCompare(host, lexiconPromise) {
  let text = EXAMPLE_EN;
  let lex = null;
  let failed = false;
  let ui = null;
  const live = liveRegion();

  function build() {
    const areaId = uid('c1-cmp');
    const area = h('textarea', {
      id: areaId, class: 'c1-area c1-area-short', rows: 2, maxlength: MAX_CHARS, spellcheck: 'false', autocapitalize: 'off',
      autocomplete: 'off', autocorrect: 'off',
    });
    area.value = text;
    area.addEventListener('input', () => { text = area.value; render(); });
    const preset = (label, value) => button({ label, onClick: () => { text = value; area.value = value; render(); } });
    const out = h('div', { class: 'c1-out' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch01-c-title') }),
      h('label', { class: 'ctl-label', for: areaId, text: tr('ch01-c-label') }),
      area,
      h('div', { class: 'widget-row c1-presets' },
        preset(tr('ch01-c-p-en'), EXAMPLE_EN), preset(tr('ch01-c-p-ro'), EXAMPLE_RO), preset(tr('ch01-c-p-new'), EXAMPLE_NEW)),
      out,
      live.el,
      h('p', { class: 'widget-caption', text: tr('ch01-c-caption') }),
    );
    ui = { area, out };
  }

  function section(title, meta, cards, extra) {
    return h('section', { class: 'c1-cmp' },
      h('h4', { class: 'c1-sub', text: title }),
      h('p', { class: 'c1-meta', text: meta }),
      cards.length ? cardRow(cards) : h('p', { class: 'c1-note', text: tr('ch01-c-nothing') }),
      extra || null);
  }

  function render() {
    if (!ui) return;
    if (failed) { ui.out.replaceChildren(h('p', { class: 'c1-note', text: tr('ch01-load-failed') })); return; }
    if (!lex) { ui.out.replaceChildren(h('p', { class: 'c1-note', text: tr('ch01-loading') })); return; }
    const chars = Array.from(text).length;

    const cs = lex.encodeChars(text);
    const ws = lex.encodeWords(text);
    const bs = lex.encodeBpe(text);
    const by = byteCards(text);
    const nBytes = by.reduce((n, c) => n + c.bytes.length, 0);
    live.say(tr('ch01-c-live', { chars, bpe: bs.length, cs: cs.length, ws: ws.length, bytes: nBytes }));
    const lost = (items) => {
      const missing = items.filter((c) => c.unk).map((c) => (getLang() === 'ro' ? `„${show(c.shown)}”` : `“${show(c.shown)}”`));
      return missing.length ? h('p', { class: 'c1-note', text: tr('ch01-c-lost', { list: [...new Set(missing)].join(', ') }) }) : null;
    };

    ui.out.replaceChildren(
      section(tr('ch01-c-chars'), tr('ch01-c-meta-list', { n: cs.length, ratio: cs.length ? fixed(chars / cs.length) : '–', vocab: lex.vocabSizes.chars }),
        cs.map((c) => ({ text: c.text, sub: String(c.id), unk: c.unk })), lost(cs)),
      section(tr('ch01-c-words'), tr('ch01-c-meta-list', { n: ws.length, ratio: ws.length ? fixed(chars / ws.length) : '–', vocab: lex.vocabSizes.words }),
        ws.map((c) => ({ text: c.text, sub: String(c.id), unk: c.unk })), lost(ws)),
      section(tr('ch01-c-bpe'), tr('ch01-c-meta-bpe', { n: bs.length, ratio: bs.length ? fixed(chars / bs.length) : '–', vocab: lex.vocabSizes.bpe }),
        bs.map((c) => ({ text: c.text, sub: String(c.id) }))),
      section(tr('ch01-c-bytes'), tr('ch01-c-meta-bytes', { n: nBytes, chars }),
        by.map((c) => ({ text: c.ch, sub: c.bytes.map(hex).join(' '), multi: c.bytes.length > 1 }))),
    );
  }

  build();
  render();
  lexiconPromise.then((l) => { lex = l; live.quiet(); render(); }, () => { failed = true; render(); });
  onLangChange(() => { live.quiet(); keepFocus(host, () => { build(); render(); }); });
  return { get text() { return text; }, setText(v) { text = v; ui.area.value = v; render(); }, get out() { return ui.out; } };
}

// ---------------------------------------------------------------------------------------------------------------
// Bytes of one character

const PRESETS = ['a', 'ă', 'ț', '€', '猫', '🐈'];

/** The bits of one UTF-8 byte split into the marker bits and the payload bits (the part of the code point). */
function splitBits(byte, index, count) {
  const bits = byte.toString(2).padStart(8, '0');
  const marker = count === 1 ? 1 : index === 0 ? count + 1 : 2;
  return { marker: bits.slice(0, marker), payload: bits.slice(marker) };
}

export function mountBytes(host, lexiconPromise) {
  let text = 'ă';
  let lex = null;
  let failed = false;
  let ui = null;
  const live = liveRegion();

  function build() {
    const inputId = uid('c1-bytes');
    const input = h('input', { type: 'text', id: inputId, class: 'c1-input', maxlength: 8, spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', autocorrect: 'off' });
    input.value = text;
    input.addEventListener('input', () => { text = input.value; render(); });
    const out = h('div', { class: 'c1-out' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch01-b-title') }),
      h('label', { class: 'ctl-label', for: inputId, text: tr('ch01-b-label') }),
      input,
      h('div', { class: 'widget-row c1-presets', role: 'group', 'aria-label': tr('ch01-b-presets') },
        ...PRESETS.map((p) => button({ label: p, onClick: () => { text = p; input.value = p; render(); } }))),
      out,
      live.el,
      h('p', { class: 'widget-caption', text: tr('ch01-b-caption') }),
    );
    ui = { input, out };
  }

  function card(ch) {
    const bytes = byteCards(ch)[0].bytes;
    const cp = ch.codePointAt(0);
    const rows = bytes.map((b, i) => {
      const { marker, payload } = splitBits(b, i, bytes.length);
      return h('li', { class: 'c1-byte' },
        h('span', { class: 'c1-bits' }, h('span', { class: 'c1-bits-mark', text: marker }), h('span', { class: 'c1-bits-pay', text: payload })),
        h('span', { class: 'c1-hex', text: hex(b) }));
    });
    const demo = lex ? lex.bpe.encode(ch) : null;
    const demoLine = demo ? tr(demo.length === 1 ? 'ch01-b-demo-1' : 'ch01-b-demo', { n: demo.length, ids: Array.from(demo).join(', ') }) : failed ? null : tr('ch01-loading');
    return h('div', { class: 'c1-ch' },
      h('div', { class: 'c1-ch-glyph', text: show(ch) }),
      h('p', { class: 'c1-ch-meta', text: tr(bytes.length === 1 ? 'ch01-b-meta-1' : 'ch01-b-meta', { cp: `U+${cp.toString(16).toUpperCase().padStart(4, '0')}`, n: bytes.length }) }),
      h('ul', { class: 'c1-bytes-list' }, rows),
      demoLine ? h('p', { class: 'c1-ch-demo', text: demoLine }) : null);
  }

  function render() {
    if (!ui) return;
    const chars = Array.from(text).slice(0, 4);
    live.say(tr(chars.length ? 'ch01-b-live' : 'ch01-b-empty', { chars: chars.length, n: chars.reduce((n, c) => n + byteCards(c)[0].bytes.length, 0) }));
    ui.out.replaceChildren(chars.length ? h('div', { class: 'c1-chs' }, chars.map(card)) : h('p', { class: 'c1-note', text: tr('ch01-b-empty') }));
  }

  build();
  render();
  lexiconPromise.then((l) => { lex = l; live.quiet(); render(); }, () => { failed = true; render(); }); // the bytes still show; only the demo line is dropped
  onLangChange(() => { live.quiet(); keepFocus(host, () => { build(); render(); }); });
  return { get text() { return text; }, setText(v) { text = v; ui.input.value = v; render(); }, get out() { return ui.out; } };
}
