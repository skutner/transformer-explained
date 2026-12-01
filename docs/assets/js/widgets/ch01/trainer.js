// The BPE trainer widget (data-widget="ch01-bpe-trainer").
// BPETokenizer.train() learns the merges once (onMerge hands us each record); the widget then replays them:
// "after k merges" is a tokenizer built from the first k records, so the text, the pair counts and the
// vocabulary on screen always come from the real engine, not from a script of the demo.

import { h, uid } from '../../ui/util.js';
import { button, slider } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { BPETokenizer } from '../../engine/index.js';
import strings from '../../i18n/ch01.js';
import { pieceCounts, tokenizerAt, pairCountsAt, show } from './pairs.js';
import { tokenRun } from './view.js';
import { keepFocus } from './a11y.js';

const tr = (k, v) => t(strings, k, v);
const MAX_MERGES = 60;
const MAX_CHARS = 600;
const TOP_PAIRS = 6;
const STEP_MS = 650;

export const DEFAULT_TRAINING_TEXT = 'The cat sat on the mat.\nThe cat sat on the hat.\nThe bat sat on the mat.\nThe cat ate the rat.';

/** Learn up to `max` merges from `text`. Returns the records (pair, newId, count, left, right, token). */
export function learnMerges(text, max = MAX_MERGES) {
  const merges = [];
  BPETokenizer.train(text, max, { byteLevel: true, onMerge: (m) => merges.push(m) });
  return merges;
}

export function mountTrainer(host) {
  let text = DEFAULT_TRAINING_TEXT;
  let merges = learnMerges(text);
  let pieces = pieceCounts(text);
  let k = 0;
  let timer = null;
  let typing = null;
  const cache = new Map(); // k -> { tok, ids, pairs }
  let ui = null;

  const stateAt = (n) => {
    let s = cache.get(n);
    if (!s) {
      const tok = tokenizerAt(merges, n);
      s = { tok, ids: tok.encode(text), pairs: pairCountsAt(pieces, tok) };
      cache.set(n, s);
    }
    return s;
  };

  const stop = () => { if (timer) { clearInterval(timer); timer = null; } };
  const playing = () => timer !== null;
  const atEnd = () => k >= merges.length;
  const go = (n) => { k = Math.max(0, Math.min(merges.length, n)); update(); };
  const step = () => { if (!atEnd()) go(k + 1); if (atEnd()) { stop(); update(); } };

  function retrain() {
    stop();
    text = ui.area.value.slice(0, MAX_CHARS);
    merges = learnMerges(text);
    pieces = pieceCounts(text);
    cache.clear();
    k = Math.min(k, merges.length);
    update();
  }

  function build() {
    const areaId = uid('c1-area');
    const area = h('textarea', {
      id: areaId, class: 'c1-area', rows: 5, maxlength: MAX_CHARS, spellcheck: 'false', autocapitalize: 'off',
      autocomplete: 'off', autocorrect: 'off', 'aria-describedby': areaId + '-hint',
    });
    area.value = text;
    area.addEventListener('input', () => { stop(); update(); clearTimeout(typing); typing = setTimeout(() => { typing = null; retrain(); }, 250); });

    const mergeBtn = button({ label: tr('ch01-t-merge'), variant: 'primary', onClick: () => { stop(); step(); } });
    const playBtn = button({ label: tr('ch01-t-play'), onClick: () => {
      if (playing()) { stop(); update(); return; }
      if (atEnd()) k = 0;
      timer = setInterval(step, STEP_MS);
      step();
    } });
    const resetBtn = button({ label: tr('ch01-t-reset'), onClick: () => { stop(); go(0); } });
    for (const b of [mergeBtn, playBtn]) b.addEventListener('click', (e) => { if (b.getAttribute('aria-disabled') === 'true') e.stopImmediatePropagation(); }, true);
    const sl = slider({ label: tr('ch01-t-slider'), min: 0, max: Math.max(1, merges.length), step: 1, value: k, onInput: (v) => { stop(); go(v); } });

    const status = h('p', { class: 'c1-status', 'aria-live': 'polite' });
    const runBox = h('div', { class: 'c1-box', role: 'group', tabindex: '0', 'aria-label': tr('ch01-t-run-label') });
    const stats = h('p', { class: 'c1-stats' });
    const pairsList = h('ul', { class: 'c1-pairs' });
    const pairsNote = h('p', { class: 'c1-note' });
    const vocabHead = h('p', { class: 'c1-note c1-vocab-head' });
    const vocab = h('div', { class: 'c1-vocab', tabindex: '0', role: 'region', 'aria-label': tr('ch01-t-vocab-label') });

    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch01-t-title') }),
      h('label', { class: 'ctl-label', for: areaId, text: tr('ch01-t-text-label') }),
      area,
      h('p', { class: 'widget-caption', id: areaId + '-hint', text: tr('ch01-t-text-hint', { n: MAX_CHARS }) }),
      h('div', { class: 'widget-row c1-controls' }, mergeBtn, playBtn, resetBtn),
      h('div', { class: 'c1-slider' }, sl.el),
      status,
      h('h4', { class: 'c1-sub', text: tr('ch01-t-run-title') }),
      runBox, stats,
      h('div', { class: 'c1-two' },
        h('div', {}, h('h4', { class: 'c1-sub', text: tr('ch01-t-pairs-title', { n: TOP_PAIRS }) }), pairsList, pairsNote),
        h('div', {}, h('h4', { class: 'c1-sub', text: tr('ch01-t-vocab-title') }), vocabHead, vocab)),
      h('p', { class: 'widget-caption', text: tr('ch01-t-caption') }),
    );
    ui = { area, mergeBtn, playBtn, resetBtn, sl, status, runBox, stats, pairsList, pairsNote, vocabHead, vocab };
  }

  function update() {
    if (!ui) return;
    const s = stateAt(k);
    const last = k > 0 ? merges[k - 1] : null;
    const chars = Array.from(text).length;

    // Buttons (aria-disabled keeps keyboard focus on the button after the last merge)
    ui.mergeBtn.setAttribute('aria-disabled', String(atEnd()));
    ui.playBtn.setAttribute('aria-disabled', String(merges.length === 0));
    ui.playBtn.querySelector('span').textContent = tr(playing() ? 'ch01-t-pause' : 'ch01-t-play');
    ui.sl.setRange(0, Math.max(1, merges.length));
    ui.sl.input.disabled = merges.length === 0;
    ui.sl.set(k, { silent: true });

    // What just happened
    let msg;
    if (text.length === 0) msg = tr('ch01-t-empty');
    else if (k === 0) msg = tr('ch01-t-start', { n: s.ids.length });
    else msg = tr(last.count === 1 ? 'ch01-t-merged-1' : 'ch01-t-merged', { k, left: show(last.left), right: show(last.right), token: show(last.token), count: last.count, id: last.newId });
    if (text.length > 0 && atEnd() && merges.length > 0) msg += ' ' + tr(merges.length < MAX_MERGES ? 'ch01-t-done' : 'ch01-t-limit', { max: MAX_MERGES });
    ui.status.textContent = msg;

    // Text as colored tokens
    const tokens = Array.from(s.ids, (id) => s.tok.vocab[id]);
    const fresh = new Set();
    if (last) s.ids.forEach((id, i) => { if (id === last.newId) fresh.add(i); });
    ui.runBox.replaceChildren(tokenRun(tokens, { highlight: fresh }));
    const ratio = s.ids.length ? chars / s.ids.length : 0;
    ui.stats.textContent = tr('ch01-t-stats', { tokens: s.ids.length, chars, ratio: ratio.toFixed(2) });

    // Pair counts
    const top = s.pairs.slice(0, TOP_PAIRS);
    const maxCount = top.length ? top[0].count : 1;
    ui.pairsList.replaceChildren(...top.map((p, i) => h('li', { class: ['c1-pair', i === 0 && 'is-top'] },
      h('span', { class: 'c1-pair-label', text: `${show(p.left)} / ${show(p.right)}` }),
      h('span', { class: 'c1-bar', 'aria-hidden': 'true' }, h('span', { class: 'c1-bar-fill', style: { width: `${(p.count / maxCount) * 100}%` } })),
      h('span', { class: 'c1-pair-count', text: String(p.count) }))));
    ui.pairsNote.textContent = top.length === 0 ? tr('ch01-t-no-pairs') : tr(atEnd() ? 'ch01-t-pairs-limit' : 'ch01-t-pairs-note');

    // Vocabulary
    ui.vocabHead.textContent = tr('ch01-t-vocab-size', { k, total: 256 + k });
    if (k === 0) ui.vocab.replaceChildren(h('p', { class: 'c1-note c1-vocab-empty', text: tr('ch01-t-vocab-none') }));
    else ui.vocab.replaceChildren(...merges.slice(0, k).map((m, i) => h('span', { class: ['c1-vchip', i === k - 1 && 'is-new'] },
      h('span', { class: 'c1-vchip-id', text: String(m.newId) }), h('span', { class: 'c1-vchip-tok', text: show(m.token) }))));
    if (k > 0) ui.vocab.scrollTop = ui.vocab.scrollHeight;
  }

  build();
  update();
  onLangChange(() => keepFocus(host, () => {
    // Text typed in the last 250 ms is not lost: it is learned from before the page is rebuilt. A run that is playing goes on.
    if (typing) { clearTimeout(typing); typing = null; retrain(); }
    build();
    update();
  }));
  // Handles for the page check and for tests: the engine records and the current step.
  return { get merges() { return merges; }, get k() { return k; }, go, step, reset: () => { stop(); go(0); }, setText(v) { ui.area.value = v; retrain(); }, stateAt, pieces: () => pieces };
}
