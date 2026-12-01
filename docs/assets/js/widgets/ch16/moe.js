// Widget: the mixture-of-experts router (data-widget="ch16-moe"). The tokens of a sentence (the demo model's tokens and their embedding vectors) go
// through a TOY router: one seeded random linear layer, a softmax and a top-k. The router is not trained on language, the experts are only labels,
// and the optional "balancing steps" are gradient descent on the auxiliary load-balancing term of Fedus et al. (2021), eq. 4, for these tokens only.
// It is an illustration of routing and load, not of how well a trained router works.

import { h } from '../../ui/util.js';
import { segmented, slider, button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch16.js';
import { embeddingRows, tokens } from '../../model/inspect.js';
import { makeRouter, routeAll, applyBalancing, combinationText } from './moe-core.js';

const tr = (k, v) => t(S, k, v);
export const N_OPTIONS = [4, 8];
export const K_OPTIONS = [1, 2];
export const MODES = ['renorm', 'raw'];
export const MAX_TOKENS = 24;
export const MAX_CHARS = 120;
export const DEFAULT_TEXT = 'The cat sat on the mat. The dog ate the bone.';
export const STEP_OPTIONS = [0, 10, 20, 30, 40, 60, 80, 100];
export const BALANCE_LR = 20;
export const LOGIT_STD = 2; // the standard deviation of the router's logits over the vocabulary table, set by scaling the weights

const show = (piece) => piece.replace(/ /g, '␣');

/** The pieces of a text for the router: ids, printable pieces and embedding rows, at most MAX_TOKENS of them. */
export function routerInputs(model, tok, text) {
  const { ids, pieces } = tokens(tok, text.slice(0, MAX_CHARS));
  const n = Math.min(ids.length, MAX_TOKENS);
  const sub = ids.subarray(0, n);
  return { ids: sub, pieces: pieces.slice(0, n), X: embeddingRows(model, sub), cut: ids.length - n };
}

export function embeddingScale(model) {
  const W = model.wte.weight;
  let s = 0;
  for (const v of W.data) s += v * v;
  return Math.sqrt(s / W.data.length);
}

export function mountMoe(host, { model, tok }) {
  const d = model.config.dModel;
  const rms = embeddingScale(model);
  const std = LOGIT_STD / (rms * Math.sqrt(d));
  const state = { text: DEFAULT_TEXT, N: 4, k: 2, mode: 'renorm', seed: 1, steps: 0, selected: 1 };
  const ui = {};
  let inputs = routerInputs(model, tok, state.text);
  let result = null;
  let typing = null;

  function compute() {
    inputs = routerInputs(model, tok, state.text);
    const base = makeRouter(d, state.N, state.seed, std);
    const router = applyBalancing(inputs.X, base, state.k, state.mode, state.steps, BALANCE_LR);
    result = inputs.X.length ? routeAll(inputs.X, router, state.k, state.mode) : null;
    state.selected = Math.min(state.selected, Math.max(0, inputs.X.length - 1));
    return result;
  }

  function table() {
    const N = state.N;
    const head = h('tr', {}, h('th', { scope: 'col', text: tr('ch16-moe-col-token') }), ...Array.from({ length: N }, (_, i) => h('th', { scope: 'col', text: `E${i}` })));
    const rows = result.tokens.map((tk, j) => h('tr', { 'data-token': j, class: j === state.selected ? 'is-selected' : null },
      h('th', { scope: 'row' }, h('button', {
        type: 'button', class: 'c16-tokbtn', 'aria-pressed': String(j === state.selected), text: show(inputs.pieces[j]),
        onClick: () => { state.selected = j; paint(); },
      })),
      ...tk.probs.map((p, i) => {
        const r = tk.chosen.indexOf(i);
        return h('td', { 'data-expert': i, class: r >= 0 ? 'is-chosen' : null, title: r >= 0 ? tr('ch16-moe-cell-chosen', { i, p: p.toFixed(2), g: tk.gates[r].toFixed(2) }) : tr('ch16-moe-cell-not', { i, p: p.toFixed(2) }) },
          r >= 0 ? h('span', { class: 'c16-pick', 'aria-hidden': 'true', text: '●' }) : null,
          r >= 0 ? h('span', { class: 'visually-hidden', text: `${tr('ch16-moe-chosen-word')} ` }) : null,
          h('span', { class: 'c16-p', text: p.toFixed(2) }),
          h('span', { class: 'c16-pbar', 'aria-hidden': 'true' }, h('span', { style: { width: `${Math.round(p * 100)}%` } })));
      })));
    return h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch16-moe-table-label', { k: state.k, N }) },
      h('table', { class: 'c16-moe-table' }, h('caption', { class: 'visually-hidden', text: tr('ch16-moe-table-label', { k: state.k, N }) }), h('thead', {}, head), h('tbody', {}, rows)));
  }

  function detail() {
    const tk = result.tokens[state.selected];
    const piece = show(inputs.pieces[state.selected]);
    const sum = tk.gates.reduce((a, g) => a + g, 0);
    const list = tk.chosen.map((e, r) => tr('ch16-moe-detail-item', { e, g: tk.gates[r].toFixed(2), p: tk.probs[e].toFixed(2) })).join(', ');
    const text = tr('ch16-moe-detail', { piece, k: state.k, list, sum: sum.toFixed(2), mode: tr(`ch16-moe-mode-${state.mode}-short`) });
    ui.live.textContent = text;   // the persistent live region says it; a re-created one is often not announced
    return h('div', { class: 'c16-moe-detail' },
      h('p', { text }),
      h('p', { class: 'c16-moe-y', 'data-role': 'y', text: `y = ${combinationText(tk)}` }));
  }

  function loadPanel() {
    const { counts, T, k, N, P, aux, maxOverMean } = result;
    const mean = (T * k) / N;
    const bars = counts.map((c, i) => h('div', { class: 'c16-load-row', 'data-expert': i },
      h('span', { class: 'c16-load-name', text: `E${i}` }),
      h('span', { class: 'c16-load-track', 'aria-hidden': 'true' },
        h('span', { class: 'c16-load-bar', style: { width: `${(c / Math.max(1, T)) * 100}%` } }),
        h('span', { class: 'c16-load-mean', style: { left: `${(mean / Math.max(1, T)) * 100}%` } })),
      h('span', { class: 'c16-load-num', text: tr('ch16-moe-load-num', { c, p: P[i].toFixed(2) }) })));
    return h('div', { class: 'c16-load' },
      h('h4', { class: 'c16-sub-title', text: tr('ch16-moe-load-title') }),
      ...bars,
      h('p', { class: 'c16-real', 'data-role': 'balance', text: tr('ch16-moe-balance', { max: maxOverMean.toFixed(2), mean: mean.toFixed(2), aux: aux.toFixed(2) }) }));
  }

  function paint() {
    ui.cut.textContent = result && inputs.cut > 0 ? tr('ch16-moe-cut', { max: MAX_TOKENS, cut: inputs.cut }) : '';   // gone when the text is cleared
    if (!result) {
      ui.out.replaceChildren(h('p', { class: 'widget-caption', text: tr('ch16-moe-empty') }));
      ui.live.textContent = tr('ch16-moe-empty');
      return;
    }
    // the table is rebuilt: give the keyboard focus back to the same token button
    const had = ui.out.contains(document.activeElement) ? document.activeElement.closest('tr[data-token]')?.dataset.token : null;
    ui.out.replaceChildren(table(), detail(), loadPanel());
    if (had != null) ui.out.querySelector(`tr[data-token="${had}"] button`)?.focus();
    host.dataset.aux = result.aux.toFixed(4);
    host.dataset.counts = result.counts.join(',');
    host.dataset.tokens = String(result.T);
  }

  function update() { compute(); paint(); }

  function render() {
    host.classList.add('c16-widget');
    const input = h('input', { type: 'text', class: 'c16-input', maxlength: MAX_CHARS, spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', autocorrect: 'off', 'aria-label': tr('ch16-moe-input') });
    input.value = state.text;
    input.addEventListener('input', () => { clearTimeout(typing); typing = setTimeout(() => { state.text = input.value; update(); }, 150); });
    const nSeg = segmented({ label: tr('ch16-moe-n'), options: N_OPTIONS.map((n) => ({ value: n, label: String(n) })), value: state.N, onChange: (n) => { state.N = n; update(); } });
    const kSeg = segmented({ label: tr('ch16-moe-k'), options: K_OPTIONS.map((k) => ({ value: k, label: String(k) })), value: state.k, onChange: (k) => { state.k = k; update(); } });
    const mSeg = segmented({ label: tr('ch16-moe-gate'), options: MODES.map((m) => ({ value: m, label: tr(`ch16-moe-mode-${m}`) })), value: state.mode, onChange: (m) => { state.mode = m; update(); } });
    const again = button({ label: tr('ch16-moe-new'), onClick: () => { state.seed += 1; update(); } });
    const bal = slider({
      label: tr('ch16-moe-balance-steps'), min: 0, max: STEP_OPTIONS.length - 1, step: 1, value: STEP_OPTIONS.indexOf(state.steps),
      format: (i) => tr('ch16-moe-steps-v', { n: STEP_OPTIONS[i] }),
      onInput: (i) => { state.steps = STEP_OPTIONS[i]; update(); },
    });
    ui.out = h('div', { class: 'c16-moe-out' });
    ui.live = h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' });
    ui.cut = h('p', { class: 'widget-caption' });
    ui.input = input; ui.nSeg = nSeg; ui.kSeg = kSeg; ui.mSeg = mSeg; ui.bal = bal;
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch16-moe-title') }),
      h('p', { class: 'c16-warn', role: 'note', text: tr('ch16-moe-warn') }),
      h('label', { class: 'ctl-label', for: 'c16-moe-text', text: tr('ch16-moe-input') }),
      input,
      h('div', { class: 'widget-row c16-moe-controls' }, nSeg.el, kSeg.el, mSeg.el, again),
      bal.el,
      ui.cut,
      h('p', { class: 'c16-moe-legend widget-caption', text: tr('ch16-moe-legend') }),
      ui.live,
      ui.out,
      h('p', { class: 'widget-caption', text: tr('ch16-moe-caption') }));
    input.id = 'c16-moe-text';
    update();
  }

  render();
  onLangChange(render);
  return {
    state, host,
    get result() { return result; },
    get inputs() { return inputs; },
    set: (p) => { Object.assign(state, p); if (ui.input && p.text != null) ui.input.value = p.text; update(); },
    router: () => makeRouter(d, state.N, state.seed, std),
  };
}
