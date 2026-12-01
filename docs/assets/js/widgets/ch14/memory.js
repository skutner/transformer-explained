// Widget: the memory calculator. Inputs are the factors of the formula 2 * L * n_kv * d_head * T * bytes * batch (the same one as in
// chapter 4, with the batch added); outputs are the cache per token and in total. Three presets fill the inputs: the demo model
// (read from the engine's config), LLaMA 7B and Llama 3 70B (sizes from the papers listed in the chapter's sources).

import { slider, segmented, button } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch14.js';
import { kvPerToken, kvBytes, bytesText, int } from './counts.js';

const tr = (k, v) => t(S, k, v);
const bytesOf = (n) => bytesText(n, tr('ch14-unit-bytes'));

export const L_OPTIONS = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 60, 80, 96, 126];
export const KV_OPTIONS = [1, 2, 4, 8, 16, 32, 64, 128];
export const DH_OPTIONS = [8, 16, 32, 64, 96, 128, 192, 256];
export const T_OPTIONS = [32, 128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
export const BATCH_OPTIONS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
export const BYTES_OPTIONS = [4, 2, 1];

/** The example context length of the big presets: the same 4096 tokens as chapter 4 (an example, not a limit of the models). */
export const EXAMPLE_T = 4096;

/**
 * The presets. Sizes of the papers (checked against the PDFs; see the sources of the page):
 *   LLaMA 7B (Touvron et al., 2023, LLaMA, table 2): width 4096, 32 heads, 32 layers; ordinary multi-head attention (Touvron et al., 2023, Llama 2, table 1), so 32 key/value heads.
 *   Llama 3 70B (Grattafiori et al., 2024, table 3): width 8192, 64 heads, 8 key/value heads, 80 layers.
 */
export const PAPER_PRESETS = {
  llama7: { id: 'llama7', L: 32, kv: 32, dh: 4096 / 32, T: EXAMPLE_T, bytes: 2, batch: 1 },
  llama3: { id: 'llama3', L: 80, kv: 8, dh: 8192 / 64, T: EXAMPLE_T, bytes: 2, batch: 1 },
};

/** The demo preset: the sizes come from the model, the bytes from the engine's array type (32-bit numbers: 4 bytes). */
export function demoPreset(cfg, bytes = 4) {
  return { id: 'demo', L: cfg.nLayers, kv: cfg.nKVHeads, dh: cfg.dModel / cfg.nHeads, T: cfg.contextLength, bytes, batch: 1 };
}

const nearestIndex = (options, v) => {
  let best = 0;
  options.forEach((o, i) => { if (Math.abs(Math.log(o) - Math.log(v)) < Math.abs(Math.log(options[best]) - Math.log(v))) best = i; });
  return best;
};

export function mountMemory(host, { demo }) {
  const state = { ...PAPER_PRESETS.llama3 };
  let ui = null;
  const presets = { demo, ...PAPER_PRESETS };
  const pick = () => ({ L: state.L, kv: state.kv, dh: state.dh, T: state.T, bytes: state.bytes, batch: state.batch });
  const currentPreset = () => Object.values(presets).find((p) => p && ['L', 'kv', 'dh', 'T', 'bytes', 'batch'].every((k) => p[k] === state[k]))?.id ?? 'custom';

  function results() {
    const s = pick();
    const perToken = kvPerToken(s);
    const bytesPerToken = perToken * s.bytes;
    const total = kvBytes(s);
    return { perToken, bytesPerToken, total, tokens: s.T * s.batch };
  }

  function renderOutputs() {
    const s = pick();
    const r = results();
    const rows = [
      ['per-token', tr('ch14-mem-row-per-token'), int(r.perToken)],
      ['bytes-per-token', tr('ch14-mem-row-bytes-per-token', { b: s.bytes }), bytesOf(r.bytesPerToken)],
      ['tokens', tr('ch14-mem-row-tokens', { T: int(s.T), B: int(s.batch) }), int(r.tokens)],
      ['total', tr('ch14-mem-row-total'), bytesOf(r.total)],
    ];
    ui.out.replaceChildren(
      h('dl', { class: 'c14-mem-dl' }, ...rows.map(([key, name, value]) => h('div', { class: ['c14-mem-row', key === 'total' && 'is-total'] }, h('dt', { text: name }), h('dd', { 'data-row': key, text: value })))));
    ui.formula.textContent = tr('ch14-mem-formula', {
      L: int(s.L), kv: int(s.kv), dh: int(s.dh), T: int(s.T), b: s.bytes, B: int(s.batch), total: int(r.total),
    });
    const id = currentPreset();
    ui.source.textContent = tr(`ch14-mem-src-${id}`, { L: s.L, kv: s.kv, dh: s.dh, T: int(s.T), bytes: s.bytes });
    host.dataset.preset = id;
    ui.status.textContent = tr('ch14-mem-status', { per: bytesOf(r.bytesPerToken), total: bytesOf(r.total), T: int(s.T), B: int(s.batch) });
  }

  function syncControls() {
    ui.L.set(L_OPTIONS.indexOf(state.L), { silent: true });
    ui.kv.set(KV_OPTIONS.indexOf(state.kv), { silent: true });
    ui.dh.set(DH_OPTIONS.indexOf(state.dh), { silent: true });
    ui.T.set(T_OPTIONS.indexOf(state.T), { silent: true });
    ui.batch.set(BATCH_OPTIONS.indexOf(state.batch), { silent: true });
    ui.bytes.set(state.bytes, { silent: true });
  }

  /** Snap any value to the nearest allowed option, so sliders always show a real position. */
  function snap(p) {
    const out = { ...p };
    out.L = L_OPTIONS[nearestIndex(L_OPTIONS, p.L)];
    out.kv = KV_OPTIONS[nearestIndex(KV_OPTIONS, p.kv)];
    out.dh = DH_OPTIONS[nearestIndex(DH_OPTIONS, p.dh)];
    out.T = T_OPTIONS[nearestIndex(T_OPTIONS, p.T)];
    out.batch = BATCH_OPTIONS[nearestIndex(BATCH_OPTIONS, p.batch)];
    out.bytes = BYTES_OPTIONS.includes(p.bytes) ? p.bytes : 2;
    return out;
  }

  function set(p, { sync = true } = {}) {
    Object.assign(state, snap({ ...pick(), ...p }));
    if (sync) syncControls();
    renderOutputs();
  }

  function render() {
    const sl = (key, label, options, format) => slider({
      label, min: 0, max: options.length - 1, step: 1, value: options.indexOf(state[key]),
      format: (i) => format(options[i]),
      onInput: (i) => set({ [key]: options[i] }, { sync: false }),
    });
    const bytes = segmented({
      label: tr('ch14-mem-bytes'),
      options: BYTES_OPTIONS.map((b) => ({ value: b, label: tr(`ch14-mem-bytes-${b}`) })),
      value: state.bytes,
      onChange: (v) => set({ bytes: v }, { sync: false }),
    });
    ui = {
      L: sl('L', tr('ch14-mem-L'), L_OPTIONS, int),
      kv: sl('kv', tr('ch14-mem-kv'), KV_OPTIONS, int),
      dh: sl('dh', tr('ch14-mem-dh'), DH_OPTIONS, int),
      T: sl('T', tr('ch14-mem-T'), T_OPTIONS, int),
      batch: sl('batch', tr('ch14-mem-batch'), BATCH_OPTIONS, int),
      bytes,
      out: h('div', { class: 'c14-mem-out' }),
      formula: h('p', { class: 'c14-mem-formula' }),
      source: h('p', { class: 'c14-mem-source' }),
      status: h('p', { class: 'visually-hidden', 'aria-live': 'polite' }),
    };
    const presetBtn = (id) => button({ label: tr(`ch14-mem-preset-${id}`), onClick: () => set(presets[id]) });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch14-mem-title') }),
      h('div', { class: 'widget-row c14-presets' }, presetBtn('demo'), presetBtn('llama7'), presetBtn('llama3')),
      ui.source,
      h('div', { class: 'widget-controls c14-mem-sliders' }, ui.L.el, ui.kv.el, ui.dh.el, ui.T.el, ui.batch.el, bytes.el),
      ui.out,
      ui.formula,
      ui.status,
      h('p', { class: 'widget-caption', text: tr('ch14-mem-caption') }));
    syncControls();
    renderOutputs();
  }

  render();
  onLangChange(() => render());
  return {
    state,
    host,
    set: (p) => set(p),
    results,
    currentPreset,
    preset: (id) => set(presets[id]),
    presets,
  };
}
