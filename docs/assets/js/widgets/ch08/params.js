// Widget ch08-params: how many numbers a transformer has, counted by formula, part by part.
// The sliders and switches describe a model; countParams() (params-core.js) adds up its parts. For models small enough
// to build in the browser, the engine builds the same model and counts its own tensors, and the widget shows both.

import { h, parseTypedNumber } from '../../ui/util.js';
import { t, getLang, onLangChange } from '../../ui/i18n.js';
import { slider, segmented, toggle, button } from '../../ui/controls.js';
import { GPT, ARCH } from '../../engine/index.js';
import { TOY_SIZES } from '../../model/toy-model.js';
import S from '../../i18n/ch08.js';
import {
  PARTS, countParams, engineCount, problem, normalize, headOptions, kvOptions, int, approx, GPT2_SMALL, LLAMA_7B,
} from './params-core.js';

const tr = (k, v) => t(S, k, v);

export const D_OPTIONS = [4, 16, 32, 64, 128, 256, 512, 768, 1024, 2048, 3072, 4096, 5120, 8192, 12288];
export const L_OPTIONS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 60, 80, 96];
export const V_OPTIONS = [6, 256, 576, 1000, 8000, 32000, 50257, 100000, 128000, 256000];
export const T_OPTIONS = [4, 32, 128, 512, 1024, 2048, 4096, 8192, 32768, 131072];
export const RATIOS = [1, 2, 8 / 3, 3, 4, 6, 8];
/** Build and count with the engine only up to this many numbers: a slider drag must stay smooth on a phone. */
export const ENGINE_LIMIT = 1_500_000;
const BYTES = 2; // 16-bit numbers

const nearest = (options, v) => options.reduce((best, o, i) => (Math.abs(o - v) < Math.abs(options[best] - v) ? i : best), 0);
const ratioText = (r) => (Math.abs(r - 8 / 3) < 1e-9 ? '8/3' : String(Math.round(r * 100) / 100));
const shareText = (p) => (p === 0 ? '0%' : p < 0.05 ? '<0.1%' : `${p >= 10 ? p.toFixed(0) : p.toFixed(1)}%`);
const bytesText = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${(n / 1e3).toFixed(0)} KB`);

/** The state the widget keeps: engine-named fields plus the hidden width as a multiple of d. */
function fromConfig(c) {
  const n = normalize(c);
  return { ...n, ratio: n.mlpHidden / n.dModel };
}
const toConfig = (s) => {
  const { ratio, ...rest } = s;
  return { ...rest, mlpHidden: Math.max(1, Math.round(ratio * s.dModel)) };
};

export function mountParams(host, { demo = null, onChange } = {}) {
  const PRESETS = {
    toy: { ...ARCH.modern, ...TOY_SIZES, positions: 'rope', mlp: 'swiglu', nKVHeads: TOY_SIZES.nKVHeads },
    gpt2: GPT2_SMALL,
    llama: LLAMA_7B,
  };
  let state = fromConfig({ ...PRESETS.gpt2 });
  let demoConfig = demo;
  let ui = null;
  let checkTimer = 0;

  const cfg = () => toConfig(state);

  // ---- keeping the choices consistent ----
  function clamp() {
    const hs = headOptions(state.dModel, state.positions);
    if (!hs.includes(state.nHeads)) state.nHeads = hs[nearest(hs, state.nHeads)];
    const ks = kvOptions(state.nHeads);
    if (!ks.includes(state.nKVHeads)) state.nKVHeads = ks[nearest(ks, state.nKVHeads)];
  }

  function ratioOptions() {
    const list = RATIOS.map((r) => ({ r, custom: false }));
    if (!RATIOS.some((r) => Math.abs(r - state.ratio) < 1e-9)) list.push({ r: state.ratio, custom: true });
    return list.sort((a, b) => a.r - b.r);
  }

  // ---- the numbers ----
  function result() {
    const bad = problem(cfg());
    if (bad) return null;
    return countParams(cfg());
  }

  function partRows(r) {
    const c = r.cfg;
    const d = c.dModel, L = c.nLayers;
    const biasA = c.bias ? tr('ch08-pa-with-bias') : '';
    const kvText = c.nKVHeads === c.nHeads ? '' : tr('ch08-pa-kv-note', { kv: c.nKVHeads, h: c.nHeads });
    const norm = c.norm === 'layernorm' ? 'LayerNorm' : 'RMSNorm';
    return [
      {
        id: 'embeddings', n: r.parts.embeddings,
        formula: c.positions === 'learned'
          ? tr('ch08-pa-f-emb-learned', { V: int(c.vocabSize), d: int(d), T: int(c.contextLength), a: int(r.tokenTable), b: int(r.positions) })
          : tr('ch08-pa-f-emb', { V: int(c.vocabSize), d: int(d), a: int(r.tokenTable), pos: c.positions === 'none' ? '' : tr(`ch08-pa-no-table-${c.positions}`) }),
      },
      {
        id: 'attention', n: r.parts.attention,
        formula: tr('ch08-pa-f-attn', { L: int(L), per: int(r.perBlock.attention), kv: kvText, bias: biasA }),
      },
      {
        id: 'mlp', n: r.parts.mlp,
        formula: tr('ch08-pa-f-mlp', { L: int(L), per: int(r.perBlock.mlp), m: r.mlpParts.count, d: int(d), f: int(c.mlpHidden), bias: biasA }),
      },
      {
        id: 'norms', n: r.parts.norms,
        formula: tr(c.normPlacement === 'pre' ? 'ch08-pa-f-norms-pre' : 'ch08-pa-f-norms-post', { n: 2 * L, m: 2 * L + 1, one: int(r.normOne), norm, total: int(r.parts.norms) }),
      },
      {
        id: 'output', n: r.parts.output,
        formula: c.tieEmbeddings ? tr('ch08-pa-f-out-tied') : tr('ch08-pa-f-out', { V: int(c.vocabSize), d: int(d) }),
      },
    ];
  }

  /** Which of the named models the sliders show right now, or null. */
  function current() {
    return ['toy', 'demo', 'gpt2', 'llama'].find((id) => matchesPreset(id)) || null;
  }

  function note(r) {
    const id = current();
    if (id === 'gpt2') return tr('ch08-pa-note-gpt2', { n: int(r.total) });
    if (id === 'llama') return tr('ch08-pa-note-llama', { n: int(r.total) });
    if (id === 'toy') return tr('ch08-pa-note-toy');
    if (id === 'demo') return tr('ch08-pa-note-demo');
    return '';
  }
  function matches(p) {
    const a = normalize(p), b = cfg();
    return ['vocabSize', 'contextLength', 'dModel', 'nLayers', 'nHeads', 'nKVHeads', 'mlpHidden', 'mlp', 'norm', 'normPlacement', 'positions', 'tieEmbeddings', 'bias'].every((k) => a[k] === b[k]);
  }

  // ---- drawing ----
  function renderResult() {
    const r = result();
    ui.result.dataset.ok = r ? 'true' : 'false';
    if (!r) { ui.total.textContent = '—'; return; }
    ui.total.textContent = int(r.total);
    ui.approx.textContent = tr('ch08-pa-approx', { approx: approx(r.total, getLang()), bytes: bytesText(r.total * BYTES) });
    ui.note.textContent = note(r);
    ui.note.hidden = !ui.note.textContent;
    const rows = partRows(r);
    // the segments carry no tooltip: the same names, counts and shares are in the list below, and in the picture's label
    ui.stack.setAttribute('aria-label', `${tr('ch08-pa-stack-label')}: ${rows.filter((x) => x.n > 0).map((x) => `${tr(`ch08-pa-${x.id}`)} ${shareText((x.n / r.total) * 100)}`).join(', ')}`);
    ui.stack.replaceChildren(...rows.filter((x) => x.n > 0).map((x) => h('span', {
      class: ['ch08-pa-seg', `ch08-pa-${x.id}`], style: { width: `${(x.n / r.total) * 100}%` }, 'aria-hidden': 'true',
    })));
    ui.parts.replaceChildren(...rows.map((x) => {
      const share = (x.n / r.total) * 100;
      return h('li', { class: 'ch08-pa-part', 'data-part': x.id, 'data-n': String(x.n) },
        h('div', { class: 'ch08-pa-part-head' },
          h('span', { class: ['ch08-pa-swatch', `ch08-pa-${x.id}`], 'aria-hidden': 'true' }),
          h('span', { class: 'ch08-pa-part-name', text: tr(`ch08-pa-${x.id}`) }),
          h('span', { class: 'ch08-pa-part-n', text: int(x.n) }),
          h('span', { class: 'ch08-pa-part-share', text: shareText(share) })),
        h('div', { class: 'ch08-pa-formula', text: x.formula }));
    }));
    scheduleEngineCheck(r);
  }

  function scheduleEngineCheck(r) {
    clearTimeout(checkTimer);
    ui.check.dataset.state = 'pending';
    if (r.total > ENGINE_LIMIT) {
      ui.check.dataset.state = 'skipped';
      ui.check.textContent = tr('ch08-pa-check-big', { limit: int(ENGINE_LIMIT) });
      return;
    }
    ui.check.textContent = tr('ch08-pa-check-wait');
    checkTimer = setTimeout(() => {
      const mine = result();
      if (!mine) return;
      const real = engineCount(GPT, cfg());
      const same = real === mine.total;
      ui.check.dataset.state = same ? 'equal' : 'different';
      ui.check.textContent = tr(same ? 'ch08-pa-check-equal' : 'ch08-pa-check-diff', { n: int(real), formula: int(mine.total) });
    }, 220);
  }

  function syncControls() {
    clamp();
    const hs = headOptions(state.dModel, state.positions), ks = kvOptions(state.nHeads), rs = ratioOptions();
    ui.d.set(D_OPTIONS.indexOf(state.dModel), { silent: true });
    ui.L.set(L_OPTIONS.indexOf(state.nLayers), { silent: true });
    ui.h.setRange(0, hs.length - 1, 1); ui.h.set(hs.indexOf(state.nHeads), { silent: true });
    ui.kv.setRange(0, ks.length - 1, 1); ui.kv.set(ks.indexOf(state.nKVHeads), { silent: true });
    ui.f.setRange(0, rs.length - 1, 1); ui.f.set(rs.findIndex((x) => Math.abs(x.r - state.ratio) < 1e-9), { silent: true });
    ui.V.set(V_OPTIONS.indexOf(state.vocabSize), { silent: true });
    ui.T.set(T_OPTIONS.indexOf(state.contextLength), { silent: true });
    ui.mlp.set(state.mlp, { silent: true });
    ui.norm.set(state.norm, { silent: true });
    ui.place.set(state.normPlacement, { silent: true });
    ui.pos.set(state.positions, { silent: true });
    ui.bias.set(state.bias, { silent: true });
    ui.tie.set(state.tieEmbeddings, { silent: true });
    ui.root.querySelectorAll('[data-preset]').forEach((b) => b.setAttribute('aria-pressed', String(!!matchesPreset(b.dataset.preset))));
    // the context length only counts with learned positions: say so
    ui.T.el.dataset.unused = String(state.positions !== 'learned');
  }

  function matchesPreset(id) {
    const p = id === 'demo' ? demoConfig : PRESETS[id];
    return p && matches(p);
  }

  function refresh({ sync = true } = {}) {
    if (sync) syncControls();
    renderResult();
    onChange?.(state);
  }

  function edit(fn) { fn(); refresh(); }

  function applyPreset(id) {
    const p = id === 'demo' ? demoConfig : PRESETS[id];
    if (!p) return;
    state = fromConfig(p);
    refresh();
  }

  // ---- building the widget ----
  function render() {
    const hs = () => headOptions(state.dModel, state.positions), ks = () => kvOptions(state.nHeads), rs = () => ratioOptions();
    ui = {
      d: slider({
        label: tr('ch08-pa-d'), min: 0, max: D_OPTIONS.length - 1, step: 1, value: D_OPTIONS.indexOf(state.dModel), format: (i) => int(D_OPTIONS[i]),
        onInput: (i) => edit(() => { state.dModel = D_OPTIONS[i]; }),
      }),
      L: slider({
        label: tr('ch08-pa-L'), min: 0, max: L_OPTIONS.length - 1, step: 1, value: L_OPTIONS.indexOf(state.nLayers), format: (i) => int(L_OPTIONS[i]),
        onInput: (i) => edit(() => { state.nLayers = L_OPTIONS[i]; }),
      }),
      h: slider({
        label: tr('ch08-pa-h'), min: 0, max: Math.max(0, hs().length - 1), step: 1, value: Math.max(0, hs().indexOf(state.nHeads)), format: (i) => int(hs()[i] ?? state.nHeads),
        onInput: (i) => edit(() => { state.nHeads = hs()[i]; }),
      }),
      kv: slider({
        label: tr('ch08-pa-kv'), min: 0, max: Math.max(0, ks().length - 1), step: 1, value: Math.max(0, ks().indexOf(state.nKVHeads)), format: (i) => int(ks()[i] ?? state.nKVHeads),
        onInput: (i) => edit(() => { state.nKVHeads = ks()[i]; }),
      }),
      f: slider({
        label: tr('ch08-pa-f'), min: 0, max: rs().length - 1, step: 1, value: Math.max(0, rs().findIndex((x) => Math.abs(x.r - state.ratio) < 1e-9)),
        format: (i) => { const o = rs()[i]; return o ? `${int(Math.round(o.r * state.dModel))} (${ratioText(o.r)} × d)` : ''; },
        onInput: (i) => edit(() => { state.ratio = rs()[i].r; }),
      }),
      V: slider({
        label: tr('ch08-pa-V'), min: 0, max: V_OPTIONS.length - 1, step: 1, value: V_OPTIONS.indexOf(state.vocabSize), format: (i) => int(V_OPTIONS[i]),
        onInput: (i) => edit(() => { state.vocabSize = V_OPTIONS[i]; }),
      }),
      T: slider({
        label: tr('ch08-pa-T'), min: 0, max: T_OPTIONS.length - 1, step: 1, value: T_OPTIONS.indexOf(state.contextLength), format: (i) => int(T_OPTIONS[i]),
        onInput: (i) => edit(() => { state.contextLength = T_OPTIONS[i]; }),
      }),
      mlp: segmented({
        label: tr('ch08-pa-mlp'), options: [{ value: 'relu', label: 'ReLU' }, { value: 'gelu', label: 'GELU' }, { value: 'swiglu', label: 'SwiGLU' }], value: state.mlp,
        onChange: (v) => edit(() => { state.mlp = v; }),
      }),
      norm: segmented({
        label: tr('ch08-pa-norm'), options: [{ value: 'layernorm', label: 'LayerNorm' }, { value: 'rmsnorm', label: 'RMSNorm' }], value: state.norm,
        onChange: (v) => edit(() => { state.norm = v; }),
      }),
      place: segmented({
        label: tr('ch08-pa-place'), options: [{ value: 'pre', label: tr('ch08-pa-pre') }, { value: 'post', label: tr('ch08-pa-post') }], value: state.normPlacement,
        onChange: (v) => edit(() => { state.normPlacement = v; }),
      }),
      pos: segmented({
        label: tr('ch08-pa-pos'),
        options: [{ value: 'learned', label: tr('ch08-pa-pos-learned') }, { value: 'sinusoidal', label: tr('ch08-pa-pos-sin') }, { value: 'rope', label: 'RoPE' }, { value: 'none', label: tr('ch08-pa-pos-none') }],
        value: state.positions, onChange: (v) => edit(() => { state.positions = v; }),
      }),
      bias: toggle({ label: tr('ch08-pa-bias'), checked: state.bias, onChange: (v) => edit(() => { state.bias = v; }) }),
      tie: toggle({ label: tr('ch08-pa-tie'), checked: state.tieEmbeddings, onChange: (v) => edit(() => { state.tieEmbeddings = v; }) }),
    };
    ui.total = h('span', { class: 'ch08-pa-total', 'aria-live': 'polite' });
    ui.approx = h('span', { class: 'ch08-pa-approx' });
    ui.note = h('p', { class: 'ch08-pa-note', hidden: true });
    ui.stack = h('div', { class: 'ch08-pa-stack', role: 'img', 'aria-label': tr('ch08-pa-stack-label') });
    ui.parts = h('ol', { class: 'ch08-pa-parts' });
    ui.check = h('p', { class: 'ch08-pa-check', 'aria-live': 'polite' });
    ui.result = h('div', { class: 'ch08-pa-result' },
      h('div', { class: 'ch08-pa-headline' }, h('span', { class: 'ch08-pa-total-label', text: tr('ch08-pa-total') }), ui.total, ui.approx),
      ui.note, ui.stack, ui.parts, ui.check);

    const presetButton = (id, label) => {
      const b = button({ label, onClick: () => applyPreset(id) });
      b.dataset.preset = id;
      return b;
    };
    ui.demoBtn = presetButton('demo', tr('ch08-pa-preset-demo'));
    // why the demo-model preset is off is written next to the buttons, not only in a tooltip
    ui.demoWait = h('p', { class: 'widget-caption ch08-pa-wait', id: 'ch08-pa-wait', text: tr('ch08-pa-preset-wait'), hidden: !!demoConfig });
    if (!demoConfig) { ui.demoBtn.disabled = true; ui.demoBtn.setAttribute('aria-describedby', 'ch08-pa-wait'); }
    ui.root = h('div', { class: 'ch08-pa' },
      h('h3', { class: 'widget-title', text: tr('ch08-pa-title') }),
      h('div', { class: 'widget-row ch08-pa-presets', role: 'group', 'aria-label': tr('ch08-pa-presets') },
        h('span', { class: 'ctl-label', text: tr('ch08-pa-presets') }),
        presetButton('toy', tr('ch08-pa-preset-toy')), ui.demoBtn, presetButton('gpt2', tr('ch08-pa-preset-gpt2')), presetButton('llama', tr('ch08-pa-preset-llama'))),
      ui.demoWait,
      h('div', { class: 'widget-controls ch08-pa-sizes' }, ui.d.el, ui.L.el, ui.h.el, ui.kv.el, ui.f.el, ui.V.el, ui.T.el),
      h('div', { class: 'widget-controls ch08-pa-design' }, ui.mlp.el, ui.norm.el, ui.place.el, ui.pos.el, ui.bias.el, ui.tie.el),
      ui.result,
      h('p', { class: 'widget-caption', text: tr('ch08-pa-caption') }));
    host.replaceChildren(ui.root);
    refresh();
  }

  render();
  onLangChange(() => render());

  return {
    get state() { return state; },
    config: cfg,
    result,
    setDemo(config) {
      demoConfig = config;
      if (ui?.demoBtn) { ui.demoBtn.disabled = false; ui.demoBtn.removeAttribute('aria-describedby'); ui.demoWait.hidden = true; }
    },
    preset: applyPreset,
    set(patch) { state = fromConfig({ ...cfg(), ...patch }); refresh(); },
    /** The formula's count and the engine's, for one setting (does not touch the widget). */
    compare(config) { return { formula: countParams(config).total, engine: engineCount(GPT, config) }; },
    engineCheckText: () => ui.check.textContent,
    engineCheckState: () => ui.check.dataset.state,
    parts: () => Array.from(ui.parts.children).map((li) => ({ id: li.dataset.part, n: Number(li.dataset.n) })),
    total: () => parseTypedNumber(ui.total.textContent), // "124 439 808" with narrow spaces
  };
}

export { PARTS };
