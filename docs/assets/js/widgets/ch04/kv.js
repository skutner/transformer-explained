// Widget: multi-head, grouped-query and multi-query attention side by side.
// A toggle chooses how many key/value heads the query heads share; sliders choose the model size; the diagram shows
// which query heads read which key/value head, and a table counts the attention parameters and the numbers the
// KV cache keeps per token. Everything is computed by the formulas of counts.js, which __check compares with the engine.

import { slider, segmented, button } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { svg, box, dot, label, line, g, mountDiagram } from '../../ui/svg.js';
import S from '../../i18n/ch04.js';
import { rich, setRich } from '../ch03/rich.js';
import { keepFocus } from '../ch01/a11y.js';
import {
  BIG, EXAMPLE_TOKENS, BYTES_PER_NUMBER, D_OPTIONS, L_OPTIONS, headOptions, kvOptions, attnParams, attnParamsPerLayer, kvPerToken, kvBytes, variantOf, bytesText, int,
} from './counts.js';

const tr = (k, v) => t(S, k, v);

const nearestIndex = (options, v) => {
  let best = 0;
  options.forEach((o, i) => { if (Math.abs(o - v) < Math.abs(options[best] - v)) best = i; });
  return best;
};

/** The default number of key/value heads for GQA with h heads: groups of 8 query heads when possible (at least 2 key/value heads). */
const defaultGqa = (h) => Math.max(2, Math.min(h / 2, Math.round(h / 8)));

export function mountKV(host, { demo = null } = {}) {
  const state = { d: BIG.d, h: BIG.h, kv: 8, L: BIG.L, gqa: 8, demo };
  state.gqa = state.kv;
  let diagram = null;
  let ui = null;

  const model = () => ({ d: state.d, h: state.h, kv: state.kv, L: state.L });
  const variant = () => variantOf(state.h, state.kv);

  function clampAll() {
    const hs = headOptions(state.d);
    if (!hs.includes(state.h)) state.h = hs[nearestIndex(hs, state.h)];
    const ks = kvOptions(state.h);
    if (!ks.includes(state.kv)) state.kv = ks[nearestIndex(ks, state.kv)];
    if (state.kv > 1 && state.kv < state.h) state.gqa = state.kv;
    if (!ks.includes(state.gqa) || state.gqa === 1 || state.gqa === state.h) state.gqa = defaultGqa(state.h);
  }

  /** After the width or the number of heads changed, keep the chosen kind of attention (MHA, GQA or MQA). */
  function keepVariant(kind) {
    const hs = headOptions(state.d);
    if (!hs.includes(state.h)) state.h = hs[nearestIndex(hs, state.h)];
    const ks = kvOptions(state.h);
    if (!ks.includes(state.gqa) || state.gqa === 1 || state.gqa === state.h) state.gqa = defaultGqa(state.h);
    state.kv = kind === 'mha' ? state.h : kind === 'mqa' ? 1 : state.gqa;
  }

  // ----- diagram -----
  function build(width) {
    const { h: H, kv } = state;
    const gSize = H / kv;
    const W = Math.max(280, Math.min(width, 720));
    const pad = 8, gap = 10, minGroup = 120;
    const nG = Math.max(1, Math.min(kv, 4, Math.floor((W - 2 * pad + gap) / (minGroup + gap))));
    const groupW = Math.min(170, (W - 2 * pad - (nG - 1) * gap) / nG);
    const used = nG * groupW + (nG - 1) * gap;
    const x0 = (W - used) / 2;
    const dotsPer = Math.max(1, Math.min(gSize, 4, Math.floor(groupW / 34)));
    const hasMoreDots = gSize > dotsPer;
    const yQ = 52, yKV = 128, hKV = 34, yLab = 184;
    const cappedGroups = kv > nG, cappedDots = hasMoreDots;
    const H_SVG = 270;
    const root = svg(W, H_SVG, {
      label: tr('ch04-kv-diagram-label', { h: H, kv, g: gSize }),
    });
    root.append(label(pad, 12, tr('ch04-kv-q-head', { h: H }), { anchor: 'start', size: 13, weight: 650 }));
    for (let j = 0; j < nG; j++) {
      const gx = x0 + j * (groupW + gap);
      const cx = gx + groupW / 2;
      const first = j * gSize, last = (j + 1) * gSize - 1;
      // the query heads of this group
      const dotW = groupW / dotsPer;
      for (let m = 0; m < dotsPer; m++) {
        const px = gx + dotW * (m + 0.5);
        const isMore = hasMoreDots && m === dotsPer - 1;
        root.append(line(px, yQ + 15, cx, yKV, { class: 'dline c4-link', 'stroke-width': 1.75 }));
        root.append(dot(px, yQ, 15, { kind: 'query', text: isMore ? '…' : String(first + m), size: 12 }));
      }
      // its key head and value head
      const bw = (groupW - 6) / 2;
      root.append(box(gx, yKV, bw, hKV, { kind: 'key', text: `K${j}`, size: 13, rx: 7 }));
      root.append(box(gx + bw + 6, yKV, bw, hKV, { kind: 'value', text: `V${j}`, size: 13, rx: 7 }));
      root.append(label(cx, yLab, first === last ? tr('ch04-kv-one-head', { a: first }) : tr('ch04-kv-heads', { a: first, b: last }), { size: 12, weight: 500, cls: 'dtext-sub' }));
    }
    root.append(label(pad, 214, tr('ch04-kv-kv-head', { kv }), { anchor: 'start', size: 13, weight: 650 }));
    let noteY = 238;
    if (cappedGroups) { root.append(label(pad, noteY, tr('ch04-kv-cap-groups', { n: nG, kv }), { anchor: 'start', size: 13, cls: 'dtext-sub' })); noteY += 18; }
    if (cappedDots) { root.append(label(pad, noteY, tr('ch04-kv-cap-dots', { n: dotsPer - 1, g: gSize }), { anchor: 'start', size: 13, cls: 'dtext-sub' })); }
    return root;
  }

  // ----- table -----
  function columns() {
    const { h: H } = state;
    return [
      { id: 'mha', kv: H, name: tr('ch04-kv-mha') },
      { id: 'gqa', kv: state.gqa, name: tr('ch04-kv-gqa') },
      { id: 'mqa', kv: 1, name: tr('ch04-kv-mqa') },
    ];
  }

  function renderTable() {
    const cols = columns();
    const m = (c) => ({ d: state.d, h: state.h, kv: c.kv, L: state.L });
    const perToken = (c) => kvPerToken(m(c));
    const full = perToken(cols[0]);
    const rows = [
      ['kv', tr('ch04-kv-row-kv'), (c) => int(c.kv)],
      ['params', tr('ch04-kv-row-params'), (c) => int(attnParams(m(c)))],
      ['per-token', tr('ch04-kv-row-per-token'), (c) => int(perToken(c))],
      ['bytes', tr('ch04-kv-row-bytes'), (c) => bytesText(kvBytes(m(c), 1, BYTES_PER_NUMBER), tr('ch04-unit-bytes'))],
      ['long', tr('ch04-kv-row-long', { n: int(EXAMPLE_TOKENS) }), (c) => bytesText(kvBytes(m(c), EXAMPLE_TOKENS, BYTES_PER_NUMBER), tr('ch04-unit-bytes'))],
      ['saving', tr('ch04-kv-row-saving'), (c) => (c.kv === state.h ? '–' : `${Math.round((1 - perToken(c) / full) * 100)}%`)],
    ];
    const long = { mha: tr('ch04-kv-mha-long'), gqa: tr('ch04-kv-gqa-long'), mqa: tr('ch04-kv-mqa-long') };
    const cards = cols.map((c) => {
      const current = c.id === variant();
      return h('div', { class: ['c4-kv-card', current && 'is-current'], 'data-kind': c.id, 'aria-current': current ? 'true' : null },
        h('h4', { class: 'c4-kv-card-title' }, h('span', { text: long[c.id] }), current ? h('span', { class: 'c4-kv-badge', text: tr('ch04-kv-current') }) : null),
        h('dl', { class: 'c4-kv-dl' }, ...rows.map(([key, name, f]) => h('div', { class: 'c4-kv-row' }, h('dt', { text: name }), h('dd', { 'data-row': key, text: f(c) })))));
    });
    ui.table.replaceChildren(h('div', { class: 'c4-kv-cards', role: 'group', 'aria-label': tr('ch04-kv-table-label') }, ...cards));
  }

  // ----- status line -----
  function renderStatus() {
    const { d, h: H, kv, L } = state;
    const key = { mha: 'ch04-kv-status-mha', gqa: 'ch04-kv-status-gqa', mqa: 'ch04-kv-status-mqa' }[variant()];
    setRich(ui.status, tr(key, { h: H, kv, g: H / kv, dh: d / H, per: int(kvPerToken({ d, h: H, kv, L })), layer: int(attnParamsPerLayer({ d, h: H, kv })) }));
  }

  function syncControls() {
    const hs = headOptions(state.d), ks = kvOptions(state.h);
    ui.d.set(D_OPTIONS.indexOf(state.d), { silent: true });
    ui.h.setRange(0, hs.length - 1, 1); ui.h.set(hs.indexOf(state.h), { silent: true });
    ui.kv.setRange(0, ks.length - 1, 1); ui.kv.set(ks.indexOf(state.kv), { silent: true });
    ui.L.set(L_OPTIONS.indexOf(state.L), { silent: true });
    ui.mode.set(variant(), { silent: true });
  }

  function refresh({ sync = true } = {}) {
    clampAll();
    if (sync) syncControls();
    renderStatus();
    renderTable();
    if (!diagram) diagram = mountDiagram(ui.diagram, build); else diagram.rebuild();
    host.dataset.variant = variant();
  }

  function setVariant(v) {
    if (v === 'mha') state.kv = state.h;
    else if (v === 'mqa') state.kv = 1;
    else state.kv = state.gqa;
    refresh();
  }

  function applyPreset(p) {
    Object.assign(state, p);
    state.gqa = p.kv > 1 && p.kv < p.h ? p.kv : defaultGqa(p.h);
    refresh();
  }

  function render() {
    const hs = () => headOptions(state.d), ks = () => kvOptions(state.h);
    const sliders = {
      d: slider({
        label: tr('ch04-kv-d'), min: 0, max: D_OPTIONS.length - 1, step: 1, value: D_OPTIONS.indexOf(state.d),
        format: (i) => int(D_OPTIONS[i]),
        onInput: (i) => { const kind = variant(); state.d = D_OPTIONS[i]; keepVariant(kind); refresh(); },
      }),
      h: slider({
        label: tr('ch04-kv-h'), min: 0, max: hs().length - 1, step: 1, value: hs().indexOf(state.h),
        format: (i) => int(hs()[i] ?? state.h),
        onInput: (i) => { const kind = variant(); state.h = hs()[i]; keepVariant(kind); refresh(); },
      }),
      kv: slider({
        label: tr('ch04-kv-kvh'), min: 0, max: ks().length - 1, step: 1, value: ks().indexOf(state.kv),
        format: (i) => int(ks()[i] ?? state.kv),
        onInput: (i) => { state.kv = ks()[i]; refresh(); },
      }),
      L: slider({
        label: tr('ch04-kv-L'), min: 0, max: L_OPTIONS.length - 1, step: 1, value: L_OPTIONS.indexOf(state.L),
        format: (i) => int(L_OPTIONS[i]),
        onInput: (i) => { state.L = L_OPTIONS[i]; refresh(); },
      }),
    };
    const mode = segmented({
      label: tr('ch04-kv-mode'),
      options: [{ value: 'mha', label: tr('ch04-kv-mha') }, { value: 'gqa', label: tr('ch04-kv-gqa') }, { value: 'mqa', label: tr('ch04-kv-mqa') }],
      value: variant(),
      onChange: (v) => setVariant(v),
    });
    setRich(sliders.kv.el.querySelector('.ctl-label'), tr('ch04-kv-kvh')); // h_kv with a real subscript
    const demoBtn = button({ label: tr('ch04-kv-preset-demo'), onClick: () => state.demo && applyPreset(state.demo) });
    if (!state.demo) { demoBtn.disabled = true; demoBtn.title = tr('ch04-kv-preset-wait'); }
    const bigBtn = button({ label: tr('ch04-kv-preset-big'), onClick: () => applyPreset({ ...BIG, kv: 8 }) });
    ui = {
      ...sliders, mode, demoBtn,
      status: h('p', { class: 'c4-kv-status', 'aria-live': 'polite' }),
      diagram: h('div', { class: 'c4-kv-diagram' }),
      table: h('div', { class: 'c4-kv-table-host' }),
    };
    diagram = null;
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch04-kv-title') }),
      h('div', { class: 'widget-row c4-kv-top' }, mode.el, h('div', { class: 'widget-row c4-presets' }, demoBtn, bigBtn)),
      h('div', { class: 'widget-controls c4-kv-sliders' }, sliders.d.el, sliders.h.el, sliders.kv.el, sliders.L.el),
      ui.status, ui.diagram, ui.table,
      h('p', { class: 'widget-caption', text: tr('ch04-kv-caption', { b: BYTES_PER_NUMBER }) }),
      h('p', { class: 'widget-caption c4-formulas' },
        h('span', {}, ...rich(tr('ch04-kv-formula-params'))), h('br'),
        h('span', {}, ...rich(tr('ch04-kv-formula-kv')))));
    refresh();
  }

  render();
  onLangChange(() => { diagram?.stop(); diagram = null; keepFocus(host, render); });
  return {
    state,
    model,
    variant,
    setDemo(config) { state.demo = config; if (ui?.demoBtn) { ui.demoBtn.disabled = false; ui.demoBtn.title = ''; } },
    set(p) { applyPreset({ ...model(), ...p }); },
    setVariant,
    columns,
  };
}
