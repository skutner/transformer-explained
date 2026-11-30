// Widget 2 (data-widget="ch13-temperature"): one next-token distribution redrawn at five temperatures. A slider picks
// the temperature; the table lists all five so they can be compared. Entropy is in bits (see the text above it).

import { h } from '../../ui/util.js';
import { slider, segmented } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch13.js';
import { PROMPTS, TEMPERATURES, view } from './core.js';
import { createBars, prob, bits } from './bars.js';

const tr = (k, v) => t(S, k, v);

export function mountTemperature(host, ctx) {
  const { tok } = ctx;
  const state = { promptId: PROMPTS[0].id, index: 2 };
  let els = {}, bars, tempSlider, picker;

  const views = () => TEMPERATURES.map((T) => view(ctx.dists[state.promptId].logits, { temperature: T }));
  const fmtT = (T) => String(T);

  function refresh() {
    const all = views();
    const v = all[state.index];
    bars.update(v, {}, tok.vocab);
    els.readout.textContent = tr('ch13-te-readout', {
      T: fmtT(TEMPERATURES[state.index]), top: prob(v.rows[0].base), h: bits(v.entropyBase),
    });
    els.tbody.replaceChildren(...all.map((vv, i) => {
      const topTen = vv.rows.reduce((s, r) => s + r.base, 0);
      return h('tr', { class: i === state.index ? 'is-current' : null, 'aria-current': i === state.index ? 'true' : null },
        h('th', { scope: 'row', text: fmtT(TEMPERATURES[i]) }),
        h('td', { text: prob(vv.rows[0].base) }),
        h('td', { text: bits(vv.entropyBase) }),
        h('td', { text: prob(1 - topTen < 0 ? 0 : 1 - topTen) }));
    }));
  }

  function render() {
    bars = createBars();
    picker = segmented({
      label: tr('ch13-prompt-label'),
      options: PROMPTS.map((p) => ({ value: p.id, label: p.text })),
      value: state.promptId,
      onChange: (id) => { state.promptId = id; refresh(); },
    });
    tempSlider = slider({
      label: tr('ch13-te-slider'), min: 0, max: TEMPERATURES.length - 1, step: 1, value: state.index,
      format: (i) => `T = ${fmtT(TEMPERATURES[i])}`,
      onInput: (i) => { state.index = i; refresh(); },
    });
    els = {
      readout: h('p', { class: 'ch13-status', 'aria-live': 'polite' }),
      tbody: h('tbody'),
    };
    const table = h('table', { class: 'data-table ch13-table' },
      h('caption', { class: 'visually-hidden', text: tr('ch13-te-table-caption') }),
      h('thead', {}, h('tr', {},
        h('th', { scope: 'col', text: tr('ch13-te-col-t') }),
        h('th', { scope: 'col', text: tr('ch13-te-col-top') }),
        h('th', { scope: 'col', text: tr('ch13-te-col-h') }),
        h('th', { scope: 'col', text: tr('ch13-te-col-tail') }))),
      els.tbody);
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch13-te-title') }),
      h('div', { class: 'widget-controls' }, picker.el, tempSlider.el),
      h('div', { class: 'ctl-label ch13-bars-title', text: tr('ch13-te-bars') }),
      bars.el,
      els.readout,
      h('div', { class: 'scroll-x' }, table),
      h('p', { class: 'widget-caption', text: tr('ch13-te-caption', { max: Math.log2(ctx.V).toFixed(2) }) }));
    refresh();
  }

  render();
  onLangChange(render);
  return {
    state,
    pick(id) { picker.set(id); },
    setIndex(i) { tempSlider.set(i); },
    views,
    readout: () => els.readout.textContent,
  };
}
