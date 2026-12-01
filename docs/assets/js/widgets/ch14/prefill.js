// Widget: prefill against decode, measured on this device with the demo model (timing.js). The table is drawn at once with
// dashes and filled in when the measurement ends, so the page does not jump. The measurement starts when the widget scrolls into
// view (or when the button is pressed) and not before: the page is already painted and no timer runs while it loads.

import { button } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch14.js';
import { measureModel, promptSizes } from './timing.js';
import { ms } from './counts.js';

const tr = (k, v) => t(S, k, v);

export function mountPrefill(host, { model, tok }) {
  const cfg = model.config;
  const sizes = promptSizes(cfg.contextLength);
  const ids = tok.encode('The cat sat on the mat.');
  const state = { rows: null, running: false, done: 0 };
  let ui = null;
  let observer = null;

  function renderTable() {
    const rows = sizes.map((T) => {
      const r = state.rows?.find((x) => x.T === T);
      const cell = (key, v) => h('td', { 'data-col': key, text: r ? ms(v) : '–' });
      return h('tr', { 'data-T': String(T) },
        h('th', { scope: 'row', text: String(T) }),
        cell('prefill', r?.prefill),
        cell('per-token', r ? r.prefill / T : NaN),
        cell('one-by-one', r?.oneByOne),
        cell('last-step', r?.lastStep));
    });
    // The scroll box stays the same element while the rows fill in, so its sideways-scroll hint is not rebuilt at every step.
    ui.scroll.replaceChildren(
      h('table', { class: 'c14-pf-table' },
        h('caption', { class: 'visually-hidden', text: tr('ch14-pf-table-label') }),
        h('thead', {}, h('tr', {},
          h('th', { scope: 'col', text: tr('ch14-pf-col-T') }),
          h('th', { scope: 'col', text: tr('ch14-pf-col-prefill') }),
          h('th', { scope: 'col', text: tr('ch14-pf-col-per-token') }),
          h('th', { scope: 'col', text: tr('ch14-pf-col-one-by-one') }),
          h('th', { scope: 'col', text: tr('ch14-pf-col-last-step') }))),
        h('tbody', {}, rows)));
  }

  function renderStatus() {
    const key = state.running ? 'ch14-pf-status-running' : state.rows ? 'ch14-pf-status-done' : 'ch14-pf-status-idle';
    ui.status.textContent = tr(key, { done: state.done, n: sizes.length });
    ui.run.disabled = state.running;
    host.dataset.state = state.running ? 'running' : state.rows ? 'done' : 'idle';
  }

  async function measure() {
    if (state.running) return state.rows;
    state.running = true;
    state.done = 0;
    renderStatus();
    try {
      const rows = await measureModel(model, ids, {
        sizes,
        onProgress: (partial) => { state.rows = partial; state.done = partial.length; renderTable(); renderStatus(); },
      });
      state.rows = rows;
      state.done = rows.length;
    } finally {
      state.running = false;
      renderTable();
      renderStatus();
    }
    return state.rows;
  }

  function render() {
    observer?.disconnect();
    const run = button({ label: tr('ch14-pf-run'), variant: 'primary', icon: 'play', onClick: () => { measure(); } });
    ui = { run, status: h('p', { class: 'c14-status', role: 'status', 'aria-live': 'polite' }), table: h('div', { class: 'c14-pf-host' }) };
    ui.scroll = h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch14-pf-table-label') });
    ui.table.append(ui.scroll);
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch14-pf-title') }),
      h('div', { class: 'widget-row' }, run),
      ui.status,
      ui.table,
      h('p', { class: 'widget-caption', text: tr('ch14-pf-caption') }));
    renderTable();
    renderStatus();
    if (!state.rows && 'IntersectionObserver' in window) {
      observer = new IntersectionObserver((entries) => {
        if (entries.some((e) => e.isIntersecting) && !state.rows && !state.running) { observer.disconnect(); measure(); }
      }, { threshold: 0.3 });
      observer.observe(host);
    }
  }

  render();
  onLangChange(() => render());
  return { state, host, measure, get rows() { return state.rows; }, sizes };
}
