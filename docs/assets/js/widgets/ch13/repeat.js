// Widget 4 (data-widget="ch13-repeat"): how much generated text repeats itself, measured on the demo model. It runs
// the same generations that the prose quotes (core.js: MEASURE), a few seconds of work in small steps, and starts
// only when the widget is near the screen (or when a script asks). Nothing here is typed in by hand.

import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch13.js';
import { makeTicker } from '../../model/yield.js';
import { MEASURE, N_NEW, measureJobs, runJobAsync, summarise } from './core.js';
import { runText } from './runtext.js';

const tr = (k, v) => t(S, k, v);
const percent = (x) => `${(x * 100).toFixed(0)}%`;
const ROW_LABEL = { greedy: 'ch13-rp-row-greedy', cold: 'ch13-rp-row-cold', plain: 'ch13-rp-row-plain', nucleus: 'ch13-rp-row-nucleus' };

export function mountRepeat(host, ctx) {
  const { model, tok } = ctx;
  const jobs = measureJobs();
  const results = [];
  const state = { started: false, finished: false };
  let els = {};
  let resolveDone, rejectDone;
  const done = new Promise((resolve, reject) => { resolveDone = resolve; rejectDone = reject; });

  function paint() {
    const sum = summarise(results);
    els.tbody.replaceChildren(...MEASURE.rows.map((row) => {
      const s = sum[row.id];
      const full = results.filter((r) => r.row === row.id).length === jobs.filter((j) => j.row === row.id).length;
      return h('tr', {},
        h('th', { scope: 'row', text: tr(ROW_LABEL[row.id]) }),
        // a row that is still being measured shows "…" in every cell: partial counts would look final
        h('td', { text: s && full ? String(s.complete) : '…' }),
        h('td', { text: s && full ? String(s.repeats) : '…' }),
        h('td', { class: full ? 'ch13-share' : null, text: s && full ? percent(s.share) : '…' }));
    }));
    els.progress.textContent = state.finished
      ? tr('ch13-rp-done', { n: results.length })
      : state.started ? tr('ch13-rp-progress', { done: results.length, n: jobs.length }) : tr('ch13-rp-waiting');
    const g = results.find((r) => r.row === 'greedy' && r.prompt === MEASURE.prompts[0]);
    if (g && !els.example.hasChildNodes()) {
      els.example.append(h('div', { class: 'ctl-label', text: tr('ch13-rp-example') }), runText(g.prompt, g.text.slice(g.prompt.length)).el);
    }
  }

  function render() {
    els = {
      tbody: h('tbody'),
      progress: h('p', { class: 'ch13-status', 'aria-live': 'polite' }),
      example: h('div', { class: 'ch13-field' }),
    };
    const table = h('table', { class: 'data-table ch13-table ch13-rp-table' },
      h('caption', { class: 'visually-hidden', text: tr('ch13-rp-caption-table') }),
      h('thead', {}, h('tr', {},
        h('th', { scope: 'col', text: tr('ch13-rp-col-setting') }),
        h('th', { scope: 'col', text: tr('ch13-rp-col-lines') }),
        h('th', { scope: 'col', text: tr('ch13-rp-col-rep') }),
        h('th', { scope: 'col', text: tr('ch13-rp-col-share') }))),
      els.tbody);
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch13-rp-title') }),
      h('div', { class: 'scroll-x' }, table),
      els.progress,
      els.example,
      h('p', { class: 'widget-caption', text: tr('ch13-rp-caption', {
        prompts: MEASURE.prompts.length, seeds: MEASURE.seeds.length, texts: MEASURE.prompts.length * MEASURE.seeds.length, n: N_NEW,
      }) }));
    paint();
  }

  /**
   * Run all jobs. Each generation gives the page back to the browser every ~8 ms of work (once every few tokens), so
   * taps and scrolling stay responsive on a phone; the results are the same as running every job in one go.
   * Safe to call twice.
   */
  function start() {
    if (state.started) return done;
    state.started = true;
    (async () => {
      paint();
      const tick = makeTicker(8);
      for (let i = 0; i < jobs.length; i++) {
        results.push(await runJobAsync(model, tok, jobs[i], tick));
        if ((i + 1) % 4 === 0) paint();
      }
      state.finished = true;
      paint();
      return summarise(results);
    })().then(resolveDone, rejectDone);
    return done;
  }

  render();
  onLangChange(render);
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); start(); }
    }, { rootMargin: '600px 0px' });
    io.observe(host);
  }
  return { state, start, done, results: () => results, summary: () => summarise(results) };
}
