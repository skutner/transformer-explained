// Widget 3 (data-widget="ch13-lab"): the sampling lab. Sliders for temperature, top-k and top-p and a greedy switch
// change the bars at once (cut tokens are greyed and tagged, the rest are renormalised, all from the engine's
// probabilities()). "Generate 50 tokens" runs the engine's generate() with a KV cache and a seed, and the runs
// pile up so that seeds and settings can be compared.

import { h, parseTypedNumber } from '../../ui/util.js';
import { slider, toggle, segmented, button } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch13.js';
import { PROMPTS, DEFAULTS, N_NEW, view, generateText, settingsText } from './core.js';
import { createBars, prob, bits } from './bars.js';
import { runText } from './runtext.js';

const tr = (k, v) => t(S, k, v);
const MAX_RUNS = 4;
export const TOP_K_MAX = 20;
export const SEED_MAX = 999999;

export function mountLab(host, ctx) {
  const { model, tok } = ctx;
  const state = { promptId: PROMPTS[0].id, ...DEFAULTS, seed: 1, seedBad: false, runs: [] };
  let els = {}, bars, picker, sliders = {}, greedyToggle;

  const words = () => ({ greedy: tr('ch13-lab-greedy-word'), off: tr('ch13-off') });
  const settings = () => ({ greedy: state.greedy, temperature: state.temperature, topK: state.topK, topP: state.topP });
  const promptText = () => PROMPTS.find((p) => p.id === state.promptId).text;
  const currentView = () => view(ctx.dists[state.promptId].logits, settings(), ctx.orders[state.promptId]);

  function refresh() {
    const v = currentView();
    bars.update(v, { winnerId: state.greedy ? v.order[0] : null }, tok.vocab);
    for (const k of ['temperature', 'topK', 'topP']) {
      if (state.greedy) {
        // greedy ignores the three settings: disable the range and its step buttons so a hidden value cannot change
        sliders[k].input.disabled = true;
        for (const b of sliders[k].el.querySelectorAll('button')) b.disabled = true;
      } else {
        sliders[k].input.disabled = false;
        sliders[k].set(sliders[k].get(), { silent: true }); // re-enables the step buttons that are not at an end
      }
    }
    els.seed.disabled = state.greedy;
    els.next.disabled = state.greedy;
    els.status.textContent = state.greedy
      ? tr('ch13-lab-status-greedy', { tok: tok.vocab[v.order[0]].replace(/ /g, '␣').replace(/\n/g, '↵') })
      : tr('ch13-lab-status', {
        kept: v.keptCount, V: v.V, mass: prob(v.keptBaseMass), before: bits(v.entropyBase), after: bits(v.entropyFinal),
      });
    els.note.textContent = state.greedy ? tr('ch13-lab-seed-greedy') : state.seedBad ? tr('ch13-lab-seed-bad', { max: SEED_MAX, seed: state.seed }) : '';
    return v;
  }

  function generate(seed = state.seed) {
    const g = generateText(model, tok, promptText(), settings(), seed);
    const run = { seed, greedy: state.greedy, settings: settings(), prompt: g.prompt, text: g.text, ids: g.ids };
    state.runs.unshift(run);
    state.runs.length = Math.min(state.runs.length, MAX_RUNS);
    renderRuns();
    return run;
  }

  function footText(n, r) {
    if (n === 0) return tr('ch13-lab-run-foot-0');
    if (n === 1) return tr('ch13-lab-run-foot-1');
    return tr(r === 1 ? 'ch13-lab-run-foot-r1' : 'ch13-lab-run-foot', { n, r });
  }

  function renderRuns() {
    els.runs.replaceChildren(...state.runs.map((run) => {
      const body = runText(run.prompt, run.text);
      const head = run.greedy
        ? settingsText(run.settings, words())
        : `${tr('ch13-lab-seed-word', { seed: run.seed })} · ${settingsText(run.settings, words())}`;
      run.complete = body.complete; run.repeats = body.repeats;
      return h('li', { class: 'ch13-run' },
        h('div', { class: 'ch13-run-head', text: head }),
        body.el,
        h('p', { class: 'ch13-run-foot', text: footText(body.complete, body.repeats) }));
    }));
    els.empty.hidden = state.runs.length > 0;
    els.clear.hidden = state.runs.length === 0;
  }

  function setSettings(next) {
    if ('greedy' in next) { state.greedy = !!next.greedy; greedyToggle.set(state.greedy, { silent: true }); }
    for (const k of ['temperature', 'topK', 'topP']) {
      if (k in next) { state[k] = next[k]; sliders[k].set(next[k], { silent: true }); }
    }
    refresh();
  }

  function render() {
    bars = createBars({ cuts: true, winner: true });
    picker = segmented({
      label: tr('ch13-prompt-label'),
      options: PROMPTS.map((p) => ({ value: p.id, label: p.text })),
      value: state.promptId,
      onChange: (id) => { state.promptId = id; refresh(); },
    });
    greedyToggle = toggle({ label: tr('ch13-lab-greedy'), checked: state.greedy, onChange: (on) => { state.greedy = on; refresh(); } });
    sliders.temperature = slider({
      label: tr('ch13-lab-temp'), min: 0.1, max: 4, step: 0.05, value: state.temperature,
      format: (v) => v.toFixed(2), onInput: (v) => { state.temperature = v; refresh(); },
    });
    sliders.topK = slider({
      label: tr('ch13-lab-topk'), min: 0, max: TOP_K_MAX, step: 1, value: state.topK,
      format: (v) => (v === 0 ? tr('ch13-off') : String(v)), onInput: (v) => { state.topK = v; refresh(); },
    });
    sliders.topP = slider({
      label: tr('ch13-lab-topp'), min: 0.05, max: 1, step: 0.01, value: state.topP,
      format: (v) => (v >= 1 ? tr('ch13-off') : v.toFixed(2)), onInput: (v) => { state.topP = v; refresh(); },
    });
    els.seed = h('input', {
      type: 'number', class: 'ch13-seed', id: 'ch13-seed', min: 0, max: SEED_MAX, step: 1, value: state.seed, inputmode: 'numeric',
      onInput: (e) => {
        // an empty, negative, fractional or too large entry is not used: the last good seed stays, and the note says so
        const v = parseTypedNumber(e.target.value);
        state.seedBad = !(v !== null && Number.isInteger(v) && v >= 0 && v <= SEED_MAX);
        if (!state.seedBad) state.seed = v;
        refresh();
      },
      onChange: (e) => { if (state.seedBad) { e.target.value = state.seed; } },
    });
    els.go = button({ label: tr('ch13-lab-go', { n: N_NEW }), variant: 'primary', onClick: () => generate() });
    els.next = button({
      label: tr('ch13-lab-next'),
      onClick: () => { state.seed = Math.min(state.seed + 1, SEED_MAX); state.seedBad = false; els.seed.value = state.seed; generate(); },
    });
    els.clear = button({ label: tr('ch13-lab-clear'), variant: 'ghost', onClick: () => { state.runs = []; renderRuns(); els.go.focus(); } });   // the button hides with its list: focus moves on
    els.reset = button({
      label: tr('ch13-lab-reset'), variant: 'ghost',
      onClick: () => { setSettings(DEFAULTS); },
    });
    els.status = h('p', { class: 'ch13-status', 'aria-live': 'polite' });
    els.note = h('p', { class: 'ch13-note', 'aria-live': 'polite' });
    els.runs = h('ol', { class: 'ch13-runs', 'aria-label': tr('ch13-lab-runs-label') });
    els.empty = h('p', { class: 'ch13-note ch13-runs-empty', text: tr('ch13-lab-runs-empty', { n: N_NEW }) });
    els.runsWrap = h('div', { class: 'ch13-runs-wrap' },
      h('div', { class: 'ch13-runs-head' },
        h('div', { class: 'ctl-label', text: tr('ch13-lab-runs') }), els.clear),
      els.empty,
      els.runs);

    const controls = h('div', { class: 'ch13-controls' },
      picker.el, greedyToggle.el, sliders.temperature.el, sliders.topK.el, sliders.topP.el,
      h('div', { class: 'widget-row' }, els.reset));
    const chart = h('div', { class: 'ch13-chart' },
      h('div', { class: 'ctl-label ch13-bars-title', text: tr('ch13-lab-bars') }),
      bars.el, els.status);
    const gen = h('div', { class: 'ch13-generate' },
      h('div', { class: 'ch13-seedrow' },
        h('label', { class: 'ctl-label', for: 'ch13-seed', text: tr('ch13-lab-seed') }), els.seed),
      h('div', { class: 'widget-row ch13-actions' }, els.go, els.next),
      els.note);
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch13-lab-title') }),
      h('div', { class: 'ch13-lab-grid' }, controls, chart),
      gen, els.runsWrap,
      h('p', { class: 'widget-caption', text: tr('ch13-lab-caption', { T: model.config.contextLength, n: N_NEW }) }));
    renderRuns();
    refresh();
  }

  render();
  onLangChange(render);
  return {
    state, settings, setSettings, refresh,
    pick(id) { picker.set(id); },
    view: currentView,
    generate,
    runs: () => state.runs,
    pressGo() { els.go.click(); },
    pressNext() { els.next.click(); },
    controls: () => ({ sliders, greedyToggle, seed: els.seed, buttons: els }),
    rowsText: () => Array.from(host.querySelectorAll('.ch13-row')).map((r) => r.textContent.replace(/\s+/g, ' ').trim()),
  };
}
