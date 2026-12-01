// Widget ch15-speculative: speculative decoding with two real models. The target is the demo model; the draft is a table of counts
// taken from the training text. Step through one round at a time: the draft guesses k tokens, the target scores them in one
// pass, each guess is accepted with probability min(1, p/q), and a rejection is replaced from the normalised residual.
// A second panel checks, with 20,000 trials, that the first token of a round follows the target's distribution.

import { slider, segmented, button } from '../../ui/controls.js';
import { h, prefersReducedMotion, fmtInt } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { makeRng } from '../../engine/index.js';
import S from '../../i18n/ch15.js';
import * as C from './spec-core.js';
import { PROMPTS, DEFAULT_K, DEFAULT_DRAFT, TRIALS, pieceLabel, formatP } from './context.js';

const tr = (k, v) => t(S, k, v);
const f3 = (v) => v.toFixed(3).replace('-', '−');
const f2 = (v) => v.toFixed(2).replace('-', '−');
const STEP_MS = 1300;
const MAX_K = 8;
// the glyph that tells a kind of token apart from the others without colour (the legend shows the same ones)
const KIND_MARK = { accepted: '✓', replacement: '↺', bonus: '+' };
const KIND_WORD = { accepted: 'ch15-sp-leg-accepted', replacement: 'ch15-sp-leg-replacement', bonus: 'ch15-sp-leg-bonus' };

export function mountSpeculative(host, ctx) {
  const { tok, target, drafts } = ctx;
  const windowSize = ctx.model.config.contextLength;
  const state = { prompt: 'cat', draft: DEFAULT_DRAFT, k: DEFAULT_K, stage: 0, round: null, restarted: false, playing: false, running: false, seed: 1 };
  let stream = null, timer = null;
  let ui = null;
  let runId = 0;   // a new stream (Restart, another prompt, draft or k) ends a "Run 100 rounds" that is still going

  const label = (id) => pieceLabel(tok.vocab[id]);
  const promptIds = () => ctx.promptIds[state.prompt];

  function fresh() {
    stopPlay();
    runId += 1;
    state.running = false;
    delete host.dataset.running;
    stream = C.makeStream({ prompt: promptIds(), k: state.k, draft: drafts[state.draft], target, rng: makeRng(state.seed), windowSize });
    state.stage = 0; state.round = null; state.restarted = false;
  }

  // ---------------------------------------------------------------- stepping
  function step() {
    if (state.running) return;
    if (state.stage === 0 || state.stage === 3) {
      const before = stream.restarts;
      state.round = stream.plan();
      state.restarted = stream.restarts > before;
      state.stage = 1;
    } else if (state.stage === 1) {
      state.stage = 2;
    } else {
      stream.commit(state.round);
      state.stage = 3;
    }
    draw();
  }

  function stopPlay() {
    state.playing = false;
    clearTimeout(timer);
    timer = null;
  }
  /** Pause when the tab is hidden or the widget has left the screen, so Play never runs unseen. */
  function pauseIfUnseen() { if (state.playing) { stopPlay(); draw(); } }
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseIfUnseen(); });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver((entries) => { if (entries.some((e) => !e.isIntersecting)) pauseIfUnseen(); }).observe(host);
  }

  function play() {
    if (state.playing) { stopPlay(); draw(); return; }
    state.playing = true;
    const tick = () => {
      if (!state.playing) return;
      step();
      timer = setTimeout(tick, prefersReducedMotion() ? STEP_MS * 1.5 : STEP_MS);
    };
    draw();
    tick();
  }

  /** Run `n` whole rounds at once (chunks, so the page stays responsive). */
  function runMany(n) {
    if (state.running) return Promise.resolve();
    stopPlay();
    state.running = true;
    // finish the round that is on the screen first, so that the text and the counters agree
    if (state.stage === 1 || state.stage === 2) { stream.commit(state.round); }
    state.stage = 0; state.round = null; state.restarted = false;
    draw();
    const mine = runId, mineStream = stream;
    return new Promise((resolve) => {
      let done = 0;
      const chunk = () => {
        if (mine !== runId || mineStream !== stream) { resolve(); return; }   // the stream was replaced: stop, touch nothing
        const upto = Math.min(n, done + 10);
        for (; done < upto; done++) stream.round();
        if (done < n) { host.dataset.running = String(done); setTimeout(chunk, 0); return; }
        state.running = false;
        delete host.dataset.running;
        draw();
        resolve();
      };
      setTimeout(chunk, 0);
    });
  }

  // ---------------------------------------------------------------- drawing
  function tokChip(id, kind) {
    const mark = KIND_MARK[kind];
    return h('span', { class: ['ch15-tok', kind && `is-${kind}`], 'data-kind': kind || 'plain' },
      mark ? h('span', { class: 'ch15-tok-mark', 'aria-hidden': 'true', text: mark }) : null,
      mark ? h('span', { class: 'visually-hidden', text: `${tr(KIND_WORD[kind])}: ` }) : null,
      label(id));
  }

  function textLine() {
    const items = [];
    const st = stream;
    st.text.forEach((id, i) => items.push(tokChip(id, st.kinds[i])));
    // while a round is on the screen, the guesses are shown after the text, as tentative
    if ((state.stage === 1 || state.stage === 2) && state.round) {
      state.round.guesses.forEach((id) => items.push(tokChip(id, 'guess')));
    }
    return h('div', { class: 'ch15-text', role: 'group', 'aria-label': tr('ch15-sp-text-label') }, items);
  }

  function legend() {
    const item = (kind, key) => h('li', {}, h('span', { class: ['ch15-tok', 'is-key', `is-${kind}`], 'aria-hidden': 'true' },
      KIND_MARK[kind] ? h('span', { class: 'ch15-tok-mark', text: KIND_MARK[kind] }) : null, '␣'), h('span', { text: tr(key) }));
    return h('ul', { class: 'ch15-legend' }, item('prompt', 'ch15-sp-leg-prompt'), item('guess', 'ch15-sp-leg-guess'), item('accepted', 'ch15-sp-leg-accepted'),
      item('replacement', 'ch15-sp-leg-replacement'), item('bonus', 'ch15-sp-leg-bonus'));
  }

  function stageLine() {
    const names = ['ch15-sp-stage-draft', 'ch15-sp-stage-check', 'ch15-sp-stage-decide'];
    const cur = state.stage;
    const steps = h('ol', { class: 'ch15-stages' }, names.map((n, i) => h('li', { class: ['ch15-stage', cur === i + 1 && 'is-current', cur > i + 1 && 'is-done'], 'aria-current': cur === i + 1 ? 'step' : null },
      h('span', { class: 'ch15-stage-n', 'aria-hidden': 'true', text: String(i + 1) }), h('span', { text: tr(n) }))));
    const msg = state.stage === 0 ? tr('ch15-sp-msg-0', { k: state.k })
      : state.stage === 1 ? tr('ch15-sp-msg-1', { k: state.k, n: stream.rounds + 1 })
        : state.stage === 2 ? tr('ch15-sp-msg-2', { k: state.k, len: state.round.context.length + state.k, rows: state.k + 1 })
          : tr('ch15-sp-msg-3', { n: state.round.emitted.length, k: state.k });
    ui.live.textContent = msg;   // the one persistent live region of the widget (a re-created one is often not announced)
    const parts = [h('p', { class: 'ch15-msg', text: msg })];
    if (state.restarted && state.stage === 1) parts.push(h('p', { class: 'ch15-note', text: tr('ch15-sp-restart', { max: windowSize }) }));
    return h('div', { class: 'ch15-stagebox' }, steps, ...parts);
  }

  function guessRow(i) {
    const r = state.round, st = r.steps[i], stage = state.stage;
    const known = stage >= 2;
    const decided = stage >= 3;
    let verdict = '';
    if (decided) {
      if (st.status === 'accepted') verdict = tr('ch15-sp-v-accepted');
      else if (st.status === 'rejected') verdict = tr('ch15-sp-v-rejected', { tok: label(r.emitted[r.emitted.length - 1].token) });
      else verdict = tr('ch15-sp-v-skipped');
    }
    const val = (key, text, extra) => [h('div', { class: 'ch15-gv' }, h('dt', { text: tr(key) }), h('dd', { text, class: extra }))];
    return h('li', { class: ['ch15-guess', decided && `is-${st.status}`], 'data-status': decided ? st.status : 'pending' },
      h('div', { class: 'ch15-g-head' },
        h('span', { class: 'ch15-g-n', text: tr('ch15-sp-guess-n', { i: i + 1 }) }),
        tokChip(st.token, decided ? (st.status === 'accepted' ? 'accepted' : st.status === 'rejected' ? 'rejected' : 'skipped') : 'guess')),
      h('dl', { class: 'ch15-g-vals' },
        ...val('ch15-sp-q', f3(st.q)),
        ...val('ch15-sp-p', known ? f3(st.p) : '—', known ? null : 'is-wait'),
        ...val('ch15-sp-chance', known && st.status !== 'skipped' ? f3(st.chance) : '—', known && st.status !== 'skipped' ? null : 'is-wait'),
        ...val('ch15-sp-u', decided ? (st.u === null ? '—' : f3(st.u)) : '—', decided ? null : 'is-wait')),
      verdict ? h('p', { class: 'ch15-g-verdict', text: verdict }) : null);
  }

  function guessList() {
    if (state.stage === 0 || !state.round) return null;
    const r = state.round;
    const rows = r.steps.map((_, i) => guessRow(i));
    if (state.stage === 3 && r.rejectedAt < 0) {
      rows.push(h('li', { class: 'ch15-guess is-bonus-row' }, h('p', { class: 'ch15-g-verdict', text: tr('ch15-sp-v-bonus', { k: r.k, tok: label(r.emitted[r.emitted.length - 1].token) }) })));
    }
    return h('ol', { class: 'ch15-guesses', 'aria-label': tr('ch15-sp-list-label') }, rows);
  }

  function residualPanel() {
    const r = state.round;
    if (state.stage !== 3 || !r || r.rejectedAt < 0) return null;
    const i = r.rejectedAt, p = r.p[i], q = r.q[i], res = r.residual;
    const order = Array.from(p.keys()).sort((a, b) => res[b] - res[a] || p[b] - p[a]).slice(0, 5);
    const chosen = r.emitted[r.emitted.length - 1].token;
    const sum = Array.from(p, (pi, j) => Math.max(0, pi - q[j])).reduce((a, b) => a + b, 0);
    const head = ['ch15-sp-r-tok', 'ch15-sp-r-p', 'ch15-sp-r-q', 'ch15-sp-r-diff', 'ch15-sp-r-res'];
    const rows = order.map((id) => h('tr', { class: id === chosen ? 'is-chosen' : null },
      h('th', { scope: 'row' }, tokChip(id)),
      h('td', { text: f3(p[id]) }), h('td', { text: f3(q[id]) }), h('td', { text: f3(Math.max(0, p[id] - q[id])) }), h('td', { text: f3(res[id]) })));
    return h('section', { class: 'ch15-resid' },
      h('h4', { class: 'ch15-sub', text: tr('ch15-sp-r-title', { i: i + 1 }) }),
      h('p', { class: 'ch15-note', text: tr('ch15-sp-r-text', { sum: f3(sum), tok: label(chosen) }) }),
      h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch15-sp-r-title', { i: i + 1 }) },
        h('table', { class: 'ch15-table' }, h('thead', {}, h('tr', {}, head.map((k) => h('th', { scope: 'col', text: tr(k) })))), h('tbody', {}, rows))));
  }

  function statsPanel() {
    const sm = C.summarize(stream.stats(), state.k);
    const none = sm.rounds === 0;
    const num = (v, d = 2) => (none || !Number.isFinite(v) ? '—' : v.toFixed(d).replace('-', '−'));
    const row = (key, value, name, strong) => [h('dt', { text: tr(key) }), h('dd', { 'data-stat': name, class: strong ? 'is-strong' : null, text: value })];
    const tpp = sm.tokensPerPass;
    const maxK = state.k + 1;
    const fillPct = none ? 0 : ((tpp - 0) / maxK) * 100;
    const onePct = (1 / maxK) * 100;
    const meter = h('div', { class: 'ch15-meter', role: 'img', 'aria-label': none ? tr('ch15-sp-meter-none') : tr('ch15-sp-meter', { v: f2(tpp), max: maxK }) },
      h('span', { class: 'ch15-meter-fill', style: { width: `${fillPct}%` } }),
      h('span', { class: 'ch15-meter-one', style: { left: `${onePct}%` } }),
      h('span', { class: 'ch15-meter-lab ch15-meter-lab-one', style: { left: `${onePct}%` }, text: tr('ch15-sp-meter-one') }),
      h('span', { class: 'ch15-meter-lab ch15-meter-lab-max', text: tr('ch15-sp-meter-max', { max: maxK }) }));
    const dl = h('dl', { class: 'ch15-stats', 'aria-live': 'off' },
      ...row('ch15-sp-st-rounds', String(sm.rounds), 'rounds'),
      ...row('ch15-sp-st-tokens', String(sm.tokens), 'tokens'),
      ...row('ch15-sp-st-tpp', num(tpp), 'tpp', true),
      ...row('ch15-sp-st-checked', String(sm.checked), 'checked'),
      ...row('ch15-sp-st-accepted', String(sm.accepted), 'accepted'),
      ...row('ch15-sp-st-alpha', num(sm.alpha, 3), 'alpha', true),
      ...row('ch15-sp-st-exact', num(sm.alphaExact, 3), 'exact'),
      ...row('ch15-sp-st-formula', num(sm.formula, 2), 'formula'));
    return h('div', { class: 'ch15-statbox' }, h('h4', { class: 'ch15-sub', text: tr('ch15-sp-st-title') }), meter, dl,
      h('p', { class: 'ch15-note', text: tr('ch15-sp-st-note', { restarts: sm.restarts }) }));
  }

  // ---------------------------------------------------------------- the whole widget
  function draw() {
    if (!ui) return;
    ui.dyn.replaceChildren(
      stageLine(),
      h('h4', { class: 'ch15-sub', text: tr('ch15-sp-text-title') }),
      textLine(),
      legend(),
      ...[guessList(), residualPanel()].filter(Boolean));
    ui.statHost.replaceChildren(statsPanel());
    ui.play.querySelector('span').textContent = tr(state.playing ? 'ch15-sp-pause' : 'ch15-sp-play');
    ui.play.setAttribute('aria-pressed', String(state.playing));
    ui.step.disabled = state.running; ui.play.disabled = state.running; ui.run.disabled = state.running;
    ui.step.querySelector('span').textContent = tr(state.stage === 0 ? 'ch15-sp-step-first' : state.stage === 1 ? 'ch15-sp-step-check' : state.stage === 2 ? 'ch15-sp-step-decide' : 'ch15-sp-step-next');
    host.dataset.stage = String(state.stage);
  }

  function build() {
    const promptSeg = segmented({
      label: tr('ch15-sp-prompt'), value: state.prompt,
      options: PROMPTS.map((p) => ({ value: p.id, label: p.text })),
      onChange: (v) => { state.prompt = v; fresh(); drawAll(); },
    });
    const draftSeg = segmented({
      label: tr('ch15-sp-draft'), value: state.draft,
      options: C.DRAFTS.map((d) => ({ value: d, label: tr(`ch15-sp-draft-${d}`) })),
      onChange: (v) => { state.draft = v; fresh(); drawAll(); },
    });
    const kSlider = slider({
      label: tr('ch15-sp-k'), min: 1, max: MAX_K, step: 1, value: state.k,
      format: (v) => String(v),
      onInput: (v) => { if (v === state.k) return; state.k = v; fresh(); drawAll(); },
    });
    ui = {};
    ui.step = button({ label: tr('ch15-sp-step-first'), variant: 'primary', onClick: step });
    ui.play = button({ label: tr('ch15-sp-play'), onClick: play });
    ui.play.setAttribute('aria-pressed', 'false');
    ui.run = button({ label: tr('ch15-sp-run', { n: 100 }), onClick: () => runMany(100) });
    ui.restart = button({ label: tr('ch15-sp-restart-btn'), onClick: () => { state.seed++; fresh(); drawAll(); } });
    ui.live = h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' });
    ui.dyn = h('div', { class: 'ch15-dyn' });
    ui.statHost = h('div', { class: 'ch15-stathost' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch15-sp-title') }),
      h('div', { class: 'ch15-controls' }, promptSeg.el, draftSeg.el, h('div', { class: 'ch15-grow' }, kSlider.el)),
      h('div', { class: 'ch15-actions' }, ui.step, ui.play, ui.run, ui.restart),
      ui.live,
      ui.dyn,
      ui.statHost,
      h('p', { class: 'widget-caption', text: tr('ch15-sp-cap') }));
    ui.controls = { promptSeg, draftSeg, kSlider };
    drawAll();
  }

  function drawAll() { draw(); }

  fresh();
  build();
  onLangChange(() => { build(); });

  return {
    state,
    get stream() { return stream; },
    step, play, runMany,
    set(patch) { Object.assign(state, patch); fresh(); build(); },
    reset() { fresh(); drawAll(); },
    stats: () => C.summarize(stream.stats(), state.k),
    statsText: () => Object.fromEntries([...host.querySelectorAll('.ch15-stats dd')].map((d) => [d.dataset.stat, d.textContent])),
    guesses: () => host.querySelectorAll('.ch15-guess[data-status]'),
  };
}

/**
 * Widget ch15-spec-check: at the first position of a prompt, draw the first token of a round many times three ways and compare the
 * counts with the target's probabilities (a chi-square test). The real rule must agree with the target; the draft alone and a wrong
 * fix must not.
 */
export function mountSpecCheck(host, ctx) {
  const { tok, target, drafts, V } = ctx;
  const state = { prompt: 'cat', draft: DEFAULT_DRAFT, trialSeed: 4, trials: null }; // the first run uses seed 5, like the page's own measurement
  const label = (id) => pieceLabel(tok.vocab[id]);
  const tokChip = (id) => h('span', { class: 'ch15-tok', text: label(id) });
  let ui = null;

  // ---------------------------------------------------------------- the check panel
  function runTrials() {
    state.trialSeed++;
    const ids = ctx.promptIds[state.prompt];
    const p = target(ids, [])[0];
    const q = drafts[state.draft](ids);
    const runs = {};
    for (const mode of ['speculative', 'draft', 'wrong']) {
      const counts = C.firstTokenCounts({ p, q, trials: TRIALS, rng: makeRng(state.trialSeed), mode });
      runs[mode] = { counts, chi: C.chiSquare(counts, p) };
    }
    state.trials = { p, q, runs, beta: C.acceptanceMass(p, q), seed: state.trialSeed, prompt: state.prompt, draft: state.draft };
    drawCheck();
  }

  function drawCheck() {
    // the intro, the button and the results are separate parts: "Run again" is updated in place, so it keeps the focus
    ui.intro.textContent = tr('ch15-ck-intro', { n: fmtInt(TRIALS) });
    ui.runLabel.textContent = state.trials ? tr('ch15-ck-again') : tr('ch15-ck-run', { n: fmtInt(TRIALS) });
    const parts = [];
    const tr_ = state.trials;
    if (tr_) {
      const { p, q, runs } = tr_;
      const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, 6);
      const shown = new Set(order);
      const pct = (c) => `${(100 * c / TRIALS).toFixed(1)}%`;
      const restSum = (arr) => { let s = 0; for (let i = 0; i < V; i++) if (!shown.has(i)) s += arr[i]; return s; };
      const rows = order.map((id) => h('tr', {},
        h('th', { scope: 'row' }, tokChip(id)),
        h('td', { text: `${(100 * p[id]).toFixed(1)}%` }), h('td', { text: pct(runs.speculative.counts[id]) }),
        h('td', { text: pct(runs.draft.counts[id]) }), h('td', { text: pct(runs.wrong.counts[id]) })));
      rows.push(h('tr', { class: 'is-rest' },
        h('th', { scope: 'row', text: tr('ch15-ck-rest', { n: V - order.length }) }),
        h('td', { text: `${(100 * restSum(p)).toFixed(1)}%` }), h('td', { text: pct(restSum(runs.speculative.counts)) }),
        h('td', { text: pct(restSum(runs.draft.counts)) }), h('td', { text: pct(restSum(runs.wrong.counts)) })));
      const head = ['ch15-ck-tok', 'ch15-ck-target', 'ch15-ck-spec', 'ch15-ck-draft', 'ch15-ck-wrong'];
      parts.push(h('div', { class: 'scroll-x', role: 'group', 'aria-label': tr('ch15-ck-table-label') },
        h('table', { class: 'ch15-table ch15-ck-table' }, h('thead', {}, h('tr', {}, head.map((k) => h('th', { scope: 'col', text: tr(k) })))), h('tbody', {}, rows))));
      const verdict = (mode, key) => {
        const c = runs[mode].chi;
        const consistent = c.pValue > 0.001;
        return h('li', { 'data-run': mode, 'data-consistent': String(consistent) },
          h('strong', { text: tr(key) }), ' ',
          tr(consistent ? 'ch15-ck-ok' : 'ch15-ck-bad', { chi: c.stat >= 1000 ? fmtInt(c.stat) : c.stat.toFixed(1), df: c.df, p: formatP(c.pValue) }));
      };
      parts.push(h('ul', { class: 'ch15-ck-results' }, verdict('speculative', 'ch15-ck-spec'), verdict('draft', 'ch15-ck-draft'), verdict('wrong', 'ch15-ck-wrong')));
      parts.push(h('p', { class: 'ch15-note', text: tr('ch15-ck-note', { beta: f3(tr_.beta) }) }));
    }
    ui.results.replaceChildren(...parts);
  }


  function build() {
    const promptSeg = segmented({
      label: tr('ch15-sp-prompt'), value: state.prompt,
      options: PROMPTS.map((p) => ({ value: p.id, label: p.text })),
      onChange: (v) => { state.prompt = v; runTrials(); },
    });
    const draftSeg = segmented({
      label: tr('ch15-sp-draft'), value: state.draft,
      options: C.DRAFTS.map((d) => ({ value: d, label: tr(`ch15-sp-draft-${d}`) })),
      onChange: (v) => { state.draft = v; runTrials(); },
    });
    const runBtn = button({ label: tr('ch15-ck-run', { n: fmtInt(TRIALS) }), variant: 'primary', onClick: runTrials });
    ui = { intro: h('p', { class: 'ch15-note' }), runLabel: runBtn.querySelector('span'), results: h('div', { class: 'ch15-ck-out' }) };
    const box = h('div', { class: 'ch15-check' }, ui.intro, h('div', { class: 'ch15-actions' }, runBtn), ui.results);
    host.replaceChildren(h('h3', { class: 'widget-title', text: tr('ch15-ck-title') }), h('div', { class: 'ch15-controls' }, promptSeg.el, draftSeg.el), box,
      h('p', { class: 'widget-caption', text: tr('ch15-ck-cap') }));
    if (state.trials) drawCheck(); else runTrials();
  }

  build();
  onLangChange(build);
  return {
    state, runTrials,
    reset() { state.prompt = 'cat'; state.draft = DEFAULT_DRAFT; state.trialSeed = 4; state.trials = null; build(); },
    results: () => (state.trials ? Object.fromEntries(Object.entries(state.trials.runs).map(([k, v]) => [k, v.chi])) : null),
    verdicts: () => Object.fromEntries([...host.querySelectorAll('.ch15-ck-results li')].map((li) => [li.dataset.run, li.dataset.consistent === 'true'])),
  };
}
