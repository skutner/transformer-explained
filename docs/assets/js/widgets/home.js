// Home page widgets:
//   home-predict     the tiny model's next-token probabilities for "The cat sat on the"
//   home-pipeline    the whole trip from text to probabilities, driven by the shipped demo model
//   home-learn-loop  the forward / loss / backward / update loop (a diagram)
// plus the chapter cards and the engine numbers in the prose (fillValues).
//
// Controls and containers are built when the module runs; only their contents change when the model
// arrives, so keyboard order and layout stay put. The model loads after first paint.

import { h, uid, prefersReducedMotion, fmtInt } from '../ui/util.js';
import { t, getLang, onLangChange, applyLangToLinks } from '../ui/i18n.js';
import { fillValues } from '../ui/values.js';
import { button } from '../ui/controls.js';
import { svg, box, arrow, stream, label, mountDiagram } from '../ui/svg.js';
import { CHAPTERS, PARTS, PLAYGROUNDS } from '../ui/chapters.js';
import { getDemoModel } from '../model/demo.js';
import ui from '../i18n/home.js';
import {
  DEFAULT_TEXT, TOP_K, MAX_CHARS, displayPiece, pieceLabel, fmtPercent,
  heatLevels, heatGradient, analyze, appendToken, proseValues,
} from './home/logic.js';

const STEP_MS = 280;
const PRESETS = ['The dog ate the', 'The bird sat on the', 'Pisica stă pe'];

// ---------------------------------------------------------------- the model, loaded after first paint

const modelPromise = new Promise((resolve, reject) => {
  requestAnimationFrame(() => setTimeout(() => getDemoModel().then(resolve, reject), 0));
});

// ---------------------------------------------------------------- small helpers

/** Registry of strings that must be re-set when the language changes. vars may be a function. */
function makeTexts() {
  const items = [];
  const apply = ({ node, key, vars, attr }) => {
    const s = t(ui, key, typeof vars === 'function' ? vars() : vars);
    if (attr) node.setAttribute(attr, s); else node.textContent = s;
  };
  return {
    set(node, key, vars, attr) { const it = { node, key, vars, attr }; items.push(it); apply(it); return node; },
    refresh() { items.forEach(apply); },
  };
}

/** A token drawn as text: leading spaces as dots, so " mat" does not look like "mat". */
function pieceNodes(piece) {
  const { dots, text } = displayPiece(piece);
  return dots ? [h('span', { class: 'hp-dot', 'aria-hidden': 'true', text: '␣'.repeat(dots) }), text] : [text];
}

const quoted = (s) => (getLang() === 'ro' ? `„${s}”` : `“${s}”`);

/** A list of `count` bars: token label, bar, percent. Built once; set() only changes its contents. */
function makeBars(count) {
  const list = h('ol', { class: 'hp-bars is-loading' });
  const rows = Array.from({ length: count }, () => {
    const lab = h('span', { class: 'hp-bar-label' });
    const fill = h('span', { class: 'hp-bar-fill' });
    const pct = h('span', { class: 'hp-bar-pct' });
    const li = h('li', { class: 'hp-bar' }, lab, h('span', { class: 'hp-bar-track' }, fill), pct);
    list.append(li);
    return { li, lab, fill, pct };
  });
  let last; // the rows on screen, so a language change can draw the same rows again
  return {
    el: list,
    refresh() { if (last !== undefined) this.set(last); },
    /** data: rows from barRows(); null clears the bars. */
    set(data) {
      last = data;
      list.classList.remove('is-loading');
      list.classList.toggle('is-empty', !data);
      rows.forEach((r, i) => {
        const d = data && data[i];
        r.li.className = `hp-bar${d ? ` is-${d.kind}` : ''}`;
        r.lab.removeAttribute('title');
        if (!d) { r.lab.replaceChildren(); r.fill.style.width = '0%'; r.pct.textContent = ''; return; }
        if (d.kind === 'rest') {
          r.lab.replaceChildren(t(ui, 'home-others', { n: fmtInt(d.count) })); // the count is in the visible text, not in a hover title
        } else {
          r.lab.replaceChildren(...pieceNodes(d.token));
          r.lab.title = pieceLabel(d.token);
        }
        r.fill.style.width = `${d.p > 0 ? Math.max(d.p * 100, 0.6) : 0}%`;
        r.pct.textContent = fmtPercent(d.p);
      });
    },
  };
}

// ---------------------------------------------------------------- home-predict

function mountPredict(host) {
  const tx = makeTexts();
  host.classList.add('hp-predict');
  host.dataset.state = 'loading';
  const bars = makeBars(TOP_K + 1);
  const errorMsg = tx.set(h('p', { class: 'hp-note hp-error', role: 'alert', hidden: true }), 'home-hp-err');
  const outLabel = tx.set(h('div', { class: 'ctl-label hp-pr-label' }), 'home-pr-out', { k: TOP_K });
  host.append(
    tx.set(h('h3', { class: 'widget-title' }), 'home-pr-title'),
    tx.set(h('div', { class: 'ctl-label hp-pr-label' }), 'home-pr-in'),
    h('div', { class: 'hp-prompt' }, DEFAULT_TEXT, h('span', { class: 'hp-caret', 'aria-hidden': 'true' })),
    outLabel,
    bars.el,
    errorMsg,
    tx.set(h('p', { class: 'widget-caption' }), 'home-pr-cap'),
  );
  onLangChange(() => { tx.refresh(); bars.refresh(); });
  modelPromise.then(({ model, tokenizer }) => {
    bars.set(analyze(model, tokenizer, DEFAULT_TEXT).rows);
    host.dataset.state = 'ready';
  }, () => { host.dataset.state = 'error'; bars.set(null); errorMsg.hidden = false; });
}

// ---------------------------------------------------------------- home-pipeline

function mountPipeline(host) {
  const tx = makeTexts();
  const S = {
    text: DEFAULT_TEXT, lastAdded: '', model: null, tok: null, res: null,
    step: 99, total: 0, L: 0, timers: [], played: false, typing: 0, visible: false,
  };
  const dim = () => (S.model ? S.model.config.dModel : '…');
  host.classList.add('hp');
  host.dataset.state = 'loading';

  // ---- stage 1: text
  const inputId = uid('hp-in');
  const input = h('textarea', {
    id: inputId, class: 'hp-input', rows: '2', maxlength: MAX_CHARS, spellcheck: 'false',
    autocomplete: 'off', autocapitalize: 'off', autocorrect: 'off',
  });
  input.value = DEFAULT_TEXT;
  tx.set(input, 'home-hp-ph', null, 'placeholder');
  const resetBtn = button({ label: t(ui, 'home-reset'), onClick: () => setText(DEFAULT_TEXT) });
  resetBtn.classList.add('btn-small');
  const presets = h('div', { class: 'hp-presets' },
    tx.set(h('span', { class: 'hp-try' }), 'home-hp-try'),
    PRESETS.map((p) => {
      const b = button({ label: p, onClick: () => setText(p) });
      b.classList.add('btn-small');
      return b;
    }),
    resetBtn);

  // ---- stage 2: tokens and vectors
  const tbody = h('tbody');
  const table = h('table', { class: 'hp-table' },
    h('thead', null, h('tr', null,
      tx.set(h('th', { scope: 'col' }), 'home-col-token'),
      tx.set(h('th', { scope: 'col' }), 'home-col-id'),
      tx.set(h('th', { scope: 'col' }), 'home-col-vec', () => ({ d: dim() })))),
    tbody);
  const scroll = h('div', { class: 'hp-scroll', tabindex: '0', role: 'region' }, table);
  tx.set(scroll, 'home-st2-t', null, 'aria-label');
  const emptyMsg = tx.set(h('p', { class: 'hp-note hp-empty', hidden: true }), 'home-empty-tokens');
  const truncMsg = h('p', { class: 'hp-note', hidden: true });
  const legend = h('div', { class: 'hp-legend' },
    h('p', { class: 'hp-note' }, h('span', { class: 'hp-ramp', 'aria-hidden': 'true' }), tx.set(h('span'), 'home-legend')),
    tx.set(h('p', { class: 'hp-note' }), 'home-legend-2'));

  // ---- stage 3: blocks (built when the model is known)
  const blocksBody = h('div', { class: 'hp-blocks-wrap' }, h('p', { class: 'hp-note', text: '…' }));

  // ---- stage 4: probabilities
  const bars = makeBars(TOP_K + 1);
  tx.set(bars.el, 'home-bars-alt', null, 'aria-label');

  // ---- stage 5: pick one
  const echo = h('output', { class: 'hp-echo', for: inputId });
  const addBtn = button({ label: t(ui, 'home-add'), variant: 'primary', onClick: () => addTop() });
  const replayBtn = button({ label: t(ui, 'home-replay'), onClick: () => play() });
  for (const b of [addBtn, resetBtn, replayBtn]) b.disabled = true;
  tx.set(addBtn.querySelector('span'), 'home-add');
  tx.set(resetBtn.querySelector('span'), 'home-reset');
  tx.set(replayBtn.querySelector('span'), 'home-replay');
  const announce = h('p', { class: 'visually-hidden', role: 'status', 'aria-live': 'polite' });

  function stage(cls, kind, s, n, titleKey, subKey, subVars, ...body) {
    return h('li', { class: `hp-stage hp-s-${cls} k-${kind}`, 'data-s': String(s) },
      h('div', { class: 'hp-head' },
        h('span', { class: 'hp-num', 'aria-hidden': 'true', text: String(n) }),
        h('div', null,
          tx.set(h('h3', { class: 'hp-title' }), titleKey, subVars),
          tx.set(h('p', { class: 'hp-sub' }), subKey, subVars))),
      h('div', { class: 'hp-body' }, body));
  }
  const flow = h('ol', { class: 'hp-flow' },
    stage('text', 'token', 1, 1, 'home-st1-t', 'home-st1-s', null,
      tx.set(h('label', { class: 'ctl-label', for: inputId }), 'home-hp-label'),
      input, presets,
      tx.set(h('p', { class: 'hp-note' }), 'home-hp-note-input')),
    stage('tok', 'embed', 2, 2, 'home-st2-t', 'home-st2-s', () => ({ d: dim() }), scroll, emptyMsg, truncMsg, legend),
    stage('blocks', 'attn', 4, 3, 'home-st3-t', 'home-st3-s', () => ({ n: S.L || '…' }), blocksBody),
    stage('probs', 'forward', 99, 4, 'home-st4-t', 'home-st4-s', () => ({ v: S.model ? S.model.config.vocabSize : '…', k: TOP_K }), bars.el),
    stage('pick', 'forward', 99, 5, 'home-st5-t', 'home-st5-s', null,
      h('div', { class: 'hp-pick-a' }, tx.set(h('div', { class: 'ctl-label' }), 'home-echo'), echo),
      h('div', { class: 'hp-pick-b' },
        h('div', { class: 'hp-actions' }, addBtn, replayBtn),
        tx.set(h('p', { class: 'hp-note' }), 'home-greedy'), announce)));
  const status = tx.set(h('p', { class: 'hp-status', role: 'status' }), 'home-hp-load');
  const errorMsg = tx.set(h('p', { class: 'hp-status hp-error', role: 'alert', hidden: true }), 'home-hp-err');
  host.append(status, errorMsg, flow, tx.set(h('p', { class: 'widget-caption' }), 'home-tiny'));
  host.classList.add('is-loading');
  setStep(99);

  // ---- lighting the stages in order
  function setStep(n) {
    S.step = n;
    for (const el of host.querySelectorAll('[data-s]')) {
      const s = Number(el.dataset.s);
      el.classList.toggle('is-lit', s <= n);
      el.classList.toggle('is-now', s === n);
    }
  }
  function clearTimers() { S.timers.forEach(clearTimeout); S.timers = []; }
  function play() {
    S.played = true;
    clearTimers();
    if (!S.model) return;
    if (prefersReducedMotion()) { setStep(99); return; }
    if (!S.res || S.res.empty) { setStep(1); return; }
    setStep(0);
    let n = 0;
    const tick = () => {
      n += 1;
      setStep(n);
      if (n < S.total) S.timers.push(setTimeout(tick, STEP_MS));
      else S.timers.push(setTimeout(() => setStep(99), STEP_MS));
    };
    S.timers.push(setTimeout(tick, 120));
  }

  // ---- rendering the result
  function renderTokens(res) {
    tbody.replaceChildren();
    emptyMsg.hidden = !res.empty;
    scroll.hidden = res.empty;
    truncMsg.hidden = !(res.truncated && !res.empty);
    if (res.empty) return;
    if (res.truncated) truncMsg.textContent = t(ui, 'home-trunc', { n: S.model.config.contextLength });
    const d = S.model.config.dModel;
    res.ids.forEach((id, i) => {
      const strip = h('div', {
        class: 'hp-strip', role: 'img',
        'aria-label': t(ui, 'home-strip-alt', { tok: quoted(pieceLabel(res.pieces[i])), d }),
        style: { background: heatGradient(heatLevels(res.vectors[i], res.scale)) },
      });
      tbody.append(h('tr', null,
        h('td', { class: 'hp-c-tok', 'data-s': '2' }, h('span', { class: 'chip k-token hp-chip' }, ...pieceNodes(res.pieces[i]))),
        h('td', { class: 'hp-c-id', 'data-s': '2', text: String(id) }),
        h('td', { class: 'hp-c-vec', 'data-s': '3' }, strip)));
    });
    scroll.scrollTop = scroll.scrollHeight; // the end of the text is what the model continues from
  }
  function renderEcho() {
    const tail = S.lastAdded && S.text.endsWith(S.lastAdded) ? S.lastAdded : '';
    const head = S.text.slice(0, S.text.length - tail.length);
    const nl = (x) => x.replace(/\n/g, '↵\n'); // a new line is drawn as ↵, so it is visible at the end
    echo.replaceChildren(...(tail ? [nl(head), h('mark', { class: 'hp-new', text: nl(tail) })] : [nl(head)]));
    echo.scrollTop = echo.scrollHeight;
  }
  function buildBlocks() {
    const part = (kind, s) => h('div', { class: `hp-part k-${kind}`, 'data-s': String(s) },
      h('strong', { text: t(ui, `home-${kind}`) }), h('span', { text: t(ui, `home-${kind}-s`) }));
    blocksBody.replaceChildren(
      h('div', { class: 'hp-blocks' }, Array.from({ length: S.L }, (_, i) => h('div', { class: 'hp-block' },
        h('div', { class: 'hp-block-t', text: t(ui, 'home-block', { i }) /* blocks count from 0 */ }),
        part('attn', 4 + 2 * i), part('mlp', 5 + 2 * i)))),
      h('p', { class: 'hp-note', text: t(ui, 'home-resid') }));
  }
  function update() {
    if (!S.model) return;
    let res;
    try { res = analyze(S.model, S.tok, S.text); } catch { res = { empty: true }; }
    S.res = res;
    renderTokens(res);
    bars.set(res.empty ? null : res.rows);
    renderEcho();
    addBtn.disabled = res.empty;
    replayBtn.disabled = res.empty;
    setStep(S.step); // the new cells take the current lighting
  }

  // ---- actions
  function setText(text) {
    S.text = text;
    S.lastAdded = '';
    input.value = text;
    update();
    play();
  }
  function addTop() {
    if (!S.res || S.res.empty) return;
    const top = S.res.top[0];
    S.lastAdded = S.tok.decode(Int32Array.of(top.id));
    S.text = appendToken(S.tok, S.text, top.id);
    input.value = S.text;
    announce.textContent = t(ui, 'home-added', { tok: quoted(pieceLabel(top.token)) });
    update();
    play();
    if (S.res.empty) announce.textContent = t(ui, 'home-no-text');
    else announce.textContent += ` ${t(ui, 'home-top-says', { tok: quoted(pieceLabel(S.res.top[0].token)), pct: fmtPercent(S.res.top[0].p) })}`;
  }
  input.addEventListener('input', () => {
    S.text = input.value;
    S.lastAdded = '';
    update();
    clearTimeout(S.typing);
    S.typing = setTimeout(play, 600);
  });
  // The first time the widget comes into view, the flow plays once by itself.
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      io.disconnect();
      S.visible = true;
      if (!S.played && S.model) play();
    }, { rootMargin: '0px 0px -30% 0px' });
    io.observe(host);
  }

  onLangChange(() => {
    tx.refresh();
    if (S.model) { buildBlocks(); update(); }
  });

  modelPromise.then(({ model, tokenizer }) => {
    S.model = model; S.tok = tokenizer;
    S.L = model.config.nLayers;
    S.total = 5 + 2 * S.L;
    // Stage numbers: text 1, tokens 2, vectors 3, then attention and MLP of each block, probabilities, pick.
    host.querySelector('.hp-s-probs').dataset.s = String(4 + 2 * S.L);
    host.querySelector('.hp-s-pick').dataset.s = String(5 + 2 * S.L);
    buildBlocks();
    tx.refresh();
    status.hidden = true;
    host.classList.remove('is-loading');
    for (const b of [addBtn, resetBtn, replayBtn]) b.disabled = false;
    update();
    setStep(99);
    host.dataset.state = 'ready';
    if (S.visible && !S.played) play();
  }, () => {
    status.hidden = true;
    errorMsg.hidden = false;
    host.classList.remove('is-loading');
    host.dataset.state = 'error';
  });
}

// ---------------------------------------------------------------- home-learn-loop

function buildLoop(w) {
  const wide = w >= 640;
  const steps = [['forward', 'home-lp-fwd'], ['forward', 'home-lp-loss'], ['backward', 'home-lp-bwd'], ['param', 'home-lp-upd']];
  const bh = 64;
  const mk = (i, x, y, bw) => box(x, y, bw, bh, { kind: steps[i][0], text: t(ui, steps[i][1]), sub: t(ui, `${steps[i][1]}-s`) });
  if (wide) {
    const W = Math.min(w, 880), gap = 44, bw = (W - gap * 3) / 4;
    const y0 = 8, yb = y0 + bh + 34, H = yb + 34;
    const root = svg(W, H, { label: t(ui, 'home-lp-alt') });
    const x = (i) => i * (bw + gap);
    steps.forEach((_, i) => root.append(mk(i, x(i), y0, bw)));
    for (let i = 0; i < 3; i++) root.append(arrow(x(i) + bw + 4, y0 + bh / 2, x(i + 1) - 4, y0 + bh / 2, { kind: steps[i][0] }));
    const xu = x(3) + bw / 2, xf = bw / 2;
    root.append(
      stream(xu, y0 + bh + 2, xu, yb, { kind: 'param' }),
      stream(xu, yb, xf, yb, { kind: 'param' }),
      arrow(xf, yb, xf, y0 + bh + 4, { kind: 'param' }),
      label(W / 2, yb + 18, t(ui, 'home-lp-again'), { size: 13 }));
    return root;
  }
  // Narrow: a 2 x 2 cycle, clockwise: forward, loss (right), backward (down), update (left), then up again.
  const W = w, gapX = 44, gapY = 44, bw = (W - gapX) / 2;
  const y0 = 8, y1 = y0 + bh + gapY, H = y1 + bh + 8;
  const xr = bw + gapX;
  const root = svg(W, H, { label: t(ui, 'home-lp-alt') });
  root.append(mk(0, 0, y0, bw), mk(1, xr, y0, bw), mk(2, xr, y1, bw), mk(3, 0, y1, bw));
  root.append(
    arrow(bw + 4, y0 + bh / 2, xr - 4, y0 + bh / 2, { kind: 'forward' }),
    arrow(xr + bw / 2, y0 + bh + 4, xr + bw / 2, y1 - 4, { kind: 'forward' }),
    arrow(xr - 4, y1 + bh / 2, bw + 4, y1 + bh / 2, { kind: 'backward' }),
    arrow(bw / 2, y1 - 4, bw / 2, y0 + bh + 4, { kind: 'param' }),
    label(W / 2, y0 + bh + gapY / 2, t(ui, 'home-lp-again'), { size: 13 }));
  return root;
}

function mountLoop(host) {
  const tx = makeTexts();
  const diagram = h('div', { class: 'hp-loop' });
  host.append(diagram, tx.set(h('p', { class: 'widget-caption' }), 'home-lp-cap'));
  const handle = mountDiagram(diagram, buildLoop);
  onLangChange(() => { tx.refresh(); handle.rebuild(); });
}

// ---------------------------------------------------------------- chapter cards

function renderChapters(partsHost, playHost) {
  const lang = getLang();
  const root = document.documentElement.dataset.root || './';
  const title = (o) => o.title[lang] || o.title.en;
  const soon = () => h('span', { class: 'home-soon', text: t(ui, 'home-soon') });

  partsHost.replaceChildren(...PARTS.map((part) => {
    const headId = `home-part-h-${part.n}`;
    const items = CHAPTERS.filter((c) => c.part === part.n).map((c) => {
      const num = h('span', { class: 'home-ch-n', text: String(c.num) });
      if (c.status === 'ready') return h('li', null, h('a', { class: 'home-ch', href: root + c.file }, num, h('span', { class: 'home-ch-t', text: title(c) })));
      return h('li', null, h('div', { class: 'home-ch is-planned' }, num, h('span', { class: 'home-ch-t', text: title(c) }), soon()));
    });
    return h('section', { class: 'home-card', 'aria-labelledby': headId },
      h('p', { class: 'home-part-n', text: t(ui, 'home-part', { numeral: part.numeral }) }),
      h('h3', { class: 'home-part-h', id: headId, text: title(part) }),
      h('p', { class: 'home-part-p', text: t(ui, `home-part-${part.n}`) }),
      h('ul', { class: 'home-ch-list' }, items));
  }));
  applyLangToLinks(partsHost);

  playHost.replaceChildren(...PLAYGROUNDS.map((p) => {
    const body = [h('span', { class: 'home-pg-t', text: title(p) }), h('span', { class: 'home-pg-p', text: t(ui, `home-pg-${p.id}`) })];
    if (p.status === 'ready') return h('a', { class: 'home-card home-pg', href: root + p.file }, ...body);
    return h('div', { class: 'home-card home-pg is-planned' }, ...body, soon());
  }));
  applyLangToLinks(playHost);
}

// ---------------------------------------------------------------- start

const found = (name) => document.querySelector(`.widget[data-widget="${name}"]`);
if (found('home-predict')) mountPredict(found('home-predict'));
if (found('home-pipeline')) mountPipeline(found('home-pipeline'));
if (found('home-learn-loop')) mountLoop(found('home-learn-loop'));

const partsHost = document.getElementById('home-parts');
const playHost = document.getElementById('home-play');
if (partsHost && playHost) {
  renderChapters(partsHost, playHost);
  onLangChange(() => renderChapters(partsHost, playHost));
}

// Engine numbers in the prose: computed once, from the fixed example text and the model's own config.
modelPromise.then(({ model, tokenizer }) => {
  fillValues(document.querySelector('article'), proseValues(model, tokenizer));
}, () => { /* the widgets show their own error; the prose keeps its "…" */ });
