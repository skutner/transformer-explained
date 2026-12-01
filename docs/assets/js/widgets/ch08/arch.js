// Widget ch08-architecture: the graph view in architecture mode on a real tape of the demo model, with a "follow one
// token" walk through the blocks. The tape is the demo model run on "The cat sat on the", recorded by the engine.
// The steps are read from the blocks the graph view found in that tape, not written by hand, so the walk always
// matches the picture (and a model with another number of layers would walk through its own blocks).

import { h, prefersReducedMotion } from '../../ui/util.js';
import { t, onLangChange, applyLangToLinks } from '../../ui/i18n.js';
import { button } from '../../ui/controls.js';
import { GraphView } from '../../ui/graph-view.js';
import { shapeText, matrixDims } from '../../ui/graph/tape.js';
import { findPage } from '../../ui/chapters.js';
import S from '../../i18n/ch08.js';
import { show } from './context.js';

const tr = (k, v) => t(S, k, v);

/**
 * "Chapter 3" as a cross-reference: <a data-chapter="ch03">. page.js resolves the ones in the HTML on load; a link made
 * later sets its own href, and only when the page is ready (until then it reads as plain text).
 */
export function chapterLink(n) {
  const id = `ch${String(n).padStart(2, '0')}`;
  const a = h('a', { 'data-chapter': id, text: tr('ch08-chapter', { n }) });
  const page = findPage(id);
  if (page && page.status === 'ready') a.setAttribute('href', (document.documentElement.dataset.root || './') + page.file);
  else { a.classList.add('xref-pending'); a.setAttribute('aria-disabled', 'true'); }
  return a;
}

/** Which chapters explain each kind of block (the kinds of graph/blocks.js), and the caption key. */
const KIND = {
  embedding: { key: 'ch08-st-embedding', chapters: [2, 5] },
  norm: { key: 'ch08-st-norm', chapters: [7] },
  attention: { key: 'ch08-st-attention', chapters: [3, 4, 5] },
  residual: { key: 'ch08-st-add', chapters: [7] },
  mlp: { key: 'ch08-st-mlp', chapters: [6] },
  'final-norm': { key: 'ch08-st-final-norm', chapters: [7] },
  unembedding: { key: 'ch08-st-unembedding', chapters: [2] },
  softmax: { key: 'ch08-st-softmax', chapters: [9, 13] },
};

export function mountArchitecture(host, ctx, { onStep } = {}) {
  const { run, model } = ctx;
  const cfg = model.config;
  const pieces = run.pieces.map(show);
  const lastToken = pieces[pieces.length - 1];

  let gv = null;
  let steps = [];
  let index = 0;
  let timer = 0;
  let ui = null;

  // ---- text of a step ----
  function describe(step) {
    const vars = {
      n: step.layer === null ? '' : step.layer, T: run.T, d: cfg.dModel, V: cfg.vocabSize, token: lastToken,
      id: run.ids[run.T - 1], h: cfg.nHeads, kv: cfg.nKVHeads, f: cfg.mlpHidden, shape: step.shape,
      top: show(run.top[0].token), p: run.top[0].p.toFixed(3),
    };
    if (step.kind === 'start') {
      return { title: tr('ch08-st-start-title'), body: tr('ch08-st-start', { ...vars, tokens: pieces.join(' / ') }), chapters: [1] };
    }
    const info = KIND[step.kind] || KIND.softmax;
    let titleKey = `${info.key}-title`;
    if (step.kind === 'norm') titleKey = step.second ? 'ch08-st-norm2-title' : 'ch08-st-norm1-title';
    if (step.kind === 'residual') titleKey = step.second ? 'ch08-st-add2-title' : 'ch08-st-add1-title';
    let body = tr(info.key, vars);
    if (step.kind === 'embedding') body += ` ${tr(`ch08-st-embedding-pos-${cfg.positions}`, vars)}`;
    if (step.kind === 'norm') body = tr(step.second ? 'ch08-st-norm2' : 'ch08-st-norm1', vars);
    if (step.kind === 'residual') body = tr(step.second ? 'ch08-st-add2' : 'ch08-st-add1', vars);
    if (step.kind === 'norm' || step.kind === 'final-norm') body += ` ${tr(`ch08-st-norm-${cfg.norm}`, vars)}`;
    return { title: tr(titleKey, vars), body, chapters: info.chapters };
  }

  // ---- showing a step ----
  function show_(i, { fromUser = false } = {}) {
    index = Math.max(0, Math.min(steps.length - 1, i));
    const step = steps[index];
    if (!fromUser && gv.filter) gv.setFilter(null); // following the token shows the whole graph again
    gv.showForward(step.lastOp);
    renderCaption();
    onStep?.(index, step);
  }

  function renderCaption() {
    const step = steps[index];
    const d = describe(step);
    ui.count.textContent = tr('ch08-ar-count', { i: index + 1, n: steps.length });
    ui.title.textContent = d.title;
    const links = d.chapters.map((n, k) => [k ? (k === d.chapters.length - 1 ? tr('ch08-and') : ', ') : '', chapterLink(n)]);
    ui.body.replaceChildren(
      document.createTextNode(d.body),
      ...(links.length ? [document.createTextNode(` ${tr('ch08-read-more')} `), ...links.flat().map((x) => (typeof x === 'string' ? document.createTextNode(x) : x)), document.createTextNode('.')] : []),
    );
    applyLangToLinks(ui.body);
    ui.shape.textContent = step.shape ? tr('ch08-ar-shape', { shape: step.shape }) : '';
    // a button that is disabled or hidden loses the keyboard: hand it to the one that takes its place
    const had = [ui.back, ui.next, ui.restart].find((b) => b === document.activeElement);
    ui.back.disabled = index === 0;
    ui.next.disabled = index === steps.length - 1;
    ui.restart.hidden = index !== steps.length - 1;
    ui.next.hidden = index === steps.length - 1;
    if (had && (had.disabled || had.hidden)) (index === steps.length - 1 ? ui.restart : index === 0 ? ui.next : had === ui.back ? ui.next : ui.back).focus({ preventScroll: true });
    ui.root.dataset.step = String(index);
    ui.root.dataset.kind = step.kind;
  }

  function stopPlay() {
    clearInterval(timer);
    timer = 0;
    if (!ui) return;
    ui.play.querySelector('span')?.replaceChildren(document.createTextNode(tr('ch08-ar-play')));
    ui.play.setAttribute('aria-pressed', 'false');
  }
  function startPlay() {
    if (prefersReducedMotion()) return;
    if (index >= steps.length - 1) show_(0);
    ui.play.querySelector('span')?.replaceChildren(document.createTextNode(tr('ch08-ar-pause')));
    ui.play.setAttribute('aria-pressed', 'true');
    timer = setInterval(() => {
      if (index >= steps.length - 1) { stopPlay(); return; }
      show_(index + 1);
    }, 2600);
  }

  // ---- building ----
  function buildSteps() {
    const idx = (id) => gv.opIndex.get(id);
    const list = gv.groups.blocks
      .filter((b) => b.opIds.length > 0)
      .map((b) => ({ block: b, firstOp: Math.min(...b.opIds.map(idx)), lastOp: Math.max(...b.opIds.map(idx)) }))
      .sort((a, b) => a.firstOp - b.firstOp);
    const seenNorm = new Map(), seenAdd = new Map();
    steps = [{ kind: 'start', blockId: null, lastOp: -1, layer: null, shape: '' }];
    for (const { block, lastOp } of list) {
      const kind = block.kind;
      const step = { kind, blockId: block.id, lastOp, layer: block.layer, shape: block.outShape ? shapeText(block.outShape) : '', second: false };
      if (kind === 'norm') { const n = seenNorm.get(block.layer) || 0; step.second = n === 1; seenNorm.set(block.layer, n + 1); }
      if (kind === 'residual') { const n = seenAdd.get(block.layer) || 0; step.second = n === 1; seenAdd.set(block.layer, n + 1); }
      steps.push(step);
    }
  }

  function describeNode(node) {
    // Rows that are tokens get the token's name; the others are numbered by the table
    const { rows } = matrixDims(node.shape);
    return rows === run.T ? { rowLabels: pieces } : null;
  }

  function build() {
    stopPlay();
    gv?.destroy();
    const back = button({ label: tr('ch08-ar-back'), onClick: () => { stopPlay(); show_(index - 1); } });
    const next = button({ label: tr('ch08-ar-next'), variant: 'primary', onClick: () => { stopPlay(); show_(index + 1); } });
    const restart = button({ label: tr('ch08-ar-restart'), variant: 'primary', onClick: () => { stopPlay(); show_(0); } });
    const play = button({ label: tr('ch08-ar-play'), onClick: () => (timer ? stopPlay() : startPlay()) });
    play.setAttribute('aria-pressed', 'false');
    play.hidden = prefersReducedMotion();
    ui = {
      back, next, restart, play,
      count: h('span', { class: 'ch08-ar-count' }),
      title: h('h3', { class: 'ch08-ar-title' }),
      shape: h('p', { class: 'ch08-ar-shape' }),
      body: h('p', { class: 'ch08-ar-body' }),
    };
    ui.root = h('div', { class: 'ch08-ar-steps', role: 'group', 'aria-label': tr('ch08-ar-label') },
      h('div', { class: 'ch08-ar-head' }, ui.count, h('div', { class: 'ch08-ar-buttons' }, back, next, restart, play)),
      ui.title, ui.body, ui.shape);
    const gvHost = h('div', { class: 'ch08-gv' });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch08-ar-title') }),
      ui.root, gvHost,
      h('p', { class: 'widget-caption', text: tr('ch08-ar-caption', { token: lastToken, T: run.T }) }));
    gv = new GraphView(gvHost, {
      tape: run.tape, mode: 'architecture', detail: true, describeNode, height: 'clamp(340px, 54dvh, 620px)',
      onSelect: (info) => {
        if (info.kind === 'block' && info.user) {
          const i = steps.findIndex((s) => s.blockId === info.id);
          if (i >= 0) { stopPlay(); show_(i, { fromUser: true }); }
        }
      },
    });
    buildSteps();
    show_(0);
  }

  build();
  onLangChange(() => { const i = index, wasPlaying = !!timer; build(); show_(i); if (wasPlaying) startPlay(); }); // the walk goes on where it was

  return {
    get gv() { return gv; },
    get steps() { return steps; },
    get index() { return index; },
    step: (n = 1) => { stopPlay(); show_(index + n); },
    goto: (i) => { stopPlay(); show_(i); },
    play: startPlay,
    stop: stopPlay,
    activeBlock: () => host.querySelector('.gv-block.is-active')?.dataset.block || null,
  };
}
