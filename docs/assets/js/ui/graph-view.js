// Graph view: the architecture of a model and its computation graph, drawn from a real tape (PLAN.md section 6).
//
//   const gv = new GraphView(container, { tape, mode: 'computation', onSelect, detail: true });
//   gv.setTape(newTape);          // same structure: the picture stays where it is; another structure: laid out again
//   gv.showForward(i);            // the i-th operation of the tape (tapeOps order) is being computed; earlier ones are done
//   gv.showBackward(i);           // the gradient has reached the i-th operation; later ones are done (reverse order)
//   gv.select(id); gv.fit(); gv.setMode('architecture'); gv.destroy();
//
// Wide containers show the architecture beside the computation graph (graph left to right); narrow ones show one view
// at a time with a switch (graph top to bottom). Each view pans and zooms by wheel, drag, pinch and keys. Labels are 12 px
// or more at scale 1; zoomed out below that, labels are hidden rather than shrunk.

import { h, onResize, cssVar, makeRamp, contrastRatio, parseHex, rgbCss, onThemeChange, prefersReducedMotion, formatNumber, uid, clamp } from './util.js';
import { el } from './svg.js';
import { t, onLangChange } from './i18n.js';
import { segmented } from './controls.js';
import { icon } from './icons.js';
import { openDetail } from './detail-panel.js';
import { showTooltipAt, hideTooltip } from './tooltip.js';
import strings from '../i18n/graph-view.js';
import {
  isLeaf, tapeOps, nodeRoles, nodeLines, shapeText, tensorStats,
} from './graph/tape.js';
import { groupBlocks, subgraph, wholeGraph } from './graph/blocks.js';
import { layoutGraph, boxSize } from './graph/layout.js';
import {
  fitTransform, zoomAt, panBy, reveal, clampPan, pinch, applyPinch, neighborInDirection, MIN_K, MAX_K,
} from './graph/viewport.js';
import { tensorBlock, formatterFor } from './graph/tensor-view.js';

const WIDE_AT = 800; // container width from which the two views sit side by side
const LR_AT = 480; // a single view this wide or wider runs left to right
const TAP_SLOP = 6; // px a pointer may move and still be a tap
const ANIM_MS = 650; // the flow along the edges of the active step
const BLOCK_W = 150;
const BLOCK_H = 44;
const ADD_H = 30; // the residual adds are thin: they carry no shape line
// A layer group's frame starts FRAME_TOP above its first box; the gap between layers is wider than that, so the frame's top edge keeps
// ARCH_LAYER_GAP - FRAME_TOP (14 px) of clearance from the box above (it was 2 px: the frame touched the Embedding box).
const FRAME_TOP = 24;
const ARCH_LAYER_GAP = 38;

export class GraphView {
  /**
   * @param {HTMLElement} container
   * @param {{
   *   tape: {nodes: object[]}, mode?: 'architecture' | 'computation',
   *   onSelect?: (info: {kind: 'node' | 'block', id: any, node?: object, block?: object, user: boolean}) => void,
   *   detail?: boolean, describeNode?: (node: object) => {rowLabels?: string[], colLabels?: string[]} | null,
   *   attention?: 'merged' | 'parts', direction?: 'auto' | 'lr' | 'tb', height?: string,
   * }} options
   */
  constructor(container, options = {}) {
    this.container = container;
    this.opts = { mode: 'computation', detail: true, describeNode: null, attention: 'merged', direction: 'auto', onSelect: null, height: null, ...options };
    this.mode = this.opts.mode === 'architecture' ? 'architecture' : 'computation';
    this.wide = false;
    this.dir = 'lr';
    this.filter = null; // block id the computation graph is cut down to
    this.progress = { phase: 'all', index: -1 };
    this.selectedIndex = null; // tape index of the selected node
    this.selectedBlock = null;
    this.signature = '';
    this.tape = null;
    this._raf = 0;
    this._anim = null;
    this._tween = null;
    this._stops = [];
    this._full = null;
    this.flow = true;
    this.id = uid('gv');
    this.panes = {};
    this._build();
    this.setTape(options.tape || { nodes: [] });
  }

  // ----------------------------------------------------------------------------- public API

  /** Replace the tape. The same structure keeps the view where it is (numbers and gradients update in place). */
  setTape(tape) {
    const nodes = tape.nodes;
    const index = new Map(nodes.map((n, i) => [n.id, i]));
    const signature = nodes.map((n) => `${n.op}:${n.path}:${n.shape.join('x')}:${n.inputs.map((i) => index.get(i)).join(',')}`).join('|');
    const same = signature === this.signature && this.tape;
    this.tape = tape;
    this.index = index; // node id -> tape index
    this.ops = tapeOps(tape);
    this.opIndex = new Map(this.ops.map((n, i) => [n.id, i]));
    this.roles = nodeRoles(tape);
    this._computeStats();
    // The groups hold this tape's node ids, which change with every recorded tape, so they are made again each time.
    this.groups = groupBlocks(tape, { attention: this.opts.attention });
    if (!same) {
      this.signature = signature;
      this.filter = null;
      this.selectedIndex = null;
      this.selectedBlock = null;
      this._rebuildPanes({ resetView: true });
    } else {
      this._rebindNodes();
    }
    this._applyState();
    this._updateToolbar();
    return this;
  }

  /** The operation at `stepIndex` (in tapeOps order) is being computed: it is highlighted, earlier ones are done. */
  showForward(stepIndex) {
    this.progress = { phase: 'forward', index: stepIndex };
    this._applyState();
    this._announceProgress();
    this._playFlow();
    this._followProgress();
  }

  /** The gradient has reached the operation at `stepIndex` (in tapeOps order); the later ones are done. */
  showBackward(stepIndex) {
    this.progress = { phase: 'backward', index: stepIndex };
    this._applyState();
    this._announceProgress();
    this._playFlow();
    this._followProgress();
  }

  /** Switch the flow animation along the edges on or off (a page that plays fast steps turns it off). */
  setFlow(on) {
    this.flow = !!on;
    if (!this.flow) this._stopFlow();
  }

  /** Back to the plain picture: everything computed, nothing highlighted. */
  clearProgress() {
    this.progress = { phase: 'all', index: -1 };
    this._stopFlow();
    this._applyState();
  }

  /**
   * Select a node (its tape id) or a block (its string id from the architecture view). Does not open the detail panel:
   * only the reader's own click, tap or Enter does.
   */
  select(id, { reveal: doReveal = true } = {}) {
    if (typeof id === 'string') return this._selectBlock(id, { user: false });
    if (id === null || id === undefined) { this._clearSelection(); return; }
    const i = this.index.get(id);
    if (i === undefined) return;
    this._selectNode(i, { user: false, reveal: doReveal });
  }

  /** Show the whole graph in each visible view. */
  fit() {
    for (const key of ['arch', 'comp']) {
      const pane = this.panes[key];
      if (!this._visible(pane)) continue;
      this._tweenTo(pane, fitTransform(pane.content, pane.size, { pad: 14, maxK: 1 }));
    }
  }

  /** In a narrow container: which of the two views is shown. In a wide one both are shown and this is remembered. */
  setMode(mode) {
    hideTooltip(this);
    this.mode = mode === 'architecture' ? 'architecture' : 'computation';
    this.switch?.set(this.mode, { silent: true });
    this._layoutPanes();
  }

  /** Cut the computation graph down to one architecture block (its string id), or null for all of it. */
  setFilter(blockId) {
    hideTooltip(this);
    this.filter = blockId || null;
    this.selectedBlock = this.filter;
    this._rebuildComp({ resetView: true });
    this._applyState();
    this._updateToolbar();
  }

  destroy() {
    this._exitFullScreen();
    for (const s of this._stops) s();
    this._stops = [];
    document.removeEventListener('keydown', this._onDocKey);
    this._stopFlow();
    for (const pane of Object.values(this.panes)) cancelAnimationFrame(pane._tweenRaf || 0);
    hideTooltip(this);
    this._detail?.close();
    this.root.remove();
  }

  // ----------------------------------------------------------------------------- building the DOM

  _build() {
    this.live = h('div', { class: 'visually-hidden', 'aria-live': 'polite', role: 'status' });
    this.switch = segmented({
      label: t(strings, 'gv-views'),
      options: [{ value: 'architecture', label: t(strings, 'gv-view-arch') }, { value: 'computation', label: t(strings, 'gv-view-comp') }],
      value: this.mode,
      onChange: (v) => this.setMode(v),
    });
    this.switchBox = h('div', { class: 'gv-switch' }, this.switch.el);
    this.filterText = h('span', { class: 'gv-filter-text' });
    this.filterBtn = h('button', { type: 'button', class: 'btn btn-small', text: t(strings, 'gv-show-all') });
    this.filterBtn.addEventListener('click', () => this.setFilter(null));
    this.filterBox = h('div', { class: 'gv-filter', hidden: true }, this.filterText, this.filterBtn);

    const tool = (cls, children, onClick, label) => {
      const b = h('button', { type: 'button', class: ['btn', cls], 'aria-label': label || null, title: label || null }, ...[children].flat());
      b.addEventListener('click', onClick);
      return b;
    };
    this.zoomOutBtn = tool('btn-icon', icon('minus', { size: 18 }), () => this._zoomButtons(1 / 1.35), t(strings, 'gv-zoom-out'));
    this.zoomInBtn = tool('btn-icon', icon('plus', { size: 18 }), () => this._zoomButtons(1.35), t(strings, 'gv-zoom-in'));
    this.fitBtn = tool('btn-small', h('span', { text: t(strings, 'gv-fit') }), () => this.fit(), t(strings, 'gv-fit-title'));
    this.fullBtn = tool('btn-small', h('span', { text: t(strings, 'gv-full') }), () => this._toggleFullScreen());
    this.fullBtn.setAttribute('aria-pressed', 'false');
    this.tools = h('div', { class: 'gv-tools' }, this.zoomOutBtn, this.zoomInBtn, this.fitBtn, this.fullBtn);
    this.toolbar = h('div', { class: 'gv-toolbar', role: 'toolbar', 'aria-label': t(strings, 'gv-label') }, this.switchBox, this.filterBox, this.tools);

    for (const key of ['arch', 'comp']) this.panes[key] = this._makePane(key);
    this.panesEl = h('div', { class: 'gv-panes' }, this.panes.arch.root, this.panes.comp.root);

    this.legendText = h('span', { class: 'gv-legend-text' });
    this.legendBar = h('span', { class: 'gv-legend-bar', 'aria-hidden': 'true' });
    this.legendLow = h('span', { class: 'gv-legend-end', text: t(strings, 'gv-legend-low') });
    this.legendHigh = h('span', { class: 'gv-legend-end', text: t(strings, 'gv-legend-high') });
    // "small [bar] large" is one unit that never breaks across lines (the layout rules are in graph-view.css, which the
    // shared-UI owner does not edit; these inline styles do the same job for this one group).
    this.legendScale = h('span', { class: 'gv-legend-scale', style: { display: 'inline-flex', alignItems: 'center', gap: 'var(--space-2)', whiteSpace: 'nowrap' } }, this.legendLow, this.legendBar, this.legendHigh);
    this.legend = h('div', { class: 'gv-legend' }, this.legendText, this.legendScale);
    this.hint = h('p', { class: 'gv-hint', id: `${this.id}-hint`, text: t(strings, 'gv-keys') });

    this.root = h('div', { class: 'gv', dataset: { mode: this.mode, layout: 'narrow' } }, this.toolbar, this.panesEl, this.legend, this.hint, this.live);
    if (this.opts.height) this.root.style.setProperty('--gv-pane-h', this.opts.height);
    this.container.append(this.root);

    this._stops.push(onResize(this.root, (w) => this._setWide(w >= WIDE_AT)));
    this._stops.push(onThemeChange(() => { this._applyState(); }));
    this._stops.push(onLangChange(() => this._relabel()));
    // Escape leaves full screen. It is handled on the document and is not stopped, so the shared tooltip closes too;
    // an open detail panel handles Escape first (it listens in the capture phase) and closes alone.
    this._onDocKey = (e) => { if (e.key === 'Escape' && this._full && !e.defaultPrevented) { e.preventDefault(); this._exitFullScreen(); } };
    document.addEventListener('keydown', this._onDocKey);
    this._setWide(this.container.clientWidth >= WIDE_AT);
  }

  _makePane(key) {
    const world = el('g', { class: 'gv-world' });
    const frames = el('g', { class: 'gv-frames' });
    const edges = el('g', { class: 'gv-edges' });
    const nodes = el('g', { class: 'gv-nodes' });
    const frameLabels = el('g', { class: 'gv-frame-labels' }); // above the edges, so an edge never runs over a group label
    world.append(frames, edges, frameLabels, nodes);
    const svgEl = el('svg', {
      class: 'gv-svg', tabindex: '0', role: 'listbox', 'aria-label': t(strings, key === 'arch' ? 'gv-pane-arch' : 'gv-pane-comp'),
      'aria-describedby': `${this.id}-hint`, focusable: 'true',
    });
    svgEl.append(world);
    const lodHint = h('p', { class: 'gv-lod', hidden: true, text: t(strings, 'gv-lod-hint') });
    const root = h('div', { class: 'gv-pane', dataset: { pane: key } }, svgEl, lodHint);
    const pane = {
      key, root, svg: svgEl, world, frames, frameLabels, edges, nodes, lodHint,
      size: { w: 0, h: 0 }, content: { w: 0, h: 0 }, tf: { k: 1, x: 0, y: 0 }, hasView: false,
      layout: null, items: [], itemById: new Map(), edgeEls: [], userMoved: false,
    };
    this._stops.push(onResize(svgEl, (w, hh) => this._paneResized(pane, w, hh)));
    this._attachSurface(pane);
    return pane;
  }

  // ----------------------------------------------------------------------------- layout of panes and direction

  _setWide(wide) {
    // The narrow single-view height cap (_initialView) must not survive into the wide layout or full screen.
    if (wide || this._full) for (const p of Object.values(this.panes || {})) if (p?.root) p.root.style.height = '';
    const dir = this._direction(wide);
    const changed = wide !== this.wide || dir !== this.dir;
    this.wide = wide;
    this.root.dataset.layout = wide ? 'wide' : 'narrow';
    this._layoutPanes();
    if (changed && this.tape) {
      const dirChanged = dir !== this.dir;
      this.dir = dir;
      if (dirChanged) this._rebuildComp({ resetView: true });
      this._applyState();
    }
  }

  _direction(wide = this.wide) {
    if (this.opts.direction === 'lr' || this.opts.direction === 'tb') return this.opts.direction;
    const w = this.root.clientWidth || this.container.clientWidth || 0;
    const compWidth = wide ? w - 300 : w;
    return compWidth >= LR_AT ? 'lr' : 'tb';
  }

  _layoutPanes() {
    const showArch = this.wide || this.mode === 'architecture';
    const showComp = this.wide || this.mode === 'computation';
    this.panes.arch.root.hidden = !showArch;
    this.panes.comp.root.hidden = !showComp;
    this.root.dataset.mode = this.mode;
    this.switchBox.hidden = this.wide;
    // Direction depends on the room the computation view has
    const dir = this._direction();
    if (dir !== this.dir && this.tape) {
      this.dir = dir;
      this._rebuildComp({ resetView: true });
      this._applyState();
    }
  }

  _visible(pane) {
    return !pane.root.hidden && pane.size.w > 0 && pane.size.h > 0;
  }

  _paneResized(pane, w, hh) {
    const wasHidden = pane.size.w <= 0 || pane.size.h <= 0;
    pane.size = { w, h: hh };
    if (w <= 0 || hh <= 0) return;
    if (!pane.hasView && pane.layout) this._initialView(pane);
    else if (pane.hasView) {
      this._setTransform(pane, pane.tf); // refresh the label-hiding state
      // A view that was hidden (another tab) did not follow the steps meanwhile: catch up
      if (wasHidden) this._followProgress({ instant: true });
    }
    // A single view got wider or narrower than the left-to-right threshold: draw again in the better direction
    if (pane.key === 'comp') {
      const dir = this._direction();
      if (dir !== this.dir && this.tape) { this.dir = dir; this._rebuildComp({ resetView: true }); this._applyState(); }
    }
  }

  // ----------------------------------------------------------------------------- building the pictures

  _rebuildPanes({ resetView }) {
    this._rebuildArch({ resetView });
    this._rebuildComp({ resetView });
  }

  _blockLabel(block) {
    return t(strings, `gv-block-${block.kind}`);
  }

  _rebuildArch({ resetView }) {
    const pane = this.panes.arch;
    const { blocks, frames, edges } = this.groups;
    const spec = blocks.map((b) => ({ id: b.id, inputs: edges.filter((e) => e.to === b.id).map((e) => e.from), w: BLOCK_W, h: b.kind === 'residual' ? ADD_H : BLOCK_H }));
    const layout = layoutGraph(spec, { direction: 'tb', layerGap: ARCH_LAYER_GAP, nodeGap: 26, padding: 18 });
    const byId = new Map(layout.nodes.map((n) => [n.id, n]));
    pane.layout = layout;
    pane.content = { w: layout.width, h: layout.height };
    pane.frames.replaceChildren();
    pane.frameLabels.replaceChildren();
    pane.edges.replaceChildren();
    pane.nodes.replaceChildren();
    pane.items = [];
    pane.itemById = new Map();
    pane.edgeEls = [];

    for (const f of frames) {
      const rs = f.blockIds.map((id) => byId.get(id));
      const x0 = Math.min(...rs.map((r) => r.x)) - 28, x1 = Math.max(...rs.map((r) => r.x + r.w)) + 18;
      const y0 = Math.min(...rs.map((r) => r.y)) - FRAME_TOP, y1 = Math.max(...rs.map((r) => r.y + r.h)) + 14;
      pane.frames.append(el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 14, class: 'gv-frame-box' }));
      // The label runs up the left margin of the group: edges enter and leave a group at the top, the bottom and the
      // right (skip connections), never on the left, so no edge crosses it.
      pane.frameLabels.append(el('text', { x: x0 + 17, y: y0 + 14, transform: `rotate(-90 ${x0 + 17} ${y0 + 14})`, 'text-anchor': 'end', class: 'gv-frame-label', 'data-frame': f.layer, text: t(strings, 'gv-frame', { n: f.layer }) /* blocks count from 0, like the chapters and the module paths */ }));
    }
    for (const e of layout.edges) pane.edges.append(this._edgeEl(pane, e, 'tb', e.from, e.to));
    this.groups.blocks.forEach((b, i) => {
      const n = byId.get(b.id);
      const g = el('g', {
        class: ['gv-node', 'gv-block', `k-${b.role}`], transform: `translate(${n.x} ${n.y})`, 'data-block': b.id, role: 'option',
        id: `${this.id}-b${i}`, 'aria-selected': 'false', 'aria-label': `${this._blockLabel(b)}, ${t(strings, 'gv-ops', { n: b.opIds.length })}`,
      }, [
        // an invisible touch target: every block is at least 44 px tall to tap, however thin it is drawn
        n.h < 44 ? el('rect', { class: 'gv-hit', x: 0, y: (n.h - 44) / 2, width: n.w, height: 44 }) : null,
        el('rect', { class: 'gv-shape', width: n.w, height: n.h, rx: b.kind === 'residual' ? 15 : 10 }),
        el('text', { class: 'gv-t1', x: n.w / 2, y: b.kind === 'residual' ? n.h / 2 : n.h / 2 - 7, 'text-anchor': 'middle', text: this._blockLabel(b) }),
        b.kind === 'residual' ? null : el('text', { class: 'gv-t2', x: n.w / 2, y: n.h / 2 + 9, 'text-anchor': 'middle', text: b.outShape ? shapeText(b.outShape) : '' }),
      ]);
      pane.nodes.append(g);
      const item = { key: b.id, g, rect: n, block: b, label: g.querySelector('.gv-t1') };
      pane.items.push(item);
      pane.itemById.set(b.id, item);
    });
    // A new language only changes the labels: the reader's zoom and pan stay
    if (resetView) pane.hasView = false;
    if (!pane.hasView && pane.size.w > 0) this._initialView(pane);
  }

  _rebuildComp({ resetView }) {
    const pane = this.panes.comp;
    const whole = !this.filter;
    const block = this.filter ? this.groups.blocks.find((b) => b.id === this.filter) : null;
    const sub = block ? subgraph(this.tape, block.nodeIds) : wholeGraph(this.tape);
    const spec = sub.nodes.map(({ node, inputs }) => {
      const i = this.index.get(node.id);
      return { id: i, inputs: inputs.map((x) => this.index.get(x)), ...boxSize(nodeLines(node)) };
    });
    const layout = layoutGraph(spec, { direction: this.dir, layerGap: this.dir === 'lr' ? 48 : 34, nodeGap: 14, padding: 14 });
    const byIdx = new Map(layout.nodes.map((n) => [n.id, n]));
    pane.layout = layout;
    pane.content = { w: layout.width, h: layout.height };
    pane.edges.replaceChildren();
    pane.nodes.replaceChildren();
    pane.items = [];
    pane.itemById = new Map();
    pane.edgeEls = [];
    for (const e of layout.edges) pane.edges.append(this._edgeEl(pane, e, this.dir, e.from, e.to));
    sub.nodes.forEach(({ node, ghost }) => {
      const i = this.index.get(node.id);
      const n = byIdx.get(i);
      const lines = nodeLines(node);
      const role = this.roles.get(node.id);
      const leaf = isLeaf(node);
      const g = el('g', {
        class: ['gv-node', `k-${role}`, leaf && 'is-leaf', ghost && 'is-ghost'], transform: `translate(${n.x} ${n.y})`, 'data-i': i,
        role: 'option', id: `${this.id}-n${i}`, 'aria-selected': 'false',
      }, [
        el('rect', { class: 'gv-shape', width: n.w, height: n.h, rx: leaf ? 14 : 8 }),
        node.op === 'param' ? el('rect', { class: 'gv-inner', x: 3, y: 3, width: n.w - 6, height: n.h - 6, rx: 11 }) : null,
        el('text', { class: 'gv-t1', x: n.w / 2, y: n.h / 2 - 7, 'text-anchor': 'middle', text: lines[0] }),
        el('text', { class: 'gv-t2', x: n.w / 2, y: n.h / 2 + 9, 'text-anchor': 'middle', text: lines[1] }),
      ]);
      pane.nodes.append(g);
      const item = { key: i, g, rect: n, i, ghost };
      pane.items.push(item);
      pane.itemById.set(i, item);
    });
    this._labelNodes(pane);
    if (resetView) pane.hasView = false;
    if (pane.size.w > 0 && !pane.hasView) this._initialView(pane);
    this._updateAria(pane);
  }

  /** Same structure, new numbers: refresh what depends on the tape's nodes. */
  _rebindNodes() {
    this._labelNodes(this.panes.comp);
    const byId = new Map(this.groups.blocks.map((b) => [b.id, b]));
    for (const item of this.panes.arch.items) item.block = byId.get(item.key) || item.block;
  }

  _labelNodes(pane) {
    for (const item of pane.items) {
      if (item.i === undefined) continue;
      const node = this.tape.nodes[item.i];
      item.g.setAttribute('aria-label', `${node.op}${node.path ? ` ${node.path}` : ''}, ${shapeText(node.shape)}`);
    }
  }

  _updateAria(pane) {
    pane.svg.setAttribute('aria-orientation', pane.key === 'comp' && this.dir === 'tb' ? 'vertical' : 'horizontal');
  }

  _edgeEl(pane, e, dir, from, to) {
    const pts = e.points;
    let d = `M${pts[0].x} ${pts[0].y}`;
    for (let k = 1; k < pts.length; k++) {
      const a = pts[k - 1], b = pts[k];
      if (dir === 'lr') { const m = (b.x - a.x) / 2; d += ` C${a.x + m} ${a.y} ${b.x - m} ${b.y} ${b.x} ${b.y}`; }
      else { const m = (b.y - a.y) / 2; d += ` C${a.x} ${a.y + m} ${b.x} ${b.y - m} ${b.x} ${b.y}`; }
    }
    const end = pts[pts.length - 1];
    const s = 7;
    const head = dir === 'lr'
      ? `${end.x},${end.y} ${end.x - s * 1.5},${end.y - s * 0.7} ${end.x - s * 1.5},${end.y + s * 0.7}`
      : `${end.x},${end.y} ${end.x - s * 0.7},${end.y - s * 1.5} ${end.x + s * 0.7},${end.y - s * 1.5}`;
    const path = el('path', { class: 'gv-edge-line', d });
    const g = el('g', { class: 'gv-edge', 'data-from': from, 'data-to': to }, [path, el('polygon', { class: 'gv-edge-head', points: head })]);
    pane.edgeEls.push({ g, path, from, to });
    return g;
  }

  // ----------------------------------------------------------------------------- state: colors, done, active

  _computeStats() {
    this.stats = new Map();
    let maxData = 0, maxGrad = 0;
    for (const n of this.tape.nodes) {
      const data = tensorStats(n.tensor.data);
      const grad = n.tensor.grad ? tensorStats(n.tensor.grad) : null;
      this.stats.set(n.id, { data, grad });
      if (data.rms > maxData) maxData = data.rms;
      if (grad && grad.rms > maxGrad) maxGrad = grad.rms;
    }
    this.maxData = maxData || 1;
    this.maxGrad = maxGrad || 1;
  }

  _colors() {
    const seq = makeRamp([0, 1, 2, 3, 4, 5, 6].map((i) => cssVar(`--seq-${i}`)));
    const back = makeRamp([cssVar('--surface'), cssVar('--series-8')]);
    this.rampFwd = seq;
    this.rampBwd = back;
    this.inkDark = parseHex('#0b0b0b');
    this.inkLight = parseHex('#ffffff');
    // the legend bar
    const stops = (ramp) => Array.from({ length: 8 }, (_, i) => rgbCss(ramp(i / 7))).join(', ');
    this.legendBar.style.background = `linear-gradient(to right, ${stops(this.progress.phase === 'backward' ? back : seq)})`;
  }

  /** 0..1 from a root-mean-square against the largest one, over 2.5 decades. */
  _level(rms, max) {
    if (!(rms > 0)) return 0;
    return clamp(1 + Math.log10(rms / max) / 2.5, 0.04, 1);
  }

  _fillFor(node, backward) {
    const st = this.stats.get(node.id);
    const s = backward ? st.grad : st.data;
    if (!s) return null;
    const level = backward ? this._level(s.rms, this.maxGrad) : this._level(s.rms, this.maxData);
    const rgb = (backward ? this.rampBwd : this.rampFwd)(level);
    const ink = contrastRatio(rgb, this.inkDark) >= contrastRatio(rgb, this.inkLight) ? '#0b0b0b' : '#ffffff';
    return { fill: rgbCss(rgb), ink };
  }

  /** Classes and colors of every node and edge for the current step. */
  _applyState() {
    if (!this.tape) return;
    this._colors();
    const { phase, index } = this.progress;
    const backward = phase === 'backward';
    this.root.dataset.phase = phase;
    this.legendText.textContent = t(strings, backward ? 'gv-legend-backward' : 'gv-legend-forward');

    const opIdxOf = (node) => this.opIndex.get(node.id);
    // for each leaf: the op indexes that use it (a gradient is complete once all of them have been passed)
    const users = this._leafUsers();

    const nodeState = (node) => {
      const i = this.index.get(node.id);
      if (phase === 'all') return { done: true, active: false, colored: true, backward: false };
      if (phase === 'forward') {
        if (isLeaf(node)) return { done: true, active: false, colored: true, backward: false };
        const oi = opIdxOf(node);
        return { done: oi <= index, active: oi === index, colored: oi <= index, backward: false };
      }
      // backward: reverse order, from the last op down to `index`
      if (isLeaf(node)) {
        const us = users.get(i) || [];
        const ready = us.length > 0 && us.every((u) => u >= index);
        return { done: true, active: false, colored: ready, backward: true };
      }
      const oi = opIdxOf(node);
      return { done: true, active: oi === index, colored: oi >= index, backward: true };
    };

    const states = new Map();
    for (const n of this.tape.nodes) states.set(n.id, nodeState(n));

    for (const item of this.panes.comp.items) {
      const node = this.tape.nodes[item.i];
      const st = states.get(node.id);
      const paint = st.colored ? this._fillFor(node, st.backward) : null;
      const g = item.g;
      g.classList.toggle('is-done', st.done && st.colored);
      g.classList.toggle('is-todo', !(st.done && st.colored));
      g.classList.toggle('is-active', st.active);
      g.classList.toggle('is-bwd', st.backward && st.colored);
      g.classList.toggle('is-selected', this.selectedIndex === item.i);
      g.setAttribute('aria-selected', String(this.selectedIndex === item.i));
      if (paint) { g.style.setProperty('--gv-fill', paint.fill); g.style.setProperty('--gv-ink', paint.ink); }
      else { g.style.removeProperty('--gv-fill'); g.style.removeProperty('--gv-ink'); }
    }
    // edges: lit when both ends are computed; the ones into (forward) or out of (backward) the active node are "flowing"
    const activeNode = this._activeNode();
    for (const e of this.panes.comp.edgeEls) {
      const a = this.tape.nodes[e.from], b = this.tape.nodes[e.to];
      const sa = states.get(a.id), sb = states.get(b.id);
      e.g.classList.toggle('is-lit', sa.done && sa.colored && sb.done && sb.colored);
      const flowing = activeNode && ((phase === 'forward' && b === activeNode) || (phase === 'backward' && b === activeNode));
      e.g.classList.toggle('is-flow', !!flowing);
      e.g.classList.toggle('is-bwd', phase === 'backward');
    }
    this._applyArchState(states);
    this.root.classList.toggle('is-bwd', backward);
  }

  _leafUsers() {
    if (this._usersTape === this.tape) return this._usersMap;
    const map = new Map();
    this.tape.nodes.forEach((n) => {
      const oi = this.opIndex.get(n.id);
      if (oi === undefined) return;
      for (const input of n.inputs) {
        const i = this.index.get(input);
        if (!map.has(i)) map.set(i, []);
        map.get(i).push(oi);
      }
    });
    this._usersTape = this.tape;
    this._usersMap = map;
    return map;
  }

  _activeNode() {
    const { phase, index } = this.progress;
    if (phase === 'all' || index < 0) return null;
    return this.ops[index] || null;
  }

  _applyArchState(states) {
    const { phase, index } = this.progress;
    const active = this._activeNode();
    for (const item of this.panes.arch.items) {
      const b = item.block;
      let done = false, isActive = false;
      if (phase === 'all') done = true;
      else {
        const ids = b.opIds;
        isActive = !!active && ids.includes(active.id);
        if (ids.length === 0) done = true;
        else if (phase === 'forward') done = ids.every((id) => this.opIndex.get(id) <= index);
        else done = ids.every((id) => this.opIndex.get(id) >= index);
      }
      const g = item.g;
      g.classList.toggle('is-done', done);
      g.classList.toggle('is-todo', !done && !isActive);
      g.classList.toggle('is-active', isActive);
      g.classList.toggle('is-bwd', phase === 'backward' && (done || isActive));
      const sel = this.selectedBlock === b.id || (this.selectedIndex !== null && this.groups.blockOf.get(this.tape.nodes[this.selectedIndex].id) === b.id);
      g.classList.toggle('is-selected', this.selectedBlock === b.id);
      g.classList.toggle('is-related', sel && this.selectedBlock !== b.id);
      g.setAttribute('aria-selected', String(this.selectedBlock === b.id));
    }
    void states;
  }

  _announceProgress() {
    const node = this._activeNode();
    if (!node) { this.live.textContent = t(strings, 'gv-status-none'); return; }
    const name = `${node.op}${node.path ? ` ${node.path}` : ''}`;
    this.live.textContent = t(strings, this.progress.phase === 'backward' ? 'gv-status-backward' : 'gv-status-forward', { name });
  }

  _relabel() {
    this.switch.setLabel(t(strings, 'gv-views'));
    this.switch.setOptions([{ value: 'architecture', label: t(strings, 'gv-view-arch') }, { value: 'computation', label: t(strings, 'gv-view-comp') }]);
    const named = (b, label) => { b.setAttribute('aria-label', label); b.title = label; };
    named(this.zoomOutBtn, t(strings, 'gv-zoom-out'));
    named(this.zoomInBtn, t(strings, 'gv-zoom-in'));
    this.fitBtn.setAttribute('aria-label', t(strings, 'gv-fit-title')); this.fitBtn.title = t(strings, 'gv-fit-title');
    this.toolbar.setAttribute('aria-label', t(strings, 'gv-label'));
    this.legendLow.textContent = t(strings, 'gv-legend-low');
    this.legendHigh.textContent = t(strings, 'gv-legend-high');
    for (const key of ['arch', 'comp']) {
      this.panes[key].svg.setAttribute('aria-label', t(strings, key === 'arch' ? 'gv-pane-arch' : 'gv-pane-comp'));
      this.panes[key].lodHint.textContent = t(strings, 'gv-lod-hint');
    }
    this.filterBtn.textContent = t(strings, 'gv-show-all');
    this.fitBtn.querySelector('span').textContent = t(strings, 'gv-fit');
    this.fullBtn.querySelector('span').textContent = t(strings, this._full ? 'gv-exit-full' : 'gv-full');
    this.hint.textContent = t(strings, 'gv-keys');
    this._rebuildArch({ resetView: false });
    this._applyState();
    this._updateToolbar();
  }

  _updateToolbar() {
    const block = this.filter ? this.groups.blocks.find((b) => b.id === this.filter) : null;
    this.filterBox.hidden = !block;
    if (block) this.filterText.textContent = t(strings, 'gv-showing', { name: this._blockLabel(block) });
  }

  // ----------------------------------------------------------------------------- the flow along the edges

  _playFlow() {
    this._stopFlow();
    if (!this.flow || prefersReducedMotion()) return;
    const node = this._activeNode();
    if (!node) return;
    const i = this.index.get(node.id);
    const comp = this.panes.comp;
    const backward = this.progress.phase === 'backward';
    const edges = comp.edgeEls.filter((e) => e.to === i);
    if (!edges.length) return;
    const dots = edges.map((e) => {
      const dot = el('circle', { class: 'gv-dot', r: 4.5 });
      comp.world.append(dot);
      return { dot, path: e.path, len: e.path.getTotalLength() };
    });
    this._anim = { start: performance.now(), dots, backward };
    const tick = (now) => {
      if (!this._anim) return;
      const p = clamp((now - this._anim.start) / ANIM_MS, 0, 1);
      const ease = p < 0.5 ? 2 * p * p : 1 - ((-2 * p + 2) ** 2) / 2;
      for (const d of this._anim.dots) {
        const at = (this._anim.backward ? 1 - ease : ease) * d.len;
        const pt = d.path.getPointAtLength(at);
        d.dot.setAttribute('cx', pt.x);
        d.dot.setAttribute('cy', pt.y);
        d.dot.style.opacity = String(p < 0.9 ? 1 : (1 - p) * 10);
      }
      if (p < 1) this._raf = requestAnimationFrame(tick); else this._stopFlow();
    };
    this._raf = requestAnimationFrame(tick);
  }

  _stopFlow() {
    cancelAnimationFrame(this._raf);
    this._raf = 0;
    if (this._anim) for (const d of this._anim.dots) d.dot.remove();
    this._anim = null;
  }

  // ----------------------------------------------------------------------------- view: fit, follow, tween

  _initialView(pane) {
    const view = pane.size;
    const pad = 14;
    const c = pane.content;
    // The first view is at scale 1: labels are 12 px or more only there (below 1 they are hidden, see _setTransform), and
    // touch targets stay 44 px. A graph that fits is centred; one that does not starts at its top left with a margin, so
    // no node is cut in the middle at the start; the Fit button gives the zoomed-out overview.
    const k = 1;
    const x = c.w * k + 2 * pad <= view.w ? (view.w - c.w * k) / 2 : pad;
    let viewH = view.h;
    // A short picture does not need a tall pane: when one view is shown, cap its pane to the fitted height (no thin strip in empty space).
    pane.root.style.height = '';
    if (!this.wide && !this._full) {
      const natural = pane.root.offsetHeight;
      const cap = Math.max(220, Math.ceil(c.h * k + 2 * pad));
      if (natural > 0 && cap < natural - 8) {
        pane.root.style.height = `${cap}px`;
        viewH = pane.svg.clientHeight || cap;
        pane.size = { w: view.w, h: viewH };
      }
    }
    const y = c.h * k + 2 * pad <= viewH ? (viewH - c.h * k) / 2 : pad;
    pane.userMoved = false;
    this._setTransform(pane, { k, x, y });
    pane.hasView = true;
    // A long graph starts at its beginning, or at the step being shown
    if (pane.key === 'comp') this._followProgress({ instant: true });
  }

  _setTransform(pane, tf) {
    pane.tf = tf;
    pane.world.setAttribute('transform', `translate(${tf.x.toFixed(2)} ${tf.y.toFixed(2)}) scale(${tf.k.toFixed(4)})`);
    const d = pane.root.dataset;
    d.k = tf.k.toFixed(3);
    d.tx = tf.x.toFixed(1);
    d.ty = tf.y.toFixed(1);
    const lod = tf.k < 0.999;
    pane.root.classList.toggle('gv-is-lod', lod);
    pane.lodHint.hidden = !lod;
    pane.svg.style.setProperty('--gv-k', String(tf.k));
  }

  // Where the view is heading: repeated zoom keys add up even while the first one is still animating.
  _goal(pane) {
    return pane.goal || pane.tf;
  }

  _tweenTo(pane, target, { instant = false } = {}) {
    cancelAnimationFrame(pane._tweenRaf || 0);
    if (instant || prefersReducedMotion()) { pane.goal = null; this._setTransform(pane, target); return; }
    pane.goal = target;
    const from = pane.tf;
    const start = performance.now();
    const dur = 240;
    const step = (now) => {
      const p = clamp((now - start) / dur, 0, 1);
      const e = 1 - (1 - p) ** 3;
      this._setTransform(pane, { k: from.k + (target.k - from.k) * e, x: from.x + (target.x - from.x) * e, y: from.y + (target.y - from.y) * e });
      if (p < 1) pane._tweenRaf = requestAnimationFrame(step); else pane.goal = null;
    };
    pane._tweenRaf = requestAnimationFrame(step);
  }

  _zoomButtons(factor) {
    for (const key of ['arch', 'comp']) {
      const pane = this.panes[key];
      if (!this._visible(pane)) continue;
      if (this.wide && pane !== this._focusedPane() && this._focusedPane()) continue;
      this._tweenTo(pane, zoomAt(this._goal(pane), pane.size.w / 2, pane.size.h / 2, factor));
    }
  }

  _focusedPane() {
    for (const key of ['arch', 'comp']) if (this.panes[key].svg === document.activeElement) return this.panes[key];
    return null;
  }

  /** Keep the step being shown in view (unless the reader is in the middle of dragging). */
  _followProgress({ instant = false } = {}) {
    const node = this._activeNode();
    if (!node) return;
    const comp = this.panes.comp;
    if (this._visible(comp) && !comp.dragging) {
      const item = comp.itemById.get(this.index.get(node.id));
      if (item) this._tweenTo(comp, reveal(comp.tf, item.rect, comp.size, 60), { instant });
    }
    const arch = this.panes.arch;
    if (this._visible(arch) && !arch.dragging) {
      const blockId = this.groups.blockOf.get(node.id);
      const item = arch.itemById.get(blockId);
      if (item) this._tweenTo(arch, reveal(arch.tf, item.rect, arch.size, 40), { instant });
    }
  }

  // ----------------------------------------------------------------------------- selection

  _selectNode(i, { user, reveal: doReveal = true }) {
    const node = this.tape.nodes[i];
    const block = this.groups.blockOf.get(node.id);
    // A node outside the filtered graph clears the filter
    if (this.filter && !this.panes.comp.itemById.has(i)) {
      this.filter = null;
      this._rebuildComp({ resetView: true });
      this._updateToolbar();
    }
    this.selectedIndex = i;
    this.selectedBlock = this.filter;
    this._applyState();
    const item = this.panes.comp.itemById.get(i);
    this.panes.comp.svg.setAttribute('aria-activedescendant', item.g.id);
    if (doReveal && this._visible(this.panes.comp)) this._tweenTo(this.panes.comp, reveal(this.panes.comp.tf, item.rect, this.panes.comp.size, 50));
    if (this._visible(this.panes.arch) && doReveal) {
      const bi = this.panes.arch.itemById.get(block);
      if (bi) this._tweenTo(this.panes.arch, reveal(this.panes.arch.tf, bi.rect, this.panes.arch.size, 40));
    }
    this.live.textContent = t(strings, 'gv-selected', { name: `${node.op}${node.path ? ` ${node.path}` : ''}` });
    this.opts.onSelect?.({ kind: 'node', id: node.id, node, user });
    if (user) this._afterUserSelect(node, item);
  }

  _selectBlock(id, { user }) {
    const block = this.groups.blocks.find((b) => b.id === id);
    if (!block) return;
    this.selectedIndex = null;
    this.setFilter(id);
    this.selectedBlock = id;
    if (!this.wide && user) this.setMode('computation');
    this._applyState();
    const arch = this.panes.arch.itemById.get(id);
    if (arch) this.panes.arch.svg.setAttribute('aria-activedescendant', arch.g.id);
    this.live.textContent = t(strings, 'gv-selected', { name: this._blockLabel(block) });
    this.opts.onSelect?.({ kind: 'block', id, block, user });
  }

  _clearSelection() {
    this.selectedIndex = null;
    this.selectedBlock = null;
    for (const pane of Object.values(this.panes)) pane.svg.removeAttribute('aria-activedescendant');
    this._applyState();
  }

  _afterUserSelect(node, item) {
    if (this.opts.detail) { this._openDetail(node, item); return; }
    // No panel: show the numbers in a tooltip so a tap on a phone still tells something
    const r = item.g.getBoundingClientRect();
    showTooltipAt(r.left + r.width / 2, r.top, this._tipFor(node), this);
  }

  // ----------------------------------------------------------------------------- tooltip and detail panel

  _tipFor(node) {
    const fmt = formatterFor(node.tensor.data);
    const small = node.tensor.data.length <= 16;
    const st = this.stats.get(node.id);
    const body = h('div', { class: 'tt' },
      h('div', { class: 'tt-value', text: `${node.op}${node.path ? ` · ${node.path}` : ''}` }),
      h('div', { class: 'tt-sub', text: shapeText(node.shape) }));
    const line = (label, arr, s) => h('div', { class: 'tt-sub gv-tip-line' }, `${label}: `,
      small ? Array.from(arr, (v) => fmt(v)).join(', ')
        : t(strings, 'gv-stats', { min: formatNumber(s.min, 3), max: formatNumber(s.max, 3), mean: formatNumber(s.mean, 3) }));
    body.append(line(t(strings, 'gv-tip-values'), node.tensor.data, st.data));
    if (node.tensor.grad && st.grad) body.append(line(t(strings, 'gv-tip-grad'), node.tensor.grad, st.grad));
    return body;
  }

  _detailContent(node) {
    const wrap = h('div', { class: 'gv-detail' });
    const inputs = node.inputs.map((id) => this.tape.nodes[this.index.get(id)]);
    wrap.append(h('dl', { class: 'gv-meta' },
      h('dt', { text: t(strings, 'gv-detail-op') }), h('dd', { text: node.op }),
      node.path ? [h('dt', { text: t(strings, 'gv-detail-path') }), h('dd', { text: node.path })] : null,
      h('dt', { text: t(strings, 'gv-detail-shape') }), h('dd', { text: shapeText(node.shape) }),
      h('dt', { text: t(strings, 'gv-detail-inputs') }),
      h('dd', { text: inputs.length ? inputs.map((n) => `${n.op}${n.path ? ` ${n.path}` : ''}`).join(', ') : t(strings, 'gv-detail-none') })));
    const labels = this.opts.describeNode?.(node) || {};
    const spec = { shape: node.shape, rowLabels: labels.rowLabels, colLabels: labels.colLabels };
    wrap.append(tensorBlock({ title: t(strings, 'gv-detail-value'), note: t(strings, 'gv-detail-value-note'), data: node.tensor.data, diverging: true, ...spec }).el);
    if (node.tensor.grad) {
      wrap.append(tensorBlock({ title: t(strings, 'gv-detail-grad'), note: t(strings, 'gv-detail-grad-note'), data: node.tensor.grad, diverging: true, ...spec }).el);
    } else {
      wrap.append(h('p', { class: 'gv-tensor-note', text: t(strings, 'gv-detail-grad-none') }));
    }
    return wrap;
  }

  _openDetail(node) {
    hideTooltip(this);
    const title = `${node.op}${node.path ? ` · ${node.path}` : ''}`;
    this._detail = openDetail({
      title, content: this._detailContent(node), opener: this.panes.comp.svg,
      onClose: () => { if (this._full) this._setPageInert(true); }, // the panel un-hides the page; full screen still needs it hidden
    });
  }

  /** Open the detail panel of a node from code (a button of the host page). */
  openDetailFor(id) {
    const i = this.index.get(id);
    if (i !== undefined) this._openDetail(this.tape.nodes[i]);
  }

  // ----------------------------------------------------------------------------- pointer, wheel and keys

  _attachSurface(pane) {
    const svgEl = pane.svg;
    const pts = new Map(); // pointerId -> { x, y, x0, y0, moved }
    let pinchStart = null;
    let downTarget = null;

    const local = (e) => {
      const r = svgEl.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    const targetOf = (node) => node?.closest?.('.gv-node') || null;

    svgEl.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      const p = local(e);
      pts.set(e.pointerId, { ...p, x0: p.x, y0: p.y, moved: false });
      if (pts.size === 1) downTarget = targetOf(e.target);
      try { svgEl.setPointerCapture(e.pointerId); } catch { /* the pointer is already gone */ }
      cancelAnimationFrame(pane._tweenRaf || 0);
      pane.goal = null;
      hideTooltip(this);
      if (pts.size === 2) {
        const [a, b] = [...pts.values()];
        pinchStart = { t0: pane.tf, a0: { x: a.x, y: a.y }, b0: { x: b.x, y: b.y } };
        pane.dragging = true;
        downTarget = null;
      }
    });

    svgEl.addEventListener('pointermove', (e) => {
      const rec = pts.get(e.pointerId);
      const p = local(e);
      if (!rec) {
        if (e.pointerType === 'mouse') this._hover(pane, targetOf(e.target), e);
        return;
      }
      const dx = p.x - rec.x, dy = p.y - rec.y;
      rec.x = p.x; rec.y = p.y;
      if (!rec.moved && Math.hypot(p.x - rec.x0, p.y - rec.y0) > TAP_SLOP) rec.moved = true;
      if (pts.size >= 2 && pinchStart) {
        const [a, b] = [...pts.values()];
        const g = pinch(pinchStart.a0, pinchStart.b0, { x: a.x, y: a.y }, { x: b.x, y: b.y });
        this._setTransform(pane, clampPan(applyPinch(pinchStart.t0, g, { minK: MIN_K, maxK: MAX_K }), pane.content, pane.size));
        pane.userMoved = true;
      } else if (rec.moved) {
        pane.dragging = true;
        this._setTransform(pane, clampPan(panBy(pane.tf, dx, dy), pane.content, pane.size));
        pane.userMoved = true;
        svgEl.classList.add('is-panning');
      }
    });

    const end = (e) => {
      const rec = pts.get(e.pointerId);
      if (!rec) return;
      pts.delete(e.pointerId);
      try { svgEl.releasePointerCapture(e.pointerId); } catch { /* released */ }
      if (pts.size < 2) pinchStart = null;
      if (pts.size === 0) {
        svgEl.classList.remove('is-panning');
        pane.dragging = false;
        if (e.type === 'pointerup' && !rec.moved && downTarget) this._activate(pane, downTarget, e);
        downTarget = null;
      } else if (pts.size === 1) {
        // one finger of a pinch is still down: continue as a pan from here
        const [only] = [...pts.values()];
        only.moved = true;
      }
    };
    svgEl.addEventListener('pointerup', end);
    svgEl.addEventListener('pointercancel', end);
    svgEl.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse' && !pts.size) hideTooltip(this); });

    svgEl.addEventListener('wheel', (e) => {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
      const dy = e.deltaY * unit;
      const p = local(e);
      const factor = Math.exp(-dy * (e.ctrlKey ? 0.01 : 0.0016));
      cancelAnimationFrame(pane._tweenRaf || 0);
      pane.goal = null;
      this._setTransform(pane, zoomAt(pane.tf, p.x, p.y, factor));
      pane.userMoved = true;
      hideTooltip(this);
    }, { passive: false });

    svgEl.addEventListener('dblclick', (e) => {
      if (targetOf(e.target)) return;
      const p = local(e);
      this._tweenTo(pane, zoomAt(pane.tf, p.x, p.y, 1.6));
    });

    svgEl.addEventListener('keydown', (e) => this._key(pane, e));
  }

  _hover(pane, target, e) {
    if (!target) { hideTooltip(this); return; }
    if (target.dataset.i !== undefined) {
      showTooltipAt(e.clientX, e.clientY - 6, this._tipFor(this.tape.nodes[Number(target.dataset.i)]), this);
    } else if (target.dataset.block) {
      const b = this.groups.blocks.find((x) => x.id === target.dataset.block);
      const tip = h('div', { class: 'tt' }, h('div', { class: 'tt-value', text: this._blockLabel(b) }),
        h('div', { class: 'tt-sub', text: t(strings, 'gv-ops', { n: b.opIds.length }) }));
      showTooltipAt(e.clientX, e.clientY - 6, tip, this);
    }
  }

  _activate(pane, target, e) {
    if (target.dataset.i !== undefined) this._selectNode(Number(target.dataset.i), { user: true });
    else if (target.dataset.block) this._selectBlock(target.dataset.block, { user: true });
    void e;
  }

  _key(pane, e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const dirs = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down' };
    const items = pane.items.filter((it) => !it.ghost || it.block);
    const currentKey = pane.key === 'comp' ? this.selectedIndex : this.selectedBlock;
    const current = currentKey === null || currentKey === undefined ? null : pane.itemById.get(currentKey) || null;
    if (dirs[e.key]) {
      e.preventDefault();
      if (!items.length) return;
      if (!current) { this._moveTo(pane, this._startItem(pane, items)); return; }
      const next = neighborInDirection(items.map((it) => ({ id: it.key, ...it.rect })), { id: current.key, ...current.rect }, dirs[e.key]);
      if (next) this._moveTo(pane, pane.itemById.get(next.id));
    } else if (e.key === 'Home' || e.key === 'End') {
      e.preventDefault();
      if (items.length) this._moveTo(pane, e.key === 'Home' ? items[0] : items[items.length - 1]);
    } else if (e.key === 'Enter' || e.key === ' ') {
      if (!current) return;
      e.preventDefault();
      if (pane.key === 'arch') this._selectBlock(current.key, { user: true });
      else this._selectNode(current.i, { user: true });
    } else if (e.key === '+' || e.key === '=') {
      e.preventDefault();
      this._tweenTo(pane, zoomAt(this._goal(pane), pane.size.w / 2, pane.size.h / 2, 1.35));
    } else if (e.key === '-' || e.key === '_') {
      e.preventDefault();
      this._tweenTo(pane, zoomAt(this._goal(pane), pane.size.w / 2, pane.size.h / 2, 1 / 1.35));
    } else if (e.key === '0') {
      e.preventDefault();
      this._tweenTo(pane, fitTransform(pane.content, pane.size, { pad: 14, maxK: 1 }));
    }
  }

  _startItem(pane, items) {
    const active = this._activeNode();
    if (pane.key === 'comp' && active) return pane.itemById.get(this.index.get(active.id)) || items[0];
    return items[0];
  }

  _moveTo(pane, item) {
    if (!item) return;
    if (pane.key === 'comp') this._selectNode(item.i, { user: false });
    else {
      this.selectedBlock = item.key;
      this.selectedIndex = null;
      this._applyState();
      pane.svg.setAttribute('aria-activedescendant', item.g.id);
      this._tweenTo(pane, reveal(pane.tf, item.rect, pane.size, 40));
      this.live.textContent = t(strings, 'gv-selected', { name: this._blockLabel(item.block) });
    }
  }

  // ----------------------------------------------------------------------------- full screen

  /** A CSS overlay (iPhone Safari has no element Fullscreen API). The view is moved to <body>, because a widget is a layout container and would keep position: fixed inside it. */
  _toggleFullScreen() {
    if (this._full) this._exitFullScreen(); else this._enterFullScreen();
  }

  // The page behind the overlay must not take focus or be read by a screen reader (the same set the detail panel hides).
  _setPageInert(on) {
    for (const sel of ['#site-content', '#site-sidebar', '#page-outline', '.top-bar', '.skip-link']) {
      const n = document.querySelector(sel);
      if (n) n.inert = on;
    }
  }

  _enterFullScreen() {
    if (this._full) return;
    const marker = document.createComment('graph-view');
    this.root.before(marker);
    this._full = { marker, opener: this.fullBtn };
    document.body.append(this.root);
    this.root.classList.add('is-full');
    document.documentElement.classList.add('has-overlay');
    this._setPageInert(true);
    this.fullBtn.setAttribute('aria-pressed', 'true');
    this.fullBtn.querySelector('span').textContent = t(strings, 'gv-exit-full');
    this.fullBtn.focus({ preventScroll: true });
    this._setWide(this.root.clientWidth >= WIDE_AT);
  }

  _exitFullScreen() {
    if (!this._full) return;
    const { marker } = this._full;
    this._full = null;
    marker.replaceWith(this.root);
    this.root.classList.remove('is-full');
    document.documentElement.classList.remove('has-overlay');
    this._setPageInert(false);
    this.fullBtn.setAttribute('aria-pressed', 'false');
    this.fullBtn.querySelector('span').textContent = t(strings, 'gv-full');
    this.fullBtn.focus({ preventScroll: true });
    this._setWide(this.container.clientWidth >= WIDE_AT);
    for (const key of ['arch', 'comp']) this.panes[key].hasView = false;
    for (const key of ['arch', 'comp']) if (this.panes[key].size.w > 0) this._initialView(this.panes[key]);
  }
}
