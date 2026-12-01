// Toy step-through playground (playground/toy.html). The model of PLAN.md section 5, run one operation at a time:
// forward, loss, backward, update. A step list, the graph view and the numbers of the current step are linked.
// Exposes window.__check for the page checker.

import { h, onResize, prefersReducedMotion, uid } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { button, slider, toggle, segmented } from '../ui/controls.js';
import { LinePlot } from '../ui/plot.js';
import { icon } from '../ui/icons.js';
import { registerShortcut } from '../ui/shortcuts.js';
import { GraphView } from '../ui/graph-view.js';
import { tapeOps, nodeLines, isLeaf, shapeText } from '../ui/graph/tape.js';
import { ToyTrainer, buildSteps, tableLabels, EXAMPLES, VOCAB, words, TOY_DEFAULTS, exampleById } from '../model/toy-model.js';
import { fillValues } from '../ui/values.js';
import { StepsList } from './toy/steps-list.js';
import { renderNumbers } from './toy/numbers.js';
import strings from '../i18n/toy.js';

const WIDE_AT = 760; // container width from which the steps sit beside the graph and the numbers
const MAX_TRACES = 120;

class ToyPage {
  constructor(host) {
    this.host = host;
    this.trainer = new ToyTrainer();
    this.traces = [];
    this.ti = 0;
    this.cur = -1;
    this.playing = false;
    this.speed = 3;
    this.tab = 'graph';
    this.maps = [];
    this.lossPoints = new Map(); // training step -> loss
    this.shown = new Set(); // cycles whose loss has been revealed
    this.trainDone = null; // { from, to, n } of the last "Train 50 steps", written out in render() in the current language
    this.listeners = [];
    this.texts = []; // [element, key, attribute?] of the labels built once in _build(), written again on a language change
    this._build();
    this._newTrace();
    this._mountGraph();
    this.render();
  }

  // ----------------------------------------------------------------------------- model and trace

  get trace() { return this.traces[this.ti]; }
  get steps() { return this.stepsOf; }

  _newTrace() {
    const trace = this.trainer.runCycle();
    this.traces = [trace];
    this.ti = 0;
    this.cur = -1;
    this._setSteps(trace);
  }

  _setSteps(trace) {
    this.stepsOf = buildSteps(trace);
    this.opsOf = tapeOps(trace.tape);
    this.stepList?.setSteps(this.stepsOf, (s) => this._labelOf(s, trace));
  }

  _labelOf(step, trace) {
    if (step.phase === 'update') {
      const u = trace.updates[step.update];
      return { name: u.name, sub: shapeText(u.shape) };
    }
    const node = trace.tape.nodes.find((n) => n.id === step.nodeId);
    const [name, shape] = nodeLines(node);
    return { name, sub: shape };
  }

  /** Redo the current training step from where it began (after a change of example or learning rate). */
  _recompute() {
    const old = this.trace;
    this.trainer.restoreState(old.stateBefore);
    const trace = this.trainer.runCycle();
    this.traces = [...this.traces.slice(0, this.ti), trace];
    this._dropLossesFrom(old.cycle); // this training step and every later one were discarded
    this._setSteps(trace);
    this._plotLosses();
  }

  /** Forget the revealed losses of training step `cycle` and every later one. */
  _dropLossesFrom(cycle) {
    for (const c of [...this.shown]) if (c >= cycle) this.shown.delete(c);
    for (const c of [...this.lossPoints.keys()]) if (c >= cycle) this.lossPoints.delete(c);
  }

  reset({ seed, rope } = {}) {
    this.pause();
    const opts = { seed: seed ?? this.trainer.options.seed, positions: (rope ?? this.rope.get()) ? 'rope' : 'learned', example: this.trainer.options.example, lr: this.lr.get() };
    this.trainer.reset(opts);
    this.shown = new Set();
    this.lossPoints = new Map();
    this.trainDone = null;
    this._newTrace();
    this._plotLosses();
    this.render();
  }

  // ----------------------------------------------------------------------------- stepping

  /** One step forward or back, across training steps. Returns false when there is nowhere to go. */
  step(dir) {
    if (dir > 0) {
      if (this.cur < this.stepsOf.length - 1) this.cur++;
      else {
        if (this.ti + 1 < this.traces.length) this.ti++;
        else {
          this.traces.push(this.trainer.runCycle());
          this.ti++;
          if (this.traces.length > MAX_TRACES) { this.traces.shift(); this.ti--; }
        }
        this.cur = 0;
        this._setSteps(this.trace);
      }
    } else if (this.cur > 0) this.cur--;
    else if (this.cur === 0) {
      if (this.ti > 0) { this.ti--; this.cur = this.stepsOf.length - 1; this._setSteps(this.trace); } else this.cur = -1;
    } else if (this.ti > 0) { this.ti--; this.cur = this.stepsOf.length - 1; this._setSteps(this.trace); } else return false;
    this.render();
    return true;
  }

  goTo(n) {
    this.cur = Math.max(-1, Math.min(this.stepsOf.length - 1, n));
    this.render();
  }

  play() {
    if (this.playing) return;
    this.playing = true;
    this.graph.setFlow(this.speed <= 4); // fast steps would only blur the flow along the edges
    this.last = performance.now();
    this._updatePlayButton();
    const tick = (now) => {
      if (!this.playing) return;
      const every = 1000 / this.speed;
      if (now - this.last >= every) {
        // catch up at most a few steps after a stall, but never skip the picture of a step at low speeds
        this.last = now - ((now - this.last) % every);
        this.step(1);
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  pause() {
    this.playing = false;
    this.graph?.setFlow(true);
    cancelAnimationFrame(this.raf);
    this._updatePlayButton();
  }

  togglePlay() { if (this.playing) this.pause(); else this.play(); }

  /** Run n whole training steps at once, from the start of the current one when it is not finished. */
  train(n = 50) {
    this.pause();
    // Train from the weights this view is at: the start of an unfinished training step, or the end of a finished one
    // (also when the reader has stepped Back to an earlier one, while the model already holds later weights).
    const finished = this.cur >= this.stepsOf.length - 1;
    const resume = finished ? this.traces[this.ti + 1]?.stateBefore : this.trace.stateBefore;
    if (resume) this.trainer.restoreState(resume);
    const from = this.trainer.evaluate();
    const first = this.trainer.cycle + 1;
    this._dropLossesFrom(first); // the curve only keeps what these n steps now produce
    const losses = this.trainer.train(n);
    losses.forEach((l, i) => this.lossPoints.set(first + i, l));
    const to = this.trainer.evaluate();
    this.trainDone = { from: from.toFixed(2), to: to.toFixed(2), n };
    this.shown = new Set();
    this._newTrace();
    this._plotLosses();
    this.render();
    return { from, to, losses };
  }

  // ----------------------------------------------------------------------------- DOM

  _build() {
    const uidPrefix = uid('toy');
    this.id = uidPrefix;
    const tx = (el, key, attr) => { this.texts.push([el, key, attr]); return el; }; // a label that follows the language
    const btnText = (b, key) => tx(b.querySelector(':scope > span'), key);

    // sentence
    this.seqEl = h('div', { class: 'toy-seq', role: 'group', 'aria-label': t(strings, 'toy-sentence-label') });
    this.exampleSeg = segmented({
      label: t(strings, 'toy-example'),
      options: EXAMPLES.map((e) => ({ value: e.id, label: t(strings, `toy-example-${e.id}`) })),
      value: TOY_DEFAULTS.example,
      onChange: (id) => { this.trainer.setExample(id); this._recompute(); this.render(); },
    });
    tx(this.seqEl, 'toy-sentence-label', 'aria-label');
    this.sentence = h('section', { class: 'toy-sentence' }, this.seqEl, this.exampleSeg.el);

    // transport
    this.backBtn = button({ label: t(strings, 'toy-back'), icon: 'arrowLeft', onClick: () => { this.pause(); this.step(-1); } });
    this.stepBtn = button({ label: t(strings, 'toy-step'), icon: 'arrowRight', variant: 'primary', onClick: () => { this.pause(); this.step(1); } });
    this.playBtn = button({ label: t(strings, 'toy-play'), icon: 'play', onClick: () => this.togglePlay() });
    this.resetBtn = button({ label: t(strings, 'toy-reset'), onClick: () => this.reset() });
    this.speedSl = slider({
      label: t(strings, 'toy-speed'), min: 1, max: 20, step: 1, value: this.speed,
      format: (v) => t(strings, 'toy-speed-fmt', { n: v }),
      onInput: (v) => { this.speed = v; this.graph?.setFlow(!(this.playing && v > 4)); },
    });
    btnText(this.backBtn, 'toy-back'); btnText(this.stepBtn, 'toy-step'); btnText(this.resetBtn, 'toy-reset');
    this.transport = tx(h('div', { class: 'toy-transport', role: 'group', 'aria-label': t(strings, 'toy-transport') },
      h('div', { class: 'toy-buttons' }, this.backBtn, this.stepBtn, this.playBtn, this.resetBtn), this.speedSl.el), 'toy-transport', 'aria-label');
    this.status = h('p', { class: 'toy-status', role: 'status', 'aria-live': 'polite' });

    // tabs (narrow)
    const tabDefs = [['steps', 'toy-tab-steps'], ['graph', 'toy-tab-graph'], ['numbers', 'toy-tab-numbers']];
    this.tabButtons = {};
    this.tabs = tx(h('div', { class: 'toy-tabs', role: 'tablist', 'aria-label': t(strings, 'toy-tabs') },
      tabDefs.map(([key, label]) => {
        const b = h('button', { type: 'button', class: 'toy-tab', role: 'tab', id: `${this.id}-tab-${key}`, 'aria-controls': `${this.id}-panel-${key}`, 'aria-selected': 'false', tabindex: '-1', text: t(strings, label) });
        b.addEventListener('click', () => this.setTab(key));
        b.addEventListener('keydown', (e) => {
          const dir = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
          if (!dir) return;
          e.preventDefault();
          e.stopPropagation();
          const keys = tabDefs.map((d) => d[0]);
          const next = keys[(keys.indexOf(key) + dir + keys.length) % keys.length];
          this.setTab(next);
          this.tabButtons[next].focus();
        });
        this.tabButtons[key] = b;
        return tx(b, label);
      })), 'toy-tabs', 'aria-label');

    // panels
    this.stepsPanel = h('section', { class: 'toy-panel toy-steps', id: `${this.id}-panel-steps`, role: 'tabpanel', 'aria-labelledby': `${this.id}-tab-steps` },
      tx(h('h3', { class: 'toy-panel-title', text: t(strings, 'toy-steps-title') }), 'toy-steps-title'));
    this.stepList = new StepsList(this.stepsPanel, { onPick: (n) => { this.pause(); this.goTo(n); } });
    this.graphHost = h('div', { class: 'toy-graph-host' });
    this.graphPanel = h('section', { class: 'toy-panel toy-graph', id: `${this.id}-panel-graph`, role: 'tabpanel', 'aria-labelledby': `${this.id}-tab-graph` },
      tx(h('h3', { class: 'toy-panel-title', text: t(strings, 'toy-graph-title') }), 'toy-graph-title'), this.graphHost);
    this.numbersHost = h('div', { class: 'toy-numbers-body' });
    this.numbersPanel = h('section', { class: 'toy-panel toy-numbers', id: `${this.id}-panel-numbers`, role: 'tabpanel', 'aria-labelledby': `${this.id}-tab-numbers` },
      tx(h('h3', { class: 'toy-panel-title', text: t(strings, 'toy-numbers-title') }), 'toy-numbers-title'), this.numbersHost);
    this.right = h('div', { class: 'toy-right' }, this.graphPanel, this.numbersPanel);
    this.grid = h('div', { class: 'toy-grid' }, this.stepsPanel, this.right);

    // settings
    this.seedInput = h('input', { type: 'number', class: 'toy-seed', id: `${this.id}-seed`, min: '0', max: '9999', step: '1', inputmode: 'numeric', value: String(TOY_DEFAULTS.seed) });
    const applySeed = () => {
      if (this.seedInput.value.trim() === '') { this.seedInput.value = String(this.trainer.options.seed); return; } // empty is not seed 0
      const v = Math.max(0, Math.min(9999, Math.round(Number(this.seedInput.value))));
      if (!Number.isFinite(v)) return;
      this.seedInput.value = String(v);
      if (v !== this.trainer.options.seed) this.reset({ seed: v });
    };
    this.seedInput.addEventListener('change', applySeed);
    this.seedInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') applySeed(); });
    this.lr = slider({
      label: t(strings, 'toy-lr'), min: 0.002, max: 0.1, step: 0.002, value: TOY_DEFAULTS.lr, format: (v) => v.toFixed(3),
      onChange: (v) => { this.trainer.setLearningRate(v); this._recompute(); this.render(); },
    });
    this.rope = toggle({ label: t(strings, 'toy-rope'), checked: true, onChange: (on) => this.reset({ rope: on }) });
    this.trainBtn = button({ label: t(strings, 'toy-train'), variant: 'primary', onClick: () => this.train(50) });
    btnText(this.trainBtn, 'toy-train');
    this.trainStatus = h('p', { class: 'toy-train-status', role: 'status', 'aria-live': 'polite' });
    this.plotHost = h('div', { class: 'toy-plot' });
    this.settings = h('details', { class: 'toy-settings' },
      tx(h('summary', { text: t(strings, 'toy-settings') }), 'toy-settings'),
      h('div', { class: 'toy-settings-body' },
        this.settingsGrid = h('div', { class: 'toy-settings-grid' },
          h('div', { class: 'ctl toy-seed-ctl' }, tx(h('label', { class: 'ctl-label', for: this.seedInput.id, text: t(strings, 'toy-seed') }), 'toy-seed'), this.seedInput,
            tx(h('p', { class: 'toy-note', text: t(strings, 'toy-seed-note') }), 'toy-seed-note')),
          this.lr.el,
          h('div', {}, this.rope.el, tx(h('p', { class: 'toy-note', text: t(strings, 'toy-rope-note') }), 'toy-rope-note'))),
        h('div', { class: 'toy-train-row' }, this.trainBtn, this.trainStatus),
        tx(h('p', { class: 'toy-note', text: t(strings, 'toy-train-note') }), 'toy-train-note'),
        this.plotHost));
    this.plot = new LinePlot(this.plotHost, {
      series: [{ id: 'loss', label: t(strings, 'toy-loss-series') }], xLabel: t(strings, 'toy-loss-x'), yLabel: t(strings, 'toy-loss-y'),
      ariaLabel: t(strings, 'toy-loss-plot'), height: 190, yMin: 0,
    });

    this.root = h('div', { class: 'toy', dataset: { mode: 'narrow', tab: this.tab } }, this.sentence, this.transport, this.status, this.tabs, this.grid, this.settings);
    this.host.replaceChildren(this.root);

    this.listeners.push(onResize(this.root, (w) => this._setMode(w >= WIDE_AT ? 'wide' : 'narrow')));
    this.listeners.push(onLangChange(() => {
      // render() builds the Numbers panel again; a focused table there gets focus back at the same place
      const focusable = () => [...this.numbersHost.querySelectorAll('[tabindex="0"], button, a[href], input, select')];
      const at = this.numbersHost.contains(document.activeElement) ? focusable().indexOf(document.activeElement) : -1;
      this.relabel();
      this.render();
      if (at >= 0) focusable()[at]?.focus({ preventScroll: true });
    }));
    this._setMode(this.host.clientWidth >= WIDE_AT ? 'wide' : 'narrow');

    this.listeners.push(registerShortcut('ArrowRight', () => t(strings, 'toy-step'), () => { this.pause(); this.step(1); }));
    this.listeners.push(registerShortcut('ArrowLeft', () => t(strings, 'toy-back'), () => { this.pause(); this.step(-1); }));
    this.listeners.push(registerShortcut(' ', () => t(strings, 'toy-play'), () => this.togglePlay()));
    document.addEventListener('visibilitychange', this._vis = () => { if (document.hidden) this.pause(); });
  }

  /** A language change: the labels built once in _build() are written again in place, so settings, values and focus stay. */
  relabel() {
    for (const [el, key, attr] of this.texts) {
      if (attr) el.setAttribute(attr, t(strings, key)); else el.textContent = t(strings, key);
    }
    this.exampleSeg.setLabel(t(strings, 'toy-example'));
    this.exampleSeg.setOptions(EXAMPLES.map((e) => ({ value: e.id, label: t(strings, `toy-example-${e.id}`) })));
    this.speedSl.setLabel(t(strings, 'toy-speed'));
    this.speedSl.set(this.speedSl.get(), { silent: true }); // writes the value again with this language's format
    this.lr.setLabel(t(strings, 'toy-lr'));
    this.rope.setLabel(t(strings, 'toy-rope'));
    this.plot.setLabels({ xLabel: t(strings, 'toy-loss-x'), yLabel: t(strings, 'toy-loss-y'), ariaLabel: t(strings, 'toy-loss-plot'), series: { loss: t(strings, 'toy-loss-series') } });
    this._updatePlayButton();
    this.stepList.relabel();
  }

  // The graph view needs a tape, so it is created after the first training step has been run.
  _mountGraph() {
    this.graph = new GraphView(this.graphHost, {
      tape: this.trace.tape, mode: 'computation', detail: false, direction: 'auto',
      describeNode: (node) => tableLabels(node, this.trace.example),
      onSelect: (info) => { if (info.kind === 'node' && info.user) this._jumpToNode(info.id); },
    });
  }

  _setMode(mode) {
    if (this.root.dataset.mode === mode && this._modeSet) return;
    this._modeSet = true;
    this.root.dataset.mode = mode;
    if (mode === 'wide') this.settings.open = true;
    // On a phone the transport keeps only the buttons; the speed slider moves into the settings
    (mode === 'wide' ? this.transport : this.settingsGrid).append(this.speedSl.el);
    this._applyTab();
  }

  setTab(key) {
    this.tab = key;
    this.root.dataset.tab = key;
    this._applyTab();
  }

  _applyTab() {
    const wide = this.root.dataset.mode === 'wide';
    for (const [key, b] of Object.entries(this.tabButtons)) {
      const on = key === this.tab;
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
    }
    this.tabs.hidden = wide;
    this.stepsPanel.hidden = !wide && this.tab !== 'steps';
    this.graphPanel.hidden = !wide && this.tab !== 'graph';
    this.numbersPanel.hidden = !wide && this.tab !== 'numbers';
    this.root.dataset.tab = this.tab;
    // Panels that were hidden have no size yet: the graph view lays itself out when it becomes visible; the list scrolls to the step.
    if (this.stepList && !this.stepsPanel.hidden) this.stepList.setCurrent(this.cur);
  }

  _updatePlayButton() {
    this.playBtn.replaceChildren(icon(this.playing ? 'pause' : 'play', { size: 18 }), h('span', { text: t(strings, this.playing ? 'toy-pause' : 'toy-play') }));
    this.playBtn.setAttribute('aria-pressed', String(this.playing));
  }

  // ----------------------------------------------------------------------------- linking: graph, numbers, list

  _stepNumberFor(nodeId, phase) {
    return this.stepsOf.find((s) => s.phase === phase && s.nodeId === nodeId)?.number;
  }

  /** The reader clicked a node in the graph: jump to the step that runs it, in the phase being shown. */
  _jumpToNode(nodeId) {
    const node = this.trace.tape.nodes.find((n) => n.id === nodeId);
    const phase = this.cur >= 0 ? this.stepsOf[this.cur].phase : 'forward';
    let n;
    if (isLeaf(node)) {
      if (phase === 'update' && node.op === 'param') n = this._stepNumberFor(nodeId, 'update');
      if (n === undefined) {
        const user = this.opsOf.findIndex((o) => o.inputs.includes(nodeId));
        n = this.stepsOf.find((s) => (s.phase === 'forward' || s.phase === 'loss') && s.index === user)?.number;
        if (phase === 'backward' && user >= 0) n = this.stepsOf.find((s) => s.phase === 'backward' && s.index === user)?.number;
      }
    } else if (phase === 'backward') n = this._stepNumberFor(nodeId, 'backward');
    else n = this._stepNumberFor(nodeId, 'forward') ?? this._stepNumberFor(nodeId, 'loss');
    if (n !== undefined) { this.pause(); this.goTo(n); }
  }

  _plotLosses() {
    const xs = [...this.lossPoints.keys()].sort((a, b) => a - b);
    this.plot.setSeries('loss', xs, xs.map((x) => this.lossPoints.get(x)));
  }

  /** Everything that depends on the current step. */
  render() {
    const trace = this.trace;
    const step = this.cur >= 0 ? this.stepsOf[this.cur] : null;

    // reveal the loss of this training step once its loss step has been reached
    const lossStep = this.stepsOf.find((s) => s.phase === 'loss');
    if (step && step.number >= lossStep.number && !this.shown.has(trace.cycle)) {
      this.shown.add(trace.cycle);
      this.lossPoints.set(trace.cycle, trace.loss);
      this._plotLosses();
    }

    this._renderSentence(trace, step);
    this.graph.setTape(trace.tape);
    if (!step) this.graph.showForward(-1);
    else if (step.phase === 'forward' || step.phase === 'loss') this.graph.showForward(step.index);
    else if (step.phase === 'backward') this.graph.showBackward(step.index);
    else this.graph.showBackward(-1); // the update: every gradient is in, and the parameter being updated is selected
    if (step && step.phase === 'update') this.graph.select(step.nodeId, { reveal: true }); else this.graph.select(null);

    for (const m of this.maps) m.destroy();
    this.maps = renderNumbers(this.numbersHost, { trace, step });
    this.stepList.setCurrent(this.cur);
    this._renderStatus(trace, step);
    this.backBtn.disabled = this.cur < 0 && this.ti === 0;
    fillValues(document.querySelector('#site-content article') || document, { 'toy-params': this.trainer.model.paramCount() });
    this.trainStatus.textContent = this.trainDone ? t(strings, 'toy-train-done', this.trainDone) : '';
  }

  _renderSentence(trace, step) {
    const ex = trace.example;
    const logitsStep = this.stepsOf.find((s) => s.phase === 'forward' && s.nodeId === trace.logitsNodeId).number;
    const guessKnown = !!step && step.number >= logitsStep;
    const V = VOCAB.length;
    const guess = (i) => {
      let best = 0;
      for (let v = 1; v < V; v++) if (trace.probs[i * V + v] > trace.probs[i * V + best]) best = v;
      return `${VOCAB[best]} ${(trace.probs[i * V + best] * 100).toFixed(0)}%`;
    };
    const inW = words(ex.input), tgW = words(ex.target);
    const row = (kind, label, cells) => [h('span', { class: 'toy-seq-label', text: label }), ...cells.map((c) => h('span', { class: ['chip', `k-${kind}`, 'toy-chip'], text: c }))];
    const cells = [
      h('span', { class: 'toy-seq-label toy-seq-corner' }),
      ...inW.map((_, i) => h('span', { class: 'toy-seq-pos', text: String(i) })),
      ...row('token', t(strings, 'toy-input'), inW),
      ...row('forward', t(strings, 'toy-target'), tgW),
      ...row('embed', t(strings, 'toy-guess'), inW.map((_, i) => (guessKnown ? guess(i) : '·'))),
    ];
    this.seqEl.replaceChildren(...cells);
  }

  _renderStatus(trace, step) {
    if (!step) {
      this.status.textContent = t(strings, 'toy-status-ready', { cycle: trace.cycle });
      return;
    }
    const lab = this._labelOf(step, trace);
    const phase = t(strings, `toy-group-${step.phase}`);
    this.status.textContent = t(strings, 'toy-status', { cycle: trace.cycle, n: step.number + 1, total: this.stepsOf.length, phase, name: `${lab.name} ${lab.sub}` });
  }

  destroy() {
    this.pause();
    for (const off of this.listeners) off();
    document.removeEventListener('visibilitychange', this._vis);
    this.graph.destroy();
    this.plot.destroy();
    for (const m of this.maps) m.destroy();
  }
}

// ----------------------------------------------------------------------------- mount and page check

let page = null;
let resolveReady;
const ready = new Promise((r) => { resolveReady = r; });

function mount() {
  const host = document.querySelector('.widget[data-widget="toy-playground"]');
  if (!host) return;
  page = new ToyPage(host);
  window.__toy = page; // handy in the console; the check below uses it too
  resolveReady(page);
}

// An architecture block is lit when the graph's active operation belongs to one of the blocks of this very tape.
const archActive = (g) => g.panes.arch.items.some((it) => it.g.classList.contains('is-active'))
  && g.groups.blockOf.has(g._activeNode().id);

// The checker calls this once. It drives the same code path as the buttons: step through one whole training step,
// then train, and look at what the page and the model did.
window.__check = {
  async run() {
    const p = await Promise.race([ready, new Promise((_, rej) => setTimeout(() => rej(new Error('the toy page did not mount')), 8000))]);
    const details = {};
    const problems = [];
    const expect = (ok, msg) => { if (!ok) problems.push(msg); };
    p.reset();
    const total = p.steps.length;
    details.steps = total;
    const phases = [];
    let n = 0;
    while (p.cur < total - 1 && n < total + 5) {
      p.step(1);
      n++;
      const s = p.steps[p.cur];
      if (phases[phases.length - 1] !== s.phase) phases.push(s.phase);
      // the graph shows the same step as the list
      const g = p.graph;
      if (s.phase === 'forward' || s.phase === 'loss') expect(g.progress.phase === 'forward' && g.ops[g.progress.index].id === s.nodeId, `graph does not follow forward step ${s.number}`);
      if (s.phase === 'backward') expect(g.progress.phase === 'backward' && g.ops[g.progress.index].id === s.nodeId, `graph does not follow backward step ${s.number}`);
      expect(p.numbersHost.children.length > 0, `no numbers for step ${s.number}`);
      if (s.phase === 'forward' || s.phase === 'loss' || s.phase === 'backward') expect(archActive(g), `no architecture block is active at step ${s.number}`);
    }
    details.phases = phases.join('>');
    expect(phases.join('>') === 'forward>loss>backward>update', `phases ${phases.join('>')}`);
    const trace = p.trace;
    details.loss = Number(trace.loss.toFixed(4));
    expect(Number.isFinite(trace.loss), 'the loss is not finite');
    expect(trace.updates.every((u) => u.after.every(Number.isFinite)), 'a parameter is not finite after the update');
    expect(trace.updates.some((u) => u.after.some((v, i) => v !== u.before[i])), 'the update changed nothing');
    expect(Number.isFinite(p.trainer.evaluate()), 'the loss after the update is not finite');
    const afterOne = p.trainer.evaluate();
    expect(afterOne < trace.loss, `one training step did not lower the loss (${trace.loss} -> ${afterOne})`);
    // The groups are made again for every tape: a block must be active also in training step 2 and after training
    for (let i = 0; i < 6; i++) p.step(1);
    expect(p.trace.cycle === 2 && archActive(p.graph), 'no architecture block is active in training step 2');
    const r = p.train(50);
    for (let i = 0; i < 6; i++) p.step(1);
    expect(archActive(p.graph), 'no architecture block is active after training');
    details.train = `${r.from.toFixed(3)} -> ${r.to.toFixed(3)}`;
    expect(Number.isFinite(r.to) && r.to < r.from, `50 training steps did not lower the loss (${r.from} -> ${r.to})`);
    expect(r.losses.every(Number.isFinite), 'a loss during training is not finite');
    expect(p.lossPoints.size >= 50, 'the loss curve has no points');
    // Going back and changing the example discards the later training steps, and their losses leave the curve
    p.reset();
    const lossNo = p.steps.find((x) => x.phase === 'loss').number;
    while (!(p.trace.cycle === 3 && p.cur >= lossNo)) p.step(1);
    expect(p.lossPoints.size === 3, `three losses were shown (${p.lossPoints.size})`);
    while (!(p.ti === 0 && p.cur === 10)) p.step(-1);
    p.trainer.setExample('mat');
    p._recompute();
    p.render();
    expect(p.lossPoints.size === 0 && p.shown.size === 0, `losses of discarded training steps stayed on the curve (${[...p.lossPoints.keys()]})`);
    p.trainer.setExample('cat'); // leave the page on the example its control shows
    p.reset();
    return { ok: problems.length === 0, details: problems.length ? { problems, ...details } : details };
  },
};

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount); else mount();
