// Tiny GPT playground (playground/gpt.html): a small GPT that you train live in the browser, in a background worker.
// The worker (worker/train-worker.js) does the training; this page shows the loss, samples, attention maps, the graph
// of the model and its parameters. Layout: a dashboard on desktop (>= 1100 px), tabs with a Start/Pause bar on phones
// and tablets. Exposes window.__check for the page checker.

import { h, layoutName, uid, trapFocus, fmtInt } from '../ui/util.js';
import { t, onLangChange } from '../ui/i18n.js';
import { button } from '../ui/controls.js';
import { icon } from '../ui/icons.js';
import { registerShortcut } from '../ui/shortcuts.js';
import { CHAPTERS } from '../ui/chapters.js';
import { GPT } from '../engine/index.js';
import { SIZE_PRESETS } from '../worker/presets.js';
import { minTextLength, TrainCore } from '../worker/train-core.js';
import strings from '../i18n/gpt.js';
import { TrainClient } from './gpt/client.js';
import { SettingsPanel } from './gpt/settings.js';
import { LossPanel } from './gpt/loss.js';
import { SamplesPanel } from './gpt/samples.js';
import { AttentionPanel } from './gpt/attention.js';
import { GraphPanel } from './gpt/graph.js';
import { ParamsPanel } from './gpt/params.js';
import { FilesPanel, downloadText } from './gpt/files.js';
import { fetchModelView, viewFromJson } from './gpt/model-view.js';
import { makePanel, setButtonLabel } from './gpt/ui.js';

const TAB_PANELS = { train: ['loss'], samples: ['samples'], attention: ['attention'], graph: ['graph'], params: ['params', 'files'] };
const TABS = Object.keys(TAB_PANELS);
const PANEL_TAB = Object.fromEntries(Object.entries(TAB_PANELS).flatMap(([tab, panels]) => panels.map((p) => [p, tab])));
const STORE_TEXT = 'te:gpt:text';
const ATT_TEXT = { sentences: 'The cat sat on', additions: '12+7=19', shakespeare: 'ROMEO:\nHow', creanga: 'Într-o zi', custom: '' };
const DEFAULT_CFG = { source: 'sentences', custom: '', arch: 'modern', size: 'small', lr: null, seed: 1 };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

class GptPage {
  constructor(host) {
    this.host = host;
    this.cfg = { ...DEFAULT_CFG };
    this.run = { id: 0, ready: false, running: false, step: 0, total: 0, source: 'sentences', vocab: 0, hasScore: false, chars: [] };
    this.counts = { progress: 0, samples: 0, attention: 0, score: 0 };
    this.mode = null;
    this.forced = null;
    this.tab = 'train';
    this.hiddenPause = false;
    this.expanded = null;
    this.dirty = { graph: true, params: true };
    this.view = null;
    this.suggestion = null;
    this.notice = null;
    this.noticeText = null; // () => the notice in the current language
    this.lossLog = { first: null, last: null };
    this.attentionMsg = null;
    this.listeners = [];
    try { this.cfg.custom = localStorage.getItem(STORE_TEXT) || ''; } catch { /* storage may be blocked */ }
    this.ready = new Promise((r) => { this._ready = r; });
    this._build();
    this._startWorker();
    this.applyMode();
    this.initRun().then(() => {
      this._ready(this);
      // Measure the device once, a moment after the page has settled, unless the reader has already started training.
      this._speedTimer = setTimeout(() => this.speedTest({ auto: true }), 2500);
    });
  }

  // ------------------------------------------------------------------------------------------ build

  _build() {
    const id = uid('gpt');
    this.id = id;

    // transport
    this.playBtn = button({ label: t(strings, 'gpt-s-start'), icon: 'play', variant: 'primary', onClick: () => this.toggle() });
    this.playBtn.classList.add('gpt-play');
    this.stepBtn = button({ label: t(strings, 'gpt-s-step10'), onClick: () => this.stepN(10) });
    this.resetBtn = button({ label: t(strings, 'gpt-s-reset'), onClick: () => this.reset() });
    this.readout = h('p', { class: 'gpt-readout', 'aria-hidden': 'true' });
    this.transport = h('div', { class: 'gpt-transport', role: 'group', 'aria-label': t(strings, 'gpt-s-transport') },
      h('div', { class: 'gpt-btns' }, this.playBtn, this.stepBtn, this.resetBtn), this.readout);
    this.noteEl = h('p', { class: 'gpt-notice', role: 'status', 'aria-live': 'polite' });

    // tabs (phones and tablets)
    this.tabButtons = {};
    this.tabs = h('div', { class: 'gpt-tabs', role: 'tablist', 'aria-label': t(strings, 'gpt-s-tabs') }, TABS.map((key) => {
      const b = h('button', { type: 'button', class: 'gpt-tab', role: 'tab', id: `${id}-tab-${key}`, 'aria-selected': 'false', tabindex: '-1', text: t(strings, `gpt-s-tab-${key}`) });
      b.addEventListener('click', () => this.setTab(key));
      b.addEventListener('keydown', (e) => {
        const dir = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!dir && e.key !== 'Home' && e.key !== 'End') return;
        e.preventDefault();
        e.stopPropagation();
        const next = e.key === 'Home' ? TABS[0] : e.key === 'End' ? TABS[TABS.length - 1] : TABS[(TABS.indexOf(key) + dir + TABS.length) % TABS.length];
        this.setTab(next);
        this.tabButtons[next].focus();
      });
      this.tabButtons[key] = b;
      return b;
    }));

    // settings
    this.settingsHost = h('aside', { class: 'gpt-aside', 'aria-label': t(strings, 'gpt-s-settings') });
    this.settings = new SettingsPanel(this.settingsHost, {
      onChange: (partial) => this.change(partial),
      onUseText: (text) => this.useCustomText(text),
      onClearText: () => this.clearCustomText(),
      onSpeedTest: () => this.speedTest(),
    });

    // panels
    this.panels = {};
    const mk = (key, ...body) => {
      const p = makePanel(key, t(strings, `gpt-s-panel-${key}`), ...body);
      p.expand = h('button', {
        type: 'button', class: 'btn btn-small gpt-expand', 'aria-pressed': 'false',
        'aria-label': t(strings, 'gpt-s-expand-label', { panel: t(strings, `gpt-s-panel-${key}`) }),
      }, h('span', { text: t(strings, 'gpt-s-expand') }));
      p.expand.addEventListener('click', () => this.toggleExpand(key));
      p.head.append(p.expand);
      p.el.id = `${id}-panel-${key}`;
      this.panels[key] = p;
      return p;
    };
    this.loss = new LossPanel(mk('loss').body);
    this.samples = new SamplesPanel(mk('samples').body, {
      generate: (params) => this.client.request({ type: 'sample', ...params }),
      onEvery: (n) => this.client.send({ type: 'settings', sampleEvery: n }),
      chapter: () => this._chapterLink(),
    });
    this.attention = new AttentionPanel(mk('attention').body, {
      show: (text) => this.showAttention(text).catch(() => null),
      onEvery: (n) => this.client.send({ type: 'settings', attentionEvery: n, attentionText: this.attention.text.input.value || null }),
    });
    this.graph = new GraphPanel(mk('graph').body, { refresh: () => this.refreshModel({ force: true }).catch(() => null) });
    this.params = new ParamsPanel(mk('params').body, { refresh: () => this.refreshModel({ force: true }).catch(() => null) });
    this.files = new FilesPanel(mk('files').body, { save: () => this.save().catch(() => null), load: (text, name) => this.loadFile(text, name) });
    for (const [tab, b] of Object.entries(this.tabButtons)) b.setAttribute('aria-controls', TAB_PANELS[tab].map((k) => this.panels[k].el.id).join(' '));
    this.panelsHost = h('div', { class: 'gpt-panels' }, Object.values(this.panels).map((p) => p.el));
    // The widget is a layout container, so a fixed element inside it would be fixed to the widget: the backdrop and an
    // expanded panel live in <body> while they are open.
    this.backdrop = h('div', { class: 'gpt-backdrop', hidden: true });
    this.backdrop.addEventListener('click', () => this.toggleExpand(null));
    document.body.append(this.backdrop);

    this.root = h('div', { class: 'gpt', dataset: { mode: 'dash', tab: 'train' } },
      this.transport, this.noteEl, this.tabs, h('div', { class: 'gpt-body' }, this.settingsHost, this.panelsHost));
    this.host.replaceChildren(this.root);

    // a dialog for "start over?"
    this.dialog = h('dialog', { class: 'gpt-dialog', 'aria-labelledby': `${id}-dlg-title` });
    document.body.append(this.dialog);

    // layout by the width of the window: matchMedia fires on resize and rotation; nothing here touches the training
    const mq = window.matchMedia('(min-width: 1100px)');
    const onMq = () => this.applyMode();
    mq.addEventListener('change', onMq);
    this.listeners.push(() => mq.removeEventListener('change', onMq));
    this.listeners.push(onLangChange(() => this.relabel()));
    // Space starts and pauses, except where it already means something: in a dialog, on a button, tab, field or picture
    this.listeners.push(registerShortcut(' ', () => t(strings, 'gpt-s-start'), () => this.toggle(), {
      when: () => !document.querySelector('dialog[open]') && !(document.activeElement && document.activeElement.closest('dialog, button, [role="tab"], [role="switch"], [role="radio"], input, textarea, select, summary, canvas, svg')),
    }));
    this.listeners.push(registerShortcut('Escape', () => t(strings, 'gpt-s-collapse'), () => this.toggleExpand(null), { when: () => !!this.expanded }));
    document.addEventListener('visibilitychange', this._vis = () => this.onVisibility());
    if (this.cfg.custom) this.settings.setCustomText(this.cfg.custom); // the text kept in this browser from last time, visible and clearable
    this.updateTransport();
  }

  /** A link to chapter 13 when it is ready, otherwise plain "coming soon" text. */
  _chapterNode() {
    const ch = CHAPTERS.find((c) => c.id === 'ch13');
    const root = document.documentElement.dataset.root || './';
    if (ch && ch.status === 'ready') return h('a', { href: `${root}${ch.file}`, text: t(strings, 'gpt-s-ch13-link') });
    return h('span', { class: 'gpt-soon', text: t(strings, 'gpt-s-ch13-soon') });
  }

  _chapterLink() {
    const holder = document.createDocumentFragment();
    const parts = t(strings, 'gpt-s-gen-more', { chapter: '\u0000' }).split('\u0000');
    holder.append(parts[0], this._chapterNode(), parts[1] || '');
    return holder;
  }

  /**
   * Language change (the page's one subscription, removed in destroy): every label, in place. Nothing is rebuilt that holds
   * state or focus, the worker is not touched, and the run, tab, settings, samples and maps stay as they are.
   */
  relabel() {
    setButtonLabel(this.stepBtn, t(strings, 'gpt-s-step10'));
    setButtonLabel(this.resetBtn, t(strings, 'gpt-s-reset'));
    this.transport.setAttribute('aria-label', t(strings, 'gpt-s-transport'));
    this.updateTransport();
    if (this.noticeText) this.say(this.notice.kind, this.noticeText);
    this.tabs.setAttribute('aria-label', t(strings, 'gpt-s-tabs'));
    for (const [key, b] of Object.entries(this.tabButtons)) b.textContent = t(strings, `gpt-s-tab-${key}`);
    this.settingsHost.setAttribute('aria-label', t(strings, 'gpt-s-settings'));
    for (const [key, p] of Object.entries(this.panels)) p.titleEl.textContent = t(strings, `gpt-s-panel-${key}`);
    this._expandLabels();
    this.settings.relabel();
    this.loss.relabel();
    this.samples.relabel();
    this.attention.relabel();
    this.graph.relabel();
    this.params.relabel();
    this.files.relabel();
    this._dialogRelabel?.();
  }

  /** The Expand or Close text and aria-label of each panel's button, for the panel that is expanded now. */
  _expandLabels() {
    for (const [k, p] of Object.entries(this.panels)) {
      const on = k === this.expanded;
      p.expand.querySelector('span').textContent = t(strings, on ? 'gpt-s-collapse' : 'gpt-s-expand');
      p.expand.setAttribute('aria-label', t(strings, on ? 'gpt-s-collapse-label' : 'gpt-s-expand-label', { panel: t(strings, `gpt-s-panel-${k}`) }));
    }
  }

  _startWorker() {
    this.client = new TrainClient(new URL('../worker/train-worker.js', import.meta.url), {
      onMessage: (msg) => this.onMessage(msg),
      onCrash: () => { this.run.running = false; this.updateTransport(); this.say('error', () => t(strings, 'gpt-s-n-crash')); },
    });
  }

  // ------------------------------------------------------------------------------------------ layout

  /** The mode comes from the window width (matchMedia), unless a check forces one. Nothing here stops or restarts training. */
  applyMode() {
    const mode = this.forced || (layoutName() === 'desktop' ? 'dash' : 'tabs');
    if (mode === this.mode) return;
    const first = this.mode === null;
    this.mode = mode;
    this.root.dataset.mode = mode;
    if (first) this.settings.details.open = mode === 'dash'; // open on the dashboard, folded on a phone
    if (mode === 'tabs') this.toggleExpand(null);
    this.applyTab();
  }

  /** For checks: pretend the window is a phone ('tabs') or a desktop ('dash'); null goes back to the real width. */
  forceMode(mode) {
    this.forced = mode;
    this.applyMode();
  }

  setTab(key) {
    this.tab = key;
    this.applyTab();
  }

  applyTab() {
    const tabs = this.mode === 'tabs';
    for (const [key, b] of Object.entries(this.tabButtons)) {
      const on = key === this.tab;
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
    }
    this.tabs.hidden = !tabs;
    this.root.dataset.tab = this.tab;
    for (const [key, p] of Object.entries(this.panels)) {
      p.el.hidden = tabs && !TAB_PANELS[this.tab].includes(key);
      p.expand.hidden = tabs;
      // behind tabs a panel is a tab panel named by its tab; on the dashboard it is a region named by its title
      if (tabs) { p.el.setAttribute('role', 'tabpanel'); p.el.setAttribute('aria-labelledby', this.tabButtons[PANEL_TAB[key]].id); }
      else if (!this.expanded) { p.el.removeAttribute('role'); p.el.setAttribute('aria-labelledby', p.titleEl.id); }
    }
    this.settingsHost.hidden = tabs && this.tab !== 'train';
    this.maybeRefreshViews();
  }

  isVisible(key) { return !this.panels[key].el.hidden; }

  /** Expand one panel to fill the window (dashboard only); with null, or the same panel again, put it back. */
  toggleExpand(key) {
    const was = this.expanded;
    const next = key && key !== was ? key : null;
    if (was && was !== next) {
      const p = this.panels[was];
      p.slot.replaceWith(p.el);
      p.slot = null;
    }
    if (next && next !== was) {
      const p = this.panels[next];
      p.slot = document.createComment('gpt-panel');
      p.el.replaceWith(p.slot);
      document.body.append(p.el);
    }
    this.expanded = next;
    // an expanded panel is a modal dialog: the page behind it is inert and Tab stays inside it
    this._release?.();
    this._release = null;
    if (next && !was) {
      this._inertWas = new Map();
      for (const sel of ['#site-content', '#site-sidebar', '#page-outline', '.top-bar']) { const n = document.querySelector(sel); if (n) { this._inertWas.set(n, n.inert); n.inert = true; } }
    } else if (!next && was && this._inertWas) {
      for (const [n, v] of this._inertWas) n.inert = v; // back to what it was, not to false
      this._inertWas = null;
    }
    for (const [k, p] of Object.entries(this.panels)) {
      const on = k === next;
      if (on) { p.el.setAttribute('role', 'dialog'); p.el.setAttribute('aria-modal', 'true'); p.el.setAttribute('aria-labelledby', p.titleEl.id); } else if (k === was) { p.el.removeAttribute('role'); p.el.removeAttribute('aria-modal'); }
      p.el.classList.toggle('is-expanded', on);
      p.expand.setAttribute('aria-pressed', String(on));
    }
    this._expandLabels();
    this.backdrop.hidden = !next;
    if (next) this._release = trapFocus(this.panels[next].el);
    if (next) this.panels[next].expand.focus({ preventScroll: true });
    else if (was) this.panels[was].expand.focus({ preventScroll: true });
  }

  // ------------------------------------------------------------------------------------------ notices and transport

  /** Shows a notice. `text` is a function that gives it in the current language, so that a language change can say it again. */
  say(kind, text) {
    this.noticeText = typeof text === 'function' ? text : () => text;
    const shown = this.noticeText();
    this.notice = { kind, text: shown };
    this.noteEl.textContent = shown;
    this.noteEl.dataset.kind = kind;
  }

  updateTransport() {
    const r = this.run;
    const label = r.running ? t(strings, 'gpt-s-pause') : t(strings, 'gpt-s-start');
    this.playBtn.replaceChildren(icon(r.running ? 'pause' : 'play', { size: 18 }), h('span', { text: label }));
    this.playBtn.setAttribute('aria-pressed', String(r.running));
    this.readout.textContent = r.total
      ? `${t(strings, 'gpt-s-progress', { step: fmtInt(r.step), total: fmtInt(r.total) })}${this.loss.last.train != null ? ` · ${this.loss.last.train.toFixed(2)}` : ''}`
      : '';
  }

  // ------------------------------------------------------------------------------------------ runs

  /** Start a new run with the current settings. Resolves when the worker has the text and the model, or has refused. */
  async initRun() {
    this.run = { ...this.run, ready: false, running: false, step: 0 };
    this.updateTransport();
    this.say('info', () => t(strings, 'gpt-s-n-loading'));
    const c = this.cfg;
    try {
      await this.client.request({
        type: 'init', source: c.source, text: c.source === 'custom' ? c.custom : undefined, arch: c.arch, size: c.size, lr: c.lr ?? undefined, seed: c.seed,
      });
    } catch (e) {
      if (e && e.code === 'terminated') return;
      // onMessage has already told the reader why
    }
  }

  onReady(msg) {
    const loaded = msg.type === 'loaded';
    if (loaded) {
      // a saved file brings its own settings and, for your own text, the text
      const preset = SIZE_PRESETS[msg.size];
      this.cfg = {
        source: msg.source, custom: msg.customText ?? this.cfg.custom, arch: msg.arch, size: preset ? msg.size : 'small',
        lr: preset && Math.abs(preset.lr - msg.lr) < 1e-12 ? null : msg.lr, seed: msg.seed,
      };
    }
    this.run = {
      id: msg.run, ready: true, running: false, step: msg.step, total: msg.totalSteps, source: msg.source, vocab: msg.vocabSize, hasScore: msg.hasScore,
      chars: msg.chars, params: msg.params, contextLength: msg.contextLength, nLayers: msg.nLayers, nHeads: msg.nHeads, needsText: !!msg.needsText,
    };
    this.counts = { progress: 0, samples: 0, attention: 0, score: 0 };
    this.lossLog = { first: null, last: null };
    this.attentionMsg = null;
    this.view = null;
    this.dirty = { graph: true, params: true };
    this.hiddenPause = false;
    this.loss.reset(msg.vocabSize);
    this.loss.setScore(null);
    this.samples.reset({ prompt: msg.prompt, vocabSize: msg.vocabSize });
    const attText = msg.source === 'custom' ? this.cfg.custom.trimStart().slice(0, 12) : ATT_TEXT[msg.source] || '';
    this.attention.reset(attText);
    this.graph.reset(attText.slice(0, 8));
    this.params.reset();
    this.settings.sync(this.cfg, { contextLength: msg.contextLength });
    this.client.send({ type: 'settings', sampleEvery: this.samples.every.get(), attentionEvery: this.attention.every.get(), attentionText: attText || null });
    const notes = msg.notes || {};
    const fileName = this.loadedName;
    this.say('info', () => {
      const name = fileName || t(strings, 'gpt-s-file-default');
      let text = loaded
        ? t(strings, 'gpt-s-n-loaded', { name, step: fmtInt(msg.step), arch: t(strings, `gpt-s-arch-${msg.arch}`), size: t(strings, `gpt-s-size-lower-${SIZE_PRESETS[msg.size] ? msg.size : 'small'}`) })
        : t(strings, 'gpt-s-n-ready', { params: fmtInt(msg.params), vocab: msg.vocabSize });
      if (msg.needsText) text = t(strings, 'gpt-s-n-needs-text', { name, step: fmtInt(msg.step) });
      if (notes.replaced) text += ` ${t(strings, 'gpt-s-n-replaced', { n: fmtInt(notes.replaced) })}`;
      if (notes.truncated) text += ` ${t(strings, 'gpt-s-n-truncated')}`;
      return text;
    });
    this.updateTransport();
    this.showAttention(attText).catch(() => {});
    this.maybeRefreshViews();
  }

  onProgress(msg) {
    this.counts.progress++;
    if (!msg.initial) this.run.running = !!msg.running; // the worker knows: a late "paused" cannot leave the button wrong
    this.run.step = msg.step;
    this.run.total = msg.totalSteps;
    if (msg.valLoss != null) {
      if (this.lossLog.first == null) this.lossLog.first = msg.valLoss;
      this.lossLog.last = msg.valLoss;
    }
    this.loss.push(msg);
    this.updateTransport();
  }

  onPaused(msg) {
    this.run.running = false;
    this.run.step = msg.step;
    this.updateTransport();
    if (msg.reason === 'steps' || msg.reason === 'done') this.hiddenPause = false; // it ended by itself: nothing to resume
    const step = fmtInt(msg.step);
    if (this.hiddenPause) this.say('info', () => t(strings, 'gpt-s-n-hidden'));
    else if (msg.reason === 'done') this.say('info', () => t(strings, 'gpt-s-n-done', { step }));
    else if (msg.reason === 'diverged') { /* the error message said why */ } else if (msg.wasRunning || msg.reason === 'user') this.say('info', () => t(strings, 'gpt-s-n-paused', { step }));
    this.dirty = { graph: true, params: true };
    this.maybeRefreshViews();
  }

  /** The text for an error code from the worker (the worker sends codes and numbers, never English). */
  errorText(msg) {
    const n = (v) => fmtInt(v ?? 0);
    switch (msg.code) {
      case 'diverged': return t(strings, 'gpt-s-n-diverged', { step: n(msg.step) });
      case 'text-too-short': return t(strings, 'gpt-s-n-too-short', { have: msg.have, need: msg.need });
      case 'text-one-char': return t(strings, 'gpt-s-n-one-char');
      case 'load-failed': return t(strings, 'gpt-s-n-load-failed', {
        source: t(strings, `gpt-s-src-${msg.source}`),
        reason: msg.status ? t(strings, 'gpt-s-reason-http', { status: msg.status }) : t(strings, 'gpt-s-reason-network'),
      });
      case 'bad-file': return t(strings, msg.kept ? 'gpt-s-n-bad-file-kept' : 'gpt-s-n-bad-file', { reason: t(strings, `gpt-s-reason-${msg.reason || 'bad-weights'}`) });
      case 'text-missing': return t(strings, 'gpt-s-n-text-missing');
      case 'text-alphabet': return t(strings, 'gpt-s-n-text-alphabet', { count: msg.count });
      case 'generate-failed': return t(strings, 'gpt-s-n-generate-failed');
      case 'empty-prompt': return t(strings, 'gpt-s-n-empty-prompt');
      case 'bad-settings': return t(strings, 'gpt-s-n-bad-settings', { field: msg.field });
      case 'busy': return t(strings, 'gpt-s-n-busy');
      case 'not-ready': return t(strings, 'gpt-s-n-not-ready');
      default: return t(strings, 'gpt-s-n-internal', { detail: msg.detail || msg.code });
    }
  }

  onError(msg) {
    if (msg.code === 'terminated') return;
    if (msg.code === 'diverged' || msg.code === 'text-missing') { this.run.running = false; this.updateTransport(); }
    // a refused file leaves the current run as it was; a refused text or a failed download does not
    if (!msg.kept && ['text-too-short', 'text-one-char', 'load-failed'].includes(msg.code)) { this.run.ready = false; this.run.running = false; this.updateTransport(); }
    this.say('error', () => this.errorText(msg));
    this.lastError = msg;
  }

  onMessage(msg) {
    switch (msg.type) {
      case 'ready': case 'loaded': this.onReady(msg); break;
      case 'progress': this.onProgress(msg); break;
      case 'samples': this.counts.samples++; this.samples.add(msg); break;
      case 'score': this.counts.score++; this.lastScore = msg; this.loss.setScore(msg); break;
      case 'attention': if (msg.periodic) { this.counts.attention++; this.attentionMsg = msg; this.attention.render(msg); } break;
      case 'paused': this.onPaused(msg); break;
      case 'error': this.onError(msg); break;
      default: break;
    }
  }

  // ------------------------------------------------------------------------------------------ actions

  /** A model loaded without its text cannot train yet: say what to do instead of starting. */
  blockedByText() {
    if (!this.run.needsText) return false;
    this.say('error', () => t(strings, 'gpt-s-n-text-missing'));
    return true;
  }

  start() {
    if (!this.run.ready || this.blockedByText()) return;
    this.hiddenPause = false;
    this.run.running = true;
    const key = this.speedRunning ? 'gpt-s-n-after-speed' : 'gpt-s-n-running';
    this.say('info', () => t(strings, key));
    this.updateTransport();
    this.client.send({ type: 'start' });
  }

  pause() {
    this.client.send({ type: 'pause' });
  }

  toggle() {
    if (this.run.running) this.pause(); else this.start();
  }

  stepN(n) {
    if (!this.run.ready || this.blockedByText()) return;
    this.hiddenPause = false;
    this.run.running = true;
    this.updateTransport();
    this.client.send({ type: 'step', n });
  }

  /** Resolves after the worker has paused (or at once when it was not running). */
  async pauseAndWait(timeoutMs = 5000) {
    if (!this.run.running) return;
    const done = this.waitFor(() => !this.run.running, timeoutMs);
    this.pause();
    await done;
  }

  async waitFor(pred, timeoutMs = 10000, every = 50) {
    const end = performance.now() + timeoutMs;
    while (!pred()) {
      if (performance.now() > end) return false;
      await sleep(every);
    }
    return true;
  }

  /** A change of text, architecture, size, learning rate or seed: a new run, after a question if training has gone on. */
  async change(partial, { confirm = true } = {}) {
    const next = { ...this.cfg, ...partial };
    if (partial.size && !('lr' in partial)) next.lr = null; // the preset's own rate, until the reader sets one
    if (confirm && this.run.step > 0 && !(await this.confirmReset())) { this.settings.sync(this.cfg); return false; }
    await this.pauseAndWait();
    this.cfg = next;
    this.settings.sync(this.cfg);
    await this.initRun();
    return true;
  }

  reset({ confirm = true } = {}) {
    return this.change({}, { confirm });
  }

  async useCustomText(text) {
    const info = this.settings.updateCount();
    if (!info.ok) { this.say('error', () => t(strings, 'gpt-s-n-too-short', { have: info.n, need: info.need })); return false; }
    let stored = true;
    try { localStorage.setItem(STORE_TEXT, text); } catch {
      stored = false; // over the quota: the old text must not stay behind as if it were this one
      try { localStorage.removeItem(STORE_TEXT); } catch { /* nothing to remove */ }
    }
    const result = await this.useText(text);
    if (!stored) { const before = this.noticeText; this.say('info', () => `${before()} ${t(strings, 'gpt-s-n-not-stored')}`); }
    return result;
  }

  async useText(text) {
    if (this.run.ready && this.run.needsText && this.run.source === 'custom') {
      // a model that was loaded without its text: keep the weights and the step, give it the text
      this.cfg.custom = text;
      this.say('info', () => t(strings, 'gpt-s-n-loading'));
      try { await this.client.request({ type: 'text', text }); } catch { /* the reader has been told why */ }
      return true;
    }
    return this.change({ source: 'custom', custom: text });
  }

  /** The Clear button: the text leaves the box, the page's copy and the browser's local storage. */
  clearCustomText() {
    this.cfg.custom = '';
    try { localStorage.removeItem(STORE_TEXT); } catch { /* nothing to remove */ }
  }

  confirmReset() {
    const n = this.run.step;
    const dlg = this.dialog;
    const titleId = `${this.id}-dlg-title`;
    const yes = h('button', { type: 'button', class: 'btn btn-primary', text: t(strings, 'gpt-s-confirm-yes') });
    const no = h('button', { type: 'button', class: 'btn', text: t(strings, 'gpt-s-confirm-no') });
    const title = h('h2', { id: titleId, class: 'gpt-dialog-title', text: t(strings, 'gpt-s-confirm-title') });
    const body = h('p', { text: t(strings, 'gpt-s-confirm-body', { n: fmtInt(n) }) });
    dlg.replaceChildren(title, body, h('div', { class: 'gpt-row' }, yes, no));
    // while the question is open, a language change renames it in place (relabel calls this)
    this._dialogRelabel = () => {
      title.textContent = t(strings, 'gpt-s-confirm-title');
      body.textContent = t(strings, 'gpt-s-confirm-body', { n: fmtInt(n) });
      yes.textContent = t(strings, 'gpt-s-confirm-yes');
      no.textContent = t(strings, 'gpt-s-confirm-no');
    };
    return new Promise((resolve) => {
      const opener = document.activeElement;
      let answer = false;
      yes.addEventListener('click', () => { answer = true; dlg.close(); });
      no.addEventListener('click', () => dlg.close());
      dlg.addEventListener('close', () => { this._dialogRelabel = null; resolve(answer); opener?.focus?.({ preventScroll: true }); }, { once: true });
      dlg.showModal();
      no.focus();
    });
  }

  async generate(params) {
    return this.client.request({ type: 'sample', ...params });
  }

  async showAttention(text) {
    const r = await this.client.request({ type: 'attention', text: text || undefined });
    if (text) this.client.send({ type: 'settings', attentionText: text }); // the refresh while training keeps using what was asked for
    this.counts.attention++;
    this.attentionMsg = r;
    this.attention.render(r);
    return r;
  }

  async speedTest({ auto = false } = {}) {
    if (auto && (this.run.running || this.run.step > 0 || document.hidden)) return null;
    this.settings.setSpeed({ running: true });
    this.speedRunning = true;
    try {
      const r = await this.client.request({ type: 'speedTest', arch: this.cfg.arch });
      this.speedRunning = false;
      this.suggestion = r;
      this.settings.setSpeed({ result: r });
      return r;
    } catch (e) {
      this.speedRunning = false;
      this.settings.setSpeed({});
      return null;
    }
  }

  /** The model on this thread, for the Graph and Parameters panels (from the worker's weights). */
  async refreshModel({ force = false } = {}) {
    if (!this.run.ready) return null;
    if (!force && this.view && this.view.step === this.run.step && this.view.run === this.run.id) return this.view;
    const view = await fetchModelView(this.client);
    view.run = this.run.id;
    this.view = view;
    this.dirty = { graph: true, params: true };
    this.maybeRefreshViews();
    return view;
  }

  /** Draw the Graph and Parameters panels that are on screen and out of date. */
  maybeRefreshViews() {
    if (!this.view) {
      if (this.run.ready && (this.isVisible('graph') || this.isVisible('params'))) this.refreshModel().catch(() => {});
      return;
    }
    if (this.dirty.graph && this.isVisible('graph')) { this.dirty.graph = false; this.graphMs = this.graph.show(this.view); }
    if (this.dirty.params && this.isVisible('params')) { this.dirty.params = false; this.params.show(this.view); }
    // a pause made the model newer than the copy: fetch again when a panel that uses it is open
    if (this.view && this.view.step !== this.run.step && !this.run.running && (this.isVisible('graph') || this.isVisible('params'))) {
      if (!this._fetching) {
        this._fetching = true;
        this.refreshModel({ force: true }).catch(() => {}).finally(() => { this._fetching = false; });
      }
    }
  }

  /** The weights, settings and alphabet as the text of a JSON file. */
  async snapshotJson() {
    return (await this.client.request({ type: 'snapshot' })).json;
  }

  async save() {
    const snap = await this.client.request({ type: 'snapshot' });
    const name = `tiny-gpt-${this.cfg.arch}-${this.cfg.size}-step${snap.step}.json`;
    downloadText(snap.json, name);
    const kb = fmtInt(snap.json.length / 1024);
    this.files.setStatus(() => t(strings, 'gpt-s-n-saved', { name, kb }));
    return snap.json;
  }

  async loadFile(text, name) {
    await this.pauseAndWait();
    this.loadedName = name;
    try {
      const r = await this.client.request({ type: 'load', weights: text });
      this.settings.sync(this.cfg, { contextLength: r.contextLength });
      this.files.setStatus(this.noticeText);
      return r;
    } catch (e) {
      this.files.setStatus(this.noticeText);
      return null;
    }
  }

  // ------------------------------------------------------------------------------------------ the page being hidden

  onVisibility() {
    if (document.hidden) {
      if (this.run.running) {
        this.hiddenPause = true;
        this.pause();
        this.say('info', () => t(strings, 'gpt-s-n-hidden'));
      }
    } else if (this.hiddenPause) {
      // the worker remembers whether it was in the middle of a "+10 steps" request, and goes on with just what was left
      this.hiddenPause = false;
      if (this.run.needsText) return;
      this.run.running = true;
      this.updateTransport();
      this.client.send({ type: 'resume' });
      this.say('info', () => t(strings, 'gpt-s-n-resumed'));
    }
  }

  destroy() {
    clearTimeout(this._speedTimer);
    this.client.terminate();
    for (const off of this.listeners) off();
    document.removeEventListener('visibilitychange', this._vis);
    this.loss.destroy();
    this.attention.destroy();
    this.graph.destroy();
    this.params.destroy();
    this.dialog.remove();
    this.backdrop.remove();
  }
}

// ------------------------------------------------------------------------------------------ mount and check

let page = null;
let resolveMounted;
const mounted = new Promise((r) => { resolveMounted = r; });

function mount() {
  const host = document.querySelector('.widget[data-widget="gpt-playground"]');
  if (!host) return;
  page = new GptPage(host);
  window.__gpt = page; // handy in the console and for scripted checks
  resolveMounted(page);
}

// What the page checker calls once. It drives the page through the same methods the buttons call.
window.__check = {
  async run() {
    const p = await Promise.race([mounted, sleep(10000).then(() => { throw new Error('the playground did not mount'); })]);
    const details = {};
    const problems = [];
    const expect = (ok, msg) => { if (!ok) problems.push(msg); };
    const t0 = performance.now();
    await p.ready;
    await p.pauseAndWait();
    p.toggleExpand(null);

    // 1. The default small preset on the built-in sentences. Samples every 50 steps, so that some arrive within seconds.
    await p.change({ source: 'sentences', arch: 'modern', size: 'small', lr: null, seed: 1 }, { confirm: false });
    expect(p.run.ready, 'the run did not become ready');
    p.samples.every.set(100, { silent: true });
    p.client.send({ type: 'settings', sampleEvery: 50, sampleLength: 60 });
    await p.waitFor(() => p.lossLog.first != null, 5000); // the first validation loss comes right after "ready"
    const first = p.lossLog.first;
    p.start();

    // 2. The window changes shape while it trains: tabs, back to the dashboard, the real width. Training must go on.
    await p.waitFor(() => p.run.step >= 40, 12000);
    const steps = [p.run.step];
    // each change of layout must be followed by more steps (waiting for them, not for a fixed time: the machine may be busy)
    const advanced = async () => { const from = p.run.step; await p.waitFor(() => p.run.step > from, 8000); return p.run.step; };
    p.forceMode('tabs');
    window.dispatchEvent(new Event('resize'));
    steps.push(await advanced());
    expect(p.root.dataset.mode === 'tabs' && !p.tabs.hidden, 'the tabs layout did not appear');
    p.setTab('samples');
    await sleep(100);
    p.setTab('train');
    p.forceMode('dash');
    window.dispatchEvent(new Event('resize'));
    steps.push(await advanced());
    expect(p.root.dataset.mode === 'dash' && p.tabs.hidden, 'the dashboard layout did not come back');
    p.forceMode(null);
    steps.push(await advanced());
    details.stepsAcrossResize = steps.join('>');
    expect(steps[1] > steps[0] && steps[2] > steps[1] && steps[3] > steps[2], `training stopped during the resize (steps ${steps.join(', ')})`);
    expect(p.run.running, 'the run is no longer marked as running after the resize');

    // 3. Train on, up to 300 steps or 20 seconds in all.
    await p.waitFor(() => p.run.step >= 300 || performance.now() - t0 > 20000, 25000);
    await p.pauseAndWait();
    const reached = p.run.step;
    details.steps = reached;
    details.seconds = Math.round((performance.now() - t0) / 100) / 10;
    expect(reached >= 60, `only ${reached} steps in ${details.seconds} s: the device is too slow for the check`);
    const last = p.lossLog.last;
    details.valLoss = `${first?.toFixed(3)} -> ${last?.toFixed(3)}`;
    expect(first != null && last != null && last < first - 0.15, `the validation loss did not fall (${first} -> ${last})`);
    expect(p.loss.last.train != null && p.loss.last.train < Math.log(p.run.vocab), 'the training loss is not below chance');
    expect(p.counts.samples >= 1, 'no sample arrived while training');
    details.samples = p.counts.samples;
    expect(p.samples.items.length > 0 && p.samples.items[0].text.length > 0, 'the samples panel is empty');

    // 4. Attention: rows sum to 1, the future is empty, a heatmap per layer and head.
    const att = await p.showAttention('The cat sat on');
    let worst = 0;
    let future = 0;
    for (const layer of att.maps) {
      for (const m of layer) {
        for (let i = 0; i < att.size; i++) {
          let sum = 0;
          for (let j = 0; j < att.size; j++) { sum += m[i * att.size + j]; if (j > i) future = Math.max(future, m[i * att.size + j]); }
          worst = Math.max(worst, Math.abs(sum - 1));
        }
      }
    }
    details.attention = `${att.maps.length}x${att.maps[0].length} maps of ${att.size}x${att.size}, rows sum to 1 within ${worst.toExponential(1)}`;
    expect(worst < 1e-4, `attention rows do not sum to 1 (off by ${worst})`);
    expect(future === 0, 'attention looks at the future');
    expect(p.attention.maps.length === att.maps.length * att.maps[0].length, 'the attention panel did not draw one map per head');

    // 5. Save, train a little, load: the logits must come back exactly; the page's own copy of the model must agree.
    const logitsOf = async () => (await p.client.request({ type: 'logits', text: 'The cat sat on' })).logits;
    const L1 = await logitsOf();
    const json = await p.snapshotJson(); // the same text a download holds (the check does not trigger a real download)
    const mainModel = GPT.fromJSON(JSON.parse(json));
    const ids = Int32Array.from(Array.from('The cat sat on', (c) => p.run.chars.indexOf(c)));
    const out = mainModel.forward(ids, 1, ids.length);
    const V = p.run.vocab;
    let diff = 0;
    for (let i = 0; i < V; i++) diff = Math.max(diff, Math.abs(out.data[(ids.length - 1) * V + i] - L1[i]));
    details.pageModelMatchesWorker = diff;
    expect(diff < 1e-5, `the page's copy of the model gives other logits than the worker (max difference ${diff})`);
    p.stepN(10);
    await p.waitFor(() => !p.run.running, 8000);
    const L2 = await logitsOf();
    expect(L2.some((v, i) => v !== L1[i]), 'ten more steps did not change the logits');
    const loaded = await p.loadFile(json, 'check.json');
    expect(loaded && loaded.step === reached, `the loaded model is at step ${loaded && loaded.step}, expected ${reached}`);
    const L3 = await logitsOf();
    expect(L3.length === L1.length && L3.every((v, i) => v === L1[i]), 'the logits after loading are not equal to the saved ones');
    details.saveLoad = 'equal';

    // 6. The graph and the parameters are built from the worker's weights, on this thread.
    const view = await p.refreshModel({ force: true });
    p.setTab('graph');
    p.forceMode('tabs');
    const gt0 = performance.now();
    const g = p.graph.show(view);
    details.graphMs = Math.round(performance.now() - gt0);
    details.graphNodes = g && g.nodes;
    expect(g && g.nodes > 50 && Number.isFinite(g.loss), 'the graph was not built');
    p.params.show(view);
    expect(p.params.rows.length > 5 && p.params.list.querySelectorAll('.gpt-param-row').length === p.params.rows.length, 'the parameter list is wrong');
    p.forceMode(null);
    p.setTab('train');

    // 7. Sums: the held-out score arrives.
    await p.change({ source: 'additions' }, { confirm: false });
    p.start();
    await p.waitFor(() => p.counts.score >= 1 && p.run.step >= 60, 12000);
    await p.pauseAndWait();
    details.sums = p.lastScore ? `${p.lastScore.correct}/${p.lastScore.total} at step ${p.lastScore.step}` : 'no score';
    const sc = p.lastScore;
    expect(sc && sc.total === 60 && Number.isInteger(sc.correct) && sc.correct >= 0 && sc.correct <= 60, `the sums score is not a whole number from 0 to 60 (${sc && sc.correct}/${sc && sc.total})`);
    // The scorer itself, on a throwaway core on this thread with a stubbed generate: right answers must score 60 and
    // wrong ones 0, so that a scorer that always says 0 (or always 60) cannot pass.
    const stub = [];
    const probe = new TrainCore({ post: (m) => stub.push(m), loadText: async () => '' });
    await probe.handle({ type: 'init', source: 'additions', custom: { dModel: 16, nLayers: 1, nHeads: 2, contextLength: 16, batch: 4 } });
    const tok = probe.trainer.tokenizer;
    const answering = (offset) => (ids) => {
      const m = /(\d+)\+(\d+)=$/.exec(tok.decode(ids));
      return Int32Array.from([...ids, ...tok.encode(`${+m[1] + +m[2] + offset}\n`)]);
    };
    const scores = [];
    for (const offset of [0, 1]) {
      probe.trainer.model.generate = answering(offset);
      probe.lastScore = { step: -1, at: -Infinity };
      probe.maybeScore(true);
      scores.push(stub.filter((m) => m.type === 'score').at(-1).correct);
    }
    details.scorerStub = scores.join('/');
    expect(scores[0] === 60 && scores[1] === 0, `the sums scorer is wrong with a stubbed generate (right answers ${scores[0]}/60, wrong answers ${scores[1]}/60)`);

    // 8. Your own text: too short is refused, long enough is accepted.
    const need = minTextLength(64);
    p.settings.customInput.value = 'abc';
    expect(!p.settings.updateCount().ok, 'a 3-character text was accepted');
    p.settings.customInput.value = 'the quick brown fox. '.repeat(Math.ceil(need / 21) + 1);
    expect(p.settings.updateCount().ok, 'a long enough text was refused');
    details.minChars = need;

    // back to the defaults, paused
    await p.change({ source: 'sentences', arch: 'modern', size: 'small', lr: null, seed: 1 }, { confirm: false });
    p.settings.customInput.value = '';
    details.totalSeconds = Math.round((performance.now() - t0) / 100) / 10;
    return { ok: problems.length === 0, details: problems.length ? { problems, ...details } : details };
  },
};

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount); else mount();
