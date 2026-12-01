// Settings: the training text, the architecture, the size (with the speed test), the learning rate and the seed.
// The controls only report what the reader chose; the page decides whether to start a new run.

import { h } from '../../ui/util.js';
import { segmented, slider, button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { SIZE_PRESETS, SIZE_ORDER } from '../../worker/presets.js';
import { minTextLength, HELD_OUT_SUMS } from '../../worker/train-core.js';
import { textField, note, setButtonLabel } from './ui.js';

export const SOURCE_IDS = ['sentences', 'additions', 'shakespeare', 'creanga', 'custom'];
export const ARCH_IDS = ['original2017', 'gpt2', 'modern'];
export const LR_STEPS = [0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.1, 0.3];
export const MIN_USEFUL_CHARS = 1000; // under this the model mostly memorises the text

export const nearestLrIndex = (lr) => LR_STEPS.reduce((best, v, i) => (Math.abs(Math.log(v / lr)) < Math.abs(Math.log(LR_STEPS[best] / lr)) ? i : best), 0);
export const lrText = (lr) => String(lr);

export class SettingsPanel {
  /**
   * @param {HTMLElement} host
   * @param {{ onChange: (partial: object) => void, onUseText: (text: string) => void, onClearText: () => void, onSpeedTest: () => void }} deps
   */
  constructor(host, { onChange, onUseText, onClearText, onSpeedTest }) {
    this.onChange = onChange;
    this.contextLength = SIZE_PRESETS.small.contextLength;

    this.source = segmented({
      label: t(strings, 'gpt-s-text'),
      options: SOURCE_IDS.map((id) => ({ value: id, label: t(strings, `gpt-s-src-${id}`) })),
      value: 'sentences',
      onChange: (v) => this._source(v),
    });
    this.sourceNote = note('');
    this.customInput = h('textarea', { class: 'gpt-textarea', id: 'gpt-custom-text', rows: 6, placeholder: t(strings, 'gpt-s-custom-placeholder'), spellcheck: 'false', autocomplete: 'off' });
    this.customLabel = h('label', { class: 'ctl-label', for: 'gpt-custom-text', text: t(strings, 'gpt-s-custom-label') });
    this.customCount = h('p', { class: 'gpt-note', 'aria-live': 'polite' });
    this.customUse = button({ label: t(strings, 'gpt-s-custom-use'), variant: 'primary', onClick: () => onUseText(this.customInput.value) });
    // The last text you used is kept in this browser's local storage so that it is there next time: it is shown in the
    // box, and this button empties the box and removes it from the storage.
    this.customClear = button({ label: t(strings, 'gpt-s-custom-clear'), onClick: () => { this.customInput.value = ''; this.updateCount(); onClearText(); } });
    this.customBox = h('div', { class: 'gpt-custom', hidden: true }, this.customLabel, this.customInput, this.customCount, h('div', { class: 'gpt-row' }, this.customUse, this.customClear));
    this.customInput.addEventListener('input', () => this.updateCount());

    this.arch = segmented({
      label: t(strings, 'gpt-s-arch'),
      options: ARCH_IDS.map((id) => ({ value: id, label: t(strings, `gpt-s-arch-${id}`) })),
      value: 'modern',
      onChange: (v) => { this._notes(); onChange({ arch: v }); },
    });
    this.archNote = note('');

    this.size = segmented({
      label: t(strings, 'gpt-s-size'),
      options: SIZE_ORDER.map((id) => ({ value: id, label: t(strings, `gpt-s-size-${id}`) })),
      value: 'small',
      onChange: (v) => { this._notes(); onChange({ size: v }); },
    });
    this.sizeNote = note('');
    this.speedBtn = button({ label: t(strings, 'gpt-s-speed-button'), onClick: () => onSpeedTest() });
    this.speedNote = h('p', { class: 'gpt-note gpt-suggest', role: 'status', 'aria-live': 'polite', text: t(strings, 'gpt-s-speed-none') });
    this.speedState = {}; // what the speed note says (none, running or a result), so that relabel() can say it again

    this.lr = slider({
      label: t(strings, 'gpt-s-lr'), min: 0, max: LR_STEPS.length - 1, step: 1, value: nearestLrIndex(SIZE_PRESETS.small.lr),
      format: (i) => lrText(LR_STEPS[i]),
      onChange: (i) => onChange({ lr: LR_STEPS[i] }),
    });
    this.seed = textField({ label: t(strings, 'gpt-s-seed'), type: 'number', value: '1', inputmode: 'numeric', min: 0, max: 9999 });
    this.seed.input.addEventListener('change', () => {
      const v = Math.max(0, Math.min(9999, Math.round(Number(this.seed.input.value))));
      this.seed.input.value = String(Number.isFinite(v) ? v : 1);
      onChange({ seed: Number.isFinite(v) ? v : 1 });
    });
    this.seed.input.addEventListener('keydown', (e) => { if (e.key === 'Enter') this.seed.input.dispatchEvent(new Event('change')); });

    this.lrNote = note(t(strings, 'gpt-s-lr-note'));
    this.seedNote = note(t(strings, 'gpt-s-seed-note'));
    this.changingNote = note(t(strings, 'gpt-s-changing'), 'gpt-changing');
    this.summary = h('summary', { class: 'gpt-settings-sum' });
    this.summaryCfg = null;
    this.details = h('details', { class: 'gpt-settings' }, this.summary,
      h('div', { class: 'gpt-settings-body' },
        this.source.el, this.sourceNote, this.customBox,
        this.arch.el, this.archNote,
        this.size.el, this.sizeNote, h('div', { class: 'gpt-row' }, this.speedBtn), this.speedNote,
        this.lr.el, this.lrNote,
        this.seed.el, this.seedNote,
        this.changingNote));
    host.append(this.details);
    this._notes();
  }

  /** Put the controls in line with the applied settings, without reporting a change. */
  sync(cfg, { contextLength } = {}) {
    if (contextLength) this.contextLength = contextLength;
    this.source.set(cfg.source, { silent: true });
    if (cfg.source === 'custom' && cfg.custom) { this.customInput.value = cfg.custom; this.updateCount(); } // a loaded file brings its text
    this.arch.set(cfg.arch, { silent: true });
    this.size.set(cfg.size, { silent: true });
    const lr = cfg.lr ?? SIZE_PRESETS[cfg.size].lr;
    this.lr.set(nearestLrIndex(lr), { silent: true });
    this.seed.input.value = String(cfg.seed);
    this.customBox.hidden = cfg.source !== 'custom' && this.source.get() !== 'custom';
    this._notes();
    this.summaryCfg = { source: cfg.source, arch: cfg.arch, size: cfg.size };
    this._summary();
  }

  _summary() {
    const c = this.summaryCfg;
    if (!c) return;
    this.summary.textContent = t(strings, 'gpt-s-settings-sum', {
      source: t(strings, `gpt-s-src-${c.source}`), arch: t(strings, `gpt-s-arch-${c.arch}`), size: t(strings, `gpt-s-size-${c.size}`),
    });
  }

  /** Language change: every label, option, note and the summary, in place. Choices, the text in the box and the open or closed <details> stay. */
  relabel() {
    this.source.setLabel(t(strings, 'gpt-s-text'));
    this.source.setOptions(SOURCE_IDS.map((id) => ({ value: id, label: t(strings, `gpt-s-src-${id}`) })));
    this.customInput.placeholder = t(strings, 'gpt-s-custom-placeholder');
    this.customLabel.textContent = t(strings, 'gpt-s-custom-label');
    setButtonLabel(this.customUse, t(strings, 'gpt-s-custom-use'));
    setButtonLabel(this.customClear, t(strings, 'gpt-s-custom-clear'));
    if (this.customCount.textContent) this.updateCount();
    this.arch.setLabel(t(strings, 'gpt-s-arch'));
    this.arch.setOptions(ARCH_IDS.map((id) => ({ value: id, label: t(strings, `gpt-s-arch-${id}`) })));
    this.size.setLabel(t(strings, 'gpt-s-size'));
    this.size.setOptions(SIZE_ORDER.map((id) => ({ value: id, label: t(strings, `gpt-s-size-${id}`) })));
    setButtonLabel(this.speedBtn, t(strings, 'gpt-s-speed-button'));
    this.setSpeed(this.speedState);
    this.lr.setLabel(t(strings, 'gpt-s-lr'));
    this.seed.setLabel(t(strings, 'gpt-s-seed'));
    this.lrNote.textContent = t(strings, 'gpt-s-lr-note');
    this.seedNote.textContent = t(strings, 'gpt-s-seed-note');
    this.changingNote.textContent = t(strings, 'gpt-s-changing');
    this._notes();
    this._summary();
  }

  _source(v) {
    this._notes();
    if (v === 'custom') {
      this.customBox.hidden = false;
      this.updateCount();
      return; // the text is used when the reader presses the button
    }
    this.customBox.hidden = true;
    this.onChange({ source: v });
  }

  /** Show a text in the box (the one kept in the browser, or one that came with a file). */
  setCustomText(text) {
    this.customInput.value = text || '';
    this.updateCount();
  }

  _notes() {
    const src = this.source.get();
    this.sourceNote.textContent = t(strings, `gpt-s-src-note-${src}`, { n: HELD_OUT_SUMS, need: minTextLength(this.contextLength) });
    this.archNote.textContent = t(strings, `gpt-s-arch-note-${this.arch.get()}`);
    const p = SIZE_PRESETS[this.size.get()];
    this.sizeNote.textContent = t(strings, 'gpt-s-size-note', { d: p.dModel, layers: p.nLayers, heads: p.nHeads, ctx: p.contextLength });
    this.customBox.hidden = src !== 'custom';
  }

  updateCount() {
    const n = Array.from(this.customInput.value).length;
    const need = minTextLength(this.contextLength);
    this.customCount.textContent = n < need ? t(strings, 'gpt-s-custom-short', { n, need })
      : n < MIN_USEFUL_CHARS ? `${t(strings, 'gpt-s-custom-count', { n })} ${t(strings, 'gpt-s-custom-small')}` : t(strings, 'gpt-s-custom-count', { n });
    return { n, need, ok: n >= need };
  }

  setSpeed({ running = false, result = null } = {}) {
    this.speedState = { running, result };
    if (running) this.speedNote.textContent = t(strings, 'gpt-s-speed-running');
    else if (result) {
      const f = (v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
      this.speedNote.textContent = `${t(strings, 'gpt-s-speed-result', { size: t(strings, `gpt-s-size-lower-${result.suggestion}`) })}. ${t(strings, 'gpt-s-speed-detail', { small: f(result.stepsPerSec.small), medium: f(result.stepsPerSec.medium), large: f(result.stepsPerSec.large) })}`;
    } else this.speedNote.textContent = t(strings, 'gpt-s-speed-none');
  }
}
