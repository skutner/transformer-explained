// Samples panel: text the model writes every N steps while it trains, and a Generate form with the sampling controls.

import { h } from '../../ui/util.js';
import { slider, segmented, button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { textField, note } from './ui.js';

const KEEP = 3; // samples kept on screen
const EVERY = [0, 100, 200, 500];

export class SamplesPanel {
  /**
   * @param {HTMLElement} host
   * @param {{ generate: (params: object) => Promise<object>, onEvery: (n: number) => void, chapter: () => Node }} deps
   */
  constructor(host, { generate, onEvery, chapter }) {
    this.generate = generate;
    this.items = [];
    this.vocab = 0;

    // while training
    this.every = segmented({
      label: t(strings, 'gpt-s-samples-every'),
      options: EVERY.map((n) => ({ value: n, label: t(strings, `gpt-s-every-${n}`) })),
      value: 200,
      onChange: (n) => onEvery(n),
    });
    this.list = h('div', { class: 'gpt-samples', 'aria-live': 'off' });
    this.empty = note(t(strings, 'gpt-s-samples-empty'), 'gpt-empty');

    // generate
    this.prompt = textField({ label: t(strings, 'gpt-s-gen-prompt'), value: '', maxlength: 200 });
    this.length = slider({
      label: t(strings, 'gpt-s-gen-length'), min: 20, max: 400, step: 10, value: 160,
      format: (v) => t(strings, 'gpt-s-gen-length-fmt', { n: v }),
    });
    this.temperature = slider({ label: t(strings, 'gpt-s-gen-temperature'), min: 0, max: 2, step: 0.05, value: 0.8, format: (v) => v.toFixed(2) });
    this.topK = slider({
      label: t(strings, 'gpt-s-gen-topk'), min: 0, max: 40, step: 1, value: 0,
      format: (v) => (v === 0 ? t(strings, 'gpt-s-gen-topk-off') : String(v)),
    });
    this.topP = slider({
      label: t(strings, 'gpt-s-gen-topp'), min: 0.1, max: 1, step: 0.05, value: 1,
      format: (v) => (v >= 1 ? t(strings, 'gpt-s-gen-topp-off') : v.toFixed(2)),
    });
    this.go = button({ label: t(strings, 'gpt-s-gen-go'), variant: 'primary', onClick: () => this.run() });
    this.prompt.input.addEventListener('keydown', (e) => { if (e.key === 'Enter') this.run(); });
    this.out = h('pre', { class: 'gpt-gen-out', 'aria-live': 'polite', 'aria-label': t(strings, 'gpt-s-gen-out') });
    this.outNote = h('p', { class: 'gpt-note', 'aria-live': 'polite' });
    this.more = h('p', { class: 'gpt-note' });

    host.append(
      h('div', { class: 'gpt-sub' },
        h('h4', { class: 'gpt-sub-title', text: t(strings, 'gpt-s-samples-title') }), this.every.el, this.list, this.empty),
      h('div', { class: 'gpt-sub' },
        h('h4', { class: 'gpt-sub-title', text: t(strings, 'gpt-s-gen-title') }),
        this.prompt.el,
        h('div', { class: 'gpt-sliders' },
          this.length.el,
          h('div', {}, this.temperature.el, note(t(strings, 'gpt-s-gen-help-temperature'))),
          h('div', {}, this.topK.el, note(t(strings, 'gpt-s-gen-help-topk'))),
          h('div', {}, this.topP.el, note(t(strings, 'gpt-s-gen-help-topp')))),
        h('div', { class: 'gpt-row' }, this.go),
        this.out, this.outNote, this.more));
    this.more.append(chapter());
    this.clear();
  }

  /** A new run: no samples, a new default prompt, a top-k range that fits the alphabet. */
  reset({ prompt, vocabSize }) {
    this.items = [];
    this.list.replaceChildren();
    this.empty.hidden = false;
    this.vocab = vocabSize;
    this.topK.setRange(0, Math.max(1, Math.min(40, vocabSize - 1)), 1);
    this.prompt.input.value = prompt || '';
    this.prompt.input.placeholder = '';
    this.clear();
  }

  clear() {
    this.out.textContent = t(strings, 'gpt-s-gen-empty');
    this.out.classList.add('is-empty');
    this.outNote.textContent = '';
  }

  /** A sample the worker made during training. */
  add({ step, prompt, text, seeded }) {
    this.items.unshift({ step, prompt, text, seeded });
    this.items.length = Math.min(this.items.length, KEEP);
    this.empty.hidden = true;
    this.list.replaceChildren(...this.items.map((it, i) => h('article', { class: ['gpt-sample', i === 0 && 'is-new'] },
      h('header', { class: 'gpt-sample-head' },
        h('strong', { text: t(strings, 'gpt-s-sample-step', { step: it.step.toLocaleString('en-US') }) }),
        h('span', { class: 'gpt-sample-prompt', text: it.seeded || !it.prompt ? t(strings, 'gpt-s-sample-prompt-none') : t(strings, 'gpt-s-sample-prompt', { prompt: it.prompt }) })),
      h('pre', { class: 'gpt-text' }, h('span', { class: 'gpt-text-prompt', text: it.prompt }), it.text))));
  }

  params() {
    return {
      prompt: this.prompt.input.value, n: this.length.get(), temperature: this.temperature.get(),
      topK: this.topK.get(), topP: this.topP.get(),
      seed: 1 + Math.floor(Math.random() * 1e9), // another text every time; the samples while training keep one seed, so they can be compared
    };
  }

  /** Press Generate. Returns the answer, or null when the worker refused (the page shows why). */
  async run() {
    const p = this.params();
    this.go.disabled = false;
    let r;
    try {
      r = await this.generate(p);
    } catch (e) {
      return null;
    }
    this.out.classList.remove('is-empty');
    this.out.replaceChildren(h('span', { class: 'gpt-text-prompt', text: r.prompt }), r.text);
    this.outNote.textContent = r.skipped ? t(strings, 'gpt-s-gen-skipped', { n: r.skipped }) : r.seeded ? t(strings, 'gpt-s-gen-seeded') : '';
    this.go.querySelector('span').textContent = t(strings, 'gpt-s-gen-again');
    return r;
  }
}
