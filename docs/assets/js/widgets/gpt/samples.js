// Samples panel: text the model writes every N steps while it trains, and a Generate form with the sampling controls.

import { h, fmtInt } from '../../ui/util.js';
import { slider, segmented, button } from '../../ui/controls.js';
import { t, applyLangToLinks } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { textField, note, setButtonLabel } from './ui.js';

const KEEP = 3; // samples kept on screen
const EVERY = [0, 100, 200, 500];

export class SamplesPanel {
  /**
   * @param {HTMLElement} host
   * @param {{ generate: (params: object) => Promise<object>, onEvery: (n: number) => void, chapter: () => Node }} deps
   */
  constructor(host, { generate, onEvery, chapter }) {
    this.generate = generate;
    this.chapter = chapter;
    this.items = [];
    this.vocab = 0;
    this.goKey = 'gpt-s-gen-go'; // "Generate", then "Generate again" once there is a text
    this.lastGen = null; // the last answer of Generate, for its note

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
    this.samplesTitle = h('h4', { class: 'gpt-sub-title', text: t(strings, 'gpt-s-samples-title') });
    this.genTitle = h('h4', { class: 'gpt-sub-title', text: t(strings, 'gpt-s-gen-title') });
    this.help = {
      temperature: note(t(strings, 'gpt-s-gen-help-temperature')),
      topk: note(t(strings, 'gpt-s-gen-help-topk')),
      topp: note(t(strings, 'gpt-s-gen-help-topp')),
    };

    host.append(
      h('div', { class: 'gpt-sub' }, this.samplesTitle, this.every.el, this.list, this.empty),
      h('div', { class: 'gpt-sub' },
        this.genTitle,
        this.prompt.el,
        h('div', { class: 'gpt-sliders' },
          this.length.el,
          h('div', {}, this.temperature.el, this.help.temperature),
          h('div', {}, this.topK.el, this.help.topk),
          h('div', {}, this.topP.el, this.help.topp)),
        h('div', { class: 'gpt-row' }, this.go),
        this.out, this.outNote, this.more));
    this.more.append(chapter());
    applyLangToLinks(this.more); // built after page.js marked the page's links: keep ?lang=ro here too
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
    this.lastGen = null;
    this.out.textContent = t(strings, 'gpt-s-gen-empty');
    this.out.classList.add('is-empty');
    this.outNote.textContent = '';
  }

  /** Language change: labels, options, notes, the samples' headers and the chapter link, in place. Samples, the prompt, the slider values and the generated text stay. */
  relabel() {
    this.every.setLabel(t(strings, 'gpt-s-samples-every'));
    this.every.setOptions(EVERY.map((n) => ({ value: n, label: t(strings, `gpt-s-every-${n}`) })));
    this.samplesTitle.textContent = t(strings, 'gpt-s-samples-title');
    this.empty.textContent = t(strings, 'gpt-s-samples-empty');
    this.items.forEach((it, i) => {
      const head = this.list.children[i]?.querySelector('.gpt-sample-head');
      if (!head) return;
      head.querySelector('strong').textContent = this._stepText(it);
      head.querySelector('.gpt-sample-prompt').textContent = this._promptText(it);
    });
    this.genTitle.textContent = t(strings, 'gpt-s-gen-title');
    this.prompt.setLabel(t(strings, 'gpt-s-gen-prompt'));
    this.length.setLabel(t(strings, 'gpt-s-gen-length'));
    this.temperature.setLabel(t(strings, 'gpt-s-gen-temperature'));
    this.topK.setLabel(t(strings, 'gpt-s-gen-topk'));
    this.topP.setLabel(t(strings, 'gpt-s-gen-topp'));
    for (const s of [this.length, this.topK, this.topP]) s.set(s.get(), { silent: true }); // their value text has words ("off", "characters")
    this.help.temperature.textContent = t(strings, 'gpt-s-gen-help-temperature');
    this.help.topk.textContent = t(strings, 'gpt-s-gen-help-topk');
    this.help.topp.textContent = t(strings, 'gpt-s-gen-help-topp');
    setButtonLabel(this.go, t(strings, this.goKey));
    this.out.setAttribute('aria-label', t(strings, 'gpt-s-gen-out'));
    if (this.out.classList.contains('is-empty')) this.out.textContent = t(strings, 'gpt-s-gen-empty');
    this._outNote();
    // the chapter link is built again; if it had the focus, the new one gets it
    const focused = this.more.contains(document.activeElement);
    this.more.replaceChildren(this.chapter());
    applyLangToLinks(this.more); // the new link keeps ?lang=ro like every other internal link
    if (focused) this.more.querySelector('a, span')?.focus?.({ preventScroll: true });
  }

  _stepText(it) { return t(strings, 'gpt-s-sample-step', { step: fmtInt(it.step) }); }

  _promptText(it) { return it.seeded || !it.prompt ? t(strings, 'gpt-s-sample-prompt-none') : t(strings, 'gpt-s-sample-prompt', { prompt: it.prompt }); }

  _outNote() {
    const r = this.lastGen;
    this.outNote.textContent = !r ? '' : r.skipped ? t(strings, 'gpt-s-gen-skipped', { n: r.skipped }) : r.seeded ? t(strings, 'gpt-s-gen-seeded') : '';
  }

  /** A sample the worker made during training. */
  add({ step, prompt, text, seeded }) {
    this.items.unshift({ step, prompt, text, seeded });
    this.items.length = Math.min(this.items.length, KEEP);
    this.empty.hidden = true;
    this.list.replaceChildren(...this.items.map((it, i) => h('article', { class: ['gpt-sample', i === 0 && 'is-new'] },
      h('header', { class: 'gpt-sample-head' },
        h('strong', { text: this._stepText(it) }),
        h('span', { class: 'gpt-sample-prompt', text: this._promptText(it) })),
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
    this.lastGen = { skipped: r.skipped, seeded: r.seeded };
    this._outNote();
    this.goKey = 'gpt-s-gen-again';
    setButtonLabel(this.go, t(strings, this.goKey));
    return r;
  }
}
