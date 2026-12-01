// Graph panel: the graph view of one forward and backward pass of the current model on a short text.

import { h, fmtInt } from '../../ui/util.js';
import { GraphView } from '../../ui/graph-view.js';
import { button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { textField, note, setButtonLabel } from './ui.js';
import { buildTape } from './model-view.js';

export class GraphPanel {
  /** @param {{ refresh: () => Promise<any> }} deps refresh: fetch the model now, then call show(view) */
  constructor(host, { refresh }) {
    this.refresh = refresh;
    this.view = null;
    this.gv = null;
    this.text = textField({ label: t(strings, 'gpt-s-graph-text'), value: '', maxlength: 32 });
    this.go = button({ label: t(strings, 'gpt-s-graph-go'), variant: 'primary', onClick: () => this.refresh() });
    this.text.input.addEventListener('keydown', (e) => { if (e.key === 'Enter') this.refresh(); });
    this.status = h('p', { class: 'gpt-note', role: 'status', 'aria-live': 'polite' });
    this.empty = note(t(strings, 'gpt-s-graph-empty'), 'gpt-empty');
    this.help = note(t(strings, 'gpt-s-graph-help'));
    this.statusText = null; // () => the status line in the current language, or null
    this.host = h('div', { class: 'gpt-graph-host' });
    host.append(this.help, h('div', { class: 'gpt-row gpt-row-end' }, this.text.el, this.go), this.status, this.empty, this.host);
  }

  reset(text) {
    this.text.input.value = text || '';
    this.view = null;
    this._status(null);
    this.empty.hidden = false;
    this.gv?.destroy();
    this.gv = null;
    this.host.replaceChildren();
  }

  get text_() { return this.text.input.value; }

  _status(fn) {
    this.statusText = fn;
    this.status.textContent = fn ? fn() : '';
  }

  /** Language change: labels, notes and the status line, in place. The graph view renames its own labels. */
  relabel() {
    this.text.setLabel(t(strings, 'gpt-s-graph-text'));
    setButtonLabel(this.go, t(strings, 'gpt-s-graph-go'));
    this.help.textContent = t(strings, 'gpt-s-graph-help');
    this.empty.textContent = t(strings, 'gpt-s-graph-empty');
    if (this.statusText) this.status.textContent = this.statusText();
  }

  /** Draw the model of `view`. Returns how many milliseconds the build took on this thread. */
  show(view) {
    const t0 = performance.now();
    this.view = view;
    const built = buildTape(view, this.text.input.value || '');
    if (!built) { this._status(() => t(strings, 'gpt-s-n-empty-prompt')); return null; }
    this.empty.hidden = true;
    if (!this.gv) {
      this.gv = new GraphView(this.host, { tape: built.tape, mode: 'architecture', detail: true, direction: 'auto' });
    } else this.gv.setTape(built.tape);
    const { step } = view, { text } = built;
    this._status(() => t(strings, 'gpt-s-graph-at', { step: fmtInt(step), text }));
    return { ms: performance.now() - t0, nodes: built.tape.nodes.length, loss: built.loss };
  }

  destroy() { this.gv?.destroy(); }
}
