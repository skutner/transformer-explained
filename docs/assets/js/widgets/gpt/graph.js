// Graph panel: the graph view of one forward and backward pass of the current model on a short text.

import { h } from '../../ui/util.js';
import { GraphView } from '../../ui/graph-view.js';
import { button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { textField, note } from './ui.js';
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
    this.host = h('div', { class: 'gpt-graph-host' });
    host.append(note(t(strings, 'gpt-s-graph-help')), h('div', { class: 'gpt-row gpt-row-end' }, this.text.el, this.go), this.status, this.empty, this.host);
  }

  reset(text) {
    this.text.input.value = text || '';
    this.view = null;
    this.status.textContent = '';
    this.empty.hidden = false;
    this.gv?.destroy();
    this.gv = null;
    this.host.replaceChildren();
  }

  get text_() { return this.text.input.value; }

  /** Draw the model of `view`. Returns how many milliseconds the build took on this thread. */
  show(view) {
    const t0 = performance.now();
    this.view = view;
    const built = buildTape(view, this.text.input.value || '');
    if (!built) { this.status.textContent = t(strings, 'gpt-s-n-empty-prompt'); return null; }
    this.empty.hidden = true;
    if (!this.gv) {
      this.gv = new GraphView(this.host, { tape: built.tape, mode: 'architecture', detail: true, direction: 'auto' });
    } else this.gv.setTape(built.tape);
    this.status.textContent = t(strings, 'gpt-s-graph-at', { step: view.step.toLocaleString('en-US'), text: built.text });
    return { ms: performance.now() - t0, nodes: built.tape.nodes.length, loss: built.loss };
  }

  destroy() { this.gv?.destroy(); }
}
