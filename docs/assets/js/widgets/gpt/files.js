// Save and load panel: download the weights as a JSON file, load such a file back.

import { h } from '../../ui/util.js';
import { button } from '../../ui/controls.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { note, setButtonLabel } from './ui.js';

/** Hand `text` to the browser as a file download. Returns the file name. */
export function downloadText(text, name, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h('a', { href: url, download: name, hidden: true });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  return name;
}

export class FilesPanel {
  /** @param {{ save: () => Promise<void>, load: (text: string, name: string) => Promise<void> }} deps */
  constructor(host, { save, load }) {
    this.save = button({ label: t(strings, 'gpt-s-save'), onClick: () => save() });
    // The file input stays hidden: a button opens it, so the page has one kind of control.
    this.input = h('input', { type: 'file', accept: '.json,application/json', hidden: true, 'aria-label': t(strings, 'gpt-s-load-aria') });
    this.load = button({ label: t(strings, 'gpt-s-load'), onClick: () => this.input.click() });
    this.input.addEventListener('change', async () => {
      const file = this.input.files && this.input.files[0];
      if (!file) return;
      this.input.value = '';
      await load(await file.text(), file.name);
    });
    this.status = h('p', { class: 'gpt-note', role: 'status', 'aria-live': 'polite' });
    this.help = note(t(strings, 'gpt-s-files-help'));
    host.append(this.help, h('div', { class: 'gpt-row' }, this.save, this.load, this.input), this.status);
    this.setStatus(() => t(strings, 'gpt-s-files-status'));
  }

  /** `text` is a string, or a function that gives it in the current language (so that a language change can say it again). */
  setStatus(text) {
    this.statusText = text;
    this.status.textContent = typeof text === 'function' ? text() : text;
  }

  /** Language change: buttons, the file input's label, the note and the status, in place. */
  relabel() {
    setButtonLabel(this.save, t(strings, 'gpt-s-save'));
    setButtonLabel(this.load, t(strings, 'gpt-s-load'));
    this.input.setAttribute('aria-label', t(strings, 'gpt-s-load-aria'));
    this.help.textContent = t(strings, 'gpt-s-files-help');
    this.setStatus(this.statusText);
  }
}
