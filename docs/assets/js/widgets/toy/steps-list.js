// The step list of the toy page: Forward, Loss, Backward and Update, one row per step. One tab stop; the arrow keys
// up and down move inside it, Enter or a click jumps to a step.

import { h } from '../../ui/util.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/toy.js';

const GROUPS = ['forward', 'loss', 'backward', 'update'];

export class StepsList {
  /**
   * @param {HTMLElement} host
   * @param {{ onPick: (stepNumber: number) => void }} options
   */
  constructor(host, { onPick }) {
    this.onPick = onPick;
    this.cur = -1;
    this.rows = [];
    this.el = h('div', { class: 'toy-steplist', role: 'listbox', 'aria-label': t(strings, 'toy-steps-label') });
    host.append(this.el);
    this.el.addEventListener('keydown', (e) => this._key(e));
  }

  /** steps: [{ number, phase }], labelOf(step) -> { name, sub } */
  setSteps(steps, labelOf) {
    const hadFocus = this.el.contains(document.activeElement);
    this.steps = steps;
    this.el.replaceChildren();
    this.rows = [];
    this.groups = []; // { phase, n, name, count }: the headings, written again in place by relabel()
    for (const phase of GROUPS) {
      const inGroup = steps.filter((s) => s.phase === phase);
      if (!inGroup.length) continue;
      const group = { phase, n: inGroup.length, name: h('span', { class: 'toy-step-group-name' }), count: h('span', { class: 'toy-step-group-count' }) };
      this.groups.push(group);
      this.el.append(h('div', { class: ['toy-step-group', `is-${phase}`], role: 'presentation' }, group.name, group.count));
      for (const s of inGroup) {
        const { name, sub } = labelOf(s);
        const row = h('button', {
          type: 'button', class: ['toy-step', `is-${phase}`], role: 'option', tabindex: '-1', 'aria-selected': 'false', dataset: { n: s.number },
        }, h('span', { class: 'toy-step-n', text: String(s.number + 1) }), h('span', { class: 'toy-step-name', text: name }), sub ? h('span', { class: 'toy-step-sub', text: sub }) : null);
        row.addEventListener('click', () => this.onPick(s.number));
        this.el.append(row);
        this.rows[s.number] = row;
      }
    }
    this.relabel();
    this.setCurrent(Math.min(this.cur, steps.length - 1), { scroll: false });
    if (hadFocus) this._tabStop()?.focus({ preventScroll: true });
  }

  /** The list's own words in the current language, in place: the rows (and so focus and scroll) stay as they are. */
  relabel() {
    this.el.setAttribute('aria-label', t(strings, 'toy-steps-label'));
    for (const g of this.groups || []) {
      g.name.textContent = t(strings, `toy-group-${g.phase}`);
      g.count.textContent = t(strings, 'toy-group-count', { n: g.n });
    }
  }

  _tabStop() {
    return this.rows[Math.max(0, this.cur)] || this.rows[0];
  }

  /** cur: -1 (nothing run yet) or a step number. */
  setCurrent(cur, { scroll = true } = {}) {
    this.cur = cur;
    this.rows.forEach((row, i) => {
      const on = i === cur;
      const done = i < cur;
      row.classList.toggle('is-current', on);
      row.classList.toggle('is-done', done);
      row.setAttribute('aria-selected', String(on));
      row.tabIndex = i === Math.max(0, cur) ? 0 : -1;
    });
    if (scroll && cur >= 0 && this.rows[cur]) this._reveal(this.rows[cur]);
    if (cur < 0) this.el.scrollTop = 0;
  }

  // Scroll inside the list only (scrollIntoView would also scroll the page).
  _reveal(row) {
    const list = this.el;
    const top = row.offsetTop, bottom = top + row.offsetHeight;
    const pad = 8;
    if (top - pad < list.scrollTop) list.scrollTop = Math.max(0, top - pad - 28);
    else if (bottom + pad > list.scrollTop + list.clientHeight) list.scrollTop = bottom + pad - list.clientHeight;
  }

  _key(e) {
    const i = this.rows.indexOf(document.activeElement);
    let j = null;
    if (e.key === 'ArrowDown') j = Math.min(this.rows.length - 1, i + 1);
    else if (e.key === 'ArrowUp') j = Math.max(0, i - 1);
    else if (e.key === 'Home') j = 0;
    else if (e.key === 'End') j = this.rows.length - 1;
    if (j === null || i < 0) return;
    e.preventDefault();
    this.rows[j].focus({ preventScroll: true });
    this._reveal(this.rows[j]);
  }

  destroy() {
    this.el.remove();
  }
}
