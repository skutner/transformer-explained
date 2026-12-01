// Loss panel: training and validation loss against steps, and the numbers of the moment.

import { h, fmtInt } from '../../ui/util.js';
import { LinePlot } from '../../ui/plot.js';
import { t } from '../../ui/i18n.js';
import strings from '../../i18n/gpt.js';
import { fmt } from './ui.js';

const MAX_POINTS = 700; // the plot redraws everything on every update: thin the curve out when it gets long

export class LossPanel {
  constructor(host) {
    this.stat = {};
    const cell = (key) => {
      const value = h('span', { class: 'gpt-stat-value', text: '–' });
      const label = h('span', { class: 'gpt-stat-label' });
      this.stat[key] = { value, label };
      return h('div', { class: 'gpt-stat' }, label, value);
    };
    this.stats = h('div', { class: 'gpt-stats', role: 'group' }, cell('step'), cell('train'), cell('val'), cell('speed'));
    this.score = h('p', { class: 'gpt-score', hidden: true, role: 'status' });
    this.plotHost = h('div', { class: 'gpt-plot' });
    this.noteEl = h('p', { class: 'gpt-note' });
    host.append(this.stats, this.plotHost, this.score, this.noteEl);
    this.plot = new LinePlot(this.plotHost, {
      series: [{ id: 'train', label: t(strings, 'gpt-s-loss-train') }, { id: 'val', label: t(strings, 'gpt-s-loss-val') }],
      xLabel: t(strings, 'gpt-s-loss-x'), yLabel: t(strings, 'gpt-s-loss-y'), ariaLabel: t(strings, 'gpt-s-loss-plot'),
      height: 230, yMin: 0, integerX: true, xFormat: (v) => String(Math.round(v)),
    });
    this.relabel();
    this.reset(null);
  }

  /** Language change: the stat labels, the plot's axes, legend and aria-label, the note and the score, in place. The curves stay. */
  relabel() {
    this.stat.step.label.textContent = t(strings, 'gpt-s-stat-step');
    this.stat.train.label.textContent = t(strings, 'gpt-s-loss-train');
    this.stat.val.label.textContent = t(strings, 'gpt-s-loss-val');
    this.stat.speed.label.textContent = t(strings, 'gpt-s-stat-speed');
    this.plot.setLabels({
      xLabel: t(strings, 'gpt-s-loss-x'), yLabel: t(strings, 'gpt-s-loss-y'), ariaLabel: t(strings, 'gpt-s-loss-plot'),
      series: { train: t(strings, 'gpt-s-loss-train'), val: t(strings, 'gpt-s-loss-val') },
    });
    this._note();
    this.setScore(this.scoreMsg);
  }

  _note() {
    this.noteEl.textContent = this.vocab ? t(strings, 'gpt-s-loss-note', { chance: Math.log(this.vocab).toFixed(2) }) : '';
  }

  /** A new run: empty curves. `vocab` gives the chance level ln(vocab). */
  reset(vocab) {
    this.data = { train: { xs: [], ys: [] }, val: { xs: [], ys: [] } };
    this.plot.clear();
    this.last = { train: null, val: null, step: 0 };
    this.vocab = vocab;
    this._note();
    this.render({ step: 0, total: null, speed: null });
  }

  /** One progress message: the mean training loss since the last one, and a validation loss now and then. */
  push({ step, loss, valLoss, stepsPerSec, totalSteps }) {
    if (loss != null && Number.isFinite(loss)) this._add('train', step, loss);
    if (valLoss != null && Number.isFinite(valLoss)) this._add('val', step, valLoss);
    this.render({ step, total: totalSteps, speed: stepsPerSec });
  }

  _add(id, x, y) {
    const d = this.data[id];
    this.last[id] = y;
    // The first training point and the first validation point come from the same step: draw only one of each.
    if (d.xs.length && d.xs[d.xs.length - 1] === x) { d.ys[d.ys.length - 1] = y; this.plot.setSeries(id, d.xs, d.ys); return; }
    d.xs.push(x);
    d.ys.push(y);
    if (d.xs.length > MAX_POINTS) {
      d.xs = d.xs.filter((_, i) => i % 2 === 0 || i === d.xs.length - 1);
      d.ys = d.ys.filter((_, i) => i % 2 === 0 || i === d.ys.length - 1);
      this.plot.setSeries(id, d.xs, d.ys);
    } else this.plot.push(id, x, y);
  }

  render({ step, total, speed }) {
    this.last.step = step;
    this.stat.step.value.textContent = total ? `${fmtInt(step)} / ${fmtInt(total)}` : fmtInt(step);
    this.stat.train.value.textContent = fmt(this.last.train);
    this.stat.val.value.textContent = fmt(this.last.val);
    this.stat.speed.value.textContent = speed ? (speed >= 100 ? speed.toFixed(0) : speed.toFixed(1)) : '–';
  }

  setScore(msg) {
    this.scoreMsg = msg || null;
    if (!msg) { this.score.hidden = true; this.score.textContent = ''; return; }
    this.score.hidden = false;
    const ex = msg.examples && msg.examples[0];
    this.score.textContent = t(strings, 'gpt-s-score', { correct: msg.correct, total: msg.total })
      + (ex ? ` · ${t(strings, 'gpt-s-score-ex', { a: ex.a, b: ex.b, answer: ex.answer })}` : '');
  }

  destroy() { this.plot.destroy(); }
}
