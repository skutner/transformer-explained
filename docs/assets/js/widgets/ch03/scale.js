// Widget: why attention divides the scores by the square root of d_k. For a chosen d_k it draws seven random scores
// (queries and keys with independent numbers of mean 0 and variance 1, the assumption of the paper's footnote), shows
// their softmax weights with and without the division, and the measured spread of 2100 such scores.

import { button, segmented } from '../../ui/controls.js';
import { h, fmtInt } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch03.js';
import { rich, setRich } from './rich.js';
import { SCALE_DKS, scaleDraw, fx } from './data.js';
import { keepFocus } from '../ch01/a11y.js';

const tr = (k, v) => t(S, k, v);

function bars(scores, weights) {
  const cols = weights.map((wgt, j) => h('div', { class: 'ch03-bcol' },
    h('div', { class: 'ch03-bnum', text: fx(wgt) }),
    h('div', { class: 'ch03-btrack' }, h('div', { class: 'ch03-bfill', style: { height: `${(wgt * 100).toFixed(1)}%` } })),
    h('div', { class: 'ch03-bscore', text: fx(scores[j], Math.abs(scores[j]) >= 10 ? 1 : 2) })));
  return h('div', { class: 'ch03-bars' }, cols);
}

export function mountScale(host, ctx, prev) {
  const state = prev?.state ?? { dk: 64, draw: 0 };
  const study = ctx.study;
  const rowOf = (dk) => study.find((r) => r.dk === dk);

  const seg = segmented({
    label: tr('ch03-sc-dk'), options: SCALE_DKS.map((dk) => ({ value: dk, label: String(dk) })), value: state.dk,
    onChange: (v) => { state.dk = v; update(); },
  });
  setRich(seg.el.querySelector('.ctl-label'), tr('ch03-sc-dk'));
  const again = button({ label: tr('ch03-sc-again'), onClick: () => { state.draw += 1; update(); } });
  const left = h('div', { class: 'ch03-card' });
  const right = h('div', { class: 'ch03-card' });
  const read = h('p', { class: 'ch03-read', 'aria-live': 'polite' });

  function update() {
    const dk = state.dk;
    const d = scaleDraw(dk, { seed: 5 + state.draw * 101 });
    const r = rowOf(dk);
    left.replaceChildren(
      h('div', { class: 'ch03-card-title', text: tr('ch03-sc-raw') }),
      bars(d.raw, d.rawWeights),
      h('div', { class: 'ch03-stat' }, h('span', { text: tr('ch03-sc-spread') }), h('b', { text: fx(r.std, 1) })),
      h('div', { class: 'ch03-stat' }, h('span', { text: tr('ch03-sc-max') }), h('b', { text: fx(r.maxRaw) })));
    right.replaceChildren(
      h('div', { class: 'ch03-card-title' }, ...rich(tr('ch03-sc-scaled', { dk, sqrt: fx(Math.sqrt(dk), dk === 4 ? 0 : 1) }))),
      bars(d.scaled, d.scaledWeights),
      h('div', { class: 'ch03-stat' }, h('span', { text: tr('ch03-sc-spread') }), h('b', { text: fx(r.stdScaled, 1) })),
      h('div', { class: 'ch03-stat' }, h('span', { text: tr('ch03-sc-max') }), h('b', { text: fx(r.maxScaled) })));
    const top = Math.max(...d.rawWeights);
    setRich(read, tr('ch03-sc-read', { dk, keys: d.raw.length, top: fx(top), n: fmtInt(r.n), std: fx(r.std, 1), stdScaled: fx(r.stdScaled, 1) }));
    host.dataset.dk = String(dk);
  }

  host.classList.add('ch03-widget');
  host.replaceChildren(
    h('h3', { class: 'widget-title' }, ...rich(tr('ch03-sc-title'))),
    h('div', { class: 'ch03-sc-controls' }, seg.el, again),
    h('div', { class: 'ch03-sc-grid' }, left, right),
    read,
    h('p', { class: 'widget-caption', text: tr('ch03-sc-caption', { n: fmtInt(study[0].n), keys: study[0].keys }) }));
  update();
  const off = onLangChange(() => { off(); keepFocus(host, () => mountScale(host, ctx, { state })); });
  return {
    state,
    set(dk) { state.dk = dk; seg.set(dk, { silent: true }); update(); },
    selfCheck() {
      const problems = [];
      for (const r of study) {
        const want = Math.sqrt(r.dk);
        if (Math.abs(r.std - want) / want > 0.15) problems.push(`d_k ${r.dk}: spread ${r.std.toFixed(2)} is not close to ${want.toFixed(2)}`);
        if (Math.abs(r.stdScaled - 1) > 0.15) problems.push(`d_k ${r.dk}: scaled spread ${r.stdScaled.toFixed(2)} is not close to 1`);
      }
      const big = study[study.length - 1];
      if (!(big.maxRaw > 0.9 && big.maxScaled < 0.6)) problems.push('at the largest d_k the raw weights should saturate and the scaled ones should not');
      return problems;
    },
  };
}
