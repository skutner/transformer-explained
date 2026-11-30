// The bar chart of a next-token distribution, shared by the chapter 13 widgets: one row for each of the most likely
// tokens, then one row for all the others. It is built once and updated in place (so a slider being dragged is
// never rebuilt under the finger).
//
// A row has two bars. With `cuts` on, the thin top bar is the probability after temperature alone and the thick bar
// is the probability after the cuts and the renormalisation; a cut token has no thick bar and a text tag that names
// the step that cut it. With `cuts` off there is only the thick bar.

import { h } from '../../ui/util.js';
import { t } from '../../ui/i18n.js';
import S from '../../i18n/ch13.js';
import { N_ROWS, label } from './core.js';

const tr = (k, v) => t(S, k, v);
const MINUS = '−';

/** 0.757 -> "0.757"; tiny numbers -> "<0.001"; exact 0 -> "0". */
export function prob(p) {
  if (p === 0) return '0';
  if (p < 0.0005) return '<0.001';
  if (p > 0.9995 && p < 1) return '>0.999';
  return p.toFixed(3);
}
export const bits = (v) => v.toFixed(2).replace('-', MINUS);

export function createBars({ cuts = false, winner = false } = {}) {
  const rows = [];
  const list = h('ol', { class: ['ch13-rows', cuts && 'has-cuts'], 'aria-label': tr('ch13-bars-label') });
  for (let i = 0; i <= N_ROWS; i++) {
    const isOther = i === N_ROWS;
    const tokEl = h('span', { class: 'ch13-tok' });
    const baseBar = h('span', { class: 'ch13-bar ch13-bar-base' });
    const finalBar = h('span', { class: 'ch13-bar ch13-bar-final' });
    const track = h('span', { class: 'ch13-track', 'aria-hidden': 'true' }, cuts ? baseBar : null, finalBar);
    const valEl = h('span', { class: 'ch13-val' });
    const tagEl = h('span', { class: 'ch13-tag' });
    const numsEl = h('span', { class: 'ch13-nums' }, valEl, tagEl);
    const li = h('li', { class: ['ch13-row', isOther && 'ch13-row-other'] }, tokEl, track, numsEl);
    rows.push({ li, tokEl, baseBar, finalBar, valEl, tagEl, isOther });
    list.append(li);
  }
  const pct = (p) => `${Math.max(0, Math.min(1, p)) * 100}%`;

  function update(v, { winnerId = null } = {}, tokens) {
    const reasons = { greedy: tr('ch13-cut-greedy'), topk: tr('ch13-cut-topk'), topp: tr('ch13-cut-topp') };
    v.rows.forEach((r, i) => {
      const row = rows[i];
      const piece = tokens[r.id];
      row.tokEl.textContent = label(piece);
      row.tokEl.title = '';
      const shown = cuts ? r.final : r.base;
      row.baseBar.style.width = pct(r.base);
      row.finalBar.style.width = pct(shown);
      row.valEl.textContent = cuts && !r.kept ? '' : prob(shown);
      const isWinner = winner && winnerId === r.id;
      row.li.classList.toggle('is-cut', cuts && !r.kept);
      row.li.classList.toggle('is-winner', isWinner);
      row.tagEl.textContent = cuts && !r.kept ? reasons[r.reason] : isWinner ? tr('ch13-winner') : '';
      row.li.setAttribute('aria-label', rowLabel(label(piece), r, cuts, isWinner, reasons));
    });
    const o = rows[N_ROWS];
    o.tokEl.textContent = tr('ch13-others', { n: v.others.count });
    const oShown = cuts ? v.others.final : v.others.base;
    o.baseBar.style.width = pct(v.others.base);
    o.finalBar.style.width = pct(oShown);
    const allCut = cuts && v.others.kept === 0;
    o.valEl.textContent = allCut ? '' : prob(oShown);
    o.li.classList.toggle('is-cut', allCut);
    o.tagEl.textContent = allCut ? tr('ch13-cut-all') : cuts && v.others.kept > 0 ? tr('ch13-others-kept', { n: v.others.kept }) : '';
    o.li.setAttribute('aria-label', `${tr('ch13-others', { n: v.others.count })}: ${allCut ? tr('ch13-cut-all') : prob(oShown)}`);
  }
  return { el: list, update };
}

function rowLabel(tok, r, cuts, isWinner, reasons) {
  if (cuts && !r.kept) return `${tok}: ${prob(r.base)}, ${reasons[r.reason]}`;
  const shown = cuts ? r.final : r.base;
  const before = cuts && Math.abs(r.final - r.base) > 0.0005 ? ` (${prob(r.base)} ${tr('ch13-before')})` : '';
  return `${tok}: ${prob(shown)}${before}${isWinner ? `, ${tr('ch13-winner')}` : ''}`;
}
