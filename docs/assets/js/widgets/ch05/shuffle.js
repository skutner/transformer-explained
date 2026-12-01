// Widget 1: the order-blind demo. The same six words, in the order of the sentence and in a second order, go through
// one head of attention (engine ops, seeded weights). Side by side: the attention weights, the output vector of every
// word, and the score of one pair of words. A choice of position information: none, sinusoidal vectors added to the
// words, or RoPE; and of the mask: none, or the causal mask.

import { segmented, button } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch05.js';
import { LabelledHeatmap } from './heat.js';
import { keepFocus } from '../ch01/a11y.js';
import { WORDS, MODES, ORIGINAL, SWAPPED, NEIGHBOURS, shuffledOrder, compare, fx, vec, sci } from './core.js';

const tr = (k, v) => t(S, k, v);
const N = WORDS.length;

export function mountShuffle(host, toy) {
  const state = { mode: 'none', mask: false, second: 'swap', seed: 1, a: 1, b: 2 };
  let maps = [];
  let current = null;

  const secondOrder = () => (state.second === 'swap' ? SWAPPED : state.second === 'neighbours' ? NEIGHBOURS : shuffledOrder(state.seed));

  function chips(order, kind) {
    return h('ol', { class: 'ch05-order', 'aria-label': tr(kind === 'first' ? 'ch05-sh-order-first' : 'ch05-sh-order-second') },
      order.map((w, s) => h('li', { class: 'ch05-slot' },
        h('span', { class: 'ch05-slot-n', text: String(s), 'aria-hidden': 'true' }),
        h('code', { class: 'ch05-chip', style: { '--w': `var(--series-${[1, 2, 3, 4, 5, 6][w]})` }, text: WORDS[w] }))));
  }

  function weightsFor(run, order, mask) {
    const vals = Float64Array.from(run.weights);
    if (mask) for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) vals[i * N + j] = NaN;
    return vals;
  }

  function render() {
    maps.forEach((m) => m.destroy());
    maps = [];
    const modeSeg = segmented({
      label: tr('ch05-sh-mode'),
      options: [{ value: 'none', label: tr('ch05-sh-mode-none') }, { value: 'added', label: tr('ch05-sh-mode-added') }, { value: 'rope', label: tr('ch05-sh-mode-rope') }],
      value: state.mode, onChange: (v) => { state.mode = v; update(); },
    });
    const maskSeg = segmented({
      label: tr('ch05-sh-mask'),
      options: [{ value: false, label: tr('ch05-sh-mask-off') }, { value: true, label: tr('ch05-sh-mask-on') }],
      value: state.mask, onChange: (v) => { state.mask = v; update(); },
    });
    const secondSeg = segmented({
      label: tr('ch05-sh-second'),
      options: [
        { value: 'swap', label: tr('ch05-sh-second-swap') },
        { value: 'neighbours', label: tr('ch05-sh-second-nb') },
        { value: 'random', label: tr('ch05-sh-second-random') },
      ],
      value: state.second, onChange: (v) => { state.second = v; update(); },
    });
    const again = button({ label: tr('ch05-sh-again'), onClick: () => { state.seed += 1; state.second = 'random'; secondSeg.set('random', { silent: true }); update(); } });

    const firstOrder = h('div', { class: 'ch05-order-row' }, h('div', { class: 'ch05-order-label', text: tr('ch05-sh-first') }), chips(ORIGINAL, 'first'));
    const secondHost = h('div', { class: 'ch05-order-row' });
    const verdict = h('p', { class: 'ch05-verdict', 'aria-live': 'polite' });

    const mapHosts = [h('div', { class: 'ch05-map' }), h('div', { class: 'ch05-map' })];
    const mapTitles = [h('div', { class: 'ch05-map-title' }), h('div', { class: 'ch05-map-title' })];
    const tableHost = h('div', { class: 'ch05-table-host' });

    // the pair of words
    const mkSel = (id, key) => {
      const sel = h('select', { class: 'ch05-select', id: `ch05-sel-${key}` }, WORDS.map((w, i) => h('option', { value: String(i), text: w })));
      sel.value = String(state[key]);
      sel.addEventListener('change', () => { state[key] = Number(sel.value); updatePair(); });
      return h('div', { class: 'ch05-field' }, h('label', { class: 'ctl-label', for: sel.id, text: tr(id) }), sel);
    };
    const pairOut = h('div', { class: 'ch05-pair-out', 'aria-live': 'polite' });

    function updatePair() {
      const p = current.pair(state.a, state.b);
      const same = Math.abs(p.scoreBefore - p.scoreAfter) < 1e-5;
      // where the key's word stands, seen from the query's word (the sign matters: RoPE scores follow it)
      const rel = (offset) => {
        const n = Math.abs(offset);
        const places = tr(n === 1 ? 'ch05-sh-place' : 'ch05-sh-places', { n });
        return tr(offset === 0 ? 'ch05-sh-rel-same' : offset > 0 ? 'ch05-sh-rel-after' : 'ch05-sh-rel-before', { a: WORDS[state.a], b: WORDS[state.b], places });
      };
      const can = (order, a, b) => !state.mask || order.indexOf(b) <= order.indexOf(a);
      const lines = [
        h('div', { class: 'ch05-pair-score' },
          h('div', {}, h('span', { class: 'ch05-lab', text: tr('ch05-sh-score-first') }), h('span', { class: 'ch05-num', text: fx(p.scoreBefore, 3) })),
          h('div', {}, h('span', { class: 'ch05-lab', text: tr('ch05-sh-score-second') }), h('span', { class: 'ch05-num', text: fx(p.scoreAfter, 3) }))),
        h('p', { class: 'ch05-pair-read', text: tr(same ? 'ch05-sh-score-same' : 'ch05-sh-score-diff') }),
        h('p', { class: 'ch05-pair-small', text: tr('ch05-sh-slots', { r1: rel(-p.distBefore), r2: rel(-p.distAfter) }) }),
      ];
      if (state.mask) {
        lines.push(h('p', { class: 'ch05-pair-small', text: tr('ch05-sh-sees', {
          a: WORDS[state.a], b: WORDS[state.b],
          v1: tr(can(current.before, state.a, state.b) ? 'ch05-sh-can' : 'ch05-sh-cannot'),
          v2: tr(can(current.after, state.a, state.b) ? 'ch05-sh-can' : 'ch05-sh-cannot'),
        }) }));
      }
      pairOut.replaceChildren(...lines);
    }

    function update() {
      const second = secondOrder();
      const c = compare(toy, ORIGINAL, second, state.mode, state.mask);
      current = c;
      secondHost.replaceChildren(h('div', { class: 'ch05-order-label', text: tr('ch05-sh-second-label') }), chips(second, 'second'));

      // the verdict
      const nSame = c.words.filter((w) => w.same).length;
      let text;
      if (state.mode === 'none' && !state.mask) text = tr('ch05-sh-v-all', { diff: sci(c.maxDiff), total: N });
      else if (state.mode === 'none') text = tr(nSame === 0 ? 'ch05-sh-v-set-none' : 'ch05-sh-v-set', { n: nSame, total: N });
      else text = tr('ch05-sh-v-pos', { changed: N - nSame, total: N });
      verdict.textContent = text;

      // the two attention maps
      const runs = [c.A, c.B];
      const orders = [c.before, c.after];
      for (let i = 0; i < 2; i++) {
        const labels = orders[i].map((w) => WORDS[w]);
        const opts = {
          rows: N, cols: N, values: weightsFor(runs[i], orders[i], state.mask), rowLabels: labels, colLabels: labels,
          min: 0, max: 1, diverging: false, format: (v) => v.toFixed(2), minCell: 30, maxCell: 56, showNumbers: true, tools: false,
          legend: true,
        };
        if (maps[i]) {
          maps[i].cellLabel = (r, cc, masked) => tr(masked ? 'ch05-sh-cell-masked' : 'ch05-sh-cell', { a: labels[r], b: labels[cc] });
          maps[i].setOptions(opts);
        } else {
          const hm = new LabelledHeatmap(mapHosts[i], { ...opts, ariaLabel: tr(i === 0 ? 'ch05-sh-map-first' : 'ch05-sh-map-second'), cellLabel: (r, cc, masked) => tr(masked ? 'ch05-sh-cell-masked' : 'ch05-sh-cell', { a: labels[r], b: labels[cc] }) });
          maps[i] = hm;
        }
        mapTitles[i].textContent = tr(i === 0 ? 'ch05-sh-map-first' : 'ch05-sh-map-second');
      }

      // the table of outputs, one row per word (in the words' own order, not the slots')
      const head = h('tr', {},
        h('th', { scope: 'col', text: tr('ch05-sh-col-word') }),
        h('th', { scope: 'col', text: tr('ch05-sh-col-before') }),
        h('th', { scope: 'col', text: tr('ch05-sh-col-after') }),
        h('th', { scope: 'col', text: tr('ch05-sh-col-same') }),
        state.mask ? h('th', { scope: 'col', text: tr('ch05-sh-col-set') }) : null);
      const body = c.words.map((w) => h('tr', { class: w.same ? 'is-same' : 'is-diff' },
        h('th', { scope: 'row' }, h('code', { class: 'ch05-chip', style: { '--w': `var(--series-${w.word + 1})` }, text: WORDS[w.word] })),
        h('td', { 'data-label': tr('ch05-sh-col-before'), text: vec(w.outBefore, 3, 2) }),
        h('td', { 'data-label': tr('ch05-sh-col-after'), text: vec(w.outAfter, 3, 2) }),
        h('td', { class: 'ch05-flag', 'data-label': tr('ch05-sh-col-same'), text: tr(w.same ? 'ch05-sh-same' : 'ch05-sh-different') }),
        state.mask ? h('td', { class: 'ch05-flag', 'data-label': tr('ch05-sh-col-set'), text: tr(w.sameSet ? 'ch05-sh-yes' : 'ch05-sh-no') }) : null));
      tableHost.replaceChildren(h('div', { class: 'scroll-x', 'aria-label': tr('ch05-sh-table-label') },
        h('table', { class: 'data-table ch05-outtable' }, h('thead', {}, head), h('tbody', {}, body))));
      updatePair();
    }

    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch05-sh-title') }),
      h('div', { class: 'ch05-controls' }, modeSeg.el, maskSeg.el, h('div', { class: 'ch05-second' }, secondSeg.el, again)),
      h('div', { class: 'ch05-orders' }, firstOrder, secondHost),
      verdict,
      h('div', { class: 'ch05-maps' },
        h('figure', { class: 'ch05-fig' }, mapTitles[0], mapHosts[0]),
        h('figure', { class: 'ch05-fig' }, mapTitles[1], mapHosts[1])),
      h('p', { class: 'widget-caption', text: tr('ch05-sh-map-cap') }),
      tableHost,
      h('p', { class: 'widget-caption', text: tr('ch05-sh-table-cap', { d: toy.d }) }),
      h('hr', { class: 'ch05-sep' }),
      h('h3', { class: 'widget-title', text: tr('ch05-sh-pair-title') }),
      h('div', { class: 'ch05-pair-pick' }, mkSel('ch05-sh-pick-a', 'a'), mkSel('ch05-sh-pick-b', 'b')),
      pairOut,
      h('p', { class: 'widget-caption', text: tr('ch05-sh-cap') }));
    update();
  }

  render();
  onLangChange(() => keepFocus(host, render));
  return {
    state,
    get current() { return current; },
    /** For scripts: set the choices and redraw. */
    set(partial) { Object.assign(state, partial); render(); },
    verdictText: () => host.querySelector('.ch05-verdict')?.textContent || '',
  };
}

export { MODES };
