// Widget "ch10-blocks": the local backward rule of add, multiply, matrix product, softmax and RMSNorm, as numbers in and
// numbers out. The engine computes the output and the gradients; the same gradients are written out from the rule with plain
// loops next to them.

import { segmented, button } from '../../ui/controls.js';
import { h } from '../../ui/util.js';
import { t, onLangChange } from '../../ui/i18n.js';
import S from '../../i18n/ch10.js';
import { BLOCKS, blockExample } from './core-blocks.js';
import { numTable } from './table.js';
import { sci, fx } from './format.js';

const tr = (k, v) => t(S, k, v);
const VARIANTS = 6;
const DIGITS = { add: 2, mul: 2, matmul: 2, softmax: 3, norm: 3 };

export function mountBlocks(host) {
  const state = { kind: 'add', variant: 0 };
  const stops = [];
  let current = null;

  // the controls are built from `state`, so a language change can build them again without losing the choice
  let kindSeg = null, another = null;
  // the whole-tables region is not live: announcing every table on each click is too much, so `status` (the short check line) is the live part
  const body = h('div', { class: 'ch10-blocks-body' });
  const status = h('p', { class: 'ch10-readout', role: 'status', 'aria-live': 'polite' });

  function render() {
    const ex = blockExample(state.kind, state.variant);
    current = ex;
    const d = DIGITS[state.kind];
    const k = state.kind;
    const tensorOf = (arr, name, caption, opts = {}) => numTable(arr.data, arr.shape, { digits: d, label: caption || name, caption, ...opts });
    const unit = (heading, ...children) => h('div', { class: 'ch10-unit' }, h('h4', { class: 'ch10-sub', text: heading }), h('div', { class: 'ch10-tensors' }, children));
    const forward = unit(tr('ch10-blocks-forward'),
      ...ex.inputs.map((i) => tensorOf(i, i.name, tr(`ch10-blocks-in-${k}-${i.name}`))),
      h('span', { class: 'ch10-arrow', 'aria-hidden': 'true', text: '→' }),
      tensorOf(ex.output, 'out', tr(`ch10-blocks-out-${k}`), { strong: true }));
    const arriving = tensorOf(ex.upstream, 'g', tr('ch10-blocks-upstream'));
    const back = unit(tr('ch10-blocks-backward'),
      arriving,
      h('span', { class: 'ch10-arrow', 'aria-hidden': 'true', text: '→' }),
      ...ex.grads.map((gr) => tensorOf(gr, gr.name, tr(`ch10-blocks-grad-${k}-${gr.name}`), { strong: true })));
    const rule = h('div', { class: 'ch10-rule' },
      h('p', { class: 'ch10-rule-words', text: tr(`ch10-blocks-rule-${k}`) }),
      h('p', { class: 'ch10-rule-formula', text: tr(`ch10-blocks-formula-${k}`) }));
    const extras = [];
    if (k === 'softmax') {
      extras.push(h('div', { class: 'ch10-unit' },
        h('h4', { class: 'ch10-sub', text: tr('ch10-blocks-jac-title') }),
        h('div', { class: 'ch10-tensors' },
          numTable(ex.jacobian.flat(), [4, 4], { digits: 3, label: tr('ch10-blocks-jac-aria'), caption: tr('ch10-blocks-jac-cap') }),
          h('p', { class: 'ch10-note', text: tr('ch10-blocks-jac-note', { sum: sci(Math.abs(ex.gradSum), 1), diff: sci(ex.jacDiff, 1) }) }))));
    }
    if (k === 'norm') extras.push(h('p', { class: 'ch10-note', text: tr('ch10-blocks-norm-note', { dot: fx(ex.xDotGrad, 4) }) }));
    body.replaceChildren(rule, forward, back, ...extras);
    status.textContent = tr('ch10-blocks-check', { rule: ex.ruleDiff === 0 ? tr('ch10-exactly-zero') : sci(ex.ruleDiff, 1), fd: ex.fdDiff === 0 ? tr('ch10-exactly-zero') : sci(ex.fdDiff, 1), n: state.variant === 0 ? tr('ch10-blocks-example-first') : tr('ch10-blocks-example-n', { n: state.variant + 1 }) });
  }

  function build() {
    const hadFocus = host.contains(document.activeElement) && document.activeElement.closest('.ch10-blocks-controls');
    kindSeg = segmented({
      label: tr('ch10-blocks-kind'),
      options: BLOCKS.map((k) => ({ value: k, label: tr(`ch10-blocks-name-${k}`) })),
      value: state.kind,
      onChange: (k) => { state.kind = k; state.variant = 0; render(); },
    });
    another = button({ label: tr('ch10-blocks-another'), onClick: () => { state.variant = (state.variant + 1) % VARIANTS; render(); } });
    const first = button({ label: tr('ch10-blocks-first'), onClick: () => { state.variant = 0; render(); } });
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch10-blocks-title') }),
      h('div', { class: 'ch10-blocks-controls' }, kindSeg.el, h('div', { class: 'ch10-blocks-buttons' }, another, first)),
      body, status,
      h('p', { class: 'widget-caption', text: tr('ch10-blocks-cap') }));
    render();
    if (hadFocus) another.focus({ preventScroll: true });
  }

  build();
  stops.push(onLangChange(build));

  return {
    state,
    select(kind, variant = 0) { kindSeg.set(kind, { silent: true }); state.kind = kind; state.variant = variant; render(); return current; },
    current: () => current,
    destroy() { stops.forEach((s) => s()); },
  };
}
