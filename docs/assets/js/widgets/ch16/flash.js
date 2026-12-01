// Widget: FlashAttention tiling (data-widget="ch16-flash"). A diagram, not a GPU measurement: the score matrix of one head is cut into tiles, the tiles are visited in
// the loop order of Dao et al. (2022), Algorithm 1 (outer loop over the K/V blocks j, inner loop over the Q blocks i), and each tile is computed inside the small fast
// memory (SRAM) and thrown away. A second part counts how many numbers the full score matrix has for a text length the reader picks.

import { h } from '../../ui/util.js';
import { slider } from '../../ui/controls.js';
import { t, onLangChange } from '../../ui/i18n.js';
import { mountDiagram } from '../../ui/svg.js';
import S from '../../i18n/ch16.js';
import { stepper } from './stepper.js';
import { buildFlash, FLASH_TR, FLASH_TC } from './diagrams.js';
import { scoreEntries, flashTiles } from './parallel-core.js';
import { fmtInt, sizeText } from './format.js';

const tr = (k, v) => t(S, k, v);
export const T_OPTIONS = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
export const BYTES_PER_SCORE = 2; // 16-bit numbers: an example, as in chapter 14

export function mountFlash(host) {
  const state = { step: 0, T: T_OPTIONS.indexOf(4096) };
  const total = FLASH_TR * FLASH_TC;
  const order = flashTiles(FLASH_TR, FLASH_TC);
  let diagram = null, sp = null;
  const caption = h('p', { class: 'c16-caption', 'aria-live': 'polite' });
  const counts = h('p', { class: 'c16-real' });
  const calcOut = h('p', { class: 'c16-real', 'aria-live': 'polite' });

  function captionText(step) {
    if (step === 0) return tr('ch16-flash-s0', { tr: FLASH_TR, tc: FLASH_TC, n: total });
    const { i, j } = order[step - 1];
    let text = tr(i === 0 ? 'ch16-flash-s-first' : 'ch16-flash-s-next', { n: step - 1, i, j });
    if (step === total) text += ' ' + tr('ch16-flash-done');
    return text;
  }
  function redraw() {
    diagram?.rebuild();
    caption.textContent = captionText(state.step);
    counts.textContent = tr('ch16-flash-counts', { done: state.step, total, written: 0 });
    host.dataset.step = String(state.step);
    host.dataset.steps = String(total);
  }
  function paintCalc() {
    const T = T_OPTIONS[state.T];
    const entries = scoreEntries(T);
    calcOut.textContent = tr('ch16-flash-calc', { T: fmtInt(T), entries: fmtInt(entries), size: sizeText(entries * BYTES_PER_SCORE), bytes: BYTES_PER_SCORE });
    host.dataset.flashT = String(T);
    host.dataset.flashEntries = String(entries);
  }
  function render() {
    diagram?.stop();
    sp?.pause();
    sp = stepper({
      label: tr('ch16-step'), max: total, value: state.step, format: (v) => tr('ch16-flash-step-of', { i: v, n: total }),
      playLabel: tr('ch16-play'), pauseLabel: tr('ch16-pause'), playMs: 700,
      onChange: (v) => { state.step = v; redraw(); },
    });
    const diagramHost = h('div', { class: 'c16-diagram' });
    const frame = h('div', { class: 'c16-frame diagram-box', role: 'group', 'aria-label': tr('ch16-aria-flash') }, diagramHost);
    const sT = slider({
      label: tr('ch16-flash-T'), min: 0, max: T_OPTIONS.length - 1, step: 1, value: state.T, format: (i) => fmtInt(T_OPTIONS[i]),
      onInput: (i) => { state.T = i; paintCalc(); },
    });
    host.classList.add('c16-widget');
    host.replaceChildren(
      h('h3', { class: 'widget-title', text: tr('ch16-flash-title') }),
      sp.el, frame, caption, counts,
      h('h4', { class: 'c16-sub-title', text: tr('ch16-flash-calc-title') }),
      sT.el, calcOut,
      h('p', { class: 'widget-caption', text: tr('ch16-flash-caption') }));
    diagram = mountDiagram(diagramHost, (w) => buildFlash(w, state.step, tr));
    redraw();
    paintCalc();
  }
  render();
  onLangChange(render);
  return { state, host, setStep: (s) => { state.step = s; sp.set(s, { silent: true }); redraw(); }, stop() { diagram?.stop(); sp?.pause(); } };
}
