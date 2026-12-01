// A step control for the chapter 16 animations: a slider with step buttons (from controls.js) and a Play button.
// Play moves one step every `playMs`, stops at the last step, and is not offered when the reader prefers reduced motion
// (the steps are then read by moving the slider, and every step's text is on the page). Nothing plays on load.

import { slider, button } from '../../ui/controls.js';
import { h, prefersReducedMotion } from '../../ui/util.js';

/**
 * stepper({ label, max, value, format, onChange, playLabel, pauseLabel, playMs })
 * Returns { el, get(), set(v, {silent}), setMax(n), pause(), play(), isPlaying() }.
 */
export function stepper({ label, max, value = 0, format, onChange, playLabel = 'Play', pauseLabel = 'Pause', playMs = 1100 } = {}) {
  let timer = null;
  let playing = false;
  const sl = slider({
    label, min: 0, max, step: 1, value, format,
    onInput: (v) => { pause(); onChange?.(v); },
  });
  let playBtn = null;
  if (!prefersReducedMotion()) {
    playBtn = button({ label: playLabel, variant: 'primary', icon: 'play', onClick: () => (playing ? pause() : play()) });
    playBtn.setAttribute('aria-pressed', 'false');
  }
  const el = h('div', { class: 'c16-stepper' }, playBtn, sl.el);

  function paintPlay() {
    if (!playBtn) return;
    const span = playBtn.querySelector('span');
    if (span) span.textContent = playing ? pauseLabel : playLabel;
    playBtn.setAttribute('aria-pressed', String(playing));
  }
  function pause() {
    playing = false;
    if (timer) clearInterval(timer);
    timer = null;
    paintPlay();
  }
  function play() {
    if (!playBtn) return;
    const top = Number(sl.input.max);
    if (sl.get() >= top) { sl.set(0, { silent: true }); onChange?.(0); }
    playing = true;
    paintPlay();
    timer = setInterval(() => {
      const v = sl.get();
      if (v >= Number(sl.input.max)) { pause(); return; }
      sl.set(v + 1, { silent: true });
      onChange?.(v + 1);
      if (v + 1 >= Number(sl.input.max)) pause();
    }, playMs);
  }
  return {
    el,
    get: () => sl.get(),
    set(v, { silent = false } = {}) { sl.set(v, { silent: true }); if (!silent) onChange?.(sl.get()); },
    setMax(n) { sl.setRange(0, n); },
    setLabels({ label: l, play: p, pause: q } = {}) { if (l) sl.setLabel(l); if (p) playLabel = p; if (q) pauseLabel = q; paintPlay(); },
    pause, play,
    isPlaying: () => playing,
  };
}
