// The schedule widget's numbers. DOM-free: the page, the prose facts and the tests share it.

import { warmupCosine } from '../../engine/index.js';
import { SIZE_PRESETS, DEFAULT_SIZE } from '../../worker/presets.js';

/** The size the GPT playground starts with (the playground presets' DEFAULT_SIZE). */
export const PLAYGROUND_DEFAULT = DEFAULT_SIZE;
export const PRESET_IDS = ['small', 'medium', 'large'];

/** The schedule settings of a playground preset, in the engine's names. */
export const presetSchedule = (id) => {
  const p = SIZE_PRESETS[id];
  return { warmupSteps: p.warmupSteps, totalSteps: p.totalSteps, maxLr: p.lr, minLr: p.minLr };
};

/** lr for steps 0..n, sampled so that at most about 800 points are drawn (the first and last step are always included). */
export function sample(settings, n = settings.totalSteps) {
  const f = warmupCosine(settings);
  const stride = Math.max(1, Math.ceil(n / 800));
  const xs = [], ys = [];
  for (let s = 0; s < n; s += stride) { xs.push(s); ys.push(f(s)); }
  xs.push(n); ys.push(f(n));
  return { xs, ys };
}

/** The schedule written out again from the formula (no engine code), for the self-check. */
export function byHand({ warmupSteps: W, totalSteps: T, maxLr, minLr }, s) {
  if (s < W) return (maxLr * (s + 1)) / W;
  const progress = Math.min(1, (s - W) / Math.max(1, T - W));
  return minLr + 0.5 * (maxLr - minLr) * (1 + Math.cos(Math.PI * progress));
}
