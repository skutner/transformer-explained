// The learning-rate widget's numbers: plain gradient descent on the valley with four learning rates. DOM-free.
//
// On f = 1/2 (a u^2 + b v^2) one step of gradient descent multiplies the coordinate u by (1 - lr a) and v by (1 - lr b).
// So it converges exactly when both factors are between -1 and 1, i.e. lr < 2 / max(a, b); the fastest worst case is
// lr = 2 / (a + b). The four cases below are chosen from those two numbers, then run with the engine's SGD.

import { SURFACES, VALLEY, valleyCurvature, valleyRates } from './surfaces.js';
import { sgdRun } from './race-core.js';

export const LR_STEPS = 80;
/** The cases are these multiples of the stability limit (the fourth is the best rate, 2 / (a + b)). */
export const LR_FACTORS = { small: 0.04, smooth: 0.4, big: 1.1 };

export function lrLimits() {
  const { min, max } = valleyCurvature();
  return { limit: 2 / max, best: 2 / (max + min) };
}

/** The four cases: id, learning rate, the factor per step along and across the valley, and the run itself. */
export function lrCases(steps = LR_STEPS) {
  const { limit, best } = lrLimits();
  const surface = SURFACES.valley;
  const lrs = { small: LR_FACTORS.small * limit, smooth: LR_FACTORS.smooth * limit, best, big: LR_FACTORS.big * limit };
  return Object.entries(lrs).map(([id, lr]) => {
    const run = sgdRun(surface, surface.start, lr, steps);
    return { id, lr, rates: valleyRates(lr), path: run.path, loss: run.loss };
  });
}

export { VALLEY };
