// Module worker for chapter 12's overfitting widget: trains one tiny model off the main thread.
//   in : { type: 'start', run: { sentences, seed } }
//   out: { type: 'info', info }, then { type: 'step', step } after steps and { type: 'point', step, train, val } at
//        each measurement, then { type: 'done', sample, ms }, or { type: 'error', message }
// The page stops a run by terminating the worker.

import { runSteps } from './overfit-core.js';

self.onmessage = (event) => {
  const msg = event.data;
  if (!msg || msg.type !== 'start') return;
  try {
    const t0 = performance.now();
    for (const ev of runSteps(msg.run)) {
      if (ev.type === 'step' && ev.step % 5 !== 0) continue; // a message every five steps is plenty
      self.postMessage(ev.type === 'done' ? { ...ev, ms: performance.now() - t0 } : ev);
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message ? err.message : err) });
  }
};
