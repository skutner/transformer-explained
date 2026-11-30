// Module worker for chapter 7's pre-norm against post-norm widget: trains one tiny model off the main thread.
//   in : { type: 'start', run: { placement, layers, lr, warmup, seed } }
//   out: { type: 'loss', step, loss } after every step, then { type: 'done', validation, ms }, or { type: 'error', message }
// The page stops a run by terminating the worker.

import { makeRun } from './prepost-core.js';

self.onmessage = (event) => {
  const msg = event.data;
  if (!msg || msg.type !== 'start') return;
  try {
    const run = makeRun(msg.run);
    const t0 = performance.now();
    for (let i = 1; i <= run.steps; i++) self.postMessage({ type: 'loss', step: i, loss: run.step() });
    self.postMessage({ type: 'done', validation: run.validation(), ms: performance.now() - t0 });
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message ? err.message : err) });
  }
};
