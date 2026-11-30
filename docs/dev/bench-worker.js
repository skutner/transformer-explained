// Dev-only: trains the tiny GPT inside a module Web Worker for a fixed time and
// reports speed. Proves the engine runs in a browser worker and measures how fast.
import { Trainer } from '../assets/js/worker/trainer.js';

self.onmessage = async (e) => {
  const { cfg, seconds } = e.data;
  try {
    const text = await (await fetch(new URL('../assets/data/en-shakespeare.txt', import.meta.url))).text();
    const trainer = new Trainer({ ...cfg, text });
    const firstVal = trainer.evalVal();
    const t0 = performance.now();
    let last;
    while (performance.now() - t0 < seconds * 1000) last = trainer.step();
    const elapsed = (performance.now() - t0) / 1000;
    self.postMessage({
      ok: true, steps: trainer.stepCount, stepsPerSec: trainer.stepCount / elapsed,
      firstVal, lastLoss: last && last.loss, val: trainer.evalVal(), params: trainer.model.paramCount(),
      sample: trainer.sample('ROMEO:', 80),
    });
  } catch (err) {
    self.postMessage({ ok: false, error: String(err && err.stack || err) });
  }
};
