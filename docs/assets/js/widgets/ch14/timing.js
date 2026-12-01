// Times the demo model in this browser: one pass over T tokens with an empty cache (prefill), against T passes of one token
// each that fill the cache one token at a time (decode). Browsers round timer readings (to 0.1 ms in Chrome, 1 ms in Safari),
// and one pass takes about as long as that, so every measurement repeats the work until at least `minMs` have gone by and
// divides. The first few runs are thrown away (the browser is still compiling the code). The page stays responsive:
// the work is cut into pieces with a pause between them.

import { noGrad } from '../../engine/index.js';

const now = () => performance.now();
// Give the page back to the browser after about 30 ms of work, not after every round: in a tab the browser slows down
// (a hidden tab runs timers about once a second) the number of pauses decides how long the measurement takes.
let lastPause = now();
const pause = async () => {
  if (now() - lastPause < 30) return;
  await new Promise((r) => setTimeout(r, 0));
  lastPause = now();
};

/** Average milliseconds per call of fn, repeating for at least minMs. Takes the best (lowest) of `rounds` rounds. */
async function perCall(fn, { minMs = 25, rounds = 3 } = {}) {
  let best = Infinity;
  for (let r = 0; r < rounds; r++) {
    let n = 0;
    const t0 = now();
    let elapsed;
    do { fn(); n++; elapsed = now() - t0; } while (elapsed < minMs);
    best = Math.min(best, elapsed / n);
    await pause();
  }
  return best;
}

/** The sizes of the prompt that are timed: 1, then a few more up to the model's context length. */
export function promptSizes(contextLength) {
  const sizes = [1, 4, 8, 16, 32].filter((n) => n <= contextLength);
  if (!sizes.includes(contextLength)) sizes.push(contextLength);
  return sizes;
}

/**
 * Measure the model. ids: token ids to cycle through. Returns rows { T, prefill, oneByOne, lastStep } in milliseconds:
 *   prefill   one pass over T tokens (a fresh cache is created and filled)
 *   oneByOne  T passes of one token each, the cache growing from 0 to T tokens
 *   lastStep  the last of those T passes (the cache already holds T - 1 tokens)
 */
export async function measureModel(model, ids, { sizes = promptSizes(model.config.contextLength), onProgress, minMs = 25, rounds = 3 } = {}) {
  const prompt = (T) => Int32Array.from({ length: T }, (_, i) => ids[i % ids.length]);
  // warm-up: run everything a few times so the first measured numbers are not the slow, not-yet-compiled ones
  for (let i = 0; i < 20; i++) {
    const c = model.createCache();
    noGrad(() => model.forward(prompt(8), 1, 8, { cache: c }));
    noGrad(() => model.forward(ids.subarray(0, 1), 1, 1, { cache: c }));
  }
  await pause();
  const rows = [];
  for (const T of sizes) {
    const p = prompt(T);
    const prefill = await perCall(() => noGrad(() => model.forward(p, 1, T, { cache: model.createCache() })), { minMs, rounds });
    const oneByOne = await perCall(() => {
      const c = model.createCache();
      noGrad(() => { for (let i = 0; i < T; i++) model.forward(p.subarray(i, i + 1), 1, 1, { cache: c }); });
    }, { minMs, rounds });
    // the last step alone: build a cache of T - 1 tokens once, then run one more token on a copy of its handle each time
    const base = model.createCache();
    if (T > 1) noGrad(() => model.forward(p.subarray(0, T - 1), 1, T - 1, { cache: base }));
    const lastStep = await perCall(() => {
      const c = { layers: base.layers.map((l) => ({ k: l.k, v: l.v })), length: base.length };
      noGrad(() => model.forward(p.subarray(T - 1, T), 1, 1, { cache: c }));
    }, { minMs, rounds });
    rows.push({ T, prefill, oneByOne, lastStep });
    onProgress?.(rows.slice());
  }
  return rows;
}
