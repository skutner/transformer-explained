// Chapter 17: the fine-tune as a small state machine that talks in messages, so the same code runs in the
// module worker (lora-worker.js) and, if a worker cannot start, on the page's main thread (lora-client.js).
// DOM-free.
//
//   in : { type: 'init', url }               load the demo model (url without the .json/.bin ending)
//        { type: 'train', run, settings }    start a fine-tune from the untouched demo model
//        { type: 'merge', run }              fold the adapters into the weights
//        { type: 'reset' }                   stop what runs and go back to the untouched demo model
//   out: { type: 'ready', base }             the demo model is loaded; base = its probabilities and samples
//        { type: 'started', run, info }      the adapters are attached; info = counts, before-view
//        { type: 'progress', run, step, losses }   (losses since the last message)
//        { type: 'done', run, result, ms }
//        { type: 'merged', run, result }
//        { type: 'reset', base }
//        { type: 'error', run, message }

import { LoraSession } from './lora-core.js';

const SLICE_MS = 30; // how long one slice of steps may run before the loop yields

const now = () => (typeof performance !== 'undefined' ? performance : Date).now();

export class LoraController {
  /**
   * post(message): send a message to the page.
   * load(url): resolve to { manifest, bin }.
   * schedule(): ask for another call of slice() as soon as other messages have been handled.
   */
  constructor({ post, load, schedule }) {
    this.post = post;
    this.load = load;
    this.schedule = schedule;
    this.session = null;
    this.running = false;
    this.run = 0;
    this.sent = 0;
    this.t0 = 0;
  }

  handle(msg) {
    try {
      if (msg.type === 'init') return this.init(msg.url);
      if (!this.session) throw new Error('the demo model is not loaded yet');
      if (msg.type === 'train') this.train(msg);
      else if (msg.type === 'merge') this.merge(msg);
      else if (msg.type === 'reset') this.reset();
    } catch (err) {
      this.running = false;
      this.post({ type: 'error', run: msg.run ?? this.run, message: String(err && err.message ? err.message : err) });
    }
    return undefined;
  }

  async init(url) {
    try {
      const { manifest, bin } = await this.load(url);
      this.session = new LoraSession(manifest, bin);
      this.post({ type: 'ready', base: this.session.baseView(), total: this.session.total });
    } catch (err) {
      this.post({ type: 'error', run: 0, message: String(err && err.message ? err.message : err) });
    }
  }

  train({ run, settings }) {
    this.run = run;
    const info = this.session.begin(settings);
    this.sent = 0;
    this.t0 = now();
    this.running = true;
    this.post({ type: 'started', run, info, settings: this.session.settings });
    this.schedule();
  }

  /** Run steps for a short while, report, and ask to be called again until the fine-tune is finished. */
  slice() {
    if (!this.running) return;
    try {
      const s = this.session;
      const t = now();
      while (!s.done && now() - t < SLICE_MS) s.step();
      this.post({ type: 'progress', run: this.run, step: s.stepCount, losses: s.losses.slice(this.sent) });
      this.sent = s.losses.length;
      if (s.done) {
        this.running = false;
        const result = s.finish();
        this.post({ type: 'done', run: this.run, result, ms: now() - this.t0 });
      } else this.schedule();
    } catch (err) {
      this.running = false;
      this.post({ type: 'error', run: this.run, message: String(err && err.message ? err.message : err) });
    }
  }

  merge({ run }) {
    if (this.running) throw new Error('wait for the fine-tune to finish');
    this.post({ type: 'merged', run, result: this.session.merge() });
  }

  reset() {
    this.running = false;
    this.session.reset();
    this.post({ type: 'reset', base: this.session.baseView() });
  }
}

/** Fetch the demo model's two files. Used by the worker and by the main-thread fallback. */
export async function fetchModelFiles(url) {
  const [mres, bres] = await Promise.all([fetch(`${url}.json`), fetch(`${url}.bin`)]);
  if (!mres.ok || !bres.ok) throw new Error(`could not load the demo model (${mres.status}, ${bres.status})`);
  return { manifest: await mres.json(), bin: new Uint8Array(await bres.arrayBuffer()) };
}
