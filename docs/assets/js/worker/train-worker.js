// The tiny GPT's training worker (a module Web Worker). All the logic is in train-core.js; this file only
//   - forwards the page's messages to the core,
//   - fetches the two big texts when the page asks for them,
//   - and runs the training in short slices, yielding between them through a MessageChannel so that pause, sample and
//     snapshot messages are handled between two slices.
// DOM-free: no document or window here.

import { TrainCore } from './train-core.js';

const TEXTS = {
  shakespeare: new URL('../../data/en-shakespeare.txt', import.meta.url),
  creanga: new URL('../../data/ro-creanga.txt', import.meta.url),
};

async function loadText(source) {
  const url = TEXTS[source];
  if (!url) throw new Error(`no text called ${source}`);
  const res = await fetch(url);
  if (!res.ok) throw Object.assign(new Error(`HTTP ${res.status}`), { status: res.status });
  return res.text();
}

const channel = new MessageChannel();
let queued = false;

function schedule() {
  if (queued) return;
  queued = true;
  channel.port2.postMessage(0);
}

channel.port1.onmessage = () => {
  queued = false;
  try {
    core.runSlice(); // calls schedule() itself while there is more to do
  } catch (e) {
    core.running = false;
    core.fail(e);
    core.post({ type: 'paused', run: core.run, reason: 'error', step: core.trainer ? core.trainer.stepCount : 0 });
  }
};

const core = new TrainCore({
  post: (msg, transfer) => self.postMessage(msg, transfer || []),
  loadText,
  schedule,
});

self.onmessage = (e) => { core.handle(e.data); };
self.postMessage({ type: 'hello', run: 0 });
