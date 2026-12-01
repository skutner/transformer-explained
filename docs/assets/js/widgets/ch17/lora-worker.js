// Module worker for chapter 17's LoRA fine-tune: all the work is in lora-run.js (see the messages there).
// The loop yields through a MessageChannel between two slices, so a reset or a new run is handled promptly.

import { LoraController, fetchModelFiles } from './lora-run.js';

const channel = new MessageChannel();
let queued = false;

const controller = new LoraController({
  post: (msg) => self.postMessage(msg),
  load: fetchModelFiles,
  schedule() {
    if (queued) return;
    queued = true;
    channel.port2.postMessage(0);
  },
});

channel.port1.onmessage = () => { queued = false; controller.slice(); };
self.onmessage = (event) => { controller.handle(event.data); };
self.postMessage({ type: 'hello' });
