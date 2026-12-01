// Chapter 17: the page's side of the fine-tune. It starts the module worker; if the worker cannot start, the same
// controller (lora-run.js) runs on the main thread in short slices, so the widget still works (more slowly for the
// rest of the page). Messages are those listed in lora-run.js.

import { t } from '../../ui/i18n.js';
import S from '../../i18n/ch17.js';
import { LoraController, fetchModelFiles } from './lora-run.js';

export function createLoraClient() {
  const listeners = new Set();
  const emit = (msg) => { for (const fn of listeners) fn(msg); };
  const client = {
    mode: 'worker',
    on(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    send(msg) { send(msg); },
    stop() { worker?.terminate(); worker = null; },
  };
  let worker = null;
  let controller = null;
  let heard = false; // has the worker said hello?
  const unanswered = []; // messages sent before the worker said hello, replayed if it never does

  function startMain() {
    client.mode = 'main';
    worker?.terminate();
    worker = null;
    controller = new LoraController({
      post: emit,
      load: fetchModelFiles,
      schedule: () => setTimeout(() => controller.slice(), 0),
    });
    for (const msg of unanswered.splice(0)) controller.handle(msg);
  }

  function send(msg) {
    if (controller) controller.handle(msg);
    else {
      if (!heard) unanswered.push(msg);
      worker.postMessage(msg);
    }
  }

  try {
    worker = new Worker(new URL('./lora-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      if (e.data.type === 'hello') { heard = true; unanswered.length = 0; return; }
      emit(e.data);
    };
    worker.onerror = (e) => {
      // The worker could not start (for example module workers are not supported): run here instead.
      e.preventDefault?.();
      if (!heard) startMain();
      else emit({ type: 'error', run: 0, message: String(e.message || t(S, 'ch17-lora-worker-stopped')) });
    };
  } catch {
    startMain();
  }
  return client;
}
