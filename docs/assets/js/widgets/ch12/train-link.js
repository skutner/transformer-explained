// The page's end of the playground's training worker (docs/assets/js/worker/train-worker.js), used by the live
// mini training of chapter 12. The worker is not changed; this file only talks to it.
//
//   const link = await openTrainer({ onMessage });
//   const ready = await link.request({ type: 'init', source: 'sentences', arch: 'modern', custom: {...}, seed: 1 });
//   link.send({ type: 'start' });
//
// Every message the worker sends carries `run`, the number of the run it belongs to. After a reset (a new init) the
// old run's last messages may still be on their way: they are dropped here, as the playground's client does.
// When module workers are not available (or the worker fails to start), the same TrainCore runs on the main thread,
// one 40 ms slice per timer tick, so the page still works, only less smoothly.

const RUN_BOUND = new Set(['progress', 'samples', 'score', 'paused', 'attention', 'error']);
const HELLO_TIMEOUT_MS = 8000;

export function openTrainer({ onMessage }) {
  let nextId = 1;
  const pending = new Map();
  let run = 0;
  let initId = null;
  let worker = null;
  let core = null;
  let timer = 0;
  let closed = false;
  const link = { mode: null, send, request, terminate };

  function receive(msg) {
    if (!msg || closed) return;
    const p = msg.id != null ? pending.get(msg.id) : null;
    if (p) {
      pending.delete(msg.id);
      if (msg.id === initId) initId = null;
    }
    if (msg.type === 'ready' || msg.type === 'loaded') run = msg.run;
    else if (!p && RUN_BOUND.has(msg.type) && (initId !== null || msg.run !== run)) return; // an older run
    if (p) (msg.type === 'error' ? p.reject : p.resolve)(msg);
    onMessage(msg);
  }

  function send(msg) {
    if (closed) return;
    if (worker) worker.postMessage(msg);
    else if (core) core.handle(msg);
  }

  function request(msg) {
    const id = nextId++;
    if (msg.type === 'init' || msg.type === 'load') initId = id;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      send({ ...msg, id });
    });
  }

  function terminate() {
    closed = true;
    clearTimeout(timer);
    worker?.terminate();
    worker = null;
    for (const p of pending.values()) p.reject({ type: 'error', code: 'terminated' });
    pending.clear();
  }

  async function startInline() {
    link.mode = 'main';
    const { TrainCore } = await import('../../worker/train-core.js');
    let queued = false;
    core = new TrainCore({
      post: (m) => setTimeout(() => receive(m), 0),
      loadText: async () => { throw new Error('no text'); },
      schedule: () => {
        if (queued) return;
        queued = true;
        timer = setTimeout(() => {
          queued = false;
          try { core.runSlice(); } catch (e) {
            // the same two messages the worker sends when a slice throws (worker/train-worker.js): the error, then "paused"
            core.running = false;
            core.fail(e);
            core.post({ type: 'paused', run: core.run, reason: 'error', step: core.trainer ? core.trainer.stepCount : 0 });
          }
        }, 0);
      },
    });
    return link;
  }

  return new Promise((resolve) => {
    let settled = false;
    const fallback = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      worker?.terminate();
      worker = null;
      startInline().then(resolve);
    };
    try {
      worker = new Worker(new URL('../../worker/train-worker.js', import.meta.url), { type: 'module' });
    } catch { fallback(); return; }
    timer = setTimeout(fallback, HELLO_TIMEOUT_MS);
    worker.onmessage = (e) => {
      const msg = e.data;
      if (msg && msg.type === 'hello' && !settled) {
        settled = true;
        clearTimeout(timer);
        link.mode = 'worker';
        resolve(link);
        return;
      }
      receive(msg);
    };
    worker.onerror = (e) => {
      e.preventDefault?.();
      if (!settled) fallback(); // it never started
      else receive({ type: 'error', run, code: 'crash', detail: e.message || 'worker error' });
    };
  });
}
