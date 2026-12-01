// The page's end of the training worker: sends messages, matches replies to requests by id, and drops messages that
// belong to a run that has since been replaced (after a reset the old run's progress may still be on its way).

let nextId = 1;

// Messages that only mean something for the run that sent them.
const RUN_BOUND = new Set(['progress', 'samples', 'score', 'paused', 'attention', 'error']);

export class TrainClient {
  /**
   * @param {URL|string} url the worker script
   * @param {{ onMessage: (msg: object) => void, onCrash: (message: string) => void }} handlers
   */
  constructor(url, { onMessage, onCrash }) {
    this.onMessage = onMessage;
    this.pending = new Map(); // id -> { resolve, reject, types }
    this.run = 0; // the run the page is showing
    this.initIds = new Set(); // inits and loads that have not answered yet: until they have, the old run's messages are dropped
    this.worker = new Worker(url, { type: 'module' });
    this.worker.onmessage = (e) => this._receive(e.data);
    this.worker.onerror = (e) => {
      e.preventDefault?.();
      onCrash(e.message || 'worker error');
    };
    this.worker.onmessageerror = () => onCrash('message error');
  }

  _receive(msg) {
    if (!msg) return;
    const p = msg.id != null ? this.pending.get(msg.id) : null;
    if (p) {
      this.pending.delete(msg.id);
      this.initIds.delete(msg.id);
    }
    // A request that a newer init or load replaced: the caller is told (the promise rejects) so nobody waits for it,
    // but the page is not, and the error never reaches the run that is on screen.
    if (msg.type === 'error' && msg.code === 'superseded') {
      if (p) p.reject(msg);
      return;
    }
    if (msg.type === 'ready' || msg.type === 'loaded') {
      this.run = msg.run;
      // The worker gives every init, load and text request a number that only grows, and the newest one wins: when one
      // answers, every older one is superseded and its answer ("superseded") may come late, or never if its download
      // stalls. The live run must not wait for them. Their callers still get their reply when it arrives.
      if (msg.id != null) for (const id of [...this.initIds]) if (id < msg.id) this.initIds.delete(id);
    } else if (!p && RUN_BOUND.has(msg.type) && (this.initIds.size > 0 || msg.run !== this.run)) return; // an older run
    if (p) (msg.type === 'error' ? p.reject : p.resolve)(msg);
    this.onMessage(msg);
  }

  /** Fire and forget. */
  send(msg) {
    this.worker.postMessage(msg);
  }

  /** Send and wait for the answer (the message with the same id). Rejects with the error message the worker sent. */
  request(msg) {
    const id = nextId++;
    if (msg.type === 'init' || msg.type === 'load' || msg.type === 'text') this.initIds.add(id);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id });
    });
  }

  terminate() {
    this.worker.terminate();
    for (const p of this.pending.values()) p.reject({ type: 'error', code: 'terminated' });
    this.pending.clear();
    this.initIds.clear();
  }
}
