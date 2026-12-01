// Minimal Chrome DevTools Protocol client for the tools. No npm packages: it
// spawns the installed Chrome, reads DevToolsActivePort, and talks to the
// browser endpoint over Node's built-in global WebSocket (flat sessions).

import { spawn } from 'node:child_process';
import { accessSync, constants, existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';

const MAC_CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const OTHER_CHROMES = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'];

export function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  if (existsSync(MAC_CHROME)) return MAC_CHROME;
  for (const dir of (process.env.PATH || '').split(delimiter)) {
    for (const name of OTHER_CHROMES) {
      const file = join(dir, name);
      try { accessSync(file, constants.X_OK); return file; } catch { /* not here */ }
    }
  }
  return OTHER_CHROMES[0]; // let spawn report that nothing was found
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Browsers started by this process; killed on exit, signals and uncaught errors.
const live = new Set();
let hooked = false;
function hookProcessCleanup() {
  if (hooked) return;
  hooked = true;
  const sync = () => { for (const b of [...live]) b.killSync(); };
  process.on('exit', sync);
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
    process.on(sig, () => { sync(); process.exit(sig === 'SIGINT' ? 130 : 143); });
  }
  process.on('uncaughtException', (e) => { console.error(e); sync(); process.exit(1); });
}

/**
 * Launch headless Chrome with a fresh temp profile.
 * Returns { port, wsUrl, version, close() }. close() kills Chrome, waits for
 * its exit and deletes the profile.
 */
export async function launchChrome({ chromePath = findChrome(), extraArgs = [] } = {}) {
  hookProcessCleanup();
  const profileDir = mkdtempSync(join(tmpdir(), 'tx-chrome-'));
  const args = [
    '--headless=new',
    `--user-data-dir=${profileDir}`,
    '--remote-debugging-port=0',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-extensions',
    '--disable-background-networking',
    '--disable-sync',
    '--disable-default-apps',
    '--hide-scrollbars',
    '--mute-audio',
    // The checker runs several pages at once; Chrome would treat all but one as background tabs and throttle their
    // timers (setTimeout once a second), which makes pages that yield to the browser often (ch13's measurement) slow
    // enough to time out. A reader's tab is in front, so the checker runs every page as if it were.
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    ...extraArgs,
    'about:blank',
  ];
  const child = spawn(chromePath, args, { stdio: ['ignore', 'ignore', 'pipe'] });
  let stderr = '';
  child.stderr.on('data', (d) => { if (stderr.length < 8000) stderr += d; });
  let exited = false;
  const exitPromise = new Promise((resolve) => {
    child.once('exit', (code, sig) => { exited = true; resolve({ code, sig }); });
    child.once('error', (e) => { exited = true; stderr += `spawn error: ${e.message}`; resolve({ code: -1, sig: null }); });
  });

  // Chrome's helper processes can inherit the stderr pipe and outlive the main process; never wait on it.
  const releasePipes = () => { try { child.stderr.destroy(); child.unref(); } catch { /* already released */ } };
  const removeProfile = () => {
    releasePipes();
    try { rmSync(profileDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); } catch { /* best effort */ }
  };
  const handle = {
    killSync() {
      live.delete(handle);
      if (!exited) { try { child.kill('SIGKILL'); } catch { /* gone */ } }
      removeProfile();
    },
    async close() {
      live.delete(handle);
      if (!exited) {
        try { child.kill('SIGTERM'); } catch { /* gone */ }
        const t = await Promise.race([exitPromise, sleep(3000).then(() => null)]);
        if (t === null && !exited) {
          try { child.kill('SIGKILL'); } catch { /* gone */ }
          await Promise.race([exitPromise, sleep(3000)]);
        }
      }
      removeProfile();
    },
  };
  live.add(handle);

  const portFile = join(profileDir, 'DevToolsActivePort');
  const deadline = Date.now() + 20000;
  while (!existsSync(portFile)) {
    if (exited) {
      await handle.close();
      throw new Error(`Chrome exited before it opened a debugging port (${chromePath}). stderr:\n${stderr.trim() || '(empty)'}`);
    }
    if (Date.now() > deadline) {
      await handle.close();
      throw new Error(`Timed out waiting for DevToolsActivePort from Chrome (${chromePath}). stderr:\n${stderr.trim() || '(empty)'}`);
    }
    await sleep(50);
  }
  // The file is written in two steps; wait until the path line is there.
  let lines = [];
  for (let i = 0; i < 40; i++) {
    lines = readFileSync(portFile, 'utf8').trim().split('\n');
    if (lines.length >= 2 && lines[1]) break;
    await sleep(25);
  }
  const port = Number(lines[0]);
  handle.port = port;
  handle.wsUrl = `ws://127.0.0.1:${port}${lines[1]}`;
  return handle;
}

/** CDP connection to the browser endpoint; page work goes through sessions. */
export class CdpClient {
  static async connect(wsUrl) {
    const c = new CdpClient();
    await c._open(wsUrl);
    await c.send('Target.setDiscoverTargets', { discover: true }); // Target.targetCrashed needs it
    return c;
  }

  constructor() {
    this._id = 0;
    this._pending = new Map();
    this._handlers = new Map(); // `${sessionId}|${method}` -> Set<fn>
    this._closed = false;
  }

  _open(wsUrl) {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrl);
      this._ws = ws;
      ws.addEventListener('open', () => resolve());
      ws.addEventListener('error', () => reject(new Error(`WebSocket error connecting to ${wsUrl}`)));
      ws.addEventListener('message', (ev) => this._onMessage(ev.data));
      ws.addEventListener('close', () => {
        this._closed = true;
        for (const p of this._pending.values()) p.reject(new Error('CDP connection closed (did Chrome crash?)'));
        this._pending.clear();
      });
    });
  }

  _onMessage(data) {
    const msg = JSON.parse(typeof data === 'string' ? data : Buffer.from(data).toString('utf8'));
    if (msg.id !== undefined) {
      const p = this._pending.get(msg.id);
      if (!p) return;
      this._pending.delete(msg.id);
      if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}${msg.error.data ? ` (${msg.error.data})` : ''}`));
      else p.resolve(msg.result);
      return;
    }
    const set = this._handlers.get(`${msg.sessionId || ''}|${msg.method}`);
    if (set) for (const fn of [...set]) fn(msg.params || {});
  }

  send(method, params = {}, sessionId, timeoutMs = 60000) {
    if (this._closed) return Promise.reject(new Error(`CDP connection closed; cannot send ${method}`));
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this._pending.delete(id);
        reject(new Error(`CDP timeout (${timeoutMs} ms) for ${method}`));
      }, timeoutMs);
      this._pending.set(id, {
        method,
        sessionId: sessionId || '',
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
      const msg = { id, method, params };
      if (sessionId) msg.sessionId = sessionId;
      this._ws.send(JSON.stringify(msg));
    });
  }

  /** Reject every in-flight command of one session (used when its renderer crashes). */
  failSession(sessionId, err) {
    for (const [id, p] of [...this._pending]) {
      if (p.sessionId === sessionId) { this._pending.delete(id); p.reject(err); }
    }
  }

  /** Forget every handler registered for a session (it is gone). */
  dropSession(sessionId) {
    for (const key of [...this._handlers.keys()]) if (key.startsWith(`${sessionId}|`)) this._handlers.delete(key);
  }

  on(method, fn, sessionId = '') {
    const key = `${sessionId}|${method}`;
    if (!this._handlers.has(key)) this._handlers.set(key, new Set());
    this._handlers.get(key).add(fn);
    return () => this._handlers.get(key).delete(fn);
  }

  /** Create a blank page target in a fresh browser context and attach to it. */
  async newPage() {
    const { browserContextId } = await this.send('Target.createBrowserContext', { disposeOnDetach: true });
    const { targetId } = await this.send('Target.createTarget', { url: 'about:blank', browserContextId });
    const { sessionId } = await this.send('Target.attachToTarget', { targetId, flatten: true });
    const page = new PageSession(this, sessionId, targetId, browserContextId);
    page._watchCrash();
    return page;
  }

  async close() {
    if (this._closed) return;
    try { this._ws.close(); } catch { /* already closed */ }
  }
}

export class PageSession {
  constructor(client, sessionId, targetId, browserContextId) {
    this.client = client;
    this.sessionId = sessionId;
    this.targetId = targetId;
    this.browserContextId = browserContextId;
    this.crashed = null;
    this._waiters = new Set();
  }

  _watchCrash() {
    const crash = () => {
      if (this.crashed) return;
      this.crashed = new Error('page crashed (the renderer process terminated)');
      this.client.failSession(this.sessionId, this.crashed);
      for (const w of [...this._waiters]) w(this.crashed);
    };
    this._offs = [
      this.client.on('Inspector.targetCrashed', crash, this.sessionId),
      this.client.on('Target.targetCrashed', (p) => { if (p.targetId === this.targetId) crash(); }),
    ];
  }

  send(method, params = {}, timeoutMs) {
    if (this.crashed) return Promise.reject(this.crashed);
    return this.client.send(method, params, this.sessionId, timeoutMs);
  }
  on(method, fn) { return this.client.on(method, fn, this.sessionId); }

  /** Resolves with the event params once the event fires (optionally filtered). */
  waitFor(method, { timeoutMs = 30000, filter } = {}) {
    return new Promise((resolve, reject) => {
      const done = (fn, v) => { clearTimeout(timer); off(); this._waiters.delete(fail); fn(v); };
      const fail = (e) => done(reject, e);
      const timer = setTimeout(() => fail(new Error(`timeout waiting for ${method}`)), timeoutMs);
      const off = this.on(method, (p) => { if (!filter || filter(p)) done(resolve, p); });
      this._waiters.add(fail);
      if (this.crashed) fail(this.crashed);
    });
  }

  /** Evaluate an expression in the page; returns the value (JSON-serialisable). */
  async evaluate(expression, { awaitPromise = true, timeoutMs = 60000 } = {}) {
    const r = await this.send('Runtime.evaluate', { expression, awaitPromise, returnByValue: true }, timeoutMs);
    if (r.exceptionDetails) {
      const d = r.exceptionDetails;
      throw new Error(`evaluate failed: ${(d.exception && (d.exception.description || d.exception.value)) || d.text}`);
    }
    return r.result.value;
  }

  /** Call a self-contained function (it must not close over anything). */
  call(fn, ...args) {
    return this.evaluate(`(${fn.toString()})(...${JSON.stringify(args)})`);
  }

  async close() {
    for (const off of this._offs || []) off();
    try { await this.client.send('Target.closeTarget', { targetId: this.targetId }, undefined, 5000); } catch { /* gone */ }
    try { await this.client.send('Target.disposeBrowserContext', { browserContextId: this.browserContextId }, undefined, 5000); } catch { /* gone */ }
    this.client.dropSession(this.sessionId);
  }
}

/** Decode the width and height of a PNG from its IHDR chunk. */
export function pngSize(buf) {
  if (buf.length < 24 || buf.readUInt32BE(0) !== 0x89504e47) throw new Error('not a PNG');
  return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
}
