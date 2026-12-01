#!/usr/bin/env node
// Page checker: drives the installed Chrome (headless, DevTools protocol over
// Node's built-in WebSocket) through every page x size x language and
// asserts the rules of PLAN.md section 9. No npm packages.
//
//   node tools/check-pages.mjs <base-url|local> [--sizes all|phone|tablet|desktop|WxH,...]
//        [--lang en|ro|all] [--theme light|dark|all] [--only <id,...>] [--screens <dir>] [--no-screens]
//        [--include-dev] [--root <dir>] [--pages a.html,b.html] [--no-resize] [--no-motion] [--no-langswitch]
//        [--quiet <ms>] [--playground-pages a.html,b.html] [--jobs N] [--report <file>]
//
// `local` starts tools/serve.mjs in-process on a free port and serves --root
// (default docs/). With --pages the page list is given explicitly (used by
// the tests); otherwise it comes from docs/assets/js/ui/chapters.js.

import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { CdpClient, launchChrome } from './lib/cdp.mjs';
import { blurAndTop, elementCenter, hasCheck, layoutNow, compareValues, loadTables, openAllDetails, probe, proseProbe, regionState, restoreDetails, staleScan, staleStrings, tabProbe, valueProbe } from './lib/page-probe.mjs';
import { DEFAULT_ROOT, startServer } from './serve.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(here, '..');
export const DEFAULT_SCREENS = join(REPO, 'screens');

const IPHONE_UA = 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1';
const IPAD_UA = 'Mozilla/5.0 (iPad; CPU OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1';

export const SIZES = [
  { w: 375, h: 812, group: 'phone', dpr: 3, touch: true, ua: IPHONE_UA },
  { w: 440, h: 956, group: 'phone', dpr: 3, touch: true, ua: IPHONE_UA },
  { w: 956, h: 440, group: 'phone', dpr: 3, touch: true, ua: IPHONE_UA },
  { w: 820, h: 1180, group: 'tablet', dpr: 2, touch: true, ua: IPAD_UA },
  { w: 1180, h: 820, group: 'tablet', dpr: 2, touch: true, ua: IPAD_UA },
  { w: 1280, h: 800, group: 'desktop', dpr: 2, touch: false },
  { w: 1440, h: 900, group: 'desktop', dpr: 2, touch: false },
  { w: 1920, h: 1080, group: 'desktop', dpr: 1, touch: false },
];

export const NOT_CHECKED = [
  'Nothing interactive under the safe-area insets: Chrome headless has no safe areas, so this cannot be checked here.',
  'Real iPhone Safari (toolbar, keyboard, ProMotion, Add to Home Screen) and WebKit/Firefox rendering; this is Chrome only.',
  'Text drawn inside <canvas> (heatmaps, plots) and text baked into images: its size cannot be read from the DOM.',
  'Text inside iframes and closed shadow roots (only the main document and open shadow roots are walked). Rotated text is measured with an area-based scale, which can be off by up to 1.4x at 45 degrees.',
  'Pseudo-element content that is an image or an icon-font glyph is measured like text (a glyph counts as a character); content set with counters is read as its computed string.',
  'Colour contrast, hover tooltips, keyboard shortcuts, wheel/drag/pinch gestures, and playground behaviour other than what a page reports through window.__check.run().',
  'Links set inline in running prose (display inline, in a p/li/td/dd/blockquote/figcaption/summary that has other text outside links) are exempt from 44 x 44; every other link counts as a touch control. Links are not required to show a focus ring or to be listed in the Tab walk.',
  'role=menuitem and role=option controls are measured for size but not required to be Tab stops (composite widgets use a roving tabindex).',
  'Widgets and controls inside [hidden] panels (inactive tabs) are skipped on purpose. Closed <details> are opened once per layout group (440x956, 820x1180, 1440x900) and measured then; other sizes see them closed.',
  'Clipping: only horizontal clipping by overflow hidden/clip containers is checked; deliberate truncation (text-overflow: ellipsis), SVG, canvas, images and form controls are exempt, and a 1-2 px box (visually hidden text) is ignored.',
  'Late events: errors, DOM changes and window.__check that appear later than the quiet period (--quiet, default 2 s; 500 ms on the sizes after the first) are not seen.',
  'How the menu sheet closes: the contract does not say, so closing is attempted with Escape but not asserted.',
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const DEFAULT_QUIET_MS = 2000; // fixed quiet period before reading errors and measuring (--quiet)
const DETAIL_SIZES = ['375x812', '440x956', '820x1180', '1440x900']; // these sizes open every <details> (375 is the narrowest phone)

function layoutForWidth(w) { return w < 700 ? 'phone' : w < 1100 ? 'tablet' : 'desktop'; }
const sizeLabel = (s) => `${s.w}x${s.h}`;

function sizeFromWxH(txt) {
  const m = /^(\d+)x(\d+)$/.exec(txt);
  if (!m) return null;
  const known = SIZES.find((s) => sizeLabel(s) === txt);
  if (known) return known;
  const w = Number(m[1]);
  const g = layoutForWidth(w);
  return { w, h: Number(m[2]), group: g, dpr: g === 'phone' ? 3 : g === 'tablet' ? 2 : 1, touch: g !== 'desktop', ua: g === 'phone' ? IPHONE_UA : g === 'tablet' ? IPAD_UA : undefined };
}

export function parseSizes(arg = 'all') {
  const out = [];
  for (const part of arg.split(',').map((s) => s.trim()).filter(Boolean)) {
    if (part === 'all') out.push(...SIZES);
    else if (['phone', 'tablet', 'desktop'].includes(part)) out.push(...SIZES.filter((s) => s.group === part));
    else {
      const s = sizeFromWxH(part);
      if (!s) throw new Error(`bad --sizes entry "${part}" (use all, phone, tablet, desktop or WxH)`);
      out.push(s);
    }
  }
  const uniq = [...new Map(out.map((s) => [sizeLabel(s), s])).values()];
  if (!uniq.length) throw new Error('no sizes selected');
  return uniq;
}

function parseThemes(arg = 'all') {
  if (arg === 'all') return ['light', 'dark'];
  if (!['light', 'dark'].includes(arg)) throw new Error(`bad --theme "${arg}" (light, dark or all)`);
  return [arg];
}

// With --theme all, dark runs at every size by default (about 27 s for the home page and the gallery);
// --dark-sizes key limits it to 440x956 and 1440x900 when the page list grows.
const KEY_SIZES = ['440x956', '1440x900'];
function darkSizesFor(themes, sizes, mode = 'all') {
  if (!themes.includes('dark')) return [];
  if (themes.length === 1 || mode === 'all') return sizes;
  const key = sizes.filter((x) => KEY_SIZES.includes(sizeLabel(x)));
  return key.length ? key : [sizes[0]];
}

function parseLangs(arg = 'all') {
  if (arg === 'all') return ['en', 'ro'];
  const l = arg.split(',').map((s) => s.trim()).filter(Boolean);
  for (const x of l) if (!['en', 'ro'].includes(x)) throw new Error(`bad --lang "${x}" (en, ro or all)`);
  return l;
}

/**
 * Page list from --pages, or from chapters.js (home only when that file does not exist).
 * Returns { pages, playgrounds } where playgrounds is the set of files that must define window.__check.
 */
async function resolvePages({ root, pagesArg, only, includeDev, playgroundFiles, log }) {
  let pages;
  const playgrounds = new Set(playgroundFiles || []);
  if (pagesArg && pagesArg.length) {
    pages = pagesArg.map((file) => ({ id: basename(file).replace(/\.[^.]+$/, ''), file }));
  } else {
    const chaptersFile = join(root, 'assets', 'js', 'ui', 'chapters.js');
    if (!existsSync(chaptersFile)) {
      log(`note: ${chaptersFile} does not exist yet; checking the home page only`);
      pages = [{ id: 'home', file: 'index.html' }];
    } else {
      const mod = await import(`${pathToFileURL(chaptersFile).href}?t=${Date.now()}`);
      const ready = (list) => (list || []).filter((p) => p.status === 'ready');
      const play = ready(mod.PLAYGROUNDS);
      for (const p of play) playgrounds.add(p.file);
      pages = [mod.HOME, ...ready(mod.CHAPTERS), ...play].filter(Boolean);
      if (includeDev) pages.push(...(mod.DEV_PAGES || []));
      pages = pages.map((p) => ({ id: p.id, file: p.file }));
    }
  }
  if (only && only.length) {
    const known = pages.map((p) => p.id);
    const unknown = only.filter((id) => !known.includes(id));
    if (unknown.length) {
      throw new Error(`--only: unknown page id${unknown.length > 1 ? 's' : ''} ${unknown.join(', ')} (known: ${known.join(', ')}; planned chapters are skipped and dev pages need --include-dev)`);
    }
    pages = pages.filter((p) => only.includes(p.id));
  }
  if (!pages.length) throw new Error('no pages to check');
  return { pages, playgrounds };
}

function pageUrl(base, file, lang) {
  const u = new URL(file, base);
  u.searchParams.set('lang', lang);
  return u.href;
}

// ---------------------------------------------------------------------------
// Browser plumbing

async function applySize(s, size) {
  await s.send('Emulation.setDeviceMetricsOverride', {
    width: size.w, height: size.h, deviceScaleFactor: size.dpr, mobile: !!size.touch,
  });
  await s.send('Emulation.setTouchEmulationEnabled', size.touch ? { enabled: true, maxTouchPoints: 5 } : { enabled: false });
  await s.send('Emulation.setEmitTouchEventsForMouse', { enabled: !!size.touch, configuration: size.touch ? 'mobile' : 'desktop' });
  if (size.ua) await s.send('Emulation.setUserAgentOverride', { userAgent: size.ua });
}

async function applyMedia(s, { theme = 'light', reduceMotion = false } = {}) {
  await s.send('Emulation.setEmulatedMedia', {
    features: [
      { name: 'prefers-color-scheme', value: theme },
      { name: 'prefers-reduced-motion', value: reduceMotion ? 'reduce' : 'no-preference' },
    ],
  });
}

// Everything the page, its workers and its frames report goes into one collector.
function makeCollector() {
  return { console: [], exceptions: [], failed: [], netLog: [], reqs: new Map(), inflight: new Set(), lastNet: Date.now() };
}

function listen(client, sid, c) {
  const on = (m, fn) => client.on(m, fn, sid);
  const key = (id) => id; // request ids are unique per browser; a request may start in one session and finish in another
  const argText = (a) => (a.value !== undefined ? String(a.value) : a.description || a.type);
  on('Runtime.consoleAPICalled', (p) => {
    if (p.type === 'error' || p.type === 'assert') c.console.push((p.args || []).map(argText).join(' ').slice(0, 300));
  });
  // Network errors also show up here with source "network"; they are matched against the Network events at the end.
  on('Log.entryAdded', ({ entry }) => {
    if (entry.level !== 'error') return;
    if (entry.source === 'network') c.netLog.push({ url: entry.url || '', text: entry.text });
    else c.console.push(`${entry.source}: ${entry.text}`.slice(0, 300));
  });
  on('Runtime.exceptionThrown', ({ exceptionDetails: d }) => {
    const desc = d.exception && d.exception.description ? d.exception.description.split('\n')[0] : d.text;
    c.exceptions.push(`${desc}${d.url ? ` (${d.url}:${d.lineNumber + 1})` : ''}`.slice(0, 300));
  });
  on('Network.requestWillBeSent', (p) => {
    c.reqs.set(key(p.requestId), p.request.url);
    c.inflight.add(key(p.requestId));
    c.lastNet = Date.now();
  });
  on('Network.responseReceived', (p) => {
    if (p.response.status >= 400 && !/^(data|blob):/.test(p.response.url)) c.failed.push(`HTTP ${p.response.status} ${p.response.url}`);
  });
  on('Network.loadingFinished', (p) => { c.inflight.delete(key(p.requestId)); c.lastNet = Date.now(); });
  on('Network.loadingFailed', (p) => {
    c.inflight.delete(key(p.requestId));
    c.lastNet = Date.now();
    if (p.canceled) return;
    c.failed.push(`${p.errorText} ${c.reqs.get(key(p.requestId)) || ''}`.trim());
  });
  on('Page.javascriptDialogOpening', () => { client.send('Page.handleJavaScriptDialog', { accept: true }, sid).catch(() => {}); });
}

// Workers (and frames in other processes) start paused; hook them up, then let them run.
async function autoAttach(client, sid, c) {
  const params = { autoAttach: true, waitForDebuggerOnStart: true, flatten: true };
  client.on('Target.attachedToTarget', async ({ sessionId }) => {
    try {
      listen(client, sessionId, c);
      await Promise.allSettled(['Network.enable', 'Runtime.enable', 'Log.enable'].map((m) => client.send(m, {}, sessionId)));
      await autoAttach(client, sessionId, c).catch(() => {}); // workers started by this worker, recursively
    } finally {
      client.send('Runtime.runIfWaitingForDebugger', {}, sessionId).catch(() => {});
    }
  }, sid);
  await client.send('Target.setAutoAttach', params, sid);
}

async function openPage(client, size, media) {
  const s = await client.newPage();
  const c = makeCollector();
  listen(client, s.sessionId, c);
  await s.send('Page.enable');
  await s.send('Runtime.enable');
  await s.send('Log.enable');
  await s.send('Network.enable');
  await autoAttach(client, s.sessionId, c);
  await s.send('Emulation.setFocusEmulationEnabled', { enabled: true });
  await applySize(s, size);
  await applyMedia(s, media);
  return { s, c };
}

async function waitUntil(fn, timeoutMs = 2000, intervalMs = 100) {
  const end = Date.now() + timeoutMs;
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() > end) return false;
    await sleep(intervalMs);
  }
}

async function navigate(s, url) {
  const loaded = s.waitFor('Page.loadEventFired', { timeoutMs: 30000 });
  loaded.catch(() => {});
  const nav = await s.send('Page.navigate', { url });
  if (nav.errorText) throw new Error(`navigation failed: ${nav.errorText}`);
  await loaded;
  await s.evaluate('document.fonts ? document.fonts.ready.then(() => true) : true', { timeoutMs: 15000 });
  await sleep(300);
  // The shell sets data-layout from a module script; give it a moment.
  await waitUntil(() => s.evaluate('!!document.documentElement.dataset.layout'), 1500, 100);
}

// Errors and DOM changes can arrive after load: wait a fixed quiet period, and until no request has been
// in flight for 500 ms, before anything is read or measured.
async function waitQuiet(c, quietMs) {
  if (!quietMs) return;
  const start = Date.now();
  for (;;) {
    const now = Date.now();
    const idle = c.inflight.size === 0 && now - c.lastNet >= 500;
    if (now - start >= quietMs && idle) return;
    if (now - start > quietMs + 8000) return; // never wait forever for a chatty page
    await sleep(100);
  }
}

async function screenshot(s, size, file) {
  const m = await s.send('Page.getLayoutMetrics');
  const cs = m.cssContentSize || m.contentSize;
  const height = Math.ceil(cs.height);
  const width = Math.ceil(Math.max(cs.width, size.w));
  // Chrome's texture limit is about 16384 device px: scale very tall pages down instead of cropping them.
  const scale = Math.min(1, 16000 / (height * size.dpr));
  const shot = await s.send('Page.captureScreenshot', {
    format: 'png', captureBeyondViewport: true, fromSurface: true,
    clip: { x: 0, y: 0, width, height, scale },
  }, 60000);
  writeFileSync(file, Buffer.from(shot.data, 'base64'));
  return scale < 1 ? Math.round(scale * 100) / 100 : 1;
}

async function pressKey(s, key, code, vk) {
  const k = { key, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk };
  await s.send('Input.dispatchKeyEvent', { type: 'rawKeyDown', ...k });
  await s.send('Input.dispatchKeyEvent', { type: 'keyUp', ...k });
}

async function tap(s, sel) {
  const p = await s.call(elementCenter, sel);
  if (!p) return false;
  await s.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: p.x, y: p.y }] });
  await s.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
  return true;
}

// ---------------------------------------------------------------------------
// Assertions

const list = (items, n = 4) => items.slice(0, n).join('; ') + (items.length > n ? `; ... (+${items.length - n} more)` : '');

// Record an assertion. With `merge`, a second measurement (taken with every <details> open) is folded into the
// assertion of the same name: it fails if either measurement failed.
function makeAdd(assertions) {
  return (name, ok, detail = '', tag = '') => {
    const prev = tag ? assertions.find((a) => a.name === name) : null;
    if (prev) {
      if (!ok && !prev.detail.includes(detail)) {
        prev.ok = false;
        prev.detail = [prev.detail, `${tag} ${detail}`].filter(Boolean).join(' | ');
        delete prev.info;
      } else if (!ok) { prev.ok = false; }
      return;
    }
    assertions.push({ name, ok: !!ok, detail: ok ? '' : `${tag ? `${tag} ` : ''}${detail}`, ...(ok && detail ? { info: detail } : {}) });
  };
}

function hscrollAssertion(add, m, size, tag) {
  const limit = Math.min(m.innerWidth, size.w);
  const over = m.scrollWidth > limit + 1;
  let detail = `scrollWidth ${m.scrollWidth} vs viewport ${limit}`;
  if (m.innerWidth !== size.w) detail += ` (the browser widened the layout viewport to ${m.innerWidth} because content overflows)`;
  add('no-hscroll', !over, detail, tag);
}

function textAssertions(add, m, tag) {
  add('min-font-size', m.smallText.length === 0,
    list(m.smallText.map((t) => `${t.el} ${t.size}px "${t.text}"`)) + ` (${m.textElements} text elements measured)`, tag);
  add('input-font-size', m.inputBad.length === 0, `inputs under 16 px (Safari zooms in on them): ${list(m.inputBad)}`, tag);
  add('clipped-overflow', m.clipped.length === 0, list(m.clipped), tag);
}

function touchAssertion(add, m, tag) {
  add('touch-targets', m.touchBad.length === 0, `${m.touchBad.length} of ${m.interactive.length} controls and links under 44x44: ${list(m.touchBad)}`, tag);
}

function layoutAssertions(add, m, size) {
  const expected = layoutForWidth(size.w);
  if (m.innerWidth === size.w) {
    add('layout', m.layout === expected, `data-layout is ${JSON.stringify(m.layout)}, expected "${expected}" for width ${m.innerWidth}`);
  } // else: the viewport was widened by overflowing content; no-hscroll reports the cause.
  hscrollAssertion(add, m, size);
  regionAssertions(add, m, size);
}

function regionAssertions(add, m, size, tag = '') {
  const expected = layoutForWidth(size.w);
  const r = m.regions;
  const problems = [];
  if (!r.content.exists) problems.push('#site-content missing');
  else if (!r.content.visible) problems.push('#site-content not visible');
  if (m.innerWidth !== size.w) {
    // viewport widened by overflow: region expectations would only echo the same defect
  } else if (expected === 'desktop') {
    if (!r.sidebar.visible) problems.push('#site-sidebar should be visible');
    if (r.menu.visible) problems.push('#menu-button should be hidden');
  } else {
    if (!r.menu.visible) problems.push('#menu-button should be visible');
    if (r.sidebar.visible) problems.push('#site-sidebar should not be visible until opened');
  }
  if (r.outline.exists) {
    const want = size.w >= 1400;
    if (r.outline.visible !== want) problems.push(`#page-outline should be ${want ? 'visible' : 'hidden'} at ${size.w}`);
  }
  add('regions', problems.length === 0, problems.join('; '), tag);
  add('no-overlap', m.overlaps.length === 0, list(m.overlaps), tag);
}

function pageAssertions(add, m, lang) {
  add('language', m.dataLang === lang && m.htmlLang === lang,
    `html[data-lang] is ${JSON.stringify(m.dataLang)} and html[lang] is ${JSON.stringify(m.htmlLang)}, expected "${lang}" for ?lang=${lang}`);
  add('tex-rendered', m.texFallback === 0, `${m.texFallback} .tex-fallback element(s): a TeX formula failed to render`);
}

function collectorAssertions(add, c, declaredIcon) {
  add('console-errors', c.console.length === 0, list(c.console));
  add('exceptions', c.exceptions.length === 0, list(c.exceptions));
  // Chrome asks for /favicon.ico by itself when a page declares no icon; that is not the page's request.
  const failed = c.failed.filter((f) => declaredIcon || !/^HTTP 404 \S*\/favicon\.ico$/.test(f));
  // Resource errors the Network events did not report (for example a worker script that never started).
  for (const n of c.netLog) {
    if (n.url && c.failed.some((f) => f.includes(n.url))) continue;
    if (!declaredIcon && /\/favicon\.ico$/.test(n.url)) continue;
    failed.push(`${n.text}${n.url && !n.text.includes(n.url) ? ` ${n.url}` : ''}`.slice(0, 300));
  }
  add('failed-requests', failed.length === 0, list([...new Set(failed)]));
}

// Walk the page with Tab and report which controls were reached and which showed a focus ring.
async function keyboardWalk(s, m) {
  const info = m.interactive;
  const expected = info.map((x, i) => ({ ...x, i })).filter((x) => x.tabbable && !x.plainLink);
  await s.call(blurAndTop);
  const reached = new Set();
  const visited = new Set();
  const noRing = [];
  const max = 1500; // plain links, summaries and scrollers are Tab stops too; wrap-around ends the walk
  let lostFocus = false;
  for (let n = 0; n < max; n++) {
    await pressKey(s, 'Tab', 'Tab', 9);
    const r = await s.call(tabProbe);
    if (r.i === -2) {
      // Focus left the document, or a live widget replaced the focused element (Chrome then continues from
      // where it was). Two such stops in a row end the walk.
      if (lostFocus) break;
      lostFocus = true;
      continue;
    }
    lostFocus = false;
    if (visited.has(r.i)) break; // wrapped around
    visited.add(r.i);
    if (!r.extra) {
      reached.add(r.i);
      if (!info[r.i].plainLink && r.style === r.base) noRing.push(`${info[r.i].desc}`);
    }
  }
  const groupReached = new Set([...reached].map((i) => info[i].group).filter(Boolean));
  // A control that a live widget removed from the page during the walk cannot be judged.
  const detached = await s.evaluate('window.__chkEls.map((e) => !e.isConnected)');
  const unreached = expected.filter((x) => !reached.has(x.i) && !(x.group && groupReached.has(x.group)) && !detached[x.i]);
  return {
    reach: [unreached.length === 0,
      `${expected.filter((x) => reached.has(x.i)).length} of ${expected.length} controls reached by Tab` + (unreached.length ? `; not reached: ${list(unreached.map((x) => x.desc))}` : '')],
    ring: [noRing.length === 0,
      noRing.length ? `no visible outline/box-shadow change on focus: ${list(noRing)}` : `${reached.size} focused controls show a ring`],
  };
}

function keyboardAssertions(add, w, tag) {
  add('keyboard-reach', w.reach[0], w.reach[1], tag);
  add('focus-ring', w.ring[0], w.ring[1], tag);
}

async function menuCheck(s, add) {
  const tapped = await tap(s, '#menu-button');
  if (!tapped) { add('menu-opens', false, '#menu-button not found'); return; }
  const opened = await waitUntil(async () => (await s.call(regionState, '#site-sidebar')).visible, 1500, 100);
  add('menu-opens', !!opened, opened ? '' : 'tapping #menu-button did not make #site-sidebar visible within 1.5 s');
  if (opened) {
    // The closed sidebar is not rendered on phones, so measure its controls and text while it is open.
    await sleep(300);
    const m = await s.call(probe, { scope: '#site-sidebar' });
    add('menu-open-touch-targets', m.touchBad.length === 0, `${m.touchBad.length} of ${m.interactive.length} sidebar controls under 44x44: ${list(m.touchBad)}`);
    add('menu-open-font-size', m.smallText.length === 0, list(m.smallText.map((t) => `${t.el} ${t.size}px "${t.text}"`)));
  }
  await pressKey(s, 'Escape', 'Escape', 27).catch(() => {});
}

async function pageCheck(s, add) {
  let r;
  try { r = await s.evaluate('window.__check.run()', { timeoutMs: 180000 }); } catch (e) {
    add('page-check', false, `window.__check.run() threw: ${e.message}`);
    return null;
  }
  const ok = !!(r && r.ok === true);
  const d = r && r.details !== undefined ? (typeof r.details === 'string' ? r.details : JSON.stringify(r.details)) : '';
  add('page-check', ok, d.slice(0, 500));
  return r;
}

// ---------------------------------------------------------------------------
// One row: page x size x lang x theme

const errText = (e) => (e.stack ? e.stack.split('\n').slice(0, 3).join(' | ') : String(e));

async function checkRow(client, ctx, page, size, lang, theme) {
  const t0 = Date.now();
  const assertions = [];
  const add = makeAdd(assertions);
  const row = { page: page.id, file: page.file, lang, theme, size: sizeLabel(size), group: size.group, assertions };
  const { s, c } = await openPage(client, size, { theme });
  try {
    const url = pageUrl(ctx.base, page.file, lang);
    row.url = url;
    try {
      await navigate(s, url);
    } catch (e) {
      if (s.crashed) add('page-crashed', false, s.crashed.message);
      else add('load', false, e.message);
      return finish(row, assertions, t0);
    }
    if (ctx.crashAfterLoad) s.send('Page.crash').catch(() => {}); // test hook
    const claim = ctx.pageCheckRow(page.id, size, lang, theme);
    const isPlayground = ctx.playgrounds.has(page.file);
    await waitQuiet(c, ctx.quietFor(size, theme, claim));
    // A playground must define window.__check; give it time to appear.
    if (claim && isPlayground) await waitUntil(() => s.call(hasCheck), ctx.playgroundWaitMs, 250);
    const m = await s.call(probe, { w: size.w });
    pageAssertions(add, m, lang);
    layoutAssertions(add, m, size);
    textAssertions(add, m);
    add('widgets', m.widgets.bad.length === 0, `${m.widgets.bad.length} of ${m.widgets.total} widgets not mounted: ${list(m.widgets.bad)}`);
    if (size.touch) touchAssertion(add, m);
    if (ctx.screensDir) {
      const file = join(ctx.screensDir, `${page.id}_${lang}_${theme}_${size.w}x${size.h}.png`);
      try {
        row.screenshot = file;
        row.screenshotScale = await screenshot(s, size, file);
      } catch (e) { if (!s.crashed) add('screenshot', false, e.message); }
    }
    // Open every <details> (at the sizes in DETAIL_SIZES), measure what was hidden, then put them back so the
    // keyboard walk, the menu and window.__check run on the page in its default state.
    let openWalk = null;
    if (ctx.detailsRow(size)) {
      const opened = await s.call(openAllDetails);
      if (opened > 0) {
        await sleep(300);
        const m2 = await s.call(probe, { w: size.w });
        const tag = '[details open]';
        hscrollAssertion(add, m2, size, tag);
        regionAssertions(add, m2, size, tag);
        textAssertions(add, m2, tag);
        if (size.touch) touchAssertion(add, m2, tag);
        if (size.group === 'desktop') openWalk = await keyboardWalk(s, m2);
        row.detailsOpened = opened;
        await s.call(restoreDetails);
        await sleep(100);
      }
    }
    if (size.group === 'desktop') {
      const fresh = openWalk ? await s.call(probe, { w: size.w }) : m; // the walk needs a registry of the default state
      keyboardAssertions(add, await keyboardWalk(s, fresh));
      if (openWalk) keyboardAssertions(add, openWalk, '[details open]');
    } else if (layoutForWidth(size.w) !== 'desktop') await menuCheck(s, add);
    else add('menu-opens', true, 'skipped: width is in the desktop layout');
    if (claim) {
      if (m.hasCheck) row.pageCheck = await pageCheck(s, add);
      else if (isPlayground) add('page-check', false, `playground page defines no window.__check.run() (waited ${ctx.playgroundWaitMs / 1000} s)`);
    }
    collectorAssertions(add, c, m.declaredIcon);
    row.measure = { innerWidth: m.innerWidth, layout: m.layout, controls: m.interactive.length };
  } catch (e) {
    if (s.crashed) add('page-crashed', false, s.crashed.message);
    else add('runner', false, errText(e));
  } finally {
    await s.close();
  }
  return finish(row, assertions, t0);
}

function finish(row, assertions, t0) {
  row.ok = assertions.every((a) => a.ok);
  row.ms = Date.now() - t0;
  return row;
}

// Once per page: 1440x900 desktop shrinks to 440x956 and back without a reload.
async function checkResize(client, ctx, page) {
  const t0 = Date.now();
  const assertions = [];
  const add = makeAdd(assertions);
  const desktop = SIZES.find((x) => sizeLabel(x) === '1440x900');
  const phone = SIZES.find((x) => sizeLabel(x) === '440x956');
  const row = { page: page.id, file: page.file, lang: ctx.langs[0], theme: 'light', size: 'resize 1440x900>440x956>1440x900', group: 'resize', assertions };
  const { s, c } = await openPage(client, desktop, { theme: 'light' });
  try {
    await navigate(s, pageUrl(ctx.base, page.file, ctx.langs[0]));
    await waitQuiet(c, ctx.shortQuiet);
    const l0 = await s.call(layoutNow);
    add('resize-start', l0.layout === 'desktop', `data-layout is ${JSON.stringify(l0.layout)} at 1440 wide`);
    await applySize(s, phone);
    const small = await waitUntil(async () => { const l = await s.call(layoutNow); return l.layout === 'phone' ? l : false; }, 2500, 100);
    add('resize-to-phone', !!small, `data-layout is ${JSON.stringify((small || await s.call(layoutNow)).layout)} after shrinking to 440 wide`);
    // Widgets redraw for the new width in the next animation frame (ui/util.js onResize): judge the page once it has
    // settled, allowing up to 1.5 s, not in the frame where the layout switched.
    const fits = (l) => l.scrollWidth <= Math.min(l.innerWidth, phone.w) + 1;
    // two fitting reads 300 ms apart, so a widget that redraws wider in a later frame is still caught
    const settled = await waitUntil(async () => {
      const l = await s.call(layoutNow);
      if (!fits(l)) return false;
      await sleep(300);
      const l2 = await s.call(layoutNow);
      return fits(l2) ? l2 : false;
    }, 1800, 100);
    const ls = settled || await s.call(layoutNow);
    add('resize-hscroll', fits(ls), `scrollWidth ${ls.scrollWidth} vs ${Math.min(ls.innerWidth, phone.w)}${settled ? '' : ' (still after 1.5 s)'}`);
    await applySize(s, desktop);
    const back = await waitUntil(async () => { const l = await s.call(layoutNow); return l.layout === 'desktop' ? l : false; }, 2500, 100);
    const lb = back || await s.call(layoutNow);
    add('resize-to-desktop', !!back, `data-layout is ${JSON.stringify(lb.layout)} after growing back to 1440 wide`);
    await sleep(200);
    collectorAssertions(add, c, await s.evaluate("!!document.querySelector('link[rel~=icon]')"));
  } catch (e) {
    if (s.crashed) add('page-crashed', false, s.crashed.message);
    else add('runner', false, errText(e));
  } finally {
    await s.close();
  }
  return finish(row, assertions, t0);
}

// Once per page: 1440x900 light with prefers-reduced-motion: reduce.
async function checkReducedMotion(client, ctx, page) {
  const t0 = Date.now();
  const assertions = [];
  const add = makeAdd(assertions);
  const desktop = SIZES.find((x) => sizeLabel(x) === '1440x900');
  const row = { page: page.id, file: page.file, lang: ctx.langs[0], theme: 'light', size: 'reduced-motion 1440x900', group: 'motion', assertions };
  const { s, c } = await openPage(client, desktop, { theme: 'light', reduceMotion: true });
  try {
    await navigate(s, pageUrl(ctx.base, page.file, ctx.langs[0]));
    const on = await s.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches");
    add('reduced-motion-applied', on, 'prefers-reduced-motion: reduce is not in effect');
    await waitQuiet(c, ctx.shortQuiet);
    collectorAssertions(add, c, await s.evaluate("!!document.querySelector('link[rel~=icon]')"));
  } catch (e) {
    if (s.crashed) add('page-crashed', false, s.crashed.message);
    else add('runner', false, errText(e));
  } finally {
    await s.close();
  }
  return finish(row, assertions, t0);
}

// Once per page: 1440x900 light, ?lang=en, then a live switch to Romanian and back by clicking the sidebar's
// language control (no reload). After each switch: html[lang] and html[data-lang], no new errors, the prose
// blocks of every data-i18n key that has a Romanian block, no visible leftover of the other language's JS
// strings (tables in assets/js/i18n/), and no horizontal overflow.
async function mouseClick(s, sel) {
  const p = await s.call(elementCenter, sel);
  if (!p) return false;
  await s.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: p.x, y: p.y });
  await s.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: p.x, y: p.y, button: 'left', buttons: 1, clickCount: 1 });
  await s.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: p.x, y: p.y, button: 'left', buttons: 0, clickCount: 1 });
  return true;
}

function errorsSince(c, mark, declaredIcon) {
  const out = [
    ...c.console.slice(mark.console).map((x) => `console: ${x}`),
    ...c.exceptions.slice(mark.exceptions).map((x) => `exception: ${x}`),
    ...c.failed.slice(mark.failed).filter((f) => declaredIcon || !/^HTTP 404 \S*\/favicon\.ico$/.test(f)).map((x) => `request: ${x}`),
    ...c.netLog.slice(mark.netLog).filter((n) => !c.failed.some((f) => n.url && f.includes(n.url))).map((n) => `request: ${n.text} ${n.url}`),
  ];
  return [...new Set(out)];
}

const i18nFilesRequested = (c) => new Set([...c.reqs.values()].map((u) => (/\/assets\/js\/i18n\/([^/?#]+\.js)(?:[?#]|$)/.exec(u) || [])[1]).filter(Boolean));

// `loaded` is the set of table files the page itself fetched: strings of tables it never loaded can neither
// show up on the page nor excuse a string that does.
async function switchLang(s, c, ctx, add, desktop, from, to, tables, loaded, st) {
  const mark = { console: c.console.length, exceptions: c.exceptions.length, failed: c.failed.length, netLog: c.netLog.length };
  if (!(await mouseClick(s, `.sb-lang [data-option="${to}"]`))) {
    add(`lang-${to}-control`, false, `no language control .sb-lang [data-option="${to}"] on the page, so the language could not be switched`);
    return false;
  }
  await sleep(300); // a minimal wait even with --quiet 0
  const switched = await waitUntil(() => s.evaluate(`document.documentElement.dataset.lang === ${JSON.stringify(to)}`), 2500, 100);
  const quiet = ctx.quietMs === 0 ? 0 : Math.min(ctx.quietMs, 1000);
  await waitQuiet(c, quiet);
  const m = await s.call(probe, { w: desktop.w });
  const now = await s.evaluate('({ d: document.documentElement.dataset.lang, l: document.documentElement.getAttribute("lang"), icon: !!document.querySelector("link[rel~=icon]") })');
  add(`lang-${to}-language`, switched && now.d === to && now.l === to,
    `after clicking ${to.toUpperCase()}: html[data-lang] is ${JSON.stringify(now.d)} and html[lang] is ${JSON.stringify(now.l)}, expected "${to}"`);
  const pr = await s.call(proseProbe, to);
  add(`lang-${to}-prose`, pr.bad.length === 0, pr.bad.length ? `data-i18n blocks not in ${to} after the switch: ${list(pr.bad)}` : `${pr.keys} data-i18n keys with a Romanian block`);
  const own = Object.fromEntries(Object.entries(tables).filter(([f]) => loaded.has(f)));
  const strings = staleStrings(own, from, to);
  const sc = strings.length ? await s.call(staleScan, strings) : { total: 0, hits: [] };
  add(`lang-${to}-stale-strings`, sc.total === 0,
    sc.total ? `${sc.total} visible ${from} string(s) after the switch to ${to}: ${list(sc.hits.map((h) => `${h.kind} ${JSON.stringify(h.text)} at ${h.path}`), 3)}` : `${strings.length} ${from} strings looked for in ${Object.keys(own).length} loaded tables`);
  add(`lang-${to}-widgets`, m.widgets.bad.length === 0, `${m.widgets.bad.length} of ${m.widgets.total} widgets not mounted after the switch to ${to}: ${list(m.widgets.bad)}`);
  const limit = Math.min(m.innerWidth, desktop.w);
  add(`lang-${to}-hscroll`, m.scrollWidth <= limit + 1, `scrollWidth ${m.scrollWidth} vs viewport ${limit} in ${to}`);
  st.values[to] = await readLangValues(s, `after switching to ${to}`);
  // Errors that arrive after the reads above still belong to this switch.
  await sleep(200);
  await waitQuiet(c, quiet);
  const errs = errorsSince(c, mark, now.icon);
  add(`lang-${to}-errors`, errs.length === 0 && !s.crashed, `new errors since the switch to ${to}: ${list(errs)}${s.crashed ? ` ${s.crashed.message}` : ''}`);
  return true;
}

// Computed prose values (span[data-value]) can hold language-dependent words or placeholders the string scan
// cannot see: compare them with those of a fresh ?lang=ro load, skipping keys that differ between two fresh loads.
// Computed values can be filled late, after a page's own work (a measurement, a worker run). Read them until two
// reads 600 ms apart agree and none is still a placeholder ("", "…", "—"), for up to 30 s; then use the last read.
const PENDING_VALUE = /^(|…|\.\.\.|—)$/; // "—" is fillValues' missing value; "–" is a real formatted value (formatNumber of NaN)
async function readLangValues(s, stage) {
  // A page may explicitly start deferred computations and wait for their DOM updates.
  const prepared = await s.evaluate(`(async () => {
    if (typeof window.__check?.prepareValues !== 'function') return false;
    await window.__check.prepareValues();
    return true;
  })()`, { timeoutMs: 180000 });
  if (!prepared) return settledValues(s);
  const values = await s.call(valueProbe);
  const missing = Object.keys(values).filter((key) => PENDING_VALUE.test(values[key]));
  if (missing.length) throw new Error(`computed values still missing ${stage}: ${list(missing)}`);
  return values;
}

async function settledValues(s, timeoutMs = 30000) {
  const end = Date.now() + timeoutMs;
  let prev = await s.call(valueProbe);
  for (;;) {
    await sleep(600);
    const cur = await s.call(valueProbe);
    const same = JSON.stringify(cur) === JSON.stringify(prev);
    if ((same && !Object.values(cur).some((v) => PENDING_VALUE.test(v))) || Date.now() > end) return cur;
    prev = cur;
  }
}

async function valuesAssertion(client, ctx, page, desktop, add, st) {
  const fresh = [];
  const { s, c } = await openPage(client, desktop, { theme: 'light' });
  try {
    for (let i = 0; i < 2; i++) {
      await navigate(s, pageUrl(ctx.base, page.file, 'ro'));
      await waitQuiet(c, ctx.quietFor(desktop, 'light', true));
      if (ctx.playgrounds.has(page.file)) await waitUntil(() => s.call(hasCheck), ctx.playgroundWaitMs, 250);
      await s.call(openAllDetails);
      await sleep(300);
      fresh.push(await readLangValues(s, `on fresh ro load ${i + 1}`));
    }
  } finally { await s.close(); }
  const skip = new Set([...new Set([...Object.keys(fresh[0]), ...Object.keys(fresh[1])])].filter((k) => fresh[0][k] !== fresh[1][k]));
  const ro = compareValues(st.values.ro, fresh[0], skip);
  const en = compareValues(st.values.en, st.values.en0, skip);
  const bad = [...ro.bad.map((b) => `ro: ${b}`), ...en.bad.map((b) => `en: ${b}`)];
  add('lang-values', bad.length === 0, bad.length ? `${bad.length} computed value(s) differ from a fresh load: ${list(bad, 3)}` : `${ro.compared} data-value keys compared with a fresh ?lang=ro load, ${en.compared} with the first en load, ${ro.skipped} skipped as unstable between two fresh loads`);
}

async function checkLangSwitch(client, ctx, page) {
  const t0 = Date.now();
  const assertions = [];
  const add = makeAdd(assertions);
  const desktop = SIZES.find((x) => sizeLabel(x) === '1440x900');
  const row = { page: page.id, file: page.file, lang: 'en', theme: 'light', size: 'lang-switch 1440x900', group: 'langswitch', assertions };
  const { s, c } = await openPage(client, desktop, { theme: 'light' });
  try {
    await navigate(s, pageUrl(ctx.base, page.file, 'en'));
    await waitQuiet(c, ctx.quietFor(desktop, 'light', true));
    if (ctx.playgrounds.has(page.file)) await waitUntil(() => s.call(hasCheck), ctx.playgroundWaitMs, 250);
    // Widgets inside closed <details> must be seen too: they stay open for the whole row.
    if (await s.call(openAllDetails)) await sleep(300);
    const before = i18nFilesRequested(c);
    const { tables, errors } = ctx.i18nFiles.length ? await s.call(loadTables, ctx.i18nFiles) : { tables: {}, errors: [] };
    const mine = new Set([...i18nFilesRequested(c)].filter((f) => !before.has(f)));
    const loaded = () => new Set([...i18nFilesRequested(c)].filter((f) => !mine.has(f)));
    add('lang-tables', errors.length === 0, errors.length ? `i18n tables that did not import: ${list(errors)}` : `${ctx.i18nFiles.length} tables imported, ${before.size} of them loaded by the page`);
    const st = { values: { en0: await readLangValues(s, 'on the initial en load') } };
    if (await switchLang(s, c, ctx, add, desktop, 'en', 'ro', tables, loaded(), st)
      && await switchLang(s, c, ctx, add, desktop, 'ro', 'en', tables, loaded(), st)) {
      await valuesAssertion(client, ctx, page, desktop, add, st);
    }
  } catch (e) {
    if (s.crashed) add('page-crashed', false, s.crashed.message);
    else add('runner', false, errText(e));
  } finally {
    await s.close();
  }
  return finish(row, assertions, t0);
}

// ---------------------------------------------------------------------------
// Orchestration

async function runPool(tasks, concurrency) {
  let next = 0;
  const workers = Array.from({ length: Math.min(concurrency, tasks.length) }, async () => {
    while (next < tasks.length) await tasks[next++]();
  });
  await Promise.all(workers);
}

/**
 * Run the checks. Returns { ok, rows, totals, report }.
 * opts: { base, root, pages: string[], only: string[], includeDev, sizes, lang,
 *         screens, noScreens, noResize, jobs, report, log }
 */
export async function runChecks(opts) {
  const log = opts.log || ((m) => console.log(m));
  const root = resolve(opts.root || DEFAULT_ROOT);
  const sizes = parseSizes(opts.sizes || 'all');
  const langs = parseLangs(opts.lang || 'all');
  const themes = parseThemes(opts.theme || 'all');
  const darkSizes = darkSizesFor(themes, sizes, opts.darkSizes);
  // Cells to run: every size in the first theme, and the dark theme at darkSizes.
  const cells = [];
  for (const theme of themes) for (const size of sizes) if (theme === 'light' || darkSizes.includes(size)) cells.push({ size, theme });
  const { pages, playgrounds } = await resolvePages({ root, pagesArg: opts.pages, only: opts.only, includeDev: opts.includeDev, playgroundFiles: opts.playgroundPages, log });
  const quietMs = typeof opts.quiet === 'number' ? opts.quiet : (opts.quietMs ?? DEFAULT_QUIET_MS);
  if (!Number.isInteger(quietMs) || quietMs < 0) throw new Error(`quiet must be a non-negative integer (milliseconds), got ${quietMs}`);
  const screensDir = opts.noScreens ? null : resolve(opts.screens || DEFAULT_SCREENS);
  const reportDir = resolve(opts.screens || DEFAULT_SCREENS);
  mkdirSync(reportDir, { recursive: true });
  if (screensDir) mkdirSync(screensDir, { recursive: true });

  let server = null;
  let chrome = null;
  let client = null;
  try {
    let base = opts.base;
    if (base === 'local') {
      server = await startServer({ root, port: 0 });
      base = server.url;
    }
    if (!/^https?:\/\//.test(base)) throw new Error(`base URL must be http(s) or "local", got "${base}"`);
    if (!base.endsWith('/')) base += '/';

    chrome = await launchChrome();
    client = await CdpClient.connect(chrome.wsUrl);
    const version = (await client.send('Browser.getVersion')).product;

    // The page's own __check.run() runs once, in the first row for that page.
    const claimSize = sizes.find((x) => sizeLabel(x) === '1440x900') || sizes[0];
    // The full quiet wait runs on the first size of each group (phone, tablet, desktop) for every page x lang x theme,
    // and on the row that runs __check; other sizes wait a shorter time. <details> are opened once per layout group.
    const firstSize = {};
    for (const { size, theme } of cells) if (!firstSize[`${theme}|${size.group}`]) firstSize[`${theme}|${size.group}`] = sizeLabel(size);
    const shortQuiet = Math.min(quietMs, 500);
    const detailLabels = sizes.map(sizeLabel).filter((l) => DETAIL_SIZES.includes(l));
    if (!detailLabels.length) detailLabels.push(sizeLabel(sizes[0]));
    const ctx = {
      base, langs, screensDir, playgrounds, shortQuiet, quietMs,
      i18nFiles: (() => { try { return readdirSync(join(root, 'assets', 'js', 'i18n')).filter((f) => f.endsWith('.js')).sort(); } catch { return []; } })(),
      playgroundWaitMs: opts.playgroundWaitMs ?? 20000,
      crashAfterLoad: !!opts._crashAfterLoad,
      pageCheckRow: (id, size, lang, theme) => sizeLabel(size) === sizeLabel(claimSize) && lang === langs[0] && theme === themes[0],
      quietFor: (size, theme, claim) => (quietMs === 0 ? 0 : claim || sizeLabel(size) === firstSize[`${theme}|${size.group}`] ? quietMs : shortQuiet),
      detailsRow: (size) => detailLabels.includes(sizeLabel(size)),
    };

    const rows = [];
    const total = pages.length * cells.length * langs.length + (opts.noResize ? 0 : pages.length) + (opts.noMotion ? 0 : pages.length) + (opts.noLangswitch ? 0 : pages.length);
    const progress = process.stderr.isTTY && opts.quiet !== true && !opts.noProgress;
    const record = (row) => {
      rows.push(row);
      if (progress) process.stderr.write(`\r[${rows.length}/${total}] ${row.page} ${row.lang} ${row.theme} ${row.size}      `);
    };

    const tasks = [];
    for (const { size, theme } of cells) {
      for (const page of pages) for (const lang of langs) tasks.push(async () => record(await checkRow(client, ctx, page, size, lang, theme)));
    }
    if (!opts.noResize) for (const page of pages) tasks.push(async () => record(await checkResize(client, ctx, page)));
    if (!opts.noMotion) for (const page of pages) tasks.push(async () => record(await checkReducedMotion(client, ctx, page)));
    if (!opts.noLangswitch) for (const page of pages) tasks.push(async () => record(await checkLangSwitch(client, ctx, page)));
    const started = Date.now();
    await runPool(tasks, Math.max(1, Number(opts.jobs) || 4));
    if (progress) process.stderr.write('\r' + ' '.repeat(60) + '\r');

    const orderSize = (r) => (r.group === 'resize' ? 99 : r.group === 'motion' ? 100 : r.group === 'langswitch' ? 101 : sizes.findIndex((x) => sizeLabel(x) === r.size));
    rows.sort((a, b) =>
      pages.findIndex((p) => p.id === a.page) - pages.findIndex((p) => p.id === b.page) ||
      langs.indexOf(a.lang) - langs.indexOf(b.lang) || themes.indexOf(a.theme) - themes.indexOf(b.theme) || orderSize(a) - orderSize(b));

    const failedRows = rows.filter((r) => !r.ok);
    const totals = {
      pages: pages.length, rows: rows.length, passed: rows.length - failedRows.length, failed: failedRows.length,
      assertions: rows.reduce((n, r) => n + r.assertions.length, 0),
      assertionFailures: rows.reduce((n, r) => n + r.assertions.filter((a) => !a.ok).length, 0),
      seconds: Math.round((Date.now() - started) / 100) / 10,
    };
    const ok = rows.length > 0 && failedRows.length === 0;
    const report = { generated: new Date().toISOString(), browser: version, base, sizes: sizes.map(sizeLabel), langs, themes, darkSizes: darkSizes.map(sizeLabel), pages, totals, ok, rows, notChecked: NOT_CHECKED };
    const reportFile = resolve(opts.report || join(reportDir, 'report.json'));
    writeFileSync(reportFile, JSON.stringify(report, null, 2));

    for (const r of rows) {
      const label = `${r.page.padEnd(14)} ${r.lang}  ${r.theme.padEnd(5)} ${r.size.padEnd(34)}`;
      log(`${r.ok ? 'PASS' : 'FAIL'}  ${label} ${(r.ms / 1000).toFixed(1)}s${r.screenshotScale && r.screenshotScale < 1 ? `  (screenshot scaled to ${r.screenshotScale}x: page is very tall)` : ''}`);
      for (const a of r.assertions.filter((x) => !x.ok)) log(`        - ${a.name}: ${a.detail}`);
    }
    log('');
    log(`${totals.passed}/${totals.rows} rows passed, ${totals.assertionFailures} failed assertions of ${totals.assertions} (${totals.pages} pages, ${version}, ${totals.seconds}s)`);
    log(`Report: ${reportFile}${screensDir ? `\nScreenshots: ${screensDir}` : ''}`);
    log('Not checked: safe-area insets (no safe areas in headless Chrome), canvas text, contrast, WebKit/Firefox. See "notChecked" in the report.');
    return { ok, rows, totals, report, reportFile };
  } finally {
    if (client) await client.close();
    if (chrome) await chrome.close();
    if (server) await server.close();
  }
}

// ---------------------------------------------------------------------------
// CLI

const USAGE = `Usage: node tools/check-pages.mjs <base-url|local> [options]
  --sizes all|phone|tablet|desktop|WxH[,...]   default all
  --lang en|ro|all                             default all
  --theme light|dark|all                       default all: light and dark at every size
  --dark-sizes all|key                         key: with --theme all, dark only at 440x956 and 1440x900 (default all)
  --only <id[,id]>                             check only these page ids
  --screens <dir>                              screenshots and report.json (default ${DEFAULT_SCREENS})
  --no-screens                                 skip PNGs (report.json is still written)
  --include-dev                                also check DEV_PAGES
  --root <dir>                                 site root for "local" and chapters.js (default docs/)
  --pages a.html,b.html                        explicit page list instead of chapters.js
  --no-resize                                  skip the resize check
  --no-motion                                  skip the reduced-motion row
  --no-langswitch                              skip the live language-switch row
  --quiet <ms>                                 quiet period after load before reading errors and measuring (default 2000; 0 = none)
  --playground-pages a.html,b.html             with --pages: files that must define window.__check
  --jobs N                                     parallel browser pages (default 4)
  --report <file>                              JSON report path (default <screens>/report.json)
"local" serves --root with tools/serve.mjs on a free port.`;

function parseCli(argv) {
  const o = {};
  const pos = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const val = () => { if (i + 1 >= argv.length) throw new Error(`${a} needs a value`); return argv[++i]; };
    switch (a) {
      case '--sizes': o.sizes = val(); break;
      case '--lang': o.lang = val(); break;
      case '--theme': o.theme = val(); break;
      case '--dark-sizes': o.darkSizes = val(); break;
      case '--no-motion': o.noMotion = true; break;
      case '--no-langswitch': o.noLangswitch = true; break;
      case '--quiet': {
        const v = val();
        if (!/^\d+$/.test(v)) throw new Error(`--quiet needs a non-negative integer (milliseconds), got "${v}"`);
        o.quietMs = Number(v);
        break;
      }
      case '--playground-pages': o.playgroundPages = val().split(',').filter(Boolean); break;
      case '--only': o.only = val().split(',').filter(Boolean); break;
      case '--screens': o.screens = val(); break;
      case '--no-screens': o.noScreens = true; break;
      case '--include-dev': o.includeDev = true; break;
      case '--root': o.root = val(); break;
      case '--pages': o.pages = val().split(',').filter(Boolean); break;
      case '--no-resize': o.noResize = true; break;
      case '--jobs': o.jobs = Number(val()); break;
      case '--report': o.report = val(); break;
      case '-h': case '--help': o.help = true; break;
      default:
        if (a.startsWith('--')) throw new Error(`unknown option ${a}`);
        pos.push(a);
    }
  }
  if (pos.length > 1) throw new Error('only one base URL is allowed');
  o.base = pos[0];
  return o;
}

async function main() {
  let o;
  try { o = parseCli(process.argv.slice(2)); } catch (e) {
    console.error(`${e.message}\n${USAGE}`);
    process.exit(2);
  }
  if (o.help) { console.log(USAGE); return; }
  if (!o.base) { console.error(`Missing base URL.\n${USAGE}`); process.exit(2); }
  let res;
  try { res = await runChecks(o); } catch (e) {
    console.error(`check-pages: ${e.message}`);
    process.exit(2);
  }
  process.exit(res.ok ? 0 : 1);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
