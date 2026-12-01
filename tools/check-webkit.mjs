#!/usr/bin/env node
// WebKit page checks: the same in-page probe as check-pages.mjs, run in Playwright's WebKit build
// (the engine behind Safari) at the desktop size 1440x900 and the iPhone 17 Pro Max size 440x956
// (mobile emulation: touch, device pixel ratio 3, an iPhone Safari user agent). This is real
// WebKit on the Mac, not iOS Safari itself.
//
//   node tools/check-webkit.mjs <base-url|local> [--only <id,...>] [--lang en|ro] [--sizes desktop,phone]
//        [--screens <dir>] [--no-screens] [--no-page-check] [--quiet <ms>] [--ios-text <px>]
//
// Playwright is not a dependency of the site or the repo. It lives in a separate folder
// (PLAN.md sections 12 and 14), by default ~/work/transformer-explained-devtools, or the folder
// named by TE_DEVTOOLS:
//   cd ~/work/transformer-explained-devtools && npm install playwright && npx playwright install webkit
//
// Per page and size it asserts: no console errors, uncaught exceptions or failed requests; the
// language; every TeX formula rendered as MathML; no horizontal page scroll; no clipped overflow;
// no text under 12 px; no input under 16 px; every widget mounted; touch targets of at least 44x44
// on the phone size (with the iOS default text size pinned, see IOS_BODY_SIZE). On the first size it also runs the page's window.__check.run() when the page
// defines one (the playgrounds train a model in a module worker there), unless --no-page-check.

import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { probe } from './lib/page-probe.mjs';
import { DEFAULT_ROOT, startServer } from './serve.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(here, '..');

export const WEBKIT_SIZES = {
  desktop: { name: 'desktop', w: 1440, h: 900, mobile: false },
  phone: { name: 'phone', w: 440, h: 956, mobile: true },
};

const CHECK_TIMEOUT_MS = 180000; // window.__check.run(), as in check-pages.mjs

const IPHONE_UA = 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1';

function loadPlaywright() {
  const dir = process.env.TE_DEVTOOLS || join(homedir(), 'work', 'transformer-explained-devtools');
  const req = createRequire(join(dir, 'package.json'));
  try { return req('playwright'); } catch {
    throw new Error(`Playwright was not found in ${dir}. Install it there (outside the repo):\n  mkdir -p ${dir} && cd ${dir} && npm init -y && npm install playwright && npx playwright install webkit\nor set TE_DEVTOOLS to the folder that has it.`);
  }
}

async function resolvePages(root, only) {
  const mod = await import(`${pathToFileURL(join(root, 'assets', 'js', 'ui', 'chapters.js')).href}?t=${Date.now()}`);
  const ready = (list) => (list || []).filter((p) => p.status === 'ready');
  const playgrounds = new Set(ready(mod.PLAYGROUNDS).map((p) => p.id));
  let pages = [mod.HOME, ...ready(mod.CHAPTERS), ...ready(mod.PLAYGROUNDS)].filter(Boolean).map((p) => ({ id: p.id, file: p.file, playground: playgrounds.has(p.id) }));
  if (only && only.length) {
    const known = pages.map((p) => p.id);
    const unknown = only.filter((id) => !known.includes(id));
    if (unknown.length) throw new Error(`--only: unknown page id(s) ${unknown.join(', ')} (known: ${known.join(', ')})`);
    pages = pages.filter((p) => only.includes(p.id));
  }
  return pages;
}

const list = (a, n = 6) => (a.length ? a.slice(0, n).join('; ') + (a.length > n ? `; … ${a.length - n} more` : '') : '');

// macOS WebKit resolves `font: -apple-system-body` (base.css, touch screens under 1100 px) to 13 px,
// while iOS gives 17 px at the default Text Size. The phone rows pin the iOS default so that text and
// touch-target sizes are measured as an iPhone shows them.
// The iPhone Text Size setting changes it (about 14 to 23 px without the larger accessibility sizes): --ios-text <px>
// checks the phone rows at another size, e.g. 23 for the largest standard setting.
export const IOS_DEFAULT_TEXT = 17;
export const iosBodySize = (px = IOS_DEFAULT_TEXT) => `(() => {
  const add = () => {
    const s = document.createElement('style');
    s.textContent = '@media (pointer: coarse) and (max-width: 1099px) { html { font-size: ${px}px !important; } }';
    (document.head || document.documentElement).appendChild(s);
  };
  if (document.documentElement) add(); else document.addEventListener('readystatechange', add, { once: true });
})();`;
export const IOS_BODY_SIZE = iosBodySize();

// Text under 12 px, from computed font sizes. SVG text is scaled by its screen transform; HTML text is
// taken as computed (the probe's rect/offset ratio misreads small inline elements in WebKit, whose
// offsetWidth/offsetHeight are rounded integers).
function smallText() {
  const out = [];
  const seen = new Set();
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = w.nextNode(); n; n = w.nextNode()) {
    if (!/\S/.test(n.nodeValue)) continue;
    const el = n.parentElement;
    if (!el || seen.has(el)) continue;
    seen.add(el);
    if (el.closest('script, style, noscript, template, [hidden], details:not([open]) > :not(summary)')) continue;
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) continue;
    const r = el.getBoundingClientRect();
    if (r.width <= 1 || r.height <= 1) continue;
    let size = parseFloat(st.fontSize);
    if (el instanceof SVGElement) {
      const t = el.closest('text') || el;
      const m = t.getScreenCTM && t.getScreenCTM();
      if (m) size *= Math.sqrt(Math.abs(m.a * m.d - m.b * m.c)) || 1;
    }
    if (size < 11.99) out.push(`${el.localName}${el.className && typeof el.className === 'string' ? '.' + el.className.trim().split(/\s+/)[0] : ''} ${Math.round(size * 100) / 100}px "${n.nodeValue.trim().slice(0, 24)}"`);
  }
  return out;
}

function mathState() {
  const tex = [...document.querySelectorAll('.tex')].filter((el) => !el.closest('[hidden]'));
  const noMath = tex.filter((el) => !el.querySelector('math'));
  return { tex: tex.length, noMath: noMath.length, sample: noMath.slice(0, 3).map((el) => (el.textContent || '').slice(0, 40)) };
}

async function checkPage(ctx, page, size, lang, opts, firstSize) {
  const row = { page: page.id, size: `${size.name} ${size.w}x${size.h}`, results: [] };
  const add = (name, ok, detail = '') => row.results.push({ name, ok: !!ok, detail });
  const errors = []; const exceptions = []; const failed = [];
  const p = await ctx.newPage();
  p.on('console', (m) => { if (m.type() === 'error') errors.push(m.text().slice(0, 300)); });
  p.on('pageerror', (e) => exceptions.push(String(e && e.message || e).slice(0, 300)));
  p.on('requestfailed', (r) => { const f = r.failure(); if (!/ERR_ABORTED|cancelled/i.test(f ? f.errorText : '')) failed.push(`${f ? f.errorText : 'failed'} ${r.url()}`); });
  p.on('response', (r) => { if (r.status() >= 400 && !/\/favicon\.ico$/.test(r.url())) failed.push(`HTTP ${r.status()} ${r.url()}`); });
  p.on('worker', (w) => { w.on('console', (m) => { if (m.type() === 'error') errors.push(`[worker] ${m.text().slice(0, 300)}`); }); });
  try {
    const url = new URL(page.file, opts.base);
    url.searchParams.set('lang', lang);
    await p.goto(url.href, { waitUntil: 'load', timeout: 60000 });
    await p.waitForLoadState('networkidle', { timeout: 15000 }).catch(() => {});
    await p.waitForTimeout(opts.quiet);
    const hasCheck = () => p.evaluate(() => !!(window.__check && typeof window.__check.run === 'function'));
    // A playground defines window.__check late (after its module worker is up): wait for it as check-pages does.
    if (firstSize && opts.pageCheck && page.playground) await p.waitForFunction(() => !!(window.__check && typeof window.__check.run === 'function'), undefined, { timeout: 20000 }).catch(() => {});
    if (firstSize && opts.pageCheck && await hasCheck()) {
      try {
        let timer;
        const r = await Promise.race([
          p.evaluate(() => window.__check.run(), undefined),
          new Promise((_, rej) => { timer = setTimeout(() => rej(new Error(`no result after ${CHECK_TIMEOUT_MS / 1000} s`)), CHECK_TIMEOUT_MS); }),
        ]).finally(() => clearTimeout(timer));
        const d = r && r.details !== undefined ? (typeof r.details === 'string' ? r.details : JSON.stringify(r.details)) : '';
        add('page-check', r && r.ok === true, d.slice(0, 400));
      } catch (e) { add('page-check', false, `window.__check.run() threw: ${e.message.slice(0, 300)}`); }
    } else if (firstSize && opts.pageCheck && page.playground) {
      add('page-check', false, 'playground page defines no window.__check.run() (waited 20 s)');
    }
    const m = await p.evaluate(probe, { w: size.w });
    const math = await p.evaluate(mathState);
    add('language', m.dataLang === lang && m.htmlLang === lang, `html[data-lang]=${m.dataLang} html[lang]=${m.htmlLang}`);
    add('mathml', m.texFallback === 0 && math.noMath === 0, `${math.tex} formulas, ${math.noMath} without <math>, ${m.texFallback} fallbacks ${list(math.sample)}`);
    const limit = Math.min(m.innerWidth, size.w);
    add('no-hscroll', m.scrollWidth <= limit + 1, `scrollWidth ${m.scrollWidth} vs viewport ${limit}`);
    add('clipped-overflow', m.clipped.length === 0, list(m.clipped));
    const small = await p.evaluate(smallText);
    add('min-font-size', small.length === 0, list(small));
    add('input-font-size', m.inputBad.length === 0, list(m.inputBad));
    add('overlaps', !m.overlaps || m.overlaps.length === 0, list((m.overlaps || []).map(String)));
    add('widgets', m.widgets.bad.length === 0, `${m.widgets.bad.length} of ${m.widgets.total} not mounted: ${list(m.widgets.bad)}`);
    if (size.mobile) add('touch-targets', m.touchBad.length === 0, `${m.touchBad.length} of ${m.interactive.length} under 44x44: ${list(m.touchBad)}`);
    if (opts.screens) await p.screenshot({ path: join(opts.screens, `webkit_${page.id}_${lang}_${size.w}x${size.h}.png`) });
  } catch (e) {
    add('load', false, e.message.slice(0, 300));
  }
  add('console-errors', errors.length === 0, list(errors));
  add('exceptions', exceptions.length === 0, list(exceptions));
  add('failed-requests', failed.length === 0, list([...new Set(failed)]));
  await p.close().catch(() => {});
  row.ok = row.results.every((r) => r.ok);
  return row;
}

export async function runWebkit(o) {
  const root = resolve(o.root || DEFAULT_ROOT);
  const pages = await resolvePages(root, o.only);
  if (pages.length === 0) throw new Error('no page to check');
  const sizes = (o.sizes || ['desktop', 'phone']).map((s) => {
    if (!WEBKIT_SIZES[s]) throw new Error(`unknown size "${s}" (desktop, phone)`);
    return WEBKIT_SIZES[s];
  });
  if (sizes.length === 0) throw new Error('--sizes is empty (give desktop, phone or both)');
  const lang = o.lang || 'en';
  if (!['en', 'ro'].includes(lang)) throw new Error(`bad --lang "${lang}"`);
  const screens = o.noScreens ? null : resolve(o.screens || join(REPO, 'screens', 'webkit'));
  if (screens) mkdirSync(screens, { recursive: true });
  const { webkit } = loadPlaywright();
  let server = null; let browser = null;
  const rows = [];
  try {
    let base = o.base;
    if (base === 'local') { server = await startServer({ root, port: 0 }); base = server.url; }
    if (!/^https?:\/\//.test(base)) throw new Error(`base URL must be http(s) or "local", got "${base}"`);
    if (!base.endsWith('/')) base += '/';
    browser = await webkit.launch();
    const version = browser.version();
    for (const [i, size] of sizes.entries()) {
      const ctx = await browser.newContext(size.mobile
        ? { viewport: { width: size.w, height: size.h }, deviceScaleFactor: 3, isMobile: true, hasTouch: true, userAgent: IPHONE_UA }
        : { viewport: { width: size.w, height: size.h }, deviceScaleFactor: 1 });
      if (size.mobile) await ctx.addInitScript({ content: iosBodySize(o.iosText ?? IOS_DEFAULT_TEXT) });
      for (const page of pages) {
        const row = await checkPage(ctx, page, size, lang, { base, quiet: o.quiet ?? 2000, pageCheck: !o.noPageCheck, screens }, i === 0);
        rows.push(row);
        const bad = row.results.filter((r) => !r.ok);
        console.log(`${row.ok ? 'ok  ' : 'FAIL'} ${page.id.padEnd(14)} ${row.size}${bad.length ? '\n' + bad.map((r) => `       ${r.name}: ${r.detail}`).join('\n') : ''}`);
      }
      await ctx.close();
    }
    const passed = rows.filter((r) => r.ok).length;
    const asserts = rows.reduce((n, r) => n + r.results.length, 0);
    const failedA = rows.reduce((n, r) => n + r.results.filter((x) => !x.ok).length, 0);
    console.log(`${passed}/${rows.length} rows passed, ${failedA} failed assertions of ${asserts} (${pages.length} pages, WebKit ${version}, ${lang}${o.iosText && o.iosText !== IOS_DEFAULT_TEXT ? `, iOS text ${o.iosText} px` : ""})`);
    return { ok: rows.length > 0 && passed === rows.length, rows };
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (server) await server.close();
  }
}

export function parseCli(argv) {
  const o = {}; const pos = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const val = () => { if (i + 1 >= argv.length) throw new Error(`${a} needs a value`); return argv[++i]; };
    switch (a) {
      case '--only': o.only = val().split(',').filter(Boolean); break;
      case '--lang': o.lang = val(); break;
      case '--sizes': o.sizes = val().split(',').filter(Boolean); break;
      case '--screens': o.screens = val(); break;
      case '--no-screens': o.noScreens = true; break;
      case '--no-page-check': o.noPageCheck = true; break;
      case '--root': o.root = val(); break;
      case '--ios-text': { const v = val(); if (!/^\d+$/.test(v) || Number(v) < 10 || Number(v) > 60) throw new Error('--ios-text needs a size in px (10 to 60)'); o.iosText = Number(v); break; }
      case '--quiet': { const v = val(); if (!/^\d+$/.test(v)) throw new Error('--quiet needs milliseconds'); o.quiet = Number(v); break; }
      default:
        if (a.startsWith('--')) throw new Error(`unknown option ${a}`);
        pos.push(a);
    }
  }
  if (pos.length !== 1) throw new Error('give one base URL or "local"');
  o.base = pos[0];
  return o;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  let o;
  try { o = parseCli(process.argv.slice(2)); } catch (e) { console.error(`check-webkit: ${e.message}`); process.exit(2); }
  runWebkit(o).then((r) => process.exit(r.ok ? 0 : 1), (e) => { console.error(`check-webkit: ${e.message}`); process.exit(2); });
}
